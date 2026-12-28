// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use futures::{StreamExt, TryStreamExt, stream};
use lance_table::io::commit::ManifestLocation;
use lance_table::io::manifest::read_manifest;
use std::{
    collections::{BTreeSet, HashMap},
    sync::Arc,
};

use lance_table::transaction::{Operation, Transaction};
use lance_table_runtime::Table;
use lance_table_runtime::blob::evacuation::{
    PackEvacuationMetrics, PackEvacuationOptions, PinnedObjects, PinnedScanner, stage,
};
use lance_table_runtime::refs::BranchContents;

use crate::{
    Dataset, Error, Result,
    dataset::{
        version_retention::{ProtectedVersions, RetentionTags},
        write::{CommitArtifacts, CommitBuilder},
    },
};

// Kept aligned with `MAX_CONCURRENT_SNAPSHOTS` inside `PinnedScanner`.
const MAX_CONCURRENT_SNAPSHOTS: usize = 8;

enum RetainedTarget {
    Detached {
        head: Arc<Dataset>,
        location: ManifestLocation,
    },
    Version {
        head: Arc<Dataset>,
        version: u64,
    },
}

async fn discover_branch_targets(
    dataset: &Dataset,
    name: String,
    current_branch: &str,
    branches: &HashMap<String, BranchContents>,
    tags: &RetentionTags,
) -> Result<Vec<RetainedTarget>> {
    let head = if current_branch == name {
        dataset.clone()
    } else {
        dataset.checkout_branch(&name).await?
    };
    let protected = ProtectedVersions::from_tags_and_branches(&head, tags, branches).await?;
    let mut versions: BTreeSet<u64> = protected.tagged.into_iter().collect();
    versions.extend(protected.branch_referenced);
    if let Some(floor) = protected.hint_floor
        && floor < protected.latest
    {
        let refs = head.version_refs().await?;
        versions.extend(
            refs.into_iter()
                .map(|v| v.version)
                .filter(|&v| v >= floor && v < protected.latest),
        );
    }
    let detached_locations = head.list_detached_manifests().await?;
    // Catalog tags may identify a different physical manifest at the same
    // version. Bind listed detached copies directly to avoid finalizing them.
    let detached_stream = stream::iter(detached_locations.into_iter().map(Ok)).boxed();
    let locations: Vec<ManifestLocation> = tags
        .include_manifests(head.manifest.branch.as_deref(), detached_stream)
        .try_collect()
        .await?;
    let head = Arc::new(head);
    let mut targets = Vec::with_capacity(locations.len() + versions.len() + 1);
    for location in locations {
        targets.push(RetainedTarget::Detached {
            head: head.clone(),
            location,
        });
    }
    if head.manifest.branch != dataset.manifest.branch {
        versions.insert(head.version_id());
    }
    for version in versions {
        targets.push(RetainedTarget::Version {
            head: head.clone(),
            version,
        });
    }
    Ok(targets)
}

async fn open_retained_snapshot(target: RetainedTarget) -> Result<Option<Table>> {
    match target {
        RetainedTarget::Detached { head, location } => {
            let manifest =
                read_manifest(&head.table_state.storage, &location.path, location.size).await?;
            head.table_view()
                .open_manifest_at(Arc::new(manifest), location)
                .await
                .map(Some)
        }
        RetainedTarget::Version { head, version } => match head.checkout_version(version).await {
            Ok(snapshot) => Ok(Some(snapshot.table_view().to_table())),
            // Cleanup can remove a fork point, and a missing version pins nothing.
            // The branches created from it are scanned on their own.
            Err(
                Error::DatasetNotFound { .. }
                | Error::NotFound { .. }
                | Error::VersionNotFound { .. },
            ) => Ok(None),
            Err(error) => Err(error),
        },
    }
}

async fn retained_objects(dataset: &Dataset) -> Result<PinnedObjects> {
    let branches = dataset.list_branches().await?;
    let tags = RetentionTags::resolve(dataset).await?;
    let mut names = branches.keys().cloned().collect::<BTreeSet<_>>();
    names.insert("main".to_string());
    let current_branch = dataset.manifest.branch.as_deref().unwrap_or("main");
    let cap = dataset.table_state.storage.io_parallelism().max(1);

    // Discovery, opening and scanning share the same store budget. Finish
    // each batch before admitting more requests, including on single-IO stores.
    let snapshot_cap = cap.min(MAX_CONCURRENT_SNAPSHOTS);
    let mut pinned = PinnedObjects::default();
    for name in names {
        let targets =
            discover_branch_targets(dataset, name, current_branch, &branches, &tags).await?;
        let mut remaining = targets.into_iter();
        while remaining.len() > 0 {
            let snapshots = futures::future::try_join_all(
                remaining
                    .by_ref()
                    .take(snapshot_cap)
                    .map(open_retained_snapshot),
            )
            .await?;
            let mut scanner = PinnedScanner::new(&mut pinned);
            for snapshot in snapshots.into_iter().flatten() {
                scanner.scan_table(snapshot).await?;
            }
            scanner.finish().await?;
        }
    }
    Ok(pinned)
}

impl Dataset {
    /// Repack sparse Managed Blob payloads at the branch head without moving rows.
    ///
    /// Routine mode skips objects protected by tags, branch heads or fork points,
    /// detached snapshots and version hints. Ordinary unpinned history can expire.
    /// `force` also moves dense and pinned packs. Physical deletion still requires
    /// removing any remaining references, expiring old snapshots and running cleanup.
    /// On file format 2.2, a rewrite that would separate a nested Blob from its
    /// siblings is rejected before staging to preserve compatibility with older readers.
    /// A concurrent commit rejects this operation so a retry can reassess liveness.
    ///
    /// ```
    /// # use lance::{Dataset, Result, dataset::optimize::PackEvacuationOptions};
    /// # async fn example(dataset: &mut Dataset) -> Result<()> {
    /// dataset.evacuate_blob_packs(PackEvacuationOptions {
    ///     columns: vec!["photo".into()],
    ///     ..Default::default()
    /// }).await?;
    /// # Ok(())
    /// # }
    /// ```
    pub async fn evacuate_blob_packs(
        &mut self,
        options: PackEvacuationOptions,
    ) -> Result<PackEvacuationMetrics> {
        self.checkout_latest().await?;
        let pinned = if options.force {
            PinnedObjects::default()
        } else {
            Box::pin(retained_objects(self)).await?
        };
        let mut artifacts = CommitArtifacts::new();
        let (replacements, metrics) = match Box::pin(stage(
            &self.table_view().to_table(),
            &options,
            &pinned,
            &mut artifacts,
        ))
        .await
        {
            Ok(staged) => staged,
            Err(error) => {
                artifacts
                    .reclaim(&self.table_state.storage, &self.table_state.base)
                    .await;
                return Err(error);
            }
        };
        if !replacements.is_empty() {
            self.commit_evacuation(replacements, artifacts).await?;
        }
        tracing::info!(?metrics, force = options.force,
            reclaim_per_byte = ?(metrics.live_bytes_rewritten != 0).then(|| metrics.estimated_bytes_reclaimed as f64 / metrics.live_bytes_rewritten as f64),
            "Evacuated Managed Blob packs");
        Ok(metrics)
    }

    async fn commit_evacuation(
        &mut self,
        replacements: Vec<lance_table::transaction::DataReplacementGroup>,
        artifacts: CommitArtifacts,
    ) -> Result<()> {
        let version = self.version_id();
        let transaction = Transaction::new(
            version,
            Operation::DataReplacement {
                replacements,
                data_change: false,
            },
            None,
        );
        // Only the publisher can distinguish rejection from a delayed or successful write.
        *self = CommitBuilder::new(Arc::new(self.clone()))
            .with_expected_latest_version(version)
            .with_artifacts(artifacts)
            .execute(transaction)
            .await?;
        Ok(())
    }
}

#[cfg(test)]
mod pipeline_test;
#[cfg(test)]
mod tests;
