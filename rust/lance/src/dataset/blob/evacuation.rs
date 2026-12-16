// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use futures::{StreamExt, TryStreamExt, stream};
use lance_table::io::manifest::read_manifest;
use std::{collections::HashSet, sync::Arc};

use lance_table::transaction::{Operation, Transaction};
use lance_table_runtime::blob::evacuation::{
    PackEvacuationMetrics, PackEvacuationOptions, PinnedObjects, pinned_paths, stage,
};

use crate::{
    Dataset, Result,
    dataset::{
        version_retention::{ProtectedVersions, RetentionTags},
        write::{CommitArtifacts, CommitBuilder},
    },
};

async fn retained_objects(dataset: &Dataset) -> Result<PinnedObjects> {
    let mut pinned = PinnedObjects::default();
    let branches = dataset.branches().list().await?;
    let tags = RetentionTags::resolve(dataset).await?;
    let mut names = branches.keys().map(String::as_str).collect::<HashSet<_>>();
    names.insert("main");
    for name in names {
        let head = if dataset.manifest.branch.as_deref().unwrap_or("main") == name {
            dataset.clone()
        } else {
            dataset.checkout_branch(name).await?
        };
        let protected = ProtectedVersions::from_tags(&head, &tags).await?;
        let mut versions = protected.tagged;
        versions.extend(protected.branch_referenced);
        if let Some(floor) = protected.hint_floor
            && floor < protected.latest
        {
            versions.extend(
                head.version_refs()
                    .await?
                    .into_iter()
                    .map(|v| v.version)
                    .filter(|&v| v >= floor && v < protected.latest),
            );
        }
        // Catalog tags may identify a different physical manifest at the same
        // version. Bind listed detached copies directly to avoid finalizing them.
        let detached =
            stream::iter(head.list_detached_manifests().await?.into_iter().map(Ok)).boxed();
        let mut locations = tags.include_manifests(head.manifest.branch.as_deref(), detached);
        while let Some(location) = locations.try_next().await? {
            let manifest = read_manifest(
                &head.table_state.object_store,
                &location.path,
                location.size,
            )
            .await?;
            let snapshot = head
                .table_view()
                .open_manifest_at(Arc::new(manifest), location)
                .await?;
            pinned_paths(&snapshot, &mut pinned).await?;
        }
        if head.manifest.branch != dataset.manifest.branch {
            versions.insert(head.version_id());
        }
        for version in versions {
            let snapshot = head.checkout_version(version).await?;
            pinned_paths(&snapshot.table_view().to_table(), &mut pinned).await?;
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
            retained_objects(self).await?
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
                    .reclaim(&self.table_state.object_store, &self.table_state.base)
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
mod tests;
