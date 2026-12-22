// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Branch retention and cascaded cleanup.

use super::expiry::VersionExpiry;
use super::inspection::{
    ManifestBudget, is_removed_detached_version, is_tagged_frag_reuse_index, read_listed_manifest,
};
use super::locations::remove_prefix;
use super::{CleanupAction, CleanupInspection, CleanupOperation, CleanupTask, DeleteExecution};
use crate::Dataset;
use futures::TryStreamExt;
use futures::future::try_join_all;
use lance_core::utils::tracing::{DATASET_CLEANING_EVENT, TRACE_DATASET_EVENTS};
use lance_core::{Error, Result};
use lance_table::feature_flags::{ensure_can_read_manifest, ensure_can_write_manifest};
use lance_table::format::{IndexMetadata, is_detached_version};
use lance_table::io::commit::ManifestLocation;
use lance_table::io::deletion::deletion_file_path;
use lance_table::io::manifest::read_manifest;
use object_store::path::Path;
use roaring::RoaringBitmap;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::future;
use std::sync::{Arc, Mutex};
use tokio::sync::Semaphore;
use tracing::{debug, info, warn};

pub(super) async fn checkout(dataset: &Dataset, name: &str) -> Result<Dataset> {
    let table = dataset
        .table_view()
        .checkout_branch_with_manifest_observer(name, super::telemetry::record_manifest_open)
        .await?;
    Ok(Dataset::from_table(table, dataset.session()))
}

pub(super) fn cascade_branch_task<'a>(
    mut operation: CleanupOperation<'a>,
    action: CleanupAction,
    ignored_manifests: super::ManifestPlan,
    delete_execution: Option<Arc<DeleteExecution>>,
    managed_scan_permits: Option<Arc<Semaphore>>,
    manifest_budget: Option<Arc<ManifestBudget>>,
) -> Result<CleanupTask<'a>> {
    operation.policy.clean_referenced_branches = false;
    operation.policy.error_if_tagged_old_versions = false;
    if action.deletes_files() {
        info!(target: TRACE_DATASET_EVENTS, event=DATASET_CLEANING_EVENT, uri=&operation.dataset.table_state.uri);
    }
    CleanupTask::new_with_ignored_manifests(
        &operation,
        action,
        ignored_manifests,
        true,
        false,
        delete_execution,
        managed_scan_permits,
        manifest_budget,
    )
}

impl<'a> CleanupTask<'a> {
    pub(super) async fn find_referenced_branches(&self) -> Result<Vec<(String, u64)>> {
        let current_branch_id = self.dataset.branch_identifier().await?;
        let all_branches = self.dataset.branches().list().await?;
        Ok(current_branch_id.collect_referenced_versions(&all_branches))
    }

    pub(super) async fn expiring_branch_sources(
        &self,
        branches: &[(String, u64)],
        expiry: &VersionExpiry,
        captured: Option<&[ManifestLocation]>,
    ) -> Result<HashSet<u64>> {
        let mut sources: HashMap<_, _> = branches
            .iter()
            .map(|(_, version)| (*version, None))
            .collect();
        if let Some(locations) = captured
            && !sources.is_empty()
        {
            for location in locations {
                if let Some(source) = sources.get_mut(&location.version) {
                    *source = Some(location);
                }
            }
        }
        let state = &self.dataset.table_state;
        Ok(
            try_join_all(sources.into_iter().map(|(version, source)| async move {
                // A version-only policy decides expiry from the version number
                // alone, so the read survives only for its side effects: the
                // location stat and the manifest read surface a persistent
                // error before anything is deleted. With
                // `clean_referenced_branches`, descendant cleanup deletes files
                // before the main sweep reaches this manifest, so keep the read
                // to abort first. Without a cascade nothing deletes before the
                // sweep reads it, which makes the read redundant.
                if !self.policy.clean_referenced_branches && expiry.is_old_by_version(version) {
                    return Ok(Some(version));
                }
                // Only absence from the captured inventory proves a distributed
                // source is gone. A failed read must abort before any cascade.
                let manifest = if captured.is_some() {
                    let Some(location) = source else {
                        return Ok(Some(version));
                    };
                    super::telemetry::record_manifest_open();
                    read_manifest(&state.object_store, &location.path, location.size)
                        .await
                        .map(Arc::new)
                } else if version == self.dataset.manifest.version {
                    Ok(self.dataset.manifest.clone())
                } else {
                    async {
                        let location = state
                            .commit_handler
                            .resolve_version_location(
                                &state.base,
                                version,
                                &state.object_store.inner,
                            )
                            .await?;
                        super::telemetry::record_manifest_open();
                        read_manifest(&state.object_store, &location.path, location.size)
                            .await
                            .map(Arc::new)
                    }
                    .await
                };
                match manifest {
                    Ok(manifest) => {
                        ensure_can_read_manifest(&manifest)?;
                        ensure_can_write_manifest(&manifest)?;
                        Ok(expiry
                            .is_old(manifest.version, manifest.timestamp())
                            .then_some(version))
                    }
                    Err(error) if captured.is_none() && error.is_not_found() => Ok(Some(version)),
                    Err(error) => Err(error),
                }
            }))
            .await?
            .into_iter()
            .flatten()
            .collect(),
        )
    }

    pub(super) async fn retain_branch_lineage_files(
        &self,
        inspection: CleanupInspection,
        referenced_branches: &[(String, u64)],
        expiring_sources: &HashSet<u64>,
        removed_branch_manifests: &HashSet<Path>,
    ) -> Result<CleanupInspection> {
        let inspection = Mutex::new(inspection);
        for (branch, root_version_number) in referenced_branches {
            // Use find_branch to get the branch path directly without checkout.
            // This avoids creating a dataset instance and prevents manifest deletion
            // during the retain operation.
            let branch_location = self.dataset.branch_location().find_branch(Some(branch))?;
            let expiring_source = expiring_sources.contains(root_version_number);
            self.manifest_locations(&branch_location.path, Some(branch))
                .try_filter(|location| {
                    future::ready(
                        !self.ignored_manifests.contains(&location.path)
                            && !removed_branch_manifests.contains(&location.path),
                    )
                })
                .try_for_each_concurrent(
                    self.dataset.table_state.object_store.io_parallelism(),
                    |location| {
                        // A tag can retain files owned by the parent even when
                        // this cleanup has no reason to inspect the fork version.
                        let inspect_lineage =
                            expiring_source || self.tags.is_tagged(Some(branch), location.version);
                        let branch_path = &branch_location.path;
                        let inspection = &inspection;
                        async move {
                            self.process_branch_referenced_manifests(
                                branch_path,
                                location,
                                *root_version_number,
                                inspect_lineage,
                                inspection,
                            )
                            .await
                            .map(|_| ())
                        }
                    },
                )
                .await?;
        }
        if self.fast_path {
            self.scan_branch_lineage(&inspection).await?;
        }
        Ok(inspection.into_inner().unwrap())
    }

    /// The `_fri/<map_id>/` row maps a branch manifest's tagged FRI entry
    /// resolves into THIS dataset's base: stable-partition mappings whose
    /// `base_id` names the parent (a branch clone's relocated entry keeps
    /// reading the parent's row maps in place). The entry's own details are
    /// read base-aware, exactly as a reader on the branch would.
    async fn branch_frag_reuse_parent_map_ids(
        &self,
        branch_root: &Path,
        snapshot: &Dataset,
        parent_base_ids: &BTreeSet<Option<u32>>,
        entry: &IndexMetadata,
    ) -> Result<Vec<String>> {
        use lance_table::system_index::frag_reuse::ledger::Mapping;

        let details = entry
            .index_details
            .as_ref()
            .filter(|details| details.type_url.ends_with("FragmentReuseIndexDetails"))
            .ok_or_else(|| Error::index("Index details is not for the fragment reuse index"))?;
        let content =
            crate::index::frag_reuse::extract_raw_frag_reuse_content(details, |file| async move {
                let end = file.offset.checked_add(file.size).ok_or_else(|| {
                    Error::corrupt_file_named("FRI details", "external FRI range overflow")
                })?;
                let directory = if entry.base_id.is_some() {
                    snapshot.indice_files_dir(entry)?
                } else {
                    branch_root.clone().join(crate::dataset::INDICES_DIR)
                };
                let store = snapshot.object_store(entry.base_id).await?;
                let path = directory
                    .join(entry.uuid.to_string())
                    .join(file.path.as_str());
                store
                    .open(&path)
                    .await?
                    .get_range_u64(file.offset..end)
                    .await
                    .map_err(Error::from)
            })
            .await?;
        let ledger = crate::index::frag_reuse::decode_frag_reuse_ledger_from_content(
            entry.index_version,
            &content,
        )
        .await?;
        if ledger.has_unsupported_transitions() {
            return Err(Error::not_supported(
                "the branch's tagged FRI history carries transitions this client cannot interpret",
            ));
        }
        Ok(ledger
            .transitions()
            .iter()
            .filter_map(|transition| match transition.mapping() {
                Mapping::StablePartition(partition) => partition
                    .base_id
                    .filter(|id| parent_base_ids.contains(&Some(*id)))
                    .map(|_| partition.map_id.clone()),
                _ => None,
            })
            .collect())
    }

    pub(super) async fn process_branch_referenced_manifests(
        &self,
        branch_root: &Path,
        location: ManifestLocation,
        referenced_version: u64,
        inspect_lineage: bool,
        inspection: &Mutex<CleanupInspection>,
    ) -> Result<bool> {
        let (location, manifest_and_indexes) = read_listed_manifest(
            &self.dataset.table_state.object_store,
            location,
            branch_root,
            inspect_lineage,
            Some(self.manifest_budget.as_ref()),
        )
        .await;
        let (manifest, indexes, permit) = match manifest_and_indexes {
            Ok(manifest_and_indexes) => manifest_and_indexes,
            Err(error)
                if !matches!(self.action, CleanupAction::DistributedScan)
                    && is_removed_detached_version(&location, branch_root, &error) =>
            {
                debug!(target: "lance::dataset::cleanup",
                    manifest_version = location.version,
                    manifest_path = %location.path,
                    "Skipping branch detached manifest removed after it was listed"
                );
                return Ok(false);
            }
            Err(error) => return Err(error),
        };
        let _permit = permit;
        let manifest = Arc::new(manifest);
        // Even an untagged branch can register a new base inside the parent's
        // _blobs directory after the fork, independently of source expiry.
        let managed_referenced = if manifest.has_managed_blobs() {
            if self.fast_path {
                inspection.lock().unwrap().column_plan.add(
                    branch_root,
                    &manifest,
                    &location,
                    true,
                    inspect_lineage.then_some(referenced_version),
                )?;
                false
            } else {
                self.inspect_manifest_blobs(&manifest, &location, true, inspection)
                    .await?
            }
        } else {
            false
        };
        let snapshot = self.dataset.with_manifest_view(manifest.clone());
        let parent_base_ids = self.parent_base_ids(&manifest);

        // Resolve tagged FRI references into the parent before taking the
        // lock (content reads are async). A history this client cannot
        // interpret disables `_fri/` GC for the whole run: it may reference
        // parent row maps invisibly.
        let mut branch_parent_map_ids: Vec<String> = Vec::new();
        let mut fri_unresolvable = false;
        for entry in indexes.iter() {
            if is_tagged_frag_reuse_index(&entry.summary) {
                let index = entry.metadata.as_ref().ok_or_else(|| {
                    Error::internal(format!(
                        "selective index read did not decode fragment reuse entry {}",
                        entry.summary.uuid
                    ))
                })?;
                match self
                    .branch_frag_reuse_parent_map_ids(
                        branch_root,
                        &snapshot,
                        &parent_base_ids,
                        index,
                    )
                    .await
                {
                    Ok(map_ids) => branch_parent_map_ids.extend(map_ids),
                    Err(error) if is_detached_version(manifest.version) && error.is_not_found() => {
                        warn!(target: "lance::dataset::cleanup",
                            entry_uuid = %entry.summary.uuid,
                            error = %error,
                            "Skipping a fragment reuse index entry of a branch's detached \
                             version whose content is missing"
                        );
                    }
                    Err(error) => {
                        warn!(target: "lance::dataset::cleanup",
                            entry_uuid = %entry.summary.uuid,
                            error = %error,
                            "Cannot resolve the row-map references of a branch's fragment \
                             reuse index entry; skipping _fri garbage collection for this run"
                        );
                        fri_unresolvable = true;
                    }
                }
            }
        }

        let primary_data_dir = Path::from("data");
        let mut base_data = self.base_data_references(&manifest, true).await?;
        let external_local_bases: RoaringBitmap = base_data
            .local_external_data
            .iter()
            .map(|((_, id), _)| *id)
            .collect();
        let mut inspection = inspection.lock().unwrap();
        let mut is_referenced = managed_referenced || base_data.skip_local_data_gc;
        inspection.skip_local_data_gc |= base_data.skip_local_data_gc;
        inspection.retain_external_local_data(std::mem::take(&mut base_data.local_external_data));

        for fragment in manifest.fragments.iter() {
            for file in fragment.referenced_lance_files() {
                let directory = file
                    .base_id
                    .and_then(|id| base_data.directories.get(&id))
                    .or_else(|| {
                        // A configured store has already resolved these directories
                        // away from the parent. Only inspect possible file aliases.
                        (parent_base_ids.contains(&file.base_id)
                            && file
                                .base_id
                                .is_none_or(|id| !external_local_bases.contains(id)))
                        .then_some(&primary_data_dir)
                    });
                if let Some(directory) = directory {
                    base_data.record_data_file(
                        &mut inspection.referenced_files,
                        file,
                        directory,
                        &self.dataset.table_state.object_store,
                    )?;
                    is_referenced = true;
                }
            }
            if inspect_lineage
                && let Some(del_file) = fragment
                    .deletion_file
                    .as_ref()
                    .filter(|file| !file.is_inline())
                && parent_base_ids.contains(&del_file.base_id)
            {
                let deletion_path =
                    deletion_file_path(&self.dataset.table_state.base, fragment.id, del_file);
                let relative_del_path =
                    remove_prefix(&deletion_path, &self.dataset.table_state.base);
                inspection
                    .referenced_files
                    .delete_paths
                    .insert(relative_del_path);
                is_referenced = true;
            }
        }
        for entry in indexes {
            if parent_base_ids.contains(&entry.summary.base_id) {
                let uuid_str = entry.summary.uuid.to_string();
                inspection.referenced_files.index_uuids.insert(uuid_str);
                is_referenced = true;
            }
        }
        if fri_unresolvable {
            inspection.skip_frag_reuse_gc = true;
        }
        // The branch's relocated FRI entry keeps translating through row
        // maps that live in the parent's `_fri/`; those maps are part of the
        // working set for as long as the branch's history references them.
        for map_id in branch_parent_map_ids {
            inspection
                .referenced_files
                .frag_reuse_map_ids
                .insert(map_id);
            is_referenced = true;
        }
        let marked_referenced = inspect_lineage && is_referenced;
        if marked_referenced {
            inspection
                .branch_referenced_versions
                .insert(referenced_version);
        }

        // Release decoded manifest memory before returning its budget permit.
        drop(inspection);
        drop(snapshot);
        drop(manifest);
        drop(_permit);

        Ok(marked_referenced)
    }
}
