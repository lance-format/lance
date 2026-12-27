// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! File deletion, shared limits, and removal accounting.

use super::file_verdict::{FileReference, ListedFile, Verdict as FileVerdict};
use super::locations::{is_local_scheme, relative_local_data_path, remove_prefix};
use super::telemetry;
use super::{
    CleanupFile, CleanupFileKind, CleanupInspection, CleanupRunResult, CleanupTask,
    DeleteExecution, ExpiredManifest, ReferencedFiles,
};
use crate::dataset::refs::REFS_DIR;
use crate::dataset::version_retention::ensure_storage_cleanup_supported;
use chrono::{DateTime, Utc};
use futures::{FutureExt, StreamExt, TryStreamExt, stream};
use lance_core::utils::tracing::{
    AUDIT_MODE_DELETE, AUDIT_MODE_DELETE_UNVERIFIED, AUDIT_TYPE_DATA, AUDIT_TYPE_DELETION,
    AUDIT_TYPE_INDEX, AUDIT_TYPE_MANIFEST, TRACE_FILE_AUDIT,
};
use lance_core::{Error, Result};
use lance_io::storage::{ListOptions, Path, Storage};
use lance_table::system_index::mem_wal::is_mem_wal_dir_name;

use std::collections::{HashMap, HashSet};
use std::future;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::OnceCell;
use tokio::time::{MissedTickBehavior, interval};
use tracing::{Span, debug, info, warn};

/// Paths handed to one bulk-delete request. S3's `DeleteObjects` accepts up to
/// 1000 keys per request; other stores may split or process them individually.
pub(super) const BULK_DELETE_BATCH_FILES: usize = 1_000;
/// Below this many paths a single-object delete per path issues no more requests than
/// a bulk request, while preserving precise per-path outcomes.
pub(super) const BULK_DELETE_MIN_FILES: usize = 100;

/// Size of an expired manifest, for `bytes_removed`.
///
/// `known` is what the listing reported. The HEAD fallback only runs when the listing did
/// not say, because issuing it unconditionally costs a request per expired manifest.
///
/// A manifest that has already vanished counts as zero rather than failing. Cleanup lists
/// first and acts after, so a concurrent cleanup can remove one in between - and that is
/// the outcome this sweep wanted. Propagating `NotFound` here would abandon an entire
/// sweep over a single file that is already in the desired state.
pub(super) async fn expired_manifest_size(
    storage: &Storage,
    path: &Path,
    known: Option<u64>,
) -> Result<u64> {
    match known {
        Some(size_bytes) => Ok(size_bytes),
        None => match storage.size(path).await {
            Ok(size_bytes) => Ok(size_bytes),
            Err(lance_io::storage::Error::NotFound { .. }) => Ok(0),
            Err(error) => Err(Error::from(error)),
        },
    }
}

pub(super) fn create_delete_limiter(
    rate: Option<u64>,
) -> Option<tokio::sync::Mutex<tokio::time::Interval>> {
    rate.map(|rate| {
        let mut ticker = interval(calculate_duration(rate));
        ticker.set_missed_tick_behavior(MissedTickBehavior::Delay);
        tokio::sync::Mutex::new(ticker)
    })
}

/// The interval between delete permits for a `delete_rate_limit` of `rate` paths/s.
///
/// One permit admits exactly one path, even when the store coalesces paths into a bulk
/// request, so the interval is the reciprocal of the path rate. Scaling it by a
/// bulk-delete batch size would let the limiter admit `batch_size` times the configured
/// path rate.
pub fn calculate_duration(rate: u64) -> Duration {
    let effective_rate = rate.max(1);
    info!(target: "lance::dataset::cleanup",
        "delete_rate_limit enabled: limit {} delete paths/sec",
        effective_rate
    );
    Duration::from_nanos(1_000_000_000u64.div_ceil(effective_rate).max(1))
}

pub(super) fn validate_delete_concurrency(value: usize) -> Result<()> {
    if !(1..=tokio::sync::Semaphore::MAX_PERMITS).contains(&value) {
        return Err(Error::invalid_input(format!(
            "delete_concurrency must be between 1 and {}, got {value}",
            tokio::sync::Semaphore::MAX_PERMITS,
        )));
    }
    Ok(())
}

pub(super) fn validate_delete_rate_limit(rate: u64) -> Result<()> {
    if rate == 0 {
        return Err(Error::Cleanup {
            message: format!("delete_rate_limit must be greater than 0, got {rate}"),
        });
    }
    Ok(())
}

use super::distributed::DeleteStage as DeleteStep;
impl DeleteStep {
    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Payloads => "step1_payloads",
            Self::DescriptorsAndAux => "step2_descriptors_and_aux",
            Self::Manifests => "step3_manifests",
        }
    }
}

impl std::fmt::Debug for DeleteExecution {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeleteExecution")
            .field("concurrency", &self.concurrency)
            .field("fenced", &self.fence.is_some())
            .finish_non_exhaustive()
    }
}

impl DeleteExecution {
    pub(super) async fn check(&self) -> Result<()> {
        if let Some(fence) = &self.fence {
            fence.check().await?;
        }
        Ok(())
    }
}

pub(super) struct DeleteState {
    cleanup_result: Mutex<CleanupRunResult>,
    removes_empty_dirs: bool,
    indices_dir: Path,
    data_dir: Path,
    retained_index_dirs: HashSet<Path>,
    index_dirs_to_remove: Mutex<HashSet<Path>>,
    retained_data_dirs: HashSet<Path>,
    data_dirs_to_remove: Mutex<HashSet<Path>>,
    undeleted_manifest_versions: Mutex<HashSet<u64>>,
}

/// Resolve a listed base object's path relative to its registered base root.
///
/// Fails closed when the object is not under the base. Falling back to the
/// filename would never equal a manifest reference (which is base-relative)
/// and would turn a retained group manifest into a deletion candidate.
pub(super) fn base_relative_path(base_path: &Path, location: &Path) -> Result<Path> {
    let Some(relative) = location
        .as_ref()
        .strip_prefix(base_path.as_ref())
        .map(|relative| relative.trim_start_matches('/'))
    else {
        return Err(Error::internal(format!(
            "Cleanup listed base object {location} outside registered base {base_path}; refusing to classify it as unreferenced"
        )));
    };
    Path::parse(relative).map_err(|error| {
        Error::internal(format!(
            "Cleanup could not parse {location} relative to registered base {base_path}: {error}"
        ))
    })
}

impl<'a> CleanupTask<'a> {
    /// Whether any registered base is data-only. Data-only base roots hold
    /// data files, index directories and group manifests directly, so they are
    /// swept by the dedicated base sweeps rather than the root listing.
    fn has_data_only_bases(&self) -> bool {
        self.dataset
            .manifest
            .base_paths
            .values()
            .any(|base| !base.is_dataset_root)
    }

    /// Refuse to sweep base-scoped objects unless the inspection established
    /// the retained group manifest and base index references.
    ///
    /// The distributed finalizer builds a partial inspection from the scan
    /// summary, which currently carries only root index UUIDs and sidecar
    /// owners. Treating its empty group maps as "nothing is retained" would
    /// delete every live group manifest and base index directory.
    fn ensure_base_reference_tracking(
        &self,
        retained: &ReferencedFiles,
        verified: &ReferencedFiles,
    ) -> Result<()> {
        if self.has_data_only_bases()
            && !(retained.base_references_complete && verified.base_references_complete)
        {
            return Err(Error::not_supported(format!(
                "Refusing to sweep column-group/base objects for dataset {}: the cleanup inspection did not establish retained group-manifest and base index references, so no object on a data-only base was deleted. Distributed cleanup does not transport these references yet; use single-node cleanup",
                self.dataset.table_state.uri
            )));
        }
        Ok(())
    }

    /// Remove old group-manifest objects from data-only bases.
    ///
    /// The keep/delete decision reuses [`FileVerdict`]: retained references
    /// are kept, objects referenced by an expired manifest are verified and
    /// removed, and never-referenced objects are removed only once they age
    /// past `verification_threshold` or `delete_unverified` is set. Tag
    /// protection and the execution fence apply as for root objects, and the
    /// same candidates are reported by `Explain` and `Execute`.
    async fn cleanup_unreferenced_group_manifests(
        &self,
        inspection: &CleanupInspection,
        verification_threshold: DateTime<Utc>,
        cleanup_result: &Mutex<CleanupRunResult>,
    ) -> Result<()> {
        self.ensure_base_reference_tracking(
            &inspection.referenced_files,
            &inspection.verified_files,
        )?;
        let deletes_files = self.action.deletes_files();
        let candidate_file_limit = self.action.candidate_file_limit();
        for (base_id, base) in &self.dataset.manifest.base_paths {
            if base.is_dataset_root {
                continue;
            }
            let store = self.dataset.storage(Some(*base_id)).await?;
            let base_path = base.extract_path(self.dataset.session().store_registry())?;
            let root = base_path.clone().join("_column_manifests");
            let mut stream = store.list(Some(&root));
            while let Some(item) = stream.next().await {
                let entry = match item {
                    Ok(entry) => entry,
                    // A base without group manifests has no directory to sweep.
                    Err(lance_io::storage::Error::NotFound { .. }) => break,
                    Err(error) => return Err(error.into()),
                };
                let relative = base_relative_path(&base_path, &entry.location)?;
                let is_referenced = inspection
                    .referenced_files
                    .group_paths_by_base
                    .get(base_id)
                    .is_some_and(|paths| paths.contains(&relative));
                let is_verified = inspection
                    .verified_files
                    .group_paths_by_base
                    .get(base_id)
                    .is_some_and(|paths| paths.contains(&relative));
                let maybe_in_progress =
                    !self.policy.delete_unverified && entry.last_modified >= verification_threshold;
                let FileVerdict::Delete { unverified } =
                    FileVerdict::decide(is_referenced, is_verified, maybe_in_progress)
                else {
                    continue;
                };
                let pinned = self
                    .tags
                    .protects_file(
                        &self.dataset.table_state.storage,
                        &entry.location,
                        Some(entry.size),
                    )
                    .await?;
                if pinned {
                    continue;
                }
                if deletes_files {
                    if let Some(execution) = &self.delete_execution {
                        execution.check().await?;
                    }
                    match store.delete(&entry.location).await {
                        Ok(()) => {}
                        // A concurrent cleanup already removed it.
                        Err(lance_io::storage::Error::NotFound { .. }) => {}
                        Err(error) => return Err(error.into()),
                    }
                }
                let file = CleanupFile {
                    path: entry.location,
                    kind: CleanupFileKind::GroupManifest,
                    unverified,
                    size_bytes: entry.size,
                };
                cleanup_result.lock().unwrap().record_file(
                    &file,
                    candidate_file_limit,
                    self.track_removed_manifests,
                );
            }
        }
        Ok(())
    }

    /// Remove index UUID directories on registered bases that no retained
    /// manifest references. This covers both group-owned indices and root
    /// indices whose files were placed on a base.
    ///
    /// A bare UUID directory name is not evidence of an index: data-only base
    /// roots also hold data files and Blob v2 sidecar directories
    /// (`<data_file_key>/<id>.blob`), and a preassigned data file name may
    /// itself be a UUID. A directory is only treated as an index when:
    /// * manifests name its UUID as a base index (verified or retained), or
    /// * it holds only `.idx` files, no manifest references it, and it is old
    ///   enough (or `delete_unverified` is set).
    ///
    /// Everything else is preserved. Unrecognized UUID directories are never
    /// deleted by name alone.
    async fn cleanup_unreferenced_group_indexes(
        &self,
        inspection: &CleanupInspection,
        verification_threshold: DateTime<Utc>,
        cleanup_result: &Mutex<CleanupRunResult>,
    ) -> Result<()> {
        self.ensure_base_reference_tracking(
            &inspection.referenced_files,
            &inspection.verified_files,
        )?;
        let deletes_files = self.action.deletes_files();
        let candidate_file_limit = self.action.candidate_file_limit();
        let is_retained = |base_id: &u32, uuid: &str| {
            inspection.referenced_files.index_uuids.contains(uuid)
                || inspection
                    .referenced_files
                    .group_index_uuids
                    .get(base_id)
                    .is_some_and(|uuids| uuids.contains(uuid))
        };
        let is_known_index = |base_id: &u32, uuid: &str| {
            inspection.verified_files.index_uuids.contains(uuid)
                || inspection
                    .verified_files
                    .group_index_uuids
                    .get(base_id)
                    .is_some_and(|uuids| uuids.contains(uuid))
        };
        for (base_id, base) in &self.dataset.manifest.base_paths {
            // A dataset-root base belongs to another dataset (shallow clone /
            // branch source); its index directories are not ours to reap.
            if base.is_dataset_root {
                continue;
            }
            let base_id = *base_id;
            // A missing group object of an expired manifest on this base means
            // its index references could not be collected. Keep unknown
            // directories (the unverified path) unless the caller explicitly
            // opted into deleting unverified files.
            let evidence_incomplete = inspection
                .group_index_evidence_incomplete_bases
                .contains(&base_id);
            if evidence_incomplete && !self.policy.delete_unverified {
                debug!(target: "lance::dataset::cleanup",
                    base_id,
                    "Retaining unverified index directories: an expired group object on this base is missing"
                );
            }
            let store = self.dataset.storage(Some(base_id)).await?;
            let root = self.dataset.index_dir_for_base(Some(base_id))?;
            let entries = match store.read_dir(root.clone()).await {
                Ok(entries) => entries,
                Err(lance_io::storage::Error::NotFound { .. }) => continue,
                Err(error) => return Err(error.into()),
            };
            for name in entries {
                if uuid::Uuid::parse_str(&name).is_err() {
                    continue;
                }
                if is_retained(&base_id, &name) {
                    continue;
                }
                let prefix = root.clone().join(name.clone());
                let mut files = Vec::new();
                let mut stream = store.list(Some(&prefix));
                while let Some(item) = stream.next().await {
                    match item {
                        Ok(meta) => files.push(meta),
                        Err(lance_io::storage::Error::NotFound { .. }) => break,
                        Err(error) => return Err(error.into()),
                    }
                }
                let verified_index = is_known_index(&base_id, &name);
                if !verified_index {
                    if evidence_incomplete && !self.policy.delete_unverified {
                        continue;
                    }
                    // Without manifest evidence, require an index-only shape
                    // and the unverified-retention check so preassigned data
                    // file directories and Blob sidecars survive.
                    let index_only = !files.is_empty()
                        && files
                            .iter()
                            .all(|meta| meta.location.extension() == Some("idx"));
                    if !index_only {
                        debug!(target: "lance::dataset::cleanup",
                            path = %prefix,
                            "Preserving UUID-named entry on a data-only base: no manifest identifies it as an index and its contents are not index-only"
                        );
                        continue;
                    }
                    let maybe_in_progress = !self.policy.delete_unverified
                        && files
                            .iter()
                            .any(|meta| meta.last_modified >= verification_threshold);
                    if maybe_in_progress {
                        continue;
                    }
                }
                let pinned = {
                    let mut pinned = false;
                    for meta in &files {
                        if self
                            .tags
                            .protects_file(
                                &self.dataset.table_state.storage,
                                &meta.location,
                                Some(meta.size),
                            )
                            .await?
                        {
                            pinned = true;
                            break;
                        }
                    }
                    pinned
                };
                if pinned {
                    continue;
                }
                if deletes_files {
                    if let Some(execution) = &self.delete_execution {
                        execution.check().await?;
                    }
                    match store.remove_dir_all(prefix.clone()).await {
                        Ok(()) => {}
                        Err(lance_io::storage::Error::NotFound { .. }) => continue,
                        Err(error) => return Err(error.into()),
                    }
                }
                for meta in files {
                    let file = CleanupFile {
                        path: meta.location,
                        kind: CleanupFileKind::Index,
                        unverified: !verified_index,
                        size_bytes: meta.size,
                    };
                    cleanup_result.lock().unwrap().record_file(
                        &file,
                        candidate_file_limit,
                        self.track_removed_manifests,
                    );
                }
            }
        }
        Ok(())
    }

    pub(super) fn delete_state(
        &self,
        inspection: &CleanupInspection,
        unresolved_local_reference: bool,
    ) -> Result<DeleteState> {
        // The base sweeps run for every data-only base, so they must only run
        // with retained group/index references collected from every manifest.
        // A distributed finalizer's partial inspection fails closed here,
        // before any stage deletes a file.
        self.ensure_base_reference_tracking(
            &inspection.referenced_files,
            &inspection.verified_files,
        )?;
        let cleanup_result = Mutex::new(CleanupRunResult {
            unresolved_local_reference,
            mem_wal_blobs_orphan_gc_skipped: inspection.mem_wal_skip_blobs_orphan_gc,
            ..Default::default()
        });
        let deletes_files = self.action.deletes_files();
        let removes_empty_dirs = !inspection.skip_empty_dir_prune
            && matches!(
                self.dataset.table_state.storage.scheme(),
                "file" | "file+uring" | "file+direct" | "file-object-store"
            );
        let indices_dir = self.dataset.indices_dir();
        let data_dir = self.dataset.data_dir();
        let retained_index_dirs = inspection
            .referenced_files
            .index_uuids
            .iter()
            .map(|uuid| indices_dir.clone().join(uuid.as_str()))
            .collect::<HashSet<_>>();
        let index_dirs_to_remove = Mutex::new(HashSet::new());
        // Sidecar directories inherit their parent data file's retention, even if empty.
        let retained_data_dirs = if deletes_files && removes_empty_dirs {
            inspection
                .referenced_files
                .sidecar_directories(&self.dataset.table_state.base)?
        } else {
            HashSet::new()
        };
        let data_dirs_to_remove = Mutex::new(HashSet::new());
        // Versions whose manifest could not be deleted. Their store records must
        // survive with them: a record outliving its manifest is retired by the next
        // cleanup, but a manifest outliving its record is a lost version.
        let undeleted_manifest_versions = Mutex::new(HashSet::new());

        Ok(DeleteState {
            cleanup_result,
            removes_empty_dirs,
            indices_dir,
            data_dir,
            retained_index_dirs,
            index_dirs_to_remove,
            retained_data_dirs,
            data_dirs_to_remove,
            undeleted_manifest_versions,
        })
    }

    pub(super) async fn local_staging_files(
        &self,
        verification_threshold: DateTime<Utc>,
        mem_wal_blobs_watermark: Option<DateTime<Utc>>,
        mem_wal_skip_blobs_orphan_gc: bool,
    ) -> Result<stream::BoxStream<'_, Result<CleanupFile>>> {
        let data_dir = self.dataset.data_dir();
        let blobs_dir = self.dataset.table_state.base.clone().join("_blobs");
        let mut local_staging_roots = vec![
            (
                self.dataset.versions_dir(),
                CleanupFileKind::TemporaryManifest,
            ),
            (
                self.dataset.transactions_dir(),
                CleanupFileKind::Transaction,
            ),
            (self.dataset.data_dir(), CleanupFileKind::Data),
            (
                self.dataset.table_state.base.clone().join("_blobs"),
                CleanupFileKind::Data,
            ),
            (self.dataset.indices_dir(), CleanupFileKind::Index),
            (
                self.dataset
                    .table_state
                    .base
                    .clone()
                    .join("_column_manifests"),
                CleanupFileKind::GroupManifest,
            ),
            (self.dataset.deletions_dir(), CleanupFileKind::Deletion),
            (
                self.dataset.table_state.base.clone().join("_fri"),
                CleanupFileKind::Index,
            ),
            // Refs do not have a dedicated cleanup accounting kind.
            (
                self.dataset.table_state.base.clone().join(REFS_DIR),
                CleanupFileKind::Data,
            ),
        ];
        if self.fast_path {
            local_staging_roots.clear();
        } else {
            if self.inventory.is_some() {
                local_staging_roots.retain(|(dir, _)| dir != &data_dir && dir != &blobs_dir);
            }
            if mem_wal_skip_blobs_orphan_gc {
                local_staging_roots.retain(|(dir, _)| dir != &blobs_dir);
            }
        }
        // Avoid listing every dataset root on remote stores that cannot expose
        // hidden local staging files.
        if !self.fast_path
            && (self.dataset.table_state.storage.is_local()
                || self.dataset.table_state.storage.scheme() == "file-object-store")
        {
            for name in self
                .dataset
                .table_state
                .storage
                .read_dir(self.dataset.table_state.base.clone())
                .await?
            {
                if is_mem_wal_dir_name(&name) {
                    local_staging_roots.push((
                        self.dataset.table_state.base.clone().join(name),
                        CleanupFileKind::Index,
                    ));
                }
            }
        }
        let local_staging_files = stream::iter(local_staging_roots)
            .flat_map(move |(dir, kind)| {
                let is_blobs = dir == blobs_dir;
                self.dataset
                    .table_state
                    .storage
                    .read_local_staging_files(&dir)
                    .try_filter_map(move |meta| {
                        let protected = is_blobs
                            && super::mem_wal::MemWalBlobsGuard::protects_blob(
                                mem_wal_blobs_watermark,
                                mem_wal_skip_blobs_orphan_gc,
                                meta.last_modified,
                            );
                        let can_remove = !protected
                            && (self.policy.delete_unverified
                                || meta.last_modified < verification_threshold);
                        future::ready(Ok(can_remove.then_some(CleanupFile {
                            path: meta.location,
                            kind,
                            unverified: true,
                            size_bytes: meta.size,
                        })))
                    })
            })
            .map_err(Error::from)
            .boxed();

        Ok(local_staging_files)
    }

    pub(super) async fn in_data_scope(
        &self,
        path: &Path,
        data_dir: &Path,
        blobs_dir: &Path,
    ) -> Result<bool> {
        let base = &self.dataset.table_state.base;
        if !path.prefix_matches(data_dir) && !path.prefix_matches(blobs_dir) {
            return Ok(false);
        }
        let store = &self.dataset.table_state.storage;
        if is_local_scheme(store.scheme())
            && !super::inventory::is_local_table_entry(store, base, path).await?
        {
            return Ok(false);
        }
        // Inventory admission already excluded young objects. Fast-path
        // candidates are verified by expired manifests.

        Ok(true)
    }

    pub(super) async fn listed_payload_key(
        &self,
        file: &CleanupFile,
        local_root: &OnceCell<Option<PathBuf>>,
    ) -> Result<Option<String>> {
        let store = &self.dataset.table_state.storage;
        let Some(key) = super::managed_blobs::payload_key(store, &file.path).await? else {
            return Ok(None);
        };
        if is_local_scheme(store.scheme()) {
            // Never unlink through a directory alias, including one outside the dataset.
            let base = &self.dataset.table_state.base;
            let Some(root) = local_root
                .get_or_try_init(|| store.canonicalize_local_path(base))
                .await?
            else {
                return Ok(None);
            };
            if root.join(remove_prefix(&file.path, base).as_ref()) != std::path::Path::new(&key) {
                return Ok(None);
            }
        }

        Ok(Some(key))
    }

    pub(super) fn maybe_in_progress(
        &self,
        last_modified: DateTime<Utc>,
        threshold: DateTime<Utc>,
    ) -> bool {
        self.fast_path || (!self.policy.delete_unverified && last_modified >= threshold)
    }

    pub(super) fn maybe_in_progress_for_blobs(
        &self,
        last_modified: DateTime<Utc>,
        threshold: DateTime<Utc>,
        mem_wal_watermark: Option<DateTime<Utc>>,
        mem_wal_skip_orphan_gc: bool,
    ) -> bool {
        super::mem_wal::MemWalBlobsGuard::protects_blob(
            mem_wal_watermark,
            mem_wal_skip_orphan_gc,
            last_modified,
        ) || self.maybe_in_progress(last_modified, threshold)
    }

    /// Whether MemWAL protection keeps `path`, a `_blobs/` object an expired
    /// manifest may verify. Reads its `last_modified` when the caller has
    /// none and the guard needs it; `None` if the object is already gone.
    pub(super) async fn vetoes_verified_blob(
        &self,
        path: &Path,
        last_modified: Option<DateTime<Utc>>,
        inspection: &CleanupInspection,
    ) -> Result<Option<bool>> {
        let dir_id = inspection.inspected_mem_wal_dir_id.as_deref();
        let skip = inspection.mem_wal_skip_blobs_orphan_gc;
        if dir_id.is_none() || skip {
            return Ok(Some(skip));
        }
        let last_modified = match last_modified {
            Some(ts) => ts,
            None => match self.dataset.table_state.storage.stat(path).await {
                Ok(meta) => meta.last_modified,
                Err(lance_io::storage::Error::NotFound { .. }) => return Ok(None),
                Err(error) => {
                    return Err(Error::io(format!(
                        "failed to read last_modified of {path} for MemWAL blob protection: {error}"
                    )));
                }
            },
        };
        Ok(Some(super::mem_wal::MemWalBlobsGuard::vetoes_verified(
            dir_id,
            inspection.mem_wal_blobs_watermark,
            skip,
            last_modified,
        )))
    }

    pub(super) fn classify_path(&self, path: &Path) -> Option<ListedFile> {
        let relative_path = self.relative_listing_path(path);
        ListedFile::classify(&relative_path)
    }
    fn relative_listing_path(&self, path: &Path) -> Path {
        let relative_path = remove_prefix(path, &self.dataset.table_state.base);
        let store = &self.dataset.table_state.storage;
        if (self.fast_path || self.inventory.is_some())
            && store.uses_opendal_path_encoding()
            && relative_path.prefix_matches(&Path::from("data"))
        {
            // Compare adopted sidecars with producers in the same spelling as LIST.
            Path::from(store.object_key(&relative_path).as_ref())
        } else {
            relative_path
        }
    }

    pub(super) async fn delete_unreferenced_files(
        &self,
        mut inspection: CleanupInspection,
        verification_threshold: DateTime<Utc>,
    ) -> Result<CleanupRunResult> {
        let collect_frag_reuse_maps = !inspection.skip_frag_reuse_gc
            && self.resolve_frag_reuse_map_ids(&mut inspection).await;
        if inspection.skip_local_data_gc {
            warn!(target: "lance::dataset::cleanup", "Skipping local data garbage collection because a retained base is unresolved");
        }
        debug!(target: "lance::dataset::cleanup", summary_hits = inspection.summary_hits, summary_fallbacks = inspection.summary_fallbacks, "managed blob summary reads");
        inspection.managed_scans.clear();
        inspection.file_summaries.clear();
        let mut payloads = std::mem::take(&mut *inspection.payloads.lock().await);
        let inspection = inspection;
        let state = self.delete_state(&inspection, payloads.unresolved_local_reference)?;
        let data_dir = self.dataset.data_dir();
        let blobs_dir = self.dataset.table_state.base.clone().join("_blobs");
        let local_data_references = OnceCell::new();
        let local_sidecar_references = OnceCell::new();

        // Build stream for a managed subtree
        let build_listing_stream = |dir: Path, unmodified_since| {
            let inspection_ref = &inspection;
            let local_data_references = &local_data_references;
            let local_sidecar_references = &local_sidecar_references;
            let is_blobs = dir == blobs_dir;
            self.dataset
                .table_state
                .storage
                .list_with_options(
                    Some(&dir),
                    ListOptions::default().with_unmodified_since(unmodified_since),
                )
                // A directory that does not exist contributes no candidates.
                // Collapse that into a `None` item instead of rebuilding the
                // stream type, so the common path stays a plain `map` over the
                // listing.
                .map(|result| match result {
                    Ok(obj_meta) => Ok(Some(obj_meta)),
                    Err(lance_io::storage::Error::NotFound { .. }) => Ok(None),
                    Err(error) => Err(Error::from(error)),
                })
                // No per-object `stream::once(..).boxed()`: that boxes and
                // heap-allocates once per listed object, which on a table with
                // millions of files dominates the listing phase.
                .try_filter_map(move |obj_meta| async move {
                    let Some(obj_meta) = obj_meta else {
                        return Ok(None);
                    };
                    telemetry::record_listed_object();
                    // If a file is new-ish then it might be part of an ongoing operation and so we only
                    // delete it if we can verify it is part of an old version.
                    let (maybe_in_progress, guarded) = if is_blobs {
                        (
                            self.maybe_in_progress_for_blobs(
                                obj_meta.last_modified,
                                verification_threshold,
                                inspection_ref.mem_wal_blobs_watermark,
                                inspection_ref.mem_wal_skip_blobs_orphan_gc,
                            ),
                            super::mem_wal::MemWalBlobsGuard::vetoes_verified(
                                inspection_ref.inspected_mem_wal_dir_id.as_deref(),
                                inspection_ref.mem_wal_blobs_watermark,
                                inspection_ref.mem_wal_skip_blobs_orphan_gc,
                                obj_meta.last_modified,
                            ),
                        )
                    } else {
                        (
                            self.maybe_in_progress(obj_meta.last_modified, verification_threshold),
                            false,
                        )
                    };
                    self.cleanup_file_if_not_referenced(
                        obj_meta.location,
                        obj_meta.size,
                        maybe_in_progress,
                        inspection_ref,
                        local_data_references,
                        local_sidecar_references,
                    )
                    .await
                    .map(|file| file.map(|file| (file, maybe_in_progress, guarded)))
                })
                .boxed()
        };

        // Restrict scanning to Lance-managed subtrees for safety and performance.
        // Drop the retained-manifest cutoff when a sparse retain (e.g. a tag)
        // would hide files that belong to newer deleted versions. See
        // [`CleanupInspection::listing_unmodified_since`].
        // Files owned by no manifest, such as those of a failed commit, can be
        // newer than the retained manifest floor. List through the run's
        // verification threshold to include unverified files that were already
        // old enough at the start, or list everything when the caller explicitly
        // permits deleting unverified files.
        let unmodified_since = if self.policy.delete_unverified {
            None
        } else {
            CleanupInspection::listing_unmodified_since(
                inspection.earliest_retained_manifest_time,
                inspection.latest_deleted_manifest_time,
            )
            .map(|cutoff| cutoff.max(verification_threshold))
        };
        let mut streams = vec![
            build_listing_stream(self.dataset.versions_dir(), None),
            build_listing_stream(self.dataset.transactions_dir(), unmodified_since),
            // Index UUIDs from manifests being removed are proof that their files are
            // safe to delete. Scan every index artifact while that proof is available;
            // a retained-manifest cutoff can otherwise skip newer artifacts and lose
            // the proof when the old manifests are removed by this cleanup pass.
            build_listing_stream(self.dataset.indices_dir(), None),
            build_listing_stream(
                self.dataset
                    .table_state
                    .base
                    .clone()
                    .join("_column_manifests"),
                None,
            ),
            build_listing_stream(self.dataset.deletions_dir(), unmodified_since),
        ];
        if collect_frag_reuse_maps {
            // Stable-partition row maps, referenced by map id from tagged FRI
            // entries. Like `_indices/`, scanned without a cutoff: references
            // from manifests removed by this pass are proof of deletability.
            // A dataset without a `_fri/` directory yields an empty stream.
            streams.push(build_listing_stream(
                self.dataset.table_state.base.clone().join("_fri"),
                None,
            ));
        }
        let mut unreferenced_files = stream::select_all(streams);

        // Both roots can contain payloads. Finish the join before the first delete.
        let base = &self.dataset.table_state.base;
        let data = if self.fast_path || self.inventory.is_some() {
            let source = if let Some(inventory) = &self.inventory {
                inventory
                    .entries(self.unverified_min_age, self.discovery_start, &mut payloads)
                    .await?
            } else {
                let expired = &inspection.verified_files;
                let files = expired
                    .data_paths
                    .iter()
                    .filter(|(path, _)| !inspection.referenced_files.data_paths.contains_key(*path))
                    .map(move |(relative, &size_bytes)| {
                        let mut path = base.clone();
                        path.extend(relative.parts());
                        Ok((
                            CleanupFile {
                                path,
                                size_bytes,
                                kind: CleanupFileKind::Data,
                                unverified: false,
                            },
                            None,
                        ))
                    });
                std::mem::take(&mut payloads.expired)
                    .stream()
                    .map_ok(|file| (file, None))
                    .chain(stream::iter(files))
                    .boxed()
            };
            let (data_dir, blobs_dir) = (&data_dir, &blobs_dir);
            let inspection = &inspection;
            let local_data_references = &local_data_references;
            let local_sidecar_references = &local_sidecar_references;
            source
                .try_filter_map(move |(file, last_modified)| async move {
                    if !self.in_data_scope(&file.path, data_dir, blobs_dir).await? {
                        return Ok(None);
                    }
                    let is_blob = file.path.prefix_matches(blobs_dir);
                    let young = if self.inventory.is_some() && is_blob {
                        last_modified.is_none_or(|ts| {
                            super::mem_wal::MemWalBlobsGuard::protects_blob(
                                inspection.mem_wal_blobs_watermark,
                                inspection.mem_wal_skip_blobs_orphan_gc,
                                ts,
                            )
                        })
                    } else {
                        false
                    };
                    let guarded = if is_blob {
                        let Some(guarded) = self
                            .vetoes_verified_blob(&file.path, last_modified, inspection)
                            .await?
                        else {
                            return Ok(None);
                        };
                        guarded
                    } else {
                        false
                    };
                    let candidate = self
                        .cleanup_file_if_not_referenced(
                            file.path,
                            file.size_bytes,
                            young,
                            inspection,
                            local_data_references,
                            local_sidecar_references,
                        )
                        .await?;
                    Ok(candidate.map(|mut candidate| {
                        if self.fast_path {
                            candidate.unverified = false;
                        }
                        (candidate, young, guarded)
                    }))
                })
                .boxed()
        } else {
            stream::select(
                build_listing_stream(data_dir.clone(), unmodified_since),
                build_listing_stream(blobs_dir.clone(), unmodified_since),
            )
            .boxed()
        };
        // Start the other listings concurrently, but bound the auxiliary
        // lookahead while waiting for the payload barrier.
        let mut data = stream::select(
            data,
            unreferenced_files.by_ref().take(BULK_DELETE_BATCH_FILES),
        );
        let mut descriptors = super::external_merge::DescriptorQueue::default();
        let mut lookahead = Vec::new();
        let local_root = OnceCell::new();
        while let Some((file, young, guarded)) = data.try_next().await? {
            if file.kind == CleanupFileKind::Data
                && matches!(file.path.extension(), Some("blob" | "payload"))
            {
                if payloads.unresolved_local_reference {
                    continue;
                }
                let Some(key) = self.listed_payload_key(&file, &local_root).await? else {
                    continue;
                };
                payloads.list(key, file, young, guarded).await?;
            } else if file.kind == CleanupFileKind::Data {
                descriptors.push(file, &mut payloads).await?;
            } else {
                lookahead.push(file);
            }
        }
        drop(data);
        #[cfg(test)]
        if self.phase_barrier.is_some()
            && self.dataset.manifest.branch.is_some()
            && let Ok(ready) = super::tests::FAIL_CHILD_SPILL.try_with(Arc::clone)
        {
            ready.notified().await;
            payloads.corrupt_spill().await?;
        }
        let (stats, payloads) = payloads.candidates().await?;
        debug!(target: "lance::dataset::cleanup", spill_bytes = stats.spill_bytes_written, peak_open_fds = stats.peak_open_fds, partitions_spilled = stats.partitions_spilled, "managed payload merge");
        // LocalFileSystem hides its staging files from object listings. They can
        // never be referenced, even inside a retained index or blob directory.
        // Scan without the retained-manifest cutoff: an orphan can be newer than
        // every retained manifest and still age past the unverified threshold.
        let local_staging_files = self
            .local_staging_files(
                verification_threshold,
                inspection.mem_wal_blobs_watermark,
                inspection.mem_wal_skip_blobs_orphan_gc,
            )
            .await?;
        let manifest_files = stream::iter(&inspection.old_manifests)
            .map(|(path, expired)| async move {
                let size_bytes = if self.fast_path {
                    expired.size_bytes.unwrap_or_default()
                } else {
                    expired_manifest_size(
                        &self.dataset.table_state.storage,
                        path,
                        expired.size_bytes,
                    )
                    .await?
                };
                Ok::<CleanupFile, Error>(CleanupFile {
                    path: path.clone(),
                    kind: CleanupFileKind::Manifest,
                    unverified: false,
                    size_bytes,
                })
            })
            .buffer_unordered(self.dataset.table_state.storage.io_parallelism())
            .boxed();

        let auxiliary = descriptors
            .stream()
            .chain(stream::iter(lookahead.into_iter().map(Ok)))
            .chain(unreferenced_files.map_ok(|(file, _, _)| file))
            .chain(local_staging_files)
            .boxed();
        for (step, all_files) in [
            (DeleteStep::Payloads, payloads),
            (DeleteStep::DescriptorsAndAux, auxiliary),
            (DeleteStep::Manifests, manifest_files),
        ] {
            let _phase = self
                .action
                .deletes_files()
                .then(|| telemetry::PhaseTimer::start(step.name()));
            if !self
                .delete_stage(&state, &inspection, step, all_files, verification_threshold)
                .await?
            {
                return Ok(state.cleanup_result.into_inner().unwrap());
            }
        }
        self.forget_versions(&state, &inspection).await?;
        let result = self.finish_deletion(state, verification_threshold).await?;
        if self.action.deletes_files() {
            self.invalidate_stale_version_caches(&inspection).await;
        }
        Ok(result)
    }

    // False denotes an empty managed-namespace sweep. It must not prune directories.
    pub(super) async fn delete_stage(
        &self,
        state: &DeleteState,
        inspection: &CleanupInspection,
        step: DeleteStep,
        all_files: stream::BoxStream<'_, Result<CleanupFile>>,
        verification_threshold: DateTime<Utc>,
    ) -> Result<bool> {
        let DeleteState {
            cleanup_result,
            removes_empty_dirs,
            indices_dir,
            data_dir,
            data_dirs_to_remove,
            index_dirs_to_remove,
            retained_data_dirs,
            undeleted_manifest_versions,
            ..
        } = state;
        let removes_empty_dirs = *removes_empty_dirs;
        let deletes_files = self.action.deletes_files();
        let candidate_file_limit = self.action.candidate_file_limit();
        let store = &self.dataset.table_state.storage;
        if let Some(execution) = &self.delete_execution {
            execution.check().await?;
        }
        let started = std::time::Instant::now();
        let before = cleanup_result.lock().unwrap().deleted_files;
        let payload_limit = matches!(step, DeleteStep::Payloads)
            .then_some(self.max_isolated_payload_delete_failures);
        let all_files = all_files.try_filter_map(|file| async move {
            let pinned = self
                .tags
                .protects_file(store, &file.path, Some(file.size_bytes))
                .await?;
            if pinned
                && self
                    .delete_execution
                    .as_ref()
                    .is_some_and(|execution| execution.fence.is_some())
                && let Some(expired) = inspection.old_manifests.get(&file.path)
            {
                undeleted_manifest_versions
                    .lock()
                    .map_err(|e| Error::internal(e.to_string()))?
                    .insert(expired.version);
            }
            Ok((!pinned).then_some(file))
        });
        // Even an apparent orphan may belong to a version missing from the
        // storage listing. Preserve no-ops and participate in every cascade barrier.
        if deletes_files && let Err(error) = ensure_storage_cleanup_supported(self.dataset) {
            let mut files = std::pin::pin!(all_files);
            if self.phase_barrier.is_some()
                || !inspection.retired_records.is_empty()
                || files.try_next().await?.is_some()
            {
                return Err(error);
            }
            if matches!(step, DeleteStep::Manifests) {
                return Ok(false);
            }
            return Ok(true);
        }
        let all_files_to_remove = all_files.map(|file| -> Result<CleanupFile> {
                let file = file?;
                if deletes_files {
                    let mode = if file.unverified {
                        AUDIT_MODE_DELETE_UNVERIFIED
                    } else {
                        AUDIT_MODE_DELETE
                    };
                    let path_str = file.path.as_ref();
                    match file.kind {
                        CleanupFileKind::Manifest | CleanupFileKind::GroupManifest => {
                            info!(target: TRACE_FILE_AUDIT, mode=AUDIT_MODE_DELETE, r#type=AUDIT_TYPE_MANIFEST, path = path_str);
                        }
                        CleanupFileKind::Data => {
                            info!(target: TRACE_FILE_AUDIT, mode=mode, r#type=AUDIT_TYPE_DATA, path = path_str);
                        }
                        CleanupFileKind::Deletion => {
                            info!(target: TRACE_FILE_AUDIT, mode=mode, r#type=AUDIT_TYPE_DELETION, path = path_str);
                        }
                        CleanupFileKind::Index => {
                            info!(target: TRACE_FILE_AUDIT, mode=mode, r#type=AUDIT_TYPE_INDEX, path = path_str);
                        }
                        CleanupFileKind::Transaction | CleanupFileKind::TemporaryManifest => {}
                    }
                }
                if deletes_files
                    && removes_empty_dirs
                    && matches!(file.kind, CleanupFileKind::Index | CleanupFileKind::Data)
                {
                    let (root, dirs_to_remove) = if matches!(file.kind, CleanupFileKind::Index) {
                        (indices_dir, index_dirs_to_remove)
                    } else {
                        (data_dir, data_dirs_to_remove)
                    };
                    let mut parent = file.path.parent();
                    let mut dirs = dirs_to_remove.lock().map_err(|error| {
                        Error::internal(format!("Failed to lock cleanup directory candidates: {error}"))
                    })?;
                    while let Some(dir_path) = parent {
                        if dir_path == *root || !dir_path.prefix_matches(root) {
                            break;
                        }
                        dirs.insert(dir_path.clone());
                        parent = dir_path.parent();
                    }
                }
                if self.fast_path && file.kind == CleanupFileKind::Data {
                    telemetry::record_fast_path_candidate();
                }
                telemetry::record_candidate(file.kind);
                Ok(file)
            });

        if deletes_files {
            let execution = self
                .delete_execution
                .clone()
                .expect("execute requires a deletion context");
            // Deleting here rather than through `remove_stream` keeps each outcome
            // attached to its file, which is what lets the stats below count what was
            // actually removed instead of what was merely attempted. Candidates are
            // processed in batches sized so each concurrent slot hands the store one
            // bulk request's worth of paths.
            let store = self.dataset.table_state.storage.as_ref();
            let concurrency = execution.concurrency.max(1);
            let batch_size = concurrency.min(64) * BULK_DELETE_BATCH_FILES;
            // Grow on demand for small sweeps.
            let mut files = std::pin::pin!(all_files_to_remove);
            let mut barrier = self.phase_barrier.as_ref();
            let mut is_exhausted = false;
            while !is_exhausted {
                let mut chunk = Vec::new();
                while chunk.len() < batch_size {
                    let Some(file) = files.try_next().await? else {
                        is_exhausted = true;
                        break;
                    };
                    chunk.push(file);
                }
                // Poll the merge and tag checks for the first batch before
                // releasing any branch, including when this step is empty.
                if let Some(barrier) = barrier.take() {
                    #[cfg(test)]
                    if self.dataset.manifest.branch.is_none() {
                        let _ = super::tests::FAIL_CHILD_PLAN.try_with(|ready| ready.notify_one());
                        let _ = super::tests::FAIL_CHILD_SPILL.try_with(|ready| ready.notify_one());
                    }
                    barrier.wait().await;
                }
                if chunk.is_empty() {
                    break;
                }
                Self::delete_chunk(
                    chunk,
                    store,
                    Arc::clone(&execution),
                    concurrency,
                    &inspection.old_manifests,
                    cleanup_result,
                    undeleted_manifest_versions,
                    candidate_file_limit,
                    self.track_removed_manifests,
                    payload_limit,
                )
                .await?;
                if execution.fence.is_none()
                    && data_dirs_to_remove.lock().unwrap().len() >= BULK_DELETE_BATCH_FILES
                {
                    let mut dirs = std::mem::take(&mut *data_dirs_to_remove.lock().unwrap());
                    dirs.retain(|dir| !retained_data_dirs.contains(dir));
                    execution.check().await?;
                    if let Err(error) = store.prune_empty_children(data_dir.clone(), dirs).await {
                        warn!(target: "lance::dataset::cleanup", %error, "Failed to prune empty sidecar directories");
                    }
                }
            }

            debug!(target: "lance::dataset::cleanup", step = step.name(), deleted = cleanup_result.lock().unwrap().deleted_files - before, duration_ms = started.elapsed().as_millis(), "cleanup delete step");
        } else {
            all_files_to_remove
                .try_for_each(|file| {
                    cleanup_result.lock().unwrap().record_file(
                        &file,
                        candidate_file_limit,
                        self.track_removed_manifests,
                    );
                    future::ready(Ok(()))
                })
                .await?;
        }

        // Base-scoped group objects are part of the same managed namespace as
        // root `_column_manifests` and `_indices`: Explain reports the same
        // candidates Execute deletes, with age, tag protection and fence
        // checks applied. A partial inspection (distributed finalizer) fails
        // closed inside these sweeps instead of treating missing retained
        // references as "nothing is retained".
        if matches!(step, DeleteStep::Manifests) {
            self.cleanup_unreferenced_group_indexes(
                inspection,
                verification_threshold,
                cleanup_result,
            )
            .await?;
            self.cleanup_unreferenced_group_manifests(
                inspection,
                verification_threshold,
                cleanup_result,
            )
            .await?;
        }

        Ok(true)
    }

    pub(super) async fn forget_versions(
        &self,
        state: &DeleteState,
        inspection: &CleanupInspection,
    ) -> Result<()> {
        if self.action.deletes_files()
            && let Some(execution) = &self.delete_execution
        {
            let undeleted = state.undeleted_manifest_versions.lock().unwrap().clone();
            for (version, identity) in &inspection.retired_records {
                if !undeleted.contains(version) {
                    execution.check().await?;
                    self.dataset
                        .table_state
                        .commit_handler
                        .forget_version(&self.dataset.table_state.base, *version, identity)
                        .await?;
                }
            }
        }
        Ok(())
    }

    pub(super) async fn finish_deletion(
        &self,
        state: DeleteState,
        verification_threshold: DateTime<Utc>,
    ) -> Result<CleanupRunResult> {
        let DeleteState {
            cleanup_result,
            removes_empty_dirs,
            indices_dir,
            data_dir,
            data_dirs_to_remove,
            index_dirs_to_remove,
            retained_data_dirs,
            retained_index_dirs,
            ..
        } = state;
        let deletes_files = self.action.deletes_files();
        let store = &self.dataset.table_state.storage;
        if deletes_files
            && removes_empty_dirs
            && let Some(execution) = &self.delete_execution
        {
            for (root, retained_dirs, dirs_to_remove) in [
                (indices_dir, retained_index_dirs, index_dirs_to_remove),
                (data_dir, retained_data_dirs, data_dirs_to_remove),
            ] {
                let verified_dirs = dirs_to_remove.into_inner().map_err(|error| {
                    Error::internal(format!(
                        "Failed to read cleanup directory candidates: {error}"
                    ))
                })?;
                if (self.fast_path || self.inventory.is_some()) && root == self.dataset.data_dir() {
                    let mut dirs = verified_dirs;
                    dirs.retain(|dir| !retained_dirs.contains(dir));
                    execution.check().await?;
                    if let Err(error) = store.prune_empty_children(root, dirs).await {
                        warn!(target: "lance::dataset::cleanup", %error, "Failed to prune empty sidecar directories");
                    }
                    continue;
                }
                execution.check().await?;
                if let Err(error) = self
                    .dataset
                    .table_state
                    .storage
                    .remove_empty_dirs(
                        root.clone(),
                        retained_dirs,
                        verified_dirs,
                        (!self.policy.delete_unverified).then_some(verification_threshold),
                    )
                    .await
                {
                    warn!(target: "lance::dataset::cleanup",
                        path = root.as_ref(),
                        error = %error,
                        "Failed to remove empty cleanup directories"
                    );
                }
            }
        }
        let mut cleanup_result = cleanup_result.into_inner().unwrap();
        // The fast path skips listings, so its byte counts can come from managed
        // blob extents and manifests whose listed size was missing. The listing
        // path counts exact object sizes.
        cleanup_result.stats.bytes_removed_is_estimate = self.fast_path;
        if deletes_files {
            telemetry::record_removals(&cleanup_result.stats);
        }

        let span = Span::current();
        span.record("bytes_removed", cleanup_result.stats.bytes_removed);
        span.record(
            "data_files_removed",
            cleanup_result.stats.data_files_removed,
        );
        span.record(
            "transaction_files_removed",
            cleanup_result.stats.transaction_files_removed,
        );
        span.record(
            "index_files_removed",
            cleanup_result.stats.index_files_removed,
        );
        span.record(
            "deletion_files_removed",
            cleanup_result.stats.deletion_files_removed,
        );

        Ok(cleanup_result)
    }

    /// Deletes one batch of cleanup candidates.
    ///
    /// Manifests are deleted one at a time because a failed manifest delete must keep
    /// its commit-handler record; every other kind goes through the store's bulk
    /// delete, which providers may coalesce into a single request.
    #[allow(clippy::too_many_arguments)]
    async fn delete_chunk(
        chunk: Vec<CleanupFile>,
        store: &Storage,
        execution: Arc<DeleteExecution>,
        concurrency: usize,
        old_manifests: &HashMap<Path, ExpiredManifest>,
        cleanup_result: &Mutex<CleanupRunResult>,
        undeleted_manifest_versions: &Mutex<HashSet<u64>>,
        candidate_file_limit: Option<usize>,
        track_removed_manifests: bool,
        payload_limit: Option<u64>,
    ) -> Result<()> {
        let (manifests, bulk): (Vec<_>, Vec<_>) = chunk
            .into_iter()
            .partition(|file| matches!(file.kind, CleanupFileKind::Manifest));

        // Manifests always use a single-object delete so a failed delete keeps its
        // commit-handler record. Small batches do the same: one request per path is no
        // worse than a bulk request, and the per-path outcome is exact.
        let mut singles = manifests;
        let bulk = if payload_limit.is_none() && bulk.len() < BULK_DELETE_MIN_FILES {
            singles.extend(bulk);
            Vec::new()
        } else {
            bulk
        };

        stream::iter(singles)
            .map(|file| {
                let execution = Arc::clone(&execution);
                async move {
                    Self::delete_single_file(
                        file,
                        store,
                        &execution,
                        old_manifests,
                        cleanup_result,
                        undeleted_manifest_versions,
                        candidate_file_limit,
                        track_removed_manifests,
                    )
                    .await
                }
            })
            .buffer_unordered(concurrency)
            .try_collect::<Vec<_>>()
            .await?;

        if bulk.is_empty() {
            return Ok(());
        }

        // Split the chunk into bulk-request-sized sub-batches. The chunk is sized at
        // `concurrency * BULK_DELETE_BATCH_FILES`, so this yields at most `concurrency`
        // sub-batches.
        // A backend may split a stream into multiple requests without polling the caller again.
        let batch_size = if execution.fence.is_some() {
            1
        } else {
            BULK_DELETE_BATCH_FILES
        };
        let mut sub_batches = Vec::with_capacity(bulk.len().div_ceil(batch_size));
        let mut current = Vec::with_capacity(batch_size);
        for file in bulk {
            current.push(file);
            if current.len() == batch_size {
                sub_batches.push(std::mem::take(&mut current));
            }
        }
        if !current.is_empty() {
            sub_batches.push(current);
        }

        stream::iter(sub_batches)
            .map(|files| {
                let execution = Arc::clone(&execution);
                async move {
                    Self::delete_bulk_batch(
                        files,
                        store,
                        execution,
                        cleanup_result,
                        candidate_file_limit,
                        track_removed_manifests,
                        payload_limit,
                    )
                    .await
                }
            })
            .buffer_unordered(concurrency)
            .try_collect::<Vec<_>>()
            .await?;

        Ok(())
    }

    /// Deletes one candidate with a single-object delete.
    ///
    /// A manifest's precise outcome decides whether its commit-handler record may be
    /// retired, so manifests never go through the bulk path; small batches use this path
    /// too because it reports each outcome exactly.
    #[allow(clippy::too_many_arguments)]
    async fn delete_single_file(
        file: CleanupFile,
        store: &Storage,
        execution: &DeleteExecution,
        old_manifests: &HashMap<Path, ExpiredManifest>,
        cleanup_result: &Mutex<CleanupRunResult>,
        undeleted_manifest_versions: &Mutex<HashSet<u64>>,
        candidate_file_limit: Option<usize>,
        track_removed_manifests: bool,
    ) -> Result<()> {
        // Acquire concurrency before QPS so queued deletes cannot spend rate permits
        // early and then start together when a slot opens.
        let _permit = execution.permits.acquire().await.map_err(|error| {
            Error::invalid_input(format!("cleanup delete semaphore closed: {error}"))
        })?;
        if let Some(limiter) = &execution.limiter {
            let mut ticker = limiter.lock().await;
            ticker.tick().await;
        }
        execution.check().await?;
        telemetry::record_delete_request(1);
        let outcome = match store.delete(&file.path).await {
            Ok(()) => Ok(()),
            // Cleanup lists first and deletes after, so a concurrent writer or a
            // second cleanup can remove a path in between. Already gone is the
            // outcome we wanted.
            Err(lance_io::storage::Error::NotFound { .. }) => Ok(()),
            Err(error) => Err(error),
        };
        let mut result = cleanup_result.lock().unwrap();
        match outcome {
            Ok(()) => result.record_file(&file, candidate_file_limit, track_removed_manifests),
            // One transient failure must not discard a sweep over millions of objects.
            // The file stays, is not counted as removed, and the next run finds it again
            // by listing.
            Err(error) => {
                // Only the first is warned; a failing backend would otherwise emit a
                // line per object.
                if result.stats.failed_deletes == 0 {
                    warn!(target: "lance::dataset::cleanup", path = %file.path, error = %error,
                          "failed to delete file; continuing and counting it");
                } else {
                    debug!(target: "lance::dataset::cleanup", path = %file.path, error = %error, "failed to delete file");
                }
                result.stats.failed_deletes += 1;
                if let Some(expired) = old_manifests.get(&file.path) {
                    undeleted_manifest_versions
                        .lock()
                        .unwrap()
                        .insert(expired.version);
                }
            }
        }
        Ok(())
    }

    /// Deletes one sub-batch through the store's bulk delete and records each outcome.
    async fn delete_bulk_batch(
        files: Vec<CleanupFile>,
        store: &Storage,
        execution: Arc<DeleteExecution>,
        cleanup_result: &Mutex<CleanupRunResult>,
        candidate_file_limit: Option<usize>,
        track_removed_manifests: bool,
        payload_limit: Option<u64>,
    ) -> Result<()> {
        // One permit per bulk request keeps the shared delete concurrency bound across
        // branches; the store coalesces the paths into one or more requests.
        let _permit = execution.permits.acquire().await.map_err(|error| {
            Error::invalid_input(format!("cleanup delete semaphore closed: {error}"))
        })?;

        let mut pending: HashMap<Path, CleanupFile> = files
            .into_iter()
            .map(|file| (file.path.clone(), file))
            .collect();
        let paths = pending.keys().cloned().collect::<Vec<_>>();
        if execution.fence.is_some() {
            if let Some(limiter) = &execution.limiter {
                limiter.lock().await.tick().await;
            }
            execution.check().await?;
        }
        telemetry::record_delete_request(paths.len());

        // The bulk API consumes a `'static` stream. Feed it owned paths and apply the
        // path-rate limit as the store pulls them, so a batch cannot admit more paths
        // than the configured rate.
        let limiter_execution = Arc::clone(&execution);
        let locations = stream::iter(paths)
            .then(move |path| {
                let execution = Arc::clone(&limiter_execution);
                async move {
                    if execution.fence.is_none()
                        && let Some(limiter) = &execution.limiter
                    {
                        let mut ticker = limiter.lock().await;
                        ticker.tick().await;
                    }
                    Ok::<Path, lance_io::storage::Error>(path)
                }
            })
            .boxed();

        let mut results = store.delete_stream(locations);
        let mut errors_without_path = 0u64;
        let mut isolated_failures = 0u64;
        let mut first_error: Option<lance_io::storage::Error> = None;
        while let Some(outcome) = results.next().await {
            if payload_limit.is_some() {
                // Only a typed denial from a single-key operation proves isolation.
                // HTTP status errors (including 408/504) and opaque request failures
                // have no reliable per-key attribution, even for a one-key request.
                let (path, failed) = match &outcome {
                    Ok(path) => (path.clone(), false),
                    // S3 maps a request-level DeleteObjects 404 to NotFound with
                    // the joined keys as its path. A wrapped Lance NotFound loses
                    // that source, so even an exact path match is ambiguous.
                    Err(lance_io::storage::Error::NotFound { path, source })
                        if source.downcast_ref::<std::io::Error>().is_some_and(|e| {
                            e.kind() == std::io::ErrorKind::NotFound && e.get_ref().is_none()
                        }) =>
                    {
                        (Path::parse(path)?, false)
                    }
                    Err(lance_io::storage::Error::PermissionDenied { path, source })
                        if source.is::<lance_io::storage::DeletePermissionDenied>()
                            || source.downcast_ref::<std::io::Error>().is_some_and(|e| {
                                e.kind() == std::io::ErrorKind::PermissionDenied
                                    && e.get_ref().is_none()
                            }) =>
                    {
                        (Path::parse(path)?, true)
                    }
                    Err(error) => {
                        return Err(Error::Cleanup {
                            message: format!("payload batch delete failed: {error}"),
                        });
                    }
                };
                let file = pending.remove(&path).ok_or_else(|| Error::Cleanup {
                    message: format!("unexpected payload delete result for {path}"),
                })?;
                if failed {
                    isolated_failures += 1;
                    first_error = first_error.or_else(|| outcome.err());
                } else {
                    cleanup_result.lock().unwrap().record_file(
                        &file,
                        candidate_file_limit,
                        track_removed_manifests,
                    );
                }
                continue;
            }
            match outcome {
                Ok(path) => {
                    if let Some(file) = pending.remove(&path) {
                        cleanup_result.lock().unwrap().record_file(
                            &file,
                            candidate_file_limit,
                            track_removed_manifests,
                        );
                    }
                }
                Err(error) => {
                    // A path that is already gone is the outcome we wanted.
                    if let lance_io::storage::Error::NotFound { path, .. } = &error {
                        if let Ok(path) = Path::parse(path.as_str())
                            && let Some(file) = pending.remove(&path)
                        {
                            cleanup_result.lock().unwrap().record_file(
                                &file,
                                candidate_file_limit,
                                track_removed_manifests,
                            );
                        }
                        continue;
                    }
                    errors_without_path += 1;
                    if first_error.is_none() {
                        first_error = Some(error);
                    }
                }
            }
        }

        // A whole-request failure comes back as one error and leaves every path of the
        // request unresolved. Some stores also report per-path failures without the
        // path. Counting the unresolved candidates is conservative and never
        // under-counts failures.
        let failed = isolated_failures + (pending.len() as u64).max(errors_without_path);
        if failed > 0 {
            let mut result = cleanup_result.lock().unwrap();
            if let Some(limit) = payload_limit
                && (!pending.is_empty() || result.stats.failed_deletes + failed > limit)
            {
                return Err(Error::Cleanup {
                    message: format!(
                        "payload batch delete failed for {failed} keys: {first_error:?}"
                    ),
                });
            }
            if result.stats.failed_deletes == 0 {
                match &first_error {
                    Some(error) => warn!(target: "lance::dataset::cleanup",
                        count = failed,
                        error = %error,
                        "failed to delete files in a bulk delete; continuing and counting them"
                    ),
                    None => warn!(target: "lance::dataset::cleanup",
                        count = failed,
                        "failed to delete files in a bulk delete; some paths were not reported by the store"
                    ),
                }
            } else {
                debug!(target: "lance::dataset::cleanup", count = failed, "failed to delete files in a bulk delete");
            }
            result.stats.failed_deletes += failed;
        }

        Ok(())
    }

    pub(super) async fn cleanup_file_if_not_referenced(
        &self,
        path: Path,
        size_bytes: u64,
        maybe_in_progress: bool,
        inspection: &CleanupInspection,
        local_data_references: &OnceCell<Option<HashSet<PathBuf>>>,
        local_sidecar_references: &OnceCell<HashSet<PathBuf>>,
    ) -> Result<Option<CleanupFile>> {
        let relative_path = self.relative_listing_path(&path);
        let Some(file) = ListedFile::classify(&relative_path) else {
            return Ok(None);
        };
        if inspection.skip_local_data_gc
            && matches!(
                file.reference,
                FileReference::DataFile(_)
                    | FileReference::ManagedBlob(_)
                    | FileReference::BlobSidecar { .. }
            )
        {
            return Ok(None);
        }
        let is_referenced = match file.reference {
            // Bulk manifest enumeration may fall back to object listing, which
            // omits an external store's staging-shaped authoritative path.
            FileReference::StagingManifest { version } if !maybe_in_progress => {
                self.dataset
                    .table_state
                    .commit_handler
                    .is_manifest_path_authoritative(
                        &self.dataset.table_state.base,
                        version,
                        &path,
                        self.dataset.table_state.storage.as_ref(),
                    )
                    .await?
            }
            _ => inspection.referenced_files.contains(&file.reference),
        };
        let is_verified = inspection.verified_files.contains(&file.reference);
        // An expired root group object that is already missing leaves its
        // `_indices/<uuid>/` directories without evidence. Keep unverified
        // root index directories for this run unless the caller explicitly
        // opted into deleting unverified files (A1 fail-safe).
        let hold_unverified_index = !self.policy.delete_unverified
            && inspection.group_index_evidence_incomplete_root
            && !is_verified
            && matches!(file.reference, FileReference::IndexUuid(_));
        let FileVerdict::Delete { unverified } = FileVerdict::decide(
            is_referenced,
            is_verified,
            hold_unverified_index
                || (maybe_in_progress
                    && !matches!(
                        file.reference,
                        FileReference::ManagedBlob(_) | FileReference::BlobSidecar { .. }
                    )),
        ) else {
            return Ok(None);
        };
        let store = &self.dataset.table_state.storage;
        if is_local_scheme(store.scheme())
            && matches!(
                file.reference,
                FileReference::DataFile(_) | FileReference::BlobSidecar { .. }
            )
        {
            let Some(canonical_path) = store.canonicalize_local_path(&path).await? else {
                return Ok(None);
            };
            let data_dir = self.dataset.data_dir();
            let Some(canonical_dir) = self
                .canonical_local_data_dir
                .get_or_try_init(|| store.canonicalize_local_path(&data_dir))
                .await?
            else {
                return Ok(None);
            };
            // The local listing follows symlinks. Only delete the entry at its real
            // location within data/, so aliases cannot widen the cleanup scope or
            // cause the same file to be deleted twice.
            if relative_local_data_path(canonical_dir, &canonical_path)?.as_ref()
                != Some(&relative_path)
            {
                return Ok(None);
            }
            let retained = if matches!(file.reference, FileReference::DataFile(_)) {
                let Some(references) = local_data_references
                    .get_or_try_init(|| {
                        self.load_local_data_references(inspection, canonical_dir)
                            .boxed()
                    })
                    .await?
                else {
                    return Ok(None);
                };
                references.contains(&canonical_path)
            } else {
                // A sidecar directory can resolve independently of its .lance file.
                let directories = local_sidecar_references
                    .get_or_try_init(|| {
                        self.load_local_sidecar_references(inspection, canonical_dir)
                            .boxed()
                    })
                    .await?;
                canonical_path
                    .parent()
                    .is_some_and(|dir| directories.contains(dir))
            };
            if retained {
                return Ok(None);
            }
        }
        Ok(Some(CleanupFile {
            path,
            kind: file.kind,
            unverified,
            size_bytes,
        }))
    }
}
