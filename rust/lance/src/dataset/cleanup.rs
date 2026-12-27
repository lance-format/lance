// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! A task to clean up a lance dataset, removing files that are no longer
//! needed.
//!
//! Currently we try and be rather conservative about what we delete.
//!
//! The following types of files may be deleted by the cleanup function:
//!
//! * Old manifest files - If a manifest file is older than the threshold
//!   and is not the latest manifest then it will be deleted.
//! * Unreferenced data files - If a data file is not referenced by any
//!   fragment in a valid manifest file then it will be deleted.
//! * Unreferenced delete files - If a delete file is not referenced by
//!   any fragment in a valid manifest file then it will be deleted.
//! * Unreferenced transaction files - If a transaction file is not referenced
//!   by any valid manifest file then it will be deleted.
//! * Unreferenced index files - If an index file is not referenced by
//!   any valid manifest file then it will be deleted.
//! * Orphaned staging manifests - If a staging manifest is not recorded by
//!   the commit handler then it will be deleted after the unverified-file
//!   retention period.
//! * Local object-store staging files - Files ending in `#<digits>` left by
//!   interrupted writes are deleted after the unverified-file retention period.
//!
//! It is also difficult to distinguish between a data/tx/idx file which was
//! leftover from an abandoned transaction and a data file which is part
//! of an ongoing operation (both will look like unreferenced data files).
//!
//! If the file is referenced by at least one manifest (even if that manifest
//! is old and being deleted) then we assume it is not part of an ongoing
//! operation and can be safely deleted.
//!
//! If the data is not referenced by any manifest then we look at the age of
//! the file.  If the file is at least 7 days old then we assume it is probably
//! not part of any ongoing operation and we will delete it.
//!
//! Otherwise we will leave the file unless delete_unverified is set to true.
//! (which should only be done if the caller can guarantee there are no updates
//! happening at the same time)
//!
//! When a version policy expires a manifest that the listing shows was written
//! before that 7-day threshold, cleanup does not read it: every file it names is
//! older still, so the age rule already covers them. If copying or migrating a
//! manifest made it look older than a file it names, that file is kept until it
//! reaches the threshold itself.

mod branches;
mod cache_reclamation;
mod deletion;
pub mod distributed;
mod expiry;
mod external_merge;
mod file_verdict;
mod inspection;
mod inventory;
pub use inventory::{InventoryEntry, InventoryStream};
mod locations;
pub(super) use locations::is_local_scheme;
pub(super) use managed_blobs::payload_key;
mod managed_blobs;
mod mem_wal;
mod policy;
pub mod retention;
mod telemetry;

use branches::cascade_branch_task;
pub(crate) use deletion::calculate_duration;
use deletion::{create_delete_limiter, validate_delete_concurrency, validate_delete_rate_limit};
use expiry::VersionExpiry;
pub use external_merge::PayloadMergeConfig;
use inspection::ManifestBudget;
use managed_blobs::ManagedScanKey;
use policy::build_cleanup_operation;
use retention::validate_retention_policy;
pub use retention::{CleanupRule, RetentionPolicy, parse_cleanup_policy};

use super::version_retention::RetentionTags;
use crate::{Dataset, utils::temporal::utc_now};
use chrono::{DateTime, TimeDelta, Utc};
use futures::{FutureExt, TryStreamExt, stream::FuturesUnordered};
use lance_core::{
    Error, Result,
    utils::{
        tokio::get_num_compute_intensive_cpus,
        tracing::{DATASET_CLEANING_EVENT, TRACE_DATASET_EVENTS},
    },
};
use lance_io::storage::Path;
use lance_io::storage::Storage;
use lance_table::{
    format::{IndexMetadata, Manifest, is_detached_version},
    io::commit::{ManifestLocation, ManifestNamingScheme},
};
use std::{
    collections::{HashMap, HashSet, hash_map::Entry},
    path::PathBuf,
    sync::Arc,
    time::Duration,
};
use tokio::sync::{OnceCell, Semaphore};
use tracing::info;

#[derive(Clone, Debug, Default)]
struct ReferencedFiles {
    // A zero length means no manifest reported the file size.
    data_paths: HashMap<Path, u64>,
    sidecar_owners: HashSet<Path>,
    delete_paths: HashSet<Path>,
    tx_paths: HashSet<Path>,
    index_uuids: HashSet<String>,
    /// Group-owned index files per base (base id -> index UUIDs).
    group_index_uuids: HashMap<u32, HashSet<String>>,
    /// Group manifest paths per data-only base, relative to the base root
    /// (matching `ColumnManifestRef::manifest_path`).
    group_paths_by_base: HashMap<u32, HashSet<Path>>,
    /// Immutable column-group manifest objects (`_column_manifests/...`).
    group_paths: HashSet<Path>,
    /// True once the inspection populated `group_index_uuids` and
    /// `group_paths_by_base` from every manifest it inspected. A distributed
    /// finalizer builds a partial inspection (root index and sidecar
    /// references only), so base object sweeps must fail closed without this
    /// proof instead of treating empty retained maps as "nothing is retained".
    base_references_complete: bool,
    /// Stable-partition row-map ids (`_fri/<map_id>/`) referenced by tagged
    /// fragment-reuse-index entries. Resolved from
    /// [`CleanupInspection::frag_reuse_entries`] before deletion decisions.
    frag_reuse_map_ids: HashSet<String>,
}

/// Feature flag that marks a manifest as using the B column-group layout. It is
/// paired and sticky, so an empty B layout still counts as grouped.
const COLUMN_GROUP_LAYOUT_FLAG: u64 = lance_table::feature_flags::FLAG_COLUMN_GROUP_LAYOUT;

/// Whether `manifest` carries column-group state or registers a data-only
/// base. Both make base object cleanup depend on references
/// (`group_paths_by_base`, `group_index_uuids`) that are not part of the
/// distributed scan/reduce protocol.
///
/// A manifest with only dataset-root bases is excluded: base sweeps skip
/// those bases, so root listings remain the complete source of truth.
pub(super) fn manifest_uses_column_groups_or_bases(manifest: &Manifest) -> bool {
    !manifest.column_manifests.is_empty()
        || !manifest.schema_directory.is_empty()
        || (manifest.reader_feature_flags | manifest.writer_feature_flags)
            & COLUMN_GROUP_LAYOUT_FLAG
            != 0
        || manifest
            .base_paths
            .values()
            .any(|base| !base.is_dataset_root)
}

/// Fail closed before a distributed cleanup can delete anything from a table
/// whose base objects are not transported by the distributed protocol.
///
/// Distributed scan/reduce facts currently omit root `group_paths` and the
/// per-base `group_paths_by_base`/`group_index_uuids` maps. The finalizer
/// therefore cannot tell a live column-group manifest or base index directory
/// from an orphan, and its base sweeps would delete live objects. Rejecting
/// the plan/scan/execute entry keeps every object intact until group and base
/// references travel through the protocol.
pub(super) fn ensure_distributed_cleanup_supported(dataset: &Dataset) -> Result<()> {
    let manifest = &dataset.manifest;
    if !manifest_uses_column_groups_or_bases(manifest) {
        return Ok(());
    }
    let scope = if !manifest.column_manifests.is_empty() || !manifest.schema_directory.is_empty() {
        "column groups"
    } else {
        "data-only base paths"
    };
    Err(Error::not_supported(format!(
        "Distributed cleanup does not support datasets with {scope}: its scan/reduce protocol does not transport column-group or base object references, so the finalizer cannot distinguish live group manifests and base index directories from orphans. No objects were deleted; use single-node cleanup until base references are transported (dataset {})",
        dataset.table_state.uri
    )))
}

#[derive(Default)]
struct BaseDataReferences {
    directories: HashMap<u32, Path>,
    bases_with_different_path_encoding: HashMap<u32, Arc<Storage>>,
    local_external_data: Vec<((String, u32), LocalExternalData)>,
    skip_local_data_gc: bool,
}

#[derive(Clone, Debug)]
struct LocalExternalData {
    store: Arc<Storage>,
    paths: HashSet<Path>,
    sidecar_dirs: HashSet<Path>,
}

/// Cleanup counts only. An unresolved retained local reference skips managed
/// `.blob` and `.payload` deletion without counting a failed delete. Cleanup logs a
/// warning and increments `lance_cleanup_unresolved_local_reference_skips_total`
/// with metrics enabled. Use [`CleanupOperation::execute_with_report`] for warnings.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RemovalStats {
    /// Estimated bytes removed. Unknown file sizes and shared pack ranges can
    /// undercount the size of deleted objects.
    pub bytes_removed: u64,
    /// True when [`Self::bytes_removed`] may be a lower bound.
    ///
    /// The fast path derives some sizes without an object listing: managed blob
    /// sizes are extents inside pack files, and an expired manifest whose listing
    /// omitted its size is counted as zero. The listing path counts exact object
    /// sizes, so this is always false there.
    pub bytes_removed_is_estimate: bool,
    pub old_versions: u64,
    pub data_files_removed: u64,
    pub transaction_files_removed: u64,
    pub index_files_removed: u64,
    pub deletion_files_removed: u64,
    /// Immutable column-group manifest objects removed.
    pub column_manifests_removed: u64,
    /// Files that could not be deleted. They are not counted as removed; the next
    /// cleanup finds them again by listing.
    pub failed_deletes: u64,
}

/// A read-only explanation of what a cleanup operation would remove.
///
/// This is an explanation, not a deletion plan.  Calling
/// [`CleanupOperation::execute`] re-evaluates the current dataset and reference
/// state before deleting files.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CleanupExplanation {
    /// Dataset version observed when the explanation was produced.
    pub read_version: u64,
    /// Aggregate statistics for files that would be removed.
    pub stats: RemovalStats,
    /// Candidate files that would be removed, capped by `candidate_file_limit`.
    pub candidate_files: Vec<CleanupCandidateFile>,
    /// True if more candidate files were found than are included.
    pub candidate_files_truncated: bool,
    /// Maximum number of candidate files included in this explanation.
    pub candidate_file_limit: usize,
    /// Referenced child branches and whether cleanup would cascade into them.
    pub referenced_branches: Vec<CleanupReferencedBranch>,
    /// Non-fatal warnings about the explanation.
    pub warnings: Vec<String>,
}

/// A file that cleanup identified as removable.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CleanupCandidateFile {
    /// Dataset-relative or storage path for the candidate file.
    pub path: String,
    /// Kind of file identified by cleanup.
    pub kind: CleanupFileKind,
    /// True if the file is removable only because it aged past the unverified
    /// retention threshold or `delete_unverified` is enabled.
    pub unverified: bool,
    /// Candidate file size in bytes.
    pub size_bytes: u64,
}

/// A branch that references the current branch lineage.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CleanupReferencedBranch {
    /// Branch name.
    pub name: String,
    /// Version of the current lineage referenced by this branch.
    pub referenced_version: u64,
    /// True if this branch would be cleaned when cascading cleanup is enabled.
    pub cleanup_candidate: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum CleanupFileKind {
    Manifest,
    /// An immutable column-group manifest object under `_column_manifests/`.
    GroupManifest,
    Data,
    Transaction,
    Index,
    Deletion,
    /// A leftover manifest from a failed transaction, either under
    /// `_versions/.tmp`, named `<manifest>-<uuid>`, or a local object-store
    /// staging file ending in `#<digits>`. These are deleted but
    /// excluded from per-kind `RemovalStats` counts and audit logs to match the
    /// long-standing cleanup behavior. Their bytes are still included in
    /// `bytes_removed`.
    TemporaryManifest,
}

impl CleanupCandidateFile {
    fn from_cleanup_file(file: &CleanupFile) -> Self {
        Self {
            path: file.path.to_string(),
            kind: file.kind,
            unverified: file.unverified,
            size_bytes: file.size_bytes,
        }
    }
}

#[derive(Clone, Debug)]
struct CleanupFile {
    path: Path,
    kind: CleanupFileKind,
    /// True when the file was kept on disk past its referenced lifetime
    /// because we could not verify it was safe to remove (e.g. produced by an
    /// unfinished commit) and is being deleted only because it has aged past
    /// the unverified-retention threshold or `delete_unverified` is set.
    unverified: bool,
    size_bytes: u64,
}

impl RemovalStats {
    fn record_file(&mut self, file: &CleanupFile) {
        self.bytes_removed += file.size_bytes;
        match file.kind {
            CleanupFileKind::Manifest => self.old_versions += 1,
            CleanupFileKind::GroupManifest => self.column_manifests_removed += 1,
            CleanupFileKind::Data => self.data_files_removed += 1,
            CleanupFileKind::Transaction => self.transaction_files_removed += 1,
            CleanupFileKind::Index => self.index_files_removed += 1,
            CleanupFileKind::Deletion => self.deletion_files_removed += 1,
            CleanupFileKind::TemporaryManifest => {}
        }
    }

    fn merge(&mut self, other: &Self) {
        self.bytes_removed += other.bytes_removed;
        self.bytes_removed_is_estimate |= other.bytes_removed_is_estimate;
        self.old_versions += other.old_versions;
        self.column_manifests_removed += other.column_manifests_removed;
        self.data_files_removed += other.data_files_removed;
        self.transaction_files_removed += other.transaction_files_removed;
        self.index_files_removed += other.index_files_removed;
        self.deletion_files_removed += other.deletion_files_removed;
        self.failed_deletes += other.failed_deletes;
    }
}

#[derive(Debug, Default)]
struct CleanupRunResult {
    stats: RemovalStats,
    deleted_files: u64,
    removed_manifests: HashSet<Path>,
    candidate_files: Vec<CleanupCandidateFile>,
    candidate_files_truncated: bool,
    unresolved_local_reference: bool,
    mem_wal_blobs_orphan_gc_skipped: bool,
    referenced_branches: Vec<CleanupReferencedBranch>,
}

/// Statistics and warnings from the same [`CleanupOperation::execute_with_report`] run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CleanupReport {
    /// Aggregate removal statistics, including cascaded cleanup.
    pub stats: RemovalStats,
    /// Non-fatal warnings about skipped deletions.
    pub warnings: Vec<String>,
}

impl CleanupRunResult {
    fn warnings(&self) -> Vec<String> {
        let mut warnings = Vec::new();
        if self.unresolved_local_reference {
            warnings.push(
                "Skipped managed .blob and .payload deletions because a retained version has an unresolved local reference".to_string(),
            );
        }
        if self.mem_wal_blobs_orphan_gc_skipped {
            warnings.push(
                "Skipped unverified _blobs/ orphan deletions because MemWAL live blob protection could not be bounded".to_string(),
            );
        }
        warnings
    }

    fn record_file(
        &mut self,
        file: &CleanupFile,
        candidate_file_limit: Option<usize>,
        track_removed_manifests: bool,
    ) {
        self.deleted_files += 1;
        self.stats.record_file(file);
        if track_removed_manifests && matches!(file.kind, CleanupFileKind::Manifest) {
            self.removed_manifests.insert(file.path.clone());
        }
        if let Some(limit) = candidate_file_limit {
            if self.candidate_files.len() < limit {
                self.candidate_files
                    .push(CleanupCandidateFile::from_cleanup_file(file));
            } else {
                self.candidate_files_truncated = true;
            }
        }
    }

    fn merge(&mut self, other: Self, candidate_file_limit: Option<usize>) {
        self.stats.merge(&other.stats);
        self.unresolved_local_reference |= other.unresolved_local_reference;
        self.mem_wal_blobs_orphan_gc_skipped |= other.mem_wal_blobs_orphan_gc_skipped;
        self.removed_manifests.extend(other.removed_manifests);
        self.referenced_branches.extend(other.referenced_branches);
        if let Some(limit) = candidate_file_limit {
            for file in other.candidate_files {
                if self.candidate_files.len() < limit {
                    self.candidate_files.push(file);
                } else {
                    self.candidate_files_truncated = true;
                }
            }
            self.candidate_files_truncated |= other.candidate_files_truncated;
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum CleanupAction {
    Execute,
    CascadePreflight,
    DistributedScan,
    Explain { max_candidate_files: usize },
}

impl CleanupAction {
    fn deletes_files(self) -> bool {
        matches!(self, Self::Execute)
    }

    fn candidate_file_limit(self) -> Option<usize> {
        match self {
            Self::Execute => None,
            Self::CascadePreflight | Self::DistributedScan => Some(0),
            Self::Explain {
                max_candidate_files,
            } => Some(max_candidate_files),
        }
    }
}

fn staging_manifest_version(relative_path: &Path) -> Option<u64> {
    let mut parts = relative_path.parts();
    let (Some(versions_dir), Some(filename), None) = (parts.next(), parts.next(), parts.next())
    else {
        return None;
    };
    if versions_dir.as_ref() != "_versions" {
        return None;
    }

    ManifestNamingScheme::parse_staging_version(filename.as_ref())
}

struct DeleteExecution {
    fence: Option<Arc<dyn distributed::CleanupDeleteFence>>,
    concurrency: usize,
    permits: tokio::sync::Semaphore,
    limiter: Option<tokio::sync::Mutex<tokio::time::Interval>>,
}

// Each child sees exactly the prefix planned before its own preview. Sharing
// the append-only index avoids copying all preceding siblings into every task.
#[derive(Clone, Debug, Default)]
struct ManifestPlan {
    entries: Arc<std::sync::RwLock<HashMap<Path, usize>>>,
    generation: usize,
}

impl ManifestPlan {
    fn append(&mut self, paths: &HashSet<Path>) {
        let mut entries = self.entries.write().unwrap();
        for path in paths {
            entries.entry(path.clone()).or_insert(self.generation);
        }
        self.generation += 1;
    }

    fn contains(&self, path: &Path) -> bool {
        self.entries
            .read()
            .unwrap()
            .get(path)
            .is_some_and(|&generation| generation < self.generation)
    }
}

// Ordered joins can defer a later error behind a participant waiting at the
// phase barrier. Return the first error immediately, dropping all waiters.
async fn run_cascade_children<F: Future<Output = Result<CleanupRunResult>>>(
    children: impl Iterator<Item = F>,
) -> Result<Vec<CleanupRunResult>> {
    children
        .collect::<FuturesUnordered<_>>()
        .try_collect()
        .await
}

#[derive(Clone, Debug)]
struct CleanupTask<'a> {
    discovery_start: DateTime<Utc>,
    fast_path: bool,
    inventory: Option<Arc<inventory::Inventory>>,
    unverified_min_age: TimeDelta,
    // Shared by every manifest and cascaded branch in this run, including previews.
    tags: Arc<RetentionTags>,
    managed_scan_permits: Arc<Semaphore>,
    // Bounds the encoded bytes of the manifests `process_manifests` holds decoded
    // at once, across this run and its cascaded branches, including previews.
    manifest_budget: Arc<ManifestBudget>,
    delete_execution: Option<Arc<DeleteExecution>>,
    dataset: &'a Dataset,
    policy: CleanupPolicy,
    payload_merge: PayloadMergeConfig,
    max_isolated_payload_delete_failures: u64,
    retention_policy: Option<Vec<CleanupRule>>,
    action: CleanupAction,
    read_version: u64,
    ignored_manifests: ManifestPlan,
    track_removed_manifests: bool,
    include_referenced_branches: bool,
    canonical_local_data_dir: OnceCell<Option<PathBuf>>,
    phase_barrier: Option<Arc<tokio::sync::Barrier>>,
}

/// A manifest that has aged out and is queued for deletion.
#[derive(Clone, Debug)]
struct ExpiredManifest {
    version: u64,
    // Distributed delete records lack the listing's ETag, so only local
    // cleanup can reconstruct the exact session cache keys.
    cache_location: Option<ManifestLocation>,
    /// Size from the manifest listing. `None` means it must be fetched before it can
    /// be counted in `RemovalStats::bytes_removed`.
    size_bytes: Option<u64>,
}

/// Information about the dataset that we learn by inspecting all of the manifests
#[derive(Debug, Default)]
struct CleanupInspection {
    verified_read_version: bool,
    column_plan: managed_blobs::ColumnPlan,
    file_summaries: managed_blobs::FileSummaries,
    summary_hits: u64,
    summary_fallbacks: u64,
    payloads: Arc<tokio::sync::Mutex<external_merge::PayloadMerge>>,
    cached_reference_bytes: usize,
    cached_index_bytes: usize,
    // Cache unresolved references so each snapshot applies its own store bindings.
    managed_scans:
        HashMap<ManagedScanKey, Arc<OnceCell<Option<Vec<managed_blobs::ManagedReferences>>>>>,
    old_manifests: HashMap<Path, ExpiredManifest>,
    /// Store records to retire once their manifests are gone, by version;
    /// see `CommitHandler::forget_version`.
    retired_records: HashMap<u64, String>,
    /// Referenced files are part of our working set
    referenced_files: ReferencedFiles,
    /// Verified files may or may not be part of the working set but they are
    /// referenced by at least one manifest file (potentially an old one) and
    /// so we know that they are not part of an ongoing operation.
    verified_files: ReferencedFiles,
    /// The distributed scan could not convey all retained local directories.
    skip_empty_dir_prune: bool,
    /// A retained local base reference could not be mapped to a physical path.
    skip_local_data_gc: bool,
    /// Retained files in external local directories may be symlink aliases.
    local_external_data: HashMap<(String, u32), LocalExternalData>,
    /// Track tagged old versions in case we want to raise a `CleanupError`.
    tagged_old_versions: HashSet<u64>,
    /// Source versions whose files are still referenced by descendant branches.
    branch_referenced_versions: HashSet<u64>,
    /// Tagged fragment-reuse-index entries seen across manifests, deduped by
    /// entry uuid so each is decoded at most once; the flag records whether
    /// some retained (working-set) manifest carries the entry.
    frag_reuse_entries: HashMap<uuid::Uuid, (IndexMetadata, bool)>,
    /// The `frag_reuse_entries` some attached manifest carries.
    attached_frag_reuse_entries: HashSet<uuid::Uuid>,
    /// Set when a branch manifest's FRI history could not be interpreted:
    /// `_fri/` garbage collection is skipped for the run rather than risking
    /// row maps the branch references invisibly.
    skip_frag_reuse_gc: bool,
    /// MemWAL `dir_id` inspected on the initiating snapshot before scanning manifests.
    inspected_mem_wal_dir_id: Option<String>,
    /// `_blobs/` objects at or after this watermark are kept, overriding
    /// `delete_unverified`, and with a MemWAL index even when verified.
    mem_wal_blobs_watermark: Option<DateTime<Utc>>,
    /// Fail-closed veto: keep every `_blobs/` object for this run.
    mem_wal_skip_blobs_orphan_gc: bool,
    /// MemWAL index entry UUIDs already verified to match `inspected_mem_wal_dir_id`,
    /// avoiding repeated protobuf decodes across retained manifests.
    verified_mem_wal_uuids: HashSet<uuid::Uuid>,
    /// The earliest timestamp of all retained manifests.
    earliest_retained_manifest_time: Option<DateTime<Utc>>,
    /// The latest timestamp of all manifests that will be removed.
    latest_deleted_manifest_time: Option<DateTime<Utc>>,
    /// Data-only base ids whose expired manifests referenced a column-group
    /// object that is already missing. Unverified base index directories on
    /// those bases are retained for the run: missing evidence is never treated
    /// as "unreferenced" (A1 fail-safe).
    group_index_evidence_incomplete_bases: HashSet<u32>,
    /// Root equivalent: an expired root group's object is missing, so
    /// unverified root `_indices/<uuid>/` directories are retained.
    group_index_evidence_incomplete_root: bool,
}

impl CleanupInspection {
    fn retain_external_local_data(&mut self, data: Vec<((String, u32), LocalExternalData)>) {
        for (binding, files) in data {
            match self.local_external_data.entry(binding) {
                Entry::Occupied(mut entry) => {
                    let retained = entry.get_mut();
                    retained.paths.extend(files.paths);
                    retained.sidecar_dirs.extend(files.sidecar_dirs);
                }
                Entry::Vacant(entry) => {
                    entry.insert(files);
                }
            }
        }
    }

    /// Retained-manifest floor of the cutoff for `ListOptions::with_unmodified_since`.
    ///
    /// When every retained version is newer than every deleted one, the files of
    /// deleted versions are all at or below this floor. A tagged old version (or
    /// any other sparse retain) pulls it below files of newer deleted versions
    /// ([#8705](https://github.com/lance-format/lance/issues/8705)), so the cutoff
    /// is dropped then, as for `_indices/`. Callers raise it to the unverified
    /// threshold, since files no manifest references can be newer than the floor.
    /// Only meaningful when `delete_unverified` is off: the fast path in
    /// `process_manifest_file` does not record commit times.
    fn listing_unmodified_since(
        earliest_retained: Option<DateTime<Utc>>,
        latest_deleted: Option<DateTime<Utc>>,
    ) -> Option<DateTime<Utc>> {
        match (earliest_retained, latest_deleted) {
            (Some(retained), Some(deleted)) if deleted > retained => None,
            (retained, _) => retained,
        }
    }
}

/// If a file cannot be verified then it will only be deleted if it is at least
/// this many days old.
const UNVERIFIED_THRESHOLD_DAYS: i64 = 7;
const DEFAULT_EXPLANATION_MAX_CANDIDATE_FILES: usize = 1_000;

/// Builder-style cleanup operation.
///
/// Call [`Self::explain`] for a read-only explanation of what cleanup would
/// remove, or [`Self::execute`] to re-evaluate the current dataset state and
/// delete files.
pub struct CleanupOperation<'a> {
    fast_path: bool,
    inventory: Option<Arc<inventory::Inventory>>,
    unverified_min_age: Duration,
    dataset: &'a Dataset,
    policy: CleanupPolicy,
    payload_merge: PayloadMergeConfig,
    max_isolated_payload_delete_failures: u64,
    max_candidate_files: usize,
    delete_concurrency: Option<usize>,
    delete_rate_limit: Option<u64>,
    retention_policy: Option<Vec<CleanupRule>>,
}

impl<'a> CleanupOperation<'a> {
    pub(crate) fn new(dataset: &'a Dataset, policy: CleanupPolicy) -> Self {
        Self {
            dataset,
            policy,
            fast_path: false,
            inventory: None,
            unverified_min_age: Duration::from_secs(UNVERIFIED_THRESHOLD_DAYS as u64 * 86400),
            max_candidate_files: DEFAULT_EXPLANATION_MAX_CANDIDATE_FILES,
            payload_merge: Default::default(),
            max_isolated_payload_delete_failures: 16,
            delete_concurrency: None,
            delete_rate_limit: None,
            retention_policy: None,
        }
    }

    /// Derive data files and Managed payloads from expired snapshots without
    /// listing data/ or _blobs/. Leave unreferenced uploads and ordinary sidecars
    /// for a completeness sweep. Inventory and delete_unverified take precedence.
    /// Summary reads avoid HEAD when the manifest records file_size_bytes.
    /// Otherwise reading the footer may require a HEAD to determine file size.
    /// If the physical Blob column plan exceeds its 64 MiB budget, cleanup
    /// stops before deletion. Inventory and listing sweeps bypass this index.
    ///
    /// ```
    /// # async fn example(dataset: &lance::Dataset) -> lance_core::Result<()> {
    /// dataset.cleanup(Default::default()).fast_path(true).execute().await?;
    /// # Ok(()) }
    /// ```
    pub fn fast_path(mut self, enabled: bool) -> Self {
        self.fast_path = enabled;
        self
    }

    /// Replace data/ and _blobs/ listings with a complete inventory. The input
    /// is consumed once and replayed across explanations and execution. Only
    /// objects strictly older than the minimum age at the earlier of discovery
    /// start and inventory completion qualify, even if a manifest verifies them.
    ///
    /// ```
    /// # use lance::dataset::cleanup::InventoryStream;
    /// # async fn example(dataset: &lance::Dataset, inventory: Box<dyn InventoryStream>) -> lance_core::Result<()> {
    /// dataset.cleanup(Default::default()).with_inventory(inventory)
    ///     .with_unverified_min_age(std::time::Duration::from_secs(86400)).execute().await?;
    /// # Ok(()) }
    /// ```
    pub fn with_inventory(mut self, inventory: Box<dyn InventoryStream>) -> Self {
        self.inventory = Some(Arc::new(inventory::Inventory::new(inventory)));
        self
    }

    /// Protect unverified objects for this long (default seven days), measured
    /// from the inventory watermark or run start for listings. See [Self::with_inventory].
    pub fn with_unverified_min_age(mut self, age: Duration) -> Self {
        self.unverified_min_age = age;
        self
    }

    /// Set the managed payload join limits for each dataset in this cleanup.
    /// Spill budget exhaustion aborts before deleting files in that dataset.
    ///
    /// ```
    /// # use lance::{Dataset, Result};
    /// # use lance::dataset::cleanup::{CleanupPolicy, PayloadMergeConfig};
    /// # fn configure(dataset: &Dataset) -> Result<()> {
    /// let cleanup = dataset.cleanup(CleanupPolicy::default())
    ///     .with_payload_merge_config(PayloadMergeConfig::default())?
    ///     .with_max_isolated_payload_delete_failures(0);
    /// # Ok(())
    /// # }
    /// ```
    pub fn with_payload_merge_config(mut self, config: PayloadMergeConfig) -> Result<Self> {
        config.validate()?;
        self.payload_merge = config;
        Ok(self)
    }

    /// Allow up to this many isolated payload delete failures per dataset
    /// (default 16). Set to zero to preserve descriptors on the first failure.
    /// Batch failures and timeouts always abort. Skipped keys are left for a
    /// later listing and excluded from removed bytes. See the example on
    /// [`Self::with_payload_merge_config`].
    pub fn with_max_isolated_payload_delete_failures(mut self, limit: u64) -> Self {
        self.max_isolated_payload_delete_failures = limit;
        self
    }

    /// Keep the newest eligible version in each UTC epoch-aligned time bucket.
    ///
    /// Buckets use logical commit timestamps, with the higher version breaking ties.
    /// Thinning starts at `older_than`, which must be at least two days.
    /// Its cutoff is relative to the hinted commit's timestamp,
    /// falling back to this dataset's commit when no hint exists. The hinted
    /// version and all later versions are protected from thinning even with disordered clocks.
    /// The policy's `before_timestamp` independently expires all older versions,
    /// including bucket survivors. Its version filters limit both operations.
    /// Tags, current/newer versions and branch dependencies remain protected.
    /// The two-day delay bounds exposure to delayed hint writes; it does not make
    /// hint updates monotonic. Without this option, cleanup behaves as before.
    /// A zero interval or an age below two days returns an invalid-input error.
    ///
    /// ```
    /// # use lance::{Dataset, Result};
    /// # use lance::dataset::cleanup::CleanupPolicyBuilder;
    /// # use std::time::Duration;
    /// # use chrono::{Utc, TimeDelta};
    /// # async fn example(dataset: &Dataset) -> Result<()> {
    /// let policy = CleanupPolicyBuilder::default()
    ///     .before_timestamp(Utc::now() - TimeDelta::days(7)).build();
    /// dataset.cleanup(policy)
    ///     .with_keep_one(Duration::from_secs(86_400), Duration::from_secs(2 * 86_400))?
    ///     .execute().await?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn with_keep_one(self, per_interval: Duration, older_than: Duration) -> Result<Self> {
        self.with_retention_policy(RetentionPolicy::new(vec![CleanupRule::KeepOne {
            per_interval,
            older_than,
        }]))
    }

    /// Set age bands for thinning and expiration. Ages must strictly increase;
    /// `RemoveAll` is optional and must be last. Without it, samples never expire
    /// unless the dataset-level `CleanupPolicy` sets `before_timestamp`. Version
    /// filters constrain every rule. A policy replaces a previous retention policy.
    ///
    /// ```
    /// # use lance::{Dataset, Result};
    /// # use lance::dataset::cleanup::{CleanupPolicy, CleanupRule, RetentionPolicy};
    /// # use std::time::Duration;
    /// # async fn example(dataset: &Dataset) -> Result<()> {
    /// dataset.cleanup(CleanupPolicy::default()).with_retention_policy(RetentionPolicy::new(vec![
    ///     CleanupRule::KeepOne { per_interval: Duration::from_secs(3600), older_than: Duration::from_secs(2 * 86_400) },
    ///     CleanupRule::KeepOne { per_interval: Duration::from_secs(86_400), older_than: Duration::from_secs(7 * 86_400) },
    ///     CleanupRule::RemoveAll { older_than: Duration::from_secs(30 * 86_400) },
    /// ]))?.execute().await?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn with_retention_policy(mut self, policy: RetentionPolicy) -> Result<Self> {
        let rules = policy.rules;
        validate_retention_policy(&rules)?;
        self.retention_policy = Some(rules);
        Ok(self)
    }

    /// Set the maximum in-flight delete operations shared with all cascaded branches.
    ///
    /// Each operation is one manifest delete or one bulk request (which may carry many
    /// paths). If unset, the initiating dataset's object store I/O parallelism is used.
    /// Returns an invalid-input error outside `1..=tokio::sync::Semaphore::MAX_PERMITS`.
    ///
    /// ```
    /// # use lance::{Dataset, Result};
    /// # use lance::dataset::cleanup::CleanupPolicy;
    /// # async fn example(dataset: &Dataset) -> Result<()> {
    /// dataset.cleanup(CleanupPolicy::default())
    ///     .with_delete_concurrency(32)?
    ///     .with_delete_rate_limit(100)?
    ///     .execute().await?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn with_delete_concurrency(mut self, concurrency: usize) -> Result<Self> {
        validate_delete_concurrency(concurrency)?;
        self.delete_concurrency = Some(concurrency);
        Ok(self)
    }

    /// Set the maximum delete paths per second shared with all cascaded branches.
    ///
    /// Overrides [`CleanupPolicy::delete_rate_limit`]; without an override, the
    /// policy's rate applies. If neither is set, deletes are not rate limited.
    /// Bulk deletes may carry several paths per request, so this bounds the paths
    /// removed per second, not the HTTP request rate.
    /// Returns a cleanup error if `rate` is zero. See [`Self::with_delete_concurrency`]
    /// for an example configuring both limits.
    pub fn with_delete_rate_limit(mut self, rate: u64) -> Result<Self> {
        validate_delete_rate_limit(rate)?;
        self.delete_rate_limit = Some(rate);
        Ok(self)
    }

    /// Set the maximum number of candidate files included in explanations.
    ///
    /// The aggregate [`RemovalStats`] in [`CleanupExplanation`] still include
    /// all files that would be removed.
    pub fn with_max_candidate_files(mut self, max_candidate_files: usize) -> Self {
        self.max_candidate_files = max_candidate_files;
        self
    }

    /// Explain what cleanup would remove without deleting files.
    /// Deletion concurrency and rate limits do not affect this preview.
    pub async fn explain(&self) -> Result<CleanupExplanation> {
        let cleanup = CleanupTask::new(
            self,
            CleanupAction::Explain {
                max_candidate_files: self.max_candidate_files,
            },
        )?;
        let read_version = cleanup.read_version;
        let result = cleanup.run().await?;
        let mut warnings = result.warnings();
        if result.candidate_files_truncated {
            warnings.push(format!(
                "candidate_files truncated to {} entries",
                self.max_candidate_files
            ));
        }
        Ok(CleanupExplanation {
            read_version,
            stats: result.stats,
            candidate_files: result.candidate_files,
            candidate_files_truncated: result.candidate_files_truncated,
            candidate_file_limit: self.max_candidate_files,
            referenced_branches: result.referenced_branches,
            warnings,
        })
    }

    /// Execute cleanup by re-evaluating the current dataset state.
    ///
    /// An unresolved retained local reference skips managed `.blob` and `.payload`
    /// deletion, logs a warning and, with metrics enabled, increments
    /// `lance_cleanup_unresolved_local_reference_skips_total`. Use
    /// [`Self::execute_with_report`] for execution warnings or [`Self::explain`]
    /// for a preview that may differ if the dataset changes.
    ///
    /// File removal returns `NotSupported` if the namespace cannot guarantee
    /// that version history is derived from storage. [`Self::explain`] remains available.
    pub async fn execute(&self) -> Result<RemovalStats> {
        Ok(self.execute_with_report().await?.stats)
    }

    /// Execute once with the same semantics as [`Self::execute`], returning warnings
    /// from that run without a separate preview.
    ///
    /// ```
    /// # async fn example(operation: lance::dataset::cleanup::CleanupOperation<'_>) -> lance::Result<()> {
    /// let report = operation.execute_with_report().await?;
    /// for warning in report.warnings {
    ///     tracing::warn!("{warning}");
    /// }
    /// # Ok(()) }
    /// ```
    pub async fn execute_with_report(&self) -> Result<CleanupReport> {
        info!(target: TRACE_DATASET_EVENTS, event=DATASET_CLEANING_EVENT, uri=&self.dataset.table_state.uri);
        let cleanup = CleanupTask::new(self, CleanupAction::Execute)?;
        let result = cleanup.run().await?;
        Ok(CleanupReport {
            warnings: result.warnings(),
            stats: result.stats,
        })
    }
}

struct DiscoverySnapshot<'a> {
    branches: &'a HashMap<String, super::refs::BranchContents>,
    locations: &'a [ManifestLocation],
}

struct Discovery {
    expiry: VersionExpiry,
    verification_threshold: DateTime<Utc>,
    referenced_branches: Vec<(String, u64)>,
    expiring_sources: HashSet<u64>,
}

impl<'a> CleanupTask<'a> {
    fn new(operation: &CleanupOperation<'a>, action: CleanupAction) -> Result<Self> {
        let track_removed_manifests = operation.policy.clean_referenced_branches;
        let include_referenced_branches = action.candidate_file_limit().is_some();
        Self::new_with_ignored_manifests(
            operation,
            action,
            ManifestPlan::default(),
            track_removed_manifests,
            include_referenced_branches,
            None,
            None,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn new_with_ignored_manifests(
        operation: &CleanupOperation<'a>,
        action: CleanupAction,
        ignored_manifests: ManifestPlan,
        track_removed_manifests: bool,
        include_referenced_branches: bool,
        mut delete_execution: Option<Arc<DeleteExecution>>,
        managed_scan_permits: Option<Arc<Semaphore>>,
        manifest_budget: Option<Arc<ManifestBudget>>,
    ) -> Result<Self> {
        if let Some(rules) = &operation.retention_policy {
            validate_retention_policy(rules)?;
        }
        operation.dataset.ensure_published()?;
        // Detached versions have the high bit set, so every attached version could expire.
        let read_version = operation.dataset.version().version;
        if is_detached_version(read_version) {
            return Err(Error::invalid_input(format!(
                "cannot clean up from detached version {read_version}; \
                 check out an attached version of the dataset first"
            )));
        }
        if !action.deletes_files() {
            delete_execution = None;
        } else if delete_execution.is_none() {
            let concurrency = operation
                .delete_concurrency
                .unwrap_or_else(|| operation.dataset.table_state.storage.io_parallelism());
            validate_delete_concurrency(concurrency)?;
            delete_execution = Some(Arc::new(DeleteExecution {
                concurrency,
                fence: None,
                permits: tokio::sync::Semaphore::new(concurrency),
                limiter: create_delete_limiter(
                    operation
                        .delete_rate_limit
                        .or(operation.policy.delete_rate_limit),
                ),
            }));
        }
        let managed_scan_permits = managed_scan_permits.unwrap_or_else(|| {
            Arc::new(Semaphore::new(
                operation.dataset.table_state.storage.io_parallelism(),
            ))
        });
        Ok(Self {
            fast_path: operation.fast_path
                && !operation.policy.delete_unverified
                && operation.inventory.is_none(),
            inventory: operation.inventory.clone(),
            discovery_start: utc_now(),
            unverified_min_age: TimeDelta::from_std(operation.unverified_min_age)
                .map_err(|_| Error::invalid_input("Unverified minimum age is too large"))?,
            tags: Arc::default(),
            managed_scan_permits,
            manifest_budget: manifest_budget
                .unwrap_or_else(|| Arc::new(ManifestBudget::new(get_num_compute_intensive_cpus()))),
            delete_execution,
            dataset: operation.dataset,
            policy: operation.policy.clone(),
            payload_merge: operation.payload_merge,
            max_isolated_payload_delete_failures: operation.max_isolated_payload_delete_failures,
            retention_policy: operation.retention_policy.clone(),
            action,
            read_version,
            ignored_manifests,
            track_removed_manifests,
            include_referenced_branches,
            canonical_local_data_dir: OnceCell::new(),
            phase_barrier: None,
        })
    }

    fn cascade_preflight(&self) -> Self {
        Self {
            action: CleanupAction::CascadePreflight,
            delete_execution: None,
            ..self.clone()
        }
    }

    async fn run(self) -> Result<CleanupRunResult> {
        // Read all tag authorities before a cascade can delete a descendant's files.
        let tags = RetentionTags::resolve(self.dataset).await?;
        let tags = Arc::new(tags);
        self.run_with_tags(tags).boxed().await
    }

    async fn run_with_tags(mut self, tags: Arc<RetentionTags>) -> Result<CleanupRunResult> {
        #[cfg(feature = "metrics")]
        telemetry::describe_metrics();
        let _total = telemetry::PhaseTimer::start("total");
        self.tags = tags;
        let Discovery {
            expiry,
            verification_threshold,
            referenced_branches,
            expiring_sources,
        } = self.discover_at(utc_now(), None).await?;
        let mut final_result = CleanupRunResult::default();
        let candidate_file_limit = self.action.candidate_file_limit();
        if self.include_referenced_branches || self.policy.clean_referenced_branches {
            // Keep the descendant-first traversal order for cascaded cleanup.
            let cascade_candidates: Vec<_> = referenced_branches
                .iter()
                .filter(|(_, version)| expiring_sources.contains(version))
                .cloned()
                .collect();
            if self.include_referenced_branches {
                final_result.referenced_branches = cascade_candidates
                    .iter()
                    .map(|(name, referenced_version)| CleanupReferencedBranch {
                        name: name.clone(),
                        referenced_version: *referenced_version,
                        cleanup_candidate: self.policy.clean_referenced_branches,
                    })
                    .collect();
            }
            if self.policy.clean_referenced_branches && !cascade_candidates.is_empty() {
                let _phase = telemetry::PhaseTimer::start("cascade");
                let mut datasets = Vec::new();
                for (name, _) in cascade_candidates {
                    datasets.push(branches::checkout(self.dataset, &name).await?);
                }
                // Resolve descendants first. Each ancestor must ignore the manifests
                // planned for removal even though they stay on disk until step 3.
                let mut children = Vec::new();
                let mut planned = CleanupRunResult::default();
                for dataset in &datasets {
                    let Some(operation) =
                        build_cleanup_operation(dataset, dataset.manifest.as_ref(), true).await?
                    else {
                        continue;
                    };
                    let mut child = cascade_branch_task(
                        operation
                            .with_payload_merge_config(self.payload_merge)?
                            .with_max_isolated_payload_delete_failures(
                                self.max_isolated_payload_delete_failures,
                            ),
                        self.action,
                        self.ignored_manifests.clone(),
                        self.delete_execution.clone(),
                        Some(self.managed_scan_permits.clone()),
                        Some(self.manifest_budget.clone()),
                    )?;
                    child.inventory = self.inventory.clone();
                    child.discovery_start = self.discovery_start;
                    child.fast_path = self.fast_path && !child.policy.delete_unverified;
                    child.unverified_min_age = self.unverified_min_age;
                    let preview = if self.action.deletes_files() {
                        let preview = child.cascade_preflight();
                        children.push(child);
                        preview
                    } else {
                        child
                    };
                    let result = preview.run_child(self.tags.clone()).boxed().await?;
                    self.ignored_manifests.append(&result.removed_manifests);
                    planned.merge(result, candidate_file_limit);
                }
                if !children.is_empty() {
                    let preview = self.cascade_preflight();

                    preview
                        .finish_cleanup(
                            planned,
                            &referenced_branches,
                            &expiring_sources,
                            expiry.clone(),
                            verification_threshold,
                        )
                        .await?;
                    let barrier = Arc::new(tokio::sync::Barrier::new(children.len() + 1));
                    self.phase_barrier = Some(barrier.clone());
                    // A failed participant cancels all waiters, including the parent.
                    let descendants =
                        run_cascade_children(children.into_iter().map(|mut child| {
                            child.phase_barrier = Some(barrier.clone());
                            child.run_child(self.tags.clone()).boxed()
                        }));
                    let parent = self.finish_cleanup(
                        final_result,
                        &referenced_branches,
                        &expiring_sources,
                        expiry,
                        verification_threshold,
                    );
                    let (mut result, descendants) =
                        futures::future::try_join(parent.boxed(), descendants).await?;
                    for child in descendants {
                        result.merge(child, candidate_file_limit);
                    }
                    return Ok(result);
                }
                final_result.merge(planned, candidate_file_limit);
            }
        }

        self.finish_cleanup(
            final_result,
            &referenced_branches,
            &expiring_sources,
            expiry,
            verification_threshold,
        )
        .await
    }

    async fn discover_at(
        &self,
        now: DateTime<Utc>,
        snapshot: Option<DiscoverySnapshot<'_>>,
    ) -> Result<Discovery> {
        // Measure unverified file age at the start of manifest discovery so
        // files cannot age into eligibility while this run inspects manifests.
        let verification_threshold =
            now.checked_sub_signed(self.unverified_min_age)
                .ok_or_else(|| {
                    Error::invalid_input("Unverified minimum age exceeds timestamp range")
                })?;
        let has_keep_one = self.retention_policy.as_ref().is_some_and(|rules| {
            rules
                .iter()
                .any(|rule| matches!(rule, CleanupRule::KeepOne { .. }))
        });
        let anchor = if has_keep_one {
            Some(self.resolve_thinning_anchor().await?)
        } else {
            None
        };
        let expiry = VersionExpiry::new(
            &self.policy,
            self.retention_policy.as_deref(),
            now,
            anchor,
            self.read_version,
        )?;
        let referenced_branches = {
            let _phase = telemetry::PhaseTimer::start("branch_discovery");
            if let Some(DiscoverySnapshot { branches, .. }) = &snapshot {
                let id = &self.dataset.table_state.branch_identifier;
                if let Some(name) = &self.dataset.manifest.branch
                    && branches
                        .get(name)
                        .is_none_or(|branch| &branch.identifier != id.as_ref())
                {
                    return Err(Error::invalid_input(format!(
                        "Cleanup branch changed during planning: {name}"
                    )));
                }
                id.collect_referenced_versions(branches)
            } else {
                self.find_referenced_branches().await?
            }
        };
        let expiring_sources = {
            let _phase = telemetry::PhaseTimer::start("branch_sources");
            self.expiring_branch_sources(
                &referenced_branches,
                &expiry,
                snapshot.map(|s| s.locations),
            )
            .await?
        };
        Ok(Discovery {
            expiry,
            verification_threshold,
            referenced_branches,
            expiring_sources,
        })
    }

    async fn run_child(mut self, tags: Arc<RetentionTags>) -> Result<CleanupRunResult> {
        self.tags = tags;
        let Discovery {
            expiry,
            verification_threshold: threshold,
            referenced_branches: branches,
            expiring_sources: sources,
        } = self.discover_at(utc_now(), None).await?;
        self.finish_cleanup(
            CleanupRunResult::default(),
            &branches,
            &sources,
            expiry,
            threshold,
        )
        .await
    }

    async fn finish_cleanup(
        &self,
        mut final_result: CleanupRunResult,
        referenced_branches: &[(String, u64)],
        expiring_sources: &HashSet<u64>,
        expiry: VersionExpiry,
        verification_threshold: DateTime<Utc>,
    ) -> Result<CleanupRunResult> {
        let current_branch = self.dataset.manifest.branch.as_deref();
        let tagged_versions = self
            .tags
            .on_branch(current_branch)
            .map(|(&version, _)| version)
            .collect();

        // Discover retained branch roots before classifying their files. A source
        // version that remains in history must keep its entire snapshot, including
        // files that descendants no longer use. Descendants may also write files
        // into this dataset's managed directories after branching, so their
        // references matter even if their source version is already retained.
        let mut inspection = CleanupInspection::default();
        #[cfg(test)]
        if self.phase_barrier.is_some()
            && current_branch.is_some()
            && let Ok(ready) = tests::FAIL_CHILD_PLAN.try_with(Arc::clone)
        {
            ready.notified().await;
            inspection.column_plan.budget = Some(1);
        }
        #[cfg(test)]
        if tests::FULL_BLOB_CACHES.try_with(|_| ()).is_ok() {
            inspection.cached_index_bytes = self.payload_merge.memory_budget_bytes / 8;
            inspection.cached_reference_bytes = self.payload_merge.memory_budget_bytes / 4;
        }
        inspection.payloads.lock().await.config = self.payload_merge;
        // The fast path needs the guard too: an expired manifest can verify a
        // payload that a MemWAL SSTable still names.
        let guard = mem_wal::MemWalBlobsGuard::inspect(
            self.dataset,
            self.discovery_start,
            self.unverified_min_age,
        )
        .await;
        inspection.inspected_mem_wal_dir_id = guard.dir_id;
        inspection.mem_wal_blobs_watermark = guard.watermark;
        inspection.mem_wal_skip_blobs_orphan_gc = guard.skip_orphan_gc;
        if !referenced_branches.is_empty() {
            let _phase = telemetry::PhaseTimer::start("branch_lineage");
            inspection = self
                .retain_branch_lineage_files(
                    inspection,
                    referenced_branches,
                    expiring_sources,
                    &final_result.removed_manifests,
                )
                .await?
        };
        let branch_held = std::mem::take(&mut inspection.branch_referenced_versions);
        let expiry = expiry
            .with_tagged(tagged_versions)
            .with_branch_held(branch_held);
        let mut inspection = {
            let _phase = telemetry::PhaseTimer::start("manifest_sweep");
            self.process_manifests(&expiry, Some(verification_threshold), inspection)
                .await?
        };
        // Base-scoped group manifests and index directories are only sweeps
        // safe when both reference sets were collected from every manifest.
        // A partial inspection (for example a distributed finalizer) must not
        // treat its empty retained maps as "nothing is retained".
        inspection.referenced_files.base_references_complete = true;
        inspection.verified_files.base_references_complete = true;

        if self.policy.error_if_tagged_old_versions && !inspection.tagged_old_versions.is_empty() {
            return Err(tagged_old_versions_cleanup_error(
                self.tags.on_branch(current_branch),
                &inspection.tagged_old_versions,
            ));
        }

        let deleted = {
            let _phase = telemetry::PhaseTimer::start("delete");
            self.delete_unreferenced_files(inspection, verification_threshold)
                .boxed()
                .await?
        };
        final_result.merge(deleted, self.action.candidate_file_limit());
        Ok(final_result)
    }
}

/// Dataset-level cleanup filters and file-cleanup options.
///
/// This selects which manifests cleanup may consider and controls how files are
/// removed. It is distinct from [`RetentionPolicy`], which describes ordered
/// version expiry and thinning rules.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct CleanupPolicy {
    /// If not none, cleanup all versions before the specified timestamp.
    pub before_timestamp: Option<DateTime<Utc>>,
    /// If not none, cleanup all versions before the specified version.
    pub before_version: Option<u64>,
    /// If not none, cleanup only the specified versions.
    pub versions: Option<HashSet<u64>>,
    /// If true, delete files that no manifest references, such as the data,
    /// transaction and deletion files of a failed commit, even if they are recent.
    /// Only safe when no other operation is in progress on the dataset.
    ///
    /// Exception: objects under `_blobs/` modified within the Blob v2 upload
    /// deadline (five minutes by default) before cleanup starts are kept
    /// regardless of this flag or the unverified minimum age, because a MemWAL
    /// writer may not have recorded them yet. On a table with a MemWAL, cleanup
    /// also keeps those that may belong to data not yet compacted into the
    /// table. Compact the MemWAL and run cleanup again to reclaim them.
    pub delete_unverified: bool,
    /// If true, return an Error if a tagged version is old
    pub error_if_tagged_old_versions: bool,
    /// If clean the referenced branches
    pub clean_referenced_branches: bool,
    /// Maximum number of delete paths per second. If None, no rate limiting is applied.
    ///
    /// Use this to avoid hitting S3 (or other object store) request rate limits during
    /// cleanup. Cleanup may coalesce paths into a bulk request (for example S3
    /// `DeleteObjects`), so this bounds the paths removed per second; the HTTP request
    /// rate can be lower. For example, `Some(100)` limits deletions to 100
    /// delete paths per second.
    /// The budget is shared by this cleanup and all cascaded branches, ignoring
    /// their own rate settings. `None` leaves deletes unthrottled unless overridden.
    /// An explicit [`CleanupOperation::with_delete_rate_limit`] overrides this value.
    pub delete_rate_limit: Option<u64>,
}

#[derive(Default)]
pub struct CleanupPolicyBuilder {
    policy: CleanupPolicy,
}

/// Deletes old versions of a dataset, removing files that are no longer
/// needed.
///
/// This function will remove old manifest files, data files, indexes,
/// delete files, and transaction files.
///
/// It will only remove files that are not referenced by any valid manifest.
///
/// The latest manifest is always considered valid and will not be removed
/// even if it satisfied the cleanup policy.
pub async fn cleanup_old_versions(
    dataset: &Dataset,
    policy: CleanupPolicy,
) -> Result<RemovalStats> {
    CleanupOperation::new(dataset, policy).execute().await
}

/// If the dataset config has `lance.auto_cleanup` parameters set,
/// this function automatically calls `dataset.cleanup_old_versions`
/// every `lance.auto_cleanup.interval` versions for legacy filters, or every
/// `lance.auto_cleanup.policy_interval` versions for retention rules. Retention
/// activation requires removing the legacy interval so older writers skip cleanup.
/// Unverified deletion and errors on tagged old versions are disabled.
pub async fn auto_cleanup_hook(
    dataset: &Dataset,
    manifest: &Manifest,
) -> Result<Option<RemovalStats>> {
    let Some(operation) = auto_cleanup_prepare(dataset, manifest).await? else {
        return Ok(None);
    };
    // Bound the cleanup future's type depth in commit callers.
    Ok(Some(operation.execute().boxed().await?))
}

/// Evaluates the dataset's `lance.auto_cleanup` config and lists manifests
/// to decide what, if anything, is eligible -- without deleting anything.
///
/// Split out from [`auto_cleanup_hook`] so a caller can bound just this step
/// (listing-heavy, but never destructive) on its own, and always run the
/// resulting [`CleanupOperation::execute`] to completion once it starts,
/// rather than risk cutting off a delete that has already been submitted to
/// the object store backend.
pub async fn auto_cleanup_prepare<'a>(
    dataset: &'a Dataset,
    manifest: &Manifest,
) -> Result<Option<CleanupOperation<'a>>> {
    build_cleanup_operation(dataset, manifest, false).await
}

/// This is trigger when a parent branch is cleaning and `clean_referenced_branches` is set as true
/// For cascade branches, some cleanup parameters need be overridden.
pub async fn cleanup_cascade_branch(
    dataset: &Dataset,
    manifest: &Manifest,
) -> Result<Option<RemovalStats>> {
    let Some(operation) = build_cleanup_operation(dataset, manifest, false).await? else {
        return Ok(None);
    };
    let result = cascade_branch_task(
        operation,
        CleanupAction::Execute,
        ManifestPlan::default(),
        None,
        None,
        None,
    )?
    .run()
    .await?;
    Ok(Some(result.stats))
}

/// Build the eligible automatic cleanup policy from the manifest configuration.
///
/// The returned policy includes the legacy QPS field, but not operation-level
/// concurrency. Time-bucket retention cannot be represented by this legacy
/// policy type and returns an error instead of silently discarding its survivors.
/// Use [`auto_cleanup_hook`] to execute with all configured options.
///
/// ```
/// # use lance::{Dataset, Result};
/// # use lance::dataset::cleanup::build_cleanup_policy;
/// # async fn example(dataset: &Dataset, manifest: &lance_table::format::Manifest) -> Result<()> {
/// let policy = build_cleanup_policy(dataset, manifest).await?;
/// # Ok(())
/// # }
/// ```
pub async fn build_cleanup_policy(
    dataset: &Dataset,
    manifest: &Manifest,
) -> Result<Option<CleanupPolicy>> {
    let operation = build_cleanup_operation(dataset, manifest, false).await?;
    if operation
        .as_ref()
        .is_some_and(|operation| operation.retention_policy.is_some())
    {
        return Err(Error::not_supported(
            "build_cleanup_policy cannot represent keep_one retention; use auto_cleanup_hook instead",
        ));
    }
    Ok(operation.map(|operation| operation.policy))
}

fn tagged_old_versions_cleanup_error<'a>(
    tags: impl Iterator<Item = (&'a u64, &'a HashSet<String>)>,
    tagged_old_versions: &HashSet<u64>,
) -> Error {
    let unreferenced_tags: std::collections::BTreeSet<_> = tags
        .filter(|(version, _)| tagged_old_versions.contains(version))
        .flat_map(|(version, names)| names.iter().map(move |name| (name, version)))
        .collect();

    Error::Cleanup {
        message: format!(
            "{} tagged version(s) have been marked for cleanup. Either set `error_if_tagged_old_versions=false` or delete the following tag(s) to enable cleanup: {:?}",
            tagged_old_versions.len(),
            unreferenced_tags
        ),
    }
}

#[cfg(test)]
mod tests;
