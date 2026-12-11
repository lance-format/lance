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

mod expiry;
mod file_verdict;
pub mod retention;

// Two independent decisions share the name `Verdict`: expiry decides whether a
// version is kept, file_verdict decides whether a listed file is kept.
use expiry::Verdict as ExpiryVerdict;
use expiry::{ThinningAnchor, ThinningCandidate, ThinningSurvivors, VersionExpiry};
use file_verdict::{FileReference, ListedFile, Verdict as FileVerdict};
pub use retention::{CleanupRule, RetentionPolicy, parse_cleanup_policy};
use retention::{MIN_THINNING_AGE, validate_retention_policy};

use super::refs::{REFS_DIR, TagContents, normalize_branch};
use crate::dataset::TRANSACTIONS_DIR;
use crate::{Dataset, utils::temporal::utc_now};
use chrono::{DateTime, TimeDelta, Utc};
use futures::future::try_join_all;
use futures::{FutureExt, StreamExt, TryStreamExt, stream};
use humantime::parse_duration;
use lance_core::{
    Error, Result,
    utils::tracing::{
        AUDIT_MODE_DELETE, AUDIT_MODE_DELETE_UNVERIFIED, AUDIT_TYPE_DATA, AUDIT_TYPE_DELETION,
        AUDIT_TYPE_INDEX, AUDIT_TYPE_MANIFEST, DATASET_CLEANING_EVENT, TRACE_DATASET_EVENTS,
        TRACE_FILE_AUDIT,
    },
};
use lance_io::object_store::{ObjectStore, ObjectStoreRegistry, uri_to_url};
use lance_table::{
    feature_flags::{
        ensure_can_read_manifest, ensure_can_write_manifest, validate_auto_cleanup_config,
    },
    format::{BasePath, DataFile, Fragment, IndexMetadata, Manifest, is_detached_version},
    io::{
        commit::{ManifestLocation, ManifestNamingScheme, read_version_hint},
        deletion::deletion_file_path,
        manifest::{read_manifest, read_manifest_indexes},
    },
    system_index::mem_wal::is_mem_wal_dir_name,
};
use object_store::ObjectMeta;
use object_store::path::Path;
use prost::Message;
use roaring::RoaringBitmap;

use std::fmt::Debug;
#[cfg(unix)]
use std::os::unix::fs::MetadataExt;
use std::{
    collections::{BTreeSet, HashMap, HashSet, hash_map::Entry},
    future,
    path::PathBuf,
    sync::{Arc, Mutex, MutexGuard},
    time::Duration,
};
use tokio::sync::{OnceCell, Semaphore};
use tokio::time::{MissedTickBehavior, interval};
use tracing::{Span, debug, info, instrument, warn};

#[derive(Clone, Debug, Default)]
struct ReferencedFiles {
    data_paths: HashSet<Path>,
    sidecar_owners: HashSet<Path>,
    managed_blob_paths: HashSet<Path>,
    delete_paths: HashSet<Path>,
    tx_paths: HashSet<Path>,
    index_uuids: HashSet<String>,
    /// Stable-partition row-map ids (`_fri/<map_id>/`) referenced by tagged
    /// fragment-reuse-index entries. Resolved from
    /// [`CleanupInspection::frag_reuse_entries`] before deletion decisions.
    frag_reuse_map_ids: HashSet<String>,
}

#[derive(Default)]
struct BaseDataReferences {
    directories: HashMap<u32, Path>,
    bases_with_different_path_encoding: HashMap<u32, Arc<ObjectStore>>,
    local_external_data: Vec<((String, u32), LocalExternalData)>,
    skip_local_data_gc: bool,
}

impl BaseDataReferences {
    fn record_data_file(
        &self,
        referenced: &mut ReferencedFiles,
        file: &DataFile,
        directory: &Path,
        listing_store: &ObjectStore,
    ) -> Result<()> {
        let file_store = file
            .base_id
            .and_then(|id| self.bases_with_different_path_encoding.get(&id));
        let path_in_listing = |name: &str| {
            let Some(file_store) = file_store else {
                return Ok(DataFile::resolve_path(
                    directory.clone(),
                    name,
                    listing_store,
                ));
            };
            // Two storage configurations can address the same bucket through
            // different adapters. Match the listing's spelling of the file's key.
            let relative = DataFile::resolve_path(Path::ROOT, name, file_store);
            let relative = if listing_store.uses_opendal_path_encoding() {
                Path::from(relative.as_ref())
            } else {
                Path::from_url_path(relative)?
            };
            let mut path = directory.clone();
            path.extend(relative.parts());
            Ok::<_, Error>(path)
        };
        referenced.data_paths.insert(path_in_listing(&file.path)?);
        if file.path.contains('/') {
            // Sidecars use the data file's basename under the base data
            // directory, including when the Lance file is in a subdirectory.
            let stem = super::blob::data_file_key_from_path(&file.path);
            referenced
                .sidecar_owners
                .insert(path_in_listing(&format!("{stem}.lance"))?);
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
struct LocalExternalData {
    store: Arc<ObjectStore>,
    paths: HashSet<Path>,
}

struct LocalDataReferences {
    canonical_dir: PathBuf,
    retained: HashSet<PathBuf>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RemovalStats {
    pub bytes_removed: u64,
    pub old_versions: u64,
    pub data_files_removed: u64,
    pub transaction_files_removed: u64,
    pub index_files_removed: u64,
    pub deletion_files_removed: u64,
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CleanupFileKind {
    Manifest,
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
            CleanupFileKind::Data => self.data_files_removed += 1,
            CleanupFileKind::Transaction => self.transaction_files_removed += 1,
            CleanupFileKind::Index => self.index_files_removed += 1,
            CleanupFileKind::Deletion => self.deletion_files_removed += 1,
            CleanupFileKind::TemporaryManifest => {}
        }
    }

    fn merge(&mut self, other: &Self) {
        self.bytes_removed += other.bytes_removed;
        self.old_versions += other.old_versions;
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
    removed_manifests: HashSet<Path>,
    candidate_files: Vec<CleanupCandidateFile>,
    candidate_files_truncated: bool,
    referenced_branches: Vec<CleanupReferencedBranch>,
}

impl CleanupRunResult {
    fn record_file(
        &mut self,
        file: &CleanupFile,
        candidate_file_limit: Option<usize>,
        track_removed_manifests: bool,
    ) {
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
    Explain { max_candidate_files: usize },
}

impl CleanupAction {
    fn deletes_files(self) -> bool {
        matches!(self, Self::Execute)
    }

    fn candidate_file_limit(self) -> Option<usize> {
        match self {
            Self::Execute => None,
            Self::Explain {
                max_candidate_files,
            } => Some(max_candidate_files),
        }
    }
}

fn is_managed_blob_directory(directory: &str) -> bool {
    matches!(directory, "_blobs" | "data")
}

/// `data/` and `_blobs/` are the directories cleanup deletes `.blob` files from.
pub(in crate::dataset) fn in_blob_deletion_scope(owner_base: &Path, path: &Path) -> bool {
    let Some(mut relative) = path.prefix_match(owner_base) else {
        return false;
    };
    let Some(directory) = relative.next() else {
        return false;
    };
    is_managed_blob_directory(directory.as_ref())
}

fn remove_prefix(path: &Path, prefix: &Path) -> Path {
    let relative_parts = path.prefix_match(prefix);
    if relative_parts.is_none() {
        return path.clone();
    }
    Path::from_iter(relative_parts.unwrap())
}

fn is_local_scheme(scheme: &str) -> bool {
    matches!(
        scheme,
        "file" | "file-object-store" | "file+uring" | "file+direct"
    )
}

fn relative_local_data_path(
    owner: &std::path::Path,
    path: &std::path::Path,
) -> Result<Option<Path>> {
    // Check the native path before converting to an object key, which does not
    // carry a UNC server name.
    if !path.starts_with(owner) {
        return Ok(None);
    }
    let owner = Path::from_absolute_path(owner)?;
    let path = Path::from_absolute_path(path)?;
    let parts = path.prefix_match(&owner).ok_or_else(|| {
        Error::internal(format!(
            "Cannot map canonical local path {path} under {owner}"
        ))
    })?;
    Ok(Some(Path::from_iter(
        std::iter::once("data".into()).chain(parts),
    )))
}

/// Whether `uri` may refer to `base`.
/// Unknown locations match so cleanup does not delete live files.
fn may_be_same_location(
    registry: &ObjectStoreRegistry,
    store: &ObjectStore,
    storage_options: Option<&HashMap<String, String>>,
    uri: &str,
    base: &Path,
) -> bool {
    let Ok(url) = uri_to_url(uri) else {
        return true;
    };
    let Some(provider) = registry.get_provider(url.scheme()) else {
        return true;
    };
    let Ok(path) = provider.extract_path(&url) else {
        return true;
    };
    // The prefix includes the base's storage options, including the Azure account.
    let same_store = match registry.calculate_object_store_prefix(uri, storage_options) {
        Ok(prefix) => super::blob::may_be_same_store(registry, store, url.scheme(), &prefix),
        Err(_) => true,
    };
    if !same_store {
        return false;
    }
    if !is_local_scheme(store.scheme()) || !is_local_scheme(url.scheme()) {
        return path == *base;
    }
    if path == *base {
        return true;
    }
    let local = object_store::local::LocalFileSystem::new();
    let identify = |path: &Path| {
        local
            .path_to_filesystem(path)
            .ok()
            .and_then(|path| directory_identity(&path))
    };
    identify(&path)
        .zip(identify(base))
        .is_none_or(|(path, base)| path == base)
}

#[cfg(unix)]
fn directory_identity(path: &std::path::Path) -> Option<(u64, u64)> {
    let metadata = std::fs::metadata(path).ok()?;
    Some((metadata.dev(), metadata.ino()))
}

// Stable std exposes a file identity only on unix, so the canonical path stands in.
#[cfg(not(unix))]
fn directory_identity(path: &std::path::Path) -> Option<std::path::PathBuf> {
    std::fs::canonicalize(path).ok()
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

    let filename = filename.as_ref();
    let uuid_start = filename.len().checked_sub(uuid::fmt::Hyphenated::LENGTH)?;
    if uuid_start == 0 || filename.as_bytes().get(uuid_start - 1) != Some(&b'-') {
        return None;
    }
    let (Some(manifest_filename), Some(uuid_suffix)) =
        (filename.get(..uuid_start - 1), filename.get(uuid_start..))
    else {
        return None;
    };

    if uuid::Uuid::parse_str(uuid_suffix).is_err() {
        return None;
    }
    ManifestNamingScheme::parse_detached_version(manifest_filename).or_else(|| {
        ManifestNamingScheme::detect_scheme(manifest_filename)?.parse_version(manifest_filename)
    })
}

#[derive(Debug)]
struct DeleteExecution {
    concurrency: usize,
    permits: tokio::sync::Semaphore,
    limiter: Option<tokio::sync::Mutex<tokio::time::Interval>>,
}

#[derive(Clone, Debug)]
struct CleanupTask<'a> {
    // Shared by every manifest and cascaded branch in this run, including previews.
    managed_scan_permits: Arc<Semaphore>,
    delete_execution: Option<Arc<DeleteExecution>>,
    dataset: &'a Dataset,
    policy: CleanupPolicy,
    retention_policy: Option<Vec<CleanupRule>>,
    action: CleanupAction,
    read_version: u64,
    ignored_manifests: HashSet<Path>,
    track_removed_manifests: bool,
    include_referenced_branches: bool,
    canonical_local_data_dir: OnceCell<Option<PathBuf>>,
}

/// Cache identity includes the cleanup owner's base IDs.
/// The same fragment can have different referenced paths for different owners.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct ManagedScanKey {
    store_prefix: String,
    data_dir: Path,
    bases: Vec<(u32, String, bool)>,
    owner_base_ids: BTreeSet<Option<u32>>,
    fragment: Vec<u8>,
    fields: Vec<arrow_schema::Field>,
    field_ids: Vec<i32>,
    retained: bool,
}

/// A manifest that has aged out and is queued for deletion.
#[derive(Clone, Debug)]
struct ExpiredManifest {
    version: u64,
    /// Size from the manifest listing. `None` means it must be fetched before it can
    /// be counted in `RemovalStats::bytes_removed`.
    size_bytes: Option<u64>,
}

/// Information about the dataset that we learn by inspecting all of the manifests
#[derive(Clone, Debug, Default)]
struct CleanupInspection {
    // Completed scans have already added their paths to the sets below. Keep
    // only whether they found owner paths, not another copy of all references.
    managed_scans: HashMap<ManagedScanKey, Arc<OnceCell<bool>>>,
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
    /// The earliest timestamp of all retained manifests.
    earliest_retained_manifest_time: Option<DateTime<Utc>>,
    /// The latest timestamp of all manifests that will be removed.
    latest_deleted_manifest_time: Option<DateTime<Utc>>,
}

impl CleanupInspection {
    fn retain_external_local_data(&mut self, data: Vec<((String, u32), LocalExternalData)>) {
        for (binding, files) in data {
            match self.local_external_data.entry(binding) {
                Entry::Occupied(mut entry) => entry.get_mut().paths.extend(files.paths),
                Entry::Vacant(entry) => {
                    entry.insert(files);
                }
            }
        }
    }

    /// Retained-manifest floor of the cutoff for `read_dir_all(..., unmodified_since)`.
    ///
    /// When every retained version is newer than every deleted one, the files of
    /// deleted versions are all at or below this floor. A tagged old version (or
    /// any other sparse retain) pulls it below files of newer deleted versions
    /// ([#8705](https://github.com/lance-format/lance/issues/8705)), so the cutoff
    /// is dropped then, as for `_indices/`. Callers raise it to the unverified
    /// threshold, since files no manifest references can be newer than the floor.
    /// Only meaningful when `delete_unverified` is off: the fast path in
    /// `process_manifest_file` does not record commit times.
    fn listing_unmodified_since(&self) -> Option<DateTime<Utc>> {
        match (
            self.earliest_retained_manifest_time,
            self.latest_deleted_manifest_time,
        ) {
            (Some(retained), Some(deleted)) if deleted > retained => None,
            (retained, _) => retained,
        }
    }
}

/// Whether `error` reading the manifest at `location` under `base` means a
/// detached version was removed after it was listed. Nothing removes a detached
/// manifest at its canonical path but its owner, and a detached version without
/// one cannot be checked out, so none of its files need keeping.
fn is_removed_detached_version(location: &ManifestLocation, base: &Path, error: &Error) -> bool {
    is_detached_version(location.version)
        && location.path == ManifestNamingScheme::V2.manifest_path(base, location.version)
        && error.is_not_found()
}

async fn read_cleanup_manifest(
    object_store: &ObjectStore,
    location: &ManifestLocation,
    include_indexes: bool,
) -> Result<(Manifest, Vec<IndexMetadata>)> {
    let manifest = read_manifest(object_store, &location.path, location.size).await?;
    ensure_can_read_manifest(&manifest)?;
    let indexes = if include_indexes {
        ensure_can_write_manifest(&manifest)?;
        read_manifest_indexes(object_store, location, &manifest).await?
    } else {
        Vec::new()
    };
    Ok((manifest, indexes))
}

/// Reads the manifest listed at `location` under `base` and its index section,
/// returning the location actually read. A detached version's staging copy is
/// deleted once the commit is finalized, after it is copied to the canonical path,
/// so a staging copy that is gone when read is retried at the canonical path.
async fn read_listed_manifest(
    object_store: &ObjectStore,
    location: ManifestLocation,
    base: &Path,
    include_indexes: bool,
) -> (ManifestLocation, Result<(Manifest, Vec<IndexMetadata>)>) {
    let canonical = ManifestNamingScheme::V2.manifest_path(base, location.version);
    match read_cleanup_manifest(object_store, &location, include_indexes).await {
        Err(error)
            if is_detached_version(location.version)
                && location.path != canonical
                && error.is_not_found() =>
        {
            let location = ManifestLocation {
                path: canonical,
                size: None,
                e_tag: None,
                ..location
            };
            let read = read_cleanup_manifest(object_store, &location, include_indexes).await;
            (location, read)
        }
        read => (location, read),
    }
}

/// The data files of a fragment that hold its blob descriptors: every data file
/// holding a blob field, `None` for one in another base.
struct BlobDescriptorFiles {
    data: Vec<Option<Path>>,
}

impl BlobDescriptorFiles {
    fn new(dataset: &Dataset, fragment: &Fragment, blob_field_ids: &[i32]) -> Self {
        let data = fragment
            .files
            .iter()
            .filter(|file| file.fields.iter().any(|id| blob_field_ids.contains(id)))
            .map(|file| {
                file.base_id
                    .is_none()
                    .then(|| file.path_in(dataset.data_dir(), &dataset.table_state.object_store))
            })
            .collect();
        Self { data }
    }

    /// Whether the descriptors are gone: every data file holding a blob field is
    /// missing. A file in another base counts as present. A missing deletion file
    /// does not count, since the data files still hold the descriptors.
    async fn removed(&self, store: &ObjectStore) -> Result<bool> {
        if self.data.is_empty() {
            return Ok(false);
        }
        for path in &self.data {
            match path {
                Some(path) if !store.exists(path).await? => {}
                _ => return Ok(false),
            }
        }
        Ok(true)
    }
}

/// A file missing from the managed blob scan of a detached version. Removing the
/// version's manifest drops the version and lets cleanup run. Reported as an IO
/// error; `is_not_found()` still sees the missing file through its source.
#[derive(Debug)]
struct DetachedBlobScanError {
    version: u64,
    fragment_id: usize,
    manifest: Path,
    source: Error,
}

impl std::fmt::Display for DetachedBlobScanError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "cannot read the managed blobs of fragment {} of detached version {}: {}. \
             Remove {} if the version is no longer needed",
            self.fragment_id, self.version, self.source, self.manifest
        )
    }
}

impl std::error::Error for DetachedBlobScanError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.source)
    }
}

/// If a file cannot be verified then it will only be deleted if it is at least
/// this many days old.
const UNVERIFIED_THRESHOLD_DAYS: i64 = 7;
/// Paths handed to one bulk-delete request. S3's `DeleteObjects` accepts up to
/// 1000 keys per request; other stores may split or process them individually.
const BULK_DELETE_BATCH_FILES: usize = 1_000;
/// Below this many paths a single-object delete per path issues no more requests than
/// a bulk request, while preserving precise per-path outcomes.
const BULK_DELETE_MIN_FILES: usize = 100;
const DEFAULT_EXPLANATION_MAX_CANDIDATE_FILES: usize = 1_000;
/// Overlap fragment I/O even for a single manifest without queuing all its scans.
/// The operation's shared permits bound active scans across manifests and branches.
const MANAGED_FRAGMENT_SCAN_CONCURRENCY: usize = 8;

/// Builder-style cleanup operation.
///
/// Call [`Self::explain`] for a read-only explanation of what cleanup would
/// remove, or [`Self::execute`] to re-evaluate the current dataset state and
/// delete files.
pub struct CleanupOperation<'a> {
    dataset: &'a Dataset,
    policy: CleanupPolicy,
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
            max_candidate_files: DEFAULT_EXPLANATION_MAX_CANDIDATE_FILES,
            delete_concurrency: None,
            delete_rate_limit: None,
            retention_policy: None,
        }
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
        let warnings = if result.candidate_files_truncated {
            vec![format!(
                "candidate_files truncated to {} entries",
                self.max_candidate_files
            )]
        } else {
            Vec::new()
        };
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
    pub async fn execute(&self) -> Result<RemovalStats> {
        info!(target: TRACE_DATASET_EVENTS, event=DATASET_CLEANING_EVENT, uri=&self.dataset.table_state.uri);
        let cleanup = CleanupTask::new(self, CleanupAction::Execute)?;
        Ok(cleanup.run().await?.stats)
    }
}

impl<'a> CleanupTask<'a> {
    fn new(operation: &CleanupOperation<'a>, action: CleanupAction) -> Result<Self> {
        let track_removed_manifests = operation.policy.clean_referenced_branches;
        let include_referenced_branches = action.candidate_file_limit().is_some();
        Self::new_with_ignored_manifests(
            operation,
            action,
            HashSet::new(),
            track_removed_manifests,
            include_referenced_branches,
            None,
            None,
        )
    }

    fn new_with_ignored_manifests(
        operation: &CleanupOperation<'a>,
        action: CleanupAction,
        ignored_manifests: HashSet<Path>,
        track_removed_manifests: bool,
        include_referenced_branches: bool,
        mut delete_execution: Option<Arc<DeleteExecution>>,
        managed_scan_permits: Option<Arc<Semaphore>>,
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
        if action.deletes_files() && delete_execution.is_none() {
            let concurrency = operation
                .delete_concurrency
                .unwrap_or_else(|| operation.dataset.table_state.object_store.io_parallelism());
            validate_delete_concurrency(concurrency)?;
            delete_execution = Some(Arc::new(DeleteExecution {
                concurrency,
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
                operation.dataset.table_state.object_store.io_parallelism(),
            ))
        });
        Ok(Self {
            managed_scan_permits,
            delete_execution,
            dataset: operation.dataset,
            policy: operation.policy.clone(),
            retention_policy: operation.retention_policy.clone(),
            action,
            read_version,
            ignored_manifests,
            track_removed_manifests,
            include_referenced_branches,
            canonical_local_data_dir: OnceCell::new(),
        })
    }

    /// The commit `KeepOne` ages are measured from.
    async fn resolve_thinning_anchor(&self) -> Result<ThinningAnchor> {
        // Other readers can use a durable hint even when this process disables it.
        let hinted_version = if !self
            .dataset
            .table_state
            .object_store
            .list_is_lexically_ordered
        {
            read_version_hint(
                &self.dataset.table_state.object_store,
                &self.dataset.table_state.base,
            )
            .await?
        } else {
            None
        };
        let hinted_manifest = if let Some(version) = hinted_version {
            let result = async {
                let location = self
                    .dataset
                    .table_state
                    .commit_handler
                    .resolve_version_location(
                        &self.dataset.table_state.base,
                        version,
                        self.dataset.table_state.object_store.inner.as_ref(),
                    )
                    .await?;
                let manifest = read_manifest(
                    &self.dataset.table_state.object_store,
                    &location.path,
                    location.size,
                )
                .await?;
                ensure_can_read_manifest(&manifest)?;
                Ok::<_, Error>(manifest)
            }
            .await;
            match result {
                Ok(manifest) => Some(manifest),
                // Explicit expiration can remove an old hint target. Discovery
                // also falls back to listing when that target no longer exists.
                Err(error) if error.is_not_found() && version < self.read_version => None,
                Err(error) => return Err(error),
            }
        } else {
            None
        };
        let manifest = hinted_manifest.as_ref().unwrap_or(&self.dataset.manifest);
        Ok(ThinningAnchor {
            timestamp: manifest.timestamp(),
            version: manifest.version,
        })
    }

    async fn run(self) -> Result<CleanupRunResult> {
        let now = utc_now();
        // Measure unverified file age at the start of manifest discovery so
        // files cannot age into eligibility while this run inspects manifests.
        let verification_threshold =
            now - TimeDelta::try_days(UNVERIFIED_THRESHOLD_DAYS).expect("TimeDelta::try_days");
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
        let mut final_result = CleanupRunResult::default();
        let candidate_file_limit = self.action.candidate_file_limit();
        let referenced_branches = self.find_referenced_branches().await?;
        let expiring_sources = self
            .expiring_branch_sources(&referenced_branches, &expiry)
            .await?;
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
            if self.policy.clean_referenced_branches {
                final_result.merge(
                    self.clean_referenced_branches(&cascade_candidates).await?,
                    candidate_file_limit,
                );
            }
        }

        // we process all manifest files in parallel to figure
        // out which files are referenced by valid manifests

        // get protected manifests first, and include those in process_manifests
        // pass on option to process manifests around whether to return error
        // or clean around the manifest
        let tags = self.dataset.tags().list().await?;
        let current_branch = &self.dataset.manifest.branch;

        // Only retain tags on the current branch.
        // Tags on other branches would take effect in retain_branch_lineage_files
        let tagged_versions: HashSet<u64> = tags
            .values()
            .filter(|tag| match (tag.branch.as_ref(), current_branch.as_ref()) {
                (Some(branch_of_tag), Some(current_branch)) => branch_of_tag == current_branch,
                (None, None) => true,
                _ => false,
            })
            .map(|tag_content| tag_content.version)
            .collect();

        // Discover retained branch roots before classifying their files. A source
        // version that remains in history must keep its entire snapshot, including
        // files that descendants no longer use. Descendants may also write files
        // into this dataset's managed directories after branching, so their
        // references matter even if their source version is already retained.
        let mut inspection = CleanupInspection::default();
        if !referenced_branches.is_empty() {
            let ignored_manifests: HashSet<_> = final_result
                .removed_manifests
                .union(&self.ignored_manifests)
                .cloned()
                .collect();
            inspection = self
                .retain_branch_lineage_files(
                    inspection,
                    &referenced_branches,
                    &expiring_sources,
                    &ignored_manifests,
                )
                .await?
        };
        let branch_held = std::mem::take(&mut inspection.branch_referenced_versions);
        let expiry = expiry
            .with_tagged(tagged_versions)
            .with_branch_held(branch_held);
        let inspection = self.process_manifests(&expiry, inspection).await?;

        if self.policy.error_if_tagged_old_versions && !inspection.tagged_old_versions.is_empty() {
            return Err(tagged_old_versions_cleanup_error(
                &tags,
                &inspection.tagged_old_versions,
            ));
        }

        final_result.merge(
            self.delete_unreferenced_files(inspection, verification_threshold)
                .await?,
            candidate_file_limit,
        );
        Ok(final_result)
    }

    #[instrument(level = "debug", skip_all)]
    async fn process_manifests(
        &'a self,
        expiry: &VersionExpiry,
        inspection: CleanupInspection,
    ) -> Result<CleanupInspection> {
        let inspection = Mutex::new(inspection);
        let survivors = Mutex::new(ThinningSurvivors::default());
        self.manifest_locations(&self.dataset.table_state.base)
            .try_filter(|location| future::ready(!self.ignored_manifests.contains(&location.path)))
            .try_for_each_concurrent(
                self.dataset.table_state.object_store.io_parallelism(),
                |location| {
                    let (inspection, survivors) = (&inspection, &survivors);
                    async move {
                        if let Some(candidate) = self
                            .process_manifest_file(location.clone(), inspection, expiry, false)
                            .await?
                        {
                            survivors.lock().unwrap().offer(candidate, location);
                        }
                        Ok(())
                    }
                },
            )
            .await?;
        // Survivors are only known once every manifest has been seen. Re-read
        // one manifest per occupied bucket, keeping the planning pass bounded by
        // bucket count rather than retaining large manifests in memory.
        stream::iter(survivors.into_inner().unwrap().into_survivors().map(Ok))
            .try_for_each_concurrent(
                self.dataset.table_state.object_store.io_parallelism(),
                |location| {
                    let inspection = &inspection;
                    async move {
                        self.process_manifest_file(location, inspection, expiry, true)
                            .await
                            .map(|_| ())
                    }
                },
            )
            .await?;
        Ok(inspection.into_inner().unwrap())
    }

    /// The manifests under `base`, detached ones included. A detached version is
    /// outside the version history, so it never expires, but whoever committed it
    /// can still check it out.
    fn manifest_locations<'b>(
        &'b self,
        base: &'b Path,
    ) -> stream::BoxStream<'b, Result<ManifestLocation>> {
        let commit_handler = &self.dataset.table_state.commit_handler;
        let object_store = &self.dataset.table_state.object_store;
        // A staging copy of a detached manifest shares its name prefix and is deleted
        // once the commit is finalized. It is the version's manifest only while the
        // commit handler names it, as when the copy to the canonical path failed.
        // If the handler no longer names a listed copy, the version may have been
        // finalized after the listing passed its canonical path, so that path is
        // read if it exists.
        let detached = commit_handler
            .list_detached_manifest_locations(base, object_store)
            .try_filter_map(move |location| async move {
                let canonical = ManifestNamingScheme::V2.manifest_path(base, location.version);
                if location.path == canonical
                    || commit_handler
                        .is_manifest_path_authoritative(
                            base,
                            location.version,
                            &location.path,
                            object_store.inner.as_ref(),
                        )
                        .await?
                {
                    return Ok(Some(location));
                }
                Ok(object_store
                    .exists(&canonical)
                    .await?
                    .then_some(ManifestLocation {
                        path: canonical,
                        size: None,
                        e_tag: None,
                        ..location
                    }))
            });
        commit_handler
            .list_manifest_locations(base, object_store, false)
            .chain(detached)
            .boxed()
    }

    async fn inspect_managed_blobs(
        &self,
        dataset: &Dataset,
        retained: bool,
        inspection: &Mutex<CleanupInspection>,
    ) -> Result<bool> {
        let names = dataset
            .schema()
            .fields
            .iter()
            .filter(|field| super::blob::field_contains_blob(field))
            .map(|field| field.name.as_str())
            .collect::<Vec<_>>();
        if names.is_empty() {
            return Ok(false);
        }
        let projection = dataset.schema().project(&names)?;
        let fields = projection
            .fields
            .iter()
            .map(arrow_schema::Field::from)
            .collect::<Vec<_>>();
        let field_ids = projection.field_ids();
        let mut bases = dataset
            .manifest
            .base_paths
            .iter()
            .map(|(id, base)| (*id, base.path.clone(), base.is_dataset_root))
            .collect::<Vec<_>>();
        bases.sort_unstable();
        let owner_base_ids = self.parent_base_ids(&dataset.manifest);
        // Earlier releases removed files that only detached versions referenced. When
        // every data file holding a detached fragment's blob fields is gone, this
        // version stops protecting that fragment's managed blobs; any other missing
        // file fails cleanup naming the version.
        let detached_manifest = is_detached_version(dataset.manifest.version)
            .then(|| dataset.manifest_location().path.clone());
        stream::iter(dataset.get_fragments())
            .map(|fragment| {
                let key = ManagedScanKey {
                    store_prefix: dataset.table_state.object_store.store_prefix.clone(),
                    data_dir: dataset.data_dir(),
                    bases: bases.clone(),
                    owner_base_ids: owner_base_ids.clone(),
                    fragment: lance_table::format::pb::DataFragment::from(fragment.metadata())
                        .encode_to_vec(),
                    fields: fields.clone(),
                    field_ids: field_ids.clone(),
                    retained,
                };
                let cell = inspection
                    .lock()
                    .unwrap()
                    .managed_scans
                    .entry(key)
                    .or_default()
                    .clone();
                let scan_owner_base_ids = owner_base_ids.clone();
                let descriptor_files = detached_manifest
                    .is_some()
                    .then(|| BlobDescriptorFiles::new(dataset, fragment.metadata(), &field_ids));
                let detached_manifest = detached_manifest.clone();
                let version = dataset.manifest.version;
                let fragment_id = fragment.id();
                let store = dataset.table_state.object_store.clone();
                async move {
                    let scanned = cell
                        .get_or_try_init(|| async {
                            // Duplicate waiters must not consume the scan budget.
                            let _permit =
                                self.managed_scan_permits.acquire().await.map_err(|e| {
                                    Error::internal(format!(
                                        "cleanup managed scan semaphore closed: {e}"
                                    ))
                                })?;
                            let paths = super::blob::managed_paths(
                                dataset,
                                self.dataset,
                                &scan_owner_base_ids,
                                fragment.scan(),
                            )
                            .await?;
                            let paths: Vec<_> = paths
                                .into_iter()
                                .filter(|path| {
                                    in_blob_deletion_scope(&self.dataset.table_state.base, path)
                                })
                                .collect();
                            let found = !paths.is_empty();
                            let mut inspection = inspection.lock().unwrap();
                            for path in paths {
                                let relative = remove_prefix(&path, &self.dataset.table_state.base);
                                if retained {
                                    inspection
                                        .verified_files
                                        .managed_blob_paths
                                        .remove(&relative);
                                    inspection
                                        .referenced_files
                                        .managed_blob_paths
                                        .insert(relative);
                                } else if !inspection
                                    .referenced_files
                                    .managed_blob_paths
                                    .contains(&relative)
                                {
                                    // Retained references win regardless of scan completion order.
                                    inspection
                                        .verified_files
                                        .managed_blob_paths
                                        .insert(relative);
                                }
                            }
                            Ok::<_, Error>(found)
                        })
                        .await
                        .copied();
                    match scanned {
                        Ok(has_paths) => Ok(has_paths),
                        // An expired descriptor can disappear during concurrent cleanup.
                        // Leave failed cells uninitialized so subsequent scans can retry.
                        Err(error) if !retained && error.is_not_found() => Ok(false),
                        Err(error) if error.is_not_found() => {
                            match (descriptor_files, detached_manifest) {
                                (Some(files), _) if files.removed(&store).await? => {
                                    warn!(
                                        version,
                                        fragment_id,
                                        error = %error,
                                        "Not protecting the managed blobs of a detached version's \
                                         fragment whose blob data files are gone"
                                    );
                                    Ok(false)
                                }
                                (_, Some(manifest)) => {
                                    Err(Error::io_source(Box::new(DetachedBlobScanError {
                                        version,
                                        fragment_id,
                                        manifest,
                                        source: error,
                                    })))
                                }
                                _ => Err(error),
                            }
                        }
                        Err(error) => Err(error),
                    }
                }
            })
            .buffer_unordered(MANAGED_FRAGMENT_SCAN_CONCURRENCY)
            .try_fold(false, |found, scanned| future::ready(Ok(found || scanned)))
            .await
    }

    /// Returns the thinning candidate when the manifest expires unless it
    /// survives its bucket.
    async fn process_manifest_file(
        &self,
        location: ManifestLocation,
        inspection: &Mutex<CleanupInspection>,
        expiry: &VersionExpiry,
        retain_bucket_survivor: bool,
    ) -> Result<Option<ThinningCandidate>> {
        // Reading an expired manifest only ever produced `verified_files`, the evidence
        // that a file came from a version we are deleting. `delete_unverified` says that
        // evidence is not required, so there is nothing left to learn from the read: the
        // path, version, size and store identity all come from the listing.
        //
        // This is the whole cost on a table that has accumulated versions faster than it
        // cleaned them, where almost every manifest is expired. Retained branch roots
        // must also be read so all of their files join the working set.
        if self.policy.delete_unverified && expiry.is_expired_by_version(location.version) {
            let mut inspection = inspection.lock().unwrap();
            inspection.old_manifests.insert(
                location.path.clone(),
                ExpiredManifest {
                    version: location.version,
                    size_bytes: location.size,
                },
            );
            if let Some(identity) = location.identity {
                inspection
                    .retired_records
                    .insert(location.version, identity);
            }
            // The commit time stays unknown, which is safe because `delete_unverified`
            // lists without a cutoff.
            return Ok(None);
        }

        // TODO: We can't cleanup invalid manifests.  There is no way to distinguish
        // between an invalid manifest and a temporary I/O error.  It's also not safe
        // to ignore a manifest error because if it is a temporary I/O error and we
        // ignore it then we might delete valid data files thinking they are not
        // referenced.

        let (location, manifest_and_indexes) = read_listed_manifest(
            &self.dataset.table_state.object_store,
            location,
            &self.dataset.table_state.base,
            true,
        )
        .await;
        let (manifest, indexes) = match manifest_and_indexes {
            Ok(manifest_and_indexes) => manifest_and_indexes,
            Err(error)
                if is_removed_detached_version(
                    &location,
                    &self.dataset.table_state.base,
                    &error,
                ) =>
            {
                debug!(
                    manifest_version = location.version,
                    manifest_path = %location.path,
                    "Skipping detached manifest removed after it was listed"
                );
                return Ok(None);
            }
            Err(error) if location.version < self.read_version && error.is_not_found() => {
                // Another cleanup may remove an old manifest after this cleanup lists it.
                // The current manifest is never safe to skip because it anchors our snapshot.
                debug!(
                    manifest_version = location.version,
                    read_version = self.read_version,
                    manifest_path = %location.path,
                    "Skipping old manifest removed by concurrent cleanup"
                );
                // Its record may still be there if that cleanup stopped early.
                if let Some(identity) = location.identity {
                    inspection
                        .lock()
                        .unwrap()
                        .retired_records
                        .insert(location.version, identity);
                }
                return Ok(None);
            }
            Err(error) => return Err(error),
        };
        let manifest = Arc::new(manifest);
        let is_detached = is_detached_version(manifest.version);
        let verdict = expiry.classify(manifest.version, manifest.timestamp());
        let in_working_set = retain_bucket_survivor || verdict.is_retained();
        if manifest.has_managed_blobs() {
            let snapshot = self
                .dataset
                .checkout_version((manifest.branch.as_deref(), Some(manifest.version)))
                .await?;
            self.inspect_managed_blobs(&snapshot, in_working_set, inspection)
                .await?;
        }
        let base_data = self.base_data_references(&manifest, in_working_set).await?;
        let mut inspection = inspection.lock().unwrap();

        // Track tagged old versions in case we want to return a `CleanupError` later.
        if verdict == ExpiryVerdict::TaggedOld {
            inspection.tagged_old_versions.insert(manifest.version);
        }

        self.process_manifest(
            &manifest,
            &indexes,
            in_working_set,
            base_data,
            &mut inspection,
        )?;
        let commit_ts = manifest.timestamp();
        if !in_working_set {
            inspection.old_manifests.insert(
                location.path.clone(),
                ExpiredManifest {
                    version: manifest.version,
                    // Carried from the listing so the delete phase need not HEAD
                    // every manifest just to report bytes removed.
                    size_bytes: location.size,
                },
            );
            if let Some(identity) = location.identity.clone() {
                inspection
                    .retired_records
                    .insert(manifest.version, identity);
            }
            match inspection.latest_deleted_manifest_time {
                Some(ts) if commit_ts <= ts => {}
                _ => inspection.latest_deleted_manifest_time = Some(commit_ts),
            }
        } else {
            if retain_bucket_survivor {
                inspection.old_manifests.remove(&location.path);
                inspection.retired_records.remove(&manifest.version);
            }
            // Detached versions do not move the retained-manifest cutoff; their own
            // files are referenced either way.
            if !is_detached {
                match inspection.earliest_retained_manifest_time {
                    Some(ts) if commit_ts >= ts => {}
                    _ => inspection.earliest_retained_manifest_time = Some(commit_ts),
                }
            }
        }
        Ok(match verdict {
            ExpiryVerdict::Thinned(candidate) if !in_working_set => Some(candidate),
            _ => None,
        })
    }

    fn process_manifest(
        &self,
        manifest: &Manifest,
        indexes: &Vec<IndexMetadata>,
        in_working_set: bool,
        mut base_data: BaseDataReferences,
        inspection: &mut MutexGuard<CleanupInspection>,
    ) -> Result<()> {
        // If this part of our working set then update referenced_files.  Otherwise, just mark the
        // file as verified.
        inspection.skip_local_data_gc |= base_data.skip_local_data_gc;
        inspection.retain_external_local_data(std::mem::take(&mut base_data.local_external_data));
        let referenced_files = if in_working_set {
            &mut inspection.referenced_files
        } else {
            &mut inspection.verified_files
        };

        let primary_data_dir = Path::from("data");
        for fragment in manifest.fragments.iter() {
            for file in fragment.referenced_lance_files() {
                let directory = match file.base_id {
                    None => Some(&primary_data_dir),
                    Some(id) => base_data.directories.get(&id),
                };
                if let Some(directory) = directory {
                    base_data.record_data_file(
                        referenced_files,
                        file,
                        directory,
                        &self.dataset.table_state.object_store,
                    )?;
                }
            }
            let delpath = fragment
                .deletion_file
                .as_ref()
                .filter(|delfile| !delfile.is_inline())
                .map(|delfile| {
                    deletion_file_path(&self.dataset.table_state.base, fragment.id, delfile)
                });
            if let Some(delpath) = delpath {
                let relative_path = remove_prefix(&delpath, &self.dataset.table_state.base);
                referenced_files.delete_paths.insert(relative_path);
            }
        }
        if let Some(relative_tx_path) = &manifest.transaction_file {
            referenced_files
                .tx_paths
                .insert(Path::parse(TRANSACTIONS_DIR)?.join(relative_tx_path.as_str()));
        }

        for index in indexes {
            let uuid_str = index.uuid.to_string();
            referenced_files.index_uuids.insert(uuid_str);
        }

        // Tagged FRI entries are recorded for row-map reference resolution
        // (their content is decoded later, once per unique entry). A v0 entry
        // cannot reference row maps, so v0-only datasets record nothing.
        for index in indexes {
            if index.name == lance_index::frag_reuse::FRAG_REUSE_INDEX_NAME
                && index.index_version != 0
            {
                let entry = inspection
                    .frag_reuse_entries
                    .entry(index.uuid)
                    .or_insert_with(|| (index.clone(), false));
                entry.1 |= in_working_set;
                if !is_detached_version(manifest.version) {
                    inspection.attached_frag_reuse_entries.insert(index.uuid);
                }
            }
        }
        Ok(())
    }

    /// Locate data referenced through registered bases within the primary listing.
    /// A foreign base must not verify an identically named primary-store object.
    async fn base_data_references(
        &self,
        manifest: &Arc<Manifest>,
        retained: bool,
    ) -> Result<BaseDataReferences> {
        let registry = self.dataset.session.store_registry();
        let store = &self.dataset.table_state.object_store;
        let primary_data_dir = self.dataset.data_dir();
        let mut references = BaseDataReferences::default();
        if manifest.base_paths.is_empty() {
            return Ok(references);
        }
        let data_files = || {
            manifest
                .fragments
                .iter()
                .flat_map(Fragment::referenced_lance_files)
        };
        let local_owner = is_local_scheme(store.scheme());
        let used_bases: RoaringBitmap = if local_owner {
            data_files().filter_map(|file| file.base_id).collect()
        } else {
            RoaringBitmap::new()
        };
        let bases_with_nested_paths: RoaringBitmap = data_files()
            .filter(|file| file.path.contains('/'))
            .filter_map(|file| file.base_id)
            .collect();
        let snapshot = self
            .dataset
            .table_view()
            .try_with_manifest_view(Arc::clone(manifest))?;
        let mut external_local_dirs = HashMap::new();
        for (&id, base) in &manifest.base_paths {
            if local_owner && !used_bases.contains(id) {
                continue;
            }
            let Ok(url) = uri_to_url(&base.path) else {
                references.skip_local_data_gc |= local_owner && retained;
                continue;
            };
            let local = local_owner && is_local_scheme(url.scheme());
            let Some(path) = registry
                .get_provider(url.scheme())
                .and_then(|provider| provider.extract_path(&url).ok())
            else {
                references.skip_local_data_gc |= local && retained;
                continue;
            };
            let data_dir = if base.is_dataset_root {
                path.join("data")
            } else {
                path
            };
            if local {
                let Some(owner) = self
                    .canonical_local_data_dir
                    .get_or_try_init(|| store.canonicalize_local_path(&primary_data_dir))
                    .await?
                else {
                    references.skip_local_data_gc |= retained;
                    continue;
                };
                // An older or branch manifest can assign this ID to a different directory.
                let base_store = snapshot.object_store(Some(id)).await?;
                let Some(directory) = base_store.canonicalize_local_path(&data_dir).await? else {
                    references.skip_local_data_gc |= retained;
                    continue;
                };
                if let Some(relative) = relative_local_data_path(owner, &directory)? {
                    references.directories.insert(id, relative);
                } else if retained {
                    external_local_dirs.insert(
                        id,
                        (
                            (base.path.clone(), id),
                            data_dir,
                            LocalExternalData {
                                store: base_store,
                                paths: HashSet::new(),
                            },
                        ),
                    );
                }
            } else {
                let params = self.dataset.store_params_for_base(Some(base));
                let prefix = registry
                    .calculate_object_store_prefix(&base.path, params.storage_options())
                    .ok();
                let may_share_store = prefix.as_ref() == Some(&store.store_prefix)
                    || (retained
                        && prefix.as_ref().is_none_or(|prefix| {
                            super::blob::may_be_same_store(&registry, store, url.scheme(), prefix)
                        }));
                if let Some(parts) = may_share_store
                    .then(|| data_dir.prefix_match(&primary_data_dir))
                    .flatten()
                {
                    let relative = Path::from_iter(std::iter::once("data".into()).chain(parts));
                    references.directories.insert(id, relative);
                    if bases_with_nested_paths.contains(id) {
                        let base_store = snapshot.object_store(Some(id)).await?;
                        if base_store.uses_opendal_path_encoding()
                            != store.uses_opendal_path_encoding()
                        {
                            references
                                .bases_with_different_path_encoding
                                .insert(id, base_store);
                        }
                    }
                }
            }
        }

        if !external_local_dirs.is_empty() {
            // Defer physical identity checks until local data becomes a
            // deletion candidate. Deduplicate the paths across snapshots.
            for file in data_files() {
                if let Some((_, directory, files)) =
                    file.base_id.and_then(|id| external_local_dirs.get_mut(&id))
                {
                    files
                        .paths
                        .insert(file.path_in(directory.clone(), &files.store));
                }
            }
            references.local_external_data.extend(
                external_local_dirs
                    .into_values()
                    .map(|(binding, _, files)| (binding, files)),
            );
        }
        Ok(references)
    }

    #[instrument(
        level = "debug",
        skip_all,
        fields(
            old_versions = inspection.old_manifests.len(),
            bytes_removed = tracing::field::Empty,
            data_files_removed = tracing::field::Empty,
            transaction_files_removed = tracing::field::Empty,
            index_files_removed = tracing::field::Empty,
            deletion_files_removed = tracing::field::Empty
        )
    )]
    /// Resolve the row-map ids referenced by the recorded tagged FRI entries
    /// into the inspection's referenced (retained manifests) and verified
    /// (expiring manifests) sets. Returns false when some entry cannot be
    /// interpreted, in which case `_fri/` garbage collection is skipped for
    /// this run: an uninterpretable entry may reference maps invisibly.
    async fn resolve_frag_reuse_map_ids(&self, inspection: &mut CleanupInspection) -> bool {
        let entries = std::mem::take(&mut inspection.frag_reuse_entries);
        for (uuid, (entry, in_working_set)) in entries.iter() {
            let map_ids = async {
                let content =
                    crate::index::frag_reuse::load_raw_frag_reuse_content(self.dataset, entry)
                        .await?;
                let ledger = crate::index::frag_reuse::decode_frag_reuse_ledger_from_content(
                    entry.index_version,
                    &content,
                )
                .await?;
                if ledger.has_unsupported_transitions() {
                    return Err(Error::not_supported(
                        "the tagged FRI history carries transitions this client cannot interpret",
                    ));
                }
                Ok::<Vec<String>, Error>(
                    ledger
                        .transitions()
                        .iter()
                        .filter_map(|transition| {
                            match transition.mapping() {
                            lance_table::system_index::frag_reuse::ledger::Mapping::StablePartition(
                                partition,
                            ) => Some(partition.map_id.clone()),
                            _ => None,
                        }
                        })
                        .collect(),
                )
            }
            .await;
            match map_ids {
                Ok(map_ids) => {
                    let target = if *in_working_set {
                        &mut inspection.referenced_files
                    } else {
                        &mut inspection.verified_files
                    };
                    target.frag_reuse_map_ids.extend(map_ids);
                }
                // Earlier releases removed files that only detached versions referenced.
                // A detached version cannot read an entry whose content is gone, so its
                // row maps need no protection from it.
                Err(error)
                    if error.is_not_found()
                        && !inspection.attached_frag_reuse_entries.contains(uuid) =>
                {
                    warn!(
                        entry_uuid = %uuid,
                        error = %error,
                        "Skipping a fragment reuse index entry of detached versions whose \
                         content is missing"
                    );
                }
                Err(error) => {
                    warn!(
                        entry_uuid = %uuid,
                        error = %error,
                        "Cannot resolve the row-map references of a fragment reuse index \
                         entry; skipping _fri garbage collection for this run"
                    );
                    return false;
                }
            }
        }
        true
    }

    async fn delete_unreferenced_files(
        &self,
        mut inspection: CleanupInspection,
        verification_threshold: DateTime<Utc>,
    ) -> Result<CleanupRunResult> {
        let collect_frag_reuse_maps = !inspection.skip_frag_reuse_gc
            && self.resolve_frag_reuse_map_ids(&mut inspection).await;
        if inspection.skip_local_data_gc {
            warn!("Skipping local data garbage collection because a retained base is unresolved");
        }
        let inspection = inspection;
        let cleanup_result = Mutex::new(CleanupRunResult::default());
        let deletes_files = self.action.deletes_files();
        let removes_empty_dirs = matches!(
            self.dataset.table_state.object_store.scheme(),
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
                .data_paths
                .iter()
                .chain(&inspection.referenced_files.sidecar_owners)
                .filter_map(|path| path.as_ref().strip_suffix(".lance"))
                .map(|path| Path::parse(format!("{}/{path}", self.dataset.table_state.base)))
                .collect::<std::result::Result<HashSet<_>, _>>()?
        } else {
            HashSet::new()
        };
        let data_dirs_to_remove = Mutex::new(HashSet::new());
        // Versions whose manifest could not be deleted. Their store records must
        // survive with them: a record outliving its manifest is retired by the next
        // cleanup, but a manifest outliving its record is a lost version.
        let undeleted_manifest_versions = Mutex::new(HashSet::new());
        let candidate_file_limit = self.action.candidate_file_limit();
        let local_data_references = OnceCell::new();

        // Build stream for a managed subtree
        let build_listing_stream = |dir: Path, unmodified_since| {
            let inspection_ref = &inspection;
            let local_data_references = &local_data_references;
            self.dataset
                .table_state
                .object_store
                .read_dir_all(&dir, unmodified_since)
                // A directory that does not exist contributes no candidates.
                // Collapse that into a `None` item instead of rebuilding the
                // stream type, so the common path stays a plain `map` over the
                // listing.
                .map(|result| match result {
                    Ok(obj_meta) => Ok(Some(obj_meta)),
                    Err(error) if error.is_not_found() => Ok(None),
                    Err(error) => Err(error),
                })
                // No per-object `stream::once(..).boxed()`: that boxes and
                // heap-allocates once per listed object, which on a table with
                // millions of files dominates the listing phase.
                .try_filter_map(move |obj_meta| async move {
                    let Some(obj_meta) = obj_meta else {
                        return Ok(None);
                    };
                    // If a file is new-ish then it might be part of an ongoing operation and so we only
                    // delete it if we can verify it is part of an old version.
                    let maybe_in_progress = !self.policy.delete_unverified
                        && obj_meta.last_modified >= verification_threshold;
                    self.cleanup_file_if_not_referenced(
                        obj_meta,
                        maybe_in_progress,
                        inspection_ref,
                        local_data_references,
                    )
                    .await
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
            inspection
                .listing_unmodified_since()
                .map(|cutoff| cutoff.max(verification_threshold))
        };
        let mut streams = vec![
            // Staging manifests can be newer than the latest retained manifest,
            // so a retained-manifest cutoff could hide them indefinitely. Live
            // paths are revalidated against the commit handler instead.
            build_listing_stream(self.dataset.versions_dir(), None),
            build_listing_stream(self.dataset.transactions_dir(), unmodified_since),
            build_listing_stream(self.dataset.data_dir(), unmodified_since),
            build_listing_stream(
                self.dataset.table_state.base.clone().join("_blobs"),
                unmodified_since,
            ),
            // Index UUIDs from manifests being removed are proof that their files are
            // safe to delete. Scan every index artifact while that proof is available;
            // a retained-manifest cutoff can otherwise skip newer artifacts and lose
            // the proof when the old manifests are removed by this cleanup pass.
            build_listing_stream(self.dataset.indices_dir(), None),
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
        let unreferenced_files = stream::select_all(streams).boxed();

        // LocalFileSystem hides its staging files from object listings. They can
        // never be referenced, even inside a retained index or blob directory.
        // Scan without the retained-manifest cutoff: an orphan can be newer than
        // every retained manifest and still age past the unverified threshold.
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
        // Avoid listing every dataset root on remote stores that cannot expose
        // hidden local staging files.
        if self.dataset.table_state.object_store.is_local()
            || self.dataset.table_state.object_store.scheme() == "file-object-store"
        {
            for name in self
                .dataset
                .table_state
                .object_store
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
            .flat_map(|(dir, kind)| {
                self.dataset
                    .table_state
                    .object_store
                    .read_local_staging_files(&dir)
                    .try_filter_map(move |meta| {
                        let can_remove = self.policy.delete_unverified
                            || meta.last_modified < verification_threshold;
                        future::ready(Ok(can_remove.then_some(CleanupFile {
                            path: meta.location,
                            kind,
                            unverified: true,
                            size_bytes: meta.size,
                        })))
                    })
            })
            .boxed();

        let old_manifests = inspection.old_manifests.clone();
        let manifest_files = stream::iter(old_manifests)
            .map(|(path, expired)| async move {
                let size_bytes = expired_manifest_size(
                    &self.dataset.table_state.object_store,
                    &path,
                    expired.size_bytes,
                )
                .await?;
                Ok::<CleanupFile, Error>(CleanupFile {
                    path,
                    kind: CleanupFileKind::Manifest,
                    unverified: false,
                    size_bytes,
                })
            })
            .buffer_unordered(self.dataset.table_state.object_store.io_parallelism())
            .boxed();

        let all_files = stream::iter(vec![
            unreferenced_files,
            local_staging_files,
            manifest_files,
        ])
        .flatten();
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
                    CleanupFileKind::Manifest => {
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
                    (&indices_dir, &index_dirs_to_remove)
                } else {
                    (&data_dir, &data_dirs_to_remove)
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
            let store = self.dataset.table_state.object_store.as_ref();
            let concurrency = execution.concurrency.max(1);
            let batch_size = concurrency.saturating_mul(BULK_DELETE_BATCH_FILES);
            // Not `try_chunks`: it reserves `batch_size` slots up front, which overflows
            // or aborts on allocation for a large but valid `delete_concurrency`.
            let mut files = std::pin::pin!(all_files_to_remove);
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
                if chunk.is_empty() {
                    break;
                }
                Self::delete_chunk(
                    chunk,
                    store,
                    Arc::clone(&execution),
                    concurrency,
                    &inspection.old_manifests,
                    &cleanup_result,
                    &undeleted_manifest_versions,
                    candidate_file_limit,
                    self.track_removed_manifests,
                )
                .await?;
            }

            // Only after the objects are gone: a record that outlives its
            // manifest is retired by the next cleanup, the reverse is a lost
            // version.
            let undeleted = undeleted_manifest_versions.into_inner().unwrap();
            for (version, identity) in &inspection.retired_records {
                if undeleted.contains(version) {
                    continue;
                }
                self.dataset
                    .table_state
                    .commit_handler
                    .forget_version(&self.dataset.table_state.base, *version, identity)
                    .await?;
            }

            if removes_empty_dirs {
                for (root, retained_dirs, dirs_to_remove) in [
                    (indices_dir, retained_index_dirs, index_dirs_to_remove),
                    (data_dir, retained_data_dirs, data_dirs_to_remove),
                ] {
                    let verified_dirs = dirs_to_remove.into_inner().map_err(|error| {
                        Error::internal(format!(
                            "Failed to read cleanup directory candidates: {error}"
                        ))
                    })?;
                    if let Err(error) = self
                        .dataset
                        .table_state
                        .object_store
                        .remove_empty_dirs(
                            root.clone(),
                            retained_dirs,
                            verified_dirs,
                            (!self.policy.delete_unverified).then_some(verification_threshold),
                        )
                        .await
                    {
                        warn!(
                            path = root.as_ref(),
                            error = %error,
                            "Failed to remove empty cleanup directories"
                        );
                    }
                }
            }
        } else {
            // Nothing is deleted, so the stats describe what would be removed.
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

        let cleanup_result = cleanup_result.into_inner().unwrap();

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
        store: &ObjectStore,
        execution: Arc<DeleteExecution>,
        concurrency: usize,
        old_manifests: &HashMap<Path, ExpiredManifest>,
        cleanup_result: &Mutex<CleanupRunResult>,
        undeleted_manifest_versions: &Mutex<HashSet<u64>>,
        candidate_file_limit: Option<usize>,
        track_removed_manifests: bool,
    ) -> Result<()> {
        let (manifests, bulk): (Vec<_>, Vec<_>) = chunk
            .into_iter()
            .partition(|file| matches!(file.kind, CleanupFileKind::Manifest));

        // Manifests always use a single-object delete so a failed delete keeps its
        // commit-handler record. Small batches do the same: one request per path is no
        // worse than a bulk request, and the per-path outcome is exact.
        let mut singles = manifests;
        let bulk = if bulk.len() < BULK_DELETE_MIN_FILES {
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
        let mut sub_batches = Vec::with_capacity(bulk.len().div_ceil(BULK_DELETE_BATCH_FILES));
        let mut current = Vec::with_capacity(BULK_DELETE_BATCH_FILES);
        for file in bulk {
            current.push(file);
            if current.len() == BULK_DELETE_BATCH_FILES {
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
        store: &ObjectStore,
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
        let outcome = match store.delete(&file.path).await {
            Ok(()) => Ok(()),
            // Cleanup lists first and deletes after, so a concurrent writer or a
            // second cleanup can remove a path in between. Already gone is the
            // outcome we wanted.
            Err(error) if error.is_not_found() => Ok(()),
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
                    warn!(path = %file.path, error = %error,
                          "failed to delete file; continuing and counting it");
                } else {
                    debug!(path = %file.path, error = %error, "failed to delete file");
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
        store: &ObjectStore,
        execution: Arc<DeleteExecution>,
        cleanup_result: &Mutex<CleanupRunResult>,
        candidate_file_limit: Option<usize>,
        track_removed_manifests: bool,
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

        // The bulk API consumes a `'static` stream. Feed it owned paths and apply the
        // path-rate limit as the store pulls them, so a batch cannot admit more paths
        // than the configured rate.
        let limiter_execution = Arc::clone(&execution);
        let locations = stream::iter(paths)
            .then(move |path| {
                let execution = Arc::clone(&limiter_execution);
                async move {
                    if let Some(limiter) = &execution.limiter {
                        let mut ticker = limiter.lock().await;
                        ticker.tick().await;
                    }
                    Ok::<Path, object_store::Error>(path)
                }
            })
            .boxed();

        let mut results = store.delete_stream(locations);
        let mut errors_without_path = 0u64;
        let mut first_error: Option<object_store::Error> = None;
        while let Some(outcome) = results.next().await {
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
                    if let object_store::Error::NotFound { path, .. } = &error {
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
        let failed = (pending.len() as u64).max(errors_without_path);
        if failed > 0 {
            let mut result = cleanup_result.lock().unwrap();
            if result.stats.failed_deletes == 0 {
                match &first_error {
                    Some(error) => warn!(
                        count = failed,
                        error = %error,
                        "failed to delete files in a bulk delete; continuing and counting them"
                    ),
                    None => warn!(
                        count = failed,
                        "failed to delete files in a bulk delete; some paths were not reported by the store"
                    ),
                }
            } else {
                debug!(count = failed, "failed to delete files in a bulk delete");
            }
            result.stats.failed_deletes += failed;
        }

        Ok(())
    }

    async fn load_local_data_references(
        &self,
        inspection: &CleanupInspection,
    ) -> Result<Option<LocalDataReferences>> {
        let store = &self.dataset.table_state.object_store;
        let data_dir = self.dataset.data_dir();
        let Some(canonical_dir) = self
            .canonical_local_data_dir
            .get_or_try_init(|| store.canonicalize_local_path(&data_dir))
            .await?
        else {
            return Ok(None);
        };
        let base = &self.dataset.table_state.base;
        let full_paths = inspection
            .referenced_files
            .data_paths
            .iter()
            .map(|path| {
                (
                    Arc::clone(store),
                    Path::from_iter(base.parts().chain(path.parts())),
                    false,
                )
            })
            .chain(inspection.local_external_data.values().flat_map(|data| {
                data.paths
                    .iter()
                    .map(|path| (Arc::clone(&data.store), path.clone(), true))
            }))
            .collect::<Vec<_>>();
        let mut paths = stream::iter(full_paths)
            .map(|(store, path, external)| async move {
                let physical_path = store.canonicalize_local_path(&path).await?;
                Ok::<_, Error>((physical_path, external))
            })
            .buffer_unordered(store.io_parallelism().max(1));
        let mut retained = HashSet::new();
        while let Some((physical_path, external)) = paths.try_next().await? {
            if let Some(path) = physical_path {
                if path.starts_with(canonical_dir) {
                    retained.insert(path);
                }
            } else if external {
                // Without this base's actual file location, it may alias a candidate.
                warn!(
                    "Skipping local data garbage collection because an external file is unresolved"
                );
                return Ok(None);
            }
        }
        Ok(Some(LocalDataReferences {
            canonical_dir: canonical_dir.clone(),
            retained,
        }))
    }

    async fn cleanup_file_if_not_referenced(
        &self,
        obj_meta: ObjectMeta,
        maybe_in_progress: bool,
        inspection: &CleanupInspection,
        local_data_references: &OnceCell<Option<LocalDataReferences>>,
    ) -> Result<Option<CleanupFile>> {
        let path = obj_meta.location;
        let relative_path = remove_prefix(&path, &self.dataset.table_state.base);
        let Some(file) = ListedFile::classify(&relative_path) else {
            return Ok(None);
        };
        if inspection.skip_local_data_gc
            && matches!(
                file.reference,
                FileReference::DataFile(_) | FileReference::BlobSidecar { .. }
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
                        self.dataset.table_state.object_store.inner.as_ref(),
                    )
                    .await?
            }
            _ => inspection.referenced_files.contains(&file.reference),
        };
        let is_verified = inspection.verified_files.contains(&file.reference);
        let FileVerdict::Delete { unverified } =
            FileVerdict::decide(is_referenced, is_verified, maybe_in_progress)
        else {
            return Ok(None);
        };
        let store = &self.dataset.table_state.object_store;
        if matches!(file.reference, FileReference::DataFile(_)) && is_local_scheme(store.scheme()) {
            let Some(canonical_path) = store.canonicalize_local_path(&path).await? else {
                return Ok(None);
            };
            let Some(references) = local_data_references
                .get_or_try_init(|| self.load_local_data_references(inspection).boxed())
                .await?
            else {
                return Ok(None);
            };
            if references.retained.contains(&canonical_path) {
                return Ok(None);
            }
            // The local listing follows symlinks. Only delete the entry at its real
            // location within data/, so aliases cannot widen the cleanup scope or
            // cause the same file to be deleted twice.
            if relative_local_data_path(&references.canonical_dir, &canonical_path)?.as_ref()
                != Some(&relative_path)
            {
                return Ok(None);
            }
        }
        Ok(Some(CleanupFile {
            path,
            kind: file.kind,
            unverified,
            size_bytes: obj_meta.size,
        }))
    }

    async fn find_referenced_branches(&self) -> Result<Vec<(String, u64)>> {
        let current_branch_id = self.dataset.branch_identifier().await?;
        let all_branches = self.dataset.branches().list().await?;
        Ok(current_branch_id.collect_referenced_versions(&all_branches))
    }

    async fn expiring_branch_sources(
        &self,
        branches: &[(String, u64)],
        expiry: &VersionExpiry,
    ) -> Result<HashSet<u64>> {
        let source_versions: HashSet<_> = branches.iter().map(|(_, version)| *version).collect();
        let state = &self.dataset.table_state;
        Ok(
            try_join_all(source_versions.into_iter().map(|version| async move {
                let manifest = if version == self.dataset.manifest.version {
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
                    Err(error) if error.is_not_found() => Ok(Some(version)),
                    Err(error) => Err(error),
                }
            }))
            .await?
            .into_iter()
            .flatten()
            .collect(),
        )
    }

    async fn clean_referenced_branches(
        &self,
        referenced_branches: &[(String, u64)],
    ) -> Result<CleanupRunResult> {
        let final_result = Mutex::new(CleanupRunResult::default());

        // Group branches by their lineage identifier (BranchIdentifier).
        // Branches with the same identifier share a lineage and must be cleaned sequentially
        // to preserve cleanup order. Different lineages can be cleaned concurrently.
        let mut branches_chains = HashMap::new();
        for (branch, id) in referenced_branches {
            branches_chains
                .entry(*id)
                .or_insert_with(Vec::new)
                .push(branch.clone());
        }
        let action = self.action;
        let candidate_file_limit = self.action.candidate_file_limit();
        let tasks: Vec<_> = branches_chains
            .values()
            .map(|branch_chain| {
                let final_result = &final_result;
                async move {
                    for branch in branch_chain {
                        let branch_dataset = self
                            .dataset
                            .checkout_version((branch.as_str(), None))
                            .await?;
                        let ignored_manifests =
                            final_result.lock().unwrap().removed_manifests.clone();
                        if let Some(operation) = build_cleanup_operation(
                            &branch_dataset,
                            branch_dataset.manifest.as_ref(),
                            true,
                        )
                        .await?
                        {
                            let result = cleanup_cascade_branch_run(
                                operation,
                                action,
                                ignored_manifests,
                                self.delete_execution.clone(),
                                Some(self.managed_scan_permits.clone()),
                            )
                            .await?;
                            final_result
                                .lock()
                                .unwrap()
                                .merge(result, candidate_file_limit);
                        }
                    }
                    Ok::<(), Error>(())
                }
            })
            .collect();
        try_join_all(tasks).await?;
        Ok(final_result.into_inner().unwrap())
    }

    // Retain manifests containing files referenced by descendant branches.
    // This protects parent branch files that are still needed by child branches.
    async fn retain_branch_lineage_files(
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
            self.manifest_locations(&branch_location.path)
                .try_filter(|location| {
                    future::ready(!removed_branch_manifests.contains(&location.path))
                })
                .try_for_each_concurrent(
                    self.dataset.table_state.object_store.io_parallelism(),
                    |location| {
                        self.process_branch_referenced_manifests(
                            &branch_location.path,
                            location,
                            *root_version_number,
                            expiring_sources.contains(root_version_number),
                            &inspection,
                        )
                    },
                )
                .await?;
        }
        Ok(inspection.into_inner().unwrap())
    }

    /// Bases that may reference files owned by this dataset.
    ///
    /// Use branch lineage for inherited roots, excluding bases copied
    /// unchanged. Fall back to location checks for other bases.
    fn parent_base_ids(&self, manifest: &Manifest) -> BTreeSet<Option<u32>> {
        let own = &self.dataset.manifest;
        // A source on main may be recorded as `main`, as the Java binding does.
        let branch = normalize_branch(own.branch.as_deref());
        let registry = self.dataset.session.store_registry();
        let names_this_dataset = |base: &BasePath| {
            // A registration can take the id and path of a branch's root, so
            // only a base listed here unchanged was copied from this dataset.
            let by_lineage = base.is_dataset_root
                && normalize_branch(base.name.as_deref()) == branch
                && own.base_paths.get(&base.id) != Some(base);
            // `base_<id>.account_name` overrides the dataset account.
            let base_params = self.dataset.store_params_for_base(Some(base));
            by_lineage
                || may_be_same_location(
                    &registry,
                    &self.dataset.table_state.object_store,
                    base_params.storage_options(),
                    &base.path,
                    &self.dataset.table_state.base,
                )
        };
        let own_root = (manifest.branch == own.branch).then_some(None);
        manifest
            .base_paths
            .values()
            .filter(|base| names_this_dataset(base))
            .map(|base| Some(base.id))
            .chain(own_root)
            .collect()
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

    async fn process_branch_referenced_manifests(
        &self,
        branch_root: &Path,
        location: ManifestLocation,
        referenced_version: u64,
        inspect_lineage: bool,
        inspection: &Mutex<CleanupInspection>,
    ) -> Result<()> {
        // Read the index section before a checkout, which may finalize a detached
        // version and delete the staging copy this location names.
        let (location, manifest_and_indexes) = read_listed_manifest(
            &self.dataset.table_state.object_store,
            location,
            branch_root,
            inspect_lineage,
        )
        .await;
        let (manifest, indexes) = match manifest_and_indexes {
            Ok(manifest_and_indexes) => manifest_and_indexes,
            Err(error) if is_removed_detached_version(&location, branch_root, &error) => {
                debug!(
                    manifest_version = location.version,
                    manifest_path = %location.path,
                    "Skipping branch detached manifest removed after it was listed"
                );
                return Ok(());
            }
            Err(error) => return Err(error),
        };
        let manifest = Arc::new(manifest);
        let managed_referenced = if inspect_lineage && manifest.has_managed_blobs() {
            let snapshot = self
                .dataset
                .checkout_version((manifest.branch.as_deref(), Some(manifest.version)))
                .await?;
            self.inspect_managed_blobs(&snapshot, true, inspection)
                .await?
        } else {
            false
        };
        let snapshot = self.dataset.with_manifest_view(manifest.clone())?;
        let parent_base_ids = self.parent_base_ids(&manifest);

        // Resolve tagged FRI references into the parent before taking the
        // lock (content reads are async). A history this client cannot
        // interpret disables `_fri/` GC for the whole run: it may reference
        // parent row maps invisibly.
        let mut branch_parent_map_ids: Vec<String> = Vec::new();
        let mut fri_unresolvable = false;
        for index in indexes.iter() {
            if index.name == lance_index::frag_reuse::FRAG_REUSE_INDEX_NAME
                && index.index_version != 0
            {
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
                        warn!(
                            entry_uuid = %index.uuid,
                            error = %error,
                            "Skipping a fragment reuse index entry of a branch's detached \
                             version whose content is missing"
                        );
                    }
                    Err(error) => {
                        warn!(
                            entry_uuid = %index.uuid,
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
        for index in indexes {
            if parent_base_ids.contains(&index.base_id) {
                let uuid_str = index.uuid.to_string();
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
        if inspect_lineage && is_referenced {
            inspection
                .branch_referenced_versions
                .insert(referenced_version);
        }

        Ok(())
    }
}

/// Size of an expired manifest, for `bytes_removed`.
///
/// `known` is what the listing reported. The HEAD fallback only runs when the listing did
/// not say, because issuing it unconditionally costs a request per expired manifest.
///
/// A manifest that has already vanished counts as zero rather than failing. Cleanup lists
/// first and acts after, so a concurrent cleanup can remove one in between — and that is
/// the outcome this sweep wanted. Propagating `NotFound` here would abandon an entire
/// sweep over a single file that is already in the desired state.
async fn expired_manifest_size(
    object_store: &ObjectStore,
    path: &Path,
    known: Option<u64>,
) -> Result<u64> {
    match known {
        Some(size_bytes) => Ok(size_bytes),
        None => match object_store.size(path).await {
            Ok(size_bytes) => Ok(size_bytes),
            Err(error) if error.is_not_found() => Ok(0),
            Err(error) => Err(error),
        },
    }
}

fn create_delete_limiter(rate: Option<u64>) -> Option<tokio::sync::Mutex<tokio::time::Interval>> {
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
pub(crate) fn calculate_duration(rate: u64) -> Duration {
    let effective_rate = rate.max(1);
    info!(
        "delete_rate_limit enabled: limit {} delete paths/sec",
        effective_rate
    );
    Duration::from_nanos(1_000_000_000u64.div_ceil(effective_rate).max(1))
}

fn validate_delete_concurrency(value: usize) -> Result<()> {
    if !(1..=tokio::sync::Semaphore::MAX_PERMITS).contains(&value) {
        return Err(Error::invalid_input(format!(
            "delete_concurrency must be between 1 and {}, got {value}",
            tokio::sync::Semaphore::MAX_PERMITS,
        )));
    }
    Ok(())
}

fn validate_delete_rate_limit(rate: u64) -> Result<()> {
    if rate == 0 {
        return Err(Error::Cleanup {
            message: format!("delete_rate_limit must be greater than 0, got {rate}"),
        });
    }
    Ok(())
}

/// Dataset-level cleanup filters and file-cleanup options.
///
/// This selects which manifests cleanup may consider and controls how files are
/// removed. It is distinct from [`RetentionPolicy`], which describes ordered
/// version expiry and thinning rules.
#[derive(Clone, Debug)]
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

impl CleanupPolicy {
    /// Whether this policy's manifest filters select `manifest`.
    ///
    /// This checks only this policy's `before_timestamp`, `before_version` and
    /// `versions` filters. It does not decide by itself whether cleanup may
    /// remove a version: cleanup also protects the cleanup read version and later
    /// versions, tagged versions and branch dependencies, and the optional
    /// [`RetentionPolicy`] applies its own expiry and thinning rules.
    ///
    /// A policy with no filters matches every manifest.
    pub fn should_clean(&self, manifest: &Manifest) -> bool {
        self.before_timestamp
            .is_none_or(|timestamp| manifest.timestamp() < timestamp)
            && self.matches_version_filters(manifest.version)
    }

    fn matches_version_filters(&self, version: u64) -> bool {
        self.before_version.is_none_or(|before| version < before)
            && self
                .versions
                .as_ref()
                .is_none_or(|versions| versions.contains(&version))
    }
}

impl Default for CleanupPolicy {
    fn default() -> Self {
        Self {
            before_timestamp: None,
            before_version: None,
            versions: None,
            delete_unverified: false,
            error_if_tagged_old_versions: true,
            clean_referenced_branches: false,
            delete_rate_limit: None,
        }
    }
}

#[derive(Default)]
pub struct CleanupPolicyBuilder {
    policy: CleanupPolicy,
}

impl CleanupPolicyBuilder {
    /// If auto clean referenced branches.
    pub fn clean_referenced_branches(mut self, clean_referenced_branches: bool) -> Self {
        self.policy.clean_referenced_branches = clean_referenced_branches;
        self
    }

    /// Cleanup all versions before the specified timestamp.
    pub fn before_timestamp(mut self, timestamp: DateTime<Utc>) -> Self {
        self.policy.before_timestamp = Some(timestamp);
        self
    }

    /// Cleanup only the specified dataset versions.
    ///
    /// This is an exact-version filter. If other policy filters are also
    /// configured, a manifest is removed only when it satisfies all of them.
    ///
    /// # Errors
    ///
    /// Returns an error if `versions` is empty.
    pub fn versions(mut self, versions: Vec<u64>) -> Result<Self> {
        if versions.is_empty() {
            return Err(Error::invalid_input(
                "versions must not be empty when specified",
            ));
        }
        self.policy.versions = Some(versions.into_iter().collect());
        Ok(self)
    }

    /// Cleanup all versions except the last `n` versions of the dataset.
    ///
    /// # Errors
    ///
    /// Returns an error if `n` is zero or the dataset has no attached versions.
    pub async fn retain_n_versions(mut self, dataset: &Dataset, n: usize) -> Result<Self> {
        if n == 0 {
            return Err(Error::invalid_input(format!(
                "retain_versions must be greater than 0, got {n}"
            )));
        }
        let versions = dataset.version_refs().await?;
        let Some(first_version) = versions.first() else {
            // Preserve the missing-reference error used by other cleanup policies.
            dataset.branch_identifier().await?;
            return Err(Error::not_found(dataset.uri()));
        };
        self.policy.before_version = if versions.len() <= n {
            Some(first_version.version)
        } else {
            Some(versions[versions.len() - n].version)
        };

        Ok(self)
    }

    /// Delete without verification.
    ///
    /// By default, files will only be deleted if they are not referenced and are not in
    /// progress(at least 7 days old). Setting delete_unverified to true will not verify whether the
    /// file is in progress.
    /// This config is dangerous, only set to true when you are sure there are no other in-progress
    /// dataset operations.
    pub fn delete_unverified(mut self, delete: bool) -> Self {
        self.policy.delete_unverified = delete;
        self
    }

    /// If this argument True, an exception will be raised if any tagged versions match the
    /// parameters.
    pub fn error_if_tagged_old_versions(mut self, error: bool) -> Self {
        self.policy.error_if_tagged_old_versions = error;
        self
    }

    /// Limit the number of delete paths per second during cleanup.
    ///
    /// By default (None), deletions run at full speed. Set this to a positive value to
    /// throttle deletions and avoid hitting object store request rate limits (e.g. S3 HTTP 503).
    /// The path budget is shared with all cascaded branches, overriding their rate settings.
    ///
    /// # Errors
    ///
    /// Returns an error if `rate` is zero.
    pub fn delete_rate_limit(mut self, rate: u64) -> Result<Self> {
        validate_delete_rate_limit(rate)?;
        self.policy.delete_rate_limit = Some(rate);
        Ok(self)
    }

    pub fn build(self) -> CleanupPolicy {
        self.policy
    }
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
    let Some(operation) = build_cleanup_operation(dataset, manifest, false).await? else {
        return Ok(None);
    };
    // Bound the cleanup future's type depth in commit callers.
    Ok(Some(operation.execute().boxed().await?))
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
    let result = cleanup_cascade_branch_run(
        operation,
        CleanupAction::Execute,
        HashSet::new(),
        None,
        None,
    )
    .await?;
    Ok(Some(result.stats))
}

async fn cleanup_cascade_branch_run(
    mut operation: CleanupOperation<'_>,
    action: CleanupAction,
    ignored_manifests: HashSet<Path>,
    delete_execution: Option<Arc<DeleteExecution>>,
    managed_scan_permits: Option<Arc<Semaphore>>,
) -> Result<CleanupRunResult> {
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
    )?
    .run()
    .await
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

async fn build_cleanup_operation<'a>(
    dataset: &'a Dataset,
    manifest: &Manifest,
    cascade: bool,
) -> Result<Option<CleanupOperation<'a>>> {
    validate_auto_cleanup_config(manifest)?;
    let interval_key = if manifest
        .config
        .contains_key("lance.auto_cleanup.policy_interval")
    {
        "lance.auto_cleanup.policy_interval"
    } else {
        "lance.auto_cleanup.interval"
    };
    if let Some(interval) = manifest.config.get(interval_key) {
        let interval: u64 = match interval.parse() {
            Ok(i) => i,
            Err(e) => {
                return Err(Error::Cleanup {
                    message: format!(
                        "Error encountered while parsing {interval_key} as u64: {}",
                        e
                    ),
                });
            }
        };

        if interval != 0 && !manifest.version.is_multiple_of(interval) {
            return Ok(None);
        }
    } else {
        return Ok(None);
    }

    let mut builder = CleanupPolicyBuilder::default().error_if_tagged_old_versions(false);
    if let Some(older_than) = manifest.config.get("lance.auto_cleanup.older_than") {
        let std_older_than = match parse_duration(older_than) {
            Ok(t) => t,
            Err(e) => {
                return Err(Error::Cleanup {
                    message: format!(
                        "Error encountered while parsing lance.auto_cleanup.older_than as std::time::Duration: {}",
                        e
                    ),
                });
            }
        };
        let timestamp = TimeDelta::from_std(std_older_than)
            .ok()
            .and_then(|age| utc_now().checked_sub_signed(age))
            .ok_or_else(|| Error::Cleanup {
                message: format!(
                    "lance.auto_cleanup.older_than={older_than:?} reaches past the earliest \
                     representable timestamp"
                ),
            })?;
        builder = builder.before_timestamp(timestamp);
    }
    if let Some(retain_versions) = manifest.config.get("lance.auto_cleanup.retain_versions") {
        let retain_versions: usize = match retain_versions.parse() {
            Ok(n) => n,
            Err(e) => {
                return Err(Error::Cleanup {
                    message: format!(
                        "Error encountered while parsing lance.auto_cleanup.retain_versions as u64: {}",
                        e
                    ),
                });
            }
        };
        builder = builder.retain_n_versions(dataset, retain_versions).await?;
    }
    if let Some(referenced_branch) = manifest.config.get("lance.auto_cleanup.referenced_branch") {
        let clean_referenced: bool = match referenced_branch.parse() {
            Ok(b) => b,
            Err(e) => {
                return Err(Error::Cleanup {
                    message: format!(
                        "Error encountered while parsing lance.auto_cleanup.referenced_branch as bool: {}",
                        e
                    ),
                });
            }
        };
        // Map config to policy flag controlling whether referenced branches are cleaned
        builder = builder.clean_referenced_branches(clean_referenced);
    }

    if !cascade
        && let Some(delete_rate_limit) = manifest.config.get("lance.auto_cleanup.delete_rate_limit")
    {
        let rate: u64 = delete_rate_limit.parse().map_err(|error| Error::Cleanup {
            message: format!(
                "Error encountered while parsing lance.auto_cleanup.delete_rate_limit as u64: {error}"
            ),
        })?;
        builder = builder.delete_rate_limit(rate)?;
    }

    let mut operation = dataset.cleanup(builder.build());
    if let Some(value) = manifest.config.get("lance.auto_cleanup.policy") {
        operation = operation.with_retention_policy(parse_cleanup_policy(value)?)?;
    }
    if let Some(value) = manifest
        .config
        .get("lance.auto_cleanup.keep_one.per_interval")
    {
        let period = parse_duration(value).map_err(|error| Error::Cleanup {
            message: format!(
                "Error parsing lance.auto_cleanup.keep_one.per_interval={value:?}: {error}"
            ),
        })?;
        let age = manifest
            .config
            .get("lance.auto_cleanup.keep_one.older_than")
            .map(|value| {
                parse_duration(value).map_err(|error| Error::Cleanup {
                    message: format!(
                        "Error parsing lance.auto_cleanup.keep_one.older_than={value:?}: {error}"
                    ),
                })
            })
            .transpose()?
            .unwrap_or(MIN_THINNING_AGE);
        operation = operation.with_keep_one(period, age)?;
    } else if manifest
        .config
        .contains_key("lance.auto_cleanup.keep_one.older_than")
    {
        return Err(Error::invalid_input(
            "lance.auto_cleanup.keep_one.older_than requires lance.auto_cleanup.keep_one.per_interval",
        ));
    }
    if !cascade && let Some(value) = manifest.config.get("lance.auto_cleanup.delete_concurrency") {
        let concurrency = value.parse::<usize>().map_err(|error| Error::Cleanup {
            message: format!(
                "Error encountered while parsing lance.auto_cleanup.delete_concurrency={value:?} as usize: {error}"
            ),
        })?;
        operation = operation.with_delete_concurrency(concurrency)?;
    }

    Ok(Some(operation))
}

fn tagged_old_versions_cleanup_error(
    tags: &HashMap<String, TagContents>,
    tagged_old_versions: &HashSet<u64>,
) -> Error {
    let unreferenced_tags: HashMap<String, u64> = tags
        .iter()
        .filter_map(|(k, v)| {
            if tagged_old_versions.contains(&v.version) {
                Some((k.clone(), v.version))
            } else {
                None
            }
        })
        .collect();

    Error::Cleanup {
        message: format!(
            "{} tagged version(s) have been marked for cleanup. Either set `error_if_tagged_old_versions=false` or delete the following tag(s) to enable cleanup: {:?}",
            unreferenced_tags.len(),
            unreferenced_tags
        ),
    }
}

#[cfg(test)]
mod tests {
    use std::{
        collections::HashMap,
        env,
        process::Command,
        sync::{
            Arc, Mutex,
            atomic::{AtomicBool, AtomicUsize, Ordering},
        },
    };

    use super::*;
    use crate::blob::{BlobArrayBuilder, BlobDescriptor, BlobDescriptorArrayBuilder, blob_field};
    use crate::dataset::blob::test_util::managed_blob_schema;
    use crate::dataset::optimize::{
        CompactionGroup, CompactionOptions, DefaultCompactionPlanner, compact_files,
        execute_compaction_plan_with_output_bases,
    };
    use crate::index::DatasetIndexExt;
    use crate::{
        dataset::transaction::{Operation, Transaction},
        dataset::{
            AutoCleanupParams, CommitBuilder, DeleteBuilder, InsertBuilder, ReadParams, WriteMode,
            WriteParams, builder::DatasetBuilder,
        },
        index::vector::VectorIndexParams,
        session::Session,
    };
    use all_asserts::assert_gt;
    use arrow::compute;
    use arrow_array::{
        Int32Array, RecordBatch, RecordBatchIterator, RecordBatchReader, UInt64Array,
        types::Int32Type,
    };
    use arrow_schema::{DataType, Field, Schema as ArrowSchema};
    use datafusion::common::assert_contains;
    use futures::stream::BoxStream;
    use lance_core::utils::tempfile::TempStrDir;
    use lance_core::utils::testing::{ProxyObjectStore, ProxyObjectStorePolicy};
    use lance_index::IndexType;
    use lance_index::scalar::ScalarIndexParams;
    #[cfg(any(feature = "aws", feature = "azure"))]
    use lance_io::object_store::storage_options::StorageOptionsAccessor;
    use lance_io::object_store::{
        ObjectStore, ObjectStoreParams, ObjectStoreRegistry, WrappingObjectStore,
    };
    use lance_linalg::distance::MetricType;
    use lance_table::io::commit::{RenameCommitHandler, uses_version_hint, write_version_hint};
    use lance_testing::datagen::{BatchGenerator, IncrementingInt32, RandomVector, some_batch};
    use mock_instant::thread_local::MockClock;
    use object_store::ObjectStoreExt;
    use object_store::throttle::{ThrottleConfig, ThrottledStore};
    use object_store::{
        CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, PutMultipartOptions,
        PutOptions, PutPayload, PutResult,
    };
    use rstest::rstest;
    use uuid::Uuid;

    mod branch_source;

    mod detached;
    use detached::commit_detached_delete;

    mod retention;

    mod concurrency;

    mod auto_cleanup;

    mod branch_lineage;

    #[cfg(unix)]
    mod rooted_base_paths;

    #[rstest]
    #[case::zero(0)]
    #[case::above_limit(tokio::sync::Semaphore::MAX_PERMITS + 1)]
    fn test_invalid_delete_concurrency(#[case] value: usize) {
        let error = validate_delete_concurrency(value).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert_contains!(error.to_string(), "delete_concurrency");
        assert_contains!(error.to_string(), value.to_string());
    }

    #[rstest]
    #[case::large(1_000_000)]
    #[case::max(tokio::sync::Semaphore::MAX_PERMITS)]
    #[tokio::test]
    async fn test_cleanup_with_large_delete_concurrency(#[case] concurrency: usize) {
        let test_dir = TempStrDir::default();
        let rows = arrow_array::record_batch!(("id", Int32, [0])).unwrap();
        let dataset = InsertBuilder::new(test_dir.as_str())
            .execute(vec![rows.clone()])
            .await
            .unwrap();
        let dataset = InsertBuilder::new(Arc::new(dataset))
            .with_params(&WriteParams {
                mode: WriteMode::Overwrite,
                ..Default::default()
            })
            .execute(vec![rows])
            .await
            .unwrap();

        let stats = dataset
            .cleanup(
                CleanupPolicyBuilder::default()
                    .versions(vec![1])
                    .unwrap()
                    .build(),
            )
            .with_delete_concurrency(concurrency)
            .unwrap()
            .execute()
            .await
            .unwrap();
        assert_eq!(stats.old_versions, 1);
        assert_eq!(stats.failed_deletes, 0);
        assert_eq!(dataset.count_rows(None).await.unwrap(), 1);
    }

    #[derive(Debug)]
    struct MockObjectStore {
        delete_latency: Duration,
        policy: Arc<Mutex<ProxyObjectStorePolicy>>,
        last_modified_times: Arc<Mutex<HashMap<Path, DateTime<Utc>>>>,
    }

    impl WrappingObjectStore for MockObjectStore {
        fn wrap(
            &self,
            _storage_prefix: &str,
            original: Arc<dyn object_store::ObjectStore>,
        ) -> Arc<dyn object_store::ObjectStore> {
            let original: Arc<dyn object_store::ObjectStore> = if self.delete_latency.is_zero() {
                original
            } else {
                Arc::new(ThrottledStore::new(
                    original,
                    ThrottleConfig {
                        wait_delete_per_call: self.delete_latency,
                        ..Default::default()
                    },
                ))
            };
            Arc::new(ProxyObjectStore::new(original, self.policy.clone()))
        }

        // Injects behaviour into every request, so a listing must not go around it.
        fn wrap_paginated(
            &self,
            _store_prefix: &str,
            _original: Arc<dyn object_store::list::PaginatedListStore>,
        ) -> Option<Arc<dyn object_store::list::PaginatedListStore>> {
            None
        }
    }

    impl MockObjectStore {
        pub(crate) fn new() -> Self {
            let instance = Self {
                delete_latency: Duration::ZERO,
                policy: Arc::new(Mutex::new(ProxyObjectStorePolicy::new())),
                last_modified_times: Arc::new(Mutex::new(HashMap::new())),
            };
            instance.add_timestamp_policy();
            instance
        }

        fn add_timestamp_policy(&self) {
            let mut policy = self.policy.lock().unwrap();
            let times_map = self.last_modified_times.clone();
            policy.set_before_policy(
                "record_file_time",
                Arc::new(move |_, path| {
                    let mut times_map = times_map.lock().unwrap();
                    times_map.insert(path.clone(), utc_now());
                    Ok(())
                }),
            );
            let times_map = self.last_modified_times.clone();
            policy.set_obj_meta_policy(
                "add_recorded_file_time",
                Arc::new(move |_, meta| {
                    let mut meta = meta;
                    if let Some(recorded) = times_map.lock().unwrap().get(&meta.location) {
                        meta.last_modified = *recorded;
                    }
                    Ok(meta)
                }),
            );
        }
    }

    /// Suffixes that select an outcome class in [`BulkDeleteStore`].
    const BULK_ALREADY_GONE: &str = "-gone-";
    const BULK_REJECTED: &str = "-rejected-";
    const BULK_OMITTED: &str = "-omitted-";

    #[derive(Debug)]
    struct BulkDeleteObservations {
        /// Paths carried by each delete request, in the order the requests are issued.
        /// A single-object delete arrives as one request with one path.
        batches: Mutex<Vec<usize>>,
        /// Reject whole requests with one pathless error, as a provider outage does.
        fail_whole_request: AtomicBool,
        /// Inject the per-path rejection and omission classes, so a retry can finish.
        inject_outcomes: AtomicBool,
    }

    impl BulkDeleteObservations {
        fn new() -> Self {
            Self {
                batches: Mutex::new(Vec::new()),
                fail_whole_request: AtomicBool::new(false),
                inject_outcomes: AtomicBool::new(true),
            }
        }

        fn batch_sizes(&self) -> Vec<usize> {
            self.batches.lock().unwrap().clone()
        }
    }

    /// A store whose bulk delete handles a whole batch as one request, like a
    /// provider's `DeleteObjects`, including the outcome shapes cleanup must tolerate:
    /// a key another writer removed, a rejected key, and a key the response omits even
    /// though the request removed it.
    #[derive(Debug)]
    struct BulkDeleteStore {
        inner: Arc<dyn object_store::ObjectStore>,
        observations: Arc<BulkDeleteObservations>,
        /// Cost of one delete operation: one path, or one whole batch.
        latency: Duration,
    }

    #[lance_derive::async_trait]
    impl object_store::ObjectStore for BulkDeleteStore {
        async fn put_opts(
            &self,
            location: &Path,
            bytes: PutPayload,
            opts: PutOptions,
        ) -> object_store::Result<PutResult> {
            self.inner.put_opts(location, bytes, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &Path,
            opts: PutMultipartOptions,
        ) -> object_store::Result<Box<dyn MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }

        async fn get_opts(
            &self,
            location: &Path,
            options: GetOptions,
        ) -> object_store::Result<GetResult> {
            self.inner.get_opts(location, options).await
        }

        // `ObjectStoreExt::delete` routes a single delete through `delete_stream` with
        // one path, so this override covers both shapes: one operation per call.

        fn delete_stream(
            &self,
            locations: BoxStream<'static, object_store::Result<Path>>,
        ) -> BoxStream<'static, object_store::Result<Path>> {
            let inner = Arc::clone(&self.inner);
            let observations = Arc::clone(&self.observations);
            let latency = self.latency;
            stream::once(async move {
                let mut paths = Vec::new();
                let mut outcomes = Vec::new();
                let mut locations = locations;
                while let Some(location) = locations.next().await {
                    match location {
                        Ok(path) => paths.push(path),
                        // Keep an input error as that path's outcome rather than
                        // dropping the rest of the batch.
                        Err(error) => outcomes.push(Err(error)),
                    }
                }
                observations.batches.lock().unwrap().push(paths.len());
                tokio::time::sleep(latency).await;
                if observations.fail_whole_request.load(Ordering::SeqCst) {
                    return stream::once(async move {
                        Err(object_store::Error::Generic {
                            store: "BulkDeleteStore",
                            source: "bulk delete request rejected".into(),
                        })
                    })
                    .boxed();
                }
                let inject = observations.inject_outcomes.load(Ordering::SeqCst);
                for path in paths {
                    if inject && path.as_ref().contains(BULK_OMITTED) {
                        // A provider may remove a key and still leave it out of the
                        // response, so the caller sees no outcome for it.
                        let _ = inner.delete(&path).await;
                        continue;
                    }
                    if inject && path.as_ref().contains(BULK_REJECTED) {
                        outcomes.push(Err(object_store::Error::Generic {
                            store: "BulkDeleteStore",
                            source: format!("bulk delete rejected {path}").into(),
                        }));
                        continue;
                    }
                    if inject && path.as_ref().contains(BULK_ALREADY_GONE) {
                        // Another cleanup removed the key after the listing: the
                        // removal is real and the report is not-found.
                        let _ = inner.delete(&path).await;
                        outcomes.push(Err(object_store::Error::NotFound {
                            path: path.to_string(),
                            source: "removed after the listing".into(),
                        }));
                        continue;
                    }
                    outcomes.push(match inner.delete(&path).await {
                        Ok(()) => Ok(path),
                        Err(error) => Err(error),
                    });
                }
                stream::iter(outcomes).boxed()
            })
            .flatten()
            .boxed()
        }

        fn list(
            &self,
            prefix: Option<&Path>,
        ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
            self.inner.list(prefix)
        }

        fn list_with_offset(
            &self,
            prefix: Option<&Path>,
            offset: &Path,
        ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
            self.inner.list_with_offset(prefix, offset)
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&Path>,
        ) -> object_store::Result<ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }

        async fn copy_opts(
            &self,
            from: &Path,
            to: &Path,
            opts: CopyOptions,
        ) -> object_store::Result<()> {
            self.inner.copy_opts(from, to, opts).await
        }
    }

    impl std::fmt::Display for BulkDeleteStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "BulkDeleteStore({})", self.inner)
        }
    }

    #[derive(Debug)]
    struct BulkDeleteStoreWrapper {
        observations: Arc<BulkDeleteObservations>,
        latency: Duration,
    }

    impl WrappingObjectStore for BulkDeleteStoreWrapper {
        fn wrap(
            &self,
            _storage_prefix: &str,
            original: Arc<dyn object_store::ObjectStore>,
        ) -> Arc<dyn object_store::ObjectStore> {
            Arc::new(BulkDeleteStore {
                inner: original,
                observations: Arc::clone(&self.observations),
                latency: self.latency,
            })
        }

        fn wrap_paginated(
            &self,
            _store_prefix: &str,
            _original: Arc<dyn object_store::list::PaginatedListStore>,
        ) -> Option<Arc<dyn object_store::list::PaginatedListStore>> {
            None
        }
    }

    #[derive(Debug, PartialEq, Clone, Copy)]
    struct FileCounts {
        num_data_files: usize,
        num_manifest_files: usize,
        num_index_files: usize,
        num_delete_files: usize,
        num_tx_files: usize,
        num_bytes: u64,
    }

    struct MockDatasetFixture {
        // This is a temporary directory that will be deleted when the fixture
        // is dropped
        tmpdir: TempStrDir,
        dataset_path: String,
        mock_store: Arc<MockObjectStore>,
    }

    impl MockDatasetFixture {
        fn try_new_in_memory() -> Result<Self> {
            let mut fixture = Self::try_new()?;
            fixture.dataset_path = format!("shared-memory://{}/my_db", Uuid::new_v4());
            Ok(fixture)
        }

        fn try_new() -> Result<Self> {
            let tmpdir = TempStrDir::default();
            let tmpdir_path = tmpdir.as_str();
            // Use file-object-store:// scheme so that writes go through the ObjectStore
            // wrapper chain (MockObjectStore) instead of the optimized local writer path.
            // The path must always start with "/" (three slashes after the scheme) so that
            // on Windows, a drive letter like "C:" isn't parsed as the URL authority.
            let path_prefix = if tmpdir_path.starts_with('/') {
                ""
            } else {
                "/"
            };
            let dataset_path = format!("file-object-store://{path_prefix}{tmpdir_path}/my_db");
            Ok(Self {
                tmpdir,
                dataset_path,
                mock_store: Arc::new(MockObjectStore::new()),
            })
        }

        fn local_index_dir(&self, uuid: Uuid) -> std::path::PathBuf {
            std::path::Path::new(self.tmpdir.as_str())
                .join("my_db")
                .join(crate::dataset::INDICES_DIR)
                .join(uuid.to_string())
        }

        fn os_params(&self) -> ObjectStoreParams {
            ObjectStoreParams {
                object_store_wrapper: Some(self.mock_store.clone()),
                ..Default::default()
            }
        }

        async fn write_data_impl(
            &self,
            data: impl RecordBatchReader + Send + 'static,
            mode: WriteMode,
        ) -> Result<()> {
            Dataset::write(
                data,
                &self.dataset_path,
                Some(WriteParams {
                    store_params: Some(self.os_params()),
                    commit_handler: Some(Arc::new(RenameCommitHandler)),
                    mode,
                    ..Default::default()
                }),
            )
            .await?;
            Ok(())
        }

        async fn write_some_data_impl(&self, mode: WriteMode) -> Result<()> {
            self.write_data_impl(some_batch(), mode).await?;
            Ok(())
        }

        async fn create_some_data(&self) -> Result<()> {
            self.write_some_data_impl(WriteMode::Create).await
        }

        // Auto-cleanup is disabled by default; this helper creates a dataset
        // with auto-cleanup enabled using the default interval/older_than.
        async fn create_some_data_with_auto_cleanup(&self) -> Result<()> {
            Dataset::write(
                some_batch(),
                &self.dataset_path,
                Some(WriteParams {
                    store_params: Some(self.os_params()),
                    commit_handler: Some(Arc::new(RenameCommitHandler)),
                    mode: WriteMode::Create,
                    auto_cleanup: Some(AutoCleanupParams::default()),
                    ..Default::default()
                }),
            )
            .await?;
            Ok(())
        }

        async fn overwrite_some_data(&self) -> Result<()> {
            self.write_some_data_impl(WriteMode::Overwrite).await
        }

        async fn append_some_data(&self) -> Result<()> {
            self.write_some_data_impl(WriteMode::Append).await
        }

        async fn create_with_data(
            &self,
            data: impl RecordBatchReader + Send + 'static,
        ) -> Result<()> {
            self.write_data_impl(data, WriteMode::Create).await
        }

        async fn append_data(&self, data: impl RecordBatchReader + Send + 'static) -> Result<()> {
            self.write_data_impl(data, WriteMode::Append).await
        }

        async fn overwrite_data(
            &self,
            data: impl RecordBatchReader + Send + 'static,
        ) -> Result<()> {
            self.write_data_impl(data, WriteMode::Overwrite).await
        }

        async fn delete_data(&self, predicate: &str) -> Result<()> {
            let mut db = self.open().await?;
            db.delete(predicate).await?;
            Ok(())
        }

        async fn create_some_index(&self) -> Result<()> {
            let mut db = self.open().await?;
            let index_params = Box::new(VectorIndexParams::ivf_pq(2, 8, 2, MetricType::L2, 5));
            db.create_index(
                &["indexable"],
                IndexType::Vector,
                Some("some_index".to_owned()),
                &*index_params,
                false,
            )
            .await?;
            Ok(())
        }

        fn block_commits(&mut self) {
            let mut policy = self.mock_store.policy.lock().unwrap();
            policy.set_before_policy(
                "block_commit",
                Arc::new(|op, _| -> Result<()> {
                    if op.contains("copy") || op.contains("rename") {
                        return Err(Error::internal("Commit blocked".to_string()));
                    }
                    Ok(())
                }),
            );
        }

        fn block_delete_manifest(&mut self) {
            let mut policy = self.mock_store.policy.lock().unwrap();
            policy.set_before_policy(
                "block_delete_manifest",
                Arc::new(|op, path| -> Result<()> {
                    if op.contains("delete") && path.extension() == Some("manifest") {
                        Err(Error::internal("Delete manifest blocked".to_string()))
                    } else {
                        Ok(())
                    }
                }),
            );
        }

        fn unblock_delete_manifest(&mut self) {
            let mut policy = self.mock_store.policy.lock().unwrap();
            policy.clear_before_policy("block_delete_manifest");
        }

        async fn run_cleanup(&self, before: DateTime<Utc>) -> Result<RemovalStats> {
            let db = self.open().await?;
            cleanup_old_versions(
                &db,
                CleanupPolicyBuilder::default()
                    .before_timestamp(before)
                    .build(),
            )
            .await
        }

        async fn run_cleanup_with_policy(&self, policy: CleanupPolicy) -> Result<RemovalStats> {
            let db = self.open().await?;
            cleanup_old_versions(&db, policy).await
        }

        async fn run_cleanup_with_override(
            &self,
            before: DateTime<Utc>,
            delete_unverified: Option<bool>,
            error_if_tagged_old_versions: Option<bool>,
        ) -> Result<RemovalStats> {
            let db = self.open().await?;
            cleanup_old_versions(
                &db,
                CleanupPolicyBuilder::default()
                    .before_timestamp(before)
                    .delete_unverified(delete_unverified.unwrap_or(false))
                    .error_if_tagged_old_versions(error_if_tagged_old_versions.unwrap_or(true))
                    .build(),
            )
            .await
        }

        async fn open(&self) -> Result<Box<Dataset>> {
            let ds = DatasetBuilder::from_uri(&self.dataset_path)
                .with_read_params(ReadParams {
                    store_options: Some(self.os_params()),
                    ..Default::default()
                })
                .load()
                .await?;
            Ok(Box::new(ds))
        }

        // Load the fixture's dataset.
        async fn load(&self) -> Result<Dataset> {
            self.load_dataset(&self.dataset_path).await
        }

        // Helper to load a dataset with the mock store configured.
        async fn load_dataset(&self, uri: &str) -> Result<Dataset> {
            DatasetBuilder::from_uri(uri)
                .with_read_params(ReadParams {
                    store_options: Some(self.os_params()),
                    ..Default::default()
                })
                .load()
                .await
        }

        // Helper to create a branch and load it as a Dataset.
        async fn create_branch_and_load<V: Into<crate::dataset::refs::Ref>>(
            &self,
            from_dataset: &mut Dataset,
            branch_name: &str,
            source_ref: V,
        ) -> Result<Dataset> {
            let branch = from_dataset
                .create_branch(branch_name, source_ref, Some(self.os_params()))
                .await?;
            crate::utils::test::reopen_with_base_bindings(&branch)
                .with_read_params(ReadParams {
                    store_options: Some(self.os_params()),
                    ..Default::default()
                })
                .with_branch(branch_name, Some(branch.version_id()))
                .load()
                .await
        }

        async fn count_files(&self) -> Result<FileCounts> {
            let registry = Arc::new(ObjectStoreRegistry::default());
            let (os, path) =
                ObjectStore::from_uri_and_params(registry, &self.dataset_path, &self.os_params())
                    .await?;
            let mut file_stream = os.read_dir_all(&path, None);
            let mut file_count = FileCounts {
                num_data_files: 0,
                num_delete_files: 0,
                num_index_files: 0,
                num_manifest_files: 0,
                num_tx_files: 0,
                num_bytes: 0,
            };
            while let Some(path) = file_stream.try_next().await? {
                file_count.num_bytes += path.size;
                match path.location.extension() {
                    Some("lance") => file_count.num_data_files += 1,
                    Some("manifest") => file_count.num_manifest_files += 1,
                    Some("arrow") | Some("bin") => file_count.num_delete_files += 1,
                    Some("idx") => file_count.num_index_files += 1,
                    Some("txn") => file_count.num_tx_files += 1,
                    _ => (),
                }
            }
            Ok(file_count)
        }

        async fn count_blob_files(&self) -> Result<usize> {
            let registry = Arc::new(ObjectStoreRegistry::default());
            let (os, path) =
                ObjectStore::from_uri_and_params(registry, &self.dataset_path, &self.os_params())
                    .await?;
            let mut file_stream = os.read_dir_all(&path, None);
            let mut blob_count = 0usize;
            while let Some(path) = file_stream.try_next().await? {
                if path.location.extension() == Some("blob") {
                    blob_count += 1;
                }
            }
            Ok(blob_count)
        }

        async fn count_rows(&self) -> Result<usize> {
            let db = self.open().await?;
            let count = db.count_rows(None).await?;
            Ok(count)
        }
    }

    /// Expiry for a task without retention rules, which needs no thinning anchor.
    fn legacy_expiry(task: &CleanupTask<'_>) -> VersionExpiry {
        VersionExpiry::new(&task.policy, None, utc_now(), None, task.read_version).unwrap()
    }

    async fn write_dummy_index_artifact(dataset: &Dataset, uuid: Uuid) -> Result<()> {
        let index_dir = dataset.indices_dir().join(uuid.to_string());
        dataset
            .table_state
            .object_store
            .as_ref()
            .put(&index_dir.clone().join("index.idx"), b"idx")
            .await?;
        dataset
            .table_state
            .object_store
            .as_ref()
            .put(&index_dir.clone().join("auxiliary.idx"), b"aux")
            .await?;
        Ok(())
    }

    async fn write_dummy_staging_partial(
        dataset: &Dataset,
        staging_uuid: Uuid,
        shard_uuid: Uuid,
    ) -> Result<()> {
        let shard_dir = dataset
            .indices_dir()
            .join(staging_uuid.to_string())
            .join(format!("partial_{}", shard_uuid));
        dataset
            .table_state
            .object_store
            .as_ref()
            .put(&shard_dir.clone().join("index.idx"), b"idx")
            .await?;
        dataset
            .table_state
            .object_store
            .as_ref()
            .put(&shard_dir.clone().join("auxiliary.idx"), b"aux")
            .await?;
        Ok(())
    }

    fn dummy_index_metadata(
        dataset: &Dataset,
        field_id: i32,
        uuid: Uuid,
        fragment_bitmap: impl IntoIterator<Item = u32>,
    ) -> IndexMetadata {
        IndexMetadata {
            uuid,
            name: "some_index".to_string(),
            fields: vec![field_id],
            covering_fields: vec![],
            dataset_version: dataset.version().version,
            fragment_bitmap: Some(fragment_bitmap.into_iter().collect()),
            index_details: None,
            index_version: IndexType::Vector.version(),
            created_at: None,
            base_id: None,
            files: None,
            clustering_id: None,
            metadata: Default::default(),
        }
    }

    fn blob_v2_batch(blob_len: usize) -> Box<dyn RecordBatchReader + Send> {
        let mut blobs = BlobArrayBuilder::new(1);
        blobs.push_bytes(vec![0u8; blob_len]).unwrap();

        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false),
            blob_field("blob", true),
        ]));

        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from(vec![1])), blobs.finish().unwrap()],
        )
        .unwrap();

        Box::new(RecordBatchIterator::new(
            vec![Ok(batch)].into_iter(),
            schema,
        ))
    }

    // Tiny dedicated objects make individual row retention observable without
    // large payloads or partially live packed objects masking a missing reference.
    fn managed_blob_batch() -> RecordBatch {
        let mut blobs = BlobArrayBuilder::new(2);
        blobs.push_bytes(b"first").unwrap();
        blobs.push_bytes(b"second").unwrap();
        let field = blob_field("blob", false).with_metadata(HashMap::from([
            ("ARROW:extension:name".into(), "lance.blob.v2".into()),
            (
                "lance-encoding:blob-inline-size-threshold".into(),
                "0".into(),
            ),
            (
                "lance-encoding:blob-dedicated-size-threshold".into(),
                "1".into(),
            ),
        ]));
        let schema = Arc::new(ArrowSchema::new_with_metadata(
            vec![Field::new("id", DataType::Int32, false), field],
            HashMap::from([(
                lance_table::feature_flags::MANAGED_BLOBS_META_KEY.to_string(),
                "true".to_string(),
            )]),
        ));
        RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from(vec![0, 1])),
                blobs.finish().unwrap(),
            ],
        )
        .unwrap()
    }

    #[rstest]
    #[case::unprotected(None)]
    #[case::tag(Some("tag"))]
    #[case::branch(Some("branch"))]
    #[case::detached(Some("detached"))]
    #[tokio::test]
    async fn managed_cleanup_preserves_protected_rows(
        #[case] protection: Option<&str>,
        #[values(1, 2)] max_rows_per_file: usize,
    ) {
        let fixture = MockDatasetFixture::try_new().unwrap();
        let batch = managed_blob_batch();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            &fixture.dataset_path,
            Some(WriteParams {
                max_rows_per_file,
                store_params: Some(fixture.os_params()),
                data_storage_version: Some(lance_file::version::LanceFileVersion::V2_2),
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        dataset.update_config([("before", "delete")]).await.unwrap();
        let protected_version = dataset.version_id();
        let protected = match protection {
            Some("tag") => {
                dataset
                    .tags()
                    .create("keep", protected_version)
                    .await
                    .unwrap();
                Some(dataset.clone())
            }
            Some("branch") => Some(
                fixture
                    .create_branch_and_load(&mut dataset, "keep", protected_version)
                    .await
                    .unwrap(),
            ),
            Some("detached") => {
                let version = commit_detached_delete(&Arc::new(dataset.clone()), "id = 1").await;
                Some(dataset.checkout_version(version).await.unwrap())
            }
            _ => None,
        };
        dataset.delete("id = 0").await.unwrap();
        dataset.update_config([("after", "delete")]).await.unwrap();
        dataset
            .cleanup(CleanupPolicy {
                before_version: Some(dataset.version_id()),
                error_if_tagged_old_versions: false,
                ..Default::default()
            })
            .execute()
            .await
            .unwrap();
        assert_eq!(
            fixture.count_blob_files().await.unwrap(),
            if protected.is_some() { 2 } else { 1 }
        );
        let values = Arc::new(dataset)
            .take_blobs_by_indices(&[0], "blob")
            .await
            .unwrap();
        assert_eq!(
            values[0].as_ref().unwrap().read().await.unwrap().as_ref(),
            b"second"
        );
        if let Some(protected) = protected {
            let values = Arc::new(protected)
                .take_blobs_by_indices(&[0], "blob")
                .await
                .unwrap();
            assert_eq!(
                values[0].as_ref().unwrap().read().await.unwrap().as_ref(),
                b"first"
            );
        }
    }

    #[rstest]
    #[tokio::test]
    async fn managed_cleanup_distinguishes_column_projections(
        #[values(false, true)] keep_old: bool,
    ) {
        let fixture = MockDatasetFixture::try_new().unwrap();
        let batch = managed_blob_batch();
        let schema = Arc::new(ArrowSchema::new_with_metadata(
            vec![
                batch.schema().field(0).clone(),
                batch.schema().field(1).clone(),
                batch.schema().field(1).clone().with_name("other"),
            ],
            batch.schema().metadata().clone(),
        ));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                batch.column(0).clone(),
                batch.column(1).clone(),
                batch.column(1).clone(),
            ],
        )
        .unwrap();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch)], schema),
            &fixture.dataset_path,
            Some(WriteParams {
                store_params: Some(fixture.os_params()),
                data_storage_version: Some(lance_file::version::LanceFileVersion::V2_2),
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        dataset.update_config([("before", "drop")]).await.unwrap();
        let old = dataset.clone();
        if keep_old {
            dataset
                .tags()
                .create("keep", dataset.version_id())
                .await
                .unwrap();
        }
        dataset.drop_columns(&["other"]).await.unwrap();
        dataset.update_config([("after", "drop")]).await.unwrap();
        assert_eq!(fixture.count_blob_files().await.unwrap(), 4);
        if keep_old {
            // Both views are retained and share the physical file. Scanning the
            // narrower view first must not hide the old view's second column.
            let task = CleanupTask::new(
                &dataset.cleanup(CleanupPolicy::default()),
                CleanupAction::Execute,
            )
            .unwrap();
            let inspection = Mutex::new(CleanupInspection::default());
            task.inspect_managed_blobs(&dataset, true, &inspection)
                .await
                .unwrap();
            task.inspect_managed_blobs(&old, true, &inspection)
                .await
                .unwrap();
            assert_eq!(
                inspection
                    .lock()
                    .unwrap()
                    .referenced_files
                    .managed_blob_paths
                    .len(),
                4
            );
        }
        dataset
            .cleanup(CleanupPolicy {
                before_version: Some(dataset.version_id()),
                error_if_tagged_old_versions: false,
                ..Default::default()
            })
            .execute()
            .await
            .unwrap();
        assert_eq!(
            fixture.count_blob_files().await.unwrap(),
            if keep_old { 4 } else { 2 }
        );
        let values = Arc::new(dataset)
            .take_blobs_by_indices(&[0, 1], "blob")
            .await
            .unwrap();
        for (value, expected) in values
            .iter()
            .zip([b"first".as_slice(), b"second".as_slice()])
        {
            assert_eq!(
                value.as_ref().unwrap().read().await.unwrap().as_ref(),
                expected
            );
        }
    }

    #[tokio::test(start_paused = true)]
    async fn managed_cleanup_scan_budget_and_cancellation() {
        let batch = managed_blob_batch();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            "memory://",
            None,
        )
        .await
        .unwrap();
        let mut old = dataset.clone();
        dataset
            .append(
                RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
                Some(WriteParams {
                    max_rows_per_file: 1,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
        assert_eq!(dataset.get_fragments().len(), 3);
        // Pause real descriptor reads so polling exposes exactly which scans own
        // permits, without timing assumptions or a production-only test hook.
        dataset.table_state.object_store = Arc::new(ObjectStore::new(
            Arc::new(ThrottledStore::new(
                dataset.table_state.object_store.inner.clone(),
                ThrottleConfig {
                    wait_get_per_call: Duration::from_secs(3600),
                    ..Default::default()
                },
            )),
            url::Url::parse("memory://").unwrap(),
            None,
            None,
            false,
            true,
            2,
            0,
            None,
        ));
        old.table_state.object_store = dataset.table_state.object_store.clone();
        let operation = dataset.cleanup(CleanupPolicy::default());
        let task = CleanupTask::new(&operation, CleanupAction::Execute).unwrap();
        let independent = CleanupTask::new(&operation, CleanupAction::Execute).unwrap();
        assert_eq!(task.managed_scan_permits.available_permits(), 2);
        assert!(!Arc::ptr_eq(
            &task.managed_scan_permits,
            &independent.managed_scan_permits
        ));
        let inspection = Mutex::new(CleanupInspection::default());
        let mut first = Box::pin(task.inspect_managed_blobs(&old, true, &inspection));
        assert!(futures::poll!(&mut first).is_pending());
        assert_eq!(task.managed_scan_permits.available_permits(), 1);
        let mut duplicate = Box::pin(task.inspect_managed_blobs(&old, true, &inspection));
        assert!(futures::poll!(&mut duplicate).is_pending());
        assert_eq!(task.managed_scan_permits.available_permits(), 1);
        let separate_inspection = Mutex::new(CleanupInspection::default());
        let mut separate =
            Box::pin(independent.inspect_managed_blobs(&old, true, &separate_inspection));
        assert!(futures::poll!(&mut separate).is_pending());
        assert_eq!(independent.managed_scan_permits.available_permits(), 1);
        assert_eq!(task.managed_scan_permits.available_permits(), 1);
        drop(separate);
        assert_eq!(independent.managed_scan_permits.available_permits(), 2);

        // Cancelling the initializer releases its permit and lets a duplicate retry.
        drop(first);
        assert_eq!(task.managed_scan_permits.available_permits(), 2);
        assert!(futures::poll!(&mut duplicate).is_pending());
        assert_eq!(task.managed_scan_permits.available_permits(), 1);
        let mut latest = Box::pin(task.inspect_managed_blobs(&dataset, true, &inspection));
        assert!(futures::poll!(&mut latest).is_pending());
        assert_eq!(task.managed_scan_permits.available_permits(), 0);
        assert_eq!(inspection.lock().unwrap().managed_scans.len(), 3);
        drop(latest);
        assert_eq!(task.managed_scan_permits.available_permits(), 1);
        drop(duplicate);
        assert_eq!(task.managed_scan_permits.available_permits(), 2);
        assert!(
            inspection
                .lock()
                .unwrap()
                .managed_scans
                .values()
                .all(|cell| cell.get().is_none())
        );

        // One manifest can use the full budget; its third fragment waits.
        let mut latest = Box::pin(task.inspect_managed_blobs(&dataset, true, &inspection));
        assert!(futures::poll!(&mut latest).is_pending());
        assert_eq!(task.managed_scan_permits.available_permits(), 0);
        assert!(latest.await.unwrap());
        assert_eq!(task.managed_scan_permits.available_permits(), 2);
        assert_eq!(
            inspection
                .lock()
                .unwrap()
                .referenced_files
                .managed_blob_paths
                .len(),
            4
        );
    }

    #[rstest]
    #[case::execute(CleanupAction::Execute)]
    #[case::explain(CleanupAction::Explain { max_candidate_files: 100 })]
    #[tokio::test]
    async fn managed_cleanup_cascade_shares_scan_budget(#[case] action: CleanupAction) {
        let batch = managed_blob_batch();
        // Use the existing filesystem fixture so branch base-path resolution
        // can reopen the parent's objects through a separate object store.
        let fixture = MockDatasetFixture::try_new().unwrap();
        let mut parent = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            &fixture.dataset_path,
            Some(WriteParams {
                max_rows_per_file: 1,
                store_params: Some(fixture.os_params()),
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        for name in ["first", "second"] {
            let mut child = fixture
                .create_branch_and_load(&mut parent, name, (None, None))
                .await
                .unwrap();
            child
                .update_config([
                    ("lance.auto_cleanup.interval", "1"),
                    ("lance.auto_cleanup.retain_versions", "1"),
                ])
                .await
                .unwrap();
            child
                .append(
                    RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
                    Some(WriteParams {
                        max_rows_per_file: 1,
                        skip_auto_cleanup: true,
                        ..Default::default()
                    }),
                )
                .await
                .unwrap();
            // Different source versions put the children in concurrent lineages.
            parent
                .append(
                    RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
                    Some(WriteParams {
                        max_rows_per_file: 1,
                        ..Default::default()
                    }),
                )
                .await
                .unwrap();
        }
        let reads = Arc::new(AtomicUsize::new(0));
        let count = reads.clone();
        fixture.mock_store.policy.lock().unwrap().set_before_policy(
            "count_descriptors",
            Arc::new(move |op, path| {
                if op.starts_with("get") && path.extension() == Some("lance") {
                    count.fetch_add(1, Ordering::SeqCst);
                }
                Ok(())
            }),
        );
        let operation = parent.cleanup(CleanupPolicy {
            before_version: Some(parent.version_id()),
            clean_referenced_branches: true,
            ..Default::default()
        });
        let task = CleanupTask::new(&operation, action).unwrap();
        let branches = task.find_referenced_branches().await.unwrap();
        assert_eq!(branches.len(), 2);
        assert_ne!(branches[0].1, branches[1].1);
        assert_eq!(
            task.expiring_branch_sources(&branches, &legacy_expiry(&task))
                .await
                .unwrap()
                .len(),
            2
        );
        // A closed parent budget must stop the actual cascade before any child
        // can read descriptors. This avoids timing or scheduler assumptions.
        task.managed_scan_permits.close();
        let error = task.run().await.unwrap_err();
        assert!(matches!(error, Error::Internal { .. }));
        assert_contains!(error.to_string(), "cleanup managed scan semaphore closed");
        assert_eq!(reads.load(Ordering::SeqCst), 0);

        let task = CleanupTask::new(&operation, action).unwrap();
        let permits = task.managed_scan_permits.clone();
        task.run().await.unwrap();
        assert!(reads.load(Ordering::SeqCst) > 0);
        assert_eq!(
            permits.available_permits(),
            parent.table_state.object_store.io_parallelism()
        );
        assert_eq!(parent.count_rows(None).await.unwrap(), 6);
        for name in ["first", "second"] {
            let child = parent.checkout_version((name, None)).await.unwrap();
            let values = Arc::new(child)
                .take_blobs_by_indices(&[0], "blob")
                .await
                .unwrap();
            assert_eq!(
                values[0].as_ref().unwrap().read().await.unwrap().as_ref(),
                b"first"
            );
        }
    }

    #[tokio::test]
    async fn managed_cleanup_deduplicates_reads_and_retries_failures() {
        let fixture = MockDatasetFixture::try_new().unwrap();
        let batch = managed_blob_batch();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            &fixture.dataset_path,
            Some(WriteParams {
                store_params: Some(fixture.os_params()),
                data_storage_version: Some(lance_file::version::LanceFileVersion::V2_2),
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        dataset.update_config([("version", "2")]).await.unwrap();
        let reads = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let read_count = reads.clone();
        fixture.mock_store.policy.lock().unwrap().set_before_policy(
            "count_descriptors",
            Arc::new(move |op, path| {
                if op.starts_with("get") && path.extension() == Some("lance") {
                    read_count.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                }
                Ok(())
            }),
        );
        let mut task = CleanupTask::new(
            &dataset.cleanup(CleanupPolicy::default()),
            CleanupAction::Execute,
        )
        .unwrap();
        task.managed_scan_permits = Arc::new(Semaphore::new(1));
        // Warm the session's file metadata cache, then measure one descriptor scan.
        for _ in 0..2 {
            reads.store(0, std::sync::atomic::Ordering::SeqCst);
            task.inspect_managed_blobs(&dataset, false, &Mutex::new(CleanupInspection::default()))
                .await
                .unwrap();
        }
        let single_scan_reads = reads.load(std::sync::atomic::Ordering::SeqCst);
        assert!(single_scan_reads > 0);
        for order in [[false, true], [true, false]] {
            let inspection = Mutex::new(CleanupInspection::default());
            for retained in order {
                let before = reads.load(std::sync::atomic::Ordering::SeqCst);
                let scans =
                    (0..8).map(|_| task.inspect_managed_blobs(&dataset, retained, &inspection));
                for result in futures::future::join_all(scans).await {
                    assert!(result.unwrap());
                }
                let after = reads.load(std::sync::atomic::Ordering::SeqCst);
                assert_eq!(after - before, single_scan_reads);
                task.inspect_managed_blobs(&dataset, retained, &inspection)
                    .await
                    .unwrap();
                assert_eq!(reads.load(std::sync::atomic::Ordering::SeqCst), after);
            }
            assert_eq!(inspection.lock().unwrap().managed_scans.len(), 2);
            assert_eq!(
                inspection
                    .lock()
                    .unwrap()
                    .referenced_files
                    .managed_blob_paths
                    .len(),
                2
            );

            assert!(
                inspection
                    .lock()
                    .unwrap()
                    .verified_files
                    .managed_blob_paths
                    .is_empty()
            );
            assert_eq!(task.managed_scan_permits.available_permits(), 1);
        }

        let file = dataset
            .data_dir()
            .join(dataset.manifest.fragments[0].files[0].path.as_str());
        let saved = dataset
            .table_state
            .object_store
            .read_object(&file)
            .await
            .unwrap()
            .bytes()
            .await
            .unwrap();
        dataset
            .table_state
            .object_store
            .inner
            .delete(&file)
            .await
            .unwrap();
        let before = fixture.count_files().await.unwrap();
        let result = dataset
            .cleanup(CleanupPolicy {
                before_version: Some(dataset.version_id()),
                ..Default::default()
            })
            .execute()
            .await;
        assert!(result.unwrap_err().is_not_found());
        assert_eq!(fixture.count_files().await.unwrap(), before);
        assert_eq!(fixture.count_blob_files().await.unwrap(), 2);

        let inspection = Mutex::new(CleanupInspection::default());
        let error = task
            .inspect_managed_blobs(&dataset, true, &inspection)
            .await
            .unwrap_err();
        assert!(error.is_not_found());
        assert_eq!(task.managed_scan_permits.available_permits(), 1);
        // A missing expired descriptor must not publish successful completion.
        assert!(
            !task
                .inspect_managed_blobs(&dataset, false, &inspection)
                .await
                .unwrap()
        );
        assert!(
            inspection
                .lock()
                .unwrap()
                .managed_scans
                .values()
                .all(|cell| cell.get().is_none())
        );
        assert_eq!(task.managed_scan_permits.available_permits(), 1);
        dataset
            .table_state
            .object_store
            .put_payload(&file, saved.into())
            .await
            .unwrap();
        assert!(
            task.inspect_managed_blobs(&dataset, false, &inspection)
                .await
                .unwrap()
        );
        dataset
            .cleanup(CleanupPolicy {
                before_version: Some(dataset.version_id()),
                ..Default::default()
            })
            .execute()
            .await
            .unwrap();
        assert_eq!(fixture.count_blob_files().await.unwrap(), 2);
    }

    #[tokio::test]
    async fn cleanup_ignores_old_manifest_removed_after_listing() {
        let fixture = MockDatasetFixture::try_new().unwrap();
        fixture.create_some_data().await.unwrap();
        fixture.overwrite_some_data().await.unwrap();
        let dataset = fixture.open().await.unwrap();

        let old_manifest = dataset
            .table_state
            .commit_handler
            .list_manifest_locations(
                &dataset.table_state.base,
                &dataset.table_state.object_store,
                false,
            )
            .try_filter(|location| future::ready(location.version == 1))
            .try_next()
            .await
            .unwrap()
            .unwrap();
        dataset
            .table_state
            .object_store
            .delete(&old_manifest.path)
            .await
            .unwrap();

        let cleanup = CleanupTask::new(
            &dataset.cleanup(CleanupPolicyBuilder::default().build()),
            CleanupAction::Execute,
        )
        .unwrap();
        cleanup
            .process_manifest_file(
                old_manifest,
                &Mutex::new(CleanupInspection::default()),
                &legacy_expiry(&cleanup),
                false,
            )
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn explain_cleanup_does_not_delete_files() {
        let fixture = MockDatasetFixture::try_new().unwrap();
        fixture.create_some_data().await.unwrap();
        MockClock::set_system_time(TimeDelta::try_seconds(1).unwrap().to_std().unwrap());
        fixture.overwrite_some_data().await.unwrap();

        let before_count = fixture.count_files().await.unwrap();
        let policy = CleanupPolicyBuilder::default()
            .before_timestamp(utc_now())
            .build();

        let dataset = fixture.open().await.unwrap();
        let operation = dataset.cleanup(policy);
        let preview = CleanupTask::new(
            &operation,
            CleanupAction::Explain {
                max_candidate_files: 1000,
            },
        )
        .unwrap();
        assert!(preview.delete_execution.is_none());

        // Explain must remain read-only even if a caller forwards an execution context.
        let execution = CleanupTask::new(&operation, CleanupAction::Execute).unwrap();
        let preview = CleanupTask::new_with_ignored_manifests(
            &operation,
            preview.action,
            HashSet::new(),
            false,
            true,
            execution.delete_execution,
            Some(execution.managed_scan_permits),
        )
        .unwrap()
        .run()
        .await
        .unwrap();
        let explanation = operation.explain().await.unwrap();
        assert_eq!(preview.stats, explanation.stats);
        let after_preview_count = fixture.count_files().await.unwrap();

        // Files are not actually removed when explaining cleanup.
        assert_eq!(before_count, after_preview_count);
        assert_eq!(explanation.read_version, 2);
        assert_eq!(explanation.stats.old_versions, 1);
        assert_eq!(explanation.stats.data_files_removed, 1);
        assert_eq!(explanation.stats.transaction_files_removed, 1);
        assert_gt!(explanation.stats.bytes_removed, 0);
        assert!(!explanation.candidate_files.is_empty());
        assert!(!explanation.candidate_files_truncated);

        // Running cleanup with the same policy should remove the same files the
        // explanation reported for this unchanged dataset.
        let removed = operation.execute().await.unwrap();
        let after_cleanup_count = fixture.count_files().await.unwrap();

        assert_eq!(
            removed.bytes_removed,
            before_count.num_bytes - after_cleanup_count.num_bytes
        );
        assert_eq!(removed.old_versions, explanation.stats.old_versions);
        assert_eq!(
            removed.data_files_removed,
            explanation.stats.data_files_removed
        );
        assert_eq!(removed.bytes_removed, explanation.stats.bytes_removed);
    }

    /// The keep/delete rule is unit tested in `file_verdict`; this checks the listing
    /// feeds it, and that manifests record each kind under the key its path maps to.
    #[tokio::test]
    async fn cleanup_keeps_and_removes_every_file_kind() {
        let fixture = MockDatasetFixture::try_new().unwrap();
        // The only data column is a vector, so deletes filter on the row id.
        let delete_some_rows = async || {
            let dataset = fixture.open().await.unwrap();
            let fragment_id = dataset.manifest.fragments[0].id;
            fixture
                .delete_data(&format!("_rowid < {}", (fragment_id << 32) + 20))
                .await
                .unwrap();
        };
        fixture.create_some_data().await.unwrap();
        fixture.create_some_index().await.unwrap();
        delete_some_rows().await;
        // Overwrite drops the index and the old fragments, leaving all of it unreferenced.
        fixture.overwrite_some_data().await.unwrap();
        fixture.create_some_index().await.unwrap();
        delete_some_rows().await;
        let rows_before = fixture.count_rows().await.unwrap();
        MockClock::set_system_time(TimeDelta::try_days(10).unwrap().to_std().unwrap());

        let before = fixture.count_files().await.unwrap();
        let removed = fixture.run_cleanup(utc_now()).await.unwrap();
        let after = fixture.count_files().await.unwrap();

        assert_eq!(removed.old_versions, 5);
        assert_eq!(removed.data_files_removed, 1);
        // An IVF_PQ index stores two files: the index and its quantized storage.
        assert_eq!(removed.index_files_removed, 2);
        assert_eq!(removed.deletion_files_removed, 1);
        assert_eq!(removed.transaction_files_removed, 5);
        // Reported bytes match the storage delta exactly with every kind in the mix, so
        // no kind is silently contributing zero.
        assert_eq!(removed.bytes_removed, before.num_bytes - after.num_bytes);
        assert_eq!(
            after,
            FileCounts {
                num_data_files: 1,
                num_manifest_files: 1,
                num_index_files: 2,
                num_delete_files: 1,
                num_tx_files: 1,
                num_bytes: after.num_bytes,
            }
        );
        assert_eq!(fixture.count_rows().await.unwrap(), rows_before);
    }

    #[rstest]
    #[case::packed(100 * 1024)]
    #[case::dedicated(5 * 1024 * 1024)]
    #[tokio::test]
    async fn cleanup_blob_v2_sidecar_files(#[case] blob_len: usize) {
        let tmpdir = TempStrDir::default();
        let params = WriteParams {
            data_storage_version: Some(lance_file::version::LanceFileVersion::V2_2),
            ..Default::default()
        };
        Dataset::write(
            blob_v2_batch(blob_len),
            tmpdir.as_str(),
            Some(params.clone()),
        )
        .await
        .unwrap();
        let mut dataset = Dataset::write(
            blob_v2_batch(blob_len),
            tmpdir.as_str(),
            Some(WriteParams {
                mode: WriteMode::Append,
                ..params
            }),
        )
        .await
        .unwrap();

        let data_dir = std::path::Path::new(tmpdir.as_str()).join("data");
        let stale_dirs = std::fs::read_dir(&data_dir)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .filter(|path| path.is_dir())
            .collect::<Vec<_>>();
        assert_eq!(stale_dirs.len(), 2);

        compact_files(&mut dataset, CompactionOptions::default(), None)
            .await
            .unwrap();
        assert_eq!(dataset.manifest.fragments.len(), 1);

        let removed = cleanup_old_versions(
            &dataset,
            CleanupPolicyBuilder::default()
                .delete_unverified(true)
                .build(),
        )
        .await
        .unwrap();

        assert_eq!(removed.data_files_removed, 4);
        for stale_dir in stale_dirs {
            assert!(!stale_dir.exists(), "{} remains", stale_dir.display());
        }
        let retained_dirs = std::fs::read_dir(&data_dir)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .filter(|path| path.is_dir())
            .collect::<Vec<_>>();
        assert_eq!(retained_dirs.len(), 1);
        assert!(
            std::fs::read_dir(&retained_dirs[0])
                .unwrap()
                .next()
                .is_some()
        );
        assert_eq!(dataset.count_rows(None).await.unwrap(), 2);
    }

    #[tokio::test]
    async fn cleanup_recent_blob_v2_sidecar_files_when_verified() {
        let fixture = MockDatasetFixture::try_new().unwrap();

        Dataset::write(
            blob_v2_batch(100 * 1024),
            &fixture.dataset_path,
            Some(WriteParams {
                store_params: Some(fixture.os_params()),
                commit_handler: Some(Arc::new(RenameCommitHandler)),
                mode: WriteMode::Create,
                data_storage_version: Some(lance_file::version::LanceFileVersion::V2_2),
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        let data_dir = std::path::Path::new(fixture.tmpdir.as_str()).join("my_db/data");
        let sidecar_dir = std::fs::read_dir(&data_dir)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .find(|path| path.is_dir())
            .unwrap();

        Dataset::write(
            blob_v2_batch(1024),
            &fixture.dataset_path,
            Some(WriteParams {
                store_params: Some(fixture.os_params()),
                commit_handler: Some(Arc::new(RenameCommitHandler)),
                mode: WriteMode::Overwrite,
                data_storage_version: Some(lance_file::version::LanceFileVersion::V2_2),
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        // Old version is verified (referenced by an old manifest) even though the files are
        // recent; cleanup should remove them without waiting 7 days.
        fixture
            .run_cleanup(utc_now() + TimeDelta::seconds(1))
            .await
            .unwrap();

        assert_eq!(fixture.count_blob_files().await.unwrap(), 0);
        assert!(!sidecar_dir.exists());
    }

    #[rstest]
    #[case::default_policy(false, 0, true)]
    #[case::delete_unverified(true, 0, false)]
    #[case::old_empty_directory(false, 10, false)]
    #[tokio::test]
    async fn cleanup_applies_sidecar_directory_retention_policy(
        #[case] delete_unverified: bool,
        #[case] days_elapsed: i64,
        #[case] should_preserve: bool,
    ) {
        let real_now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap();
        MockClock::set_system_time(real_now);

        let fixture = MockDatasetFixture::try_new().unwrap();
        fixture.create_some_data().await.unwrap();
        let dataset = fixture.open().await.unwrap();
        let data_dir = std::path::Path::new(fixture.tmpdir.as_str()).join("my_db/data");
        let retained_dir = data_dir.join(
            dataset.manifest.fragments[0].files[0]
                .path
                .strip_suffix(".lance")
                .unwrap(),
        );
        let in_progress_dir = data_dir.join(Uuid::new_v4().to_string());
        std::fs::create_dir_all(&retained_dir).unwrap();
        std::fs::create_dir_all(&in_progress_dir).unwrap();
        MockClock::set_system_time(
            real_now + TimeDelta::try_days(days_elapsed).unwrap().to_std().unwrap(),
        );

        let policy = CleanupPolicyBuilder::default()
            .before_timestamp(utc_now())
            .delete_unverified(delete_unverified)
            .build();
        dataset.cleanup(policy.clone()).explain().await.unwrap();
        assert!(retained_dir.exists());
        assert!(in_progress_dir.exists());

        let removed = cleanup_old_versions(&dataset, policy).await.unwrap();
        assert_eq!(removed.data_files_removed, 0);
        assert!(data_dir.exists());
        assert!(retained_dir.exists());
        assert_eq!(in_progress_dir.exists(), should_preserve);
    }

    #[rstest]
    #[case::version_number(false)]
    #[case::raw_main_alias(true)]
    #[tokio::test]
    async fn cleanup_error_when_tagged_old_versions(#[case] use_main_alias: bool) {
        // We should not clean up old versions that are tagged.
        // This tests when `error_if_tagged_old_version=true`.
        // When `true`, no files should be cleaned and a `Error::CleanupError`
        // should be returned.
        let fixture = MockDatasetFixture::try_new().unwrap();
        fixture.create_some_data().await.unwrap();
        fixture.overwrite_some_data().await.unwrap();
        fixture.overwrite_some_data().await.unwrap();

        let dataset = *(fixture.open().await.unwrap());

        let reference = |version| {
            if use_main_alias {
                crate::dataset::refs::Ref::Version(Some("main".to_string()), Some(version))
            } else {
                crate::dataset::refs::Ref::VersionNumber(version)
            }
        };
        dataset
            .tags()
            .create("old-tag", reference(1))
            .await
            .unwrap();
        dataset
            .tags()
            .create("another-old-tag", reference(3))
            .await
            .unwrap();
        dataset
            .tags()
            .update("another-old-tag", reference(2))
            .await
            .unwrap();
        for tag in dataset.tags().list().await.unwrap().values() {
            assert_eq!(tag.branch, None);
        }

        MockClock::set_system_time(TimeDelta::try_days(10).unwrap().to_std().unwrap());

        let removed = fixture
            .run_cleanup(utc_now() - TimeDelta::try_days(20).unwrap())
            .await
            .unwrap();
        assert_eq!(removed.old_versions, 0);

        let mut cleanup_error = fixture
            .run_cleanup(utc_now() - TimeDelta::try_days(8).unwrap())
            .await
            .err()
            .unwrap();
        assert_contains!(
            cleanup_error.to_string(),
            "Cleanup error: 2 tagged version(s) have been marked for cleanup. Either set `error_if_tagged_old_versions=false` or delete the following tag(s) to enable cleanup:"
        );

        dataset.tags().delete("old-tag").await.unwrap();

        cleanup_error = fixture
            .run_cleanup(utc_now() - TimeDelta::try_days(8).unwrap())
            .await
            .err()
            .unwrap();
        assert_contains!(
            cleanup_error.to_string(),
            "Cleanup error: 1 tagged version(s) have been marked for cleanup. Either set `error_if_tagged_old_versions=false` or delete the following tag(s) to enable cleanup:"
        );

        dataset.tags().delete("another-old-tag").await.unwrap();

        let removed = fixture
            .run_cleanup(utc_now() - TimeDelta::try_days(8).unwrap())
            .await
            .unwrap();
        assert_eq!(removed.old_versions, 2);
    }

    #[tokio::test]
    async fn cleanup_around_tagged_old_versions() {
        // We should not clean up old versions that are tagged.
        // This tests when `error_if_tagged_old_version=false`.
        // When `false`, old versions should be cleaned up except
        // latest and those that are tagged.
        let fixture = MockDatasetFixture::try_new().unwrap();
        fixture.create_some_data().await.unwrap();
        fixture.overwrite_some_data().await.unwrap();
        fixture.overwrite_some_data().await.unwrap();

        let dataset = *(fixture.open().await.unwrap());

        dataset.tags().create("old-tag", 1).await.unwrap();
        dataset.tags().create("another-old-tag", 2).await.unwrap();
        dataset.tags().create("tag-latest", 3).await.unwrap();

        MockClock::set_system_time(TimeDelta::try_days(10).unwrap().to_std().unwrap());

        let mut removed = fixture
            .run_cleanup_with_override(
                utc_now() - TimeDelta::try_days(8).unwrap(),
                None,
                Some(false),
            )
            .await
            .unwrap();

        assert_eq!(removed.old_versions, 0);

        dataset.tags().delete("old-tag").await.unwrap();

        removed = fixture
            .run_cleanup_with_override(
                utc_now() - TimeDelta::try_days(8).unwrap(),
                None,
                Some(false),
            )
            .await
            .unwrap();
        assert_eq!(removed.old_versions, 1);

        dataset.tags().delete("another-old-tag").await.unwrap();

        removed = fixture
            .run_cleanup_with_override(
                utc_now() - TimeDelta::try_days(8).unwrap(),
                None,
                Some(false),
            )
            .await
            .unwrap();

        assert_eq!(removed.old_versions, 1);
    }

    #[tokio::test]
    async fn cleanup_deletes_data_files_newer_than_tagged_version() {
        // A tag on an old version must not prevent cleanup from deleting data
        // files that belong only to newer, untagged versions. The listing
        // cutoff used to be the earliest retained manifest time; with a tag
        // that pulled the cutoff backwards and skipped those newer files.
        // After their manifests were removed they became permanent orphans
        // (https://github.com/lance-format/lance/issues/8705).
        MockClock::set_system_time(std::time::Duration::from_secs(0));
        let fixture = MockDatasetFixture::try_new().unwrap();
        fixture.create_some_data().await.unwrap();
        MockClock::set_system_time(TimeDelta::try_days(1).unwrap().to_std().unwrap());
        fixture.overwrite_some_data().await.unwrap();
        MockClock::set_system_time(TimeDelta::try_days(2).unwrap().to_std().unwrap());
        fixture.overwrite_some_data().await.unwrap();

        let dataset = *(fixture.open().await.unwrap());
        dataset.tags().create("keep-v1", 1).await.unwrap();

        MockClock::set_system_time(TimeDelta::try_days(10).unwrap().to_std().unwrap());

        let before_count = fixture.count_files().await.unwrap();
        assert_eq!(before_count.num_data_files, 3);
        assert_eq!(before_count.num_manifest_files, 3);

        let removed = fixture
            .run_cleanup_with_override(
                utc_now() - TimeDelta::try_days(8).unwrap(),
                None,
                Some(false),
            )
            .await
            .unwrap();

        assert_eq!(removed.old_versions, 1);
        assert_eq!(removed.data_files_removed, 1);

        let after_count = fixture.count_files().await.unwrap();
        assert_eq!(after_count.num_manifest_files, 2);
        assert_eq!(after_count.num_data_files, 2);
        assert_eq!(after_count.num_tx_files, 2);
    }

    #[rstest]
    #[case::head_error(Some(0))]
    #[case::read_error(Some(1))]
    #[case::missing_source(None)]
    #[tokio::test]
    async fn cleanup_preserves_child_after_source_manifest_failure(
        #[case] fail_request: Option<usize>,
    ) {
        MockClock::set_system_time(std::time::Duration::ZERO);
        let fixture = MockDatasetFixture::try_new().unwrap();
        fixture.create_some_data().await.unwrap();
        let mut parent = fixture.open().await.unwrap();
        let source_manifest = parent.table_state.manifest_location.path.clone();
        let child = fixture
            .create_branch_and_load(&mut parent, "child", (None, None))
            .await
            .unwrap();
        let expected = child.scan().try_into_batch().await.unwrap();
        MockClock::set_system_time(TimeDelta::try_days(10).unwrap().to_std().unwrap());
        fixture.overwrite_some_data().await.unwrap();

        let source_reads = Arc::new(AtomicUsize::new(0));
        if let Some(fail_request) = fail_request {
            let source_reads = source_reads.clone();
            fixture.mock_store.policy.lock().unwrap().set_before_policy(
                "fail_branch_source",
                Arc::new(move |operation, path| {
                    // get_opts serves both HEAD (first) and the subsequent range read.
                    if operation == "get_opts"
                        && path == &source_manifest
                        && source_reads.fetch_add(1, Ordering::SeqCst) == fail_request
                    {
                        return Err(Error::internal("transient branch source read"));
                    }
                    Ok(())
                }),
            );
        } else {
            parent
                .table_state
                .object_store
                .inner
                .delete(&source_manifest)
                .await
                .unwrap();
        }
        let before = fixture.count_files().await.unwrap();
        let policy = CleanupPolicy {
            before_version: Some(2),
            error_if_tagged_old_versions: false,
            ..Default::default()
        };
        let result = fixture.run_cleanup_with_policy(policy.clone()).await;
        if let Some(fail_request) = fail_request {
            let error = result.unwrap_err();
            assert!(matches!(error, Error::IO { .. }), "{error}");
            assert_contains!(error.to_string(), "transient branch source read");
            assert_eq!(source_reads.load(Ordering::SeqCst), fail_request + 1);
            let after = fixture.count_files().await.unwrap();
            assert_eq!(after.num_data_files, before.num_data_files);
            assert_eq!(after.num_manifest_files, before.num_manifest_files);
            fixture
                .mock_store
                .policy
                .lock()
                .unwrap()
                .clear_before_policy("fail_branch_source");
            let retried = fixture.run_cleanup_with_policy(policy).await.unwrap();
            assert_eq!(retried.data_files_removed, 0);
        } else {
            assert_eq!(result.unwrap().data_files_removed, 0);
        }
        assert_eq!(child.scan().try_into_batch().await.unwrap(), expected);
    }

    /// Writes a parent at `uri` and forks a branch from a version that, once
    /// this returns, alone names the parent's data file, deletion file, index
    /// and managed blob.
    async fn fork_branch_holding_parent_objects(uri: &str) -> Dataset {
        let batch = managed_blob_batch();
        let mut parent = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            uri,
            Some(WriteParams {
                data_storage_version: Some(lance_file::version::LanceFileVersion::V2_2),
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        parent.delete("id = 0").await.unwrap();
        parent
            .create_index(
                &["id"],
                IndexType::Scalar,
                Some("id_idx".into()),
                &ScalarIndexParams::default(),
                false,
            )
            .await
            .unwrap();
        let fork_version = parent.version_id();
        parent
            .create_branch("branch", fork_version, None)
            .await
            .unwrap();
        parent.delete("id >= 0").await.unwrap();
        parent.drop_index("id_idx").await.unwrap();
        parent
    }

    async fn clean_every_old_version(uri: &str) {
        let dataset = Dataset::open(uri).await.unwrap();
        clean_every_old_version_in(&dataset).await;
    }

    async fn clean_every_old_version_in(dataset: &Dataset) {
        cleanup_old_versions(
            dataset,
            CleanupPolicy {
                before_version: Some(dataset.version_id()),
                // The mocked clock puts every commit before the real file
                // times, so only an unfiltered listing reaches the parent's files.
                delete_unverified: true,
                ..Default::default()
            },
        )
        .await
        .unwrap();
    }

    async fn assert_cleanup_keeps_branch_parent_objects(recorded: &str, cleaned: &str) {
        fork_branch_holding_parent_objects(recorded).await;
        let cleaner = DatasetBuilder::from_uri(cleaned)
            .with_base_store_params(recorded, Default::default())
            .load()
            .await
            .unwrap();
        clean_every_old_version_in(&cleaner).await;

        let branch = Arc::new(
            Dataset::open(recorded)
                .await
                .unwrap()
                .checkout_branch("branch")
                .await
                .unwrap(),
        );
        let mut lookup = branch.scan();
        lookup.filter("id = 1").unwrap();
        assert_eq!(lookup.try_into_batch().await.unwrap().num_rows(), 1);
        let values = branch.take_blobs_by_indices(&[0], "blob").await.unwrap();
        assert_eq!(
            values[0].as_ref().unwrap().read().await.unwrap().as_ref(),
            b"second"
        );
    }

    fn local_file_uri(scheme: &str, path: &str) -> String {
        let path = path.replace('\\', "/");
        let path_prefix = if path.starts_with('/') { "" } else { "/" };
        format!("{scheme}://{path_prefix}{path}")
    }

    #[test]
    fn local_file_uri_keeps_windows_drive_letters_out_of_authority() {
        assert_eq!(
            local_file_uri("file-object-store", r"C:\Users\runner\dataset"),
            "file-object-store:///C:/Users/runner/dataset"
        );
    }

    #[rstest]
    #[case::recorded_spelling(str::to_string)]
    #[case::file_url(|path: &str| local_file_uri("file", path))]
    #[case::trailing_slash(|path: &str| format!("{path}/"))]
    #[case::dot_segments(|path: &str| format!("{path}/./sub/.."))]
    #[case::percent_encoded(|path: &str| local_file_uri("file", &path.replace('.', "%2E")))]
    #[case::scheme_alias(|path: &str| local_file_uri("file-object-store", path))]
    #[tokio::test]
    async fn cleanup_keeps_parent_objects_of_branch_recorded_under_another_uri_spelling(
        #[case] respell: fn(&str) -> String,
    ) {
        let uri = TempStrDir::default();
        let respelled = respell(uri.as_str());
        let registry = Arc::new(ObjectStoreRegistry::default());
        assert_eq!(
            ObjectStore::extract_path_from_uri(registry.clone(), &respelled).unwrap(),
            ObjectStore::extract_path_from_uri(registry, uri.as_str()).unwrap()
        );
        assert_cleanup_keeps_branch_parent_objects(uri.as_str(), &respelled).await;
    }

    // Ordinary reads and cleanup resolve the caller's authorized path. A
    // symlink spelling requires the caller to resolve it explicitly.
    #[cfg(unix)]
    #[rstest]
    #[case::branch_recorded_through_symlink("link", "dataset")]
    #[case::cleaned_through_symlink("dataset", "link")]
    #[cfg_attr(
        target_os = "macos",
        case::branch_recorded_through_firmlink("firmlink", "dataset")
    )]
    #[cfg_attr(
        target_os = "macos",
        case::cleaned_through_firmlink("dataset", "firmlink")
    )]
    #[tokio::test]
    async fn cleanup_keeps_parent_objects_of_branch_across_a_link(
        #[case] recorded: &str,
        #[case] cleaned: &str,
    ) {
        let temp = TempStrDir::default();
        let root = std::fs::canonicalize(temp.as_str()).unwrap();
        let root = root.to_str().unwrap();
        let spelling = |name: &str| match name {
            // The same directory on the data volume, which realpath does not merge.
            "firmlink" => format!("/System/Volumes/Data{root}/dataset"),
            name => format!("{root}/{name}"),
        };
        std::fs::create_dir(spelling("dataset")).unwrap();
        std::os::unix::fs::symlink(spelling("dataset"), spelling("link")).unwrap();
        if recorded == "link" || cleaned == "link" {
            let parent = fork_branch_holding_parent_objects(&spelling("dataset")).await;
            assert!(Dataset::open(&spelling("link")).await.is_err());
            clean_every_old_version_in(&parent).await;
            let branch = Arc::new(parent.checkout_branch("branch").await.unwrap());
            assert_eq!(branch.scan().try_into_batch().await.unwrap().num_rows(), 1);
            let values = branch.take_blobs_by_indices(&[0], "blob").await.unwrap();
            assert_eq!(
                values[0].as_ref().unwrap().read().await.unwrap().as_ref(),
                b"second"
            );
        } else {
            assert_cleanup_keeps_branch_parent_objects(&spelling(recorded), &spelling(cleaned))
                .await;
        }
    }

    async fn data_objects(dataset: &Dataset) -> Vec<Path> {
        let dirs = ["data", "_deletions", "_indices", "_blobs"]
            .map(|dir| dataset.table_state.base.clone().join(dir));
        dataset
            .table_state
            .object_store
            .read_dir_all(&dataset.table_state.base, None)
            .map_ok(|meta| meta.location)
            .try_filter(|path| future::ready(dirs.iter().any(|dir| path.prefix_matches(dir))))
            .try_collect()
            .await
            .unwrap()
    }

    #[tokio::test]
    async fn parent_cleanup_reclaims_objects_only_a_deleted_branch_held() {
        let uri = TempStrDir::default();
        let mut parent = fork_branch_holding_parent_objects(uri.as_str()).await;
        clean_every_old_version(uri.as_str()).await;
        assert!(!data_objects(&parent).await.is_empty());

        parent.delete_branch("branch").await.unwrap();
        clean_every_old_version(uri.as_str()).await;
        let left = data_objects(&parent).await;
        assert!(left.is_empty(), "{left:?}");
    }

    #[rstest]
    #[case::direct_base(false, false)]
    #[case::dataset_root(true, false)]
    #[cfg_attr(unix, case::local_alias(false, true))]
    #[tokio::test]
    async fn cleanup_keeps_live_data_in_nested_base(
        #[case] is_dataset_root: bool,
        #[case] local_alias: bool,
    ) {
        let temp = TempStrDir::default();
        let uri = format!("{}/table.lance", temp.as_str());
        let nested = format!("{uri}/data/archive");
        let data_dir = if is_dataset_root {
            format!("{nested}/data")
        } else {
            nested.clone()
        };
        let base_uri = if local_alias {
            format!("{}/archive-link", temp.as_str())
        } else {
            nested.clone()
        };
        let batch = arrow_array::record_batch!(("id", Int32, [1, 2, 3])).unwrap();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            uri.as_str(),
            Some(
                WriteParams::default()
                    .with_initial_bases(vec![BasePath::new(
                        7,
                        base_uri.clone(),
                        None,
                        is_dataset_root,
                    )])
                    .with_target_bases(vec![7]),
            ),
        )
        .await
        .unwrap();

        #[cfg(unix)]
        if local_alias {
            std::fs::create_dir_all(format!("{uri}/data")).unwrap();
            std::fs::rename(&base_uri, &nested).unwrap();
            std::os::unix::fs::symlink(&nested, &base_uri).unwrap();
            assert!(dataset.scan().try_into_batch().await.is_err());
        }
        let file = &dataset.fragments()[0].files[0];
        assert_eq!(file.base_id, Some(7));
        let live_path = format!("{data_dir}/{}", file.path);
        let orphan_path = format!("{data_dir}/orphan.lance");
        assert!(std::path::Path::new(&live_path).is_file());
        std::fs::write(&orphan_path, b"unreferenced").unwrap();

        let stats = cleanup_old_versions(&dataset, expire_below(dataset.version_id(), true))
            .await
            .unwrap();
        assert_eq!(stats.data_files_removed, 1);
        assert!(!std::path::Path::new(&orphan_path).exists());
        assert!(std::path::Path::new(&live_path).is_file());
        let reopened = crate::utils::test::reopen_with_base_bindings(&dataset)
            .load()
            .await
            .unwrap();
        if local_alias {
            assert!(reopened.scan().try_into_batch().await.is_err());
        } else {
            assert_eq!(reopened.scan().try_into_batch().await.unwrap(), batch);
        }

        dataset
            .create_branch("archive", dataset.version_id(), None)
            .await
            .unwrap();
        let overwritten = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            Arc::new(dataset),
            Some(WriteParams {
                mode: WriteMode::Overwrite,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        clean_every_old_version_in(&overwritten).await;
        assert!(std::path::Path::new(&live_path).is_file());

        #[cfg(unix)]
        if local_alias {
            std::fs::remove_file(&base_uri).unwrap();
            std::fs::rename(&nested, &base_uri).unwrap();
        }
        let branch = crate::utils::test::reopen_with_base_bindings(&overwritten)
            .with_branch("archive", None)
            .load()
            .await
            .unwrap();
        assert_eq!(branch.scan().try_into_batch().await.unwrap(), batch);
    }

    #[cfg(unix)]
    #[rstest]
    #[case::base_registered_through_link(true, false)]
    #[case::base_registered_through_real_path(false, false)]
    #[case::link_outside_data(false, true)]
    #[tokio::test]
    async fn cleanup_keeps_compaction_output_listed_through_local_aliases(
        #[case] use_link: bool,
        #[case] outside_data: bool,
    ) {
        let temp = TempStrDir::default();
        let uri = format!("{}/table.lance", temp.as_str());
        let real = if outside_data {
            format!("{}/archive", temp.as_str())
        } else {
            format!("{uri}/data/archive")
        };
        let link = format!("{uri}/data/archive-link");
        std::fs::create_dir_all(&real).unwrap();
        std::fs::create_dir_all(format!("{uri}/data")).unwrap();
        if use_link {
            std::fs::create_dir(&link).unwrap();
        } else {
            std::os::unix::fs::symlink(&real, &link).unwrap();
        }

        let batch = arrow_array::record_batch!(("id", Int32, [1, 2, 3, 4])).unwrap();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            uri.as_str(),
            Some(WriteParams {
                max_rows_per_file: 2,
                initial_bases: Some(vec![BasePath::new(
                    7,
                    if use_link { link.clone() } else { real.clone() },
                    None,
                    false,
                )]),
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let group = CompactionGroup {
            fragments: dataset.fragments().to_vec(),
            output_clustering_id: None,
            output_metadata: HashMap::new(),
        };
        let plan = DefaultCompactionPlanner::new(CompactionOptions {
            target_rows_per_fragment: 4,
            ..Default::default()
        })
        .unwrap()
        .plan_groups_with_output_bases(&dataset, vec![(group, Some(7))])
        .await
        .unwrap()
        .plan;
        execute_compaction_plan_with_output_bases(&mut dataset, plan, None)
            .await
            .unwrap();
        assert_eq!(dataset.fragments().len(), 1);
        let file = &dataset.fragments()[0].files[0];
        assert_eq!(file.base_id, Some(7));
        let file_name = file.path.clone();
        let live = std::path::Path::new(&real).join(&file_name);
        if use_link {
            std::fs::rename(std::path::Path::new(&link).join(&file_name), &live).unwrap();
            std::fs::remove_dir(&link).unwrap();
            std::os::unix::fs::symlink(&real, &link).unwrap();
            assert!(dataset.scan().try_into_batch().await.is_err());
        }
        let orphan = format!("{uri}/data/orphan.lance");
        assert!(live.is_file());
        std::fs::write(&orphan, b"unreferenced").unwrap();

        let stats = cleanup_old_versions(&dataset, expire_below(dataset.version_id(), true))
            .await
            .unwrap();
        assert_eq!(stats.data_files_removed, 3);
        assert!(!std::path::Path::new(&orphan).exists());
        assert!(live.is_file());
        if use_link {
            std::fs::remove_file(&link).unwrap();
            std::fs::create_dir(&link).unwrap();
            std::fs::rename(&live, std::path::Path::new(&link).join(&file_name)).unwrap();
        }
        let reopened = crate::utils::test::reopen_with_base_bindings(&dataset)
            .load()
            .await
            .unwrap();
        assert_eq!(reopened.scan().try_into_batch().await.unwrap(), batch);
    }

    #[rstest]
    #[case::recorded_path(str::to_string)]
    #[case::file_object_store_scheme(|dir: &str| local_file_uri("file-object-store", dir))]
    #[tokio::test]
    async fn cleanup_keeps_then_reclaims_a_branch_blob_on_a_nested_base(
        #[case] base_uri: fn(&str) -> String,
    ) {
        let uri = TempStrDir::default();
        let payload = b"receipt";
        let blob_dir = format!("{}/_blobs", uri.as_str());
        std::fs::create_dir_all(&blob_dir).unwrap();
        std::fs::write(format!("{blob_dir}/receipt.blob"), payload).unwrap();
        let blob_base = base_uri(&blob_dir);

        let mut values = BlobDescriptorArrayBuilder::new("blob");
        values
            .push(BlobDescriptor::Managed {
                base_id: Some(7),
                uri: "receipt.blob".to_string(),
                offset: 0,
                size: payload.len() as u64,
            })
            .unwrap();
        let (field, column) = values.finish().unwrap().into_parts();
        let schema = Arc::new(managed_blob_schema(vec![field]));
        let batch = RecordBatch::try_new(schema.clone(), vec![column]).unwrap();
        let mut parent = Dataset::write(
            RecordBatchIterator::new([Ok(batch)], schema),
            uri.as_str(),
            Some(WriteParams {
                data_storage_version: Some(lance_file::version::LanceFileVersion::V2_2),
                initial_bases: Some(vec![BasePath::new(7, blob_base, None, false)]),
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        parent
            .create_branch("branch", parent.version_id(), None)
            .await
            .unwrap();

        let rows = arrow_array::record_batch!(("id", Int32, [0])).unwrap();
        let parent = Dataset::write(
            RecordBatchIterator::new([Ok(rows.clone())], rows.schema()),
            Arc::new(parent),
            Some(WriteParams {
                mode: WriteMode::Overwrite,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        clean_every_old_version_in(&parent).await;

        let branch = parent.checkout_branch("branch").await.unwrap();
        let values = Arc::new(branch)
            .take_blobs_by_indices(&[0], "blob")
            .await
            .unwrap();
        assert_eq!(
            values[0].as_ref().unwrap().read().await.unwrap().as_ref(),
            payload
        );

        let mut parent = crate::utils::test::reopen_with_base_bindings(&parent)
            .load()
            .await
            .unwrap();
        let receipt = parent
            .table_state
            .base
            .clone()
            .join("_blobs")
            .join("receipt.blob");
        parent.delete_branch("branch").await.unwrap();
        clean_every_old_version_in(&parent).await;
        assert!(
            !parent
                .table_state
                .object_store
                .exists(&receipt)
                .await
                .unwrap(),
            "cleanup retained {receipt}"
        );
    }

    #[rstest]
    #[case::data_base(false, "file")]
    #[case::dataset_root(true, "file")]
    #[cfg_attr(target_os = "linux", case::data_base_direct(false, "file+direct"))]
    #[cfg_attr(target_os = "linux", case::dataset_root_direct(true, "file+direct"))]
    #[tokio::test]
    async fn cleanup_keeps_nested_root_added_on_child(
        #[case] is_dataset_root: bool,
        #[case] blob_scheme: &str,
    ) {
        // `file+direct` is opt-in, so the sessions must register it explicitly.
        let registry = Arc::new(ObjectStoreRegistry::default());
        #[cfg(target_os = "linux")]
        registry.insert(
            "file+direct",
            Arc::new(lance_io::object_store::providers::local::FileStoreProvider),
        );
        let session = Arc::new(Session::new(0, 0, registry));
        let uri = TempStrDir::default();
        let rows = arrow_array::record_batch!(("id", Int32, [0])).unwrap();
        let mut parent = Dataset::write(
            RecordBatchIterator::new([Ok(rows.clone())], rows.schema()),
            uri.as_str(),
            Some(WriteParams {
                session: Some(session.clone()),
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let child = Arc::new(
            parent
                .create_branch("child", parent.version_id(), None)
                .await
                .unwrap(),
        );
        let blob_dir = format!("{}/_blobs", uri.as_str());
        std::fs::create_dir_all(&blob_dir).unwrap();
        std::fs::write(format!("{blob_dir}/receipt.blob"), b"receipt").unwrap();
        let child = child
            .add_bases(
                vec![BasePath::new(
                    7,
                    format!("{blob_scheme}://{blob_dir}"),
                    Some("main".to_string()),
                    is_dataset_root,
                )],
                None,
            )
            .await
            .unwrap();
        let mut values = BlobDescriptorArrayBuilder::new("blob");
        values
            .push(BlobDescriptor::Managed {
                base_id: Some(7),
                uri: "receipt.blob".to_string(),
                offset: 0,
                size: 7,
            })
            .unwrap();
        let (field, column) = values.finish().unwrap().into_parts();
        let schema = Arc::new(managed_blob_schema(vec![field]));
        let batch = RecordBatch::try_new(schema.clone(), vec![column]).unwrap();
        let child = Arc::new(
            Dataset::write(
                RecordBatchIterator::new([Ok(batch)], schema),
                Arc::new(child),
                Some(WriteParams {
                    mode: WriteMode::Overwrite,
                    data_storage_version: Some(lance_file::version::LanceFileVersion::V2_2),
                    session: Some(session.clone()),
                    ..Default::default()
                }),
            )
            .await
            .unwrap(),
        );
        let blob = child.take_blobs_by_indices(&[0], "blob").await.unwrap();
        assert_eq!(
            blob[0].as_ref().unwrap().read().await.unwrap().as_ref(),
            b"receipt"
        );
        parent.update_config([("revision", "2")]).await.unwrap();
        parent.update_config([("revision", "3")]).await.unwrap();
        let mut parent = DatasetBuilder::from_uri(uri.as_str())
            .with_session(session.clone())
            .with_base_store_params(format!("{blob_scheme}://{blob_dir}"), Default::default())
            .load()
            .await
            .unwrap();
        clean_every_old_version_in(&parent).await;
        let receipt = parent
            .table_state
            .base
            .clone()
            .join("_blobs")
            .join("receipt.blob");
        assert!(
            parent
                .table_state
                .object_store
                .exists(&receipt)
                .await
                .unwrap(),
            "parent cleanup deleted a live blob registered only on its child"
        );
        let child = Arc::new(parent.checkout_branch("child").await.unwrap());
        let blob = child.take_blobs_by_indices(&[0], "blob").await.unwrap();
        assert_eq!(
            blob[0].as_ref().unwrap().read().await.unwrap().as_ref(),
            b"receipt"
        );

        parent.delete_branch("child").await.unwrap();
        clean_every_old_version_in(&parent).await;
        assert!(
            !parent
                .table_state
                .object_store
                .exists(&receipt)
                .await
                .unwrap(),
            "cleanup retained {receipt}"
        );
    }

    #[cfg(feature = "aws")]
    #[tokio::test]
    async fn cleanup_reclaims_a_parent_blob_named_only_by_a_foreign_root() {
        let uri = TempStrDir::default();
        let rows = arrow_array::record_batch!(("id", Int32, [0])).unwrap();
        let mut parent = Dataset::write(
            RecordBatchIterator::new([Ok(rows.clone())], rows.schema()),
            uri.as_str(),
            None,
        )
        .await
        .unwrap();
        let child = Arc::new(
            parent
                .create_branch("child", parent.version_id(), None)
                .await
                .unwrap(),
        );
        let blob_dir = format!("{}/_blobs", uri.as_str());
        std::fs::create_dir_all(&blob_dir).unwrap();
        std::fs::write(format!("{blob_dir}/receipt.blob"), b"receipt").unwrap();
        let child = child
            .add_bases(
                vec![BasePath::new(
                    7,
                    "s3://bucket-b/orders".to_string(),
                    Some("main".to_string()),
                    true,
                )],
                None,
            )
            .await
            .unwrap();
        let mut values = BlobDescriptorArrayBuilder::new("blob");
        values
            .push(BlobDescriptor::Managed {
                base_id: Some(7),
                uri: "_blobs/receipt.blob".to_string(),
                offset: 0,
                size: 7,
            })
            .unwrap();
        let (field, column) = values.finish().unwrap().into_parts();
        let schema = Arc::new(managed_blob_schema(vec![field]));
        let batch = RecordBatch::try_new(schema.clone(), vec![column]).unwrap();
        // The blob writer resolves existing bases through the open child handle,
        // so bind the region there to avoid a live S3 region lookup.
        let storage_options = HashMap::from([
            ("region".to_string(), "us-east-1".to_string()),
            ("aws_access_key_id".to_string(), "test".to_string()),
            ("aws_secret_access_key".to_string(), "test".to_string()),
        ]);
        let child = DatasetBuilder::from_uri(uri.as_str())
            .with_branch("child", Some(child.version_id()))
            .with_base_store_params(
                "s3://bucket-b/orders",
                ObjectStoreParams {
                    storage_options_accessor: Some(Arc::new(
                        StorageOptionsAccessor::with_static_options(storage_options.clone()),
                    )),
                    ..Default::default()
                },
            )
            .load()
            .await
            .unwrap();
        Dataset::write(
            RecordBatchIterator::new([Ok(batch)], schema),
            Arc::new(child),
            Some(WriteParams {
                mode: WriteMode::Overwrite,
                data_storage_version: Some(lance_file::version::LanceFileVersion::V2_2),
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        parent.update_config([("revision", "2")]).await.unwrap();
        parent.update_config([("revision", "3")]).await.unwrap();

        let parent = DatasetBuilder::from_uri(uri.as_str())
            .with_base_store_params(
                "s3://bucket-b/orders",
                ObjectStoreParams {
                    storage_options_accessor: Some(Arc::new(
                        StorageOptionsAccessor::with_static_options(storage_options),
                    )),
                    ..Default::default()
                },
            )
            .load()
            .await
            .unwrap();
        let child = parent.checkout_branch("child").await.unwrap();
        let foreign = child.object_store(Some(7)).await.unwrap();
        assert_eq!(foreign.store_prefix, "s3$bucket-b");
        assert!(!crate::dataset::blob::may_be_same_store(
            child.session.store_registry().as_ref(),
            &parent.table_state.object_store,
            foreign.scheme(),
            &foreign.store_prefix,
        ));

        let receipt = parent
            .table_state
            .base
            .clone()
            .join("_blobs")
            .join("receipt.blob");
        assert!(
            parent
                .table_state
                .object_store
                .exists(&receipt)
                .await
                .unwrap()
        );
        cleanup_old_versions(
            &parent,
            CleanupPolicy {
                before_version: Some(parent.version_id()),
                delete_unverified: true,
                ..Default::default()
            },
        )
        .await
        .unwrap();
        assert!(
            !parent
                .table_state
                .object_store
                .exists(&receipt)
                .await
                .unwrap(),
            "parent cleanup kept {receipt} for a root on {prefix}",
            prefix = foreign.store_prefix
        );
    }

    #[tokio::test]
    async fn root_cleanup_drops_its_fork_once_a_grandchild_reads_only_its_parent() {
        let uri = TempStrDir::default();
        let batch = managed_blob_batch();
        let rows = || RecordBatchIterator::new([Ok(batch.clone())], batch.schema());
        let mut root = Dataset::write(
            rows(),
            uri.as_str(),
            Some(WriteParams {
                data_storage_version: Some(lance_file::version::LanceFileVersion::V2_2),
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let fork_version = root.version_id();
        let mut child = root
            .create_branch("child", fork_version, None)
            .await
            .unwrap();
        // The child replaces the rows it inherited and drops the history that
        // named them, so the grandchild reads only the child's objects.
        child.delete("true").await.unwrap();
        child.append(rows(), None).await.unwrap();
        child
            .cleanup(CleanupPolicy {
                before_version: Some(child.version_id()),
                ..Default::default()
            })
            .execute()
            .await
            .unwrap();
        let grandchild = Arc::new(
            child
                .create_branch("grandchild", child.version_id(), None)
                .await
                .unwrap(),
        );
        root.delete("id = 0").await.unwrap();
        clean_every_old_version(uri.as_str()).await;

        let versions = Dataset::open(uri.as_str())
            .await
            .unwrap()
            .versions()
            .await
            .unwrap();
        assert!(
            versions
                .iter()
                .all(|version| version.version != fork_version),
            "{versions:?}"
        );
        let values = grandchild
            .take_blobs_by_indices(&[1], "blob")
            .await
            .unwrap();
        assert_eq!(
            values[0].as_ref().unwrap().read().await.unwrap().as_ref(),
            b"second"
        );
    }

    #[cfg(unix)]
    fn relative_to_working_directory(path: &str) -> String {
        let depth = std::env::current_dir().unwrap().components().count() - 1;
        format!("{}{path}", "/..".repeat(depth).trim_start_matches('/'))
    }

    #[rstest]
    #[case::unnamed_root(
        |root: &str| BasePath::new(7, format!("{root}/other"), None, true),
        true
    )]
    #[cfg_attr(
        unix,
        case::unnamed_root_with_relative_uri(
            |root: &str| BasePath::new(
                7,
                relative_to_working_directory(&format!("{root}/other")),
                None,
                true,
            ),
            true
        )
    )]
    #[cfg_attr(
        unix,
        case::relative_uri_of_this_dataset(
            |root: &str| BasePath::new(
                7,
                relative_to_working_directory(&format!("{root}/dataset")),
                Some("other".into()),
                true,
            ),
            true
        )
    )]
    #[case::main_alias(
        |root: &str| BasePath::new(7, format!("{root}/other"), Some("main".into()), true),
        true
    )]
    #[case::other_branch_root(
        |root: &str| BasePath::new(7, format!("{root}/other"), Some("other".into()), true),
        false
    )]
    #[case::copied_from_this_dataset(
        |root: &str| BasePath::new(5, format!("{root}/other"), None, true),
        false
    )]
    #[case::root_at_the_id_and_path_of_a_registration(
        |root: &str| BasePath::new(6, format!("{root}/other"), None, true),
        true
    )]
    #[case::registered_at_this_uri(
        |root: &str| BasePath::new(7, format!("{root}/dataset"), Some("primary".into()), true),
        true
    )]
    #[cfg_attr(
        unix,
        case::registered_through_a_symlink(
            |root: &str| BasePath::new(7, format!("{root}/link"), Some("primary".into()), true),
            true
        )
    )]
    #[case::unknown_scheme(
        |_: &str| BasePath::new(7, "no-such-scheme://table".into(), Some("other".into()), true),
        true
    )]
    #[case::missing_directory(
        |root: &str| BasePath::new(7, format!("{root}/missing"), Some("other".into()), true),
        true
    )]
    #[cfg_attr(
        feature = "aws",
        case::s3_base_on_a_local_dataset(
            |_: &str| BasePath::new(7, "s3://bucket/table".into(), Some("other".into()), true),
            false
        )
    )]
    #[tokio::test]
    async fn parent_base_ids_follow_branch_lineage_then_location(
        #[case] base: fn(&str) -> BasePath,
        #[case] is_parent: bool,
    ) {
        let temp = TempStrDir::default();
        let root = temp.as_str();
        std::fs::create_dir(format!("{root}/other")).unwrap();
        let rows = arrow_array::record_batch!(("id", Int32, [0])).unwrap();
        let schema = rows.schema();
        let mut parent = Dataset::write(
            RecordBatchIterator::new([Ok(rows)], schema),
            &format!("{root}/dataset"),
            None,
        )
        .await
        .unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(format!("{root}/dataset"), format!("{root}/link")).unwrap();
        // As a shallow clone of `other` this dataset lists it as a root that
        // every branch copies under the same id and path.
        let bases = &mut Arc::make_mut(&mut parent.manifest).base_paths;
        bases.insert(5, BasePath::new(5, format!("{root}/other"), None, true));
        // Id 6 is a registration at the same path a branch root can reuse.
        // A different name means the branch did not copy it unchanged.
        bases.insert(
            6,
            BasePath::new(6, format!("{root}/other"), Some("primary".into()), true),
        );
        let task = CleanupTask::new(
            &parent.cleanup(CleanupPolicy::default()),
            CleanupAction::Execute,
        )
        .unwrap();
        let mut manifest = parent.manifest.as_ref().clone();
        manifest.branch = Some("branch".to_string());
        let base = base(root);
        let id = base.id;
        manifest.base_paths.insert(id, base);
        assert_eq!(
            task.parent_base_ids(&manifest).contains(&Some(id)),
            is_parent
        );
    }

    #[cfg(feature = "aws")]
    #[tokio::test]
    async fn different_buckets_are_not_the_same_location() {
        let registry = Arc::new(ObjectStoreRegistry::default());
        let params = ObjectStoreParams {
            storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
                HashMap::from([
                    ("region".to_string(), "us-east-1".to_string()),
                    ("aws_access_key_id".to_string(), "test".to_string()),
                    ("aws_secret_access_key".to_string(), "test".to_string()),
                ]),
            ))),
            ..Default::default()
        };
        let (owner, base) =
            ObjectStore::from_uri_and_params(registry.clone(), "s3://bucket-a/orders", &params)
                .await
                .unwrap();
        assert!(may_be_same_location(
            registry.as_ref(),
            &owner,
            None,
            "s3://bucket-a/orders",
            &base,
        ));
        assert!(may_be_same_location(
            registry.as_ref(),
            &owner,
            None,
            "s3+ddb://bucket-a/orders",
            &base,
        ));
        assert!(!may_be_same_location(
            registry.as_ref(),
            &owner,
            None,
            "s3://bucket-b/orders",
            &base,
        ));
    }

    #[cfg(feature = "azure")]
    #[tokio::test]
    async fn same_path_on_another_azure_account_is_not_a_parent_base() {
        let dir = TempStrDir::default();
        let rows = arrow_array::record_batch!(("id", Int32, [0])).unwrap();
        let dataset = Dataset::write(
            RecordBatchIterator::new([Ok(rows.clone())], rows.schema()),
            dir.as_str(),
            None,
        )
        .await
        .unwrap();

        async fn parent_base(dataset: &Dataset, base_account: &str) -> (String, bool) {
            let params = ObjectStoreParams {
                storage_options_accessor: Some(Arc::new(
                    StorageOptionsAccessor::with_static_options(HashMap::from([
                        ("account_name".to_string(), "account-a".to_string()),
                        ("account_key".to_string(), "dGVzdA==".to_string()),
                        ("base_7.account_name".to_string(), base_account.to_string()),
                    ])),
                )),
                ..Default::default()
            };
            let registry = dataset.session.store_registry();
            let owner_uri = "az://container@account-a.dfs.core.windows.net/orders";
            let (owner, owner_base) = ObjectStore::from_uri_and_params_for_table(
                registry,
                owner_uri,
                &params.scoped_to_base(None),
            )
            .await
            .unwrap();
            let mut dataset = dataset.with_object_store(owner.clone(), Some(params.clone()));
            dataset.table_state.base = owner_base.clone();
            dataset.table_state.uri = owner_uri.to_string();
            dataset.refs = crate::dataset::refs::Refs::new(
                owner,
                dataset.commit_handler(),
                crate::dataset::refs::BranchLocation {
                    path: owner_base,
                    uri: owner_uri.to_string(),
                    branch: None,
                },
            );
            let base_uri = format!("az://container@{base_account}.dfs.core.windows.net/orders");
            dataset.table_state.base_store_params = Some(Arc::new(HashMap::from([(
                base_uri.clone(),
                params.scoped_to_base(Some(7)).into_owned(),
            )])));
            let base = BasePath::new(7, base_uri, Some("other".to_string()), false);
            Arc::make_mut(&mut dataset.manifest)
                .base_paths
                .insert(7, base);
            let opened = dataset.object_store(Some(7)).await.unwrap();
            let mut manifest = dataset.manifest.as_ref().clone();
            manifest.branch = Some("branch".to_string());
            let task = CleanupTask::new(
                &dataset.cleanup(CleanupPolicy::default()),
                CleanupAction::Execute,
            )
            .unwrap();
            (
                opened.store_prefix.clone(),
                task.parent_base_ids(&manifest).contains(&Some(7)),
            )
        }

        let (opened, is_parent) = parent_base(&dataset, "account-b").await;
        assert_eq!(opened, "az$container@account-b");
        assert!(!is_parent);

        let (opened, is_parent) = parent_base(&dataset, "account-a").await;
        assert_eq!(opened, "az$container@account-a");
        assert!(is_parent);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn unnamed_root_keeps_a_relative_uri_recorded_elsewhere() {
        if let Ok(root) = std::env::var("LANCE_RELATIVE_URI_CHILD") {
            let wrong = std::fs::canonicalize("../dataset").unwrap();
            let dataset_path = std::fs::canonicalize(format!("{root}/dataset")).unwrap();
            assert_ne!(wrong, dataset_path);
            let parent = Dataset::open(&format!("{root}/dataset")).await.unwrap();
            let registry = parent.session.store_registry();
            assert!(!may_be_same_location(
                registry.as_ref(),
                &parent.table_state.object_store,
                parent.initial_storage_options(),
                "../dataset",
                &parent.table_state.base,
            ));
            let task = CleanupTask::new(
                &parent.cleanup(CleanupPolicy::default()),
                CleanupAction::Execute,
            )
            .unwrap();
            let mut manifest = parent.manifest.as_ref().clone();
            manifest.branch = Some("branch".to_string());
            manifest
                .base_paths
                .insert(7, BasePath::new(7, "../dataset".to_string(), None, true));
            assert!(task.parent_base_ids(&manifest).contains(&Some(7)));
            return;
        }

        let root = TempStrDir::default();
        let root_path = root.as_str().to_string();
        std::fs::create_dir_all(format!("{root_path}/writer")).unwrap();
        std::fs::create_dir_all(format!("{root_path}/reader/nested")).unwrap();
        std::fs::create_dir_all(format!("{root_path}/reader/dataset")).unwrap();
        let rows = arrow_array::record_batch!(("id", Int32, [0])).unwrap();
        Dataset::write(
            RecordBatchIterator::new([Ok(rows.clone())], rows.schema()),
            &format!("{root_path}/dataset"),
            None,
        )
        .await
        .unwrap();
        assert_eq!(
            std::fs::canonicalize(format!("{root_path}/writer/../dataset")).unwrap(),
            std::fs::canonicalize(format!("{root_path}/dataset")).unwrap()
        );
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .arg("dataset::cleanup::tests::unnamed_root_keeps_a_relative_uri_recorded_elsewhere")
            .arg("--exact")
            .current_dir(format!("{root_path}/reader/nested"))
            .env("LANCE_RELATIVE_URI_CHILD", &root_path)
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            output.status.success() && stdout.contains("1 passed"),
            "stdout:\n{stdout}\nstderr:\n{stderr}",
        );
    }

    #[tokio::test]
    async fn cleanup_collects_detached_staging_manifest() {
        MockClock::set_system_time(std::time::Duration::from_secs(0));
        let fixture = MockDatasetFixture::try_new().unwrap();
        fixture.create_some_data().await.unwrap();
        let dataset = fixture.open().await.unwrap();
        let detached_version = lance_table::format::DETACHED_VERSION_MASK | 7;
        let staging_manifest = dataset
            .versions_dir()
            .join(format!("d{detached_version}.manifest-{}", Uuid::new_v4()));
        dataset
            .table_state
            .object_store
            .put(&staging_manifest, b"orphan")
            .await
            .unwrap();
        assert_eq!(
            staging_manifest_version(&remove_prefix(&staging_manifest, &dataset.table_state.base)),
            Some(detached_version)
        );

        cleanup_old_versions(
            &dataset,
            CleanupPolicyBuilder::default()
                .delete_unverified(true)
                .build(),
        )
        .await
        .unwrap();

        assert!(
            !dataset
                .table_state
                .object_store
                .exists(&staging_manifest)
                .await
                .unwrap(),
            "cleanup retained a detached staging manifest"
        );
    }

    #[tokio::test]
    async fn cleanup_collects_removed_file_metrics() {
        let fixture = MockDatasetFixture::try_new().unwrap();
        let row_count = 512;
        let mut data_gen = BatchGenerator::new()
            .col(Box::new(
                IncrementingInt32::new().named("filter_me".to_owned()),
            ))
            .col(Box::new(RandomVector::new().named("indexable".to_owned())));

        fixture
            .create_with_data(data_gen.batch(row_count))
            .await
            .unwrap();
        fixture
            .append_data(data_gen.batch(row_count))
            .await
            .unwrap();
        fixture.create_some_index().await.unwrap();
        fixture.delete_data("filter_me < 20").await.unwrap();
        MockClock::set_system_time(TimeDelta::try_days(10).unwrap().to_std().unwrap());
        fixture
            .overwrite_data(data_gen.batch(row_count))
            .await
            .unwrap();
        fixture.delete_data("filter_me >= 40").await.unwrap();

        let before_count = fixture.count_files().await.unwrap();
        let removed = fixture
            .run_cleanup(utc_now() - TimeDelta::try_days(8).unwrap())
            .await
            .unwrap();
        let after_count = fixture.count_files().await.unwrap();

        let data_files_removed = (before_count.num_data_files - after_count.num_data_files) as u64;
        let transaction_files_removed =
            (before_count.num_tx_files - after_count.num_tx_files) as u64;
        let index_files_removed =
            (before_count.num_index_files - after_count.num_index_files) as u64;
        let deletion_files_removed =
            (before_count.num_delete_files - after_count.num_delete_files) as u64;

        assert_eq!(removed.data_files_removed, data_files_removed);
        assert_eq!(removed.transaction_files_removed, transaction_files_removed);
        assert_eq!(removed.index_files_removed, index_files_removed);
        assert_eq!(removed.deletion_files_removed, deletion_files_removed);
        assert_gt!(removed.data_files_removed, 0);
        assert_gt!(removed.transaction_files_removed, 0);
        assert_gt!(removed.index_files_removed, 0);
        assert_gt!(removed.deletion_files_removed, 0);
    }

    /// A branch reaches its parent's files through `base_id`, and
    /// `retain_branch_lineage_files` promotes those into the parent's keep set. An
    /// overlay inherited that way must be promoted too, or the parent deletes a
    /// file the branch still reads.
    #[tokio::test]
    async fn lineage_retention_covers_inherited_overlay_files() {
        use lance_table::format::overlay::{DataOverlayFile, OverlayCoverage};
        use roaring::RoaringBitmap;

        MockClock::set_system_time(Duration::ZERO);
        let fixture = MockDatasetFixture::try_new().unwrap();
        fixture.create_some_data().await.unwrap();

        // Give the parent an overlay, then branch from it: `shallow_clone` stamps
        // the overlay's `base_id` so the branch resolves it against the parent.
        let mut dataset = fixture.open().await.unwrap();
        let mut fragments: Vec<_> = dataset
            .get_fragments()
            .iter()
            .map(|f| f.metadata().clone())
            .collect();
        let mut overlay_file = fragments[0].files[0].clone();
        overlay_file.path = "overlay.lance".to_string();
        fragments[0].overlays = vec![DataOverlayFile {
            data_file: overlay_file,
            coverage: OverlayCoverage::Shared(Arc::new(RoaringBitmap::from_iter([0_u32]))),
            committed_version: dataset.manifest.version,
        }];
        let transaction = Transaction::new(
            dataset.manifest.version,
            Operation::Overwrite {
                fragments,
                schema: dataset.schema().clone(),
                config_upsert_values: None,
                initial_bases: None,
            },
            None,
        );
        dataset
            .apply_commit(transaction, &Default::default(), &Default::default())
            .await
            .unwrap();

        let root_version = dataset.manifest.version;
        let mut root_location = dataset.table_state.manifest_location.clone();
        root_location.identity = Some("root-identity".to_string());
        let branch = fixture
            .create_branch_and_load(&mut dataset, "child", (None, None))
            .await
            .unwrap();
        let branch_fragments = branch.get_fragments();
        let inherited = &branch_fragments[0].metadata().overlays[0].data_file;
        assert!(
            inherited.base_id.is_some(),
            "the branch must reach the parent's overlay through base_id"
        );
        dataset.update_config([("after", "branch")]).await.unwrap();
        MockClock::advance_system_time(Duration::from_secs(1));

        // Discovering the inherited overlay must retain its source version before
        // the parent's manifests and store records are classified for deletion.
        let task = CleanupTask::new(
            &dataset.cleanup(
                CleanupPolicyBuilder::default()
                    .before_timestamp(utc_now())
                    .build(),
            ),
            CleanupAction::Execute,
        )
        .unwrap();
        let referenced_branches = task.find_referenced_branches().await.unwrap();
        let expiring_sources = task
            .expiring_branch_sources(&referenced_branches, &legacy_expiry(&task))
            .await
            .unwrap();
        let inspection = task
            .retain_branch_lineage_files(
                CleanupInspection::default(),
                &referenced_branches,
                &expiring_sources,
                &HashSet::new(),
            )
            .await
            .unwrap();
        assert!(
            inspection
                .branch_referenced_versions
                .contains(&root_version)
        );
        let branch_versions = inspection.branch_referenced_versions.clone();
        let inspection = Mutex::new(inspection);
        task.process_manifest_file(
            root_location,
            &inspection,
            &legacy_expiry(&task).with_branch_held(branch_versions),
            false,
        )
        .await
        .unwrap();
        let inspection = inspection.into_inner().unwrap();
        assert!(
            !inspection
                .old_manifests
                .values()
                .any(|expired| expired.version == root_version)
        );
        assert!(
            !inspection.retired_records.contains_key(&root_version),
            "a retained branch root must not be retired from authoritative history"
        );
        let overlay_path = Path::from("data/overlay.lance");
        assert!(
            inspection
                .referenced_files
                .data_paths
                .contains(&overlay_path),
            "the inherited overlay must be promoted into the parent's keep set"
        );
    }

    #[rstest]
    #[case::child_inherits_base(false)]
    #[case::grandchild_registers_base(true)]
    #[tokio::test]
    async fn cleanup_keeps_descendant_compaction_output_with_retained_source(
        #[case] grandchild_registers_base: bool,
    ) {
        let directory = TempStrDir::default();
        let uri = format!("{directory}/events.lance");
        let rows = arrow_array::record_batch!(("id", Int32, [10, 20, 30, 40])).unwrap();
        let mut main = Dataset::write(
            RecordBatchIterator::new([Ok(rows.clone())], rows.schema()),
            uri.as_str(),
            Some(WriteParams {
                data_storage_version: Some(lance_file::version::LanceFileVersion::V2_2),
                max_rows_per_file: 2,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let mut parent = if grandchild_registers_base {
            main.create_branch("parent", main.version_id(), None)
                .await
                .unwrap()
        } else {
            main
        };

        let archive = object_store::local::LocalFileSystem::new()
            .path_to_filesystem(&parent.data_dir().join("archive"))
            .unwrap();
        let archive_id = 7;
        let base = BasePath::new(
            archive_id,
            archive.to_str().unwrap().to_owned(),
            Some("archive_data".into()),
            false,
        );
        if !grandchild_registers_base {
            parent = Arc::new(parent)
                .add_bases(vec![base.clone()], None)
                .await
                .unwrap();
        }
        let source_version = parent.version_id();
        let mut child = parent
            .create_branch("child", source_version, None)
            .await
            .unwrap();
        let (mut writer, writer_name) = if grandchild_registers_base {
            let grandchild = child
                .create_branch("grandchild", child.version_id(), None)
                .await
                .unwrap();
            (
                Arc::new(grandchild)
                    .add_bases(vec![base], None)
                    .await
                    .unwrap(),
                "grandchild",
            )
        } else {
            (child, "child")
        };

        let group = CompactionGroup {
            fragments: writer.fragments().to_vec(),
            output_clustering_id: None,
            output_metadata: HashMap::new(),
        };
        let planner = DefaultCompactionPlanner::new(CompactionOptions {
            target_rows_per_fragment: 4,
            ..Default::default()
        })
        .unwrap();
        let result = planner
            .plan_groups_with_output_bases(&writer, vec![(group, Some(archive_id))])
            .await
            .unwrap();
        execute_compaction_plan_with_output_bases(&mut writer, result.plan, None)
            .await
            .unwrap();
        assert_eq!(writer.fragments().len(), 1);
        let output = &writer.fragments()[0].files[0];
        assert_eq!(output.base_id, Some(archive_id));
        let live = archive.join(&output.path);
        assert!(live.is_file());
        let orphan = archive.join("unused.lance");
        std::fs::write(&orphan, b"unreferenced").unwrap();

        let operation = parent.cleanup(CleanupPolicy {
            clean_referenced_branches: true,
            ..expire_below(source_version, true)
        });
        let explanation = operation.explain().await.unwrap();
        assert!(explanation.referenced_branches.is_empty());
        assert_eq!(operation.execute().await.unwrap().data_files_removed, 1);
        assert!(!orphan.exists());
        assert!(live.is_file());

        let reopened = parent.checkout_branch(writer_name).await.unwrap();
        assert_eq!(reopened.scan().try_into_batch().await.unwrap(), rows);
        assert_eq!(
            parent
                .checkout_version(source_version)
                .await
                .unwrap()
                .scan()
                .try_into_batch()
                .await
                .unwrap(),
            rows
        );
    }

    #[tokio::test]
    async fn lineage_retention_skips_inline_deletion_paths() {
        use lance_table::format::{DeletionFile, DeletionFileType};
        use lance_table::transaction::{Operation, Transaction};
        use roaring::RoaringBitmap;

        MockClock::set_system_time(Duration::ZERO);
        let fixture = MockDatasetFixture::try_new().unwrap();
        fixture.create_some_data().await.unwrap();

        let mut dataset = fixture.open().await.unwrap();
        let mut fragments = dataset
            .get_fragments()
            .iter()
            .map(|fragment| fragment.metadata().clone())
            .collect::<Vec<_>>();
        let mut encoded = Vec::new();
        RoaringBitmap::from_iter([0_u32])
            .serialize_into(&mut encoded)
            .unwrap();
        fragments[0].deletion_file = Some(DeletionFile {
            read_version: dataset.manifest.version,
            id: 7,
            file_type: DeletionFileType::Bitmap,
            num_deleted_rows: Some(1),
            base_id: None,
            path: None,
            inline: Some(encoded.into()),
        });
        let transaction = Transaction::new(
            dataset.manifest.version,
            Operation::Delete {
                updated_fragments: fragments,
                deleted_fragment_ids: vec![],
                predicate: "inline deletion".to_string(),
            },
            None,
        );
        dataset
            .apply_commit(transaction, &Default::default(), &Default::default())
            .await
            .unwrap();

        let branch = fixture
            .create_branch_and_load(&mut dataset, "child", (None, None))
            .await
            .unwrap();
        let inherited = branch
            .manifest
            .fragments
            .iter()
            .find_map(|fragment| fragment.deletion_file.as_ref())
            .expect("branch should inherit the inline deletion");
        assert!(inherited.is_inline());
        assert!(
            inherited.base_id.is_some(),
            "the branch should resolve the inherited metadata through base_id"
        );

        dataset.update_config([("after", "branch")]).await.unwrap();
        MockClock::advance_system_time(Duration::from_secs(1));
        let operation = dataset.cleanup(
            CleanupPolicyBuilder::default()
                .before_timestamp(utc_now())
                .build(),
        );
        let task = CleanupTask::new(&operation, CleanupAction::Execute).unwrap();
        let referenced_branches = task.find_referenced_branches().await.unwrap();
        assert!(referenced_branches.iter().any(|(name, _)| name == "child"));
        let expiring_sources = task
            .expiring_branch_sources(&referenced_branches, &legacy_expiry(&task))
            .await
            .unwrap();
        let inspection = task
            .retain_branch_lineage_files(
                CleanupInspection::default(),
                &referenced_branches,
                &expiring_sources,
                &HashSet::new(),
            )
            .await
            .unwrap();

        assert!(
            !inspection.referenced_files.data_paths.is_empty(),
            "the inherited data files should remain referenced"
        );
        assert!(
            inspection.referenced_files.delete_paths.is_empty(),
            "an inline deletion must not create a referenced _deletions path: {:?}",
            inspection.referenced_files.delete_paths
        );
    }

    /// A keep set built from `fragment.files` alone omits overlay data files, so
    /// cleanup would delete live data.
    #[tokio::test]
    async fn keep_set_covers_referenced_overlay_files() {
        use lance_table::format::overlay::{DataOverlayFile, OverlayCoverage};
        use roaring::RoaringBitmap;

        let fixture = MockDatasetFixture::try_new().unwrap();
        fixture.create_some_data().await.unwrap();

        // The overlay file need not exist: the keep set comes from manifest
        // metadata alone.
        let mut dataset = fixture.open().await.unwrap();
        let mut fragments: Vec<_> = dataset
            .get_fragments()
            .iter()
            .map(|f| f.metadata().clone())
            .collect();
        let mut overlay_file = fragments[0].files[0].clone();
        overlay_file.path = "overlay.lance".to_string();
        fragments[0].overlays = vec![DataOverlayFile {
            data_file: overlay_file,
            coverage: OverlayCoverage::Shared(Arc::new(RoaringBitmap::from_iter([0_u32]))),
            committed_version: dataset.manifest.version,
        }];
        let transaction = Transaction::new(
            dataset.manifest.version,
            Operation::Overwrite {
                fragments,
                schema: dataset.schema().clone(),
                config_upsert_values: None,
                initial_bases: None,
            },
            None,
        );
        dataset
            .apply_commit(transaction, &Default::default(), &Default::default())
            .await
            .unwrap();

        let task = CleanupTask::new(
            &dataset.cleanup(
                CleanupPolicyBuilder::default()
                    .before_timestamp(utc_now())
                    .build(),
            ),
            CleanupAction::Execute,
        )
        .unwrap();
        let inspection = task
            .process_manifests(&legacy_expiry(&task), CleanupInspection::default())
            .await
            .unwrap();
        let kept: HashSet<&Path> = inspection
            .referenced_files
            .data_paths
            .iter()
            .chain(inspection.verified_files.data_paths.iter())
            .collect();

        let overlay_path = Path::from("data/overlay.lance");
        assert!(
            kept.contains(&overlay_path),
            "the overlay's data file must be in the keep set, got {kept:?}"
        );
    }

    #[tokio::test]
    async fn cleanup_removes_preexisting_empty_index_directories() {
        let fixture = MockDatasetFixture::try_new().unwrap();
        fixture.create_some_data().await.unwrap();

        let mut dataset = fixture.open().await.unwrap();
        let field_id = dataset.schema().field("indexable").unwrap().id;
        let stale_uuid = Uuid::new_v4();
        let nested_stale_uuid = Uuid::new_v4();
        let referenced_uuid = Uuid::new_v4();

        std::fs::create_dir_all(fixture.local_index_dir(stale_uuid)).unwrap();
        std::fs::create_dir_all(
            fixture
                .local_index_dir(nested_stale_uuid)
                .join("empty_nested_dir"),
        )
        .unwrap();
        std::fs::create_dir_all(fixture.local_index_dir(referenced_uuid)).unwrap();

        let referenced_index = dummy_index_metadata(&dataset, field_id, referenced_uuid, [0_u32]);
        let create_index_tx = Transaction::new(
            dataset.manifest.version,
            Operation::CreateIndex {
                new_indices: vec![referenced_index],
                removed_indices: vec![],
            },
            None,
        );
        dataset
            .apply_commit(create_index_tx, &Default::default(), &Default::default())
            .await
            .unwrap();

        let real_now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap();
        MockClock::set_system_time(real_now + TimeDelta::try_days(10).unwrap().to_std().unwrap());
        let in_progress_uuid = Uuid::new_v4();
        write_dummy_index_artifact(&dataset, in_progress_uuid)
            .await
            .unwrap();
        let in_progress_empty_dir = fixture
            .local_index_dir(in_progress_uuid)
            .join("empty_in_progress_dir");
        std::fs::create_dir_all(&in_progress_empty_dir).unwrap();

        let removed = fixture
            .run_cleanup(utc_now() - TimeDelta::try_days(7).unwrap())
            .await
            .unwrap();

        assert_eq!(removed.index_files_removed, 0);
        assert!(!fixture.local_index_dir(stale_uuid).exists());
        assert!(!fixture.local_index_dir(nested_stale_uuid).exists());
        assert!(fixture.local_index_dir(referenced_uuid).exists());
        assert!(fixture.local_index_dir(in_progress_uuid).exists());
        assert!(in_progress_empty_dir.exists());
    }

    #[rstest]
    #[case::default_policy(false, true)]
    #[case::delete_unverified(true, false)]
    #[tokio::test]
    async fn cleanup_applies_unverified_policy_to_fresh_empty_index_directory(
        #[case] delete_unverified: bool,
        #[case] should_preserve: bool,
    ) {
        let real_now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap();
        MockClock::set_system_time(real_now);

        let fixture = MockDatasetFixture::try_new().unwrap();
        fixture.create_some_data().await.unwrap();
        let in_progress_dir = fixture.local_index_dir(Uuid::new_v4());
        std::fs::create_dir_all(&in_progress_dir).unwrap();

        fixture
            .run_cleanup_with_override(
                utc_now() - TimeDelta::try_days(7).unwrap(),
                Some(delete_unverified),
                None,
            )
            .await
            .unwrap();

        assert_eq!(in_progress_dir.exists(), should_preserve);
    }

    #[cfg(unix)]
    #[rstest]
    #[case::indices("_indices")]
    #[case::sidecars("data")]
    #[tokio::test]
    async fn cleanup_does_not_remove_empty_directory_through_symlink(#[case] subtree: &str) {
        let fixture = MockDatasetFixture::try_new().unwrap();
        fixture.create_some_data().await.unwrap();

        let outside = tempfile::tempdir().unwrap();
        let outside_empty_dir = outside.path().join("must_remain");
        std::fs::create_dir_all(&outside_empty_dir).unwrap();

        let link_path = std::path::Path::new(fixture.tmpdir.as_str())
            .join("my_db")
            .join(subtree)
            .join(Uuid::new_v4().to_string());
        std::fs::create_dir_all(link_path.parent().unwrap()).unwrap();
        std::os::unix::fs::symlink(outside.path(), &link_path).unwrap();

        fixture
            .run_cleanup_with_override(utc_now(), Some(true), None)
            .await
            .unwrap();

        assert!(outside_empty_dir.exists());
        assert!(link_path.is_symlink());
    }

    #[tokio::test]
    async fn cleanup_old_replaced_segment_keeps_still_referenced_segments() {
        // Real segments: a commit reads the index files of the vector segments
        // that share a name.
        async fn build_segment(dataset: &mut Dataset, name: &str, fragment: u32) -> IndexMetadata {
            dataset
                .create_index_builder(
                    &["indexable"],
                    IndexType::Vector,
                    &VectorIndexParams::ivf_flat(1, MetricType::L2),
                )
                .name(name.to_string())
                .fragments(vec![fragment])
                .execute_uncommitted()
                .await
                .unwrap()
        }

        let fixture = MockDatasetFixture::try_new().unwrap();
        fixture.create_some_data().await.unwrap();
        fixture.append_some_data().await.unwrap();
        fixture.append_some_data().await.unwrap();

        let mut dataset = fixture.open().await.unwrap();
        let fragments = dataset
            .get_fragments()
            .iter()
            .map(|fragment| fragment.id() as u32)
            .collect::<Vec<_>>();

        let index_a = build_segment(&mut dataset, "some_index", fragments[0]).await;
        let index_b = build_segment(&mut dataset, "some_index", fragments[1]).await;
        let seg_a = index_a.uuid;
        let seg_b = index_b.uuid;
        let initial_tx = Transaction::new(
            dataset.manifest.version,
            Operation::CreateIndex {
                new_indices: vec![index_a.clone(), index_b.clone()],
                removed_indices: vec![],
            },
            None,
        );
        dataset
            .apply_commit(initial_tx, &Default::default(), &Default::default())
            .await
            .unwrap();

        MockClock::set_system_time(TimeDelta::try_days(10).unwrap().to_std().unwrap());

        // A build may not take the name of an existing index.
        let mut index_c = build_segment(&mut dataset, "worker_idx", fragments[2]).await;
        index_c.name = "some_index".to_string();
        let seg_c = index_c.uuid;
        let replace_tx = Transaction::new(
            dataset.manifest.version,
            Operation::CreateIndex {
                new_indices: vec![index_c.clone()],
                removed_indices: vec![index_a.clone()],
            },
            None,
        );
        dataset
            .apply_commit(replace_tx, &Default::default(), &Default::default())
            .await
            .unwrap();

        // Cleanup counts every object under the retired segment, including its
        // staged coverage receipt, which is outside the manifest's file list.
        let retired_files = dataset
            .table_state
            .object_store
            .list(Some(dataset.indices_dir().join(seg_a.to_string())))
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        let removed = fixture
            .run_cleanup(utc_now() - TimeDelta::try_days(7).unwrap())
            .await
            .unwrap();

        assert_eq!(removed.index_files_removed, retired_files.len() as u64);
        assert!(!fixture.local_index_dir(seg_a).exists());
        assert!(
            !dataset
                .table_state
                .object_store
                .as_ref()
                .exists(
                    &dataset
                        .indices_dir()
                        .clone()
                        .join(seg_a.to_string())
                        .join("index.idx")
                )
                .await
                .unwrap()
        );
        assert!(
            dataset
                .table_state
                .object_store
                .as_ref()
                .exists(
                    &dataset
                        .indices_dir()
                        .clone()
                        .join(seg_b.to_string())
                        .join("index.idx")
                )
                .await
                .unwrap()
        );
        assert!(
            dataset
                .table_state
                .object_store
                .as_ref()
                .exists(
                    &dataset
                        .indices_dir()
                        .clone()
                        .join(seg_c.to_string())
                        .join("index.idx")
                )
                .await
                .unwrap()
        );
    }

    #[tokio::test]
    async fn cleanup_recent_replaced_index_with_short_retention() {
        let fixture = MockDatasetFixture::try_new().unwrap();
        fixture.create_some_data().await.unwrap();
        fixture.append_some_data().await.unwrap();

        let mut dataset = fixture.open().await.unwrap();
        let field_id = dataset.schema().field("indexable").unwrap().id;
        let old_uuid = Uuid::new_v4();
        let current_uuid = Uuid::new_v4();

        let old_index = dummy_index_metadata(&dataset, field_id, old_uuid, [0_u32, 1]);
        dataset
            .apply_commit(
                Transaction::new(
                    dataset.manifest.version,
                    Operation::CreateIndex {
                        new_indices: vec![old_index.clone()],
                        removed_indices: vec![],
                    },
                    None,
                ),
                &Default::default(),
                &Default::default(),
            )
            .await
            .unwrap();

        MockClock::set_system_time(TimeDelta::try_minutes(1).unwrap().to_std().unwrap());
        let current_index = dummy_index_metadata(&dataset, field_id, current_uuid, [0_u32, 1]);
        dataset
            .apply_commit(
                Transaction::new(
                    dataset.manifest.version,
                    Operation::CreateIndex {
                        new_indices: vec![current_index],
                        removed_indices: vec![old_index],
                    },
                    None,
                ),
                &Default::default(),
                &Default::default(),
            )
            .await
            .unwrap();

        // Model index artifacts whose storage timestamp is newer than the retained
        // manifest. UUID verification must not be hidden by the manifest cutoff.
        MockClock::set_system_time(TimeDelta::try_minutes(2).unwrap().to_std().unwrap());
        write_dummy_index_artifact(&dataset, old_uuid)
            .await
            .unwrap();
        write_dummy_index_artifact(&dataset, current_uuid)
            .await
            .unwrap();

        let short_retention = TimeDelta::try_seconds(30).unwrap();
        let removed = fixture
            .run_cleanup(utc_now() - short_retention)
            .await
            .unwrap();
        assert_eq!(removed.old_versions, 3);
        assert_eq!(removed.index_files_removed, 2);

        let old_index_file = dataset
            .indices_dir()
            .join(old_uuid.to_string())
            .join("index.idx");
        let current_index_file = dataset
            .indices_dir()
            .join(current_uuid.to_string())
            .join("index.idx");
        assert!(
            !dataset
                .table_state
                .object_store
                .as_ref()
                .exists(&old_index_file)
                .await
                .unwrap()
        );
        assert!(
            dataset
                .table_state
                .object_store
                .as_ref()
                .exists(&current_index_file)
                .await
                .unwrap()
        );
    }

    #[tokio::test]
    async fn cleanup_old_uncommitted_index_artifacts() {
        let fixture = MockDatasetFixture::try_new().unwrap();
        fixture.create_some_data().await.unwrap();

        let dataset = fixture.open().await.unwrap();
        let staging_uuid = Uuid::new_v4();
        let shard_uuid = Uuid::new_v4();
        let built_segment_uuid = Uuid::new_v4();

        write_dummy_staging_partial(&dataset, staging_uuid, shard_uuid)
            .await
            .unwrap();
        write_dummy_index_artifact(&dataset, built_segment_uuid)
            .await
            .unwrap();

        MockClock::set_system_time(TimeDelta::try_days(10).unwrap().to_std().unwrap());

        let removed = fixture
            .run_cleanup(utc_now() - TimeDelta::try_days(7).unwrap())
            .await
            .unwrap();

        assert_eq!(removed.old_versions, 0);
        assert_eq!(removed.index_files_removed, 4);
        assert!(!fixture.local_index_dir(staging_uuid).exists());
        assert!(!fixture.local_index_dir(built_segment_uuid).exists());
        assert!(
            !dataset
                .table_state
                .object_store
                .as_ref()
                .exists(
                    &dataset
                        .indices_dir()
                        .clone()
                        .join(staging_uuid.to_string())
                        .join(format!("partial_{}", shard_uuid))
                        .join("index.idx"),
                )
                .await
                .unwrap()
        );
        assert!(
            !dataset
                .table_state
                .object_store
                .as_ref()
                .exists(
                    &dataset
                        .indices_dir()
                        .clone()
                        .join(built_segment_uuid.to_string())
                        .join("index.idx"),
                )
                .await
                .unwrap()
        );
    }

    #[tokio::test]
    async fn cleanup_rejects_a_detached_checkout() {
        let fixture = MockDatasetFixture::try_new().unwrap();
        fixture.create_some_data().await.unwrap();
        fixture.append_some_data().await.unwrap();
        let dataset = Arc::new(*fixture.open().await.unwrap());
        let delete = DeleteBuilder::new(dataset.clone(), "true")
            .execute_uncommitted()
            .await
            .unwrap();
        let detached = CommitBuilder::new(dataset.clone())
            .with_detached(true)
            .execute(delete.transaction)
            .await
            .unwrap();
        assert!(is_detached_version(detached.version_id()));
        let before = fixture.count_files().await.unwrap();

        // Every attached version is older than the policy's cutoff.
        let policy = CleanupPolicyBuilder::default()
            .before_timestamp(utc_now() + TimeDelta::days(1))
            .build();
        let operation = detached.cleanup(policy.clone());
        for error in [
            operation.explain().await.unwrap_err(),
            operation.execute().await.unwrap_err(),
            detached
                .cleanup_with_policy(policy.clone())
                .await
                .unwrap_err(),
            detached
                .cleanup_old_versions(TimeDelta::zero(), None, None)
                .await
                .unwrap_err(),
        ] {
            assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
            assert_contains!(error.to_string(), "detached version");
        }

        let after = fixture.count_files().await.unwrap();
        assert_eq!(after.num_manifest_files, before.num_manifest_files);
        assert_eq!(after.num_bytes, before.num_bytes);
        assert_eq!(
            fixture.open().await.unwrap().version_id(),
            dataset.version_id()
        );
    }

    #[rstest]
    #[case::aged(false, 10)]
    #[case::delete_unverified(true, 1)]
    #[tokio::test]
    async fn cleanup_failed_commit_data_file(
        #[case] delete_unverified: bool,
        #[case] cleanup_day: i64,
    ) {
        // We should clean up data files that are written but the commit failed
        // for whatever reason

        MockClock::set_system_time(std::time::Duration::from_secs(0));
        let mut fixture = MockDatasetFixture::try_new().unwrap();
        fixture.create_some_data().await.unwrap();

        let expected = fixture
            .open()
            .await
            .unwrap()
            .scan()
            .try_into_batch()
            .await
            .unwrap();
        // The failed write is newer than every manifest, so a retained-manifest
        // listing cutoff must not hide it from the age and policy checks.
        MockClock::set_system_time(TimeDelta::try_days(1).unwrap().to_std().unwrap());
        fixture.block_commits();
        assert!(fixture.append_some_data().await.is_err());
        MockClock::set_system_time(TimeDelta::try_days(cleanup_day).unwrap().to_std().unwrap());

        let before_count = fixture.count_files().await.unwrap();
        assert_eq!(before_count.num_data_files, 2);
        assert_eq!(before_count.num_manifest_files, 1);
        // An absent manifest at write verification leaves its transaction for GC.
        assert_eq!(before_count.num_tx_files, 2);

        let removed = fixture
            .run_cleanup_with_override(
                utc_now() - TimeDelta::try_days(7).unwrap(),
                Some(delete_unverified),
                None,
            )
            .await
            .unwrap();

        let after_count = fixture.count_files().await.unwrap();
        assert_eq!(removed.old_versions, 0);
        assert_eq!(removed.data_files_removed, 1);
        assert_eq!(removed.transaction_files_removed, 1);
        assert_eq!(
            removed.bytes_removed,
            before_count.num_bytes - after_count.num_bytes
        );

        assert_eq!(after_count.num_data_files, 1);
        assert_eq!(after_count.num_manifest_files, 1);
        assert_eq!(after_count.num_tx_files, 1);
        let surviving = fixture.open().await.unwrap();
        assert_eq!(surviving.scan().try_into_batch().await.unwrap(), expected);
        let live_transaction = surviving
            .table_state
            .base
            .clone()
            .join(TRANSACTIONS_DIR)
            .join(surviving.manifest.transaction_file.as_deref().unwrap());
        assert!(
            surviving
                .table_state
                .object_store
                .exists(&live_transaction)
                .await
                .unwrap()
        );
    }

    #[tokio::test]
    async fn can_recover_delete_failure() {
        // We want to make sure that an I/O error during the cleanup process doesn't
        // prevent us from running cleanup again later.
        let mut fixture = MockDatasetFixture::try_new().unwrap();
        fixture.create_some_data().await.unwrap();
        MockClock::set_system_time(TimeDelta::try_days(10).unwrap().to_std().unwrap());
        fixture.overwrite_some_data().await.unwrap();

        // The delete operation should delete the first version and its
        // data file.  However, we will block the manifest file from getting
        // cleaned up by simulating an I/O error.
        fixture.block_delete_manifest();

        let before_count = fixture.count_files().await.unwrap();
        assert_eq!(before_count.num_data_files, 2);
        assert_eq!(before_count.num_manifest_files, 2);

        // A file that cannot be deleted is counted and skipped, not fatal: one
        // transient failure must not discard a sweep over millions of objects.
        let interrupted = fixture
            .run_cleanup(utc_now() - TimeDelta::try_days(7).unwrap())
            .await
            .unwrap();
        assert_eq!(interrupted.failed_deletes, 1);
        assert_eq!(
            interrupted.old_versions, 0,
            "a manifest that failed to delete is not a removed version"
        );

        // Every candidate is attempted, so the data file goes even though the
        // manifest delete fails. This no longer depends on buffering order.
        let mid_count = fixture.count_files().await.unwrap();
        assert_eq!(mid_count.num_data_files, 1);
        assert_eq!(mid_count.num_manifest_files, 2);

        fixture.unblock_delete_manifest();

        let removed = fixture
            .run_cleanup(utc_now() - TimeDelta::try_days(7).unwrap())
            .await
            .unwrap();

        let after_count = fixture.count_files().await.unwrap();
        assert_eq!(removed.old_versions, 1);
        assert_eq!(
            removed.bytes_removed,
            mid_count.num_bytes - after_count.num_bytes
        );

        assert_eq!(after_count.num_data_files, 1);
        assert_eq!(after_count.num_manifest_files, 1);
    }

    #[rstest]
    #[case::missing(true, 0)]
    #[case::permission_denied(false, 2)]
    #[tokio::test]
    async fn cleanup_handles_wrapped_delete_errors(
        #[case] is_missing: bool,
        #[case] expected_failed_deletes: u64,
    ) {
        let fixture = MockDatasetFixture::try_new().unwrap();
        let data = || {
            lance_datagen::gen_batch()
                .col(
                    "id",
                    lance_datagen::array::step::<arrow_array::types::Int32Type>(),
                )
                .into_reader_rows(2.into(), 1.into())
        };
        fixture.create_with_data(data()).await.unwrap();
        fixture.append_data(data()).await.unwrap();
        fixture.overwrite_data(data()).await.unwrap();

        fixture.mock_store.policy.lock().unwrap().set_before_policy(
            "concurrent_data_delete",
            Arc::new(move |method, path| {
                if method == "delete" && path.extension() == Some("lance") {
                    if is_missing {
                        // Simulate another cleanup removing the file after listing.
                        std::fs::remove_file(lance_io::local::to_local_path(path))?;
                        return Err(Error::not_found(path.to_string()));
                    }
                    return Err(Error::from(std::io::Error::new(
                        std::io::ErrorKind::PermissionDenied,
                        "cleanup delete denied",
                    )));
                }
                Ok(())
            }),
        );

        let dataset = fixture.load().await.unwrap();
        let logs = tempfile::NamedTempFile::new().unwrap();
        let subscriber = tracing_subscriber::fmt()
            .with_ansi(false)
            .without_time()
            .with_max_level(tracing::Level::WARN)
            .with_writer(logs.reopen().unwrap())
            .finish();
        let _guard = tracing::subscriber::set_default(subscriber);
        let stats = dataset
            .cleanup(
                CleanupPolicyBuilder::default()
                    .versions(vec![1, 2])
                    .unwrap()
                    .build(),
            )
            .with_delete_concurrency(2)
            .unwrap()
            .execute()
            .await
            .unwrap();
        assert_eq!(stats.old_versions, 2);
        assert_eq!(stats.failed_deletes, expected_failed_deletes);
        assert_eq!(stats.data_files_removed, if is_missing { 2 } else { 0 });
        assert_eq!(
            fixture.count_files().await.unwrap().num_data_files,
            if is_missing { 1 } else { 3 }
        );
        assert_eq!(fixture.count_rows().await.unwrap(), 2);
        let output = std::fs::read_to_string(logs.path()).unwrap();
        assert_eq!(
            output
                .matches("failed to delete file; continuing and counting it")
                .count(),
            usize::from(!is_missing),
            "missing files must be silent; other failures warn once per sweep: {output}"
        );
    }

    /// A coalesced bulk delete must report what it did: removed keys count as
    /// removed, a key another writer removed still counts, and a rejected or
    /// unreported key is a failure that a later sweep retries.
    #[tokio::test]
    async fn bulk_cleanup_counts_mixed_outcomes() {
        let observations = Arc::new(BulkDeleteObservations::new());
        let uri = format!("memory://{}", Uuid::new_v4());
        let dataset = Dataset::write(
            lance_datagen::gen_batch()
                .col(
                    "id",
                    lance_datagen::array::step::<arrow_array::types::Int32Type>(),
                )
                .into_reader_rows(2.into(), 2.into()),
            uri.as_str(),
            Some(WriteParams {
                store_params: Some(ObjectStoreParams {
                    object_store_wrapper: Some(Arc::new(BulkDeleteStoreWrapper {
                        observations: Arc::clone(&observations),
                        latency: Duration::ZERO,
                    })),
                    ..Default::default()
                }),
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        // Every class is an unreferenced data file, and together they cross the bulk
        // threshold, so one request carries the whole batch.
        let data_dir = dataset.data_dir();
        let mut removed_paths = Vec::new();
        let mut unreported = Vec::new();
        let mut rejected = Vec::new();
        for (class, count) in [("ok", 110), ("gone", 5), ("rejected", 5), ("omitted", 5)] {
            for index in 0..count {
                let path = data_dir
                    .clone()
                    .join(format!("orphan-{class}-{index:03}.lance"));
                dataset
                    .table_state
                    .object_store
                    .put(&path, &[0u8; 64])
                    .await
                    .unwrap();
                match class {
                    "rejected" => rejected.push(path),
                    "omitted" => unreported.push(path),
                    _ => removed_paths.push(path),
                }
            }
        }
        let policy = || {
            CleanupPolicyBuilder::default()
                .before_timestamp(utc_now() + TimeDelta::try_days(1).unwrap())
                .delete_unverified(true)
                .build()
        };

        let removed = dataset
            .cleanup(policy())
            .with_delete_concurrency(2)
            .unwrap()
            .execute()
            .await
            .unwrap();

        assert_eq!(removed.data_files_removed, removed_paths.len() as u64);
        assert_eq!(removed.bytes_removed, 64 * removed_paths.len() as u64);
        // A rejected key and a key the response never mentioned are both failures:
        // an unknown outcome is not evidence of removal.
        assert_eq!(
            removed.failed_deletes,
            (rejected.len() + unreported.len()) as u64
        );
        assert_eq!(observations.batch_sizes(), vec![125]);
        for path in removed_paths.iter().chain(&unreported) {
            assert!(
                !dataset.table_state.object_store.exists(path).await.unwrap(),
                "{path} survived"
            );
        }
        for path in &rejected {
            assert!(
                dataset.table_state.object_store.exists(path).await.unwrap(),
                "{path} was rejected but is gone"
            );
        }

        // A retry with the rejections cleared finishes the sweep, so counting them as
        // failures left the files discoverable.
        observations.inject_outcomes.store(false, Ordering::SeqCst);
        let retried = dataset
            .cleanup(policy())
            .with_delete_concurrency(2)
            .unwrap()
            .execute()
            .await
            .unwrap();
        // Only the rejected keys remain to delete; the unreported ones are already
        // gone, so the retry converges instead of double counting them.
        assert_eq!(retried.data_files_removed, rejected.len() as u64);
        assert_eq!(retried.failed_deletes, 0);
        assert_eq!(retried.bytes_removed, 64 * rejected.len() as u64);

        // A request that fails as a whole reports no per-path outcome. Every path it
        // carried is unresolved, so all of them are failures, not just the one error.
        observations
            .fail_whole_request
            .store(true, Ordering::SeqCst);
        let unreachable_paths = (0..120)
            .map(|index| {
                data_dir
                    .clone()
                    .join(format!("orphan-unreachable-{index:03}.lance"))
            })
            .collect::<Vec<_>>();
        for path in &unreachable_paths {
            dataset
                .table_state
                .object_store
                .put(path, &[0u8; 64])
                .await
                .unwrap();
        }
        let unreachable = dataset
            .cleanup(policy())
            .with_delete_concurrency(2)
            .unwrap()
            .execute()
            .await
            .unwrap();
        assert_eq!(unreachable.data_files_removed, 0);
        assert_eq!(unreachable.bytes_removed, 0);
        assert_eq!(unreachable.failed_deletes, 120);
        for path in &unreachable_paths {
            assert!(
                dataset.table_state.object_store.exists(path).await.unwrap(),
                "{path} was counted as failed but is gone"
            );
        }

        observations
            .fail_whole_request
            .store(false, Ordering::SeqCst);
        let recovered = dataset
            .cleanup(policy())
            .with_delete_concurrency(2)
            .unwrap()
            .execute()
            .await
            .unwrap();
        assert_eq!(recovered.data_files_removed, 120);
        assert_eq!(recovered.failed_deletes, 0);
    }

    #[tokio::test]
    async fn cleanup_rejects_retain_zero_versions() {
        let fixture = MockDatasetFixture::try_new().unwrap();
        fixture.create_some_data().await.unwrap();

        let error = CleanupPolicyBuilder::default()
            .retain_n_versions(&fixture.open().await.unwrap(), 0)
            .await
            .err()
            .expect("retaining zero versions should return an error");

        assert!(matches!(&error, Error::InvalidInput { .. }));
        assert!(
            error
                .to_string()
                .contains("retain_versions must be greater than 0, got 0"),
            "unexpected error: {error}"
        );
    }

    #[tokio::test]
    async fn retain_n_versions_does_not_read_manifests() {
        let fixture = MockDatasetFixture::try_new().unwrap();
        fixture.create_some_data().await.unwrap();
        fixture.overwrite_some_data().await.unwrap();
        fixture.overwrite_some_data().await.unwrap();
        let dataset = fixture.open().await.unwrap();

        let _ = dataset
            .table_state
            .object_store
            .as_ref()
            .io_stats_incremental();
        let policy = CleanupPolicyBuilder::default()
            .retain_n_versions(&dataset, 2)
            .await
            .unwrap()
            .build();
        let io_stats = dataset
            .table_state
            .object_store
            .as_ref()
            .io_stats_incremental();

        assert_eq!(policy.before_version, Some(2));
        assert_eq!(io_stats.read_bytes, 0);
    }

    #[rstest]
    #[case::deleted_branch(Some("b"))]
    #[case::deleted_dataset(None)]
    #[tokio::test]
    async fn retain_n_versions_rejects_deleted_dataset(#[case] branch: Option<&str>) {
        let tmpdir = TempStrDir::default();
        let mut dataset = Dataset::write(
            lance_datagen::gen_batch()
                .col(
                    "x",
                    lance_datagen::array::step::<arrow_array::types::Int32Type>(),
                )
                .into_reader_rows(2.into(), 1.into()),
            tmpdir.as_str(),
            Some(WriteParams {
                max_rows_per_file: 1,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        assert_eq!(dataset.get_fragments().len(), 2);
        let deleted = if let Some(branch) = branch {
            let deleted = dataset
                .create_branch(branch, (None, None), None)
                .await
                .unwrap();
            dataset.delete_branch(branch).await.unwrap();
            deleted
        } else {
            dataset
                .table_state
                .object_store
                .remove_dir_all(dataset.table_state.base.clone())
                .await
                .unwrap();
            dataset
        };
        assert!(deleted.version_refs().await.unwrap().is_empty());

        let error = CleanupPolicyBuilder::default()
            .retain_n_versions(&deleted, 1)
            .await
            .err()
            .expect("retaining versions of a deleted dataset should return an error");
        if let Some(branch) = branch {
            assert!(matches!(&error, Error::RefNotFound { .. }), "{error}");
            assert_contains!(error.to_string(), format!("branch {branch} does not exist"));
        } else {
            assert!(matches!(&error, Error::NotFound { .. }), "{error}");
            assert_contains!(error.to_string(), deleted.uri());
        }
    }

    #[tokio::test]
    async fn cleanup_and_retain_3_recent_versions() {
        let fixture = MockDatasetFixture::try_new().unwrap();
        fixture.create_some_data().await.unwrap();
        let mut time = 10i64;
        for _ in 0..4 {
            MockClock::set_system_time(TimeDelta::try_seconds(time).unwrap().to_std().unwrap());
            time += 10i64;
            fixture.overwrite_some_data().await.unwrap();
        }

        let before_count = fixture.count_files().await.unwrap();
        assert_eq!(before_count.num_data_files, 5);
        assert_eq!(before_count.num_manifest_files, 5);

        // Retain 3 recent versions
        let policy = CleanupPolicyBuilder::default()
            .retain_n_versions(&fixture.open().await.unwrap(), 3)
            .await
            .unwrap()
            .build();
        let removed = fixture.run_cleanup_with_policy(policy).await.unwrap();

        let after_count = fixture.count_files().await.unwrap();
        assert_eq!(removed.old_versions, 2);
        assert_eq!(
            removed.bytes_removed,
            before_count.num_bytes - after_count.num_bytes
        );

        assert_eq!(after_count.num_data_files, 3);
        assert_eq!(after_count.num_manifest_files, 3);
        assert_eq!(
            fixture
                .open()
                .await
                .unwrap()
                .version_refs()
                .await
                .unwrap()
                .iter()
                .map(|version| version.version)
                .collect::<Vec<_>>(),
            vec![3, 4, 5]
        );
    }

    #[tokio::test]
    async fn cleanup_specific_versions_only() {
        let fixture = MockDatasetFixture::try_new().unwrap();
        fixture.create_some_data().await.unwrap();
        fixture.overwrite_some_data().await.unwrap();
        fixture.overwrite_some_data().await.unwrap();

        let before_count = fixture.count_files().await.unwrap();
        assert_eq!(before_count.num_manifest_files, 3);

        let policy = CleanupPolicyBuilder::default()
            .versions(vec![2])
            .unwrap()
            .build();
        let removed = fixture.run_cleanup_with_policy(policy).await.unwrap();

        assert_eq!(removed.old_versions, 1);

        let versions = fixture
            .open()
            .await
            .unwrap()
            .version_refs()
            .await
            .unwrap()
            .iter()
            .map(|version| version.version)
            .collect::<Vec<_>>();
        assert_eq!(versions, vec![1, 3]);
    }

    #[tokio::test]
    async fn cleanup_before_ts_and_retain_n_recent_versions() {
        let fixture = MockDatasetFixture::try_new().unwrap();
        fixture.create_some_data().await.unwrap();
        for time in (1i64..).take(4) {
            MockClock::set_system_time(TimeDelta::try_days(time).unwrap().to_std().unwrap());
            fixture.overwrite_some_data().await.unwrap();
        }

        let before_count = fixture.count_files().await.unwrap();
        assert_eq!(before_count.num_data_files, 5);
        assert_eq!(before_count.num_manifest_files, 5);

        // Retain 3 recent versions before timestamp now - 6days
        let policy = CleanupPolicyBuilder::default()
            .before_timestamp(utc_now() - TimeDelta::try_days(6).unwrap())
            .retain_n_versions(&fixture.open().await.unwrap(), 3)
            .await
            .unwrap()
            .build();
        let removed = fixture.run_cleanup_with_policy(policy).await.unwrap();
        assert_eq!(removed.old_versions, 0);

        // Retain 10 recent versions before timestamp now
        let policy = CleanupPolicyBuilder::default()
            .before_timestamp(utc_now())
            .retain_n_versions(&fixture.open().await.unwrap(), 10)
            .await
            .unwrap()
            .build();
        let removed = fixture.run_cleanup_with_policy(policy).await.unwrap();
        assert_eq!(removed.old_versions, 0);

        // Retain 3 recent versions before timestamp now - 1days
        let policy = CleanupPolicyBuilder::default()
            .before_timestamp(utc_now() - TimeDelta::try_days(2).unwrap())
            .retain_n_versions(&fixture.open().await.unwrap(), 3)
            .await
            .unwrap()
            .build();
        let removed = fixture.run_cleanup_with_policy(policy).await.unwrap();

        let after_count = fixture.count_files().await.unwrap();
        assert_eq!(removed.old_versions, 2);
        assert_eq!(
            removed.bytes_removed,
            before_count.num_bytes - after_count.num_bytes
        );
        assert_eq!(after_count.num_data_files, 3);
        assert_eq!(after_count.num_manifest_files, 3);
    }

    #[tokio::test]
    async fn cleanup_preserves_unmanaged_dirs_and_files() {
        // Ensure cleanup does not delete unmanaged directories/files under the dataset root
        // Uses MockDatasetFixture and run_cleanup_with_override to match other tests' style
        let fixture = MockDatasetFixture::try_new().unwrap();
        fixture.create_some_data().await.unwrap();

        let registry = Arc::new(ObjectStoreRegistry::default());
        let (os, base) =
            ObjectStore::from_uri_and_params(registry, &fixture.dataset_path, &fixture.os_params())
                .await
                .unwrap();

        // Create unmanaged directories/files under dataset root
        let img = base.clone().join("images").join("clip.mp4");
        let misc = base.clone().join("misc").join("notes.txt");
        let branch_file = base.clone().join("tree").join("branchA").join("data.bin");
        os.put(&img, b"video").await.unwrap();
        os.put(&misc, b"notes").await.unwrap();
        os.put(&branch_file, b"branch").await.unwrap();

        // Create a temporary manifest file that should be cleaned
        let tmp_manifest = base.clone().join("_versions").join(".tmp").join("orphan");
        os.put(&tmp_manifest, b"tmp").await.unwrap();
        // Delete the _transactions directory so that we can test that if not_found err will be swallowed
        os.remove_dir_all(base.clone().join(TRANSACTIONS_DIR))
            .await
            .unwrap();

        fixture
            .run_cleanup_with_override(utc_now(), Some(true), Some(false))
            .await
            .unwrap();

        // Temp manifest file is managed by Lance and should be removed
        assert!(!os.exists(&tmp_manifest).await.unwrap());
        // Unrelated files must remain
        assert!(os.exists(&img).await.unwrap());
        assert!(os.exists(&misc).await.unwrap());
        assert!(os.exists(&branch_file).await.unwrap());
    }

    #[rstest]
    #[case::plain(false)]
    #[case::wrapped(true)]
    #[tokio::test]
    async fn expired_manifest_size_tolerates_a_vanished_manifest(#[case] is_wrapped: bool) {
        let wrapper = Arc::new(MockObjectStore::new());
        let (store, _) = ObjectStore::from_uri_and_params(
            Arc::new(ObjectStoreRegistry::default()),
            "memory://",
            &ObjectStoreParams {
                object_store_wrapper: Some(wrapper.clone()),
                ..Default::default()
            },
        )
        .await
        .unwrap();
        let path = Path::from("_versions/1.manifest");
        if is_wrapped {
            wrapper.policy.lock().unwrap().set_before_policy(
                "missing_manifest",
                Arc::new(|_, path| Err(Error::not_found(path.to_string()))),
            );
        }

        // A size the listing already reported costs no request at all.
        assert_eq!(
            expired_manifest_size(&store, &path, Some(42))
                .await
                .unwrap(),
            42
        );

        // Unknown size and the object is gone: zero, not an error. A concurrent cleanup
        // can remove a manifest between listing and here, and propagating NotFound would
        // abandon the whole sweep over one file already in the state we wanted.
        assert_eq!(expired_manifest_size(&store, &path, None).await.unwrap(), 0);

        // A present object still reports its real size through the fallback.
        wrapper
            .policy
            .lock()
            .unwrap()
            .clear_before_policy("missing_manifest");
        store.put(&path, b"1234".as_slice()).await.unwrap();
        assert_eq!(expired_manifest_size(&store, &path, None).await.unwrap(), 4);
    }

    /// Record the version of every manifest read, so a test can assert *which* manifests
    /// were opened rather than how many times.
    fn record_manifest_reads(fixture: &MockDatasetFixture) -> Arc<Mutex<HashSet<u64>>> {
        let seen = Arc::new(Mutex::new(HashSet::new()));
        let recorder = seen.clone();
        let mut policy = fixture.mock_store.policy.lock().unwrap();
        policy.set_before_policy(
            "record_manifest_reads",
            Arc::new(move |op, path| {
                if op == "get_opts"
                    && let Some(name) = path.filename()
                    && let Some(version) = ManifestNamingScheme::detect_scheme(name)
                        .and_then(|scheme| scheme.parse_version(name))
                {
                    recorder.lock().unwrap().insert(version);
                }
                Ok(())
            }),
        );
        seen
    }

    /// Build a dataset of `versions` versions and return the fixture.
    async fn fixture_with_versions(versions: usize) -> MockDatasetFixture {
        let fixture = MockDatasetFixture::try_new().unwrap();
        fixture.create_some_data().await.unwrap();
        for _ in 1..versions {
            fixture.overwrite_some_data().await.unwrap();
        }
        fixture
    }

    fn expire_below(version: u64, delete_unverified: bool) -> CleanupPolicy {
        CleanupPolicy {
            before_version: Some(version),
            delete_unverified,
            error_if_tagged_old_versions: false,
            ..Default::default()
        }
    }

    #[tokio::test]
    async fn delete_unverified_never_opens_an_expired_manifest() {
        // Reading an expired manifest only ever built `verified_files`, the evidence that
        // a file came from a version being deleted. `delete_unverified` says that evidence
        // is not required, so the read has nothing left to contribute: path, version, size
        // and store identity all come from the listing.
        //
        // On a table that accumulated versions faster than it cleaned them, those reads
        // are the whole cost, and skipping them is the difference between a cleanup that
        // finishes and one that does not.
        let fixture = fixture_with_versions(6).await;
        let latest = fixture.open().await.unwrap().manifest.version;
        let cutoff = latest - 2;

        let read = record_manifest_reads(&fixture);
        let removed = fixture
            .run_cleanup_with_policy(expire_below(cutoff, true))
            .await
            .unwrap();

        assert_gt!(removed.old_versions, 0, "the run must expire something");
        let read = read.lock().unwrap();
        let opened_expired: Vec<u64> = read.iter().copied().filter(|v| *v < cutoff).collect();
        assert!(
            opened_expired.is_empty(),
            "expired manifests must be classified from the listing, but these were \
             opened: {:?}",
            opened_expired
        );
    }

    #[tokio::test]
    async fn the_verifying_path_does_open_every_expired_manifest() {
        // The counterpart to the test above: without the flag, every expired manifest is
        // opened, which is the cost being avoided. Asserting this keeps the test above
        // honest — otherwise it could pass because nothing was expired at all.
        let fixture = fixture_with_versions(6).await;
        let latest = fixture.open().await.unwrap().manifest.version;
        let cutoff = latest - 2;

        let read = record_manifest_reads(&fixture);
        fixture
            .run_cleanup_with_policy(expire_below(cutoff, false))
            .await
            .unwrap();

        let read = read.lock().unwrap();
        let opened_expired: Vec<u64> = read.iter().copied().filter(|v| *v < cutoff).collect();
        assert!(
            !opened_expired.is_empty(),
            "the verifying path must open expired manifests; if it does not, the \
             comparison with the skipping path proves nothing"
        );
    }

    #[tokio::test]
    async fn delete_unverified_removes_the_same_versions_as_the_verifying_path() {
        // The fast path is an optimisation, not a behaviour change: both must expire the
        // same versions. Separate fixtures, because the mock clock is thread-local and
        // shared within a test.
        let verifying = fixture_with_versions(6).await;
        let reading = verifying
            .run_cleanup_with_policy(expire_below(6, false))
            .await
            .unwrap();

        let skipping_fixture = fixture_with_versions(6).await;
        let skipping = skipping_fixture
            .run_cleanup_with_policy(expire_below(6, true))
            .await
            .unwrap();

        assert_eq!(skipping.old_versions, reading.old_versions);
        assert_eq!(skipping.data_files_removed, reading.data_files_removed);
        assert_eq!(
            skipping.transaction_files_removed,
            reading.transaction_files_removed
        );
        assert_gt!(
            reading.old_versions,
            0,
            "the comparison must not be vacuous"
        );
    }

    #[tokio::test]
    async fn delete_unverified_still_reads_a_tagged_manifest() {
        // The fast path must never skip a manifest it cannot prove expired. A tagged
        // version is retained regardless of age and its files are live, so it has to be
        // read even with the flag set.
        let fixture = fixture_with_versions(4).await;
        let dataset = *(fixture.open().await.unwrap());
        dataset.tags().create("keepme", 2).await.unwrap();

        let read = record_manifest_reads(&fixture);
        fixture
            .run_cleanup_with_policy(expire_below(4, true))
            .await
            .unwrap();

        assert!(
            read.lock().unwrap().contains(&2),
            "a tagged version must still be read, since its files are live"
        );
    }

    #[rstest]
    #[case::verifying_precision(false, 100)]
    #[case::skipping_precision(true, 100)]
    #[case::verifying_clock_skew(false, 90)]
    #[case::skipping_clock_skew(true, 90)]
    #[tokio::test]
    async fn timestamp_cleanup_preserves_retained_versions_with_older_store_time(
        #[case] delete_unverified: bool,
        #[case] store_seconds: i64,
        #[values(None, Some(2))] before_version: Option<u64>,
    ) {
        MockClock::set_system_time(Duration::from_millis(100_900));
        let fixture = MockDatasetFixture::try_new().unwrap();
        fixture.create_some_data().await.unwrap();
        let first = fixture.open().await.unwrap();
        let cutoff = DateTime::from_timestamp(100, 500_000_000).unwrap();
        assert!(first.manifest.timestamp() > cutoff);
        MockClock::set_system_time(Duration::from_millis(101_900));
        fixture.overwrite_some_data().await.unwrap();
        fixture
            .mock_store
            .policy
            .lock()
            .unwrap()
            .set_obj_meta_policy(
                "add_recorded_file_time",
                Arc::new(move |_, mut meta| {
                    if meta.location.extension() == Some("manifest") {
                        meta.last_modified = DateTime::from_timestamp(store_seconds, 0).unwrap();
                    }
                    Ok(meta)
                }),
            );
        let removed = fixture
            .run_cleanup_with_policy(CleanupPolicy {
                before_timestamp: Some(cutoff),
                before_version,
                delete_unverified,
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(removed.old_versions, 0);
        assert_eq!(removed.data_files_removed, 0);
        assert_eq!(removed.transaction_files_removed, 0);
        let retained = fixture
            .open()
            .await
            .unwrap()
            .checkout_version(1)
            .await
            .unwrap();
        assert!(retained.count_rows(None).await.unwrap() > 0);
    }

    #[test]
    fn test_calculate_duration() {
        // One permit is one delete request, so the interval is the reciprocal of the
        // configured rate. Scaling by a bulk-delete batch size here would let the
        // limiter issue batch_size times the rate the caller asked for: at 100
        // requests/s an S3 multiplier of 1,000 would give 10us instead of 10ms.
        assert_eq!(calculate_duration(100), Duration::from_millis(10));
        assert_eq!(calculate_duration(1_000), Duration::from_millis(1));
        assert_eq!(calculate_duration(1), Duration::from_secs(1));

        // Edge case: rate too small is clamped to 1.
        assert_eq!(calculate_duration(0), calculate_duration(1));

        // Edge case: a rate finer than 1ns is clamped to 1ns.
        assert_eq!(calculate_duration(2_000_000_000), Duration::from_nanos(1));
    }

    #[rstest]
    #[case::single(None, Some(1), false, None, false)]
    #[case::single_unlimited(None, None, false, None, false)]
    #[case::cascade_missing(Some(1), None, true, None, false)]
    #[case::cascade_different(Some(100), Some(1), true, Some("100"), false)]
    #[case::cascade_unlimited(None, None, true, Some("1"), false)]
    #[case::cascade_invalid(Some(1), None, true, Some("invalid"), false)]
    #[case::cascade_zero(Some(1), None, true, Some("0"), false)]
    #[case::cascade_unlimited_invalid(None, None, true, Some("invalid"), false)]
    #[case::standalone(Some(1), None, false, None, true)]
    #[case::standalone_unlimited(None, None, false, None, true)]
    #[tokio::test(start_paused = true)]
    async fn test_cleanup_with_rate_limit(
        #[case] rate: Option<u64>,
        #[case] operation_rate: Option<u64>,
        #[case] clean_referenced_branches: bool,
        #[case] child_rate: Option<&str>,
        #[case] standalone: bool,
    ) {
        let data = || {
            lance_datagen::gen_batch()
                .col(
                    "id",
                    lance_datagen::array::step::<arrow_array::types::Int32Type>(),
                )
                .into_reader_rows(2.into(), 1.into())
        };
        let concurrency = 2;
        let delete_latency = if clean_referenced_branches && rate.is_none() {
            Duration::from_secs(1)
        } else {
            Duration::ZERO
        };
        let mock_store = Arc::new(MockObjectStore {
            delete_latency,
            ..MockObjectStore::new()
        });
        let mut parent = Dataset::write(
            data(),
            "memory://cleanup",
            Some(WriteParams {
                store_params: Some(ObjectStoreParams {
                    object_store_wrapper: Some(mock_store.clone()),
                    ..Default::default()
                }),
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let mut children = Vec::new();
        // Cover sequential siblings and independently scheduled branch chains.
        let branches: &[&str] = if clean_referenced_branches {
            &["first", "sibling", "second", "disabled"]
        } else {
            &[]
        };
        for &name in branches {
            let mut child = parent
                .create_branch(name, (None, None), None)
                .await
                .unwrap();
            let mut updates = vec![("lance.auto_cleanup.retain_versions", "1")];
            if name != "disabled" {
                updates.push(("lance.auto_cleanup.interval", "1"));
            }
            updates.push(("lance.auto_cleanup.delete_concurrency", "invalid"));
            if let Some(value) = child_rate {
                updates.push(("lance.auto_cleanup.delete_rate_limit", value));
            }
            child.update_config(updates).await.unwrap();
            for _ in 0..2 {
                child = Dataset::write(
                    data(),
                    Arc::new(child),
                    Some(WriteParams {
                        mode: WriteMode::Overwrite,
                        max_rows_per_file: 1,
                        skip_auto_cleanup: true,
                        ..Default::default()
                    }),
                )
                .await
                .unwrap();
            }
            assert!(child.get_fragments().len() > 1);
            let versions = child.versions().await.unwrap().len();
            let expected = child.scan().try_into_batch().await.unwrap();
            children.push((child, versions, expected));
            if name != "first" {
                parent.append(data(), None).await.unwrap();
            }
        }
        // These versions are not branch sources, so the parent also has deletions.
        for _ in 0..2 {
            parent.append(data(), None).await.unwrap();
        }
        let mut policy = CleanupPolicyBuilder::default()
            .clean_referenced_branches(clean_referenced_branches)
            .retain_n_versions(&parent, 1)
            .await
            .unwrap()
            .build();
        policy.delete_rate_limit = rate;
        let requests = Arc::new(Mutex::new(Vec::new()));
        let recorded = requests.clone();
        mock_store.policy.lock().unwrap().set_before_policy(
            "record_deletes",
            Arc::new(move |operation, path| {
                if operation == "delete" {
                    recorded
                        .lock()
                        .unwrap()
                        .push((path.clone(), tokio::time::Instant::now()));
                }
                Ok(())
            }),
        );
        let mut operation = parent
            .cleanup(policy)
            .with_delete_concurrency(concurrency)
            .unwrap();
        if let Some(rate) = operation_rate {
            operation = operation.with_delete_rate_limit(rate).unwrap();
        }
        let start = tokio::time::Instant::now();
        if matches!(child_rate, Some("invalid" | "0")) {
            let child = parent.checkout_version(("first", None)).await.unwrap();
            let error = build_cleanup_policy(&child, child.manifest.as_ref())
                .await
                .unwrap_err();
            assert!(matches!(error, Error::Cleanup { .. }));
            assert_contains!(error.to_string(), "delete_rate_limit");
        }
        let explanation = operation.explain().await.unwrap();
        assert_eq!(start.elapsed(), Duration::ZERO);
        assert!(requests.lock().unwrap().is_empty());
        let stats = if standalone {
            let mut manifest = parent.manifest.as_ref().clone();
            manifest
                .config
                .insert("lance.auto_cleanup.interval".into(), "1".into());
            manifest
                .config
                .insert("lance.auto_cleanup.retain_versions".into(), "1".into());
            if let Some(rate) = rate {
                manifest.config.insert(
                    "lance.auto_cleanup.delete_rate_limit".into(),
                    rate.to_string(),
                );
            }
            cleanup_cascade_branch(&parent, &manifest)
                .await
                .unwrap()
                .unwrap()
        } else {
            operation.execute().await.unwrap()
        };
        assert_eq!(stats, explanation.stats);
        for (child, previous_versions, expected) in children {
            let deleted = requests
                .lock()
                .unwrap()
                .iter()
                .any(|(path, _)| path.prefix_matches(&child.table_state.base));
            let enabled = child
                .manifest
                .config
                .contains_key("lance.auto_cleanup.interval");
            assert_eq!(deleted, enabled);
            assert_eq!(
                child.versions().await.unwrap().len(),
                if enabled { 1 } else { previous_versions }
            );
            assert_eq!(child.scan().try_into_batch().await.unwrap(), expected);
        }
        let requests = requests.lock().unwrap();
        assert!(requests.len() > 2);
        assert!(
            requests
                .iter()
                .any(|(path, _)| path.prefix_matches(&parent.versions_dir()))
        );
        if let Some(rate) = operation_rate.or(rate) {
            let interval = calculate_duration(rate);
            for pair in requests.windows(2) {
                let elapsed = pair[1].1.duration_since(pair[0].1);
                assert!(elapsed >= interval);
                assert!(elapsed < interval + Duration::from_millis(50));
            }
        } else if !delete_latency.is_zero() {
            // The two active lineages must share the window, but still run in parallel.
            assert!(
                start.elapsed() >= delete_latency * requests.len().div_ceil(concurrency) as u32
            );
            assert!(start.elapsed() < delete_latency * requests.len() as u32);
        } else {
            assert_eq!(start.elapsed(), Duration::ZERO);
        }
    }

    use lance_table::io::commit::external_manifest::ExternalManifestStore;
    use lance_table::io::commit::{ManifestLocation, ManifestNamingScheme};

    /// `(path, size, identity)` per version.
    #[derive(Debug, Default)]
    struct IdentifiedStore {
        rows: Mutex<HashMap<u64, (String, u64, String)>>,
        next_identity: std::sync::atomic::AtomicU64,
        /// Whether `list_versions` reports that the store cannot list its records,
        /// so the manifests are listed from the object store.
        is_unlisted: bool,
        /// A version whose first lookup moves its record off the recorded copy, as
        /// finalizing the commit does: the copy is copied to the given canonical
        /// path, the record is repointed and the copy is deleted.
        finalize_on_lookup: Mutex<Option<(u64, Arc<ObjectStore>, Path)>>,
        /// Whether that lookup answers with the record as it was before the move,
        /// as when the version is finalized between the lookup and the read.
        answers_before_finalizing: bool,
    }

    #[lance_derive::async_trait]
    impl ExternalManifestStore for IdentifiedStore {
        async fn get(&self, _base_uri: &str, version: u64) -> Result<String> {
            self.rows
                .lock()
                .unwrap()
                .get(&version)
                .map(|row| row.0.clone())
                .ok_or_else(|| Error::not_found(format!("@{version}")))
        }

        async fn get_manifest_location(
            &self,
            _base_uri: &str,
            version: u64,
        ) -> Result<ManifestLocation> {
            let finalize = {
                let mut finalize = self.finalize_on_lookup.lock().unwrap();
                finalize
                    .as_ref()
                    .is_some_and(|(pending, _, _)| *pending == version)
                    .then(|| finalize.take())
                    .flatten()
            };
            let row = || {
                self.rows
                    .lock()
                    .unwrap()
                    .get(&version)
                    .cloned()
                    .ok_or_else(|| Error::not_found(format!("@{version}")))
            };
            let before = row()?;
            if let Some((_, object_store, canonical)) = finalize {
                let staging = Path::parse(&before.0).unwrap();
                object_store.copy(&staging, &canonical).await?;
                self.rows.lock().unwrap().get_mut(&version).unwrap().0 = canonical.to_string();
                object_store.delete(&staging).await?;
            }
            let row = if self.answers_before_finalizing {
                before
            } else {
                row()?
            };
            Ok(ManifestLocation {
                version,
                path: Path::parse(&row.0).unwrap(),
                size: Some(row.1),
                naming_scheme: ManifestNamingScheme::V2,
                e_tag: None,
                identity: Some(row.2),
                last_modified: None,
            })
        }

        async fn get_latest_version(&self, _base_uri: &str) -> Result<Option<(u64, String)>> {
            Ok(self
                .rows
                .lock()
                .unwrap()
                .iter()
                .filter(|(version, _)| !is_detached_version(**version))
                .max_by_key(|(version, _)| **version)
                .map(|(version, row)| (*version, row.0.clone())))
        }

        async fn get_latest_manifest_location(
            &self,
            base_uri: &str,
        ) -> Result<Option<ManifestLocation>> {
            match self.get_latest_version(base_uri).await? {
                Some((version, _)) => self
                    .get_manifest_location(base_uri, version)
                    .await
                    .map(Some),
                None => Ok(None),
            }
        }

        async fn put_if_not_exists(
            &self,
            _base_uri: &str,
            version: u64,
            path: &str,
            size: u64,
            _e_tag: Option<String>,
        ) -> Result<()> {
            let identity = format!(
                "identity-{}",
                self.next_identity
                    .fetch_add(1, std::sync::atomic::Ordering::SeqCst)
            );
            let mut rows = self.rows.lock().unwrap();
            if rows.contains_key(&version) {
                return Err(Error::commit_conflict_source(version, "exists".into()));
            }
            rows.insert(version, (path.to_string(), size, identity));
            Ok(())
        }

        async fn put_if_exists(
            &self,
            _base_uri: &str,
            version: u64,
            path: &str,
            size: u64,
            _e_tag: Option<String>,
        ) -> Result<()> {
            let mut rows = self.rows.lock().unwrap();
            let row = rows
                .get_mut(&version)
                .ok_or_else(|| Error::not_found(format!("@{version}")))?;
            row.0 = path.to_string();
            row.1 = size;
            Ok(())
        }

        fn supports_predecessor_condition(&self) -> bool {
            true
        }

        async fn get_identity(&self, _base_uri: &str, version: u64) -> Result<Option<String>> {
            Ok(self
                .rows
                .lock()
                .unwrap()
                .get(&version)
                .map(|row| row.2.clone()))
        }

        async fn list_versions(
            &self,
            base_uri: &str,
            since: Option<u64>,
        ) -> Result<Option<Vec<ManifestLocation>>> {
            if self.is_unlisted {
                return Ok(None);
            }
            let versions: Vec<u64> = self.rows.lock().unwrap().keys().copied().collect();
            let mut locations = Vec::new();
            for version in versions {
                if since.is_none_or(|since| version > since) {
                    locations.push(self.get_manifest_location(base_uri, version).await?);
                }
            }
            Ok(Some(locations))
        }

        async fn forget_version(
            &self,
            _base_uri: &str,
            version: u64,
            identity: &str,
        ) -> Result<()> {
            let mut rows = self.rows.lock().unwrap();
            if rows.get(&version).is_some_and(|row| row.2 == identity) {
                rows.remove(&version);
            }
            Ok(())
        }
    }

    /// Cleanup retires the store record of every manifest it removes, one
    /// whose object was already gone included, so store-backed history
    /// matches what is on disk.
    #[tokio::test]
    async fn test_cleanup_forgets_removed_versions_in_the_external_store() {
        use crate::dataset::{InsertBuilder, WriteDestination};
        use lance_table::io::commit::CommitHandler;
        use lance_table::io::commit::external_manifest::{
            ExternalManifestCommitHandler, ExternalManifestStore,
        };

        let store = Arc::new(IdentifiedStore::default());
        let handler: Arc<dyn CommitHandler> = Arc::new(ExternalManifestCommitHandler {
            external_manifest_store: store.clone(),
        });
        let uri = TempStrDir::default();
        let batch = || arrow_array::record_batch!(("i", Int32, [1, 2, 3])).unwrap();
        let mut dataset = InsertBuilder::new(uri.as_str())
            .with_params(&WriteParams {
                commit_handler: Some(handler.clone()),
                ..Default::default()
            })
            .execute(vec![batch()])
            .await
            .unwrap();
        for _ in 0..2 {
            dataset = InsertBuilder::new(WriteDestination::Dataset(Arc::new(dataset)))
                .with_params(&WriteParams {
                    mode: WriteMode::Append,
                    commit_handler: Some(handler.clone()),
                    ..Default::default()
                })
                .execute(vec![batch()])
                .await
                .unwrap();
        }
        assert_eq!(dataset.count_versions().await.unwrap(), 3);

        // Model an identity-aware store whose final record points at a
        // staging-shaped path. An unrecorded path with the same shape is an
        // orphan.
        let canonical_current_manifest = Path::parse(store.get("", 3).await.unwrap()).unwrap();
        let current_manifest =
            Path::parse(format!("{}-{}", canonical_current_manifest, Uuid::new_v4())).unwrap();
        dataset
            .table_state
            .object_store
            .copy(&canonical_current_manifest, &current_manifest)
            .await
            .unwrap();
        dataset
            .table_state
            .object_store
            .delete(&canonical_current_manifest)
            .await
            .unwrap();
        let current_manifest_size = dataset
            .table_state
            .object_store
            .size(&current_manifest)
            .await
            .unwrap();
        store
            .put_if_exists(
                "",
                3,
                current_manifest.as_ref(),
                current_manifest_size,
                None,
            )
            .await
            .unwrap();
        assert!(
            staging_manifest_version(&remove_prefix(&current_manifest, &dataset.table_state.base))
                .is_some()
        );
        let orphan_manifest = dataset
            .versions_dir()
            .join(format!("999.manifest-{}", Uuid::new_v4()));
        dataset
            .table_state
            .object_store
            .put(&orphan_manifest, b"orphan")
            .await
            .unwrap();

        // Version 1's object is already gone, as after a cleanup that stopped
        // before retiring records.
        let v1 = Path::parse(store.get("", 1).await.unwrap()).unwrap();
        dataset.table_state.object_store.delete(&v1).await.unwrap();

        cleanup_old_versions(
            &dataset,
            CleanupPolicyBuilder::default()
                .before_timestamp(chrono::Utc::now())
                .delete_unverified(true)
                .build(),
        )
        .await
        .unwrap();

        assert!(
            dataset
                .table_state
                .object_store
                .exists(&current_manifest)
                .await
                .unwrap()
        );
        assert!(
            !dataset
                .table_state
                .object_store
                .exists(&orphan_manifest)
                .await
                .unwrap()
        );

        let mut remaining: Vec<u64> = store.rows.lock().unwrap().keys().copied().collect();
        remaining.sort();
        assert_eq!(remaining, vec![3]);
        assert_eq!(dataset.count_versions().await.unwrap(), 1);
        assert_eq!(dataset.versions().await.unwrap().len(), 1);
    }

    /// A manifest whose delete fails keeps its store record. A record outliving its
    /// manifest is retired by the next cleanup; a manifest outliving its record is a
    /// version nothing can find again.
    #[tokio::test]
    async fn test_a_manifest_that_fails_to_delete_keeps_its_record() {
        use crate::dataset::{InsertBuilder, WriteDestination};
        use lance_table::io::commit::CommitHandler;
        use lance_table::io::commit::external_manifest::ExternalManifestCommitHandler;

        let store = Arc::new(IdentifiedStore::default());
        let handler: Arc<dyn CommitHandler> = Arc::new(ExternalManifestCommitHandler {
            external_manifest_store: store.clone(),
        });
        let mock_store = Arc::new(MockObjectStore::new());
        let os_params = ObjectStoreParams {
            object_store_wrapper: Some(mock_store.clone()),
            ..Default::default()
        };
        let uri = TempStrDir::default();
        let batch = || arrow_array::record_batch!(("i", Int32, [1, 2, 3])).unwrap();
        let params = |mode| WriteParams {
            mode,
            commit_handler: Some(handler.clone()),
            store_params: Some(os_params.clone()),
            ..Default::default()
        };
        let mut dataset = InsertBuilder::new(uri.as_str())
            .with_params(&params(WriteMode::Create))
            .execute(vec![batch()])
            .await
            .unwrap();
        for _ in 0..2 {
            dataset = InsertBuilder::new(WriteDestination::Dataset(Arc::new(dataset)))
                .with_params(&params(WriteMode::Append))
                .execute(vec![batch()])
                .await
                .unwrap();
        }
        assert_eq!(dataset.count_versions().await.unwrap(), 3);

        mock_store.policy.lock().unwrap().set_before_policy(
            "block_delete_manifest",
            Arc::new(|op: &str, path: &Path| -> Result<()> {
                if op.contains("delete") && path.extension() == Some("manifest") {
                    Err(Error::internal("Delete manifest blocked".to_string()))
                } else {
                    Ok(())
                }
            }),
        );

        let stats = cleanup_old_versions(
            &dataset,
            CleanupPolicyBuilder::default()
                .before_timestamp(chrono::Utc::now())
                .build(),
        )
        .await
        .expect("a blocked manifest delete must not fail the sweep");

        assert!(
            stats.failed_deletes > 0,
            "the blocked manifests are counted"
        );
        assert_eq!(
            stats.old_versions, 0,
            "a manifest still on disk is not a removed version"
        );
        // Every record survives, because every manifest survives.
        let mut remaining: Vec<u64> = store.rows.lock().unwrap().keys().copied().collect();
        remaining.sort();
        assert_eq!(remaining, vec![1, 2, 3]);
    }

    /// D-rows: `_fri/` row-map garbage collection.
    mod frag_reuse_map_gc {
        use super::*;
        use crate::dataset::index::frag_reuse::cleanup_frag_reuse_index;
        use crate::dataset::write::CommitBuilder;
        use crate::index::frag_reuse_reader::tests as reader_tests;
        use arrow_array::types::Int32Type;
        use chrono::TimeDelta;
        use lance_index::frag_reuse::FRAG_REUSE_INDEX_NAME;
        use lance_index::scalar::ScalarIndexParams;
        use lance_table::format::Fragment;
        use lance_table::format::IndexMetadata;
        use lance_table::format::pb::fragment_reuse_index_details as pb_fri;
        use lance_table::transaction::RewriteGroup;
        use prost::Message;

        impl MockDatasetFixture {
            /// The `_fri/<map_id>/` directories currently on disk.
            async fn list_fri_map_dirs(&self) -> Vec<String> {
                let registry = Arc::new(ObjectStoreRegistry::default());
                let (os, path) = ObjectStore::from_uri_and_params(
                    registry,
                    &self.dataset_path,
                    &self.os_params(),
                )
                .await
                .unwrap();
                let mut ids = std::collections::HashSet::new();
                let mut stream = os.read_dir_all(&path.clone().join("_fri"), None);
                loop {
                    match stream.try_next().await {
                        Ok(Some(meta)) => {
                            let relative = remove_prefix(&meta.location, &path);
                            if let Some(map_id) = relative.parts().nth(1) {
                                ids.insert(map_id.as_ref().to_string());
                            }
                        }
                        Ok(None) => break,
                        Err(Error::NotFound { .. }) => break,
                        Err(e) => panic!("{e}"),
                    }
                }
                let mut ids: Vec<String> = ids.into_iter().collect();
                ids.sort();
                ids
            }
        }

        async fn reserve_fragments(dataset: &mut Dataset, num_fragments: u32) {
            dataset
                .apply_commit(
                    Transaction::new(
                        dataset.manifest.version,
                        Operation::ReserveFragments { num_fragments },
                        None,
                    ),
                    &Default::default(),
                    &Default::default(),
                )
                .await
                .unwrap();
        }

        /// A persisted dataset (mock store, recorded mtimes) with one
        /// committed stable-partition rewrite; returns the map id of its
        /// row map.
        async fn make_tagged(fixture: &MockDatasetFixture) -> (Dataset, String) {
            let data = lance_datagen::gen_batch()
                .col("i", lance_datagen::array::step::<Int32Type>())
                .into_reader_rows(
                    lance_datagen::RowCount::from(4),
                    lance_datagen::BatchCount::from(2),
                );
            Dataset::write(
                data,
                &fixture.dataset_path,
                Some(WriteParams {
                    store_params: Some(fixture.os_params()),
                    commit_handler: Some(Arc::new(RenameCommitHandler)),
                    mode: WriteMode::Create,
                    max_rows_per_file: 4,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
            let mut dataset = *fixture.open().await.unwrap();
            dataset
                .create_index(
                    &["i"],
                    IndexType::Scalar,
                    Some("i_idx".into()),
                    &ScalarIndexParams::default(),
                    false,
                )
                .await
                .unwrap();
            reserve_fragments(&mut dataset, 20).await;
            let old_fragments: Vec<Fragment> = dataset.fragments().iter().cloned().collect();
            let (transition, destinations) = reader_tests::prepare(&dataset).await;
            let Some(pb_fri::transition::Mapping::StablePartition(mapping)) = &transition.mapping
            else {
                unreachable!()
            };
            let map_id = mapping.map_id.clone();
            let read_version = dataset.manifest.version;
            let frag_reuse_index = Some(
                crate::index::frag_reuse::frag_reuse_entry_appending(&dataset, vec![transition])
                    .await
                    .unwrap(),
            );
            let dataset = CommitBuilder::new(Arc::new(dataset))
                .execute(Transaction::new(
                    read_version,
                    Operation::Rewrite {
                        groups: vec![RewriteGroup {
                            old_fragments,
                            new_fragments: destinations,
                        }],
                        rewritten_indices: vec![],
                        frag_reuse_index,
                    },
                    None,
                ))
                .await
                .unwrap();
            (dataset, map_id)
        }

        /// D1: a map referenced by a retained manifest survives cleanup, no
        /// matter how old it is.
        #[tokio::test]
        #[serial_test::serial(frag_reuse_maintenance)]
        async fn referenced_map_is_kept() {
            let fixture = MockDatasetFixture::try_new().unwrap();
            let (_, map_id) = make_tagged(&fixture).await;
            MockClock::set_system_time(TimeDelta::try_days(10).unwrap().to_std().unwrap());
            fixture
                .run_cleanup(utc_now() - TimeDelta::try_seconds(1).unwrap())
                .await
                .unwrap();
            assert_eq!(fixture.list_fri_map_dirs().await, vec![map_id]);
        }

        #[tokio::test]
        #[serial_test::serial(frag_reuse_maintenance)]
        async fn version_cleanup_keeps_maps_of_rescued_branch_roots() {
            let fixture = MockDatasetFixture::try_new().unwrap();
            let (mut dataset, map_id) = make_tagged(&fixture).await;
            let root_version = dataset.version().version;
            let mut branch = fixture
                .create_branch_and_load(&mut dataset, "child", (None, None))
                .await
                .unwrap();
            branch
                .create_index(
                    &["i"],
                    IndexType::Scalar,
                    Some("i_idx".into()),
                    &ScalarIndexParams::default(),
                    true,
                )
                .await
                .unwrap();
            cleanup_frag_reuse_index(&mut branch).await.unwrap();
            assert!(
                branch
                    .load_index_by_name(FRAG_REUSE_INDEX_NAME)
                    .await
                    .unwrap()
                    .is_none()
            );
            branch
                .cleanup(expire_below(branch.version().version, true))
                .execute()
                .await
                .unwrap();
            fixture.overwrite_some_data().await.unwrap();
            let latest = fixture.open().await.unwrap().version().version;

            fixture
                .run_cleanup_with_policy(expire_below(latest, true))
                .await
                .unwrap();

            assert_eq!(fixture.list_fri_map_dirs().await, vec![map_id]);
            fixture
                .open()
                .await
                .unwrap()
                .checkout_version(root_version)
                .await
                .unwrap();
            assert_eq!(branch.count_rows(None).await.unwrap(), 8);
        }

        #[tokio::test]
        #[serial_test::serial(frag_reuse_maintenance)]
        async fn parent_cleanup_keeps_a_row_map_named_only_by_a_branch_history() {
            let fixture = MockDatasetFixture::try_new().unwrap();
            let (mut dataset, map_id) = make_tagged(&fixture).await;
            let mut branch = fixture
                .create_branch_and_load(&mut dataset, "child", (None, None))
                .await
                .unwrap();
            // With its own data and index the branch rescues no parent
            // version, so only its tagged history names the parent's row map.
            branch.delete("true").await.unwrap();
            branch
                .append(
                    lance_datagen::gen_batch()
                        .col("i", lance_datagen::array::step::<Int32Type>())
                        .into_reader_rows(
                            lance_datagen::RowCount::from(4),
                            lance_datagen::BatchCount::from(1),
                        ),
                    None,
                )
                .await
                .unwrap();
            branch
                .create_index(
                    &["i"],
                    IndexType::Scalar,
                    Some("i_idx".into()),
                    &ScalarIndexParams::default(),
                    true,
                )
                .await
                .unwrap();
            let branch_entry = branch
                .load_index_by_name(FRAG_REUSE_INDEX_NAME)
                .await
                .unwrap()
                .unwrap();
            // Writers leave base_id unset on tagged index entries.
            assert_ne!(branch_entry.index_version, 0);
            assert_eq!(branch_entry.base_id, None);
            branch
                .cleanup(expire_below(branch.version().version, true))
                .execute()
                .await
                .unwrap();

            dataset
                .create_index(
                    &["i"],
                    IndexType::Scalar,
                    Some("i_idx".into()),
                    &ScalarIndexParams::default(),
                    true,
                )
                .await
                .unwrap();
            cleanup_frag_reuse_index(&mut dataset).await.unwrap();
            let latest = dataset.version().version;
            // The branch recorded the parent uri without the trailing slash.
            let respelled = fixture
                .load_dataset(&format!("{}/", fixture.dataset_path))
                .await
                .unwrap();
            cleanup_old_versions(&respelled, expire_below(latest, true))
                .await
                .unwrap();

            assert_eq!(fixture.list_fri_map_dirs().await, vec![map_id]);
        }

        /// D2: a map referenced only by expiring manifests goes away in the
        /// same pass that removes them (the trim released it from the entry
        /// first).
        #[tokio::test]
        #[serial_test::serial(frag_reuse_maintenance)]
        async fn map_released_by_trim_is_collected_with_its_manifests() {
            let fixture = MockDatasetFixture::try_new().unwrap();
            let (mut dataset, map_id) = make_tagged(&fixture).await;
            assert_eq!(fixture.list_fri_map_dirs().await, vec![map_id]);

            // Drain the index onto the destinations, then trim: the entry is
            // deleted, so only old manifests reference the map.
            dataset
                .create_index(
                    &["i"],
                    IndexType::Scalar,
                    Some("i_idx".into()),
                    &ScalarIndexParams::default(),
                    true,
                )
                .await
                .unwrap();
            cleanup_frag_reuse_index(&mut dataset).await.unwrap();
            assert!(
                dataset
                    .load_index_by_name(FRAG_REUSE_INDEX_NAME)
                    .await
                    .unwrap()
                    .is_none()
            );

            // Young files referenced by expiring manifests still wait for the
            // unverified retention window unless verified; the reference from
            // the removed manifest is that verification.
            MockClock::set_system_time(TimeDelta::try_days(10).unwrap().to_std().unwrap());
            fixture
                .run_cleanup(utc_now() - TimeDelta::try_seconds(1).unwrap())
                .await
                .unwrap();
            assert!(fixture.list_fri_map_dirs().await.is_empty());
        }

        /// The action-based form of a stable-partition compaction: remove the
        /// sources, add the destinations at their reserved ids, and record
        /// `transition`'s mapping, with or without the source removals.
        fn composite_compaction(
            transition: &pb_fri::Transition,
            destinations: &[Fragment],
            remove_sources: bool,
        ) -> Transaction {
            use lance_table::transaction::action::{
                Action, AddDataFile, AddFragment, AddFragmentParts, AppendFragReuseTransition,
                CompositeOperation, FieldRef, Ref, RemoveFragment, UserStep,
            };
            let mut actions = Vec::new();
            if remove_sources {
                actions.extend(transition.sources.iter().map(|source| {
                    Action::RemoveFragment(RemoveFragment::new_unchecked(
                        Ref::Committed(source.id),
                        false,
                    ))
                }));
            }
            for destination in destinations {
                actions.push(Action::AddFragment(AddFragment::new_unchecked(
                    AddFragmentParts {
                        id: Ref::Committed(destination.id),
                        physical_rows: destination.physical_rows.unwrap() as u64,
                        row_id_meta: None,
                        last_updated_at_version_meta: None,
                        created_at_version_meta: None,
                        data_change: false,
                    },
                )));
                for file in &destination.files {
                    actions.push(Action::AddDataFile(
                        AddDataFile::try_new_unchecked(
                            Ref::Committed(destination.id),
                            lance_table::format::DataFile {
                                fields: Arc::from([]),
                                ..file.clone()
                            },
                            file.fields
                                .iter()
                                .copied()
                                .map(FieldRef::Committed)
                                .collect(),
                            None,
                            false,
                        )
                        .unwrap(),
                    ));
                }
            }
            actions.push(Action::AppendFragReuseTransition(
                AppendFragReuseTransition::try_new_unchecked(
                    transition
                        .sources
                        .iter()
                        .map(|source| Ref::Committed(source.id))
                        .collect(),
                    destinations
                        .iter()
                        .map(|destination| Ref::Committed(destination.id))
                        .collect(),
                    transition.mapping.clone().unwrap(),
                )
                .unwrap(),
            ));
            Transaction::new(
                0,
                Operation::CompositeOperation(CompositeOperation::new(vec![UserStep::new(
                    "compact", actions,
                )])),
                None,
            )
        }

        /// A row map written for an action-based compaction whose commit
        /// fails is collected like any other orphan once it ages out, while
        /// the map a committed action-based history references stays.
        #[tokio::test]
        #[serial_test::serial(frag_reuse_maintenance)]
        async fn orphan_map_of_a_failed_composite_commit_ages_out() {
            let fixture = MockDatasetFixture::try_new().unwrap();
            let (dataset, _) = make_tagged(&fixture).await;
            let mut dataset = dataset;
            reserve_fragments(&mut dataset, 20).await;

            let (transition, destinations) =
                reader_tests::prepare_partition(&dataset, &[10, 11], 30).await;
            let committed_map_id = match &transition.mapping {
                Some(pb_fri::transition::Mapping::StablePartition(mapping)) => {
                    mapping.map_id.clone()
                }
                _ => unreachable!(),
            };
            let read_version = dataset.manifest.version;
            let dataset = CommitBuilder::new(Arc::new(dataset))
                .with_experimental_composite_operations(true)
                .execute(Transaction {
                    read_version,
                    ..composite_compaction(&transition, &destinations, true)
                })
                .await
                .unwrap();

            MockClock::set_system_time(TimeDelta::try_days(10).unwrap().to_std().unwrap());
            let (orphan, orphan_destinations) =
                reader_tests::prepare_partition(&dataset, &[30, 31], 50).await;
            let orphan_map_id = match &orphan.mapping {
                Some(pb_fri::transition::Mapping::StablePartition(mapping)) => {
                    mapping.map_id.clone()
                }
                _ => unreachable!(),
            };
            let read_version = dataset.manifest.version;
            CommitBuilder::new(Arc::new(dataset))
                .with_experimental_composite_operations(true)
                .execute(Transaction {
                    read_version,
                    ..composite_compaction(&orphan, &orphan_destinations, false)
                })
                .await
                .unwrap_err();
            assert!(fixture.list_fri_map_dirs().await.contains(&orphan_map_id));

            // Young, so kept; old, so collected. The committed map stays.
            fixture
                .run_cleanup(utc_now() + TimeDelta::try_seconds(1).unwrap())
                .await
                .unwrap();
            assert!(fixture.list_fri_map_dirs().await.contains(&orphan_map_id));
            MockClock::set_system_time(TimeDelta::try_days(20).unwrap().to_std().unwrap());
            fixture
                .run_cleanup(utc_now() + TimeDelta::try_seconds(1).unwrap())
                .await
                .unwrap();
            let remaining = fixture.list_fri_map_dirs().await;
            assert!(!remaining.contains(&orphan_map_id), "{remaining:?}");
            assert!(remaining.contains(&committed_map_id), "{remaining:?}");
        }

        /// D5: reference resolution decodes external entry content too. The
        /// integration tests above cover inline entries; this drives the
        /// resolver directly over an entry whose details live in an external
        /// file.
        #[tokio::test]
        #[serial_test::serial(frag_reuse_maintenance)]
        async fn reference_resolution_reads_external_entries() {
            let fixture = MockDatasetFixture::try_new().unwrap();
            let (dataset, _) = make_tagged(&fixture).await;

            let map_id = Uuid::new_v4().to_string();
            let digest = |id: u64| pb_fri::FragmentDigest {
                id,
                physical_rows: 4,
                num_deleted_rows: 0,
            };
            let content = {
                let mut content = Vec::new();
                let transition = pb_fri::Transition {
                    sources: vec![digest(100)],
                    destinations: vec![digest(101)],
                    mapping: Some(pb_fri::transition::Mapping::StablePartition(
                        pb_fri::StablePartition {
                            map_id: map_id.clone(),
                            map_size_bytes: 1,
                            base_id: None,
                        },
                    )),
                };
                content.extend(reader_tests::field(2, &transition.encode_to_vec()));
                content
            };
            let uuid = Uuid::new_v4();
            let details_path = dataset
                .indices_dir()
                .join(uuid.to_string())
                .join("frag_reuse_details.binpb");
            let mut writer = dataset
                .table_state
                .object_store
                .create(&details_path)
                .await
                .unwrap();
            use tokio::io::AsyncWriteExt;
            writer.write_all(&content).await.unwrap();
            writer.shutdown().await.unwrap();
            let entry = IndexMetadata {
                uuid,
                fields: vec![],
                covering_fields: vec![],
                name: FRAG_REUSE_INDEX_NAME.into(),
                dataset_version: dataset.manifest.version,
                fragment_bitmap: None,
                index_details: Some(Arc::new(prost_types::Any {
                    type_url: "/lance.table.FragmentReuseIndexDetails".into(),
                    value: reader_tests::field(
                        2,
                        &lance_table::format::pb::ExternalFile {
                            path: "frag_reuse_details.binpb".into(),
                            offset: 0,
                            size: content.len() as u64,
                        }
                        .encode_to_vec(),
                    ),
                })),
                index_version: 1,
                created_at: None,
                base_id: None,
                files: None,
                clustering_id: None,
                metadata: Default::default(),
            };

            let task = CleanupTask::new(
                &dataset.cleanup(CleanupPolicy::default()),
                CleanupAction::Execute,
            )
            .unwrap();
            let mut inspection = CleanupInspection::default();
            inspection
                .frag_reuse_entries
                .insert(uuid, (entry.clone(), true));
            assert!(task.resolve_frag_reuse_map_ids(&mut inspection).await);
            assert!(
                inspection
                    .referenced_files
                    .frag_reuse_map_ids
                    .contains(&map_id)
            );

            // An uninterpretable entry (a future index_version) disables
            // `_fri` collection for the whole run instead of guessing.
            let future_entry = IndexMetadata {
                index_version: 2,
                ..entry.clone()
            };
            let mut inspection = CleanupInspection::default();
            inspection
                .frag_reuse_entries
                .insert(uuid, (future_entry, true));
            assert!(!task.resolve_frag_reuse_map_ids(&mut inspection).await);

            // So does an unknown envelope-level record inside a supported
            // index_version: it may reference row maps this build cannot
            // see, so no map may be treated as unreferenced this run.
            let mut unknown_content = content.clone();
            unknown_content.extend(reader_tests::field(9, b"future envelope record"));
            let unknown_entry = IndexMetadata {
                index_details: Some(Arc::new(prost_types::Any {
                    type_url: "/lance.table.FragmentReuseIndexDetails".into(),
                    value: reader_tests::field(1, &unknown_content),
                })),
                ..entry.clone()
            };
            let mut inspection = CleanupInspection::default();
            inspection
                .frag_reuse_entries
                .insert(uuid, (unknown_entry, true));
            assert!(
                !task.resolve_frag_reuse_map_ids(&mut inspection).await,
                "an unknown envelope record must disable _fri collection"
            );

            // An entry whose content an earlier release removed is skipped when
            // only detached versions carry it, and still disables `_fri`
            // collection when an attached version does.
            dataset
                .table_state
                .object_store
                .delete(&details_path)
                .await
                .unwrap();
            for attached in [false, true] {
                let mut inspection = CleanupInspection::default();
                inspection
                    .frag_reuse_entries
                    .insert(uuid, (entry.clone(), true));
                if attached {
                    inspection.attached_frag_reuse_entries.insert(uuid);
                }
                assert_eq!(
                    task.resolve_frag_reuse_map_ids(&mut inspection).await,
                    !attached
                );
                assert!(inspection.referenced_files.frag_reuse_map_ids.is_empty());
            }
        }

        /// E: the full lifecycle, asserting every stage. A stable-partition
        /// commit installs the tagged entry and its row map; an index rebuild
        /// over the destinations simulates the drain and drops the old
        /// segment; the trim then deletes the fully drained entry; a young
        /// cleanup keeps the map (still referenced by retained manifests);
        /// an aged cleanup removes those manifests and the map with them,
        /// leaving a working table.
        #[tokio::test]
        #[serial_test::serial(frag_reuse_maintenance)]
        async fn end_to_end_lifecycle() {
            use crate::index::frag_reuse::decode_frag_reuse_ledger;
            use lance_table::system_index::frag_reuse::ledger::Mapping;

            let fixture = MockDatasetFixture::try_new().unwrap();
            let (mut dataset, map_id) = make_tagged(&fixture).await;

            // Stage 1: the tagged entry holds one stable-partition
            // transition referencing the on-disk row map, and the old index
            // segment still hangs off the sources.
            let entry = dataset
                .load_index_by_name(FRAG_REUSE_INDEX_NAME)
                .await
                .unwrap()
                .expect("the stable-partition commit installs the entry");
            assert_eq!(entry.index_version, 1);
            let ledger = decode_frag_reuse_ledger(&dataset, &entry).await.unwrap();
            assert_eq!(ledger.transitions().len(), 1);
            let Mapping::StablePartition(partition) = ledger.transitions()[0].mapping() else {
                panic!("expected a stable-partition transition");
            };
            assert_eq!(partition.map_id, map_id);
            assert_eq!(fixture.list_fri_map_dirs().await, vec![map_id.clone()]);
            let old_segment = dataset
                .load_index_by_name("i_idx")
                .await
                .unwrap()
                .expect("fixture index");

            // Stage 2: the trim retains the entry while the segment still
            // derives from the sources.
            cleanup_frag_reuse_index(&mut dataset).await.unwrap();
            assert!(
                dataset
                    .load_index_by_name(FRAG_REUSE_INDEX_NAME)
                    .await
                    .unwrap()
                    .is_some()
            );

            // Stage 3: drain -- rebuild the index over the destinations,
            // dropping the old segment.
            dataset
                .create_index(
                    &["i"],
                    IndexType::Scalar,
                    Some("i_idx".into()),
                    &ScalarIndexParams::default(),
                    true,
                )
                .await
                .unwrap();
            let rebuilt = dataset
                .load_index_by_name("i_idx")
                .await
                .unwrap()
                .expect("rebuilt index");
            assert_ne!(rebuilt.uuid, old_segment.uuid);

            // Stage 4: the trim now deletes the fully drained entry.
            cleanup_frag_reuse_index(&mut dataset).await.unwrap();
            assert!(
                dataset
                    .load_index_by_name(FRAG_REUSE_INDEX_NAME)
                    .await
                    .unwrap()
                    .is_none()
            );

            // Stage 5: a young cleanup keeps the map -- the manifests that
            // reference it are still retained.
            fixture
                .run_cleanup(utc_now() - TimeDelta::try_days(7).unwrap())
                .await
                .unwrap();
            assert_eq!(fixture.list_fri_map_dirs().await, vec![map_id]);

            // Stage 6: once aged, the referencing manifests expire and the
            // map goes with them; the table keeps working.
            MockClock::set_system_time(TimeDelta::try_days(10).unwrap().to_std().unwrap());
            fixture
                .run_cleanup(utc_now() - TimeDelta::try_seconds(1).unwrap())
                .await
                .unwrap();
            assert!(fixture.list_fri_map_dirs().await.is_empty());
            let reopened = fixture.open().await.unwrap();
            assert_eq!(reopened.count_rows(None).await.unwrap(), 8);
            assert_eq!(
                reopened
                    .count_rows(Some("i >= 4".to_string()))
                    .await
                    .unwrap(),
                4
            );
        }

        /// Commit a fresh `i_idx` delta segment built over the current
        /// (translated) table state; `covered` optionally narrows the
        /// committed bitmap to an under-claim.
        async fn commit_delta_segment(dataset: &mut Dataset, covered: Option<&[u32]>) -> Uuid {
            let params = ScalarIndexParams::default();
            let mut delta =
                crate::index::CreateIndexBuilder::new(dataset, &["i"], IndexType::BTree, &params)
                    .name("i_idx_delta".into())
                    .execute_uncommitted()
                    .await
                    .unwrap();
            delta.name = "i_idx".into();
            if let Some(covered) = covered {
                delta.fragment_bitmap = Some(covered.iter().copied().collect());
            }
            let uuid = delta.uuid;
            dataset
                .apply_commit(
                    Transaction::new(
                        dataset.manifest.version,
                        Operation::CreateIndex {
                            new_indices: vec![delta],
                            removed_indices: vec![],
                        },
                        None,
                    ),
                    &Default::default(),
                    &Default::default(),
                )
                .await
                .unwrap();
            uuid
        }

        async fn stored_segments(dataset: &Dataset, name: &str) -> Vec<IndexMetadata> {
            lance_table::io::manifest::read_manifest_indexes(
                &dataset.table_state.object_store,
                &dataset.table_state.manifest_location,
                &dataset.manifest,
            )
            .await
            .unwrap()
            .into_iter()
            .filter(|idx| idx.name == name)
            .collect()
        }

        /// Draining through `optimize_indices` merge on a tagged table. A
        /// provenance-only segment still owning translated coverage is opened
        /// through the translating loader, so the merged file holds live
        /// addresses. The merged segment commits the live coverage its file
        /// is written for (both destinations), so every holder of the
        /// transition is merged into a segment that covers its destinations
        /// directly, and the trim releases the transition while queries keep
        /// answering through the index.
        ///
        /// A provenance-only segment whose translated coverage is fully taken
        /// over by siblings is excluded from the query listing by
        /// direct-coverage-wins and cannot be selected for a merge; it is
        /// dead weight that the prune step removes
        /// (`delta_drain_stages_partial_then_full`).
        #[tokio::test]
        #[serial_test::serial(frag_reuse_maintenance)]
        async fn merge_commits_live_coverage_on_tagged_tables() {
            use lance_index::optimize::OptimizeOptions;

            let fixture = MockDatasetFixture::try_new().unwrap();
            let (mut dataset, _map_id) = make_tagged(&fixture).await;
            // A partial delta: the old segment keeps exclusive translated
            // coverage of destination 11, so it stays openable.
            commit_delta_segment(&mut dataset, Some(&[10])).await;
            assert_eq!(stored_segments(&dataset, "i_idx").await.len(), 2);
            let all_rows = dataset.count_rows(None).await.unwrap();
            let scan_counts = counts_without_index(&dataset).await;

            dataset
                .optimize_indices(&OptimizeOptions::merge(2))
                .await
                .unwrap();

            // One merged segment; its stored bitmap is the live coverage of
            // the old segment (11) plus the delta's direct coverage (10).
            let merged = stored_segments(&dataset, "i_idx").await;
            assert_eq!(merged.len(), 1, "{merged:?}");
            assert_eq!(
                merged[0].fragment_bitmap.clone().unwrap(),
                roaring::RoaringBitmap::from_iter([10u32, 11]),
            );

            // The reader derives coverage of BOTH destinations, so nothing
            // falls back to scan.
            let derived = derived_coverage(&dataset, "i_idx").await;
            assert_eq!(
                derived,
                dataset.table_state.fragment_bitmap.as_ref().clone(),
                "the merged segment must answer for every live fragment"
            );
            assert_index_used(&dataset).await;
            assert_eq!(dataset.count_rows(None).await.unwrap(), all_rows);
            assert_eq!(counts_with_index(&dataset).await, scan_counts);

            // Trim releases the transition: no segment names its sources and
            // both destinations are covered directly.
            cleanup_frag_reuse_index(&mut dataset).await.unwrap();
            assert!(
                dataset
                    .load_index_by_name(FRAG_REUSE_INDEX_NAME)
                    .await
                    .unwrap()
                    .is_none(),
                "every holder of the transition was merged, so nothing needs it"
            );
            assert_eq!(stored_segments(&dataset, "i_idx").await.len(), 1);
            assert_index_used(&dataset).await;
            assert_eq!(counts_with_index(&dataset).await, scan_counts);
        }

        /// A merge that selects only SOME of the segments contributing to a
        /// destination must not strip the unselected sibling of its coverage.
        /// Two per-fragment segments S1 (fragment 0) and S2 (fragment 1) both
        /// contribute to destinations 10 and 11 after the recluster. Merging
        /// S2 alone would take its share of 10 and 11 from S1, so the merge
        /// is declined: S1 and S2 stay as committed, the newly appended data
        /// is indexed as its own segment, and the reader keeps resolving 10
        /// and 11 from {S1, S2}.
        #[tokio::test]
        #[serial_test::serial(frag_reuse_maintenance)]
        async fn partial_merge_keeps_unselected_sibling_coverage_on_tagged_tables() {
            use lance_index::optimize::OptimizeOptions;

            let fixture = MockDatasetFixture::try_new().unwrap();
            let (mut dataset, _map_id) = make_tagged_per_fragment(&fixture).await;
            let segments = stored_segments(&dataset, "i_idx").await;
            assert_eq!(segments.len(), 2);
            let s1 = segments
                .iter()
                .find(|s| s.fragment_bitmap.as_ref().unwrap().contains(0))
                .unwrap()
                .uuid;
            let before: Vec<(uuid::Uuid, Option<roaring::RoaringBitmap>)> = segments
                .iter()
                .map(|s| (s.uuid, s.fragment_bitmap.clone()))
                .collect();

            // New data so a one-segment merge has something to fold in.
            let appended = arrow_array::record_batch!(("i", Int32, [8, 9, 10, 11])).unwrap();
            dataset
                .append(
                    RecordBatchIterator::new(vec![Ok(appended.clone())], appended.schema()),
                    Some(WriteParams {
                        store_params: Some(fixture.os_params()),
                        commit_handler: Some(Arc::new(RenameCommitHandler)),
                        ..Default::default()
                    }),
                )
                .await
                .unwrap();
            let all_rows = dataset.count_rows(None).await.unwrap();
            let scan_counts = counts_without_index(&dataset).await;

            dataset
                .optimize_indices(&OptimizeOptions::merge(1))
                .await
                .unwrap();

            let after = stored_segments(&dataset, "i_idx").await;
            assert_eq!(after.len(), 3, "{after:?}");
            assert!(after.iter().any(|s| s.uuid == s1), "S1 was not selected");
            for (uuid, bitmap) in &before {
                let kept = after.iter().find(|s| s.uuid == *uuid);
                assert_eq!(
                    kept.map(|s| &s.fragment_bitmap),
                    Some(bitmap),
                    "S1 and S2 stay as committed"
                );
            }
            let added = after
                .iter()
                .find(|s| before.iter().all(|(uuid, _)| *uuid != s.uuid))
                .unwrap();
            let appended_fragments: roaring::RoaringBitmap = dataset
                .fragments()
                .iter()
                .map(|f| f.id as u32)
                .filter(|id| !(10..=11).contains(id))
                .collect();
            assert_eq!(
                added.fragment_bitmap.as_ref(),
                Some(&appended_fragments),
                "the new segment covers the appended data alone"
            );
            // Both destinations are still derived for S1 and S2, and every
            // live fragment is covered.
            let derived = dataset.load_indices().await.unwrap();
            for segment in derived
                .iter()
                .filter(|s| s.name == "i_idx" && s.uuid != added.uuid)
            {
                let coverage = segment.fragment_bitmap.as_ref().unwrap();
                assert!(
                    coverage.contains(10) && coverage.contains(11),
                    "segment {} lost translated coverage: {coverage:?}",
                    segment.uuid
                );
            }
            assert_eq!(
                derived_coverage(&dataset, "i_idx").await,
                dataset.table_state.fragment_bitmap.as_ref().clone()
            );
            assert_index_used(&dataset).await;
            assert_eq!(dataset.count_rows(None).await.unwrap(), all_rows);
            assert_eq!(counts_with_index(&dataset).await, scan_counts);
        }

        /// Sorted per-value row counts through the scalar index.
        async fn counts_with_index(dataset: &Dataset) -> Vec<usize> {
            let mut counts = Vec::new();
            for value in 0..12 {
                let mut scan = dataset.scan();
                scan.filter(&format!("i = {value}")).unwrap();
                counts.push(scan.try_into_batch().await.unwrap().num_rows());
            }
            counts
        }

        /// The same counts with the scalar index disabled: the ground truth.
        async fn counts_without_index(dataset: &Dataset) -> Vec<usize> {
            let mut counts = Vec::new();
            for value in 0..12 {
                let mut scan = dataset.scan();
                scan.filter(&format!("i = {value}")).unwrap();
                scan.use_scalar_index(false);
                counts.push(scan.try_into_batch().await.unwrap().num_rows());
            }
            counts
        }

        /// Union of the coverage the tagged reader derives for `name`.
        async fn derived_coverage(dataset: &Dataset, name: &str) -> roaring::RoaringBitmap {
            dataset
                .load_indices()
                .await
                .unwrap()
                .iter()
                .filter(|s| s.name == name)
                .filter_map(|s| s.fragment_bitmap.clone())
                .fold(roaring::RoaringBitmap::new(), |acc, b| acc | b)
        }

        /// A filtered scan plans through the scalar index (no scan fallback).
        async fn assert_index_used(dataset: &Dataset) {
            let mut scan = dataset.scan();
            scan.filter("i >= 4").unwrap();
            let plan = scan.explain_plan(false).await.unwrap();
            assert!(plan.contains("ScalarIndexQuery"), "{plan}");
        }

        /// `make_tagged` with `i_idx` built as one segment per source fragment.
        async fn make_tagged_per_fragment(fixture: &MockDatasetFixture) -> (Dataset, String) {
            let data = lance_datagen::gen_batch()
                .col("i", lance_datagen::array::step::<Int32Type>())
                .into_reader_rows(
                    lance_datagen::RowCount::from(4),
                    lance_datagen::BatchCount::from(2),
                );
            Dataset::write(
                data,
                &fixture.dataset_path,
                Some(WriteParams {
                    store_params: Some(fixture.os_params()),
                    commit_handler: Some(Arc::new(RenameCommitHandler)),
                    mode: WriteMode::Create,
                    max_rows_per_file: 4,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
            let mut dataset = *fixture.open().await.unwrap();
            let params = ScalarIndexParams::default();
            let fragment_ids: Vec<u32> = dataset.fragments().iter().map(|f| f.id as u32).collect();
            let mut segments = Vec::new();
            for fragment in fragment_ids {
                segments.push(
                    crate::index::CreateIndexBuilder::new(
                        &mut dataset,
                        &["i"],
                        IndexType::BTree,
                        &params,
                    )
                    .name("i_idx".into())
                    .fragments(vec![fragment])
                    .execute_uncommitted()
                    .await
                    .unwrap(),
                );
            }
            dataset
                .commit_existing_index_segments("i_idx", "i", segments)
                .await
                .unwrap();
            reserve_fragments(&mut dataset, 20).await;
            let old_fragments: Vec<Fragment> = dataset.fragments().iter().cloned().collect();
            let (transition, destinations) = reader_tests::prepare(&dataset).await;
            let Some(pb_fri::transition::Mapping::StablePartition(mapping)) = &transition.mapping
            else {
                unreachable!()
            };
            let map_id = mapping.map_id.clone();
            let read_version = dataset.manifest.version;
            let frag_reuse_index = Some(
                crate::index::frag_reuse::frag_reuse_entry_appending(&dataset, vec![transition])
                    .await
                    .unwrap(),
            );
            let dataset = CommitBuilder::new(Arc::new(dataset))
                .execute(Transaction::new(
                    read_version,
                    Operation::Rewrite {
                        groups: vec![RewriteGroup {
                            old_fragments,
                            new_fragments: destinations,
                        }],
                        rewritten_indices: vec![],
                        frag_reuse_index,
                    },
                    None,
                ))
                .await
                .unwrap();
            (dataset, map_id)
        }

        /// The staged drain the merge tests were after, via delta segments:
        /// partial direct coverage retains the transition; completing the
        /// coverage lets one maintenance run prune the superseded segment,
        /// release the transition, and (aged) collect the row map.
        #[tokio::test]
        #[serial_test::serial(frag_reuse_maintenance)]
        async fn delta_drain_stages_partial_then_full() {
            let fixture = MockDatasetFixture::try_new().unwrap();
            let (mut dataset, map_id) = make_tagged(&fixture).await;
            let all_rows = dataset.count_rows(None).await.unwrap();

            // Stage 1: only destination 10 gains direct coverage; the
            // transition and the old segment must both stay.
            commit_delta_segment(&mut dataset, Some(&[10])).await;
            cleanup_frag_reuse_index(&mut dataset).await.unwrap();
            assert_eq!(stored_segments(&dataset, "i_idx").await.len(), 2);
            assert!(
                dataset
                    .load_index_by_name(FRAG_REUSE_INDEX_NAME)
                    .await
                    .unwrap()
                    .is_some(),
                "destination 11 lacks direct coverage, so the transition stays"
            );
            assert_eq!(fixture.list_fri_map_dirs().await, vec![map_id.clone()]);

            // Stage 2: destination 11 gains direct coverage too. One
            // maintenance run prunes the superseded old segment and releases
            // the transition.
            let second = commit_delta_segment(&mut dataset, Some(&[11])).await;
            cleanup_frag_reuse_index(&mut dataset).await.unwrap();
            let segments = stored_segments(&dataset, "i_idx").await;
            assert_eq!(segments.len(), 2, "the two deltas remain");
            assert!(segments.iter().any(|s| s.uuid == second));
            assert!(
                dataset
                    .load_index_by_name(FRAG_REUSE_INDEX_NAME)
                    .await
                    .unwrap()
                    .is_none(),
                "with the old segment pruned, nothing needs the transition"
            );
            assert_eq!(dataset.count_rows(None).await.unwrap(), all_rows);

            // Stage 3: the released row map ages out with its manifests.
            MockClock::set_system_time(TimeDelta::try_days(10).unwrap().to_std().unwrap());
            fixture
                .run_cleanup(utc_now() - TimeDelta::try_seconds(1).unwrap())
                .await
                .unwrap();
            assert!(fixture.list_fri_map_dirs().await.is_empty());
            let reopened = fixture.open().await.unwrap();
            assert_eq!(reopened.count_rows(None).await.unwrap(), all_rows);
        }

        /// D-guard: a v0 dataset records no tagged entries and has no `_fri`
        /// directory; cleanup behaves exactly as before.
        #[tokio::test]
        async fn v0_dataset_is_untouched() {
            let fixture = MockDatasetFixture::try_new().unwrap();
            fixture.create_some_data().await.unwrap();
            fixture.overwrite_some_data().await.unwrap();
            MockClock::set_system_time(TimeDelta::try_days(10).unwrap().to_std().unwrap());
            let removed = fixture
                .run_cleanup(utc_now() - TimeDelta::try_days(8).unwrap())
                .await
                .unwrap();
            assert_eq!(removed.old_versions, 1);
            assert!(fixture.list_fri_map_dirs().await.is_empty());
        }
    }
}
