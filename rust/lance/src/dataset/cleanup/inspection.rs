// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Manifest retention and collection of referenced dataset files.

use super::expiry::{
    ThinningAnchor, ThinningCandidate, ThinningSurvivors, Verdict as ExpiryVerdict, VersionExpiry,
};
use super::locations::{DataFileSink, remove_prefix};
use super::telemetry;
use super::{
    BaseDataReferences, CleanupAction, CleanupInspection, CleanupTask, ExpiredManifest,
    ReferencedFiles, manifest_uses_column_groups_or_bases,
};
use crate::dataset::TRANSACTIONS_DIR;
use crate::dataset::version_retention::{check_cleanup_snapshot, invalid_cleanup_snapshot};
use chrono::{DateTime, Utc};
use futures::{StreamExt, TryStreamExt, stream};
use lance_core::utils::tokio::spawn_cpu;
use lance_core::{Error, Result};
use lance_io::storage::Path;
use lance_io::storage::Storage;
use lance_table::feature_flags::{ensure_can_read_manifest, ensure_can_write_manifest};
use lance_table::format::{IndexMetadata, Manifest, is_detached_version};
use lance_table::io::column_manifest::{
    read_column_manifest_checked, resolve_column_manifest_path,
};
use lance_table::io::commit::{ManifestLocation, ManifestNamingScheme, read_version_hint};
use lance_table::io::deletion::deletion_file_path;
use lance_table::io::manifest::{
    IndexSummary, ManifestIndex, read_encoded_manifest, read_manifest_indexes_selective,
    read_manifest_with_groups_on_bases, validate_group_index_listing,
    validate_root_and_group_index_listing,
};
use lance_table_runtime::TableStorage;
use std::collections::{HashMap, HashSet};
use std::future;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::{Arc, Mutex};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};
use tracing::{debug, instrument, warn};

/// Whether `error` reading the manifest at `location` under `base` means a
/// detached version's manifest was removed after it was listed. Nothing removes
/// a detached manifest at its canonical path but its owner, and a detached
/// version without one cannot be checked out, so none of its files need keeping.
///
/// A NotFound can also come from an object the manifest references, such as a
/// missing column-group manifest. Only the manifest's own absence is safe to
/// skip: when the root manifest still exists, its references could not be read
/// and cleanup must fail closed instead of treating them as unreferenced.
pub(super) async fn is_removed_detached_version(
    storage: &Storage,
    location: &ManifestLocation,
    base: &Path,
    error: &Error,
) -> bool {
    let candidate = is_detached_version(location.version)
        && location.path == ManifestNamingScheme::V2.manifest_path(base, location.version)
        && error.is_not_found();
    if !candidate {
        return false;
    }
    matches!(storage.exists(&location.path).await, Ok(false))
}

/// Below this a manifest decodes faster than a hop to the CPU pool.
pub(super) const MIN_MANIFEST_BYTES_ON_CPU: usize = 64 * 1024;
/// Below this a manifest's references are collected faster than a hop to the CPU pool.
pub(super) const MIN_FRAGMENTS_ON_CPU: usize = 256;
/// Below this a shard's references merge faster than a hop to the CPU pool.
const MIN_PATHS_ON_CPU: usize = 1024;
/// Encoded manifest bytes held decoded per compute thread. A decoded manifest
/// takes several times its encoded size.
const MANIFEST_BYTES_PER_CPU: usize = 64 * 1024 * 1024;
const REFERENCE_SHARDS: usize = 64;

async fn on_cpu_if<R: Send + 'static>(
    heavy: bool,
    work: impl FnOnce() -> Result<R> + Send + 'static,
) -> Result<R> {
    if heavy { spawn_cpu(work).await } else { work() }
}

async fn decode_on_cpu_with_permit<R: Send + 'static>(
    heavy: bool,
    permit: OwnedSemaphorePermit,
    work: impl FnOnce() -> Result<R> + Send + 'static,
) -> Result<(R, OwnedSemaphorePermit)> {
    on_cpu_if(heavy, move || {
        // Move the permit into the blocking closure so cancelling the async
        // future cannot return decode budget while `work` is still running.
        let value = work()?;
        Ok((value, permit))
    })
    .await
}

/// Bounds the encoded bytes of the manifests a cleanup run holds decoded at once.
/// A manifest takes a share proportional to its size, so small manifests are read
/// as concurrently as the object store allows while only a few large ones are
/// decoded at a time.
#[derive(Debug)]
pub(super) struct ManifestBudget {
    permits: Arc<Semaphore>,
    capacity_kib: u32,
}

impl ManifestBudget {
    pub(super) fn new(compute_threads: usize) -> Self {
        let capacity_kib = u32::try_from(
            compute_threads
                .max(1)
                .saturating_mul(MANIFEST_BYTES_PER_CPU / 1024),
        )
        .unwrap_or(u32::MAX);
        Self {
            permits: Arc::new(Semaphore::new(capacity_kib as usize)),
            capacity_kib,
        }
    }

    async fn acquire(&self, message_len: usize) -> Result<OwnedSemaphorePermit> {
        let kib = u32::try_from(message_len.div_ceil(1024))
            .unwrap_or(u32::MAX)
            .clamp(1, self.capacity_kib);
        Arc::clone(&self.permits)
            .acquire_many_owned(kib)
            .await
            .map_err(|e| Error::internal(format!("cleanup manifest budget closed: {e}")))
    }
}

/// The data, sidecar owner, deletion and transaction files `manifest` references,
/// split by shard. Duplicates are left for the shards to drop.
fn manifest_references(
    manifest: &Manifest,
    base_data: &BaseDataReferences,
    base: &Path,
    store: &Storage,
) -> Result<Vec<ShardFiles>> {
    let mut files = ShardedFiles::default();
    let primary_data_dir = Path::from("data");
    for fragment in manifest.fragments.iter() {
        for file in fragment.referenced_lance_files() {
            let directory = match file.base_id {
                None => Some(&primary_data_dir),
                Some(id) => base_data.directories.get(&id),
            };
            if let Some(directory) = directory {
                base_data.record_data_file(&mut files, file, directory, store)?;
            }
        }
        let delpath = fragment
            .deletion_file
            .as_ref()
            .filter(|delfile| !delfile.is_inline())
            .map(|delfile| deletion_file_path(base, fragment.id, delfile));
        if let Some(delpath) = delpath {
            let path = remove_prefix(&delpath, base);
            files.shard(&path).delete_paths.push(path);
        }
    }
    if let Some(relative_tx_path) = &manifest.transaction_file {
        let path = Path::parse(TRANSACTIONS_DIR)?.join(relative_tx_path.as_str());
        files.shard(&path).tx_paths.push(path);
    }
    // The group's data base is authoritative in its definition; the reference
    // names the object path relative to that base's root.
    let definitions = manifest.effective_column_groups()?;
    let base_by_group: HashMap<u32, Option<u32>> = definitions
        .iter()
        .map(|definition| (definition.group_id, definition.base_id))
        .collect();
    for reference in &manifest.column_manifests {
        let group_path = Path::from(reference.manifest_path.as_str());
        let base_id = base_by_group
            .get(&reference.group_id)
            .copied()
            .ok_or_else(|| {
                Error::invalid_input(format!(
                    "column group {} has no definition to resolve its data base",
                    reference.group_id
                ))
            })?;
        if let Some(base_id) = base_id {
            let data_only = manifest
                .base_paths
                .get(&base_id)
                .is_some_and(|base| !base.is_dataset_root);
            if data_only {
                files
                    .shard(&group_path)
                    .group_paths_by_base
                    .push((base_id, group_path));
                continue;
            }
        }
        files.shard(&group_path).group_paths.push(group_path);
    }
    Ok(files.shards)
}

/// Group-owned index UUIDs collected from a manifest's group objects.
///
/// A group-owned index lives where its definition base is: root-resident
/// indices (root groups and Q4 intermediate versions) are directories under the
/// root `_indices/`, while base-resident ones are `<base>/<uuid>/`. Keeping the
/// two apart protects both reference sets without mixing base identity.
#[derive(Default)]
struct GroupIndexReferences {
    root: HashSet<String>,
    by_base: HashMap<u32, HashSet<String>>,
    /// Bases with an expired manifest whose group object is already missing;
    /// their unverified index directories have no evidence either way.
    incomplete_bases: HashSet<u32>,
    /// The same for root-resident groups.
    incomplete_root: bool,
}

/// One manifest's references that hash to the same shard.
#[derive(Default)]
struct ShardFiles {
    data_paths: Vec<(Path, u64)>,
    sidecar_owners: Vec<Path>,
    delete_paths: Vec<Path>,
    tx_paths: Vec<Path>,
    group_paths: Vec<Path>,
    group_paths_by_base: Vec<(u32, Path)>,
}

impl ShardFiles {
    fn len(&self) -> usize {
        self.data_paths.len()
            + self.sidecar_owners.len()
            + self.delete_paths.len()
            + self.tx_paths.len()
            + self.group_paths.len()
            + self.group_paths_by_base.len()
    }

    fn merge_into(self, files: &mut ReferencedFiles) {
        for (path, size) in self.data_paths {
            let known = files.data_paths.entry(path).or_default();
            *known = (*known).max(size);
        }
        files.sidecar_owners.extend(self.sidecar_owners);
        files.delete_paths.extend(self.delete_paths);
        files.tx_paths.extend(self.tx_paths);
        files.group_paths.extend(self.group_paths);
        for (base_id, path) in self.group_paths_by_base {
            files
                .group_paths_by_base
                .entry(base_id)
                .or_default()
                .insert(path);
        }
    }
}

struct ShardedFiles {
    shards: Vec<ShardFiles>,
}

impl Default for ShardedFiles {
    fn default() -> Self {
        Self {
            shards: (0..REFERENCE_SHARDS)
                .map(|_| ShardFiles::default())
                .collect(),
        }
    }
}

impl ShardedFiles {
    fn shard(&mut self, path: &Path) -> &mut ShardFiles {
        &mut self.shards[shard_of(path)]
    }
}

impl DataFileSink for ShardedFiles {
    fn data_path(&mut self, path: Path, size: u64) {
        self.shard(&path).data_paths.push((path, size));
    }

    fn sidecar_owner(&mut self, path: Path) {
        self.shard(&path).sidecar_owners.push(path);
    }
}

fn shard_of(path: &Path) -> usize {
    let mut hasher = DefaultHasher::new();
    path.hash(&mut hasher);
    (hasher.finish() % REFERENCE_SHARDS as u64) as usize
}

/// The files referenced by the manifests of one verdict, split by hash so that
/// manifests merge into different shards at the same time and the union is held
/// once. A shard is taken out while it merges on the CPU pool, so a merge that
/// never finished leaves it empty.
pub(super) struct ReferenceShards {
    shards: Vec<tokio::sync::Mutex<Option<ReferencedFiles>>>,
}

impl Default for ReferenceShards {
    fn default() -> Self {
        Self {
            shards: (0..REFERENCE_SHARDS)
                .map(|_| tokio::sync::Mutex::new(Some(ReferencedFiles::default())))
                .collect(),
        }
    }
}

impl ReferenceShards {
    /// Merges one manifest's references, starting at shard `first` so that
    /// concurrent merges start apart.
    async fn merge(&self, parts: Vec<ShardFiles>, first: usize) -> Result<()> {
        let mut parts: Vec<Option<ShardFiles>> = parts.into_iter().map(Some).collect();
        for offset in 0..REFERENCE_SHARDS {
            let index = (first + offset) % REFERENCE_SHARDS;
            let Some(part) = parts[index].take().filter(|part| part.len() > 0) else {
                continue;
            };
            let mut slot = self.shards[index].lock().await;
            let mut files = slot.take().ok_or_else(lost_shard)?;
            let files = on_cpu_if(part.len() >= MIN_PATHS_ON_CPU, move || {
                part.merge_into(&mut files);
                Ok(files)
            })
            .await?;
            *slot = Some(files);
        }
        Ok(())
    }

    fn fold_into(self, into: &mut ReferencedFiles) -> Result<()> {
        for shard in self.shards {
            into.extend(shard.into_inner().ok_or_else(lost_shard)?);
        }
        Ok(())
    }
}

fn lost_shard() -> Error {
    Error::internal("a cleanup reference shard was lost by an interrupted merge")
}

/// References recorded outside the inspection lock. They are only in the
/// inspection once folded into it.
#[derive(Default)]
pub(super) struct RecordedReferences {
    referenced: ReferenceShards,
    verified: ReferenceShards,
}

impl RecordedReferences {
    fn shards(&self, in_working_set: bool) -> &ReferenceShards {
        if in_working_set {
            &self.referenced
        } else {
            &self.verified
        }
    }

    fn fold_into(self, inspection: &mut CleanupInspection) -> Result<()> {
        self.referenced
            .fold_into(&mut inspection.referenced_files)?;
        self.verified.fold_into(&mut inspection.verified_files)
    }
}

fn union<T: Eq + Hash>(into: &mut HashSet<T>, mut other: HashSet<T>) {
    if into.len() < other.len() {
        std::mem::swap(into, &mut other);
    }
    into.extend(other);
}

fn union_max(into: &mut HashMap<Path, u64>, mut other: HashMap<Path, u64>) {
    if into.len() < other.len() {
        std::mem::swap(into, &mut other);
    }
    for (path, size) in other {
        let known = into.entry(path).or_default();
        *known = (*known).max(size);
    }
}

impl ReferencedFiles {
    fn extend(&mut self, other: Self) {
        let Self {
            data_paths,
            sidecar_owners,
            delete_paths,
            tx_paths,
            index_uuids,
            group_index_uuids,
            group_paths_by_base,
            group_paths,
            base_references_complete,
            frag_reuse_map_ids,
        } = other;
        union_max(&mut self.data_paths, data_paths);
        union(&mut self.sidecar_owners, sidecar_owners);
        union(&mut self.delete_paths, delete_paths);
        union(&mut self.tx_paths, tx_paths);
        union(&mut self.index_uuids, index_uuids);
        union(&mut self.group_paths, group_paths);
        for (base_id, paths) in group_paths_by_base {
            union(self.group_paths_by_base.entry(base_id).or_default(), paths);
        }
        for (base_id, uuids) in group_index_uuids {
            union(self.group_index_uuids.entry(base_id).or_default(), uuids);
        }
        self.base_references_complete |= base_references_complete;
        union(&mut self.frag_reuse_map_ids, frag_reuse_map_ids);
    }
}

/// Tagged FRI entries whose row-map references cleanup resolves.
pub(super) fn is_tagged_frag_reuse_index(summary: &IndexSummary) -> bool {
    summary.name == lance_index::frag_reuse::FRAG_REUSE_INDEX_NAME && summary.index_version != 0
}

/// Entries whose complete metadata cleanup needs later.
///
/// On the legacy layout only the system indexes cleanup decodes later need the
/// full metadata. On the column-group layout an entry whose summary does not
/// carry the complete content identity (owner, base, files and their digests)
/// is decoded in full: a missing summary field must never be read as "this
/// segment has no digest", which would let a digest-less entry pass as legacy.
pub(super) fn needs_full_index_metadata(summary: &IndexSummary, column_group_layout: bool) -> bool {
    is_tagged_frag_reuse_index(summary)
        || summary.name == lance_table::system_index::mem_wal::MEM_WAL_INDEX_NAME
        || (column_group_layout && !summary.has_content_identity())
}

/// A manifest read for cleanup, with its share of the manifest budget if one
/// was requested.
pub(super) type CleanupManifest = (Manifest, Vec<ManifestIndex>, Option<OwnedSemaphorePermit>);

/// Reassemble `manifest`'s column-group references on their registered bases.
///
/// Root-resident groups are read from the listed `storage`/`base` (which may
/// be a branch root); groups on a registered base use `table_storage` so their
/// store binding (credentials, wrappers, registered base stores) matches data
/// file access. A grouped manifest that needs base bindings without them fails
/// closed instead of reading a group object from the wrong directory.
///
/// Group objects are always read in full, so cleanup keeps their owner, base
/// and digest identity instead of a lossy summary. On the column-group layout
/// the group objects must already form one UUID namespace.
async fn reassemble_cleanup_groups(
    storage: &Storage,
    base: &Path,
    manifest: Manifest,
    table_storage: Option<&TableStorage>,
) -> Result<(Manifest, Vec<IndexMetadata>)> {
    if manifest.column_manifests.is_empty() {
        return Ok((manifest, Vec::new()));
    }
    let definitions = manifest.effective_column_groups()?;
    let base_by_group: HashMap<u32, Option<u32>> = definitions
        .iter()
        .map(|definition| (definition.group_id, definition.base_id))
        .collect();
    let mut groups = Vec::with_capacity(manifest.column_manifests.len());
    for reference in &manifest.column_manifests {
        let base_id = base_by_group
            .get(&reference.group_id)
            .copied()
            .ok_or_else(|| {
                Error::invalid_input(format!(
                    "column group {} has no definition to resolve its data base",
                    reference.group_id
                ))
            })?;
        let (store, group_path): (Arc<Storage>, Path) = match base_id {
            Some(_) => {
                let Some(table_storage) = table_storage else {
                    return Err(Error::not_supported_source(
                        "cleanup cannot resolve a column-group object on a registered base \
                         without the dataset's storage bindings"
                            .into(),
                    ));
                };
                table_storage
                    .group_manifest_location(&manifest, reference)
                    .await?
            }
            None => (
                Arc::new(storage.clone()),
                resolve_column_manifest_path(base, reference.manifest_path.as_str()),
            ),
        };
        groups.push(
            read_column_manifest_checked(
                store.as_ref(),
                &group_path,
                &reference.manifest_path,
                reference.manifest_size,
            )
            .await?,
        );
    }
    let group_indices: Vec<IndexMetadata> = groups
        .iter()
        .flat_map(|group| group.indices.iter().cloned())
        .collect();
    if manifest.has_column_groups() {
        validate_group_index_listing(&group_indices)?;
    }
    let manifest = manifest.reassemble_column_groups(&groups)?;
    Ok((manifest, group_indices))
}

async fn read_cleanup_manifest(
    storage: &Storage,
    location: &ManifestLocation,
    base: &Path,
    include_indexes: bool,
    table_storage: Option<&TableStorage>,
    budget: Option<&ManifestBudget>,
) -> Result<CleanupManifest> {
    telemetry::record_manifest_open();
    let encoded = read_encoded_manifest(storage, &location.path, location.size).await?;
    let (decoded_manifest, permit_opt) = match budget {
        Some(budget) => {
            let message_len = encoded.message_len();
            let permit = budget.acquire(message_len).await?;
            let heavy = message_len >= MIN_MANIFEST_BYTES_ON_CPU;
            let (manifest, permit) =
                decode_on_cpu_with_permit(heavy, permit, move || encoded.decode()).await?;
            (manifest, Some(permit))
        }
        None => (encoded.decode()?, None),
    };
    let _permit = permit_opt;
    let manifest = decoded_manifest;
    let (manifest, group_indices) =
        reassemble_cleanup_groups(storage, base, manifest, table_storage).await?;
    ensure_can_read_manifest(&manifest)?;
    let indexes = if include_indexes {
        ensure_can_write_manifest(&manifest)?;
        let column_group_layout = manifest.has_column_groups();
        let indexes = read_manifest_indexes_selective(storage, location, &manifest, |summary| {
            needs_full_index_metadata(summary, column_group_layout)
        })
        .await?;
        if column_group_layout {
            // The root index section and the group objects share one segment
            // namespace; cleanup reads the root section selectively, so the
            // rule is checked from the summaries here. A duplicate entry can
            // never be silently dropped from the protected set or picked over
            // the other, and a permitted root+group mirror must agree on the
            // recorded content digest and file digests.
            validate_root_and_group_index_listing(
                indexes.iter().map(|entry| entry.summary.clone()),
                &group_indices,
            )?;
        }
        indexes
    } else {
        Vec::new()
    };
    Ok((manifest, indexes, _permit))
}

/// Reads the manifest listed at `location` under `base` and its index section,
/// returning the location actually read. A detached version's staging copy is
/// deleted once the commit is finalized, after it is copied to the canonical path,
/// so a staging copy that is gone when read is retried at the canonical path.
///
/// With a `budget`, a large manifest is decoded on the CPU pool once fetched,
/// holding its share of the budget until the caller drops the permit.
pub(super) async fn read_listed_manifest(
    storage: &Storage,
    location: ManifestLocation,
    base: &Path,
    include_indexes: bool,
    table_storage: Option<&TableStorage>,
    budget: Option<&ManifestBudget>,
) -> (ManifestLocation, Result<CleanupManifest>) {
    let canonical = ManifestNamingScheme::V2.manifest_path(base, location.version);
    match read_cleanup_manifest(
        storage,
        &location,
        base,
        include_indexes,
        table_storage,
        budget,
    )
    .await
    {
        Err(error)
            if is_detached_version(location.version)
                && location.path.extension() != Some("manifest")
                && error.is_not_found() =>
        {
            let location = ManifestLocation {
                path: canonical,
                size: None,
                e_tag: None,
                ..location
            };
            let read = read_cleanup_manifest(
                storage,
                &location,
                base,
                include_indexes,
                table_storage,
                budget,
            )
            .await;
            (location, read)
        }
        read => (location, read),
    }
}

impl CleanupInspection {
    fn expire_manifest(&mut self, mut location: ManifestLocation) {
        if let Some(identity) = location.identity.take() {
            self.retired_records.insert(location.version, identity);
        }
        self.old_manifests.insert(
            location.path.clone(),
            ExpiredManifest {
                version: location.version,
                size_bytes: location.size,
                cache_location: Some(location),
            },
        );
    }
}

impl<'a> CleanupTask<'a> {
    pub(super) async fn read_retention_version(&self, version: u64) -> Result<Manifest> {
        let state = &self.dataset.table_state;
        let location = state
            .commit_handler
            .resolve_cleanup_location(&state.base, Some(version), &state.storage)
            .await?;
        telemetry::record_manifest_open();
        // Retention versions can still be grouped (tags, retained snapshots);
        // a plain root read would refuse them or hide grouped data files.
        let table_storage = state.to_storage();
        let manifest = match read_manifest_with_groups_on_bases(
            &state.storage,
            &location.path,
            &state.base,
            location.size,
            &table_storage,
        )
        .await
        {
            // A finalizer can move a registered staging object while we read it.
            // Its disappearance does not prove that the version expired.
            Err(error) if error.is_not_found() && location.path.extension() != Some("manifest") => {
                return Err(Error::Cleanup {
                    message: format!(
                        "Cannot verify staging manifest {} for version {version}",
                        location.path
                    ),
                });
            }
            result => result?.manifest,
        };
        ensure_can_read_manifest(&manifest)?;
        Ok(manifest)
    }

    /// The commit `KeepOne` ages are measured from.
    pub(super) async fn resolve_thinning_anchor(&self) -> Result<ThinningAnchor> {
        // Other readers can use a durable hint even when this process disables it.
        let hinted_version = if !self.dataset.table_state.storage.list_is_lexically_ordered {
            read_version_hint(
                &self.dataset.table_state.storage,
                &self.dataset.table_state.base,
            )
            .await?
        } else {
            None
        };
        let hinted_manifest = if let Some(version) = hinted_version {
            match self.read_retention_version(version).await {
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

    /// `verification_threshold` is the run's cutoff for deleting files without
    /// proof that a removed version owned them. `None` reads every expired manifest.
    #[instrument(target = "lance::dataset::cleanup", level = "debug", skip_all)]
    pub(super) async fn process_manifests(
        &'a self,
        expiry: &VersionExpiry,
        verification_threshold: Option<DateTime<Utc>>,
        inspection: CleanupInspection,
    ) -> Result<CleanupInspection> {
        let inspection = Mutex::new(inspection);
        let survivors = Mutex::new(ThinningSurvivors::default());
        let recorded = RecordedReferences::default();
        let branch = self.dataset.manifest.branch.as_deref();
        self.manifest_locations(&self.dataset.table_state.base, branch)
            .try_filter(|location| future::ready(!self.ignored_manifests.contains(&location.path)))
            .try_for_each_concurrent(
                self.dataset.table_state.storage.io_parallelism(),
                |location| {
                    let (inspection, survivors, recorded) = (&inspection, &survivors, &recorded);
                    async move {
                        let version = location.version;
                        if let Some(candidate) = self
                            .process_manifest_file_into(
                                location,
                                inspection,
                                expiry,
                                verification_threshold,
                                false,
                                recorded,
                            )
                            .await?
                        {
                            survivors.lock().unwrap().offer(candidate, version);
                        }
                        Ok(())
                    }
                },
            )
            .await?;
        if !inspection.lock().unwrap().verified_read_version {
            return Err(invalid_cleanup_snapshot(self.dataset));
        }
        self.dataset.table_view().ensure_branch_exists().await?;
        // Keep every copy of a winning version. Either the registered staging
        // object or the canonical copy can finish its read first.
        let winners: HashSet<_> = survivors.into_inner().unwrap().into_survivors().collect();
        let mut retained = Vec::new();
        if !winners.is_empty() {
            let inspection = inspection.lock().unwrap();
            for expired in inspection.old_manifests.values() {
                if winners.contains(&expired.version) {
                    let location = expired.cache_location.as_ref().ok_or_else(|| {
                        Error::internal("Missing local manifest location for thinning")
                    })?;
                    retained.push(location.clone());
                }
            }
        }
        stream::iter(retained.into_iter().map(Ok))
            .try_for_each_concurrent(
                self.dataset.table_state.storage.io_parallelism(),
                |location| {
                    let (inspection, recorded) = (&inspection, &recorded);
                    async move {
                        self.process_manifest_file_into(
                            location,
                            inspection,
                            expiry,
                            verification_threshold,
                            true,
                            recorded,
                        )
                        .await
                        .map(|_| ())
                    }
                },
            )
            .await?;
        if self.fast_path {
            self.scan_column_plan(&inspection).await?;
        }
        let mut inspection = inspection.into_inner().unwrap();
        recorded.fold_into(&mut inspection)?;
        Ok(inspection)
    }

    /// The manifests under `base`, detached ones included. A detached version is
    /// outside the version history, so it never expires, but whoever committed it
    /// can still check it out.
    pub(super) fn manifest_locations<'b>(
        &'b self,
        base: &'b Path,
        branch: Option<&str>,
    ) -> stream::BoxStream<'b, Result<ManifestLocation>> {
        let commit_handler = &self.dataset.table_state.commit_handler;
        let storage = &self.dataset.table_state.storage;
        // A staging copy of a detached manifest shares its name prefix and is deleted
        // once the commit is finalized. It is the version's manifest only while the
        // commit handler names it, as when the copy to the canonical path failed.
        // If the handler no longer names a listed copy, the version may have been
        // finalized after the listing passed its canonical path, so that path is
        // read if it exists.
        let detached = commit_handler
            .list_detached_manifest_locations(base, storage)
            .try_filter_map(move |location| async move {
                let canonical = ManifestNamingScheme::V2.manifest_path(base, location.version);
                if location.path == canonical
                    || commit_handler
                        .is_manifest_path_authoritative(
                            base,
                            location.version,
                            &location.path,
                            storage.as_ref(),
                        )
                        .await?
                {
                    return Ok(Some(location));
                }
                Ok(storage
                    .exists(&canonical)
                    .await?
                    .then_some(ManifestLocation {
                        path: canonical,
                        size: None,
                        e_tag: None,
                        ..location
                    }))
            });
        // Distributed discovery already reconciles the physical listing.
        let attached = if matches!(self.action, super::CleanupAction::DistributedScan) {
            commit_handler.list_manifest_locations(base, storage, false)
        } else {
            commit_handler.list_cleanup_manifests(base, storage)
        };
        let listed = attached.chain(detached).boxed();
        self.tags.include_manifests(branch, listed)
    }

    /// Processes one manifest and folds its files into `inspection` right away.
    pub(super) async fn process_manifest_file(
        &self,
        location: ManifestLocation,
        inspection: &Mutex<CleanupInspection>,
        expiry: &VersionExpiry,
        verification_threshold: Option<DateTime<Utc>>,
        retain_bucket_survivor: bool,
    ) -> Result<Option<ThinningCandidate>> {
        let recorded = RecordedReferences::default();
        let candidate = self
            .process_manifest_file_into(
                location,
                inspection,
                expiry,
                verification_threshold,
                retain_bucket_survivor,
                &recorded,
            )
            .await?;
        recorded.fold_into(&mut inspection.lock().unwrap())?;
        Ok(candidate)
    }

    /// Returns the thinning candidate when the manifest expires unless it
    /// survives its bucket. The files the manifest references go to `recorded`,
    /// and are only in `inspection` once `recorded` is folded into it.
    async fn process_manifest_file_into(
        &self,
        location: ManifestLocation,
        inspection: &Mutex<CleanupInspection>,
        expiry: &VersionExpiry,
        verification_threshold: Option<DateTime<Utc>>,
        retain_bucket_survivor: bool,
        recorded: &RecordedReferences,
    ) -> Result<Option<ThinningCandidate>> {
        // Reading an expired manifest only ever produced `verified_files`, the evidence
        // that a file came from a version we are deleting. `delete_unverified` says that
        // evidence is not required, so there is nothing left to learn from the read: the
        // path, version, size and store identity all come from the listing.
        //
        // Without `delete_unverified`, the evidence is equally unneeded for a manifest
        // the listing shows was written before the verification threshold: the files it
        // references were written before it, so the delete phase already treats them as
        // old enough to delete unverified. Write time alone never proves expiry, which
        // still comes from the version. The fast path deletes data files only on that
        // evidence, so it always reads.
        //
        // This is the whole cost on a table that has accumulated versions faster than it
        // cleaned them, where almost every manifest is expired. Retained branch roots
        // must also be read so all of their files join the working set.
        //
        // Unverified deletion waives proof of ownership, never validation of
        // Managed URIs. A cascade preview must also inspect historical snapshots
        // independently of the current schema and feature flags.
        let validate_managed = self.dataset.manifest.has_managed_blobs()
            || matches!(
                self.action,
                super::CleanupAction::CascadePreflight | super::CleanupAction::DistributedScan
            );
        // Old column-group manifests and data-only base objects are only
        // deletable with proof from the expired manifests that referenced
        // them. Skipping the read would hide the group references and index
        // UUIDs that separate base index directories from data and sidecars.
        let needs_group_reference_evidence =
            manifest_uses_column_groups_or_bases(&self.dataset.manifest);
        let written_before_threshold = location
            .last_modified
            .zip(verification_threshold)
            .is_some_and(|(written, threshold)| written < threshold);
        if (self.policy.delete_unverified || (written_before_threshold && !self.fast_path))
            && !validate_managed
            && !needs_group_reference_evidence
            && expiry.is_expired_by_version(location.version)
        {
            let mut inspection = inspection.lock().unwrap();
            inspection.expire_manifest(location);
            // The commit time stays unknown. `delete_unverified` lists without a cutoff,
            // and otherwise the cutoff is never earlier than the verification threshold,
            // which this manifest's files predate.
            telemetry::record_manifest("skipped");
            return Ok(None);
        }

        // TODO: We can't cleanup invalid manifests.  There is no way to distinguish
        // between an invalid manifest and a temporary I/O error.  It's also not safe
        // to ignore a manifest error because if it is a temporary I/O error and we
        // ignore it then we might delete valid data files thinking they are not
        // referenced.

        let tagged = expiry.is_tagged(location.version);
        let storage = self.dataset.table_state.to_storage();
        let (location, manifest_and_indexes) = read_listed_manifest(
            &self.dataset.table_state.storage,
            location,
            &self.dataset.table_state.base,
            true,
            Some(&storage),
            Some(&self.manifest_budget),
        )
        .await;
        let (manifest, indexes, _permit) = match manifest_and_indexes {
            Ok(manifest_and_indexes) => manifest_and_indexes,
            // A distributed worker cannot distinguish concurrent removal from a
            // transiently invisible live snapshot. Never certify an empty scan.
            Err(error) if matches!(self.action, super::CleanupAction::DistributedScan) => {
                return Err(error);
            }
            Err(error)
                if is_removed_detached_version(
                    &self.dataset.table_state.storage,
                    &location,
                    &self.dataset.table_state.base,
                    &error,
                )
                .await =>
            {
                debug!(target: "lance::dataset::cleanup",
                    manifest_version = location.version,
                    manifest_path = %location.path,
                    "Skipping detached manifest removed after it was listed"
                );
                telemetry::record_manifest("skipped");
                return Ok(None);
            }
            Err(error)
                if location.version < self.read_version
                    && location.path.extension() == Some("manifest")
                    && !tagged
                    && error.is_not_found() =>
            {
                // A NotFound may come from the old manifest itself (removed by a
                // concurrent cleanup) or from an object it references, such as a
                // column-group manifest. Only the former is safe to skip: when
                // the manifest still exists its references could not be
                // collected, so abort instead of treating them as unreferenced.
                let manifest_removed = matches!(
                    self.dataset
                        .table_state
                        .storage
                        .exists(&location.path)
                        .await,
                    Ok(false)
                );
                if !manifest_removed {
                    return Err(error);
                }
                // Another cleanup may remove an old manifest after this cleanup lists it.
                // The current manifest is never safe to skip because it anchors our snapshot.
                debug!(target: "lance::dataset::cleanup",
                    manifest_version = location.version,
                    read_version = self.read_version,
                    manifest_path = %location.path,
                    "Skipping old manifest removed by concurrent cleanup"
                );
                // Its record may still be there if that cleanup stopped early.
                if !self.fast_path
                    && let Some(identity) = location.identity
                {
                    inspection
                        .lock()
                        .unwrap()
                        .retired_records
                        .insert(location.version, identity);
                }
                telemetry::record_manifest("skipped");
                return Ok(None);
            }
            Err(error) => return Err(error),
        };
        // A distributed worker only knows the references the protocol
        // transports. Refuse to scan a grouped/base manifest instead of
        // letting its group objects become deletion candidates.
        if matches!(self.action, CleanupAction::DistributedScan)
            && manifest_uses_column_groups_or_bases(&manifest)
        {
            return Err(Error::not_supported(format!(
                "Distributed cleanup encountered manifest version {} with column groups or data-only base paths; base object references are not transported by the distributed protocol. No objects were deleted",
                manifest.version
            )));
        }
        telemetry::record_manifest("read");
        telemetry::record_indexes(indexes.len());
        if location.version == self.read_version
            && check_cleanup_snapshot(self.dataset, &location, Some(&manifest)).await?
        {
            inspection.lock().unwrap().verified_read_version = true;
        }
        let manifest = Arc::new(manifest);
        if (tagged || matches!(self.action, super::CleanupAction::DistributedScan))
            && (manifest.version != location.version
                || manifest.branch != self.dataset.manifest.branch)
        {
            return Err(Error::invalid_input(format!(
                "{} manifest {} on {:?} expected version {}, found {:?} version {}",
                if tagged { "Tagged" } else { "Planned" },
                location.path,
                self.dataset.manifest.branch,
                location.version,
                manifest.branch,
                manifest.version
            )));
        }
        let is_detached = is_detached_version(manifest.version);
        let verdict = expiry.classify(manifest.version, manifest.timestamp());
        let in_working_set = retain_bucket_survivor || verdict.is_retained();
        if manifest.has_managed_blobs() {
            if self.fast_path {
                inspection.lock().unwrap().column_plan.add(
                    &self.dataset.table_state.base,
                    &manifest,
                    &location,
                    in_working_set,
                    None,
                )?;
            } else {
                self.inspect_manifest_blobs(&manifest, &location, in_working_set, inspection)
                    .await?;
            }
        }
        let mut base_data = self.base_data_references(&manifest, in_working_set).await?;
        let skip_local_data_gc = base_data.skip_local_data_gc;
        let local_external_data = std::mem::take(&mut base_data.local_external_data);
        let version = manifest.version;
        let commit_ts = manifest.timestamp();
        // Load group-owned index UUIDs for expired manifests too: they are the
        // evidence that a base index directory belonged to a finished commit
        // rather than an in-progress write, mirroring root index metadata.
        let group_index_uuids = self
            .load_group_index_uuids(&manifest, in_working_set)
            .await?;
        let base = self.dataset.table_state.base.clone();
        let store = Arc::clone(&self.dataset.table_state.storage);
        // The closure holds the last reference, so the CPU pool also pays for
        // dropping the manifest, which is not cheap for a large one.
        let parts = on_cpu_if(
            manifest.fragments.len() >= MIN_FRAGMENTS_ON_CPU,
            move || manifest_references(&manifest, &base_data, &base, &store),
        )
        .await?;
        recorded
            .shards(in_working_set)
            .merge(parts, version as usize % REFERENCE_SHARDS)
            .await?;
        let mut inspection = inspection.lock().unwrap();

        // Track tagged old versions in case we want to return a `CleanupError` later.
        if verdict == ExpiryVerdict::TaggedOld {
            inspection.tagged_old_versions.insert(version);
        }

        inspection.skip_local_data_gc |= skip_local_data_gc;
        inspection.retain_external_local_data(local_external_data);
        // Only a manifest newer than the inspected snapshot can name a MemWAL
        // that is still accepting writes. An older one with a different
        // `dir_id` belongs to a replaced or removed MemWAL, which can take no
        // new writes because `check_mem_wal_dir_id` rejects commits built for it.
        let check_mem_wal = version > self.read_version && !is_detached_version(version);
        Self::process_manifest(
            version,
            &indexes,
            &group_index_uuids,
            in_working_set,
            check_mem_wal,
            &mut inspection,
        )?;
        if !in_working_set {
            inspection.expire_manifest(ManifestLocation {
                version,
                ..location
            });
            match inspection.latest_deleted_manifest_time {
                Some(ts) if commit_ts <= ts => {}
                _ => inspection.latest_deleted_manifest_time = Some(commit_ts),
            }
        } else {
            if retain_bucket_survivor {
                inspection.old_manifests.remove(&location.path);
                inspection.retired_records.remove(&version);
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

    /// Collect the index directories a manifest's group objects protect.
    ///
    /// Group objects are always read in full (`read_column_manifest_checked`),
    /// so each entry's owner, base and content digest are available and its
    /// directory is routed by the recorded base: root `_indices/<uuid>` for
    /// `base_id = None`, `<base>/<uuid>` for a base. A digest-less legacy entry
    /// is still protected by its UUID; the digest is not needed to find its
    /// directory. Reference collection never trusts a lossy summary for group
    /// objects.
    async fn load_group_index_uuids(
        &self,
        manifest: &Manifest,
        in_working_set: bool,
    ) -> Result<GroupIndexReferences> {
        let mut refs = GroupIndexReferences::default();
        let storage = self.dataset.table_state.to_storage();
        for reference in &manifest.column_manifests {
            let (store, path) = storage.group_manifest_location(manifest, reference).await?;
            let group = match read_column_manifest_checked(
                store.as_ref(),
                &path,
                &reference.manifest_path,
                reference.manifest_size,
            )
            .await
            {
                Ok(group) => group,
                // A group object of a retained/tagged/current manifest is part
                // of the live state: its index references cannot be collected
                // when the object is missing, and deleting candidates without
                // them could remove a live index. Fail closed.
                Err(error) if in_working_set => {
                    let message = format!(
                        "cannot verify the column-group index references of retained manifest \
                         version {}: group {} object at '{}' is missing or unreadable: {error}",
                        manifest.version, reference.group_id, path
                    );
                    return Err(if error.is_not_found() {
                        Error::not_found(message)
                    } else {
                        Error::corrupt_file(path.clone(), message)
                    });
                }
                // An expired manifest's group object may already have been
                // removed. Its index directories then lack manifest evidence
                // and fall back to the unverified age/delete_unverified rule
                // instead of being treated as referenced. Mark the base so a
                // default cleanup does not sweep unknown directories on it as
                // if the missing object proved them unreferenced.
                Err(error) if error.is_not_found() => {
                    match manifest.group_base_id(reference.group_id)? {
                        Some(base_id) => {
                            refs.incomplete_bases.insert(base_id);
                        }
                        None => refs.incomplete_root = true,
                    }
                    continue;
                }
                Err(error) => return Err(error),
            };
            for index in group.indices {
                let uuid = index.uuid.to_string();
                match index.base_id {
                    Some(base_id) => {
                        refs.by_base.entry(base_id).or_default().insert(uuid);
                    }
                    // A group-owned index at the dataset root (a root group, or
                    // the Q4 intermediate version before its relocation commit)
                    // is stored under root `_indices/<uuid>` and is protected by
                    // the root index UUID set just like a root/global index.
                    None => {
                        refs.root.insert(uuid);
                    }
                }
            }
        }
        Ok(refs)
    }

    fn process_manifest(
        version: u64,
        indexes: &[ManifestIndex],
        group_index_uuids: &GroupIndexReferences,
        in_working_set: bool,
        check_mem_wal: bool,
        inspection: &mut CleanupInspection,
    ) -> Result<()> {
        // If this part of our working set then update referenced_files.  Otherwise, just mark the
        // file as verified.
        let referenced_files = if in_working_set {
            &mut inspection.referenced_files
        } else {
            &mut inspection.verified_files
        };

        // Missing group objects only arise for expired manifests here: a
        // retained manifest already failed closed in `load_group_index_uuids`.
        // Record the gap so unverified base/root index directories on those
        // bases are retained instead of being swept by age.
        if !in_working_set {
            if group_index_uuids.incomplete_root {
                inspection.group_index_evidence_incomplete_root = true;
            }
            inspection
                .group_index_evidence_incomplete_bases
                .extend(group_index_uuids.incomplete_bases.iter().copied());
        }

        // Root-resident group-owned indices have no root index section entry;
        // record them so the root `_indices` listing keeps their directories.
        referenced_files
            .index_uuids
            .extend(group_index_uuids.root.iter().cloned());
        for (base_id, uuids) in &group_index_uuids.by_base {
            referenced_files
                .group_index_uuids
                .entry(*base_id)
                .or_default()
                .extend(uuids.iter().cloned());
        }

        for index in indexes {
            // When the selective read fell back to full metadata (a tagged
            // fragment-reuse or MemWAL entry, or a column-group entry whose
            // summary lacked the content identity), route protection from that
            // authoritative entry so the fallback is not cosmetic. The summary
            // is the same proto entry, so this also covers any summary that
            // could not report owner/base itself.
            let base_id = index
                .metadata
                .as_ref()
                .map_or(index.summary.base_id, |metadata| metadata.base_id);
            let uuid_str = index.summary.uuid.to_string();
            match base_id {
                // A root/global segment relocated onto a registered base is
                // protected only on that base. Adding it to the root's global
                // UUID set would keep the old `_indices/<uuid>` directory (and
                // an old base copy) alive forever after the relocation.
                Some(base_id) => {
                    referenced_files
                        .group_index_uuids
                        .entry(base_id)
                        .or_default()
                        .insert(uuid_str);
                }
                None => {
                    referenced_files.index_uuids.insert(uuid_str);
                }
            }
        }

        // Tagged FRI entries are recorded for row-map reference resolution
        // (their content is decoded later, once per unique entry). A v0 entry
        // cannot reference row maps, so v0-only datasets record nothing.
        for index in indexes {
            if is_tagged_frag_reuse_index(&index.summary) {
                let metadata = index.metadata.as_ref().ok_or_else(|| {
                    Error::internal(format!(
                        "selective index read did not decode fragment reuse entry {}",
                        index.summary.uuid
                    ))
                })?;
                let entry = inspection
                    .frag_reuse_entries
                    .entry(index.summary.uuid)
                    .or_insert_with(|| (metadata.clone(), false));
                entry.1 |= in_working_set;
                if !is_detached_version(version) {
                    inspection
                        .attached_frag_reuse_entries
                        .insert(index.summary.uuid);
                }
            } else if in_working_set
                && check_mem_wal
                && !inspection.mem_wal_skip_blobs_orphan_gc
                && index.summary.name == lance_table::system_index::mem_wal::MEM_WAL_INDEX_NAME
                && !inspection
                    .verified_mem_wal_uuids
                    .contains(&index.summary.uuid)
            {
                if super::mem_wal::MemWalBlobsGuard::check_retained_manifest_index(
                    inspection.inspected_mem_wal_dir_id.as_deref(),
                    index,
                ) {
                    inspection.mem_wal_skip_blobs_orphan_gc = true;
                } else {
                    inspection.verified_mem_wal_uuids.insert(index.summary.uuid);
                }
            }
        }
        Ok(())
    }

    async fn frag_reuse_resolve_concurrency(
        &self,
        entries: &[(uuid::Uuid, (lance_table::format::IndexMetadata, bool))],
    ) -> usize {
        if entries.len() <= 1 {
            return 1;
        }
        let mut cap = self.dataset.table_state.storage.io_parallelism().max(1);
        let mut seen_bases = HashSet::new();
        for (_, (entry, _)) in entries {
            let Some(base_id) = entry.base_id else {
                continue;
            };
            if !seen_bases.insert(base_id) {
                continue;
            }
            match self.dataset.storage(Some(base_id)).await {
                Ok(store) => {
                    cap = cap.min(store.io_parallelism().max(1));
                }
                Err(_) => {
                    // Defer resolution errors to the per-entry loop: inline entries
                    // never open their base store, and detached NotFound entries skip.
                    return 1;
                }
            }
        }
        cap.min(entries.len()).max(1)
    }

    #[instrument(
        target = "lance::dataset::cleanup",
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
    pub(super) async fn resolve_frag_reuse_map_ids(
        &self,
        inspection: &mut CleanupInspection,
    ) -> bool {
        let mut entries: Vec<_> = std::mem::take(&mut inspection.frag_reuse_entries)
            .into_iter()
            .collect();
        entries.sort_unstable_by_key(|(uuid, _)| *uuid.as_bytes());
        let cap = self.frag_reuse_resolve_concurrency(&entries).await;
        let mut resolutions = stream::iter(entries)
            .map(|(uuid, (entry, in_working_set))| async move {
                let map_ids = async {
                    let content =
                        crate::index::frag_reuse::load_raw_frag_reuse_content(self.dataset, &entry)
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
                            .filter_map(|transition| match transition.mapping() {
                                lance_table::system_index::frag_reuse::ledger::Mapping::StablePartition(
                                    partition,
                                ) => Some(partition.map_id.clone()),
                                _ => None,
                            })
                            .collect(),
                    )
                }
                .await;
                (uuid, in_working_set, map_ids)
            })
            .buffered(cap);
        while let Some((uuid, in_working_set, map_ids)) = resolutions.next().await {
            match map_ids {
                Ok(map_ids) => {
                    let target = if in_working_set {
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
                        && !inspection.attached_frag_reuse_entries.contains(&uuid) =>
                {
                    warn!(target: "lance::dataset::cleanup",
                        entry_uuid = %uuid,
                        error = %error,
                        "Skipping a fragment reuse index entry of detached versions whose \
                         content is missing"
                    );
                }
                Err(error) => {
                    warn!(target: "lance::dataset::cleanup",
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use lance_core::datatypes::Schema;
    use lance_table::format::{
        DataFile, DataStorageFormat, DeletionFile, DeletionFileType, Fragment,
    };
    use std::time::Duration;
    use tokio::time::timeout;

    fn data_path(prefix: &str, i: usize) -> Path {
        Path::from(format!("data/{prefix}-{i}.lance"))
    }

    // Enough paths in shard 0 to merge on the CPU pool, a few inline in the others.
    fn data_paths(prefix: &str) -> HashMap<Path, u64> {
        let shard_zero = (0..)
            .map(|i| data_path(prefix, i))
            .filter(|path| shard_of(path) == 0)
            .take(MIN_PATHS_ON_CPU * 2);
        (0..REFERENCE_SHARDS * 4)
            .map(|i| data_path(prefix, i))
            .chain(shard_zero)
            .enumerate()
            .map(|(i, path)| (path, i as u64))
            .collect()
    }

    fn split(files: ReferencedFiles) -> Vec<ShardFiles> {
        let mut sharded = ShardedFiles::default();
        files
            .data_paths
            .into_iter()
            .for_each(|(path, size)| sharded.data_path(path, size));
        for path in files.delete_paths {
            sharded.shard(&path).delete_paths.push(path);
        }
        for path in files.tx_paths {
            sharded.shard(&path).tx_paths.push(path);
        }
        sharded.shards
    }

    #[test]
    fn manifest_references_cover_every_kind() {
        let mut fragment = Fragment::new(0);
        fragment.files.push(DataFile::new_legacy_from_fields(
            "nested/a.lance",
            vec![0],
            None,
        ));
        let deletion = DeletionFile {
            read_version: 1,
            id: 2,
            file_type: DeletionFileType::Array,
            num_deleted_rows: None,
            base_id: None,
            path: None,
            inline: None,
        };
        fragment.deletion_file = Some(deletion.clone());
        let mut manifest = Manifest::new(
            Schema::default(),
            Arc::new(vec![fragment]),
            DataStorageFormat::default(),
            Default::default(),
        );
        manifest.transaction_file = Some("1-a.txn".to_string());
        let base = Path::from("table");
        let store = Storage::memory();

        let mut files = ReferencedFiles::default();
        let shards =
            manifest_references(&manifest, &BaseDataReferences::default(), &base, &store).unwrap();
        for shard in shards {
            shard.merge_into(&mut files);
        }
        assert_eq!(
            files.data_paths,
            HashMap::from([(
                DataFile::resolve_path(Path::from("data"), "nested/a.lance", &store),
                0
            )])
        );
        assert_eq!(
            files.sidecar_owners,
            HashSet::from([Path::from("data/a.lance")])
        );
        assert_eq!(
            files.delete_paths,
            HashSet::from([remove_prefix(
                &deletion_file_path(&base, 0, &deletion),
                &base
            )])
        );
        assert_eq!(
            files.tx_paths,
            HashSet::from([Path::from("_transactions/1-a.txn")])
        );
    }

    #[tokio::test]
    async fn shards_hold_the_union_of_concurrent_merges() {
        let shards = ReferenceShards::default();
        let a = data_paths("a");
        let b = data_paths("b");
        let first = ReferencedFiles {
            data_paths: a.clone(),
            delete_paths: HashSet::from([Path::from("_deletions/1.arrow")]),
            ..Default::default()
        };
        let second = ReferencedFiles {
            data_paths: a
                .iter()
                .step_by(2)
                .map(|(path, size)| (path.clone(), size + 10))
                .chain(b.clone())
                .collect(),
            tx_paths: HashSet::from([Path::from("_transactions/2.txn")]),
            ..Default::default()
        };
        futures::try_join!(
            shards.merge(split(first), 0),
            shards.merge(split(second), 0),
        )
        .unwrap();

        let existing = Path::from("data/existing.lance");
        let mut files = ReferencedFiles {
            data_paths: HashMap::from([(existing.clone(), 7)]),
            ..Default::default()
        };
        shards.fold_into(&mut files).unwrap();
        let mut expected = a.clone();
        for (path, size) in a.iter().step_by(2) {
            expected.insert(path.clone(), size + 10);
        }
        expected.extend(b);
        expected.insert(existing, 7);
        assert_eq!(files.data_paths, expected);
        assert_eq!(
            files.delete_paths,
            HashSet::from([Path::from("_deletions/1.arrow")])
        );
        assert_eq!(
            files.tx_paths,
            HashSet::from([Path::from("_transactions/2.txn")])
        );
    }

    #[tokio::test]
    async fn manifest_budget_admits_oversized_manifests_and_returns_permits() {
        let budget = ManifestBudget::new(1);
        let oversized = MANIFEST_BYTES_PER_CPU * 4;
        let wait = Duration::from_secs(5);
        let held = timeout(wait, budget.acquire(oversized))
            .await
            .unwrap()
            .unwrap();
        assert!(
            timeout(Duration::from_millis(20), budget.acquire(1))
                .await
                .is_err()
        );
        drop(held);
        for _ in 0..2 {
            drop(
                timeout(wait, budget.acquire(oversized))
                    .await
                    .unwrap()
                    .unwrap(),
            );
        }
    }

    #[tokio::test]
    async fn manifest_budget_permit_stays_held_until_cancelled_cpu_decode_finishes() {
        let budget = ManifestBudget::new(1);
        let permit = budget.acquire(MANIFEST_BYTES_PER_CPU).await.unwrap();
        let (started_tx, started_rx) = tokio::sync::oneshot::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let handle = tokio::spawn(async move {
            decode_on_cpu_with_permit(true, permit, move || {
                let _ = started_tx.send(());
                release_rx.recv().unwrap();
                Ok(())
            })
            .await
        });
        started_rx.await.unwrap();
        handle.abort();
        let _ = handle.await;
        assert!(
            timeout(Duration::from_millis(30), budget.acquire(1))
                .await
                .is_err(),
            "permit must stay held while the cancelled blocking decode is still running"
        );
        release_tx.send(()).unwrap();
        assert!(
            timeout(Duration::from_secs(5), budget.acquire(1))
                .await
                .is_ok(),
            "permit must be released once the blocking decode completes"
        );
    }

    #[tokio::test]
    async fn a_lost_shard_fails_instead_of_dropping_references() {
        let shards = ReferenceShards::default();
        let path = data_path("a", 0);
        shards.shards[shard_of(&path)].lock().await.take();
        let parts = split(ReferencedFiles {
            data_paths: HashMap::from([(path, 0)]),
            ..Default::default()
        });
        let lost = lost_shard().to_string();
        let err = shards.merge(parts, 0).await.unwrap_err();
        assert_eq!(err.to_string(), lost);
        let err = shards
            .fold_into(&mut ReferencedFiles::default())
            .unwrap_err();
        assert_eq!(err.to_string(), lost);
    }
}
