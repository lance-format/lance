// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Shared scans of managed blob references.

use super::{CleanupFile, CleanupFileKind, CleanupInspection, CleanupTask};
use crate::Dataset;
use futures::{StreamExt, TryStreamExt, stream};
use lance_core::datatypes::FieldId;
use lance_core::deepsize::DeepSizeOf;
use lance_core::{Error, Result};
use lance_file::version::ConcreteFileVersion;
use lance_io::scheduler::{ScanScheduler, SchedulerConfig};
use lance_io::storage::Path;
use lance_io::storage::Storage;
use lance_table::format::{Fragment, Manifest, is_detached_version};
use lance_table::io::commit::ManifestLocation;
use std::collections::{HashMap, HashSet, hash_map::Entry};
use std::fmt::Debug;
use std::future;
use std::sync::{Arc, Mutex};
use tracing::warn;

pub(super) type ManagedReferences = HashMap<(Option<u32>, String), u64>;

type Column = (Option<u32>, String, i32);
type BaseBindings = Arc<Vec<(u32, String, bool)>>;

fn base_bindings(manifest: &Manifest) -> BaseBindings {
    let mut bases = manifest
        .base_paths
        .iter()
        .map(|(id, base)| (*id, base.path.clone(), base.is_dataset_root))
        .collect::<Vec<_>>();
    bases.sort_unstable();
    Arc::new(bases)
}

#[derive(Debug, Hash, PartialEq, Eq)]
struct BoundColumn {
    root: Arc<Path>,
    bases: BaseBindings,
    column: Column,
}

// Base bindings are part of physical identity. Rebinding an implicit base
// changes the meaning of the same descriptor bytes.
#[derive(Debug, Default)]
pub(super) struct ColumnPlan {
    units: HashMap<BoundColumn, Representatives>,
    heap_bytes: usize,
    selections: usize,
    #[cfg(test)]
    pub(super) budget: Option<usize>,
}

const MAX_PLAN_BYTES: usize = 64 << 20;
const ARC_HEADER: usize = 2 * size_of::<usize>();

fn location_bytes(location: &ManifestLocation) -> usize {
    ARC_HEADER
        + size_of::<ManifestLocation>()
        + location.path.as_ref().len()
        + location.e_tag.as_ref().map_or(0, String::capacity)
        + location.identity.as_ref().map_or(0, String::capacity)
}

#[derive(Debug, Default)]
struct Representatives {
    lineage_source: Option<u64>,
    live: bool,
    locations: Vec<Arc<ManifestLocation>>,
}

impl Representatives {
    // The old allocation stays resident until the new one is populated.
    fn reserve_location(&mut self, available: usize) -> Option<usize> {
        let capacity = self.locations.capacity();
        if self.locations.len() < capacity {
            return Some(0);
        }
        let next = (capacity * 2).max(4);
        let slot = size_of::<Arc<ManifestLocation>>();
        if next * slot > available {
            return None;
        }
        self.locations.reserve_exact(next - capacity);
        Some((next - capacity) * slot)
    }
}

#[cfg(test)]
#[test]
fn representative_growth_checks_peak_before_reserving() {
    let location =
        Arc::new(ManifestLocation::from_external_path(1, "table/_versions/1.manifest").unwrap());
    let mut reps = Representatives {
        lineage_source: None,
        live: false,
        locations: vec![location; 4],
    };
    let slot = size_of::<Arc<ManifestLocation>>();
    assert_eq!(reps.reserve_location(8 * slot - 1), None);
    assert_eq!(reps.locations.capacity(), 4);
    assert_eq!(reps.reserve_location(8 * slot), Some(4 * slot));
}

struct PlannedColumn<'a> {
    key: &'a BoundColumn,
    location: &'a ManifestLocation,
    live: bool,
    index: usize,
    lineage_source: Option<u64>,
}

struct ScanSnapshot {
    dataset: Dataset,
    bases: BaseBindings,
    owner_base_ids: std::collections::BTreeSet<Option<u32>>,
    field_ids: Vec<FieldId>,
}

struct ResolvedColumn {
    lineage_source: Option<u64>,
    snapshot: Arc<ScanSnapshot>,
    fragment: Arc<lance_table_runtime::FileFragment>,
    file: lance_table::format::DataFile,
    id: FieldId,
    key: ManagedScanKey,
    retained: bool,
}

impl ScanSnapshot {
    async fn resolve(
        self: &Arc<Self>,
        fragment: Arc<lance_table_runtime::FileFragment>,
        file: lance_table::format::DataFile,
        id: FieldId,
        column: i32,
        retained: bool,
    ) -> Result<ResolvedColumn> {
        let (store, path) = self
            .dataset
            .table_view()
            .resolve_data_file_location(&file)
            .await?;
        let key = ManagedScanKey {
            store: DescriptorStore(store),
            data_dir: self.dataset.data_dir(),
            bases: self.bases.clone(),
            file: path,
            base_id: file.base_id,
            column,
        };
        Ok(ResolvedColumn {
            lineage_source: None,
            snapshot: self.clone(),
            fragment,
            file,
            id,
            key,
            retained,
        })
    }
}

impl ColumnPlan {
    fn limit(&self) -> usize {
        #[cfg(test)]
        if let Some(limit) = self.budget {
            return limit;
        }
        MAX_PLAN_BYTES
    }

    fn exhausted(limit: usize) -> Error {
        Error::Cleanup {
            message: format!(
                "Blob column plan exceeds {limit} bytes. Run cleanup with inventory or listings"
            ),
        }
    }

    fn scan_bytes(&self) -> usize {
        self.heap_bytes
            + Self::table_bytes(self.units.capacity())
            + self.selections * size_of::<PlannedColumn>()
            + self.units.len()
    }

    // Hash tables reserve one bucket in eight and one control byte per bucket.
    fn table_bytes(capacity: usize) -> usize {
        if capacity == 0 {
            return 0;
        }
        let buckets = (capacity + 1).next_power_of_two();
        buckets * (size_of::<(BoundColumn, Representatives)>() + 1) + 16
    }

    pub(super) fn add(
        &mut self,
        root: &Path,
        manifest: &Manifest,
        location: &ManifestLocation,
        retained: bool,
        lineage_source: Option<u64>,
    ) -> Result<()> {
        // This index must know the complete retained set before emitting any
        // payloads. Keep its ceiling independent of the sort run size, which
        // may be as small as one record.
        let limit = self.limit();
        let exhausted = || Self::exhausted(limit);
        let ids = lance_table_runtime::blob::blob_leaf_paths(&manifest.schema)
            .into_iter()
            .map(|(id, _)| id)
            .collect::<HashSet<_>>();
        if ids.is_empty() {
            return Ok(());
        }
        // Account for the lookup key even if every column is already live.
        let shared = 2 * ARC_HEADER
            + size_of::<Path>()
            + root.as_ref().len()
            + size_of::<Vec<(u32, String, bool)>>()
            + manifest
                .base_paths
                .values()
                .map(|base| size_of::<(u32, String, bool)>() + base.path.len())
                .sum::<usize>();
        let location_size = location_bytes(location);
        if self.heap_bytes + Self::table_bytes(self.units.capacity()) + shared + location_size
            > limit
        {
            return Err(exhausted());
        }
        self.heap_bytes += shared + location_size;
        let root = Arc::new(root.clone());
        let bases = base_bindings(manifest);
        let location = Arc::new(location.clone());
        let detached = is_detached_version(location.version);
        for fragment in manifest.fragments.iter() {
            let split = detached
                && fragment
                    .referenced_lance_files()
                    .filter(|file| file.fields.iter().any(|id| ids.contains(id)))
                    .nth(1)
                    .is_some();
            for file in fragment.referenced_lance_files() {
                if !matches!(
                    file.file_version()?,
                    ConcreteFileVersion::V2_2 | ConcreteFileVersion::V2_3
                ) {
                    continue;
                }
                for (slot, id) in file
                    .fields
                    .iter()
                    .enumerate()
                    .filter(|(_, id)| ids.contains(id))
                {
                    let column = physical_column(file, slot, *id)?;
                    let capacity = self.units.capacity();
                    let table = Self::table_bytes(capacity);
                    let growth = if self.units.len() == capacity {
                        Self::table_bytes((capacity * 2).max(3))
                    } else {
                        0
                    };
                    if self.heap_bytes + table + growth + file.path.len() > limit {
                        return Err(exhausted());
                    }
                    let key = BoundColumn {
                        root: root.clone(),
                        bases: bases.clone(),
                        column: (file.base_id, file.path.clone(), column),
                    };
                    let reps = match self.units.entry(key) {
                        Entry::Occupied(entry) => entry.into_mut(),
                        Entry::Vacant(entry) => {
                            self.heap_bytes += entry.key().column.1.capacity();
                            entry.insert(Representatives::default())
                        }
                    };
                    // A tagged snapshot can share an earlier untagged representative.
                    reps.lineage_source = reps.lineage_source.or(lineage_source);
                    // A detached fragment with siblings needs its own all-missing
                    // check. Two such fragments can have different surviving siblings.
                    if reps.live
                        && (!retained
                            || !is_detached_version(reps.locations[0].version)
                            || (detached && !split))
                    {
                        continue;
                    }
                    if retained && (!reps.live || !detached) {
                        self.selections -= reps.locations.len();
                        for old in reps.locations.drain(..) {
                            if Arc::strong_count(&old) == 1 {
                                self.heap_bytes -= location_bytes(&old);
                            }
                        }
                        reps.live = true;
                    }
                    let resident = self.heap_bytes + table.max(growth);
                    self.heap_bytes += reps
                        .reserve_location(limit - resident)
                        .ok_or_else(exhausted)?;
                    reps.locations.push(location.clone());
                    self.selections += 1;
                }
            }
        }
        if Arc::strong_count(&root) == 1 {
            self.heap_bytes -= shared;
        }
        if Arc::strong_count(&location) == 1 {
            self.heap_bytes -= location_size;
        }
        if self.scan_bytes() > limit {
            return Err(exhausted());
        }
        Ok(())
    }
}

fn physical_column(file: &lance_table::format::DataFile, slot: usize, id: FieldId) -> Result<i32> {
    file.column_indices
        .get(slot)
        .copied()
        .filter(|&index| index >= 0)
        .ok_or_else(|| {
            Error::invalid_input(format!(
                "Missing physical column mapping for Blob field {id} in {}",
                file.path
            ))
        })
}

// A store prefix can identify several endpoints. Keep the opened store alive
// so its address cannot be reused by another scan in this inspection.
#[derive(Clone, Debug)]
pub(super) struct DescriptorStore(Arc<Storage>);

type FileSummary = Arc<tokio::sync::OnceCell<lance_file::blob_ref_summary::PhysicalBlobRefSummary>>;
pub(super) type FileSummaries = HashMap<(DescriptorStore, Path), FileSummary>;

fn summary_bytes(columns: &lance_file::blob_ref_summary::PhysicalBlobRefSummary) -> usize {
    columns
        .iter()
        .map(|(_, objects)| {
            // A sparse BTreeMap node holds up to eleven entries plus edges.
            512 + objects
                .keys()
                .map(|object| 1024 + object.blob_uri.capacity())
                .sum::<usize>()
        })
        .sum::<usize>()
}

impl PartialEq for DescriptorStore {
    fn eq(&self, other: &Self) -> bool {
        self.0.same_backend(&other.0)
    }
}

impl Eq for DescriptorStore {}

impl std::hash::Hash for DescriptorStore {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.0.backend_identity().addr().hash(state);
    }
}

/// Physical descriptors are independent of row visibility and retention.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) struct ManagedScanKey {
    store: DescriptorStore,
    data_dir: Path,
    bases: BaseBindings,
    file: Path,
    base_id: Option<u32>,
    column: i32,
}

/// The data files of a fragment that hold its blob descriptors: every data file
/// holding a blob field, `None` for one in another base.
pub(super) struct BlobDescriptorFiles {
    data: Vec<Option<Path>>,
}

impl BlobDescriptorFiles {
    pub(super) fn new(dataset: &Dataset, fragment: &Fragment, blob_field_ids: &[FieldId]) -> Self {
        let data = fragment
            .referenced_lance_files()
            .filter(|file| file.fields.iter().any(|id| blob_field_ids.contains(id)))
            .map(|file| {
                file.base_id
                    .is_none()
                    .then(|| file.path_in(dataset.data_dir(), &dataset.table_state.storage))
            })
            .collect();
        Self { data }
    }

    /// Whether the descriptors are gone: every data file holding a blob field is
    /// missing. A file in another base counts as present. A missing deletion file
    /// does not count, since the data files still hold the descriptors.
    pub(super) async fn removed(&self, store: &Storage) -> Result<bool> {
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

/// Compare physical keys using the adapter that reads or lists this path.
pub(in crate::dataset) async fn payload_key(
    store: &Storage,
    path: &Path,
) -> Result<Option<String>> {
    if super::locations::is_local_scheme(store.scheme()) {
        return Ok(store
            .canonicalize_local_path(path)
            .await?
            .and_then(|p| p.into_os_string().into_string().ok()));
    }
    Ok(Some(store.object_key(path).into_owned()))
}

/// Overlap column reads even for a single manifest without queuing all its scans.
/// The operation's shared permits bound active scans across manifests and branches.
const MANAGED_COLUMN_SCAN_CONCURRENCY: usize = 8;

impl<'a> CleanupTask<'a> {
    // A branch may reference the parent only through a payload. Resolve those
    // columns before classifying the source version. If data or indices already
    // protect it, leave the columns for the combined parent and branch scan.
    pub(super) async fn scan_branch_lineage(
        &self,
        inspection: &Mutex<CleanupInspection>,
    ) -> Result<()> {
        let mut plan = {
            let mut state = inspection.lock().unwrap();
            let CleanupInspection {
                column_plan,
                branch_referenced_versions,
                ..
            } = &mut *state;
            let mut pending = false;
            for reps in column_plan.units.values_mut() {
                reps.lineage_source = reps
                    .lineage_source
                    .filter(|v| !branch_referenced_versions.contains(v));
                pending |= reps.lineage_source.is_some();
            }
            if !pending {
                return Ok(());
            }
            std::mem::take(column_plan)
        };
        self.scan_planned_columns(&mut plan, inspection, true, false)
            .await?;
        plan.units.retain(|_, reps| reps.lineage_source.is_none());
        plan.selections = plan.units.values().map(|r| r.locations.len()).sum();
        inspection.lock().unwrap().column_plan = plan;
        Ok(())
    }

    pub(super) async fn scan_column_plan(
        &self,
        inspection: &Mutex<CleanupInspection>,
    ) -> Result<()> {
        let mut plan = std::mem::take(&mut inspection.lock().unwrap().column_plan);
        self.scan_planned_columns(&mut plan, inspection, false, false)
            .await
    }

    // A live-only worker can protect an expired payload discovered by another worker.
    pub(super) async fn scan_partition_columns(
        &self,
        inspection: &Mutex<CleanupInspection>,
    ) -> Result<()> {
        let mut plan = std::mem::take(&mut inspection.lock().unwrap().column_plan);
        self.scan_planned_columns(&mut plan, inspection, false, true)
            .await
    }

    async fn scan_planned_columns(
        &self,
        plan: &mut ColumnPlan,
        inspection: &Mutex<CleanupInspection>,
        lineage: bool,
        distributed: bool,
    ) -> Result<()> {
        let emit = distributed || lineage || plan.units.values().any(|reps| !reps.live);
        let mut resolved = vec![false; plan.units.len()];
        let mut units = Vec::with_capacity(plan.selections);
        for (index, (key, reps)) in plan.units.iter().enumerate() {
            if lineage != reps.lineage_source.is_some() {
                continue;
            }
            for location in &reps.locations {
                units.push(PlannedColumn {
                    key,
                    location,
                    live: reps.live,
                    lineage_source: reps.lineage_source,
                    index,
                });
            }
        }
        // Visit fallbacks in version order. A missing expired manifest leaves
        // its columns unresolved for the next snapshot that references them.
        units.sort_unstable_by_key(|u| (u.location.version, &u.location.path, &u.key.column));
        let mut remaining = plan.limit() - plan.scan_bytes();
        let mut charge = |bytes| -> Result<()> {
            remaining = remaining
                .checked_sub(bytes)
                .ok_or_else(|| ColumnPlan::exhausted(plan.limit()))?;
            Ok(())
        };
        let task_count = plan
            .units
            .values()
            .filter(|reps| lineage == reps.lineage_source.is_some())
            .map(|reps| if reps.live { reps.locations.len() } else { 1 })
            .sum::<usize>();
        charge(task_count * size_of::<ResolvedColumn>())?;
        let mut tasks = Vec::with_capacity(task_count);
        for group in units.chunk_by(|a, b| a.location.path == b.location.path) {
            if group.iter().all(|u| !u.live && resolved[u.index]) {
                continue;
            }
            let first = &group[0];
            let (location, result) = super::inspection::read_listed_manifest(
                &self.dataset.table_state.storage,
                first.location.clone(),
                &first.key.root,
                false,
                None,
            )
            .await;
            let (mut manifest, _, _) = match result {
                // Only a combined scan can fall back to another snapshot.
                Err(error)
                    if !distributed && error.is_not_found() && group.iter().all(|u| !u.live) =>
                {
                    continue;
                }
                result => result?,
            };
            // The read context needs the schema and base mappings. Keep only
            // selected fragments alive while regrouping by physical file.
            let fragments = std::mem::take(&mut manifest.fragments);
            charge(manifest.deep_size_of() + size_of::<ScanSnapshot>() + ARC_HEADER)?;
            let table = self
                .dataset
                .table_view()
                .open_manifest_at(Arc::new(manifest), location)
                .await?;
            let dataset = Dataset::from_table(table, self.dataset.session());
            let snapshot = Arc::new(self.scan_snapshot(dataset, first.key.bases.clone()));
            let table = Arc::new(snapshot.dataset.table_view().to_table());
            for fragment in fragments.iter() {
                let mut handle = None;
                for file in fragment.referenced_lance_files() {
                    if !matches!(
                        file.file_version()?,
                        ConcreteFileVersion::V2_2 | ConcreteFileVersion::V2_3
                    ) {
                        continue;
                    }
                    for (slot, &id) in file.fields.iter().enumerate() {
                        if !snapshot.field_ids.contains(&id) {
                            continue;
                        }
                        let column = physical_column(file, slot, id)?;
                        let Ok(i) = group.binary_search_by(|u| {
                            (u.key.column.0, &u.key.column.1, u.key.column.2).cmp(&(
                                file.base_id,
                                &file.path,
                                column,
                            ))
                        }) else {
                            continue;
                        };
                        let unit = &group[i];
                        if !unit.live && resolved[unit.index] {
                            continue;
                        }
                        if handle.is_none() {
                            charge(
                                fragment.deep_size_of()
                                    + size_of::<lance_table_runtime::FileFragment>()
                                    + ARC_HEADER,
                            )?;
                        }
                        let fragment = handle.get_or_insert_with(|| {
                            Arc::new(lance_table_runtime::FileFragment::new(
                                table.clone(),
                                fragment.clone(),
                            ))
                        });
                        if tasks.len() == task_count {
                            return Err(Error::invalid_input("More Blob columns than planned"));
                        }
                        let mut task = snapshot
                            .resolve(fragment.clone(), file.clone(), id, column, unit.live)
                            .await?;
                        charge(
                            file.path.len()
                                + task.key.file.as_ref().len()
                                + task.key.data_dir.as_ref().len(),
                        )?;
                        task.lineage_source = unit.lineage_source;
                        tasks.push(task);
                        resolved[unit.index] = true;
                    }
                }
            }
        }
        drop(units);
        let limit = plan.limit();
        let reserved = &Mutex::new(0usize);
        // A file-local cell outlives every projection, even if neither shared
        // cache admits the summary. Limit the number of active files.
        tasks.sort_unstable_by(|a, b| {
            a.key
                .store
                .0
                .backend_identity()
                .addr()
                .cmp(&b.key.store.0.backend_identity().addr())
                .then_with(|| a.key.file.cmp(&b.key.file))
        });
        let groups = tasks.chunk_by(|a, b| a.key.store == b.key.store && a.key.file == b.key.file);
        stream::iter(groups.map(Ok))
            .try_for_each_concurrent(MANAGED_COLUMN_SCAN_CONCURRENCY, |group| async move {
                let key = &group[0].key;
                let summaries = inspection
                    .lock()
                    .unwrap()
                    .file_summaries
                    .get(&(key.store.clone(), key.file.clone()))
                    .cloned()
                    .unwrap_or_default();
                for task in group {
                    let found = self
                        .scan_column(task, summaries.clone(), inspection, emit)
                        .await?;
                    if found && let Some(version) = task.lineage_source {
                        inspection
                            .lock()
                            .unwrap()
                            .branch_referenced_versions
                            .insert(version);
                    }
                }
                // Parent bindings may resolve to this same file. When the shared
                // caches are full, charge the cell to the remaining plan budget.
                if lineage && let Some(columns) = summaries.get() {
                    let mut state = inspection.lock().unwrap();
                    if let Entry::Vacant(entry) = state
                        .file_summaries
                        .entry((key.store.clone(), key.file.clone()))
                    {
                        let mut bytes = reserved.lock().unwrap();
                        *bytes += size_of::<(DescriptorStore, Path, FileSummary)>() * 2
                            + key.file.as_ref().len()
                            + summary_bytes(columns)
                            + size_of_val(&*summaries)
                            + ARC_HEADER;
                        if *bytes > remaining {
                            return Err(ColumnPlan::exhausted(limit));
                        }
                        entry.insert(summaries);
                    }
                }
                Ok(())
            })
            .await?;
        plan.heap_bytes += *reserved.lock().unwrap();
        Ok(())
    }

    pub(super) async fn inspect_manifest_blobs(
        &self,
        manifest: &Arc<Manifest>,
        location: &ManifestLocation,
        retained: bool,
        inspection: &Mutex<CleanupInspection>,
    ) -> Result<bool> {
        // Bind the exact snapshot already read. Resolving a detached version
        // through its commit handler can finalize and delete its staging copy.
        let table = self
            .dataset
            .table_view()
            .open_manifest_at(manifest.clone(), location.clone())
            .await?;
        let snapshot = Dataset::from_table(table, self.dataset.session());
        self.scan_columns(&snapshot, retained, inspection).await
    }

    #[cfg(test)]
    pub(super) async fn inspect_managed_blobs(
        &self,
        dataset: &Dataset,
        retained: bool,
        inspection: &Mutex<CleanupInspection>,
    ) -> Result<bool> {
        self.scan_columns(dataset, retained, inspection).await
    }

    fn scan_snapshot(&self, dataset: Dataset, bases: BaseBindings) -> ScanSnapshot {
        let field_ids = lance_table_runtime::blob::blob_leaf_paths(dataset.schema())
            .into_iter()
            .map(|(id, _)| id)
            .collect();
        let owner_base_ids = self.parent_base_ids(&dataset.manifest);
        ScanSnapshot {
            dataset,
            bases,
            field_ids,
            owner_base_ids,
        }
    }

    async fn scan_columns(
        &self,
        dataset: &Dataset,
        retained: bool,
        inspection: &Mutex<CleanupInspection>,
    ) -> Result<bool> {
        let snapshot =
            Arc::new(self.scan_snapshot(dataset.clone(), base_bindings(&dataset.manifest)));
        let table = dataset.table_view().to_table();
        let fragments = table.load_file_fragments().await?;
        let columns = fragments.into_iter().flat_map(|fragment| {
            let fragment = Arc::new(fragment);
            let mut columns = Vec::new();
            for file in fragment.metadata().referenced_lance_files() {
                let summaries = Arc::new(tokio::sync::OnceCell::new());
                for (slot, &id) in file.fields.iter().enumerate() {
                    if snapshot.field_ids.contains(&id) {
                        columns.push((fragment.clone(), file.clone(), slot, id, summaries.clone()));
                    }
                }
            }
            columns
        });
        let snapshot = &snapshot;
        stream::iter(columns)
            .map(|(fragment, file, slot, id, summaries)| async move {
                if !matches!(
                    file.file_version()?,
                    ConcreteFileVersion::V2_2 | ConcreteFileVersion::V2_3
                ) {
                    return Ok(false);
                }
                let column = physical_column(&file, slot, id)?;
                let task = snapshot
                    .resolve(fragment, file, id, column, retained)
                    .await?;
                self.scan_column(&task, summaries, inspection, true).await
            })
            .buffer_unordered(MANAGED_COLUMN_SCAN_CONCURRENCY)
            .try_fold(false, |found, scanned| future::ready(Ok(found || scanned)))
            .await
    }

    async fn scan_column(
        &self,
        task: &ResolvedColumn,
        summaries: FileSummary,
        inspection: &Mutex<CleanupInspection>,
        emit: bool,
    ) -> Result<bool> {
        let ResolvedColumn {
            snapshot,
            fragment,
            file,
            id,
            key,
            retained,
            ..
        } = task;
        let (id, retained, column) = (*id, *retained, key.column);
        let dataset = &snapshot.dataset;
        let owner_base_ids = &snapshot.owner_base_ids;
        let field_ids = &snapshot.field_ids;
        let detached_manifest = is_detached_version(dataset.manifest.version)
            .then(|| &dataset.manifest_location().path);
        let scan_store = key.store.0.clone();
        let scan_path = key.file.clone();
        let summary_key = (key.store.clone(), scan_path.clone());
        let (cell, summaries) = {
            let mut state = inspection.lock().unwrap();
            let index_budget = self.payload_merge.memory_budget_bytes / 8;
            let charge = size_of::<ManagedScanKey>()
                + key.file.as_ref().len()
                + key.data_dir.as_ref().len()
                + key
                    .bases
                    .iter()
                    .map(|(_, path, _)| path.len() + size_of::<(u32, String, bool)>())
                    .sum::<usize>();
            let summaries = if let Some(existing) = state.file_summaries.get(&summary_key) {
                existing.clone()
            } else if !summaries.initialized() && state.cached_index_bytes + charge <= index_budget
            {
                // Only an in-flight cell can still reserve reference bytes.
                // Rejected summaries stay local to the file scan.
                state.cached_index_bytes += charge;
                state
                    .file_summaries
                    .insert(summary_key.clone(), summaries.clone());
                summaries
            } else {
                summaries
            };
            let cell = if let Some(cell) = state.managed_scans.get(key) {
                Some(cell.clone())
            } else if state.managed_scans.len() < 4096
                && state.cached_index_bytes + charge <= index_budget
            {
                state.cached_index_bytes += charge;
                Some(state.managed_scans.entry(key.clone()).or_default().clone())
            } else {
                None
            };
            (cell, summaries)
        };
        let version = dataset.manifest.version;
        let fragment_id = fragment.id();
        // Snapshot bindings can differ even for the same physical column.
        // Only reuse unresolved references, never another snapshot's verdict.
        let resolve = async |references: &ManagedReferences| -> Result<bool> {
            let paths = crate::dataset::blob::managed_paths(
                dataset,
                self.dataset,
                owner_base_ids,
                references,
                retained,
            )
            .await?;
            if !emit {
                return Ok(!paths.is_empty());
            }
            let mut found = false;
            let payloads = inspection.lock().unwrap().payloads.clone();
            let mut payloads = payloads.lock().await;
            for (key, path, size_bytes) in paths {
                found = true;
                if let Some(key) = key {
                    if self.fast_path && !retained {
                        payloads
                            .stage_expired(CleanupFile {
                                path,
                                size_bytes,
                                kind: CleanupFileKind::Data,
                                unverified: false,
                            })
                            .await?;
                    } else {
                        payloads.reference(key, retained).await?;
                    }
                } else if retained && !payloads.unresolved_local_reference {
                    warn!(target: "lance::dataset::cleanup", version, fragment_id,
                        "Skipping .blob and .payload deletions because a retained local reference has no resolvable physical path");
                    if !matches!(
                        self.action,
                        super::CleanupAction::DistributedScan
                            | super::CleanupAction::CascadePreflight
                    ) {
                        super::telemetry::record_blob_skip();
                    }
                    payloads.unresolved_local_reference = true;
                }
            }
            Ok(found)
        };
        let scan = async |cache: bool| -> Result<(Option<Vec<ManagedReferences>>, bool)> {
            let _permit = self.managed_scan_permits.acquire().await.map_err(|e| {
                Error::internal(format!("cleanup managed scan semaphore closed: {e}"))
            })?;
            let mut found = false;
            let mut cached = cache.then(Vec::new);
            let mut bytes = 0;
            // Avoid SmallReader and tail prefetch: neither may fetch descriptor pages on a hit.
            let mut summary_charge = None;
            let columns = summaries
                .get_or_try_init(|| async {
                    let reader = scan_store
                        .open_range_reader(&scan_path, file.file_size_bytes.get().map(|n| n.get()))
                        .await?;
                    let scheduler = ScanScheduler::new(
                        scan_store.clone(),
                        SchedulerConfig::max_bandwidth(&scan_store),
                    );
                    let file_scheduler = scheduler
                        .open_reader(reader.into())
                        .with_metadata_read_size(lance_file::reader::FOOTER_LEN)?
                        .without_prefetch();
                    let budget = self.payload_merge.memory_budget_bytes
                        / (4 * MANAGED_COLUMN_SCAN_CONCURRENCY);
                    let columns = lance_file::reader::FileReader::read_managed_blob_columns(
                        &file_scheduler,
                        budget,
                    )
                    .await?;
                    // Keep the file-local map immutable across projections and
                    // base bindings. Each binding validates its own column.
                    summary_charge = Some(summary_bytes(&columns));
                    Ok::<_, Error>(columns)
                })
                .await?;
            let summary = columns.get(column).cloned();
            {
                let mut state = inspection.lock().unwrap();
                // Remove a rejected cell only after initialization is visible to
                // concurrent projections, so none can register it again.
                if let Some(charge) = summary_charge
                    && state
                        .file_summaries
                        .get(&summary_key)
                        .is_some_and(|cell| Arc::ptr_eq(cell, &summaries))
                {
                    if state.cached_reference_bytes + charge
                        <= self.payload_merge.memory_budget_bytes / 4
                    {
                        state.cached_reference_bytes += charge;
                    } else {
                        state.file_summaries.remove(&summary_key);
                    }
                }
                if summary.is_some() {
                    super::telemetry::record_blob_summary("hit");
                    state.summary_hits += 1;
                } else {
                    super::telemetry::record_blob_summary("fallback");
                    state.summary_fallbacks += 1;
                }
            }
            let mut batches =
                lance_table_runtime::blob::managed_column_extents(fragment, file, id, summary)
                    .await?;
            while let Some(batch) = batches.try_next().await? {
                if batch.is_empty() {
                    continue;
                }
                found |= resolve(&batch).await?;
                if let Some(refs) = &mut cached {
                    // Reserve against a shared ceiling while reads overlap,
                    // not once per active column.
                    let charge = size_of::<ManagedReferences>()
                        + batch.capacity() * size_of::<((Option<u32>, String), u64)>()
                        + batch.keys().map(|(_, uri)| uri.capacity()).sum::<usize>();
                    let mut state = inspection.lock().unwrap();
                    if state.cached_reference_bytes + charge
                        <= self.payload_merge.memory_budget_bytes / 4
                    {
                        state.cached_reference_bytes += charge;
                        bytes += charge;
                        drop(state);
                        refs.push(batch);
                    } else {
                        state.cached_reference_bytes -= bytes;
                        cached = None;
                    }
                }
            }
            Ok((cached, found))
        };
        let scanned = if let Some(cell) = cell {
            let mut initialized = None;
            let scanned = cell
                .get_or_try_init(|| async {
                    let (cached, found) = scan(true).await?;
                    initialized = Some(found);
                    Ok::<_, Error>(cached)
                })
                .await;
            if let Some(found) = initialized {
                return Ok(found);
            }
            match scanned {
                Ok(Some(batches)) => {
                    let _permit = self.managed_scan_permits.acquire().await.map_err(|e| {
                        Error::internal(format!("cleanup managed scan semaphore closed: {e}"))
                    })?;
                    let mut found = false;
                    for batch in batches {
                        found |= resolve(batch).await?;
                    }
                    return Ok(found);
                }
                Ok(None) => scan(false).await.map(|(_, found)| found),
                Err(error) => Err(error),
            }
        } else {
            scan(false).await.map(|(_, found)| found)
        };
        match scanned {
            Ok(found) => Ok(found),
            // An expired descriptor can disappear during concurrent cleanup.
            // Leave failed cells uninitialized so subsequent scans can retry.
            Err(error) if !retained && error.is_not_found() => Ok(false),
            Err(error) if error.is_not_found() => match detached_manifest {
                Some(_)
                    if BlobDescriptorFiles::new(dataset, fragment.metadata(), field_ids)
                        .removed(&dataset.table_state.storage)
                        .await? =>
                {
                    warn!(target: "lance::dataset::cleanup",
                        version,
                        fragment_id,
                        error = %error,
                        "Not protecting the managed blobs of a detached version's \
                         fragment whose blob data files are gone"
                    );
                    Ok(false)
                }
                Some(manifest) => Err(Error::io_source(Box::new(DetachedBlobScanError {
                    version,
                    fragment_id,
                    manifest: manifest.clone(),
                    source: error,
                }))),
                _ => Err(error),
            },
            Err(error) => Err(error),
        }
    }
}
