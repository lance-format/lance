// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque},
    future::Future,
    ops::Range,
    pin::Pin,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    task::{Context, Poll},
};

use bytes::Bytes;
use futures::{
    StreamExt, TryStreamExt,
    future::BoxFuture,
    stream::{self, FuturesOrdered, FuturesUnordered},
};
use lance_core::{
    Error, Result,
    datatypes::{BlobHandling, FieldId, Schema},
    utils::deletion::DeletionVector,
};
use lance_file::version::ConcreteFileVersion;
use lance_io::storage::Path;
use lance_io::{
    scheduler::{ScanScheduler, SchedulerConfig},
    storage::Storage,
    stream::{BatchStream, RecordBatchStreamAdapter},
    traits::Reader,
};
use lance_table::feature_flags::MANAGED_BLOBS_META_KEY;
use lance_table::format::{DataFile, Fragment};
use lance_table::transaction::DataReplacementGroup;
use tokio::sync::{OnceCell, OwnedSemaphorePermit, Semaphore};

use super::{
    BlobDescriptor, BlobPayloadInventory, BlobV2BatchRewritePlan, ManagedBlobWriter,
    blob_leaf_paths,
    locate::{BlobLocator, StoredBlob, data_file_key_from_path, join_base_and_relative_path},
    managed::managed_column_references_with_config,
    stored_blob_rows,
    thresholds::blob_pack_file_threshold_from_metadata,
};
use crate::{
    Table, TableStorage,
    commit::CommitArtifacts,
    fragment::{BaseSchedulers, FileFragment, FragReadConfig, FragmentReader},
    write::{SeedCollector, WriteParams, write_fragments_direct, writes_blob_v2},
};

const MAX_CONCURRENT_SNAPSHOTS: usize = 8;
const MAX_PINNED_SCAN_CONCURRENCY: usize = 64;
const MAX_CANDIDATE_SCAN_CONCURRENCY: usize = 32;
const MAX_SELECT_OBJECT_CONCURRENCY: usize = 64;
const COALESCE_MAX_GAP_BYTES: u64 = 256 * 1024;
const COALESCE_MAX_SPAN_BYTES: u64 = 8 * 1024 * 1024;
const COPY_PREFETCH_BUDGET_BYTES: usize = 32 * 1024 * 1024;
const COPY_PREFETCH_UNIT_BYTES: u64 = 1024;
const MAX_COPY_PREFETCH_CHUNKS: usize = 32;
const MAX_REWRITE_CONCURRENCY: usize = 8;
const REWRITE_MEMORY_BUDGET_BYTES: u64 = 128 * 1024 * 1024;
const WRITER_DATA_CACHE_ESTIMATE_BYTES: u64 = 8 * 1024 * 1024;

/// Selection policy for `Dataset::evacuate_blob_packs`.
#[derive(Debug, Clone)]
pub struct PackEvacuationOptions {
    /// Blob v2 leaf paths. An empty list selects every leaf.
    pub columns: Vec<String>,
    /// Minimum fraction of the object unreferenced by live rows (default 0.3).
    pub min_dead_bytes_ratio: f64,
    /// Minimum dead bytes per byte copied (default 0.5).
    pub min_reclaim_to_rewrite_ratio: f64,
    /// Limit on relocated pack ranges in routine mode. Inline bytes copied with a column are excluded.
    pub max_bytes_to_rewrite: Option<u64>,
    /// Move every targeted Managed or Packed object and clear deleted slots,
    /// regardless of cost, budget or snapshot pins.
    pub force: bool,
}

impl Default for PackEvacuationOptions {
    fn default() -> Self {
        Self {
            columns: vec![],
            min_dead_bytes_ratio: 0.3,
            min_reclaim_to_rewrite_ratio: 0.5,
            max_bytes_to_rewrite: None,
            force: false,
        }
    }
}

/// Payload accounting for a committed evacuation. File metadata is excluded.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct PackEvacuationMetrics {
    /// Distinct fragments with replacement files.
    pub fragments_rewritten: usize,
    /// Distinct source objects selected, including fully dead objects.
    pub objects_evacuated: usize,
    /// Relocated pack bytes after coalescing shared ranges, excluding Inline values.
    pub live_bytes_rewritten: u64,
    /// Source bytes minus copied bytes, assuming all old references expire.
    pub estimated_bytes_reclaimed: u64,
    /// New independently addressed payload objects.
    pub packs_written: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum ObjectKey {
    // Native clients share the host filesystem. Wrappers can change the namespace.
    Local {
        client: Option<usize>,
        path: std::path::PathBuf,
    },
    Remote {
        store: usize,
        path: String,
    },
}

impl ObjectKey {
    fn directory(&self) -> Option<Self> {
        Some(match self {
            Self::Local { client, path } => Self::Local {
                client: *client,
                path: path.parent()?.to_owned(),
            },
            Self::Remote { store, path } => Self::Remote {
                store: *store,
                path: path.rsplit_once('/')?.0.to_owned(),
            },
        })
    }
}

#[derive(Clone, Default, Eq, Hash, PartialEq)]
struct Request {
    store: usize,
    path: Path,
}

type Column = (u64, FieldId);

#[derive(Default)]
struct Bases {
    roots: HashMap<Option<u32>, Request>,
    // Resolve aliases once during planning. Slot rewrites are synchronous.
    identities: HashMap<Request, ObjectKey>,
    // Hold each resolved client while its address is used as an identity.
    stores: HashMap<usize, Arc<Storage>>,
    checked: HashSet<u32>,
}

impl Bases {
    fn register(&mut self, store: Arc<Storage>, path: Path) -> Request {
        let id = Arc::as_ptr(&store) as usize;
        self.stores.insert(id, store);
        Request { store: id, path }
    }

    async fn identity(&mut self, request: &Request) -> Result<ObjectKey> {
        if let Some(key) = self.identities.get(request) {
            return Ok(key.clone());
        }
        let store = self.store(request.store)?;
        let key = if store.is_local()
            && let Some(physical) = super::managed::physical_directory(store, &request.path).await?
        {
            ObjectKey::Local {
                client: (!store.has_direct_local_paths()).then_some(request.store),
                path: physical,
            }
        } else {
            ObjectKey::Remote {
                store: request.store,
                path: store.object_key(&request.path).into_owned(),
            }
        };
        self.identities.insert(request.clone(), key.clone());
        Ok(key)
    }

    fn store(&self, id: usize) -> Result<&Storage> {
        self.stores
            .get(&id)
            .map(AsRef::as_ref)
            .ok_or_else(|| Error::internal(format!("Missing Blob store {id}")))
    }

    fn store_arc(&self, id: usize) -> Result<Arc<Storage>> {
        self.stores
            .get(&id)
            .cloned()
            .ok_or_else(|| Error::internal(format!("Missing Blob store {id}")))
    }

    async fn resolve(&mut self, table: &Table, base: Option<u32>) -> Result<&Request> {
        if !self.roots.contains_key(&base) {
            let root = self.register(
                table.storage(base).await?,
                table.view().blob_base_path(base)?,
            );
            self.roots.insert(base, root);
        }
        Ok(&self.roots[&base])
    }

    async fn validate(
        &mut self,
        table: &Table,
        storage: &TableStorage,
        source: &Source<'_>,
    ) -> Result<()> {
        if let PayloadPath::Managed(uri) = source.uri {
            super::managed::validate_payload_path(
                &mut self.checked,
                storage,
                &table.manifest.base_paths,
                source.base,
                uri,
            )
            .await?;
        }
        self.resolve(table, source.base).await?;
        Ok(())
    }

    fn request(&self, source: &Source<'_>) -> Result<Request> {
        let root = self.roots.get(&source.base).ok_or_else(|| {
            Error::internal(format!("Missing resolved Blob base {:?}", source.base))
        })?;
        Ok(Request {
            store: root.store,
            path: join_base_and_relative_path(
                &root.path,
                match &source.uri {
                    PayloadPath::Managed(uri) => uri,
                    PayloadPath::Sidecar(path) => path.as_ref(),
                },
            )?,
        })
    }
}

#[derive(Default)]
struct StoreConcurrencyLimiter {
    /// Keyed by `store.io_tracker().counter_id()` rather than outer `Arc`
    /// pointer so wrapper clones sharing one physical store share one cap.
    semaphores: Mutex<HashMap<usize, (usize, Arc<Semaphore>)>>,
}

impl StoreConcurrencyLimiter {
    fn register(&self, store: &Storage) {
        self.register_with_cap(
            store.io_tracker().counter_id(),
            store.io_parallelism().max(1),
        );
    }

    fn register_with_cap(&self, key: usize, cap: usize) {
        let cap = cap.max(1);
        let mut guard = self.semaphores.lock().unwrap();
        match guard.get_mut(&key) {
            Some((existing_cap, sem)) if cap < *existing_cap => {
                if let Ok(delta) = u32::try_from(*existing_cap - cap)
                    && let Ok(permits) = sem.try_acquire_many(delta)
                {
                    permits.forget();
                    *existing_cap = cap;
                }
            }
            Some(_) => {}
            None => {
                guard.insert(key, (cap, Arc::new(Semaphore::new(cap))));
            }
        }
    }

    fn semaphore_for(&self, store: &Storage) -> Arc<Semaphore> {
        self.register(store);
        let key = store.io_tracker().counter_id();
        self.semaphores.lock().unwrap()[&key].1.clone()
    }

    async fn acquire(&self, store: &Storage) -> Result<OwnedSemaphorePermit> {
        self.semaphore_for(store)
            .acquire_owned()
            .await
            .map_err(|_| Error::internal("Store concurrency semaphore closed"))
    }

    /// Acquire one permit per distinct underlying store in ascending
    /// `counter_id` order to prevent multi-store lock-ordering deadlocks.
    async fn acquire_many(&self, stores: &[&Storage]) -> Result<Vec<OwnedSemaphorePermit>> {
        let mut by_id: BTreeMap<usize, &Storage> = BTreeMap::new();
        for &store in stores {
            let id = store.io_tracker().counter_id();
            by_id
                .entry(id)
                .and_modify(|existing| {
                    if store.io_parallelism() < existing.io_parallelism() {
                        *existing = store;
                    }
                })
                .or_insert(store);
        }
        let mut permits = Vec::with_capacity(by_id.len());
        for (_, store) in by_id {
            permits.push(self.acquire(store).await?);
        }
        Ok(permits)
    }
}

fn shared_read_config(
    table: &Table,
    ignore_deletions: bool,
    with_row_address: bool,
) -> FragReadConfig {
    let primary = table.state.storage.clone();
    let scheduler = ScanScheduler::new(primary.clone(), SchedulerConfig::max_bandwidth(&primary));
    FragReadConfig::default()
        .with_ignore_deletions(ignore_deletions)
        .with_row_address(with_row_address)
        .with_scan_scheduler(scheduler)
        .with_base_schedulers(BaseSchedulers::max_bandwidth())
}

fn add_non_overlapping_range(ranges: &mut BTreeMap<u64, u64>, mut range: Range<u64>) {
    if let Some((&start, &end)) = ranges.range(..=range.start).next_back()
        && end > range.start
    {
        if end >= range.end {
            return;
        }
        range.start = start;
    }
    while let Some((&start, &end)) = ranges.range(range.start..range.end).next() {
        ranges.remove(&start);
        range.end = range.end.max(end);
    }
    ranges.insert(range.start, range.end);
}

#[derive(Clone, Eq, Hash, PartialEq)]
enum PayloadPathOwned {
    Managed(String),
    Sidecar(Path),
}

enum PayloadPath<'a> {
    Managed(&'a str),
    Sidecar(Path),
}

struct Source<'a> {
    base: Option<u32>,
    uri: PayloadPath<'a>,
    range: Range<u64>,
}

async fn source<'a>(
    locator: &mut BlobLocator<'_>,
    addr: u64,
    blob: StoredBlob<'a>,
) -> Result<Option<Source<'a>>> {
    Ok(match blob {
        StoredBlob::Managed {
            base_id,
            uri,
            position,
            size,
        } => Some(Source {
            base: locator.managed_base(base_id, addr).await?,
            uri: PayloadPath::Managed(uri),
            range: position..position + size,
        }),
        StoredBlob::Packed {
            blob_id,
            position,
            size,
        } => {
            let (base, path) = locator.sidecar(addr, blob_id).await?;
            Some(Source {
                base,
                uri: PayloadPath::Sidecar(path),
                range: position..position + size,
            })
        }
        _ => None,
    })
}

#[derive(Default)]
struct Candidate {
    request: Request,
    ranges: BTreeMap<u64, u64>,
    columns: BTreeSet<Column>,
    pack_limit: Option<u64>,
}

impl Candidate {
    // Preserve adjacent boundaries so independent values can split across output packs.
    fn add_range(&mut self, range: Range<u64>) {
        add_non_overlapping_range(&mut self.ranges, range);
    }
}

struct Relocated {
    old: Range<u64>,
    uri: String,
    offset: u64,
}

struct Relocations {
    bases: Bases,
    objects: BTreeMap<ObjectKey, Vec<Relocated>>,
}

pub(super) struct SlotRewrite {
    deletions: Option<Arc<DeletionVector>>,
    locations: Arc<Relocations>,
}

impl SlotRewrite {
    pub(super) fn deleted(&self, addr: u64) -> bool {
        self.deletions
            .as_ref()
            .is_some_and(|dv| dv.contains(addr as u32))
    }

    pub(super) async fn replacement(
        &self,
        locator: &mut BlobLocator<'_>,
        addr: u64,
        blob: StoredBlob<'_>,
    ) -> Result<Option<BlobDescriptor>> {
        let Some(source) = source(locator, addr, blob).await? else {
            return Ok(None);
        };
        let request = self.locations.bases.request(&source)?;
        let key = self
            .locations
            .bases
            .identities
            .get(&request)
            .ok_or_else(|| {
                Error::internal(format!(
                    "Missing planned Blob identity for {}",
                    request.path
                ))
            })?;
        let range = source.range;
        let Some(ranges) = self.locations.objects.get(key) else {
            return Ok(None);
        };
        if range.is_empty() {
            return Ok(Some(BlobDescriptor::Inline {
                data: Default::default(),
            }));
        }
        let index = ranges.partition_point(|r| r.old.end <= range.start);
        let moved = ranges
            .get(index)
            .filter(|r| r.old.start <= range.start && r.old.end >= range.end)
            .ok_or_else(|| Error::internal(format!("Missing relocation for {key:?} {range:?}")))?;
        Ok(Some(BlobDescriptor::Managed {
            base_id: None,
            uri: moved.uri.clone(),
            offset: moved.offset + (range.start - moved.old.start),
            size: range.end - range.start,
        }))
    }
}

async fn descriptors_with_config(
    fragment: &FileFragment,
    schema: &Schema,
    read_config: &FragReadConfig,
) -> Result<BatchStream> {
    let mut projection = schema.clone();
    projection.fields = projection
        .fields
        .into_iter()
        .map(|f| BlobHandling::BlobsDescriptions.unload_if_needed(f))
        .collect();
    let reader = FragmentReader::open(
        &fragment.read_context().without_metadata_cache(),
        fragment.metadata(),
        &projection,
        read_config.clone(),
    )
    .await?;
    Ok(reader.read_all(1024).await?.buffered(2).boxed())
}

#[derive(Clone, Eq, Hash, PartialEq)]
struct SnapshotRoots {
    primary: Request,
    bases: Vec<(u32, String, bool)>,
}

#[derive(Clone, Eq, Hash, PartialEq)]
struct RetainedColumn {
    store: usize,
    path: String,
    base_id: Option<u32>,
    field: FieldId,
    column: Option<i32>,
}

/// Physical objects and sidecar directories retained by other snapshots.
#[derive(Default)]
pub struct PinnedObjects {
    stores: HashMap<usize, Arc<Storage>>,
    visited: HashMap<SnapshotRoots, HashSet<RetainedColumn>>,
    objects: BTreeSet<ObjectKey>,
    producers: BTreeSet<ObjectKey>,
}

impl PinnedObjects {
    fn contains(&self, key: &ObjectKey) -> bool {
        self.objects.contains(key)
            || key
                .directory()
                .is_some_and(|dir| self.producers.contains(&dir))
    }
}

async fn producer(table: &Table, bases: &mut Bases, file: &DataFile) -> Result<ObjectKey> {
    let request = Request {
        store: bases.resolve(table, file.base_id).await?.store,
        path: table
            .view()
            .data_file_dir_for_base(file.base_id)?
            .join(data_file_key_from_path(&file.path)),
    };
    bases.identity(&request).await
}

struct PinnedColumnTask {
    snapshot_id: u64,
    roots: SnapshotRoots,
    key: RetainedColumn,
    table: Arc<Table>,
    fragment: FileFragment,
    file: DataFile,
    file_store: Arc<Storage>,
    read_config: FragReadConfig,
    limiter: Arc<StoreConcurrencyLimiter>,
}

struct PinnedColumnResult {
    snapshot_id: u64,
    roots: SnapshotRoots,
    key: RetainedColumn,
    table: Arc<Table>,
    references: HashSet<(Option<u32>, String)>,
}

async fn scan_pinned_column(task: PinnedColumnTask) -> Result<PinnedColumnResult> {
    let _permit = task.limiter.acquire(&task.file_store).await?;
    let references = managed_column_references_with_config(
        &task.fragment,
        &task.file,
        task.key.field,
        &task.read_config,
    )
    .await?;
    Ok(PinnedColumnResult {
        snapshot_id: task.snapshot_id,
        roots: task.roots,
        key: task.key,
        table: task.table,
        references,
    })
}

/// Bounded-concurrency scanner that collects retained physical references
/// across multiple snapshots while sharing one scheduler per snapshot.
pub struct PinnedScanner<'a> {
    pinned: &'a mut PinnedObjects,
    limiter: Arc<StoreConcurrencyLimiter>,
    in_flight: FuturesUnordered<BoxFuture<'static, Result<PinnedColumnResult>>>,
    pending_by_snapshot: HashMap<u64, usize>,
    next_snapshot_id: u64,
    queued: HashMap<SnapshotRoots, HashSet<RetainedColumn>>,
    bases_by_root: HashMap<SnapshotRoots, Bases>,
    max_in_flight: usize,
}

impl<'a> PinnedScanner<'a> {
    /// Create a scanner that records discovered pins into `pinned`.
    pub fn new(pinned: &'a mut PinnedObjects) -> Self {
        Self {
            pinned,
            limiter: Arc::new(StoreConcurrencyLimiter::default()),
            in_flight: FuturesUnordered::new(),
            pending_by_snapshot: HashMap::new(),
            next_snapshot_id: 0,
            queued: HashMap::new(),
            bases_by_root: HashMap::new(),
            max_in_flight: 1,
        }
    }

    /// Queue unvisited column reference scans from `table`.
    pub async fn scan_table(&mut self, table: Table) -> Result<()> {
        let table = Arc::new(table);
        let leaves = blob_leaf_paths(table.schema());
        let read_config = shared_read_config(&table, false, false);
        self.limiter.register(&table.state.storage);
        self.max_in_flight = self
            .max_in_flight
            .max(table.state.storage.io_parallelism().max(1))
            .min(MAX_PINNED_SCAN_CONCURRENCY);

        let mut bindings = table
            .manifest
            .base_paths
            .iter()
            .map(|(&id, base)| (id, base.path.clone(), base.is_dataset_root))
            .collect::<Vec<_>>();
        bindings.sort_unstable();
        let mut init_bases = Bases::default();
        let primary = init_bases.resolve(&table, None).await?.clone();
        let roots = SnapshotRoots {
            primary,
            bases: bindings,
        };
        let bases = self.bases_by_root.entry(roots.clone()).or_default();
        bases.stores.extend(init_bases.stores);
        bases
            .roots
            .entry(None)
            .or_insert_with(|| roots.primary.clone());

        let snapshot_id = self.next_snapshot_id;
        self.next_snapshot_id += 1;
        let mut tasks = Vec::new();
        for fragment in table.load_file_fragments().await? {
            for file in fragment.metadata().referenced_lance_files() {
                self.pinned
                    .producers
                    .insert(producer(&table, bases, file).await?);
                let store_id = bases.resolve(&table, file.base_id).await?.store;
                let file_store = bases.store_arc(store_id)?;
                self.limiter.register(&file_store);
                for &(field, _) in &leaves {
                    let Some(slot) = file.fields.iter().position(|&id| id == field) else {
                        continue;
                    };
                    let key = RetainedColumn {
                        store: store_id,
                        path: file.path.clone(),
                        base_id: file.base_id,
                        field,
                        column: file.column_indices.get(slot).copied(),
                    };
                    let already_visited = self
                        .pinned
                        .visited
                        .get(&roots)
                        .is_some_and(|visited| visited.contains(&key));
                    let queued = self.queued.entry(roots.clone()).or_default();
                    if already_visited || !queued.insert(key.clone()) {
                        continue;
                    }
                    tasks.push(PinnedColumnTask {
                        snapshot_id,
                        roots: roots.clone(),
                        key,
                        table: table.clone(),
                        fragment: fragment.clone(),
                        file: file.clone(),
                        file_store: file_store.clone(),
                        read_config: read_config.clone(),
                        limiter: self.limiter.clone(),
                    });
                }
            }
        }

        for task in tasks {
            while self.in_flight.len() >= self.max_in_flight
                || (!self.pending_by_snapshot.contains_key(&snapshot_id)
                    && self.pending_by_snapshot.len() >= MAX_CONCURRENT_SNAPSHOTS)
            {
                self.drain_one().await?;
            }
            *self.pending_by_snapshot.entry(snapshot_id).or_insert(0) += 1;
            self.in_flight.push(Box::pin(scan_pinned_column(task)));
        }
        Ok(())
    }

    async fn drain_one(&mut self) -> Result<()> {
        let Some(outcome) = self.in_flight.next().await else {
            return Ok(());
        };
        let done = outcome?;
        if let Some(pending) = self.pending_by_snapshot.get_mut(&done.snapshot_id) {
            *pending -= 1;
            if *pending == 0 {
                self.pending_by_snapshot.remove(&done.snapshot_id);
            }
        }
        let bases = self.bases_by_root.entry(done.roots.clone()).or_default();
        for (base, uri) in done.references {
            let root = bases.resolve(&done.table, base).await?;
            let request = Request {
                store: root.store,
                path: join_base_and_relative_path(&root.path, &uri)?,
            };
            self.pinned.objects.insert(bases.identity(&request).await?);
        }
        // Record visited only after all references are resolved and inserted.
        self.pinned
            .visited
            .entry(done.roots)
            .or_default()
            .insert(done.key);
        Ok(())
    }

    /// Drain all queued scans and retain resolved object stores on `pinned`.
    pub async fn finish(mut self) -> Result<()> {
        while !self.in_flight.is_empty() {
            self.drain_one().await?;
        }
        for (_, bases) in self.bases_by_root {
            self.pinned.stores.extend(bases.stores);
        }
        Ok(())
    }
}

/// A retained file protects every physical slot, including deleted rows and overlays.
pub async fn pinned_paths(table: &Table, pinned: &mut PinnedObjects) -> Result<()> {
    let mut scanner = PinnedScanner::new(pinned);
    scanner.scan_table(table.clone()).await?;
    scanner.finish().await
}

async fn resolve_cached_store(
    table: &Table,
    base_id: Option<u32>,
    cache: &mut HashMap<Option<u32>, Arc<Storage>>,
    limiter: &StoreConcurrencyLimiter,
) -> Result<Arc<Storage>> {
    if let Some(store) = cache.get(&base_id) {
        return Ok(store.clone());
    }
    let store = table.storage(base_id).await?;
    limiter.register(&store);
    cache.insert(base_id, store.clone());
    Ok(store)
}

fn rewrite_writer_limit(upload_bytes: u64) -> usize {
    let reservation = upload_bytes.saturating_add(WRITER_DATA_CACHE_ESTIMATE_BYTES);
    (REWRITE_MEMORY_BUDGET_BYTES / reservation).max(1) as usize
}

struct RewriteTask {
    table: Table,
    column: Column,
    locations: Arc<Relocations>,
    blob_payloads: Option<BlobPayloadInventory>,
    read_config: FragReadConfig,
    limiter: Arc<StoreConcurrencyLimiter>,
    stores: Vec<Arc<Storage>>,
    cancel: Arc<AtomicBool>,
}

struct RewriteOutcome {
    staged: Vec<Fragment>,
    result: Result<DataReplacementGroup>,
}

async fn rewrite_column_isolated(task: RewriteTask) -> RewriteOutcome {
    if task.cancel.load(Ordering::Acquire) {
        return RewriteOutcome {
            staged: Vec::new(),
            result: Err(Error::internal("evacuation cancelled")),
        };
    }
    let store_refs: Vec<&Storage> = task.stores.iter().map(AsRef::as_ref).collect();
    let _permits = match task.limiter.acquire_many(&store_refs).await {
        Ok(permits) => permits,
        Err(error) => {
            return RewriteOutcome {
                staged: Vec::new(),
                result: Err(error),
            };
        }
    };
    if task.cancel.load(Ordering::Acquire) {
        return RewriteOutcome {
            staged: Vec::new(),
            result: Err(Error::internal("evacuation cancelled")),
        };
    }
    let (id, field) = task.column;
    let fragment = match task.table.load_file_fragment(id as usize).await {
        Ok(Some(fragment)) => fragment,
        Ok(None) => {
            return RewriteOutcome {
                staged: Vec::new(),
                result: Err(Error::internal(format!("Missing fragment {id}"))),
            };
        }
        Err(error) => {
            return RewriteOutcome {
                staged: Vec::new(),
                result: Err(error),
            };
        }
    };
    let rows = match fragment.physical_rows().await {
        Ok(rows) => rows,
        Err(error) => {
            return RewriteOutcome {
                staged: Vec::new(),
                result: Err(error),
            };
        }
    };
    let mut schema = task.table.schema().project_by_ids(&[field], true);
    schema
        .metadata
        .insert(MANAGED_BLOBS_META_KEY.to_string(), "true".into());
    let mut batches = match descriptors_with_config(&fragment, &schema, &task.read_config).await {
        Ok(batches) => batches,
        Err(error) => {
            return RewriteOutcome {
                staged: Vec::new(),
                result: Err(error),
            };
        }
    };
    let first = match batches.try_next().await {
        Ok(Some(first)) => first,
        Ok(None) => {
            return RewriteOutcome {
                staged: Vec::new(),
                result: Err(Error::internal(format!("Empty fragment {id}"))),
            };
        }
        Err(error) => {
            return RewriteOutcome {
                staged: Vec::new(),
                result: Err(error),
            };
        }
    };
    let deletions = match fragment.get_deletion_vector().await {
        Ok(deletions) => deletions,
        Err(error) => {
            return RewriteOutcome {
                staged: Vec::new(),
                result: Err(error),
            };
        }
    };
    let plan = match BlobV2BatchRewritePlan::try_new(&schema, &first.schema(), false, true) {
        Ok(plan) => Arc::new(plan.with_evacuation(SlotRewrite {
            deletions,
            locations: task.locations,
        })),
        Err(error) => {
            return RewriteOutcome {
                staged: Vec::new(),
                result: Err(error),
            };
        }
    };
    let output = plan.output_schema().clone();
    let snapshot = Arc::new(task.table.clone());
    let cancel_stream = task.cancel.clone();
    let prepared = stream::once(async move { Ok(first) })
        .chain(batches)
        .and_then(move |batch| {
            let plan = plan.clone();
            let snapshot = snapshot.clone();
            let cancel = cancel_stream.clone();
            async move {
                if cancel.load(Ordering::Acquire) {
                    return Err(Error::internal("evacuation cancelled"));
                }
                plan.transform_batch(&snapshot, batch).await
            }
        });
    let data = Box::pin(RecordBatchStreamAdapter::new(output, prepared));
    let params = WriteParams {
        // Prepared External descriptors already belong to this snapshot.
        allow_external_blob_outside_bases: true,
        max_rows_per_file: rows,
        max_bytes_per_file: usize::MAX,
        ..Default::default()
    };
    let written = match write_fragments_direct(
        task.table.manifest.data_storage_format.lance_file_format(),
        Some(&task.table),
        task.table.state.storage.clone(),
        &task.table.state.base,
        &schema,
        data,
        params,
        None,
        SeedCollector::disabled(),
        Some(vec![rows]),
        None,
        task.blob_payloads,
        true,
        None,
    )
    .await
    {
        Ok(written) => written,
        Err(error) => {
            // `write_fragments_direct` cleans up its own partial files on Err.
            return RewriteOutcome {
                staged: Vec::new(),
                result: Err(error),
            };
        }
    };
    // Always return every written fragment so the caller can reclaim them on error.
    let [replacement] = written.as_slice() else {
        return RewriteOutcome {
            staged: written,
            result: Err(Error::internal(format!(
                "Expected one replacement for fragment {id}"
            ))),
        };
    };
    if replacement.physical_rows != Some(rows) || replacement.files.len() != 1 {
        return RewriteOutcome {
            staged: written,
            result: Err(Error::internal(format!(
                "Invalid replacement layout for fragment {id}"
            ))),
        };
    }
    let group = DataReplacementGroup(id, replacement.files[0].clone());
    RewriteOutcome {
        staged: written,
        result: Ok(group),
    }
}

async fn run_rewrite_task(idx: usize, task: RewriteTask) -> (usize, RewriteOutcome) {
    (idx, rewrite_column_isolated(task).await)
}

/// Build one snapshot's replacements without publishing any references.
pub async fn stage(
    table: &Table,
    options: &PackEvacuationOptions,
    pinned: &PinnedObjects,
    artifacts: &mut CommitArtifacts,
) -> Result<(Vec<DataReplacementGroup>, PackEvacuationMetrics)> {
    if !table.manifest.has_managed_blobs() {
        return Err(Error::invalid_input(
            "Pack evacuation requires Managed Blobs",
        ));
    }
    if !options.force
        && (!(0.0..=1.0).contains(&options.min_dead_bytes_ratio)
            || !options.min_reclaim_to_rewrite_ratio.is_finite()
            || options.min_reclaim_to_rewrite_ratio < 0.0)
    {
        return Err(Error::invalid_input(
            "min_dead_bytes_ratio must be in [0, 1] and min_reclaim_to_rewrite_ratio must be finite and non-negative",
        ));
    }
    // Mixed-version tables can contain newer Blob files than the replacement writer targets.
    let version = table.manifest.data_storage_format.lance_file_format();
    if !writes_blob_v2(version) {
        return Err(Error::invalid_input(format!(
            "Pack evacuation cannot write Blob v2 replacements with the default Lance format {version}; version 2.2 or later is required"
        )));
    }
    let mut plan = candidates(table, options).await?;
    let mut metrics = PackEvacuationMetrics::default();
    let selected = select_objects(options, pinned, &mut plan).await?;
    for object in &selected {
        plan.columns.extend(&object.candidate.columns);
    }
    // Replacements are written one leaf at a time, even when every sibling is
    // selected. A v15 reader projecting a sibling from another file restores
    // the logical Blob instead of its descriptor to read the parent's validity.
    if version == ConcreteFileVersion::V2_2 {
        let fields = plan
            .columns
            .iter()
            .map(|&(_, field)| field)
            .collect::<HashSet<_>>();
        for (field, path) in blob_leaf_paths(table.schema()) {
            if fields.contains(&field) && path.iter().any(|f| f.id != field && f.children.len() > 1)
            {
                return Err(Error::invalid_input(format!(
                    "Evacuating {} would split a nested column across files on Lance 2.2",
                    table.schema().field_path(field)?
                )));
            }
        }
    }
    let inventory = artifacts.blob_payloads.get_or_insert_default().clone();
    let locations = copy_selected(table, selected, plan.bases, &mut metrics, &inventory).await?;
    let locations = Arc::new(locations);
    let columns: Vec<Column> = plan.columns.into_iter().collect();
    let mut previous = None;
    for &column in &columns {
        if previous != Some(column.0) {
            metrics.fragments_rewritten += 1;
            previous = Some(column.0);
        }
    }
    if columns.is_empty() {
        return Ok((Vec::new(), metrics));
    }

    let primary = &table.state.storage;
    let mut rewrite_parallelism = primary.io_parallelism().clamp(1, MAX_REWRITE_CONCURRENCY);

    let read_config = shared_read_config(table, true, true);
    let limiter = Arc::new(StoreConcurrencyLimiter::default());
    limiter.register(&table.state.storage);
    let mut pending = VecDeque::with_capacity(columns.len());
    let mut resolved_stores: HashMap<Option<u32>, Arc<Storage>> = HashMap::new();
    for (idx, column) in columns.iter().copied().enumerate() {
        let mut stores = Vec::new();
        if let Some(fragment) = table.load_file_fragment(column.0 as usize).await? {
            let mut source_bytes = Some(0u64);
            for file in fragment.metadata().referenced_lance_files() {
                if file.fields.contains(&column.1) {
                    source_bytes = source_bytes
                        .and_then(|bytes| bytes.checked_add(file.file_size_bytes.get()?.get()));
                    stores.push(
                        resolve_cached_store(table, file.base_id, &mut resolved_stores, &limiter)
                            .await?,
                    );
                }
            }
            // Re-encoding can change the size. Reserve a second source length
            // for growth and serialize rewrites when the size is unknown.
            let writer_limit = match source_bytes {
                Some(bytes) if bytes > 0 => {
                    let upload = primary.upload_memory_bound_bytes(bytes.saturating_mul(2));
                    rewrite_writer_limit(upload)
                }
                _ => 1,
            };
            rewrite_parallelism = rewrite_parallelism.min(writer_limit);
            if let Some(dv_file) = &fragment.metadata().deletion_file
                && dv_file.inline.is_none()
            {
                stores.push(
                    resolve_cached_store(table, dv_file.base_id, &mut resolved_stores, &limiter)
                        .await?,
                );
            }
        }
        // Always include the primary store because replacement files are written there.
        // `acquire_many` deduplicates aliases by `counter_id`.
        stores.push(table.state.storage.clone());
        pending.push_back((idx, column, stores));
    }

    let cancel = Arc::new(AtomicBool::new(false));
    let mut results: Vec<Option<DataReplacementGroup>> = vec![None; columns.len()];
    let mut in_flight: FuturesUnordered<BoxFuture<'static, (usize, RewriteOutcome)>> =
        FuturesUnordered::new();
    let mut first_error: Option<Error> = None;

    let make_task = |column: Column, stores: Vec<Arc<Storage>>| RewriteTask {
        table: table.clone(),
        column,
        locations: locations.clone(),
        blob_payloads: Some(inventory.clone()),
        read_config: read_config.clone(),
        limiter: limiter.clone(),
        stores,
        cancel: cancel.clone(),
    };

    while in_flight.len() < rewrite_parallelism
        && let Some((idx, column, stores)) = pending.pop_front()
    {
        in_flight.push(Box::pin(run_rewrite_task(idx, make_task(column, stores))));
    }

    while let Some((idx, outcome)) = in_flight.next().await {
        // Always record every staged fragment so caller reclaim cleans up orphans.
        artifacts.data_fragments.extend(outcome.staged);
        match outcome.result {
            Ok(group) => {
                if first_error.is_none() {
                    results[idx] = Some(group);
                }
            }
            Err(err) => {
                first_error.get_or_insert(err);
                cancel.store(true, Ordering::Release);
            }
        }
        if first_error.is_none()
            && let Some((next_idx, next_col, next_stores)) = pending.pop_front()
        {
            in_flight.push(Box::pin(run_rewrite_task(
                next_idx,
                make_task(next_col, next_stores),
            )));
        }
    }

    if let Some(err) = first_error {
        return Err(err);
    }

    let replacements = results
        .into_iter()
        .map(|entry| entry.ok_or_else(|| Error::internal("Missing replacement group result")))
        .collect::<Result<Vec<_>>>()?;
    Ok((replacements, metrics))
}

#[derive(Default)]
struct Plan {
    objects: BTreeMap<ObjectKey, Candidate>,
    bases: Bases,
    coverage: HashMap<FieldId, Vec<FieldId>>,
    unchanged: PinnedObjects,
    columns: BTreeSet<Column>,
    producers: BTreeMap<ObjectKey, HashSet<Column>>,
}

struct UnchangedRefJob {
    fragment: FileFragment,
    file: DataFile,
    field: FieldId,
    store: Arc<Storage>,
}

struct TargetLeafJob {
    fragment: FileFragment,
    field: FieldId,
    stores: Vec<Arc<Storage>>,
}

struct FragmentScanJob {
    id: u64,
    fragment: FileFragment,
    dv_store: Option<Arc<Storage>>,
    unchanged_ref_jobs: Vec<UnchangedRefJob>,
    target_leaf_jobs: Vec<TargetLeafJob>,
}

struct LocalCandidate {
    ranges: BTreeMap<u64, u64>,
    columns: BTreeSet<Column>,
    pack_limit: u64,
}

struct FragmentCandidateScan {
    id: u64,
    has_dv: bool,
    unchanged_refs: HashSet<(Option<u32>, String)>,
    objects: HashMap<(Option<u32>, PayloadPathOwned), LocalCandidate>,
}

struct CandidateScanCtx {
    table: Arc<Table>,
    read_config: FragReadConfig,
    ref_read_config: FragReadConfig,
    limiter: Arc<StoreConcurrencyLimiter>,
    sub_cap: usize,
}

enum FragmentSubScan {
    Unchanged(HashSet<(Option<u32>, String)>),
    Target(HashMap<(Option<u32>, PayloadPathOwned), LocalCandidate>),
}

async fn scan_unchanged_ref(
    job: UnchangedRefJob,
    read_config: FragReadConfig,
    limiter: Arc<StoreConcurrencyLimiter>,
) -> Result<FragmentSubScan> {
    let _permit = limiter.acquire(&job.store).await?;
    let refs =
        managed_column_references_with_config(&job.fragment, &job.file, job.field, &read_config)
            .await?;
    Ok(FragmentSubScan::Unchanged(refs))
}

async fn scan_target_leaf(
    job: TargetLeafJob,
    table: Arc<Table>,
    dv: Option<Arc<DeletionVector>>,
    read_config: FragReadConfig,
    limiter: Arc<StoreConcurrencyLimiter>,
) -> Result<FragmentSubScan> {
    let store_refs: Vec<&Storage> = job.stores.iter().map(AsRef::as_ref).collect();
    let _permits = limiter.acquire_many(&store_refs).await?;
    let leaves = blob_leaf_paths(table.schema());
    let (_, ancestry) = leaves
        .iter()
        .find(|(id, _)| *id == job.field)
        .ok_or_else(|| Error::internal("Missing Blob leaf"))?;
    let leaf = ancestry
        .last()
        .ok_or_else(|| Error::internal("Missing Blob leaf"))?;
    let limit = blob_pack_file_threshold_from_metadata(&leaf.metadata, &leaf.name)? as u64;
    let column = (job.fragment.metadata().id, job.field);
    let mut locator = BlobLocator::new(table.as_ref(), job.field);
    let projection = table.schema().project_by_ids(&[job.field], true);
    let mut batches = descriptors_with_config(&job.fragment, &projection, &read_config).await?;
    let mut local_objects: HashMap<(Option<u32>, PayloadPathOwned), LocalCandidate> =
        HashMap::new();
    while let Some(batch) = batches.try_next().await? {
        for row in stored_blob_rows(&batch, ancestry)? {
            let (addr, blob) = row?;
            let Some(source) = source(&mut locator, addr, blob).await? else {
                continue;
            };
            let path = match source.uri {
                PayloadPath::Managed(uri) => PayloadPathOwned::Managed(uri.to_owned()),
                PayloadPath::Sidecar(path) => PayloadPathOwned::Sidecar(path),
            };
            let range = source.range;
            let deleted = dv.as_ref().is_some_and(|dv| dv.contains(addr as u32));
            let entry =
                local_objects
                    .entry((source.base, path))
                    .or_insert_with(|| LocalCandidate {
                        ranges: BTreeMap::new(),
                        columns: BTreeSet::new(),
                        pack_limit: limit,
                    });
            entry.columns.insert(column);
            entry.pack_limit = limit.min(entry.pack_limit);
            if !deleted && !range.is_empty() {
                add_non_overlapping_range(&mut entry.ranges, range);
            }
        }
    }
    Ok(FragmentSubScan::Target(local_objects))
}

async fn scan_fragment_candidates(
    job: FragmentScanJob,
    ctx: Arc<CandidateScanCtx>,
) -> Result<FragmentCandidateScan> {
    let dv = {
        let _permit = match &job.dv_store {
            Some(store) => Some(ctx.limiter.acquire(store).await?),
            None => None,
        };
        job.fragment.get_deletion_vector().await?
    };
    let has_dv = dv.is_some();

    let mut sub_futs: Vec<BoxFuture<'static, Result<FragmentSubScan>>> =
        Vec::with_capacity(job.unchanged_ref_jobs.len() + job.target_leaf_jobs.len());
    for ref_job in job.unchanged_ref_jobs {
        sub_futs.push(Box::pin(scan_unchanged_ref(
            ref_job,
            ctx.ref_read_config.clone(),
            ctx.limiter.clone(),
        )));
    }
    for leaf_job in job.target_leaf_jobs {
        sub_futs.push(Box::pin(scan_target_leaf(
            leaf_job,
            ctx.table.clone(),
            dv.clone(),
            ctx.read_config.clone(),
            ctx.limiter.clone(),
        )));
    }

    let mut unchanged_refs = HashSet::new();
    let mut objects: HashMap<(Option<u32>, PayloadPathOwned), LocalCandidate> = HashMap::new();
    let mut stream = stream::iter(sub_futs).buffer_unordered(ctx.sub_cap);
    while let Some(sub) = stream.try_next().await? {
        match sub {
            FragmentSubScan::Unchanged(refs) => unchanged_refs.extend(refs),
            FragmentSubScan::Target(local) => {
                for (key, value) in local {
                    match objects.get_mut(&key) {
                        Some(existing) => {
                            existing.columns.extend(value.columns);
                            existing.pack_limit = existing.pack_limit.min(value.pack_limit);
                            for (start, end) in value.ranges {
                                add_non_overlapping_range(&mut existing.ranges, start..end);
                            }
                        }
                        None => {
                            objects.insert(key, value);
                        }
                    }
                }
            }
        }
    }
    Ok(FragmentCandidateScan {
        id: job.id,
        has_dv,
        unchanged_refs,
        objects,
    })
}

async fn candidates(table: &Table, options: &PackEvacuationOptions) -> Result<Plan> {
    let leaves = blob_leaf_paths(table.schema());
    let mut targets = HashSet::new();
    for name in &options.columns {
        let field = table
            .schema()
            .field(name)
            .filter(|f| f.is_blob_v2())
            .ok_or_else(|| {
                Error::invalid_input(format!("Expected a Managed Blob v2 leaf, got '{name}'"))
            })?;
        targets.insert(field.id);
    }
    let mut objects = BTreeMap::<ObjectKey, Candidate>::new();
    let mut bases = Bases::default();
    let storage = table.state.to_storage();
    let coverage = leaves
        .iter()
        .filter(|(field, _)| targets.is_empty() || targets.contains(field))
        .map(|(field, ancestry)| (*field, ancestry.iter().map(|f| f.id).collect::<Vec<_>>()))
        .collect::<HashMap<_, _>>();
    let replaceable = coverage.values().flatten().copied().collect::<HashSet<_>>();
    let mut unchanged = PinnedObjects::default();
    let mut columns = BTreeSet::new();
    let mut producers = BTreeMap::<ObjectKey, HashSet<Column>>::new();

    let limiter = Arc::new(StoreConcurrencyLimiter::default());
    limiter.register(&table.state.storage);
    let mut frag_jobs = Vec::new();
    for fragment in table.load_file_fragments().await? {
        let id = fragment.metadata().id;
        let mut unchanged_ref_jobs = Vec::new();
        let mut target_leaf_jobs = Vec::new();
        if !options.force {
            let spilled = fragment.metadata().spilled_row_lineage_field_ids();
            for file in &fragment.metadata().files {
                let dir = producer(table, &mut bases, file).await?;
                let live =
                    file.fields.iter().copied().filter(|&f| {
                        table.schema().field_by_id(f).is_some() || spilled.contains(&f)
                    });
                if live.clone().any(|f| !replaceable.contains(&f)) {
                    unchanged.producers.insert(dir);
                } else {
                    producers
                        .entry(dir)
                        .or_default()
                        .extend(live.map(|field| (id, field)));
                }
            }
            // A data-preserving replacement leaves every overlay in place.
            for overlay in &fragment.metadata().overlays {
                let file = &overlay.data_file;
                unchanged
                    .producers
                    .insert(producer(table, &mut bases, file).await?);
                let store_id = bases.resolve(table, file.base_id).await?.store;
                let file_store = bases.store_arc(store_id)?;
                limiter.register(&file_store);
                for (field, _) in &leaves {
                    if file.fields.contains(field) {
                        unchanged_ref_jobs.push(UnchangedRefJob {
                            fragment: fragment.clone(),
                            file: file.clone(),
                            field: *field,
                            store: file_store.clone(),
                        });
                    }
                }
            }
        }
        let dv_store = if let Some(dv_file) = &fragment.metadata().deletion_file
            && dv_file.inline.is_none()
        {
            let store_id = bases.resolve(table, dv_file.base_id).await?.store;
            let store = bases.store_arc(store_id)?;
            limiter.register(&store);
            Some(store)
        } else {
            None
        };
        for (field, _) in &leaves {
            if !coverage.contains_key(field) {
                if !options.force {
                    for file in fragment
                        .metadata()
                        .files
                        .iter()
                        .filter(|file| file.fields.contains(field))
                    {
                        let store_id = bases.resolve(table, file.base_id).await?.store;
                        let file_store = bases.store_arc(store_id)?;
                        limiter.register(&file_store);
                        unchanged_ref_jobs.push(UnchangedRefJob {
                            fragment: fragment.clone(),
                            file: file.clone(),
                            field: *field,
                            store: file_store,
                        });
                    }
                }
                continue;
            }
            let mut stores = Vec::new();
            for file in fragment.metadata().referenced_lance_files() {
                if file.fields.contains(field) {
                    let store_id = bases.resolve(table, file.base_id).await?.store;
                    let file_store = bases.store_arc(store_id)?;
                    limiter.register(&file_store);
                    stores.push(file_store);
                }
            }
            if stores.is_empty() {
                stores.push(table.state.storage.clone());
            }
            target_leaf_jobs.push(TargetLeafJob {
                fragment: fragment.clone(),
                field: *field,
                stores,
            });
        }
        frag_jobs.push(FragmentScanJob {
            id,
            fragment,
            dv_store,
            unchanged_ref_jobs,
            target_leaf_jobs,
        });
    }

    let max_in_flight = table
        .state
        .storage
        .io_parallelism()
        .clamp(1, MAX_CANDIDATE_SCAN_CONCURRENCY);
    let frag_count = frag_jobs.len().max(1);
    let sub_cap = (max_in_flight / frag_count).max(1);
    let ctx = Arc::new(CandidateScanCtx {
        table: Arc::new(table.clone()),
        read_config: shared_read_config(table, true, true),
        ref_read_config: shared_read_config(table, false, false),
        limiter,
        sub_cap,
    });

    let mut in_flight: FuturesUnordered<BoxFuture<'static, Result<FragmentCandidateScan>>> =
        FuturesUnordered::new();
    let mut pending = VecDeque::from(frag_jobs);
    while in_flight.len() < max_in_flight
        && let Some(job) = pending.pop_front()
    {
        in_flight.push(Box::pin(scan_fragment_candidates(job, ctx.clone())));
    }

    while let Some(scan) = in_flight.try_next().await? {
        if let Some(next_job) = pending.pop_front() {
            in_flight.push(Box::pin(scan_fragment_candidates(next_job, ctx.clone())));
        }
        if options.force && scan.has_dv {
            for &field in coverage.keys() {
                columns.insert((scan.id, field));
            }
        }
        for (base, uri) in scan.unchanged_refs {
            let root = bases.resolve(table, base).await?;
            let request = Request {
                store: root.store,
                path: join_base_and_relative_path(&root.path, &uri)?,
            };
            unchanged.objects.insert(bases.identity(&request).await?);
        }
        for ((base, payload_path), local) in scan.objects {
            let source_ref = Source {
                base,
                uri: match &payload_path {
                    PayloadPathOwned::Managed(uri) => PayloadPath::Managed(uri),
                    PayloadPathOwned::Sidecar(path) => PayloadPath::Sidecar(path.clone()),
                },
                range: 0..0,
            };
            bases.validate(table, &storage, &source_ref).await?;
            let request = bases.request(&source_ref)?;
            let key = bases.identity(&request).await?;
            let candidate = objects.entry(key).or_insert_with(|| Candidate {
                request,
                ..Default::default()
            });
            candidate.columns.extend(local.columns);
            candidate.pack_limit = Some(
                local
                    .pack_limit
                    .min(candidate.pack_limit.unwrap_or(local.pack_limit)),
            );
            for (start, end) in local.ranges {
                candidate.add_range(start..end);
            }
        }
    }

    Ok(Plan {
        bases,
        coverage,
        unchanged,
        objects,
        columns,
        producers,
    })
}

struct Selected {
    key: ObjectKey,
    candidate: Candidate,
    limit: u64,
    size: u64,
    live: u64,
}

impl Selected {
    fn fields<'a>(&'a self, plan: &'a Plan) -> impl Iterator<Item = Column> + 'a {
        self.candidate
            .columns
            .iter()
            .flat_map(|&(id, field)| plan.coverage[&field].iter().map(move |&f| (id, f)))
    }

    fn required_fields<'a>(&self, plan: &'a Plan) -> Option<&'a HashSet<Column>> {
        self.key
            .directory()
            .and_then(|dir| plan.producers.get(&dir))
    }
}

#[derive(Clone, Copy)]
struct SelectionThresholds {
    force: bool,
    min_dead_bytes_ratio: f64,
    min_reclaim_to_rewrite_ratio: f64,
}

struct EligibleObject {
    idx: usize,
    key: ObjectKey,
    candidate: Candidate,
    limit: u64,
    store: Arc<Storage>,
}

async fn size_object(
    item: EligibleObject,
    limiter: Arc<StoreConcurrencyLimiter>,
    thresholds: SelectionThresholds,
) -> Result<Option<(usize, Selected)>> {
    let _permit = limiter.acquire(&item.store).await?;
    let size = match item.store.size(&item.candidate.request.path).await {
        Ok(size) => size,
        Err(lance_io::storage::Error::NotFound { .. }) if item.candidate.ranges.is_empty() => 0,
        Err(error) => return Err(error.into()),
    };
    if item
        .candidate
        .ranges
        .last_key_value()
        .is_some_and(|(_, &end)| end > size)
    {
        return Err(Error::invalid_input(format!(
            "Live range exceeds {size} bytes in {}",
            item.candidate.request.path
        )));
    }
    let live = item
        .candidate
        .ranges
        .iter()
        .map(|(start, end)| end - start)
        .sum::<u64>();
    let dead = size - live;
    if !thresholds.force
        && (dead == 0
            || (dead as f64) < size as f64 * thresholds.min_dead_bytes_ratio
            || (dead as f64) < live as f64 * thresholds.min_reclaim_to_rewrite_ratio)
    {
        return Ok(None);
    }
    Ok(Some((
        item.idx,
        Selected {
            key: item.key,
            candidate: item.candidate,
            limit: item.limit,
            size,
            live,
        },
    )))
}

async fn select_objects(
    options: &PackEvacuationOptions,
    pinned: &PinnedObjects,
    plan: &mut Plan,
) -> Result<Vec<Selected>> {
    let limiter = Arc::new(StoreConcurrencyLimiter::default());
    let mut eligible = Vec::new();
    let mut max_store_io = 1_usize;
    for (idx, (key, candidate)) in std::mem::take(&mut plan.objects).into_iter().enumerate() {
        let Some(limit) = candidate.pack_limit else {
            continue;
        };
        if !options.force && (plan.unchanged.contains(&key) || pinned.contains(&key)) {
            continue;
        }
        let store = plan.bases.store_arc(candidate.request.store)?;
        limiter.register(&store);
        max_store_io = max_store_io.max(store.io_parallelism().max(1));
        eligible.push(EligibleObject {
            idx,
            key,
            candidate,
            limit,
            store,
        });
    }
    let thresholds = SelectionThresholds {
        force: options.force,
        min_dead_bytes_ratio: options.min_dead_bytes_ratio,
        min_reclaim_to_rewrite_ratio: options.min_reclaim_to_rewrite_ratio,
    };
    let outer_cap = max_store_io.clamp(1, MAX_SELECT_OBJECT_CONCURRENCY);
    let futs: Vec<_> = eligible
        .into_iter()
        .map(|item| size_object(item, limiter.clone(), thresholds))
        .collect();
    let mut sized = stream::iter(futs)
        .buffer_unordered(outer_cap)
        .try_collect::<Vec<_>>()
        .await?
        .into_iter()
        .flatten()
        .collect::<Vec<_>>();
    // Restore deterministic ObjectKey order before sidecar pruning and budget.
    sized.sort_unstable_by_key(|(idx, _)| *idx);
    let mut selected: Vec<Selected> = sized.into_iter().map(|(_, s)| s).collect();
    if options.force {
        return Ok(selected);
    }

    // Removing a sidecar can leave another producer live. Prune only sidecars
    // whose producers cannot be retired even with an unlimited budget.
    loop {
        let fields = selected
            .iter()
            .flat_map(|o| o.fields(plan))
            .collect::<HashSet<_>>();
        let before = selected.len();
        selected.retain(|o| {
            o.required_fields(plan)
                .is_none_or(|required| required.is_subset(&fields))
        });
        if selected.len() == before {
            break;
        }
    }
    if let Some(budget) = options.max_bytes_to_rewrite {
        apply_budget(&mut selected, plan, budget);
    }
    Ok(selected)
}

fn apply_budget(objects: &mut Vec<Selected>, plan: &Plan, mut remaining: u64) {
    // Rewriting a column once suffices even if it references several objects.
    // Prefer the smallest provider, breaking ties by ObjectKey order.
    let mut providers = HashMap::new();
    for (index, object) in objects.iter().enumerate() {
        for field in object.fields(plan) {
            let cost = (object.live, index);
            let best = providers.entry(field).or_insert(cost);
            *best = cost.min(*best);
        }
    }

    let mut selected = vec![false; objects.len()];
    let mut covered = HashSet::new();
    let mut bundle = Vec::new();
    let mut fields = HashSet::new();
    let mut pending = BTreeSet::new();
    'roots: for root in 0..objects.len() {
        if selected[root] {
            continue;
        }
        // Follow producer dependencies in column order. An oversized bundle
        // consumes no budget and contributes no field coverage.
        bundle.clear();
        fields.clear();
        pending.clear();
        let mut available = remaining;
        let mut next = Some(root);
        while let Some(index) = next {
            let object = &objects[index];
            let Some(rest) = available.checked_sub(object.live) else {
                continue 'roots;
            };
            available = rest;
            bundle.push(index);
            fields.extend(object.fields(plan));
            if let Some(required) = object.required_fields(plan) {
                pending.extend(required.iter().copied());
            }
            next = None;
            while let Some(field) = pending.pop_first() {
                if !covered.contains(&field) && !fields.contains(&field) {
                    next = Some(providers[&field].1);
                    break;
                }
            }
        }
        remaining = available;
        covered.extend(fields.drain());
        for &index in &bundle {
            selected[index] = true;
        }
    }
    let mut selected = selected.into_iter();
    objects.retain(|_| selected.next().unwrap());
}

#[derive(Debug, PartialEq, Eq)]
enum CopyUnit {
    /// Combined span <= max_span; fetched in one GET and sliced back into original ranges.
    Coalesced {
        span: Range<u64>,
        ranges: Vec<Range<u64>>,
    },
    /// Single live range > max_span; streamed directly via `copy_range`.
    Streamed { range: Range<u64> },
}

fn plan_copy_units(
    ranges: &BTreeMap<u64, u64>,
    gap_threshold: u64,
    max_span: u64,
) -> Result<Vec<CopyUnit>> {
    let max_span = max_span.min(isize::MAX as u64).max(1);
    let mut units = Vec::new();
    let mut cur_span: Option<Range<u64>> = None;
    let mut cur_ranges: Vec<Range<u64>> = Vec::new();

    for (&start, &end) in ranges {
        if start >= end {
            return Err(Error::internal(format!(
                "Invalid live range {start}..{end}"
            )));
        }
        let len = end - start;
        if len > max_span {
            if let Some(span) = cur_span.take() {
                units.push(CopyUnit::Coalesced {
                    span,
                    ranges: std::mem::take(&mut cur_ranges),
                });
            }
            units.push(CopyUnit::Streamed { range: start..end });
            continue;
        }
        match &mut cur_span {
            Some(span) => {
                if start < span.end {
                    return Err(Error::internal(format!(
                        "Overlapping planned ranges {}..{} and {start}..{end}",
                        span.start, span.end
                    )));
                }
                let gap = start - span.end;
                let merged_len = end - span.start;
                if gap <= gap_threshold && merged_len <= max_span {
                    span.end = end;
                    cur_ranges.push(start..end);
                } else {
                    let finished_span = span.clone();
                    units.push(CopyUnit::Coalesced {
                        span: finished_span,
                        ranges: std::mem::take(&mut cur_ranges),
                    });
                    *span = start..end;
                    cur_ranges.push(start..end);
                }
            }
            None => {
                cur_span = Some(start..end);
                cur_ranges.push(start..end);
            }
        }
    }
    if let Some(span) = cur_span {
        units.push(CopyUnit::Coalesced {
            span,
            ranges: cur_ranges,
        });
    }
    Ok(units)
}

struct AbortOnDropHandle<T>(tokio::task::JoinHandle<T>);

impl<T> Drop for AbortOnDropHandle<T> {
    fn drop(&mut self) {
        self.0.abort();
    }
}

impl<T> Future for AbortOnDropHandle<T> {
    type Output = std::result::Result<T, tokio::task::JoinError>;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        Pin::new(&mut self.0).poll(cx)
    }
}

struct LazyPackReader {
    store: Arc<Storage>,
    path: Path,
    size: u64,
    reader: OnceCell<Arc<dyn Reader>>,
}

impl LazyPackReader {
    async fn get_or_open(&self) -> Result<Arc<dyn Reader>> {
        let reader = self
            .reader
            .get_or_try_init(|| async {
                let opened: Arc<dyn Reader> = self
                    .store
                    .open_with_size_u64(&self.path, self.size)
                    .await?
                    .into();
                Ok::<_, Error>(opened)
            })
            .await?;
        Ok(Arc::clone(reader))
    }
}

enum PendingCopyItem {
    Coalesced {
        obj_idx: usize,
        limit: u64,
        pack: Arc<LazyPackReader>,
        span: Range<u64>,
        ranges: Vec<Range<u64>>,
    },
    Streamed {
        obj_idx: usize,
        limit: u64,
        pack: Arc<LazyPackReader>,
        range: Range<u64>,
        max_request_size: usize,
    },
}

struct CoalescedFetchArgs {
    obj_idx: usize,
    limit: u64,
    pack: Arc<LazyPackReader>,
    span: Range<u64>,
    ranges: Vec<Range<u64>>,
    limiter: Arc<StoreConcurrencyLimiter>,
    byte_permit: OwnedSemaphorePermit,
}

struct FetchedUnit {
    obj_idx: usize,
    limit: u64,
    span: Range<u64>,
    ranges: Vec<Range<u64>>,
    bytes: Bytes,
    _byte_permit: OwnedSemaphorePermit,
}

async fn fetch_coalesced_unit(args: CoalescedFetchArgs) -> Result<FetchedUnit> {
    let expected = args.span.end - args.span.start;
    let bytes = {
        let _io_permit = args.limiter.acquire(&args.pack.store).await?;
        let reader = args.pack.get_or_open().await?;
        reader.get_range_u64(args.span.clone()).await?
    };
    if bytes.len() as u64 != expected {
        return Err(Error::io(format!(
            "Blob source '{}' returned {} bytes for range {}..{}",
            args.pack.path,
            bytes.len(),
            args.span.start,
            args.span.end
        )));
    }
    Ok(FetchedUnit {
        obj_idx: args.obj_idx,
        limit: args.limit,
        span: args.span,
        ranges: args.ranges,
        bytes,
        _byte_permit: args.byte_permit,
    })
}

struct PackWriterState<'a> {
    table: &'a Table,
    inventory: &'a BlobPayloadInventory,
    metrics: &'a mut PackEvacuationMetrics,
    writer: Option<ManagedBlobWriter>,
    used: u64,
    pack_limit: u64,
}

impl PackWriterState<'_> {
    async fn prepare_for(&mut self, bytes_len: u64, limit: u64) -> Result<&mut ManagedBlobWriter> {
        if self.used.saturating_add(bytes_len) > self.pack_limit.min(limit)
            && let Some(full) = self.writer.take()
        {
            full.finish().await?;
            self.used = 0;
            self.pack_limit = u64::MAX;
        }
        if self.writer.is_none() {
            let output = &self.table.state.storage;
            let next =
                ManagedBlobWriter::try_new((**output).clone(), self.table.state.base.clone(), None)
                    .await?;
            self.inventory.record(output, next.path());
            self.writer = Some(next);
            self.metrics.packs_written += 1;
        }
        self.writer
            .as_mut()
            .ok_or_else(|| Error::internal("Missing pack writer"))
    }

    fn record_write(&mut self, bytes_len: u64, limit: u64) {
        self.used += bytes_len;
        self.pack_limit = self.pack_limit.min(limit);
    }

    async fn finish(mut self) -> Result<()> {
        if let Some(writer) = self.writer.take() {
            writer.finish().await?;
        }
        Ok(())
    }
}

async fn write_fetched_unit(
    writer_state: &mut PackWriterState<'_>,
    fetched: FetchedUnit,
    moved: &mut Vec<Relocated>,
) -> Result<()> {
    let span_start = fetched.span.start;
    for old in fetched.ranges {
        let bytes_len = old.end - old.start;
        let active = writer_state.prepare_for(bytes_len, fetched.limit).await?;
        let rel_start = usize::try_from(old.start - span_start)
            .map_err(|_| Error::invalid_input("Coalesced blob slice offset exceeds usize::MAX"))?;
        let rel_end = usize::try_from(old.end - span_start)
            .map_err(|_| Error::invalid_input("Coalesced blob slice offset exceeds usize::MAX"))?;
        let BlobDescriptor::Managed { uri, offset, .. } = active
            .copy_bytes(&fetched.bytes[rel_start..rel_end])
            .await?
        else {
            return Err(Error::internal("Expected Managed payload"));
        };
        moved.push(Relocated { old, uri, offset });
        writer_state.record_write(bytes_len, fetched.limit);
    }
    // `fetched` drops here, releasing both `Bytes` and `_byte_permit`.
    Ok(())
}

async fn copy_selected(
    table: &Table,
    selected: Vec<Selected>,
    bases: Bases,
    metrics: &mut PackEvacuationMetrics,
    inventory: &BlobPayloadInventory,
) -> Result<Relocations> {
    let limiter = Arc::new(StoreConcurrencyLimiter::default());
    limiter.register(&table.state.storage);
    let mut keys = Vec::with_capacity(selected.len());
    let mut moved_by_obj = Vec::with_capacity(selected.len());
    let mut pending = VecDeque::new();
    let mut max_store_io = 1_usize;

    for Selected {
        key,
        candidate,
        limit,
        size,
        live,
    } in selected
    {
        let obj_idx = keys.len();
        let dead = size - live;
        let ranges = candidate.ranges;
        metrics.objects_evacuated += 1;
        metrics.live_bytes_rewritten = metrics
            .live_bytes_rewritten
            .checked_add(live)
            .ok_or_else(|| Error::invalid_input("Evacuation byte count overflow"))?;
        metrics.estimated_bytes_reclaimed += dead;
        keys.push(key);
        moved_by_obj.push(Vec::with_capacity(ranges.len()));
        if ranges.is_empty() {
            continue;
        }
        let store = bases.store_arc(candidate.request.store)?;
        limiter.register(&store);
        max_store_io = max_store_io.max(store.io_parallelism().max(1));
        let gap_threshold = (store.block_size() as u64).min(COALESCE_MAX_GAP_BYTES);
        let max_span = COALESCE_MAX_SPAN_BYTES.min(store.max_iop_size().max(1));
        let max_request_size = usize::try_from(max_span).unwrap_or(usize::MAX);
        let units = plan_copy_units(&ranges, gap_threshold, max_span)?;
        let pack = Arc::new(LazyPackReader {
            store,
            path: candidate.request.path,
            size,
            reader: OnceCell::new(),
        });
        for unit in units {
            match unit {
                CopyUnit::Coalesced { span, ranges } => {
                    pending.push_back(PendingCopyItem::Coalesced {
                        obj_idx,
                        limit,
                        pack: pack.clone(),
                        span,
                        ranges,
                    })
                }
                CopyUnit::Streamed { range } => pending.push_back(PendingCopyItem::Streamed {
                    obj_idx,
                    limit,
                    pack: pack.clone(),
                    range,
                    max_request_size,
                }),
            }
        }
    }

    let budget_permits = (COPY_PREFETCH_BUDGET_BYTES as u64 / COPY_PREFETCH_UNIT_BYTES) as usize;
    let byte_sem = Arc::new(Semaphore::new(budget_permits));
    let prefetch_window = max_store_io.clamp(1, MAX_COPY_PREFETCH_CHUNKS);
    let mut in_flight: FuturesOrdered<AbortOnDropHandle<Result<FetchedUnit>>> =
        FuturesOrdered::new();
    let mut writer_state = PackWriterState {
        table,
        inventory,
        metrics,
        writer: None,
        used: 0,
        pack_limit: u64::MAX,
    };

    loop {
        while in_flight.len() < prefetch_window {
            let Some(PendingCopyItem::Coalesced { span, .. }) = pending.front() else {
                break;
            };
            let cost = (span.end - span.start)
                .div_ceil(COPY_PREFETCH_UNIT_BYTES)
                .max(1) as u32;
            let Ok(byte_permit) = byte_sem.clone().try_acquire_many_owned(cost) else {
                break;
            };
            let Some(PendingCopyItem::Coalesced {
                obj_idx,
                limit,
                pack,
                span,
                ranges,
            }) = pending.pop_front()
            else {
                break;
            };
            let args = CoalescedFetchArgs {
                obj_idx,
                limit,
                pack,
                span,
                ranges,
                limiter: limiter.clone(),
                byte_permit,
            };
            in_flight.push_back(AbortOnDropHandle(tokio::spawn(fetch_coalesced_unit(args))));
        }

        if let Some(ready) = in_flight.next().await {
            let fetched = ready.map_err(|err| {
                Error::internal(format!("Blob pack prefetch task failed: {err}"))
            })??;
            let obj_idx = fetched.obj_idx;
            // Rotating a pack can PUT to the primary while later GETs are
            // still in flight. The completed fetch already released its permit.
            let _output = limiter.acquire(&table.state.storage).await?;
            write_fetched_unit(&mut writer_state, fetched, &mut moved_by_obj[obj_idx]).await?;
            continue;
        }

        let Some(item) = pending.pop_front() else {
            break;
        };
        match item {
            PendingCopyItem::Streamed {
                obj_idx,
                limit,
                pack,
                range,
                max_request_size,
            } => {
                let bytes_len = range.end - range.start;
                let _io_permit = limiter.acquire(&pack.store).await?;
                let reader = pack.get_or_open().await?;
                let active = writer_state.prepare_for(bytes_len, limit).await?;
                let BlobDescriptor::Managed { uri, offset, .. } = active
                    .copy_range(reader.as_ref(), range.clone(), max_request_size)
                    .await?
                else {
                    return Err(Error::internal("Expected Managed payload"));
                };
                moved_by_obj[obj_idx].push(Relocated {
                    old: range,
                    uri,
                    offset,
                });
                writer_state.record_write(bytes_len, limit);
            }
            PendingCopyItem::Coalesced {
                obj_idx,
                limit,
                pack,
                span,
                ranges,
            } => {
                let cost = (span.end - span.start)
                    .div_ceil(COPY_PREFETCH_UNIT_BYTES)
                    .max(1) as u32;
                let byte_permit = byte_sem
                    .clone()
                    .acquire_many_owned(cost)
                    .await
                    .map_err(|_| Error::internal("Prefetch budget semaphore closed"))?;
                let fetched = fetch_coalesced_unit(CoalescedFetchArgs {
                    obj_idx,
                    limit,
                    pack,
                    span,
                    ranges,
                    limiter: limiter.clone(),
                    byte_permit,
                })
                .await?;
                write_fetched_unit(&mut writer_state, fetched, &mut moved_by_obj[obj_idx]).await?;
            }
        }
    }

    writer_state.finish().await?;
    let objects = keys.into_iter().zip(moved_by_obj).collect();
    Ok(Relocations { bases, objects })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multipart_buffers_and_cache_limit_rewrite_concurrency() {
        let mib = 1024 * 1024;
        assert_eq!(rewrite_writer_limit(55 * mib), 2);
        assert_eq!(rewrite_writer_limit(60 * mib), 1);
        assert_eq!(rewrite_writer_limit(u64::MAX), 1);
    }

    #[cfg(feature = "aws")]
    use lance_io::storage::{
        StorageParams, StorageRegistry, storage_options::StorageOptionsAccessor,
    };

    #[cfg(feature = "aws")]
    #[tokio::test]
    async fn opendal_alias_shares_snapshot_protection() {
        let options = HashMap::from([
            ("region".into(), "us-east-1".into()),
            ("skip_signature".into(), "true".into()),
            ("use_opendal".into(), "true".into()),
        ]);
        let params = StorageParams {
            storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
                options,
            ))),
            ..Default::default()
        };
        let (store, _) = Storage::from_uri_and_params(
            Arc::new(StorageRegistry::default()),
            "s3://bucket/table",
            &params,
        )
        .await
        .unwrap();
        let mut bases = Bases::default();
        let plain = bases.register(store.clone(), Path::parse("_blobs/shared.blob").unwrap());
        let encoded = bases.register(store, Path::parse("_blobs/%73hared.blob").unwrap());
        assert_ne!(plain.path, encoded.path);
        let mut pinned = PinnedObjects::default();
        pinned.objects.insert(bases.identity(&plain).await.unwrap());
        assert!(pinned.contains(&bases.identity(&encoded).await.unwrap()));
    }

    async fn budget_selection(
        budget: u64,
        objects: Vec<(&str, Vec<Column>)>,
        producers: &[(&str, &[Column])],
    ) -> Vec<String> {
        let store = Arc::new(Storage::memory());
        let mut plan = Plan {
            coverage: HashMap::from([1, 2, 3].map(FieldId::from).map(|id| (id, vec![id]))),
            ..Default::default()
        };
        for (dir, required) in producers {
            let request = plan.bases.register(store.clone(), Path::from(*dir));
            let key = plan.bases.identity(&request).await.unwrap();
            plan.producers
                .insert(key, required.iter().copied().collect());
        }
        for (path, columns) in objects {
            let request = plan.bases.register(store.clone(), Path::from(path));
            store.put(&request.path, b"0123456789").await.unwrap();
            let key = plan.bases.identity(&request).await.unwrap();
            plan.objects.insert(
                key,
                Candidate {
                    request,
                    ranges: BTreeMap::from([(0, 2)]),
                    columns: columns.into_iter().collect(),
                    pack_limit: Some(10),
                },
            );
        }
        let options = PackEvacuationOptions {
            max_bytes_to_rewrite: Some(budget),
            ..Default::default()
        };
        select_objects(&options, &PinnedObjects::default(), &mut plan)
            .await
            .unwrap()
            .into_iter()
            .map(|o| o.candidate.request.path.to_string())
            .collect()
    }

    #[rstest::rstest]
    #[case::exact_fit(4, false, vec!["data/p2/b.blob", "data/p2/c.blob"])]
    #[case::skip_pair(3, true, vec!["packs/d.blob"])]
    #[tokio::test]
    async fn budget_sidecars_together(
        #[case] budget: u64,
        #[case] include_pack: bool,
        #[case] expected: Vec<&str>,
    ) {
        // Both producers contain fields a and b. Only p1 stores b inline.
        let [a, b] = [1, 2].map(FieldId::from);
        let mut objects = vec![
            ("data/p1/a.blob", vec![(1, a)]),
            ("data/p2/b.blob", vec![(2, a)]),
            ("data/p2/c.blob", vec![(2, b)]),
        ];
        if include_pack {
            objects.push(("packs/d.blob", vec![(3, a)]));
        }
        let selected = budget_selection(
            budget,
            objects,
            &[
                ("data/p1", &[(1, a), (1, b)]),
                ("data/p2", &[(2, a), (2, b)]),
            ],
        )
        .await;
        assert_eq!(selected, expected);
    }

    #[tokio::test]
    async fn shared_sidecar_links_producers_across_an_independent_pack() {
        // The shared sidecar covers two fields of p1 and one of p2.
        // Retiring p2 also requires the last sidecar.
        let [a, b, c] = [1, 2, 3].map(FieldId::from);
        let selected = budget_selection(
            6,
            vec![
                ("a/1", vec![(1, a)]),
                ("b/pack", vec![(3, a)]),
                ("c/1", vec![(1, b), (1, c), (2, a)]),
                ("c/2", vec![(2, b)]),
            ],
            &[("a", &[(1, a), (1, b), (1, c)]), ("c", &[(2, a), (2, b)])],
        )
        .await;
        assert_eq!(selected, ["a/1", "c/1", "c/2"]);
    }

    #[tokio::test]
    async fn pins_distinguish_stores_with_the_same_path() {
        let mut bases = Bases::default();
        let key = bases.register(
            Arc::new(Storage::memory()),
            Path::from("_blobs/shared.blob"),
        );
        let other = bases.register(Arc::new(Storage::memory()), key.path.clone());
        let key = bases.identity(&key).await.unwrap();
        let other = bases.identity(&other).await.unwrap();
        let mut pinned = PinnedObjects::default();
        pinned.objects.insert(key.clone());
        assert!(pinned.contains(&key));
        assert!(!pinned.contains(&other));
    }

    #[test]
    fn repeated_ranges_coalesce_during_planning() {
        let mut candidate = Candidate::default();
        for _ in 0..1024 {
            candidate.add_range(10..20);
            candidate.add_range(1..5);
        }
        assert_eq!(candidate.ranges.len(), 2);
        candidate.add_range(3..11);
        assert_eq!(candidate.ranges, BTreeMap::from([(1, 20)]));
    }

    #[rstest::rstest]
    #[case::adjacent_zero_gap(
        BTreeMap::from([(0, 10), (10, 25)]),
        0,
        64 * 1024,
        vec![CopyUnit::Coalesced { span: 0..25, ranges: vec![0..10, 10..25] }]
    )]
    #[case::dead_50_pct(
        BTreeMap::from([(0, 4096), (8192, 12288), (16384, 20480)]),
        64 * 1024,
        8 * 1024 * 1024,
        vec![CopyUnit::Coalesced {
            span: 0..20480,
            ranges: vec![0..4096, 8192..12288, 16384..20480],
        }]
    )]
    #[case::dead_80_pct(
        BTreeMap::from([(0, 4096), (20480, 24576), (40960, 45056)]),
        64 * 1024,
        8 * 1024 * 1024,
        vec![CopyUnit::Coalesced {
            span: 0..45056,
            ranges: vec![0..4096, 20480..24576, 40960..45056],
        }]
    )]
    #[case::huge_dead_gap_splits(
        BTreeMap::from([(0, 4096), (50 * 1024 * 1024, 50 * 1024 * 1024 + 4096)]),
        64 * 1024,
        8 * 1024 * 1024,
        vec![
            CopyUnit::Coalesced { span: 0..4096, ranges: vec![0..4096] },
            CopyUnit::Coalesced {
                span: 50 * 1024 * 1024..50 * 1024 * 1024 + 4096,
                ranges: vec![50 * 1024 * 1024..50 * 1024 * 1024 + 4096],
            },
        ]
    )]
    #[case::span_cap_splits(
        BTreeMap::from([(0, 40_000), (40_000, 80_000), (80_000, 120_000)]),
        64 * 1024,
        64 * 1024,
        vec![
            CopyUnit::Coalesced { span: 0..40_000, ranges: vec![0..40_000] },
            CopyUnit::Coalesced { span: 40_000..80_000, ranges: vec![40_000..80_000] },
            CopyUnit::Coalesced { span: 80_000..120_000, ranges: vec![80_000..120_000] },
        ]
    )]
    #[case::huge_single_blob_streams(
        BTreeMap::from([
            (0, 4096),
            (8192, 8192 + 128 * 1024 * 1024),
            (8192 + 128 * 1024 * 1024 + 4096, 8192 + 128 * 1024 * 1024 + 8192),
        ]),
        64 * 1024,
        8 * 1024 * 1024,
        vec![
            CopyUnit::Coalesced { span: 0..4096, ranges: vec![0..4096] },
            CopyUnit::Streamed { range: 8192..8192 + 128 * 1024 * 1024 },
            CopyUnit::Coalesced {
                span: 8192 + 128 * 1024 * 1024 + 4096..8192 + 128 * 1024 * 1024 + 8192,
                ranges: vec![8192 + 128 * 1024 * 1024 + 4096..8192 + 128 * 1024 * 1024 + 8192],
            },
        ]
    )]
    #[case::offsets_above_4gib(
        BTreeMap::from([
            ((1u64 << 32) + 1024, (1u64 << 32) + 5120),
            ((1u64 << 32) + 9216, (1u64 << 32) + 13312),
        ]),
        64 * 1024,
        8 * 1024 * 1024,
        vec![CopyUnit::Coalesced {
            span: (1u64 << 32) + 1024..(1u64 << 32) + 13312,
            ranges: vec![
                (1u64 << 32) + 1024..(1u64 << 32) + 5120,
                (1u64 << 32) + 9216..(1u64 << 32) + 13312,
            ],
        }]
    )]
    fn plan_copy_units_coalescing_edge_cases(
        #[case] ranges: BTreeMap<u64, u64>,
        #[case] gap_threshold: u64,
        #[case] max_span: u64,
        #[case] expected: Vec<CopyUnit>,
    ) {
        let planned = plan_copy_units(&ranges, gap_threshold, max_span).unwrap();
        assert_eq!(planned, expected);
    }

    #[tokio::test]
    async fn store_concurrency_limiter_dedups_by_counter_id_and_takes_min_cap() {
        let base = Storage::memory().with_io_parallelism(4).unwrap();
        let alias = base.with_block_size(128 * 1024);
        assert_eq!(
            base.io_tracker().counter_id(),
            alias.io_tracker().counter_id()
        );
        let other = Storage::memory().with_io_parallelism(2).unwrap();
        assert_ne!(
            base.io_tracker().counter_id(),
            other.io_tracker().counter_id()
        );

        let limiter = StoreConcurrencyLimiter::default();
        limiter.register(&base);
        limiter.register(&alias);
        let base_sem = limiter.semaphore_for(&base);
        let alias_sem = limiter.semaphore_for(&alias);
        assert!(Arc::ptr_eq(&base_sem, &alias_sem));
        assert_eq!(base_sem.available_permits(), 4);

        // Tighter registration on the same counter_id shrinks in place.
        limiter.register_with_cap(base.io_tracker().counter_id(), 2);
        assert_eq!(base_sem.available_permits(), 2);
        assert!(Arc::ptr_eq(&base_sem, &limiter.semaphore_for(&alias)));

        // Acquiring in opposite slice orders always orders by counter_id.
        let permits_a = limiter.acquire_many(&[&base, &other]).await.unwrap();
        assert_eq!(permits_a.len(), 2);
        drop(permits_a);
        let permits_b = limiter.acquire_many(&[&other, &alias]).await.unwrap();
        assert_eq!(permits_b.len(), 2);
        drop(permits_b);
        assert_eq!(base_sem.available_permits(), 2);
        assert_eq!(limiter.semaphore_for(&other).available_permits(), 2);
    }
}
