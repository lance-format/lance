// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    ops::Range,
    sync::Arc,
};

use futures::{StreamExt, TryStreamExt, stream};
use lance_core::{
    Error, Result,
    datatypes::{BlobHandling, FieldId, Schema},
    utils::deletion::DeletionVector,
};
use lance_file::version::ConcreteFileVersion;
use lance_io::object_store::ObjectStore;
use lance_io::stream::{BatchStream, RecordBatchStreamAdapter};
use lance_table::feature_flags::MANAGED_BLOBS_META_KEY;
use lance_table::format::DataFile;
use lance_table::transaction::DataReplacementGroup;
use object_store::path::Path;

use super::{
    BlobDescriptor, BlobPayloadInventory, BlobV2BatchRewritePlan, ManagedBlobWriter,
    blob_leaf_paths,
    locate::{BlobLocator, StoredBlob, data_file_key_from_path, join_base_and_relative_path},
    stored_blob_rows,
    thresholds::blob_pack_file_threshold_from_metadata,
};
use crate::{
    Table, TableStorage,
    commit::CommitArtifacts,
    fragment::{FileFragment, FragReadConfig, FragmentReader},
    write::{SeedCollector, WriteParams, write_fragments_direct, writes_blob_v2},
};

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
    stores: HashMap<usize, Arc<ObjectStore>>,
    checked: HashSet<u32>,
}

impl Bases {
    fn register(&mut self, store: Arc<ObjectStore>, path: Path) -> Request {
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

    fn store(&self, id: usize) -> Result<&ObjectStore> {
        self.stores
            .get(&id)
            .map(AsRef::as_ref)
            .ok_or_else(|| Error::internal(format!("Missing Blob store {id}")))
    }

    async fn resolve(&mut self, table: &Table, base: Option<u32>) -> Result<&Request> {
        if !self.roots.contains_key(&base) {
            let root = self.register(
                table.object_store(base).await?,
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

enum PayloadPath<'a> {
    Managed(&'a str),
    Sidecar(Path),
}

struct Source<'a> {
    base: Option<u32>,
    uri: PayloadPath<'a>,
    range: Range<u64>,
}

fn source<'a>(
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
            base: locator.managed_base(base_id, addr)?,
            uri: PayloadPath::Managed(uri),
            range: position..position + size,
        }),
        StoredBlob::Packed {
            blob_id,
            position,
            size,
        } => {
            let (base, path) = locator.sidecar(addr, blob_id)?;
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
    fn add_range(&mut self, mut range: Range<u64>) {
        if let Some((&start, &end)) = self.ranges.range(..=range.start).next_back()
            && end > range.start
        {
            if end >= range.end {
                return;
            }
            range.start = start;
        }
        while let Some((&start, &end)) = self.ranges.range(range.start..range.end).next() {
            self.ranges.remove(&start);
            range.end = range.end.max(end);
        }
        self.ranges.insert(range.start, range.end);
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

    pub(super) fn replacement(
        &self,
        locator: &mut BlobLocator<'_>,
        addr: u64,
        blob: StoredBlob<'_>,
    ) -> Result<Option<BlobDescriptor>> {
        let Some(source) = source(locator, addr, blob)? else {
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

async fn descriptors(fragment: &FileFragment, schema: &Schema) -> Result<BatchStream> {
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
        FragReadConfig::default()
            .with_ignore_deletions(true)
            .with_row_address(true),
    )
    .await?;
    Ok(reader.read_all(1024).await?.buffered(1).boxed())
}

#[derive(Eq, Hash, PartialEq)]
struct SnapshotRoots {
    primary: Request,
    bases: Vec<(u32, String, bool)>,
}

#[derive(Eq, Hash, PartialEq)]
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
    stores: HashMap<usize, Arc<ObjectStore>>,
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

async fn physical_references(
    table: &Table,
    bases: &mut Bases,
    fragment: &FileFragment,
    file: &DataFile,
    field: FieldId,
) -> Result<Vec<ObjectKey>> {
    let references = super::managed::managed_column_references(fragment, file, field).await?;
    let mut keys = Vec::with_capacity(references.len());
    for (base, uri) in references {
        let root = bases.resolve(table, base).await?;
        let request = Request {
            store: root.store,
            path: join_base_and_relative_path(&root.path, &uri)?,
        };
        keys.push(bases.identity(&request).await?);
    }
    Ok(keys)
}

/// A retained file protects every physical slot, including deleted rows and overlays.
pub async fn pinned_paths(table: &Table, pinned: &mut PinnedObjects) -> Result<()> {
    let leaves = blob_leaf_paths(table.schema());
    let mut bases = Bases::default();
    // Descriptors may reference any base, independently of the file's own base.
    let mut bindings = table
        .manifest
        .base_paths
        .iter()
        .map(|(&id, base)| (id, base.path.clone(), base.is_dataset_root))
        .collect::<Vec<_>>();
    bindings.sort_unstable();
    let roots = SnapshotRoots {
        primary: bases.resolve(table, None).await?.clone(),
        bases: bindings,
    };
    let visited = pinned.visited.entry(roots).or_default();
    for fragment in table.get_fragments() {
        for file in fragment.metadata().referenced_lance_files() {
            pinned
                .producers
                .insert(producer(table, &mut bases, file).await?);
            for &(field, _) in &leaves {
                let Some(slot) = file.fields.iter().position(|&id| id == field) else {
                    continue;
                };
                let key = RetainedColumn {
                    store: bases.resolve(table, file.base_id).await?.store,
                    path: file.path.clone(),
                    base_id: file.base_id,
                    field,
                    column: file.column_indices.get(slot).copied(),
                };
                if !visited.contains(&key) {
                    pinned.objects.extend(
                        physical_references(table, &mut bases, &fragment, file, field).await?,
                    );
                    visited.insert(key);
                }
            }
        }
    }
    pinned.stores.extend(bases.stores);
    Ok(())
}

async fn rewrite_column(
    table: &Table,
    (id, field): Column,
    locations: Arc<Relocations>,
    artifacts: &mut CommitArtifacts,
) -> Result<DataReplacementGroup> {
    let fragment = table
        .get_fragment(id as usize)
        .ok_or_else(|| Error::internal(format!("Missing fragment {id}")))?;
    let rows = fragment.physical_rows().await?;
    let mut schema = table.schema().project_by_ids(&[field], true);
    schema
        .metadata
        .insert(MANAGED_BLOBS_META_KEY.to_string(), "true".into());
    let mut batches = descriptors(&fragment, &schema).await?;
    let first = batches
        .try_next()
        .await?
        .ok_or_else(|| Error::internal(format!("Empty fragment {id}")))?;
    let plan = Arc::new(
        BlobV2BatchRewritePlan::try_new(&schema, &first.schema(), false, true)?.with_evacuation(
            SlotRewrite {
                deletions: fragment.get_deletion_vector().await?,
                locations,
            },
        ),
    );
    let output = plan.output_schema().clone();
    let snapshot = Arc::new(table.clone());
    let prepared = stream::once(async move { Ok(first) })
        .chain(batches)
        .and_then(move |batch| {
            let plan = plan.clone();
            let snapshot = snapshot.clone();
            async move { plan.transform_batch(&snapshot, batch).await }
        });
    let data = Box::pin(RecordBatchStreamAdapter::new(output, prepared));
    let params = WriteParams {
        // Prepared External descriptors already belong to this snapshot.
        allow_external_blob_outside_bases: true,
        max_rows_per_file: rows,
        max_bytes_per_file: usize::MAX,
        ..Default::default()
    };
    let written = write_fragments_direct(
        table.manifest.data_storage_format.lance_file_format(),
        Some(table),
        table.state.object_store.clone(),
        &table.state.base,
        &schema,
        data,
        params,
        None,
        SeedCollector::disabled(),
        Some(vec![rows]),
        None,
        artifacts.blob_payloads.clone(),
        true,
        None,
    )
    .await?;
    // Register only this writer's output, including files rejected by layout checks.
    let staged = &mut artifacts.data_fragments;
    let start = staged.len();
    staged.extend(written);
    let [replacement] = &staged[start..] else {
        return Err(Error::internal(format!(
            "Expected one replacement for fragment {id}"
        )));
    };
    if replacement.physical_rows != Some(rows) || replacement.files.len() != 1 {
        return Err(Error::internal(format!(
            "Invalid replacement layout for fragment {id}"
        )));
    }
    Ok(DataReplacementGroup(id, replacement.files[0].clone()))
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
    let inventory = artifacts.blob_payloads.get_or_insert_default();
    let locations = copy_selected(table, selected, plan.bases, &mut metrics, inventory).await?;
    let locations = Arc::new(locations);
    let mut replacements = Vec::with_capacity(plan.columns.len());
    let mut previous = None;
    for column in plan.columns {
        if previous != Some(column.0) {
            metrics.fragments_rewritten += 1;
            previous = Some(column.0);
        }
        replacements.push(rewrite_column(table, column, locations.clone(), artifacts).await?);
    }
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
    for fragment in table.get_fragments() {
        let id = fragment.metadata().id;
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
                for (field, _) in &leaves {
                    if file.fields.contains(field) {
                        unchanged.objects.extend(
                            physical_references(table, &mut bases, &fragment, file, *field).await?,
                        );
                    }
                }
            }
        }
        let dv = fragment.get_deletion_vector().await?;
        for (field, ancestry) in &leaves {
            if !coverage.contains_key(field) {
                if !options.force {
                    for file in fragment
                        .metadata()
                        .files
                        .iter()
                        .filter(|file| file.fields.contains(field))
                    {
                        unchanged.objects.extend(
                            physical_references(table, &mut bases, &fragment, file, *field).await?,
                        );
                    }
                }
                continue;
            }
            let column = (id, *field);
            if options.force && dv.is_some() {
                columns.insert(column);
            }
            let leaf = ancestry
                .last()
                .ok_or_else(|| Error::internal("Missing Blob leaf"))?;
            let limit = blob_pack_file_threshold_from_metadata(&leaf.metadata, &leaf.name)? as u64;
            let mut locator = BlobLocator::new(table, *field);
            let projection = table.schema().project_by_ids(&[*field], true);
            let mut batches = descriptors(&fragment, &projection).await?;
            while let Some(batch) = batches.try_next().await? {
                for row in stored_blob_rows(&batch, ancestry)? {
                    let (addr, blob) = row?;
                    let Some(source) = source(&mut locator, addr, blob)? else {
                        continue;
                    };
                    bases.validate(table, &storage, &source).await?;
                    let request = bases.request(&source)?;
                    let key = bases.identity(&request).await?;
                    let candidate = objects.entry(key).or_insert_with(|| Candidate {
                        request,
                        ..Default::default()
                    });
                    let range = source.range;
                    let deleted = dv.as_ref().is_some_and(|dv| dv.contains(addr as u32));
                    candidate.columns.insert(column);
                    candidate.pack_limit = Some(limit.min(candidate.pack_limit.unwrap_or(limit)));
                    if !deleted && !range.is_empty() {
                        candidate.add_range(range);
                    }
                }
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

async fn select_objects(
    options: &PackEvacuationOptions,
    pinned: &PinnedObjects,
    plan: &mut Plan,
) -> Result<Vec<Selected>> {
    let mut selected = Vec::new();
    for (key, candidate) in std::mem::take(&mut plan.objects) {
        let Some(limit) = candidate.pack_limit else {
            continue;
        };
        if !options.force && (plan.unchanged.contains(&key) || pinned.contains(&key)) {
            continue;
        }
        let size = match plan
            .bases
            .store(candidate.request.store)?
            .size(&candidate.request.path)
            .await
        {
            Ok(size) => size,
            Err(error) if candidate.ranges.is_empty() && error.is_not_found() => 0,
            Err(error) => return Err(error),
        };
        if candidate
            .ranges
            .last_key_value()
            .is_some_and(|(_, &end)| end > size)
        {
            return Err(Error::invalid_input(format!(
                "Live range exceeds {size} bytes in {}",
                candidate.request.path
            )));
        }
        let live = candidate
            .ranges
            .iter()
            .map(|(start, end)| end - start)
            .sum::<u64>();
        let dead = size - live;
        if !options.force
            && (dead == 0
                || (dead as f64) < size as f64 * options.min_dead_bytes_ratio
                || (dead as f64) < live as f64 * options.min_reclaim_to_rewrite_ratio)
        {
            continue;
        }
        selected.push(Selected {
            key,
            candidate,
            limit,
            size,
            live,
        });
    }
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

async fn copy_selected(
    table: &Table,
    selected: Vec<Selected>,
    bases: Bases,
    metrics: &mut PackEvacuationMetrics,
    inventory: &BlobPayloadInventory,
) -> Result<Relocations> {
    let mut locations = BTreeMap::new();
    let mut writer: Option<ManagedBlobWriter> = None;
    let mut used = 0_u64;
    let mut pack_limit = u64::MAX;
    for Selected {
        key,
        candidate,
        limit,
        size,
        live,
        ..
    } in selected
    {
        let dead = size - live;
        let ranges = candidate.ranges;
        metrics.objects_evacuated += 1;
        metrics.live_bytes_rewritten = metrics
            .live_bytes_rewritten
            .checked_add(live)
            .ok_or_else(|| Error::invalid_input("Evacuation byte count overflow"))?;
        metrics.estimated_bytes_reclaimed += dead;
        let mut moved = Vec::with_capacity(ranges.len());
        if !ranges.is_empty() {
            let reader = bases
                .store(candidate.request.store)?
                .open_with_size_u64(&candidate.request.path, size)
                .await?;
            for (start, end) in ranges {
                let old = start..end;
                let bytes = old.end - old.start;
                if used.saturating_add(bytes) > pack_limit.min(limit)
                    && let Some(full) = writer.take()
                {
                    full.finish().await?;
                    used = 0;
                    pack_limit = u64::MAX;
                }
                if writer.is_none() {
                    let output = &table.state.object_store;
                    let next = ManagedBlobWriter::try_new(
                        (**output).clone(),
                        table.state.base.clone(),
                        None,
                    )
                    .await?;
                    inventory.record(output, next.path());
                    writer = Some(next);
                    metrics.packs_written += 1;
                }
                let active = writer
                    .as_mut()
                    .ok_or_else(|| Error::internal("Missing pack writer"))?;
                let BlobDescriptor::Managed { uri, offset, .. } =
                    active.copy_range(reader.as_ref(), old.clone()).await?
                else {
                    return Err(Error::internal("Expected Managed payload"));
                };
                moved.push(Relocated { old, uri, offset });
                used += bytes;
                pack_limit = pack_limit.min(limit);
            }
        }
        locations.insert(key, moved);
    }
    if let Some(writer) = writer {
        writer.finish().await?;
    }
    Ok(Relocations {
        bases,
        objects: locations,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "aws")]
    use lance_io::object_store::{
        ObjectStoreParams, ObjectStoreRegistry, storage_options::StorageOptionsAccessor,
    };

    #[cfg(feature = "aws")]
    #[tokio::test]
    async fn opendal_alias_shares_snapshot_protection() {
        let options = HashMap::from([
            ("region".into(), "us-east-1".into()),
            ("skip_signature".into(), "true".into()),
            ("use_opendal".into(), "true".into()),
        ]);
        let params = ObjectStoreParams {
            storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
                options,
            ))),
            ..Default::default()
        };
        let (store, _) = ObjectStore::from_uri_and_params(
            Arc::new(ObjectStoreRegistry::default()),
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
        let store = Arc::new(ObjectStore::memory());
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
            Arc::new(ObjectStore::memory()),
            Path::from("_blobs/shared.blob"),
        );
        let other = bases.register(Arc::new(ObjectStore::memory()), key.path.clone());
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
}
