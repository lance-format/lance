// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::{
    collections::{HashMap, HashSet},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use super::fragment::{BaseSchedulers, FileFragment, FragReadConfig};
use super::group_actions::{self, AddColumnsGrouping};
use super::hash_joiner::HashJoiner;
use super::updater::ColumnGroupWriteTarget;
use super::{
    Dataset,
    transaction::{Operation, TransactionBuilder},
    write::{TargetBaseInfo, cleanup_data_fragments},
};
use crate::dataset::mem_wal::DatasetMemWalExt;
use crate::index::loading::load_all_indices;
use crate::{Error, Result, io::exec::Planner};
use arrow::compute::can_cast_types;
use arrow_array::cast::AsArray;
use arrow_array::{Array, RecordBatch, RecordBatchReader};
use arrow_buffer::NullBuffer;
use arrow_ipc::writer::{DictionaryTracker, IpcDataGenerator, IpcWriteOptions};
use arrow_schema::{DataType, Field as ArrowField, IntervalUnit, Schema as ArrowSchema};
use datafusion::common::Column;
use datafusion::execution::SendableRecordBatchStream;
use datafusion::logical_expr::Expr;
use futures::stream::{FuturesOrdered, StreamExt, TryStreamExt};
use lance_arrow::json::convert_lance_json_to_arrow;
use lance_arrow::{
    ARROW_EXT_META_KEY, ARROW_EXT_NAME_KEY, BLOB_DEDICATED_SIZE_THRESHOLD_META_KEY,
    BLOB_INLINE_SIZE_THRESHOLD_META_KEY, BLOB_META_KEY, BLOB_PACK_FILE_SIZE_THRESHOLD_META_KEY,
    FieldExt, SchemaExt,
};
use lance_core::ROW_ID;
use lance_core::datatypes::{
    BlobHandling, Field, LANCE_FIELD_ID_KEY, LANCE_UNENFORCED_CLUSTERING_KEY_POSITION,
    LANCE_UNENFORCED_PRIMARY_KEY, LANCE_UNENFORCED_PRIMARY_KEY_POSITION, Schema,
    format_field_path_minimal,
};
use lance_datafusion::projection::{OutputColumn, ProjectionPlan};
use lance_datafusion::utils::StreamingWriteSource;
use lance_encoding::constants::{
    ALP_META_KEY, AXIS_DELTA_META_KEY, BSS_META_KEY, COMPRESSION_LEVEL_META_KEY,
    COMPRESSION_META_KEY, DICT_DIVISOR_META_KEY, DICT_MAX_SIZE_META_KEY, DICT_SIZE_RATIO_META_KEY,
    DICT_VALUES_COMPRESSION_LEVEL_META_KEY, DICT_VALUES_COMPRESSION_META_KEY, GENERAL_META_KEY,
    MINICHUNK_SIZE_META_KEY, PACKED_STRUCT_LEGACY_META_KEY, PACKED_STRUCT_META_KEY,
    RLE_THRESHOLD_META_KEY, STRUCTURAL_ENCODING_META_KEY,
};
use lance_file::version::ConcreteFileVersion;
use lance_file::writer::FileWriterOptions;
use lance_io::scheduler::{ScanScheduler, SchedulerConfig};
use lance_io::storage::join_relative_path;
use lance_table::format::column_manifest::{
    COLUMN_GROUP_NAME_KEY, COLUMN_GROUP_VERSION_KEY, field_contains_blob,
};
use lance_table::format::overlay::staleness::field_affects_index;
use lance_table::format::{
    ColumnGroupDefinition, ColumnManifestRef, DataFile, Fragment, IndexMetadata,
    MAX_COLUMN_GROUP_FILES_PER_FRAGMENT, apply_column_metadata_alteration,
    overlay::TOMBSTONE_FIELD_ID, plan_metadata_alter_columns, top_level_owner_map,
};
use lance_table::system_index::mem_wal::UnsupportedSchemaChange;
use lance_table::transaction::action::{
    Action, AddDataFile, AlterField, CompositeOperation, DropColumnGroup, DropField, DropIndex,
    FieldRef, Ref, TombstoneFieldData, UpdateColumnGroup, UserStep,
};
use lance_table_runtime::fragment::{
    writer_default_data_cache_bytes, writer_options_for_memory_budget,
};
use lance_table_runtime::write::ColumnGroupMode;

pub use lance_table::format::ColumnAlteration;

mod blob_copy;
mod cast;
pub mod optimize;

use blob_copy::{plain_descriptor_batch, plain_descriptor_schema};
use optimize::{ChainedNewColumnTransformOptimizer, NewColumnTransformOptimizer};

/// Field metadata that declares the unenforced primary and clustering keys.
const KEY_METADATA: [&str; 3] = [
    LANCE_UNENFORCED_PRIMARY_KEY,
    LANCE_UNENFORCED_PRIMARY_KEY_POSITION,
    LANCE_UNENFORCED_CLUSTERING_KEY_POSITION,
];

// Casts assign new field IDs and write replacement files, so field IDs and
// writer-only encoding options are reset instead of copied.
const RESET_ON_CAST_METADATA: [&str; 20] = [
    LANCE_FIELD_ID_KEY,
    COMPRESSION_META_KEY,
    COMPRESSION_LEVEL_META_KEY,
    GENERAL_META_KEY,
    AXIS_DELTA_META_KEY,
    RLE_THRESHOLD_META_KEY,
    MINICHUNK_SIZE_META_KEY,
    DICT_DIVISOR_META_KEY,
    DICT_SIZE_RATIO_META_KEY,
    DICT_MAX_SIZE_META_KEY,
    DICT_VALUES_COMPRESSION_META_KEY,
    DICT_VALUES_COMPRESSION_LEVEL_META_KEY,
    PACKED_STRUCT_LEGACY_META_KEY,
    PACKED_STRUCT_META_KEY,
    STRUCTURAL_ENCODING_META_KEY,
    BSS_META_KEY,
    ALP_META_KEY,
    BLOB_DEDICATED_SIZE_THRESHOLD_META_KEY,
    BLOB_INLINE_SIZE_THRESHOLD_META_KEY,
    BLOB_PACK_FILE_SIZE_THRESHOLD_META_KEY,
];
const RESERVED_METADATA_PREFIXES: [&str; 4] =
    ["lance:", "lance-schema:", "lance-encoding:", "ARROW:"];

fn validate_cast_decoding_metadata(field: &Field, path: &str) -> Result<()> {
    if let Some(key) = field.metadata.keys().find(|key| {
        matches!(
            key.as_str(),
            BLOB_META_KEY | ARROW_EXT_NAME_KEY | ARROW_EXT_META_KEY
        )
    }) {
        return Err(Error::invalid_input(format!(
            "Cannot cast column \"{path}\" because field \"{}\" has metadata key \"{key}\": \
             casts cannot preserve logical or decoding metadata",
            field.name
        )));
    }
    Ok(())
}

fn cast_own_field_metadata(field: &Field, path: &str) -> Result<HashMap<String, String>> {
    validate_cast_decoding_metadata(field, path)?;

    let mut metadata = HashMap::with_capacity(field.metadata.len());
    for (key, value) in &field.metadata {
        if RESET_ON_CAST_METADATA.contains(&key.as_str()) {
            continue;
        }
        if !KEY_METADATA.contains(&key.as_str())
            && RESERVED_METADATA_PREFIXES
                .iter()
                .any(|prefix| key.starts_with(prefix))
        {
            return Err(Error::invalid_input(format!(
                "Cannot cast column \"{path}\" because metadata key \"{key}\" is reserved \
                 and its cast behavior is unknown"
            )));
        }
        metadata.insert(key.clone(), value.clone());
    }
    Ok(metadata)
}

fn cast_field_metadata(
    schema: &Schema,
    field: &Field,
    path: &str,
) -> Result<HashMap<String, String>> {
    let ancestry = schema.field_ancestry_by_id(field.id).ok_or_else(|| {
        Error::invalid_input(format!("Column \"{path}\" does not exist in the dataset"))
    })?;
    for ancestor in ancestry {
        validate_cast_decoding_metadata(ancestor, path)?;
    }

    cast_own_field_metadata(field, path)
}

fn validate_unpaired_source_cast_metadata(field: &Field, path: &str) -> Result<()> {
    let metadata = cast_own_field_metadata(field, path)?;
    if !metadata.is_empty() {
        let mut keys = metadata.keys().map(String::as_str).collect::<Vec<_>>();
        keys.sort_unstable();
        return Err(Error::invalid_input(format!(
            "Cannot cast column \"{path}\" because source field \"{}\" has metadata keys {:?} \
             but no corresponding target field",
            field.name, keys
        )));
    }
    for child in &field.children {
        validate_unpaired_source_cast_metadata(child, path)?;
    }
    Ok(())
}

fn apply_cast_metadata_to_children(source: &Field, target: &mut Field, path: &str) -> Result<()> {
    for (source_child, target_child) in source.children.iter().zip(&mut target.children) {
        let mut metadata = cast_own_field_metadata(source_child, path)?;
        for (key, value) in std::mem::take(&mut target_child.metadata) {
            if !RESET_ON_CAST_METADATA.contains(&key.as_str()) {
                metadata.insert(key, value);
            }
        }
        target_child.metadata = metadata;
        apply_cast_metadata_to_children(source_child, target_child, path)?;
    }

    // Primitive fixed-size lists have no Lance child, so supported list-like
    // casts can leave source fields unpaired. Only writer-only metadata, which
    // the cast resets anyway, may disappear with those fields.
    for source_child in source.children.iter().skip(target.children.len()) {
        validate_unpaired_source_cast_metadata(source_child, path)?;
    }
    Ok(())
}

async fn validate_no_nulls_before_making_non_nullable(dataset: &Dataset, path: &str) -> Result<()> {
    let field = dataset.schema().field(path).ok_or_else(|| {
        Error::invalid_input(format!("Column \"{}\" does not exist in the dataset", path))
    })?;

    if !field.nullable {
        return Ok(());
    }

    // Deleted rows count too: their values stay in the data files, and readers of a
    // fragment's physical rows (the updater behind `add_columns`, an
    // `include_deleted_rows` scan) reject a null in a non-nullable field.
    let mut null_in_deleted_row = false;
    scan_unmasked_nulls(dataset, field, path, |is_deleted| {
        if !is_deleted {
            return Err(Error::invalid_input(format!(
                "Column \"{}\" contains NULL values and cannot be made non-nullable",
                path
            )));
        }
        null_in_deleted_row = true;
        Ok(())
    })
    .await?;
    if null_in_deleted_row {
        return Err(Error::invalid_input(format!(
            "Column \"{}\" cannot be made non-nullable: deleted rows still store NULL values \
             for it. Compact the dataset with materialize_deletions_threshold=0 to remove them \
             first",
            path
        )));
    }

    // An overlay only shadows a base value on read; the base file keeps it.
    if let Some(base) = overlaid_fragments_without_overlays(dataset) {
        scan_unmasked_nulls(&base, field, path, |_| {
            Err(Error::invalid_input(format!(
                "Column \"{}\" cannot be made non-nullable: data overlays hide NULL values \
                 the base data files still store for it. Compact the dataset with \
                 max_overlays_per_fragment=0 to fold the overlays in first",
                path
            )))
        })
        .await?;
    }

    Ok(())
}

/// A view of `dataset` holding only its fragments that carry overlays, with the
/// overlays removed, or `None` when no fragment carries one.
fn overlaid_fragments_without_overlays(dataset: &Dataset) -> Option<Dataset> {
    let fragments: Vec<Fragment> = dataset
        .manifest
        .fragments
        .iter()
        .filter(|fragment| !fragment.overlays.is_empty())
        .map(|fragment| Fragment {
            overlays: Vec::new(),
            ..fragment.clone()
        })
        .collect();
    if fragments.is_empty() {
        return None;
    }
    let mut manifest = dataset.manifest.as_ref().clone();
    manifest.fragments = Arc::new(fragments);
    Some(dataset.with_manifest_view(Arc::new(manifest)))
}

/// Visit NULLs in a field that are not masked by a NULL ancestor struct.
async fn scan_unmasked_nulls(
    dataset: &Dataset,
    field: &Field,
    path: &str,
    mut visit: impl FnMut(bool) -> Result<()>,
) -> Result<()> {
    let schema = dataset.schema();
    let ancestry = schema
        .field_ancestry_by_id(field.id)
        .ok_or_else(|| Error::internal(format!("No ancestry for field \"{path}\"")))?;
    let [root, children @ ..] = ancestry.as_slice() else {
        return Err(Error::internal(format!("No root for field \"{path}\"")));
    };

    // A flattened leaf projection propagates ancestor NULLs onto the leaf.
    // Read just this branch as a struct so we can distinguish the two.
    let dataset = Arc::new(dataset.clone());
    let projection = dataset
        .empty_projection()
        .union_schema(&schema.project_by_ids(&[field.id], true));
    let mut scanner = dataset.scan();
    scanner
        .set_projection_plan(ProjectionPlan::from_physical_projection(
            projection,
            vec![OutputColumn {
                expr: Expr::Column(Column::from_name(&root.name)),
                name: root.name.clone(),
            }],
        ))
        .with_row_id()
        .include_deleted_rows();
    let mut stream = scanner.try_into_stream().await?;
    while let Some(batch) = stream.try_next().await? {
        let mut column = batch
            .column_by_name(&root.name)
            .ok_or_else(|| Error::internal(format!("Validation scan lost field \"{path}\"")))?
            .as_ref();
        let mut ancestor_nulls = None;
        for child in children {
            let parent = column.as_struct_opt().ok_or_else(|| {
                Error::invalid_input(format!(
                    "Cannot validate nullability of field \"{path}\" through a non-struct ancestor"
                ))
            })?;
            ancestor_nulls = NullBuffer::union(ancestor_nulls.as_ref(), parent.nulls());
            column = parent
                .column_by_name(&child.name)
                .ok_or_else(|| Error::internal(format!("Validation scan lost field \"{path}\"")))?
                .as_ref();
        }
        if column.null_count() == 0 {
            continue;
        }

        let row_ids = batch
            .column_by_name(ROW_ID)
            .ok_or_else(|| Error::internal(format!("Validation scan lost {ROW_ID}")))?;
        for row in 0..column.len() {
            if column.is_null(row)
                && ancestor_nulls
                    .as_ref()
                    .is_none_or(|nulls| nulls.is_valid(row))
            {
                // The scanner emits a NULL row ID for physical rows that were deleted.
                visit(row_ids.is_null(row))?;
            }
        }
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq)]
pub struct BatchInfo {
    pub fragment_id: u32,
    pub batch_index: usize,
}

/// A mechanism for saving UDF results.
///
/// This is used to determine if a UDF has already been run on a given input,
/// and to store the results of a UDF for future use.
/// Implementations must preserve batch schema metadata and fragment metadata:
/// they identify the input for which a saved result is valid.
pub trait UDFCheckpointStore: Send + Sync {
    fn get_batch(&self, info: &BatchInfo) -> Result<Option<RecordBatch>>;
    fn insert_batch(&self, info: BatchInfo, batch: RecordBatch) -> Result<()>;
    fn get_fragment(&self, fragment_id: u32) -> Result<Option<Fragment>>;
    fn insert_fragment(&self, fragment: Fragment) -> Result<()>;
}

pub struct BatchUDF {
    /// Computes the new columns for a batch of existing data. As in a scan,
    /// JSON columns are Arrow JSON text and Blob v2 columns are descriptors.
    ///
    /// Without a checkpoint store, batches from different fragments may be
    /// mapped out of order. Batches within a fragment stay in input order.
    #[allow(clippy::type_complexity)]
    pub mapper: Box<dyn Fn(&RecordBatch) -> Result<RecordBatch> + Send + Sync>,
    /// The schema of the returned RecordBatch
    pub output_schema: Arc<ArrowSchema>,
    /// A checkpoint store for the UDF results
    pub result_checkpoint: Option<Arc<dyn UDFCheckpointStore>>,
}

/// A way to define one or more new columns in a dataset
pub enum NewColumnTransform {
    /// A UDF that takes a RecordBatch of existing data and returns a
    /// RecordBatch with the new columns for those corresponding rows. The returned
    /// batch must return the same number of rows as the input batch.
    BatchUDF(BatchUDF),
    /// A set of SQL expressions that define new columns.
    SqlExpressions(Vec<(String, String)>),
    /// A stream of RecordBatches that define new columns.
    Stream(SendableRecordBatchStream),
    /// An iterator of RecordBatches that define new columns.
    Reader(Box<dyn RecordBatchReader + Send>),
    /// Add new columns that are initially all null
    AllNulls(Arc<ArrowSchema>),
}

/// A business-defined column group: a label family and its version.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ColumnGroupKey {
    pub name: String,
    pub version: String,
}

/// How an `add_columns` call places its new fields in the group named by
/// [`ColumnGroupSpec::key`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColumnGroupWriteMode {
    /// The key must not exist; create a new group with this batch's columns.
    NewGeneration,
    /// The key must exist; append this batch's columns to that group.
    Append,
    /// Create the group when the key is missing, append otherwise.
    Ensure,
}

/// The group a single `add_columns` call should write into.
///
/// The group is persisted through explicit V2 group actions
/// (`AddColumnGroup` / `UpdateColumnGroup`) that name the member fields, the
/// business key and the optional base. The legacy
/// [`COLUMN_GROUP_NAME_KEY`] / [`COLUMN_GROUP_VERSION_KEY`] field metadata
/// still written for the new columns is informational only: it is never read
/// for membership, identity or placement.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ColumnGroupSpec {
    pub key: ColumnGroupKey,
    pub mode: ColumnGroupWriteMode,
    /// Columns from this batch that belong to the group. Empty means all new
    /// top-level columns added by the call.
    pub columns: Vec<String>,
    /// Store this call's data files on a registered base instead of the primary
    /// store. The group manifest (and co-locatable index files) follow the
    /// group data to that base.
    pub base_id: Option<u32>,
}

/// A persisted business column group, as returned by
/// [`Dataset::list_column_groups`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ColumnGroupInfo {
    /// Business name, or `None` for a group created by width packing.
    pub name: Option<String>,
    /// Business version/generation, or `None` for an anonymous group.
    pub version: Option<String>,
    /// Registered base holding the group's data and manifest, or `None` for
    /// the dataset root/primary storage.
    pub base_id: Option<u32>,
    /// Internal group id. The commit allocates it from `max_column_group_id`
    /// (the high-water mark); it is independent of the member field ids (zero
    /// is valid) and is never reused.
    pub group_id: u32,
    pub field_ids: Vec<i32>,
    pub field_names: Vec<String>,
    pub manifest_path: String,
    pub manifest_size: Option<u64>,
}

/// The business key of one definition, when it is a named group.
fn column_group_key(definition: &ColumnGroupDefinition) -> Option<(String, String)> {
    (!definition.is_anonymous()).then(|| (definition.name.clone(), definition.version.clone()))
}

/// Pair every authoritative definition with its persisted reference.
///
/// Definitions and references are validated one-to-one, so the reference for a
/// definition only contributes its pointer fields (`manifest_path`/size).
fn manifest_column_groups(
    dataset: &Dataset,
) -> Result<Vec<(ColumnGroupDefinition, ColumnManifestRef)>> {
    let definitions = dataset.manifest.effective_column_groups()?;
    let mut groups = Vec::with_capacity(definitions.len());
    for definition in definitions {
        let reference = dataset
            .manifest
            .column_manifests
            .iter()
            .find(|reference| reference.group_id == definition.group_id)
            .ok_or_else(|| {
                Error::invalid_input(format!(
                    "column group {} has no column-manifest reference",
                    definition.group_id
                ))
            })?
            .clone();
        groups.push((definition, reference));
    }
    Ok(groups)
}

/// List the persisted groups, naming the ones that carry business metadata.
pub(super) fn list_column_groups(dataset: &Dataset) -> Result<Vec<ColumnGroupInfo>> {
    let mut groups = Vec::with_capacity(dataset.manifest.column_manifests.len());
    // Names, members and data base come from the authoritative definitions;
    // the reference only contributes the object pointer.
    for (definition, reference) in manifest_column_groups(dataset)? {
        let key = column_group_key(&definition);
        let field_names = definition
            .field_ids
            .iter()
            .filter_map(|field_id| dataset.schema().field_by_id(*field_id))
            .map(|field| field.name.clone())
            .collect();
        groups.push(ColumnGroupInfo {
            name: key.as_ref().map(|(name, _)| name.clone()),
            version: key.map(|(_, version)| version),
            base_id: definition.base_id,
            group_id: definition.group_id,
            field_ids: definition.field_ids,
            field_names,
            manifest_path: reference.manifest_path,
            manifest_size: reference.manifest_size,
        });
    }
    groups.sort_by_key(|group| group.group_id);
    Ok(groups)
}

fn find_column_group(
    dataset: &Dataset,
    name: &str,
    version: &str,
) -> Result<(ColumnGroupDefinition, ColumnManifestRef)> {
    for (definition, reference) in manifest_column_groups(dataset)? {
        if column_group_key(&definition).is_some_and(|key| key.0 == name && key.1 == version) {
            return Ok((definition, reference));
        }
    }
    Err(Error::invalid_input(format!(
        "column group `{name}` version `{version}` does not exist"
    )))
}

/// Default upper bound on the number of actions one Q4 data commit may carry.
///
/// Moving `n` group data files expands to `n` `TombstoneFieldData`/`AddDataFile`
/// pairs plus the `UpdateColumnGroup` that sets the group's data base, so the
/// estimate is `2 * n + 1`. An oversized move is refused instead of committing
/// an unbounded transaction or silently moving a subset of the group. The
/// design leaves the final value to maintainer and performance confirmation.
const Q4_MAX_DATA_ACTIONS: usize = 4096;

/// Human-readable name for a data base (`None` is the dataset root).
fn describe_data_base(base_id: Option<u32>) -> String {
    match base_id {
        Some(base_id) => format!("base {base_id}"),
        None => "the dataset root".to_string(),
    }
}

/// One live data file whose group columns a Q4 data commit re-binds at the
/// target base.
struct Q4FileMove {
    fragment_id: u64,
    /// Live group fields backed by the file; every one is tombstoned.
    group_fields: Vec<i32>,
    /// New file metadata for the target base, with `fields` and `base_id`
    /// stripped because the action supplies both.
    target_file: DataFile,
    /// The fields bound to the new file, in column order.
    target_fields: Vec<i32>,
    /// The committed file the bytes are copied from.
    source_file: DataFile,
}

/// The physical column index of every entry in `file.fields`.
///
/// V1 files leave `column_indices` empty and address columns by position; a
/// V2 file records its mapping explicitly (and may list extra unbound columns
/// after the fields, which a relocated field set does not carry).
fn physical_column_indices(file: &DataFile) -> Result<Vec<i32>> {
    if file.column_indices.is_empty() {
        return Ok((0..file.fields.len() as i32).collect());
    }
    if file.column_indices.len() < file.fields.len() {
        return Err(Error::internal(format!(
            "data file '{}' records {} column indices for {} fields",
            file.path,
            file.column_indices.len(),
            file.fields.len()
        )));
    }
    Ok(file.column_indices[..file.fields.len()].to_vec())
}

/// Refuse a group that carries a blob member field: blob sidecars and managed
/// blobs stay at the dataset root, so such a group cannot move to a false base.
fn reject_blob_group_on_false_base(
    schema: &Schema,
    definition: &ColumnGroupDefinition,
) -> Result<()> {
    for field_id in &definition.field_ids {
        if let Some(field) = schema.field_by_id(*field_id)
            && field_contains_blob(field)
        {
            return Err(Error::invalid_input(format!(
                "{} cannot move to a registered base because member field '{}' (id {field_id}) \
                 is a blob; blob v2 sidecars and managed blobs stay at the dataset root, so a \
                 blob group must use the root base",
                describe_column_group(definition),
                field.name
            )));
        }
    }
    Ok(())
}

/// Plan the data actions that re-bind every live group file at `target_base`.
///
/// A file is a group data file when it backs at least one live member field of
/// the group. Files whose only live fields belong to the group move whole. A V2
/// file that also holds hidden row-lineage slots or another group's live
/// columns is split without rewriting the bytes: the group's columns are
/// tombstoned out of the old file (which stays on the source base for its
/// remaining slots) and re-bound by a new file at the target with only those
/// columns listed. A legacy V1 file can only be tombstoned whole, so it is
/// refused when it carries anything outside the group.
fn plan_q4_file_moves(
    dataset: &Dataset,
    definition: &ColumnGroupDefinition,
    target_base: u32,
) -> Result<Vec<Q4FileMove>> {
    let schema = dataset.schema();
    let owners = top_level_owner_map(&schema.fields);
    let group_members: HashSet<i32> = definition.field_ids.iter().copied().collect();
    let group_name = describe_column_group(definition);
    let mut moves = Vec::new();
    for fragment in dataset.manifest.fragments.iter() {
        for file in &fragment.files {
            let mut selected: Vec<(usize, i32)> = Vec::new();
            for (position, field_id) in file.fields.iter().enumerate() {
                if *field_id == TOMBSTONE_FIELD_ID {
                    continue;
                }
                if *field_id < 0 {
                    // Hidden row-lineage columns are not schema fields; they
                    // keep the old file alive without belonging to the group.
                    continue;
                }
                let Some(owner) = owners.get(field_id) else {
                    // A dropped field's slot no longer backs a live column.
                    continue;
                };
                if group_members.contains(owner) {
                    selected.push((position, *field_id));
                }
            }
            if selected.is_empty() {
                continue;
            }
            if file.base_id == Some(target_base) {
                // A retry can find the file already at the target base (for
                // example after the data commit succeeded but the index
                // commit failed); it needs no rebind.
                continue;
            }
            if file.base_id != definition.base_id {
                return Err(Error::invalid_input(format!(
                    "{group_name} has data file '{}' on {}, but its definition places the group \
                     on {}; the group's data files must share the group's base",
                    file.path,
                    describe_data_base(file.base_id),
                    describe_data_base(definition.base_id)
                )));
            }
            let selected_field_ids: Vec<i32> =
                selected.iter().map(|(_, field_id)| *field_id).collect();
            let full_file = selected.len() == file.fields.len();
            if file.file_version()? == ConcreteFileVersion::V1 && !full_file {
                return Err(Error::invalid_input(format!(
                    "{group_name} has legacy V1 data file '{}' that covers fields outside the \
                     group (or slots that are not live group fields); a V1 file can only be \
                     tombstoned whole, so it cannot move partially. Rewrite the group's data \
                     into per-group V2 files first (for example with an explicit regroup), or \
                     keep the group on its current base",
                    file.path
                )));
            }
            let mut target_file = file.clone();
            target_file.base_id = None;
            let keeps_existing_mapping =
                file.column_indices.is_empty() || file.column_indices.len() == file.fields.len();
            if full_file && keeps_existing_mapping {
                // Keep the file's column mapping; the action's field list is
                // the original field list.
                target_file.fields = Arc::from(Vec::<i32>::new());
            } else {
                // Extract only this group's columns (V2 files and V1 files
                // with extra unbound columns): the old file keeps its other
                // slots and stays on the source base.
                let physical = physical_column_indices(file)?;
                let mut indices = Vec::with_capacity(selected.len());
                for (position, field_id) in &selected {
                    let index = physical[*position];
                    if index < 0 {
                        return Err(Error::invalid_input(format!(
                            "{group_name} data file '{}' binds field {field_id} with no physical \
                             column; it cannot be relocated",
                            file.path
                        )));
                    }
                    indices.push(index);
                }
                target_file.fields = Arc::from(Vec::<i32>::new());
                target_file.column_indices = indices.into();
            }
            moves.push(Q4FileMove {
                fragment_id: fragment.id,
                group_fields: selected_field_ids.clone(),
                target_file,
                target_fields: selected_field_ids,
                source_file: file.clone(),
            });
        }
    }
    Ok(moves)
}

/// The group's data base in the version before `dataset`'s current version.
///
/// A retry after the Q4 data commit finds the definition already on the target
/// base; the previous version still names the source base and is what tells a
/// stale co-located index from one placed on an explicit fast base.
async fn previous_group_base(dataset: &Dataset, group_id: u32) -> Result<Option<Option<u32>>> {
    let version = dataset.manifest.version;
    if version <= 1 {
        return Ok(None);
    }
    let previous = dataset.checkout_version(version - 1).await?;
    if previous.manifest.version == version {
        return Ok(None);
    }
    let Some(definition) = previous.manifest.group_by_id(group_id)? else {
        return Ok(None);
    };
    Ok(Some(definition.base_id))
}

/// The base the group's co-located indices are expected to be on.
///
/// Before the data commit that is the definition's own base. After it, the
/// definition already names the target and the previous version supplies the
/// old base. A root group's intermediate version keeps its co-located index at
/// the root (`base_id == None`) while its definition names a false base, which
/// no other legal state produces, so that case is recognised even without
/// history.
async fn q4_source_base(
    dataset: &Dataset,
    definition: &ColumnGroupDefinition,
    target_base: u32,
) -> Result<Option<u32>> {
    let target = Some(target_base);
    if definition.base_id != target {
        return Ok(definition.base_id);
    }
    if let Some(previous_base) = previous_group_base(dataset, definition.group_id).await?
        && previous_base != target
    {
        return Ok(previous_base);
    }
    let indices = load_all_indices(dataset).await?;
    if indices
        .iter()
        .any(|index| index.column_group_id == Some(definition.group_id) && index.base_id.is_none())
    {
        return Ok(None);
    }
    Ok(definition.base_id)
}

/// Move a group's data files and co-located indices to another registered
/// false base, in two commits. Rows, fragment ids and field ids do not change.
///
/// The first commit is a V2 composite that re-binds every live group data file
/// at the target base (`TombstoneFieldData` + `AddDataFile`, both
/// `data_change = false`) and sets the group definition's base in the same
/// transaction. The second commit relocates every co-located group-owned index
/// (explicit owner `Some(group_id)` on the old base) as one legacy
/// `CreateIndex` replacement with the same UUID, owner and content digest;
/// root/global indices and explicit fast placements stay where they are. A
/// group with no co-located index commits once. Retrying after the first commit
/// only performs the remaining index relocation, and retrying after both is a
/// no-op; the version between the commits is readable.
pub(super) async fn move_column_group(
    dataset: &mut Dataset,
    name: &str,
    version: &str,
    target_base: u32,
) -> Result<()> {
    move_column_group_with_limit(dataset, name, version, target_base, Q4_MAX_DATA_ACTIONS).await
}

/// [`move_column_group`] with an explicit data-commit action limit.
///
/// The public entry uses [`Q4_MAX_DATA_ACTIONS`]; tests pass a small limit to
/// exercise the boundary without materialising thousands of files.
pub(super) async fn move_column_group_with_limit(
    dataset: &mut Dataset,
    name: &str,
    version: &str,
    target_base: u32,
    max_data_actions: usize,
) -> Result<()> {
    if !dataset.manifest.base_paths.contains_key(&target_base) {
        return Err(Error::invalid_input(format!(
            "column group base id {target_base} is not registered on this dataset"
        )));
    }
    // The target must be a false base registered in the read version. A
    // same-operation AddBase is not accepted because the index relocation is a
    // separate commit and must name a committed base.
    dataset.ensure_writable_group_base(target_base)?;
    let (definition, _reference) = find_column_group(dataset, name, version)?;
    let target = Some(target_base);
    let data_needs_move = definition.base_id != target;
    let source_base = if data_needs_move {
        definition.base_id
    } else {
        q4_source_base(dataset, &definition, target_base).await?
    };

    reject_blob_group_on_false_base(dataset.schema(), &definition)?;
    let moves = plan_q4_file_moves(dataset, &definition, target_base)?;

    // A co-located index can only be relocated when it already carries full
    // content digests (same UUID + same digest). Check that before the data
    // commit so an unrelocatable segment refuses the move instead of leaving an
    // intermediate data-moved version.
    if source_base != target {
        let indices = load_all_indices(dataset).await?;
        for index in indices.iter().filter(|index| {
            index.column_group_id == Some(definition.group_id) && index.base_id == source_base
        }) {
            index.validate_new_segment_digests().map_err(|error| {
                Error::invalid_input(format!(
                    "{} has co-located index '{}' (segment {}) that cannot be relocated to base \
                     {target_base}: {error}",
                    describe_column_group(&definition),
                    index.name,
                    index.uuid
                ))
            })?;
        }
    }

    if data_needs_move {
        let action_count = moves
            .len()
            .checked_mul(2)
            .and_then(|count| count.checked_add(1))
            .ok_or_else(|| {
                Error::invalid_input(
                    "Q4 data action count overflowed while planning a column-group move"
                        .to_string(),
                )
            })?;
        if action_count > max_data_actions {
            return Err(Error::invalid_input(format!(
                "Q4 data action limit (Q4_MAX_DATA_ACTIONS) exceeded: moving {} data files needs \
                 {action_count} actions (two per file plus one group base update), above the \
                 resource limit of {max_data_actions}. Regroup the table into smaller groups, \
                 move the groups one at a time, or migrate the group in batches; the group has \
                 not been moved and no data was copied",
                moves.len()
            )));
        }

        // Copy the bytes to the target base before committing. A failure before
        // the commit leaves unreferenced copies on the target base for cleanup;
        // the manifest and old versions are untouched.
        let target_store = dataset.storage(Some(target_base)).await?;
        let target_dir = dataset.data_file_dir_for_base(Some(target_base))?;
        for file_move in &moves {
            let (source_store, source_path) = dataset
                .resolve_data_file_location(&file_move.source_file)
                .await?;
            let target_path = join_relative_path(&target_dir, file_move.source_file.path.as_str());
            // Stream the copy so moving a group with large data files never
            // buffers a whole file in memory.
            source_store
                .copy_bulk(&source_path, target_store.as_ref(), &target_path)
                .await?;
        }

        let mut actions = Vec::with_capacity(moves.len() * 2 + 1);
        for file_move in &moves {
            actions.push(Action::TombstoneFieldData(
                TombstoneFieldData::new_unchecked(
                    Ref::Committed(file_move.fragment_id),
                    file_move
                        .group_fields
                        .iter()
                        .copied()
                        .map(FieldRef::Committed)
                        .collect(),
                    false,
                ),
            ));
        }
        for file_move in &moves {
            actions.push(Action::AddDataFile(AddDataFile::try_new_unchecked(
                Ref::Committed(file_move.fragment_id),
                file_move.target_file.clone(),
                file_move
                    .target_fields
                    .iter()
                    .copied()
                    .map(FieldRef::Committed)
                    .collect(),
                Some(Ref::Committed(u64::from(target_base))),
                false,
            )?));
        }
        // The definition update runs last: apply checks that every live group
        // file is on the new base, which is only true once the tombstones and
        // re-binds above have been applied.
        actions.push(Action::UpdateColumnGroup(UpdateColumnGroup::try_new(
            Ref::Committed(u64::from(definition.group_id)),
            None,
            None,
            Vec::new(),
            Vec::new(),
            Some(Ref::Committed(u64::from(target_base))),
            false,
        )?));
        let operation = composite_group_operation("move column group", actions);
        let transaction = TransactionBuilder::new(dataset.manifest.version, operation).build();
        dataset
            .apply_commit(transaction, &Default::default(), &Default::default())
            .await?;
    }

    if source_base != target {
        dataset
            .relocate_colocated_group_indices(definition.group_id, source_base, target_base)
            .await?;
    }
    Ok(())
}

/// Human-readable label for a group in errors.
fn describe_column_group(definition: &ColumnGroupDefinition) -> String {
    match column_group_key(definition) {
        Some((name, version)) => format!(
            "column group {} (`{name}` version `{version}`)",
            definition.group_id
        ),
        None => format!("column group {} (anonymous)", definition.group_id),
    }
}

/// Collect every field's depth below the schema root.
fn collect_field_depths(fields: &[Field], depth: usize, depths: &mut HashMap<i32, usize>) {
    for field in fields {
        depths.insert(field.id, depth);
        collect_field_depths(&field.children, depth + 1, depths);
    }
}

/// Plan the `DropField` actions that turn `current` into `new_schema`.
///
/// A field is dropped only once its children are, so the actions are ordered
/// deepest first; every removed field is named explicitly because a footprint
/// cannot expand a subtree. Returns the actions and the set of removed ids.
fn plan_drop_field_actions(
    current: &Schema,
    new_schema: &Schema,
) -> Result<(Vec<Action>, HashSet<i32>)> {
    let remaining: HashSet<i32> = new_schema.field_ids().into_iter().collect();
    let mut depths = HashMap::new();
    collect_field_depths(&current.fields, 0, &mut depths);
    let mut removed: Vec<(usize, i32)> = depths
        .iter()
        .filter(|(field_id, _)| !remaining.contains(field_id))
        .map(|(field_id, depth)| (*depth, *field_id))
        .collect();
    removed.sort_by(|left, right| right.0.cmp(&left.0).then(left.1.cmp(&right.1)));
    let removed_ids: HashSet<i32> = removed.iter().map(|(_, field_id)| *field_id).collect();
    let actions = removed
        .into_iter()
        .map(|(_, field_id)| Action::DropField(DropField::new(FieldRef::Committed(field_id))))
        .collect();
    Ok((actions, removed_ids))
}

/// The logical indices whose segments are owned by `group_id`.
///
/// `DropColumnGroup` refuses a group that still owns index metadata, and the
/// index list is pruned only when the operation finishes, so a full group drop
/// must name those indices explicitly in the same composite.
async fn group_owned_index_names(dataset: &Dataset, group_id: u32) -> Result<Vec<String>> {
    let indices = load_all_indices(dataset).await?;
    let mut names: Vec<String> = indices
        .iter()
        .filter(|index| index.column_group_id == Some(group_id))
        .map(|index| index.name.clone())
        .collect();
    names.sort();
    names.dedup();
    Ok(names)
}

/// Plan the group actions that keep definitions consistent with a schema drop.
///
/// A group whose last member is dropped goes away (`DropColumnGroup`), and its
/// owned indices are dropped first in the same operation. A group that keeps
/// some members only loses the dropped ones through `UpdateColumnGroup`; its
/// id, base and remaining members are untouched, and indices that depend on a
/// dropped field disappear with that field at the end of apply.
///
/// Dropping a committed group on a non-root base is refused conservatively:
/// apply cannot verify from the root manifest that the group's object holds no
/// data, so it would not know the drop is safe.
async fn plan_drop_group_actions(
    dataset: &Dataset,
    removed_fields: &HashSet<i32>,
) -> Result<Vec<Action>> {
    let definitions = dataset.manifest.effective_column_groups()?;
    let mut actions = Vec::new();
    for definition in &definitions {
        let removed: Vec<i32> = definition
            .field_ids
            .iter()
            .copied()
            .filter(|field_id| removed_fields.contains(field_id))
            .collect();
        if removed.is_empty() {
            continue;
        }
        if removed.len() == definition.field_ids.len() {
            if let Some(base_id) = definition.base_id {
                return Err(Error::not_supported(format!(
                    "{} stores its data on base {base_id}; dropping the whole group is refused \
                     conservatively until per-base group object removal lands. Drop only part \
                     of the group's fields, or keep the group in place",
                    describe_column_group(definition)
                )));
            }
            for name in group_owned_index_names(dataset, definition.group_id).await? {
                actions.push(Action::DropIndex(DropIndex::try_new(name)?));
            }
            actions.push(Action::DropColumnGroup(DropColumnGroup::new(
                Ref::Committed(u64::from(definition.group_id)),
            )));
        } else {
            actions.push(Action::UpdateColumnGroup(UpdateColumnGroup::try_new(
                Ref::Committed(u64::from(definition.group_id)),
                None,
                None,
                Vec::new(),
                removed.into_iter().map(FieldRef::Committed).collect(),
                None,
                false,
            )?));
        }
    }
    Ok(actions)
}

/// One atomic V2 composite operation from its actions.
fn composite_group_operation(description: &str, actions: Vec<Action>) -> Operation {
    Operation::CompositeOperation(CompositeOperation::new(vec![UserStep::new(
        description,
        actions,
    )]))
}

/// Commit a B-table schema drop as one V2 composite.
///
/// `new_schema` is the projection the legacy `Project` path would have
/// committed. Every removed field is dropped explicitly, and every affected
/// group is updated or dropped in the same transaction, so no group is left
/// with a removed member and no field is dropped without its group change.
async fn commit_schema_drop(
    dataset: &mut Dataset,
    new_schema: &Schema,
    transaction_properties: Option<HashMap<String, String>>,
    description: &str,
) -> Result<()> {
    let (drop_fields, removed_fields) = plan_drop_field_actions(dataset.schema(), new_schema)?;
    let group_actions = plan_drop_group_actions(dataset, &removed_fields).await?;
    let mut actions = drop_fields;
    actions.extend(group_actions);
    if actions.is_empty() {
        // An empty projection removes no field: there is nothing to commit.
        return Ok(());
    }
    let transaction = TransactionBuilder::new(
        dataset.manifest.version,
        composite_group_operation(description, actions),
    )
    .transaction_properties(transaction_properties.map(Arc::new))
    .build();
    dataset
        .apply_commit(transaction, &Default::default(), &Default::default())
        .await
}

/// Drop every field of a business group through the group-aware drop path; the
/// group ref disappears once its last field is gone.
pub(super) async fn drop_column_group(
    dataset: &mut Dataset,
    name: &str,
    version: &str,
) -> Result<()> {
    let field_names: Vec<String> = {
        let (definition, _) = find_column_group(dataset, name, version)?;
        definition
            .field_ids
            .iter()
            .filter_map(|field_id| dataset.schema().field_by_id(*field_id))
            .map(|field| field.name.clone())
            .collect()
    };
    if field_names.is_empty() {
        return Err(Error::invalid_input(format!(
            "column group `{name}` version `{version}` has no live fields"
        )));
    }
    let names: Vec<&str> = field_names.iter().map(String::as_str).collect();
    let new_schema = plan_drop_columns(dataset, &names)?;
    // Dropping every member must respect the same constraints as `drop_columns`.
    let drops_key = dataset
        .schema()
        .unenforced_primary_key()
        .iter()
        .any(|key| new_schema.field_by_id(key.id).is_none());
    reject_on_mem_wal(
        dataset,
        drops_key.then_some(UnsupportedSchemaChange::DropKey),
    )
    .await?;
    if !dataset.manifest.has_column_groups() {
        return Err(Error::internal(format!(
            "column group `{name}` version `{version}` exists without column-group state"
        )));
    }
    commit_schema_drop(dataset, &new_schema, None, "drop column group").await
}

/// Give an anonymous group a business name/version without moving its data.
///
/// The definition is the only authority for a group's key, so the rename is a
/// single `UpdateColumnGroup` action: group id, base, members, reference and
/// group object stay untouched, and nothing is written to the manifest or
/// field metadata before the commit is attempted.
pub(super) async fn name_column_group(
    dataset: &mut Dataset,
    group_id: u32,
    name: &str,
    version: &str,
) -> Result<()> {
    if name.is_empty() || version.is_empty() {
        return Err(Error::invalid_input(
            "column group name and version must not be empty".to_string(),
        ));
    }
    if name.len() > 128
        || version.len() > 128
        || name.chars().any(char::is_control)
        || version.chars().any(char::is_control)
    {
        return Err(Error::invalid_input(
            "column group name/version must be at most 128 bytes without control characters"
                .to_string(),
        ));
    }
    let current = dataset.manifest.group_by_id(group_id)?.ok_or_else(|| {
        Error::invalid_input(format!("column group id {group_id} does not exist"))
    })?;
    // Renaming to the key the group already has is a no-op: return before
    // building an UpdateColumnGroup (which refuses unchanged definitions) so a
    // retried rename commits nothing instead of creating an empty version.
    if current.name == name && current.version == version {
        return Ok(());
    }
    let existing = dataset.manifest.effective_column_groups()?;
    for other in &existing {
        if other.group_id == group_id {
            continue;
        }
        if column_group_key(other).is_some_and(|key| key.0 == name && key.1 == version) {
            return Err(Error::invalid_input(format!(
                "column group `{name}` version `{version}` already names group {}",
                other.group_id
            )));
        }
    }
    let update = UpdateColumnGroup::try_new(
        Ref::Committed(u64::from(group_id)),
        Some(name.to_string()),
        Some(version.to_string()),
        Vec::new(),
        Vec::new(),
        None,
        false,
    )?;
    let transaction = TransactionBuilder::new(
        dataset.manifest.version,
        composite_group_operation("name column group", vec![Action::UpdateColumnGroup(update)]),
    )
    .build();
    dataset
        .apply_commit(transaction, &Default::default(), &Default::default())
        .await?;
    Ok(())
}

#[cfg(test)]
fn is_upcast_downcast(
    from_type: &DataType,
    to_type: &DataType,
    version: ConcreteFileVersion,
) -> bool {
    super::versions::is_upcast_downcast(version, from_type, to_type)
}

pub fn check_field_conflict_with(
    left: &ArrowField,
    right: &ArrowField,
    validate_nested_column_add: fn(&ArrowField) -> Result<()>,
) -> Result<()> {
    if left.name() != right.name() {
        return Ok(());
    }

    match (left.data_type(), right.data_type()) {
        (DataType::Struct(fl), DataType::Struct(fr)) => {
            validate_nested_column_add(left)?;

            if left.is_packed_struct() || right.is_packed_struct() {
                return Err(Error::invalid_input(format!(
                    "Column {} is packed struct and already exists in the dataset",
                    left.name()
                )));
            }

            for l_field in fl.iter() {
                if let Some((_, r_field)) = fr.find(l_field.name()) {
                    check_field_conflict_with(l_field, r_field, validate_nested_column_add)?;
                }
            }
            Ok(())
        }
        (DataType::List(fl), DataType::List(fr)) => {
            check_field_conflict_with(fl, fr, validate_nested_column_add)
        }
        (DataType::LargeList(fl), DataType::LargeList(fr)) => {
            check_field_conflict_with(fl, fr, validate_nested_column_add)
        }
        (DataType::FixedSizeList(fl, _), DataType::FixedSizeList(fr, _)) => {
            check_field_conflict_with(fl, fr, validate_nested_column_add)
        }
        (l_type, r_type) if l_type == r_type => Err(Error::invalid_input(format!(
            "Column {} already exists in the dataset",
            left.name()
        ))),
        (_, _) => Err(Error::invalid_input(format!(
            "Type conflicts between {}({}) and {}({})",
            left.name(),
            left.data_type(),
            right.name(),
            right.data_type()
        ))),
    }
}

#[cfg(test)]
fn check_field_conflict(
    left: &ArrowField,
    right: &ArrowField,
    version: &ConcreteFileVersion,
) -> Result<()> {
    super::versions::check_field_conflict(*version, left, right)
}

// All SQL planning passes must see the same descriptor fields as the mapper.
// Unloading also replaces the logical Blob v2 extension metadata, so copying
// a descriptor with SQL produces an ordinary struct.
fn add_columns_input_schema(dataset: &Dataset) -> Arc<ArrowSchema> {
    let mut schema = dataset.schema().clone();
    for field in &mut schema.fields {
        field.unload_blobs_recursive();
    }
    plain_descriptor_schema(Arc::new(ArrowSchema::from(&schema)))
}

fn existing_column_group_keys(dataset: &Dataset) -> Result<HashSet<(String, String)>> {
    let mut existing: HashSet<(String, String)> = HashSet::new();
    for definition in dataset.manifest.effective_column_groups()? {
        if let Some(key) = column_group_key(&definition) {
            existing.insert(key);
        }
    }
    Ok(existing)
}

fn column_group_by_key(
    dataset: &Dataset,
    key: &(String, String),
) -> Result<Option<ColumnGroupDefinition>> {
    Ok(dataset
        .manifest
        .effective_column_groups()?
        .into_iter()
        .find(|definition| column_group_key(definition).is_some_and(|existing| &existing == key)))
}

/// Keep appends on the base that already owns the group. A caller may omit
/// `base_id` on an append (the common case), but silently writing the new file
/// to root while the group manifest lives on a data-only base would break the
/// strict co-location invariant.
fn normalize_column_group_targets(
    dataset: &Dataset,
    specs: &[ColumnGroupSpec],
) -> Result<Vec<ColumnGroupSpec>> {
    let mut normalized = Vec::with_capacity(specs.len());
    for spec in specs {
        let mut spec = spec.clone();
        let key = (spec.key.name.clone(), spec.key.version.clone());
        if matches!(
            spec.mode,
            ColumnGroupWriteMode::Append | ColumnGroupWriteMode::Ensure
        ) && let Some(definition) = column_group_by_key(dataset, &key)?
        {
            let group_base = definition.base_id;
            match spec.base_id {
                None => spec.base_id = group_base,
                Some(base_id) if Some(base_id) != group_base => {
                    return Err(Error::invalid_input(format!(
                        "column group `{}` version `{}` lives on base {:?}, but the append targets base {base_id}",
                        spec.key.name, spec.key.version, group_base
                    )));
                }
                Some(_) => {}
            }
        }
        normalized.push(spec);
    }
    Ok(normalized)
}

fn validate_column_group_targets(dataset: &Dataset, specs: &[ColumnGroupSpec]) -> Result<()> {
    if specs.is_empty() {
        return Ok(());
    }
    if !dataset.manifest.has_column_groups() {
        return Err(Error::invalid_input(
            "add_columns_with_groups requires a table that already has column groups; \
             create it with ColumnGroupMode or run Dataset::regroup_column_groups first"
                .to_string(),
        ));
    }

    for spec in specs {
        let name = &spec.key.name;
        let version = &spec.key.version;
        if name.is_empty() || version.is_empty() {
            return Err(Error::invalid_input(
                "column group name and version must not be empty".to_string(),
            ));
        }
        if name.len() > 128
            || version.len() > 128
            || name.chars().any(char::is_control)
            || version.chars().any(char::is_control)
        {
            return Err(Error::invalid_input(
                "column group name/version must be at most 128 bytes without control characters"
                    .to_string(),
            ));
        }
        if let Some(base_id) = spec.base_id
            && !dataset.manifest.base_paths.contains_key(&base_id)
        {
            return Err(Error::invalid_input(format!(
                "column group base id {base_id} is not registered on this dataset"
            )));
        }
        if let Some(base_id) = spec.base_id {
            dataset.ensure_writable_group_base(base_id)?;
        }
        if matches!(
            spec.mode,
            ColumnGroupWriteMode::Append | ColumnGroupWriteMode::Ensure
        ) && let Some(definition) =
            column_group_by_key(dataset, &(name.clone(), version.clone()))?
            && let Some(base_id) = definition.base_id
        {
            dataset.ensure_writable_group_base(base_id)?;
        }
        if specs.len() > 1 && spec.columns.is_empty() {
            return Err(Error::invalid_input(
                "when adding multiple column groups in one call, every group must list its columns"
                    .to_string(),
            ));
        }
    }

    let existing = existing_column_group_keys(dataset)?;
    let mut requested: HashSet<(String, String)> = HashSet::with_capacity(specs.len());
    let mut created = 0usize;
    for spec in specs {
        let key = (spec.key.name.clone(), spec.key.version.clone());
        if !requested.insert(key.clone()) {
            return Err(Error::invalid_input(format!(
                "column group `{}` version `{}` is requested more than once",
                spec.key.name, spec.key.version
            )));
        }
        match spec.mode {
            ColumnGroupWriteMode::NewGeneration if existing.contains(&key) => {
                return Err(Error::invalid_input(format!(
                    "column group `{}` version `{}` already exists; use Append or Ensure",
                    spec.key.name, spec.key.version
                )));
            }
            ColumnGroupWriteMode::Append if !existing.contains(&key) => {
                return Err(Error::invalid_input(format!(
                    "column group `{}` version `{}` does not exist; use NewGeneration or Ensure",
                    spec.key.name, spec.key.version
                )));
            }
            _ => {}
        }
        let creates_group = match spec.mode {
            ColumnGroupWriteMode::NewGeneration => true,
            ColumnGroupWriteMode::Append => false,
            ColumnGroupWriteMode::Ensure => !existing.contains(&key),
        };
        created += usize::from(creates_group);
    }
    if dataset.manifest.column_manifests.len() + created > MAX_COLUMN_GROUP_FILES_PER_FRAGMENT {
        return Err(Error::invalid_input(format!(
            "adding a column group would exceed the limit of {MAX_COLUMN_GROUP_FILES_PER_FRAGMENT} \
             groups per fragment"
        )));
    }
    Ok(())
}

fn apply_column_group_metadata(
    dataset: &Dataset,
    schema: &mut Schema,
    specs: &[ColumnGroupSpec],
) -> Result<()> {
    if specs.is_empty() {
        return Ok(());
    }
    let old_names: HashSet<&str> = dataset
        .schema()
        .fields
        .iter()
        .map(|f| f.name.as_str())
        .collect();
    let new_names: Vec<String> = schema
        .fields
        .iter()
        .filter(|field| !old_names.contains(field.name.as_str()))
        .map(|field| field.name.clone())
        .collect();

    let assignments: HashMap<String, &ColumnGroupSpec> =
        if specs.len() == 1 && specs[0].columns.is_empty() {
            new_names
                .iter()
                .map(|name| (name.clone(), &specs[0]))
                .collect()
        } else {
            let mut assignments = HashMap::with_capacity(new_names.len());
            for spec in specs {
                for column in &spec.columns {
                    if !new_names.iter().any(|name| name == column) {
                        return Err(Error::invalid_input(format!(
                            "column `{column}` was not added by this call"
                        )));
                    }
                    if assignments.insert(column.clone(), spec).is_some() {
                        return Err(Error::invalid_input(format!(
                            "column `{column}` is listed in more than one column group"
                        )));
                    }
                }
            }
            if let Some(missing) = new_names
                .iter()
                .find(|name| !assignments.contains_key(*name))
            {
                return Err(Error::invalid_input(format!(
                    "new column `{missing}` is not assigned to the column group"
                )));
            }
            assignments
        };

    for field in schema.fields.iter_mut() {
        if let Some(spec) = assignments.get(&field.name) {
            field
                .metadata
                .insert(COLUMN_GROUP_NAME_KEY.to_string(), spec.key.name.clone());
            field.metadata.insert(
                COLUMN_GROUP_VERSION_KEY.to_string(),
                spec.key.version.clone(),
            );
        }
    }
    Ok(())
}

pub(super) async fn add_columns_to_fragments(
    dataset: &Dataset,
    transforms: NewColumnTransform,
    read_columns: Option<Vec<String>>,
    fragments: &[FileFragment],
    batch_size: Option<u32>,
    column_groups: &[ColumnGroupSpec],
    grouping: AddColumnsGrouping,
) -> Result<(Vec<Fragment>, Schema, Vec<Fragment>, bool)> {
    validate_column_group_targets(dataset, column_groups)?;
    let normalized_column_groups = normalize_column_group_targets(dataset, column_groups)?;
    let column_groups = normalized_column_groups.as_slice();
    // A grouped table plans its writer placement per group before any data is
    // written: one file per target group, on that group's base. On the legacy
    // L0 path the writer keeps its single-file placement.
    let plan_writer = |output_schema: &ArrowSchema| -> Result<(
        Option<u32>,
        Option<Vec<ColumnGroupWriteTarget>>,
    )> {
        if grouping.is_v2() {
            let output_top_names: Vec<String> = output_schema
                .fields()
                .iter()
                .map(|field| field.name().clone())
                .collect();
            let targets = group_actions::plan_writer_targets(
                dataset.manifest.as_ref(),
                &output_top_names,
                column_groups,
                grouping,
            )?;
            Ok((None, Some(targets)))
        } else {
            // Legacy: specs cannot reach here (validation rejects them without
            // column groups), so new columns are written in one file placed at
            // the root; there is no implicit per-group split.
            Ok((None, None))
        }
    };
    let only_nulls = adds_only_nulls(dataset, &transforms)?;
    reject_partial_add_on_mem_wal(dataset, only_nulls).await?;

    // Check names early (before calling add_columns_impl) to avoid extra work if
    // the names are wrong.
    let version = dataset.manifest.data_storage_format.lance_file_format();
    let check_names = |output_schema: &ArrowSchema| {
        // Invalid output names can fail field-path resolution while staging
        // columns, before the manifest write boundary validates the full schema.
        Schema::try_from(output_schema)?.validate_writable()?;
        for field in &dataset.schema().fields {
            if let Ok(out_field) = output_schema.field_with_name(&field.name) {
                let ds_field = ArrowField::from(field);
                super::versions::check_field_conflict(version, &ds_field, out_field)?;
            }
        }
        Ok::<(), Error>(())
    };

    // Optimize the transforms
    let mut optimizer = ChainedNewColumnTransformOptimizer::new(vec![]);
    super::versions::configure_new_column_optimizers(version, &mut optimizer);
    let transforms = optimizer.optimize(dataset, transforms)?;

    let (output_schema, new_fragments, fragments_to_cleanup) = match transforms {
        NewColumnTransform::BatchUDF(udf) => {
            // A caller can take the output schema from a scan, whose descriptors
            // have the storage metadata. The file and the manifest must agree.
            let output_schema = plain_descriptor_schema(udf.output_schema);
            check_names(output_schema.as_ref())?;
            let mapper = udf.mapper;
            let mapper = move |batch: &RecordBatch| {
                plain_descriptor_batch(mapper(&convert_lance_json_to_arrow(batch)?)?)
            };
            let (target_base, explicit_targets) = plan_writer(output_schema.as_ref())?;
            let result = add_columns_impl(
                fragments,
                read_columns,
                Box::new(mapper),
                batch_size,
                udf.result_checkpoint
                    .map(|cache| (cache, output_schema.clone())),
                None,
                Some(output_schema.as_ref()),
                target_base,
                explicit_targets,
            )
            .await?;
            Result::Ok((output_schema, result.fragments, result.fragments_to_cleanup))
        }
        NewColumnTransform::SqlExpressions(expressions) => {
            // We just transform the SQL expression into a UDF backed by DataFusion
            // physical expressions.
            let arrow_schema = add_columns_input_schema(dataset);
            let planner = Planner::new(arrow_schema.clone());
            let exprs = expressions
                .into_iter()
                .map(|(name, expr)| {
                    let expr = planner.parse_expr(&expr)?;
                    let expr = planner.optimize_expr(expr)?;
                    Ok((name, expr))
                })
                .collect::<Result<Vec<_>>>()?;

            // The updater reads whole top-level columns. In particular, a
            // descriptor child like blob.kind has no stored field ID of its own.
            let needed_columns = exprs
                .iter()
                .flat_map(|(_, expr)| expr.column_refs())
                .map(|column| column.name.as_str())
                .collect::<HashSet<_>>();
            let indices = arrow_schema
                .fields()
                .iter()
                .enumerate()
                .filter_map(|(i, field)| {
                    needed_columns.contains(field.name().as_str()).then_some(i)
                })
                .collect::<Vec<_>>();
            let read_schema = Arc::new(arrow_schema.project(&indices)?);
            // Need to re-create the planner with the read schema because physical
            // expressions use positional column references.
            let planner = Planner::new(read_schema.clone());
            let exprs = exprs
                .into_iter()
                .map(|(name, expr)| {
                    let expr = planner.create_physical_expr(&expr)?;
                    Ok((name, expr))
                })
                .collect::<Result<Vec<_>>>()?;

            let output_schema = Arc::new(ArrowSchema::new(
                exprs
                    .iter()
                    .map(|(name, expr)| {
                        // The extension type says how to read the values, so a copied
                        // column needs it. Other metadata describes the source column.
                        let mut metadata =
                            expr.return_field(read_schema.as_ref())?.metadata().clone();
                        metadata.retain(|key, _| {
                            key == ARROW_EXT_NAME_KEY || key == ARROW_EXT_META_KEY
                        });
                        Ok(ArrowField::new(
                            name,
                            expr.data_type(read_schema.as_ref())?,
                            expr.nullable(read_schema.as_ref())?,
                        )
                        .with_metadata(metadata))
                    })
                    .collect::<Result<Vec<_>>>()?,
            ));
            check_names(output_schema.as_ref())?;
            let (target_base, explicit_targets) = plan_writer(output_schema.as_ref())?;

            let schema_ref = output_schema.clone();
            let mapper = move |batch: &RecordBatch| {
                let batch = plain_descriptor_batch(batch.clone())?;
                let num_rows = batch.num_rows();
                let columns = exprs
                    .iter()
                    .map(|(_, expr)| Ok(expr.evaluate(&batch)?.into_array(num_rows)?))
                    .collect::<Result<Vec<_>>>()?;

                let batch = RecordBatch::try_new(schema_ref.clone(), columns)?;
                Ok(batch)
            };
            let mapper = Box::new(mapper);

            // The updater takes field paths, so quote names that contain a backtick.
            let read_columns = Some(
                read_schema
                    .field_names()
                    .into_iter()
                    .map(|name| format_field_path_minimal(&[name]))
                    .collect(),
            );
            let result = add_columns_impl(
                fragments,
                read_columns,
                mapper,
                batch_size,
                None,
                None,
                Some(output_schema.as_ref()),
                target_base,
                explicit_targets,
            )
            .await?;
            Ok((output_schema, result.fragments, result.fragments_to_cleanup))
        }
        NewColumnTransform::Stream(stream) => {
            let output_schema = stream.schema();
            check_names(output_schema.as_ref())?;
            let (target_base, explicit_targets) = plan_writer(output_schema.as_ref())?;
            let fragments = add_columns_from_stream(
                fragments,
                stream,
                None,
                batch_size,
                target_base,
                explicit_targets,
            )
            .await?;
            Ok((output_schema, fragments.clone(), fragments))
        }
        NewColumnTransform::Reader(reader) => {
            let output_schema = reader.schema();
            check_names(output_schema.as_ref())?;
            let (target_base, explicit_targets) = plan_writer(output_schema.as_ref())?;
            let stream = reader.into_stream();
            let fragments = add_columns_from_stream(
                fragments,
                stream,
                None,
                batch_size,
                target_base,
                explicit_targets,
            )
            .await?;
            Ok((output_schema, fragments.clone(), fragments))
        }
        NewColumnTransform::AllNulls(output_schema) => {
            check_names(output_schema.as_ref())?;
            // All-null columns are metadata-only (no files are written), but the
            // group placement must still be validated and the new groups
            // persisted as empty (S2) definitions.
            let _ = plan_writer(output_schema.as_ref())?;

            // AllNulls is metadata-only; missing columns are synthesized as nulls at
            // read time. The first new node on each path must be nullable: a new
            // nullable container masks its own subtree, while a non-nullable child
            // under an existing container would read as unmasked null on existing rows.
            if let Some(field_path) =
                find_non_nullable_new_field(dataset.schema(), output_schema.as_ref())
            {
                return Err(Error::invalid_input_source(
                    format!(
                        "All-null columns must be nullable, but field '{}' is not.",
                        field_path
                    )
                    .into(),
                ));
            }

            let fragments = fragments
                .iter()
                .map(|f| f.metadata().clone())
                .collect::<Vec<_>>();

            super::versions::validate_metadata_only_null_columns(version)?;

            Ok((output_schema, fragments, Vec::new()))
        }
    }?;

    let mut schema = match dataset.schema().merge(output_schema.as_ref()) {
        Ok(schema) => schema,
        Err(e) => {
            cleanup_new_column_data_files(fragments, &fragments_to_cleanup).await;
            return Err(e);
        }
    };
    schema.try_set_field_id(Some(dataset.manifest.max_field_id()))?;

    let preserves_nullability = !merge_introduces_required_field(dataset.schema(), &schema);

    if let Err(error) = apply_column_group_metadata(dataset, &mut schema, column_groups) {
        cleanup_new_column_data_files(fragments, &fragments_to_cleanup).await;
        return Err(error);
    }

    Ok((
        new_fragments,
        schema,
        fragments_to_cleanup,
        preserves_nullability,
    ))
}

/// Find the first newly introduced field path in `incoming` that is not nullable.
///
/// The first new node on each path decides: a brand-new nullable container is
/// synthesized as all-null on existing fragments and masks its entire subtree
/// (such as a new nullable `Map`, `List`, or `Struct` with non-nullable inner
/// fields), whereas a non-nullable new field beneath an existing container
/// would read as unmasked null on existing rows that supply the container.
fn find_non_nullable_new_field(existing: &Schema, incoming: &ArrowSchema) -> Option<String> {
    fn check_existing_container(
        existing_field: &Field,
        incoming_field: &ArrowField,
        path: &str,
    ) -> Option<String> {
        match (existing_field.data_type(), incoming_field.data_type()) {
            (DataType::Struct(_), DataType::Struct(incoming_children)) => {
                check_fields(&existing_field.children, incoming_children, path)
            }
            (DataType::List(_), DataType::List(incoming_item))
            | (DataType::LargeList(_), DataType::LargeList(incoming_item))
            | (DataType::FixedSizeList(_, _), DataType::FixedSizeList(incoming_item, _)) => {
                // Match list elements positionally, mirroring `Field::merge`, so an
                // incoming item named differently (e.g. "element" vs "item") cannot
                // disguise an existing list element as a brand-new container.
                existing_field.children.first().and_then(|existing_item| {
                    let item_path = format!("{path}.{}", existing_item.name);
                    check_existing_container(existing_item, incoming_item, &item_path)
                })
            }
            _ => None,
        }
    }

    fn check_fields(
        existing_fields: &[Field],
        incoming_fields: &[Arc<ArrowField>],
        prefix: &str,
    ) -> Option<String> {
        for incoming in incoming_fields {
            let path = if prefix.is_empty() {
                incoming.name().clone()
            } else {
                format!("{prefix}.{}", incoming.name())
            };
            match existing_fields.iter().find(|f| f.name == *incoming.name()) {
                Some(existing_field) => {
                    if let Some(non_nullable) =
                        check_existing_container(existing_field, incoming, &path)
                    {
                        return Some(non_nullable);
                    }
                }
                None => {
                    if !incoming.is_nullable() {
                        return Some(path);
                    }
                }
            }
        }
        None
    }

    check_fields(&existing.fields, incoming.fields(), "")
}

/// Whether `merged` introduces a field that data staged against `old` cannot
/// safely omit. The first new node on each path decides: a non-nullable new
/// field beneath an existing ancestor reads as unmasked null for stale rows,
/// which do supply the ancestor, while a nullable new field masks its whole
/// subtree whatever the nullability inside, the same rule the AllNulls
/// transform enforces at the top level.
///
/// A new node under a non-nullable top-level column claims even when the node
/// itself is nullable. The reader can synthesize such a child for stale
/// fragments, so this is deliberately conservative: it keeps the
/// conflict-resolution rule independent of how the reader fills the gap.
pub(super) fn merge_introduces_required_field(old: &Schema, merged: &Schema) -> bool {
    /// (any node in `merged` is new, any first-new node is non-nullable)
    fn subtree_new_nodes(old: &[Field], merged: &[Field]) -> (bool, bool) {
        let mut any_new = false;
        let mut any_required = false;
        for field in merged {
            match old.iter().find(|o| o.name == field.name) {
                Some(old_field) => {
                    let (new, required) = subtree_new_nodes(&old_field.children, &field.children);
                    any_new |= new;
                    any_required |= required;
                }
                None => {
                    any_new = true;
                    any_required |= !field.nullable;
                }
            }
        }
        (any_new, any_required)
    }

    merged.fields.iter().any(
        |field| match old.fields.iter().find(|o| o.name == field.name) {
            Some(old_field) => {
                let (any_new, any_required) =
                    subtree_new_nodes(&old_field.children, &field.children);
                any_required || (any_new && !field.nullable)
            }
            None => !field.nullable,
        },
    )
}

pub(super) async fn add_columns(
    dataset: &mut Dataset,
    transforms: NewColumnTransform,
    read_columns: Option<Vec<String>>,
    batch_size: Option<u32>,
    transaction_properties: Option<HashMap<String, String>>,
    column_groups: &[ColumnGroupSpec],
    group_mode: ColumnGroupMode,
) -> Result<()> {
    // A table carrying column-group state (including an empty B layout with
    // only the high-water mark and layout flag left) commits through one V2
    // composite: the group state is explicit in the transaction, never derived
    // from field metadata or files at publish. L0 tables keep the legacy
    // `Merge`/`MergeDelta` path.
    let grouping = if dataset.manifest.has_column_groups() {
        if column_groups.is_empty() {
            AddColumnsGrouping::Plain(group_mode)
        } else {
            AddColumnsGrouping::Specs
        }
    } else {
        AddColumnsGrouping::Legacy
    };
    let (fragments, schema, fragments_to_cleanup, preserves_nullability) =
        add_columns_to_fragments(
            dataset,
            transforms,
            read_columns,
            &dataset.get_fragments(),
            batch_size,
            column_groups,
            grouping,
        )
        .await?;

    if grouping.is_v2() {
        let actions = match group_actions::build_add_columns_actions(
            dataset.manifest.as_ref(),
            &schema,
            &fragments,
            column_groups,
            grouping,
        ) {
            Ok(actions) => actions,
            Err(error) => {
                // The commit was never attempted, so the files this call wrote
                // are certainly unreferenced and can be removed now.
                cleanup_new_column_data_files(&dataset.get_fragments(), &fragments_to_cleanup)
                    .await;
                return Err(error);
            }
        };
        if actions.is_empty() {
            // The call added no fields and wrote no files (for example an empty
            // all-null schema): the schema and fragments are unchanged.
            return Ok(());
        }
        let operation = group_actions::add_columns_operation(actions);
        let transaction = TransactionBuilder::new(dataset.manifest.version, operation)
            .transaction_properties(transaction_properties.map(Arc::new))
            .build();
        return dataset
            .apply_commit(transaction, &Default::default(), &Default::default())
            .await;
    }

    // On a column-group table the transaction only needs the files this
    // operation adds. The builder expands it against the manifest it builds
    // on, so a one-column change no longer carries every fragment's full file
    // list through the transaction file.
    let column_groups = dataset.manifest.column_groups_pack_size()?.is_some()
        || !dataset.manifest.column_manifests.is_empty();
    let operation = if column_groups {
        let delta =
            lance_table::transaction::merge_delta::delta_from_full(&dataset.manifest, &fragments)?;
        Operation::MergeDelta {
            fragments: delta,
            schema,
            preserves_nullability,
        }
    } else {
        Operation::Merge {
            fragments,
            schema,
            preserves_nullability,
        }
    };
    let transaction = TransactionBuilder::new(dataset.manifest.version, operation)
        .transaction_properties(transaction_properties.map(Arc::new))
        .build();
    // Once the manifest commit has been attempted, an error does not prove
    // that the new files are unreferenced: the commit may have landed and only
    // its response (or a post-commit callback) may have failed. Leave files
    // from failed attempts for dataset GC instead of risking live-data loss.
    dataset
        .apply_commit(transaction, &Default::default(), &Default::default())
        .await
}

/// Refuse `unsupported` when the table has a MemWAL attached.
///
/// A table without one is unaffected: the presence of a MemWAL is the only
/// thing this looks at. The manifest build refuses the same changes, judged
/// from the schemas, against whatever version the commit lands on; this
/// refuses them before any data is written.
///
/// Takes the decision already made rather than the request itself: a
/// reference to it held across the await would have to be `Sync`.
async fn reject_on_mem_wal(
    dataset: &Dataset,
    unsupported: Option<UnsupportedSchemaChange>,
) -> Result<()> {
    let Some(unsupported) = unsupported else {
        return Ok(());
    };
    if dataset.mem_wal_index_details().await?.is_none() {
        return Ok(());
    }

    Err(Error::invalid_input(unsupported.message()))
}

/// Whether `transforms` gives every row the same null.
///
/// The value is computed over the committed fragments, and a row still in the
/// MemWAL is not among them: it takes a null when it merges down. A transform
/// that writes nulls everywhere agrees with that. One that writes anything else
/// leaves rows of the same age holding different values, and no later pass
/// corrects it.
///
/// An expression is allowed only if simplifying it gives a null constant. One
/// that reads a column, or that changes from call to call like `random()`, does
/// not simplify to a constant at all, so it never qualifies.
fn adds_only_nulls(dataset: &Dataset, transforms: &NewColumnTransform) -> Result<bool> {
    match transforms {
        NewColumnTransform::AllNulls(_) => Ok(true),
        NewColumnTransform::SqlExpressions(expressions) => {
            let planner = Planner::new(add_columns_input_schema(dataset));
            for (_, expression) in expressions {
                let expr = planner.optimize_expr(planner.parse_expr(expression)?)?;
                if !matches!(&expr, Expr::Literal(value, _) if value.is_null()) {
                    return Ok(false);
                }
            }
            Ok(true)
        }
        _ => Ok(false),
    }
}

/// Refuse an `add_columns` that would leave the MemWAL's rows behind, whether it
/// names the dataset or one fragment.
///
/// A table without a MemWAL is unaffected: its presence is the only thing this
/// looks at. Having drained the WAL first is not an exemption, because nothing
/// here can see that: the sealed generations are in the manifest but the active
/// memtable is in its writer's memory. Drop the MemWAL to add a computed column.
///
/// Takes the decision already made rather than the transform: a reference to it
/// held across the await would have to be `Sync`, which its boxed reader is not.
async fn reject_partial_add_on_mem_wal(dataset: &Dataset, only_nulls: bool) -> Result<()> {
    if only_nulls {
        return Ok(());
    }
    if dataset.mem_wal_index_details().await?.is_none() {
        return Ok(());
    }
    Err(Error::invalid_input(
        "cannot add a computed column to a table with a MemWAL attached: rows still in the \
         WAL would read null for it. Add it as all-nulls, or drop the MemWAL first.",
    ))
}

pub(super) async fn cleanup_new_column_data_files(
    fragments: &[FileFragment],
    new_fragments: &[Fragment],
) {
    let Some(first_fragment) = fragments.first() else {
        return;
    };

    // add_columns rewrites fragment metadata in place, so cleanup must delete
    // only files created by the current attempt and must not touch pre-existing
    // files that still belong to the fragment.
    let original_files_by_fragment = fragments
        .iter()
        .map(|fragment| {
            let files = fragment
                .metadata()
                .files
                .iter()
                .map(|file| (file.base_id, file.path.clone()))
                .collect::<HashSet<_>>();
            (fragment.id() as u64, files)
        })
        .collect::<HashMap<_, _>>();

    let fragments_to_cleanup = new_fragments
        .iter()
        .filter_map(|fragment| {
            let original_files = original_files_by_fragment.get(&fragment.id)?;
            let files = fragment
                .files
                .iter()
                .filter(|file| !original_files.contains(&(file.base_id, file.path.clone())))
                .cloned()
                .collect::<Vec<_>>();

            if files.is_empty() {
                None
            } else {
                let mut fragment = fragment.clone();
                fragment.files = files;
                Some(fragment)
            }
        })
        .collect::<Vec<_>>();

    let dataset = first_fragment.dataset();
    // `add_columns` can write to registered bases. Cleanup must delete those
    // files through the base's own store and directory layout; otherwise
    // `cleanup_data_fragments` skips entries whose base id it cannot resolve
    // and the failed attempt leaks new files on the base.
    let mut base_ids: Vec<u32> = fragments_to_cleanup
        .iter()
        .flat_map(|fragment| fragment.files.iter())
        .filter_map(|file| file.base_id)
        .collect();
    base_ids.sort_unstable();
    base_ids.dedup();
    let mut target_bases = Vec::with_capacity(base_ids.len());
    for base_id in base_ids {
        let Some(base_path) = dataset.manifest.base_paths.get(&base_id) else {
            log::warn!(
                "add_columns cleanup: base {base_id} is not registered on the dataset; \
                 leaving its newly written files in place"
            );
            continue;
        };
        let resolved = match dataset.storage(Some(base_id)).await {
            Ok(storage) => base_path
                .extract_path(dataset.session().store_registry())
                .map(|base_dir| TargetBaseInfo {
                    base_id,
                    storage,
                    base_dir,
                    is_dataset_root: base_path.is_dataset_root,
                }),
            Err(error) => Err(error),
        };
        match resolved {
            Ok(base) => target_bases.push(base),
            Err(error) => log::warn!(
                "add_columns cleanup: cannot resolve base {base_id}; leaving its newly \
                 written files in place: {error}"
            ),
        }
    }
    cleanup_data_fragments(
        &dataset.table_state.storage,
        &dataset.table_state.base,
        (!target_bases.is_empty()).then_some(target_bases.as_slice()),
        &fragments_to_cleanup,
    )
    .await;
}

struct AddColumnFragments {
    /// Fragments produced by the add-columns operation and returned to the
    /// caller for the final merge commit.
    fragments: Vec<Fragment>,
    /// Uncommitted fragments whose newly written data files must be removed if
    /// the operation fails before the merge commit completes.
    fragments_to_cleanup: Vec<Fragment>,
}

const UDF_CHECKPOINT_CONTEXT: &str = "lance:udf_checkpoint_context";

fn checkpoint_context(
    fragment: &FileFragment,
    read_columns: Option<&[String]>,
    batch_size: Option<u32>,
    output_schema: &ArrowSchema,
) -> Result<String> {
    let dataset = fragment.dataset();
    let mut source = fragment.metadata().clone();
    // Reads can populate these hints without changing the fragment's input.
    for file in source.files.iter_mut().chain(
        source
            .overlays
            .iter_mut()
            .map(|overlay| &mut overlay.data_file),
    ) {
        file.file_size_bytes = Default::default();
        file.file_metadata_size_bytes = None;
    }
    // IPC orders schema metadata keys and covers every supported Arrow type.
    let schemas = [ArrowSchema::from(dataset.schema()), output_schema.clone()].map(|schema| {
        IpcDataGenerator::default()
            .schema_to_bytes_with_dictionary_tracker(
                &schema,
                &mut DictionaryTracker::new(false),
                &IpcWriteOptions::default(),
            )
            .ipc_message
    });
    let base_paths = dataset
        .manifest
        .base_paths
        .iter()
        .map(|(id, base)| (id, (&base.path, &base.name, base.is_dataset_root)))
        .collect::<std::collections::BTreeMap<_, _>>();
    let mut context = serde_json::json!({
        "version": 1,
        "dataset": dataset.uri(),
        "read_version": dataset.version_id(),
        "branch": dataset.table_state.branch_identifier.as_ref(),
        "transaction_file": dataset.manifest.transaction_file,
        "base_paths": base_paths,
        "schemas": schemas,
        "max_field_id": dataset.manifest.max_field_id(),
        "fragment": source,
        "read_columns": read_columns,
        "batch_size": batch_size,
        "default_batch_size": batch_size.is_none().then(super::scanner::get_default_batch_size),
    });
    context.sort_all_objects();
    Ok(blake3::hash(&serde_json::to_vec(&context)?)
        .to_hex()
        .to_string())
}

fn validate_checkpoint_context(
    value: Option<&String>,
    expected: &str,
    fragment_id: u64,
) -> Result<Option<String>> {
    let marker =
        value.and_then(|value| serde_json::from_str::<(String, Option<String>)>(value).ok());
    match marker {
        Some((context, previous)) if context == expected => Ok(previous),
        _ => Err(Error::invalid_input(format!(
            "UDF checkpoint for fragment {fragment_id} is incompatible with this add_columns \
             invocation. Resume with the original dataset snapshot, read_columns, output schema \
             and batch_size, or use a new checkpoint store."
        ))),
    }
}

async fn add_columns_parallelism(
    fragments: &[FileFragment],
    read_columns: Option<&[String]>,
) -> Result<usize> {
    let [first, _, ..] = fragments else {
        return Ok(1);
    };
    let dataset = first.dataset();
    // The updater writes to the primary store and may read from registered bases.
    let mut limit = dataset.table_state.storage.io_parallelism();
    if limit == 1 || dataset.manifest.base_paths.is_empty() {
        return Ok(limit);
    }

    let mut bases = HashSet::new();
    let schema = dataset.schema();
    let projected = if let Some(columns) = read_columns {
        // A nested projection can read validity and offsets from sibling leaves.
        let parents = schema.project_or_drop(columns)?.top_level_field_ids();
        Some(
            schema
                .project_by_ids(&parents, true)
                .field_ids()
                .into_iter()
                .collect::<HashSet<_>>(),
        )
    } else {
        None
    };
    for fragment in fragments {
        let meta = fragment.metadata();
        bases.extend(meta.deletion_file.as_ref().and_then(|file| file.base_id));
        for file in meta.referenced_lance_files() {
            if meta.physical_rows.is_none()
                || meta.has_spilled_row_lineage()
                || projected.as_ref().is_none_or(|ids| {
                    ids.is_empty() || file.fields.iter().any(|id| ids.contains(id))
                })
            {
                bases.extend(file.base_id);
            }
        }
    }
    for base in bases {
        // Some candidate files, such as sibling leaves, may never be opened.
        // Let the reader report errors only for bases it actually needs.
        let Ok(store) = dataset.storage(Some(base)).await else {
            return Ok(1);
        };
        limit = limit.min(store.io_parallelism());
    }
    Ok(limit)
}

const ADD_COLUMNS_DEFAULT_MEMORY_BUDGET_BYTES: u64 = 64 * 1024 * 1024;
const ADD_COLUMNS_MIN_UPDATER_OVERHEAD_BYTES: u64 = 256 * 1024;
const ADD_COLUMNS_MIN_WRITER_CACHE_BYTES: u64 = 1024 * 1024;

#[derive(Debug, Clone)]
struct AddColumnsConcurrencyPlan {
    parallelism: usize,
    file_writer_options: Option<FileWriterOptions>,
}

impl AddColumnsConcurrencyPlan {
    fn serial() -> Self {
        Self {
            parallelism: 1,
            file_writer_options: None,
        }
    }
}

fn add_columns_memory_budget_bytes(cgroup_limit: Option<u64>) -> u64 {
    match lance_core::memory::constrained_cgroup_limit_bytes(cgroup_limit) {
        Some(limit) => (limit / 8).min(ADD_COLUMNS_DEFAULT_MEMORY_BUDGET_BYTES),
        None => ADD_COLUMNS_DEFAULT_MEMORY_BUDGET_BYTES,
    }
}

fn fixed_width_field_row_bytes(field: &ArrowField, enclosing_nullable: bool) -> Option<u64> {
    if let Some(ext_name) = field.metadata().get(ARROW_EXT_NAME_KEY)
        && ext_name != lance_arrow::bfloat16::BFLOAT16_EXT_NAME
    {
        return None;
    }
    if lance_core::datatypes::Field::try_from(field)
        .ok()
        .is_some_and(|f| f.is_blob())
    {
        return None;
    }
    let nullable = enclosing_nullable || field.is_nullable();
    let base: u64 = match field.data_type() {
        DataType::Null => 0,
        DataType::Boolean => return Some(if nullable { 2 } else { 1 }),
        DataType::Int8 | DataType::UInt8 => return Some(if nullable { 3 } else { 1 }),
        DataType::Int16 | DataType::UInt16 | DataType::Float16 => 2,
        DataType::Int32
        | DataType::UInt32
        | DataType::Float32
        | DataType::Date32
        | DataType::Time32(_)
        | DataType::Interval(IntervalUnit::YearMonth)
        | DataType::Decimal32(_, _) => 4,
        DataType::Int64
        | DataType::UInt64
        | DataType::Float64
        | DataType::Date64
        | DataType::Time64(_)
        | DataType::Timestamp(_, _)
        | DataType::Duration(_)
        | DataType::Interval(IntervalUnit::DayTime)
        | DataType::Decimal64(_, _) => 8,
        DataType::Decimal128(_, _) | DataType::Interval(IntervalUnit::MonthDayNano) => 16,
        DataType::Decimal256(_, _) => 32,
        DataType::FixedSizeBinary(width) => u64::try_from(*width).ok()?,
        DataType::FixedSizeList(item, len) => {
            let len = u64::try_from(*len).ok()?;
            let elem_bytes = fixed_width_field_row_bytes(item.as_ref(), nullable)?;
            elem_bytes.checked_mul(len)?
        }
        DataType::Struct(children) => {
            let mut sum = 0u64;
            for child in children {
                sum = sum.checked_add(fixed_width_field_row_bytes(child.as_ref(), nullable)?)?;
            }
            sum
        }
        _ => return None,
    };
    base.checked_add(u64::from(nullable))
}

fn fixed_width_schema_row_bytes(schema: &ArrowSchema) -> Option<u64> {
    let mut total = 0u64;
    for field in schema.fields() {
        total = total.checked_add(fixed_width_field_row_bytes(field.as_ref(), false)?)?;
    }
    Some(total)
}

#[allow(clippy::too_many_arguments)]
fn plan_add_columns_concurrency(
    io_limit: usize,
    memory_budget: u64,
    write_version: ConcreteFileVersion,
    fragments: &[FileFragment],
    read_schema: &ArrowSchema,
    output_schema: Option<&ArrowSchema>,
    write_schema: Option<&Schema>,
    batch_size: Option<u32>,
) -> AddColumnsConcurrencyPlan {
    if io_limit <= 1 || fragments.len() <= 1 || write_version == ConcreteFileVersion::V1 {
        return AddColumnsConcurrencyPlan::serial();
    }
    let Some(output_schema) = output_schema.filter(|s| !s.fields().is_empty()) else {
        return AddColumnsConcurrencyPlan::serial();
    };
    let Some(write_schema) = write_schema else {
        return AddColumnsConcurrencyPlan::serial();
    };
    let (Some(input_row_bytes), Some(output_row_bytes)) = (
        fixed_width_schema_row_bytes(read_schema),
        fixed_width_schema_row_bytes(output_schema),
    ) else {
        return AddColumnsConcurrencyPlan::serial();
    };
    let mut max_frag_rows = 0u64;
    let mut any_deletion_files = false;
    for fragment in fragments {
        let meta = fragment.metadata();
        let Some(rows) = meta.physical_rows else {
            return AddColumnsConcurrencyPlan::serial();
        };
        if meta
            .referenced_lance_files()
            .any(|file| !matches!(file.file_version(), Ok(v) if v != ConcreteFileVersion::V1))
        {
            return AddColumnsConcurrencyPlan::serial();
        }
        any_deletion_files |= meta.deletion_file.is_some();
        max_frag_rows = max_frag_rows.max(rows as u64);
    }

    let effective_batch_rows = u64::from(batch_size.unwrap_or_else(|| {
        u32::try_from(super::scanner::get_default_batch_size().unwrap_or(1024)).unwrap_or(u32::MAX)
    }))
    .max(1)
    .min(max_frag_rows.max(1));
    // Account for retained decoded and encoded input pages across the fragment,
    // not just the row batch delivered to the mapper.
    let Some(retained_input_bytes) = max_frag_rows
        .checked_mul(input_row_bytes)
        .and_then(|bytes| bytes.checked_mul(2))
    else {
        return AddColumnsConcurrencyPlan::serial();
    };
    let deletion_state_bytes = if any_deletion_files {
        let Some(bytes) = max_frag_rows.checked_mul(4) else {
            return AddColumnsConcurrencyPlan::serial();
        };
        bytes
    } else {
        0
    };
    let Some(output_batch_bytes) = effective_batch_rows
        .checked_mul(output_row_bytes)
        .and_then(|bytes| bytes.checked_mul(2))
    else {
        return AddColumnsConcurrencyPlan::serial();
    };
    let Some(max_frag_output_bytes) = max_frag_rows.checked_mul(output_row_bytes) else {
        return AddColumnsConcurrencyPlan::serial();
    };
    let Some(est_file_bytes) = max_frag_output_bytes.checked_add(64 * 1024) else {
        return AddColumnsConcurrencyPlan::serial();
    };
    let initial_upload = lance_io::object_writer::initial_upload_size() as u64;
    let upload_bytes = if est_file_bytes <= initial_upload {
        est_file_bytes
    } else {
        lance_io::object_writer::upload_memory_bound_bytes(est_file_bytes, false)
            .min(est_file_bytes)
    };
    let Some(base_per_updater) = ADD_COLUMNS_MIN_UPDATER_OVERHEAD_BYTES
        .checked_add(retained_input_bytes)
        .and_then(|bytes| bytes.checked_add(deletion_state_bytes))
        .and_then(|bytes| bytes.checked_add(output_batch_bytes))
        .and_then(|bytes| bytes.checked_add(upload_bytes))
    else {
        return AddColumnsConcurrencyPlan::serial();
    };
    let default_writer_cache = writer_default_data_cache_bytes(write_version, write_schema);
    let min_encoder_cache = default_writer_cache
        .min(output_batch_bytes.max(max_frag_output_bytes.min(ADD_COLUMNS_MIN_WRITER_CACHE_BYTES)));
    let Some(per_updater_floor) = base_per_updater.checked_add(min_encoder_cache) else {
        return AddColumnsConcurrencyPlan::serial();
    };
    if per_updater_floor == 0 {
        return AddColumnsConcurrencyPlan::serial();
    }
    let max_by_memory = usize::try_from(memory_budget / per_updater_floor).unwrap_or(usize::MAX);
    let parallelism = io_limit.min(max_by_memory).min(fragments.len()).max(1);
    if parallelism <= 1 {
        return AddColumnsConcurrencyPlan::serial();
    }
    let per_updater_writer_budget = (memory_budget / (parallelism as u64))
        .saturating_sub(base_per_updater)
        .max(1);
    let file_writer_options = Some(writer_options_for_memory_budget(
        write_version,
        write_schema,
        per_updater_writer_budget,
    ));
    AddColumnsConcurrencyPlan {
        parallelism,
        file_writer_options,
    }
}

#[allow(clippy::type_complexity)]
#[allow(clippy::too_many_arguments)]
async fn add_columns_impl(
    fragments: &[FileFragment],
    read_columns: Option<Vec<String>>,
    mapper: Box<dyn Fn(&RecordBatch) -> Result<RecordBatch> + Send + Sync>,
    batch_size: Option<u32>,
    result_cache: Option<(Arc<dyn UDFCheckpointStore>, Arc<ArrowSchema>)>,
    schemas: Option<(Schema, Schema)>,
    output_schema: Option<&ArrowSchema>,
    target_base: Option<u32>,
    column_group_targets: Option<Vec<ColumnGroupWriteTarget>>,
) -> Result<AddColumnFragments> {
    let Some(first) = fragments.first() else {
        return Ok(AddColumnFragments {
            fragments: Vec::new(),
            fragments_to_cleanup: Vec::new(),
        });
    };
    let read_columns_ref = read_columns.as_deref();
    let mapper_ref = mapper.as_ref();
    // Casts supply their own schemas. For SQL and UDFs, match add_columns_input_schema:
    // only Blob v2 fields become descriptors, even when both versions coexist.
    let blob_handling = fragments
        .first()
        .map(FileFragment::schema)
        .filter(|schema| schemas.is_none() && schema.fields_pre_order().any(Field::is_blob_v2))
        .map(|schema| {
            let legacy_blob_ids = schema
                .fields_pre_order()
                .filter(|field| field.is_blob() && !field.is_blob_v2())
                .filter_map(|field| u32::try_from(field.id).ok())
                .collect::<HashSet<_>>();
            if legacy_blob_ids.is_empty() {
                BlobHandling::BlobsDescriptions
            } else {
                BlobHandling::SomeBlobsBinary(legacy_blob_ids)
            }
        });

    // Checkpoint ownership changes and alter_columns casts stay serial.
    let plan = if result_cache.is_some() || schemas.is_some() {
        AddColumnsConcurrencyPlan::serial()
    } else {
        let io_limit = add_columns_parallelism(fragments, read_columns_ref).await?;
        let dataset = first.dataset();
        let read_schema = if let Some(columns) = read_columns_ref {
            let schema = dataset.schema();
            let parents = schema.project_or_drop(columns)?.top_level_field_ids();
            let mut fields = ArrowSchema::from(&schema.project_by_ids(&parents, true))
                .fields()
                .iter()
                .cloned()
                .collect::<Vec<_>>();
            for sys_col in [ROW_ID, lance_core::ROW_ADDR, lance_core::ROW_OFFSET] {
                if columns.iter().any(|c| c == sys_col) {
                    fields.push(Arc::new(ArrowField::new(sys_col, DataType::UInt64, false)));
                }
            }
            ArrowSchema::new(fields)
        } else {
            ArrowSchema::from(dataset.schema())
        };
        let write_schema = output_schema.and_then(|schema| Schema::try_from(schema).ok());
        let write_version = dataset.manifest.data_storage_format.lance_file_format();
        plan_add_columns_concurrency(
            io_limit,
            add_columns_memory_budget_bytes(lance_core::memory::cgroup_memory_limit_bytes()),
            write_version,
            fragments,
            &read_schema,
            output_schema,
            write_schema.as_ref(),
            batch_size,
        )
    };
    let parallelism = plan.parallelism;
    let file_writer_options = plan.file_writer_options;

    // Share one primary scheduler and one per-base scheduler cache across all
    // fragments so concurrent updaters stay within store I/O and read-ahead budgets.
    let store = &first.dataset().table_state.storage;
    let scan_scheduler = ScanScheduler::new(store.clone(), SchedulerConfig::max_bandwidth(store));
    let base_read_config = FragReadConfig::default()
        .with_scan_scheduler(scan_scheduler)
        .with_base_schedulers(BaseSchedulers::max_bandwidth());

    let abort = Arc::new(AtomicBool::new(false));
    let can_abort = result_cache.is_none();
    let is_aborted = || can_abort && abort.load(Ordering::Acquire);

    let update = async |(priority, fragment): (usize, &FileFragment)| -> Result<Option<Fragment>> {
        if is_aborted() {
            return Ok(None);
        }
        let result_cache = result_cache
            .as_ref()
            .map(|(cache, schema)| {
                checkpoint_context(fragment, read_columns_ref, batch_size, schema)
                    .map(|context| (cache, context))
            })
            .transpose()?;
        if let Some((cache, context)) = &result_cache {
            let fragment_id = fragment.id() as u32;
            let cached = cache.get_fragment(fragment_id).and_then(|cached| {
                cached
                    .map(|mut cached| {
                        let previous = validate_checkpoint_context(
                            cached.metadata.get(UDF_CHECKPOINT_CONTEXT),
                            context,
                            fragment.id() as u64,
                        )?;
                        cached.metadata.remove(UDF_CHECKPOINT_CONTEXT);
                        if let Some(previous) = previous {
                            cached
                                .metadata
                                .insert(UDF_CHECKPOINT_CONTEXT.to_owned(), previous);
                        }
                        Ok(cached)
                    })
                    .transpose()
            });
            if let Some(fragment) = cached? {
                return Ok(Some(fragment));
            }
        }

        if is_aborted() {
            return Ok(None);
        }
        let read_config = base_read_config
            .clone()
            .with_reader_priority(u32::try_from(priority).unwrap_or(u32::MAX));
        let mut updater = match fragment
            .updater_with_read_config(
                read_columns_ref,
                schemas.clone(),
                batch_size,
                blob_handling.clone(),
                read_config,
            )
            .await
        {
            Ok(updater) => updater,
            Err(error) => {
                if can_abort {
                    abort.store(true, Ordering::Release);
                }
                return Err(error);
            }
        };
        if let Some(options) = &file_writer_options {
            updater.set_file_writer_options(options.clone());
        }
        let mut uncheckpointed = None;
        let fragment_result: Result<Option<Fragment>> = async {
            updater.set_target_base(target_base).await?;
            // New columns placed into explicit business groups go into one file per
            // group, so no file spans groups and none falls back to the root. The
            // legacy L0 path has no targets and keeps the single-file placement.
            if let Some(targets) = column_group_targets.clone() {
                updater.set_column_group_targets(targets);
            }
            let mut batch_index = 0;
            if is_aborted() {
                return Ok(None);
            }
            // TODO: the structure of the updater prevents batch-level parallelism here,
            //       but there is no reason why we couldn't do this in parallel.
            while let Some(batch) = updater.next().await? {
                if is_aborted() {
                    return Ok(None);
                }
                let batch_info = BatchInfo {
                    fragment_id: fragment.id() as u32,
                    batch_index,
                };

                let new_batch = if let Some((cache, context)) = &result_cache {
                    if let Some(mut cached) = cache.get_batch(&batch_info)? {
                        let previous = validate_checkpoint_context(
                            cached.schema().metadata().get(UDF_CHECKPOINT_CONTEXT),
                            context,
                            fragment.id() as u64,
                        )?;
                        cached.schema_metadata_mut().remove(UDF_CHECKPOINT_CONTEXT);
                        if let Some(previous) = previous {
                            cached
                                .schema_metadata_mut()
                                .insert(UDF_CHECKPOINT_CONTEXT.to_owned(), previous);
                        }
                        if cached.num_rows() != batch.num_rows() {
                            return Err(Error::invalid_input(format!(
                                "UDF checkpoint for fragment {}, batch {} is incompatible: \
                                 cached rows {}, input rows {}",
                                fragment.id(),
                                batch_index,
                                cached.num_rows(),
                                batch.num_rows()
                            )));
                        }
                        cached
                    } else {
                        let new_batch = mapper_ref(batch)?;
                        let mut cached = new_batch.clone();
                        let marker = serde_json::to_string(&(
                            context,
                            cached.schema().metadata().get(UDF_CHECKPOINT_CONTEXT),
                        ))?;
                        cached
                            .schema_metadata_mut()
                            .insert(UDF_CHECKPOINT_CONTEXT.to_owned(), marker);
                        cache.insert_batch(batch_info, cached)?;
                        new_batch
                    }
                } else {
                    mapper_ref(batch)?
                };

                if is_aborted() {
                    return Ok(None);
                }
                updater.update(new_batch).await?;
                batch_index += 1;
            }

            if is_aborted() {
                return Ok(None);
            }
            let new_fragment = updater.finish().await?;
            if let Some((cache, context)) = &result_cache {
                // A failed checkpoint insert leaves this file owned by the updater.
                uncheckpointed = Some(new_fragment.clone());
                let mut cached = new_fragment.clone();
                let marker =
                    serde_json::to_string(&(context, cached.metadata.get(UDF_CHECKPOINT_CONTEXT)))?;
                cached
                    .metadata
                    .insert(UDF_CHECKPOINT_CONTEXT.to_owned(), marker);
                cache.insert_fragment(cached)?;
            }

            Ok(Some(new_fragment))
        }
        .await;

        if !matches!(fragment_result, Ok(Some(_))) {
            if can_abort && fragment_result.is_err() {
                abort.store(true, Ordering::Release);
            }
            updater.cleanup_unfinished_writer().await;
            if let Some(staged) = uncheckpointed {
                cleanup_new_column_data_files(std::slice::from_ref(fragment), &[staged]).await;
            }
        }
        fragment_result
    };

    let mut new_fragments = Vec::with_capacity(fragments.len());
    let mut remaining = fragments.iter().enumerate();
    let mut pending = FuturesOrdered::new();
    for item in remaining.by_ref().take(parallelism) {
        pending.push_back(update(item));
    }
    while let Some(result) = pending.next().await {
        match result {
            Ok(Some(fragment)) => new_fragments.push(fragment),
            Ok(None) => continue,
            Err(error) => {
                // Dropping a future can strand its writer. Signal in-flight
                // updates to abort cooperatively, stop scheduling, and drain
                // started updates before removing all files we own.
                if can_abort {
                    abort.store(true, Ordering::Release);
                    while let Some(result) = pending.next().await {
                        if let Ok(Some(fragment)) = result {
                            new_fragments.push(fragment);
                        }
                    }
                    cleanup_new_column_data_files(fragments, &new_fragments).await;
                }
                return Err(error);
            }
        }
        if !is_aborted()
            && let Some(item) = remaining.next()
        {
            pending.push_back(update(item));
        }
    }

    let fragments_to_cleanup = if result_cache.is_some() {
        Vec::new()
    } else {
        new_fragments.clone()
    };
    Ok(AddColumnFragments {
        fragments: new_fragments,
        fragments_to_cleanup,
    })
}

async fn add_columns_from_stream(
    fragments: &[FileFragment],
    mut stream: SendableRecordBatchStream,
    schemas: Option<(Schema, Schema)>,
    batch_size: Option<u32>,
    target_base: Option<u32>,
    column_group_targets: Option<Vec<ColumnGroupWriteTarget>>,
) -> Result<Vec<Fragment>> {
    let mut new_fragments = Vec::with_capacity(fragments.len());
    let mut last_seen_batch: Option<RecordBatch> = None;
    for fragment in fragments {
        let mut updater = match fragment
            .updater::<String>(Some(&[]), schemas.clone(), batch_size, None)
            .await
        {
            Ok(updater) => updater,
            Err(e) => {
                cleanup_new_column_data_files(fragments, &new_fragments).await;
                return Err(e);
            }
        };
        updater.set_target_base(target_base).await?;
        if let Some(targets) = column_group_targets.clone() {
            updater.set_column_group_targets(targets);
        }
        let result: Result<Fragment> = async {
            while let Some(batch) = updater.next().await? {
                debug_assert_eq!(batch.num_columns(), 1);
                let mut rows_remaining = batch.num_rows();

                // The updater yields an empty batch when every row in a read batch
                // has been deleted (e.g. a whole batch falls within the deletion
                // vector). There is nothing to pull from the stream in that case, so
                // feed an empty batch back to keep the updater in sync and continue.
                if rows_remaining == 0 {
                    updater
                        .update(RecordBatch::new_empty(stream.schema()))
                        .await?;
                    continue;
                }

                let mut batches = Vec::new();

                while rows_remaining > 0 {
                    let next_batch = if let Some(last_seen) = last_seen_batch.take() {
                        last_seen
                    } else {
                        stream.next().await.ok_or_else(|| {
                            Error::invalid_input(
                                "Stream ended before producing values for all rows in dataset",
                            )
                        })??
                    };
                    let num_rows = next_batch.num_rows();
                    if num_rows > rows_remaining {
                        let new_batch = next_batch.slice(0, rows_remaining);
                        batches.push(new_batch);
                        last_seen_batch =
                            Some(next_batch.slice(rows_remaining, num_rows - rows_remaining));
                        rows_remaining = 0;
                    } else {
                        batches.push(next_batch);
                        rows_remaining -= num_rows;
                        last_seen_batch = None;
                    }
                }

                // Reject nulls the dataset's file format cannot store (e.g. integer
                // nulls on Legacy), matching the hash-join based merge path, instead
                // of silently writing them as default values.
                for batch in &batches {
                    for (field, column) in batch.schema().fields().iter().zip(batch.columns()) {
                        HashJoiner::check_lance_support_null(
                            field.name(),
                            column,
                            updater.dataset(),
                        )?;
                    }
                }

                // Concatenating these could overflow 32-bit offsets once they hold
                // more than 2 GiB of variable-width values.
                updater.update_batches(batches).await?;
            }
            updater.finish().await
        }
        .await;

        match result {
            Ok(new_fragment) => new_fragments.push(new_fragment),
            Err(e) => {
                updater.cleanup_unfinished_writer().await;
                cleanup_new_column_data_files(fragments, &new_fragments).await;
                return Err(e);
            }
        }
    }

    // A stream may end with empty batches that do not contribute any rows.
    let remaining = if let Some(batch) = last_seen_batch {
        Ok(Some(batch))
    } else {
        stream
            .try_filter(|batch| futures::future::ready(batch.num_rows() > 0))
            .try_next()
            .await
    };
    let error = match remaining {
        Ok(None) => return Ok(new_fragments),
        Ok(Some(_)) => Error::invalid_input_source(
            "Stream produced more values than expected for dataset".into(),
        ),
        Err(error) => error.into(),
    };
    cleanup_new_column_data_files(fragments, &new_fragments).await;
    Err(error)
}

/// Whether casting `cast_field_id` rewrites data that `index` depends on.
///
/// A cast touches an index when it targets a dependency field directly, an
/// ancestor of one, or a descendant of one. When `index.keyed_fields()` names
/// both a container column and stricter nested key fields under it (the key
/// shape a `listelement` index writes, `[list_col, key_child]`), narrowing is
/// inferred from that shape so an unindexed sibling under the container can
/// still be cast. Covering fields always protect their full subtrees.
fn cast_affects_index(cast_field_id: i32, index: &IndexMetadata, schema: &Schema) -> bool {
    let keyed = index.keyed_fields();
    let is_narrowed = |id: i32| {
        keyed.iter().any(|&other| {
            other != id
                && schema
                    .field_ancestry_by_id(other)
                    .is_some_and(|ancestry| ancestry.iter().any(|field| field.id == id))
        })
    };
    let dependencies: Vec<i32> = keyed
        .iter()
        .copied()
        .filter(|&id| !is_narrowed(id))
        .chain(index.covering_fields.iter().copied())
        .collect();
    field_affects_index(cast_field_id, &dependencies, schema)
}

/// Plan the `AlterField` actions for metadata-only alterations.
///
/// Renames and nullability changes reuse the field id, so they are expressed
/// as in-place `AlterField` actions on a B table and need no group action:
/// group membership is keyed by field id, so a rename or a nullability change
/// leaves every definition valid. Facets equal to the current value are
/// skipped, which keeps a call that changes nothing from producing a commit.
fn plan_alter_field_actions(
    schema: &Schema,
    alterations: &[ColumnAlteration],
) -> Result<Vec<Action>> {
    let mut actions = Vec::with_capacity(alterations.len());
    for alteration in alterations {
        let field = schema.field(&alteration.path).ok_or_else(|| {
            Error::invalid_input(format!(
                "Column \"{}\" does not exist in the dataset",
                alteration.path
            ))
        })?;
        if alteration.data_type.is_some() {
            return Err(Error::internal(format!(
                "column \"{}\" has a type change; AlterField cannot express a cast",
                alteration.path
            )));
        }
        let rename = alteration
            .rename
            .as_deref()
            .filter(|name| *name != field.name);
        let nullable = alteration
            .nullable
            .filter(|nullable| *nullable != field.nullable);
        if rename.is_none() && nullable.is_none() {
            continue;
        }
        let mut action = AlterField::new(FieldRef::Committed(field.id));
        if let Some(name) = rename {
            action = action.with_name(name);
        }
        if let Some(nullable) = nullable {
            action = action.with_nullable(nullable);
        }
        actions.push(Action::AlterField(action));
    }
    Ok(actions)
}

/// Modify columns in the dataset, changing their name, type, or nullability.
///
/// If a column has an index, its index will be preserved.
pub(super) async fn alter_columns(
    dataset: &mut Dataset,
    alterations: &[ColumnAlteration],
    transaction_properties: Option<HashMap<String, String>>,
) -> Result<()> {
    let unsupported = if alterations.iter().any(|a| a.data_type.is_some()) {
        Some(UnsupportedSchemaChange::Retype)
    } else if alterations.iter().any(|a| {
        // Only a column that can currently hold a null is being tightened.
        // Restating `nullable: false` on one that already forbids them asks
        // for nothing, and is answered the same way on any table.
        a.nullable == Some(false)
            && dataset
                .schema()
                .field(&a.path)
                .is_none_or(|field| field.nullable)
    }) {
        Some(UnsupportedSchemaChange::Tightening)
    } else if alterations.iter().any(|a| {
        a.rename.is_some()
            && dataset
                .schema()
                .field(&a.path)
                .is_some_and(|field| field.is_unenforced_primary_key())
    }) {
        Some(UnsupportedSchemaChange::RenameKey)
    } else {
        None
    };
    reject_on_mem_wal(dataset, unsupported).await?;

    let mut cast_fields: Vec<(Field, Field)> = Vec::new();
    let mut tightens_nullability = false;
    let is_metadata_only = alterations.iter().all(|a| {
        a.data_type.is_none()
            && !(a.nullable == Some(false)
                && dataset
                    .schema()
                    .field(&a.path)
                    .is_some_and(|field| field.nullable))
    });

    let new_schema = if is_metadata_only {
        plan_metadata_alter_columns(dataset.schema(), alterations)?
    } else {
        // Validate referenced columns exist and enforce NOT NULL when tightening
        // a column from nullable to non-nullable.
        let mut new_schema = dataset.schema().clone();
        let mut next_field_id = i64::from(dataset.manifest.max_field_id()) + 1;
        let fallback_version = dataset.manifest.data_storage_format.lance_file_format();

        for alteration in alterations {
            let field_src = dataset.schema().field(&alteration.path).ok_or_else(|| {
                Error::invalid_input(format!(
                    "Column \"{}\" does not exist in the dataset",
                    alteration.path
                ))
            })?;

            if let Some(nullable) = alteration.nullable
                && field_src.nullable
                && !nullable
            {
                validate_no_nulls_before_making_non_nullable(dataset, &alteration.path).await?;
                // A write since this version can falsify it, so withhold the
                // preserves_nullability assertion from the transaction.
                tightens_nullability = true;
            }

            let field_dest =
                apply_column_metadata_alteration(&mut new_schema, field_src.id, alteration)?;

            if let Some(data_type) = &alteration.data_type {
                // Casts rewrite the column using the default output version.
                if !(can_cast_types(&field_src.data_type(), data_type)
                    && super::versions::is_upcast_downcast(
                        fallback_version,
                        &field_src.data_type(),
                        data_type,
                    ))
                {
                    return Err(Error::invalid_input(format!(
                        "Cannot cast column \"{}\" from {:?} to {:?}",
                        alteration.path,
                        field_src.data_type(),
                        data_type
                    )));
                }

                // A manifest stores each key both as a field property and as metadata, and
                // either can be present alone. Let `Field::try_from` materialize the key
                // from the reserved metadata, then prefer the source's cached position
                // when it has one: that property is authoritative and survives metadata
                // loss.
                let arrow_field = ArrowField::new(
                    field_dest.name.clone(),
                    data_type.clone(),
                    field_dest.nullable,
                )
                .with_metadata(cast_field_metadata(
                    dataset.schema(),
                    field_src,
                    &alteration.path,
                )?);
                let mut cast_field = Field::try_from(&arrow_field)?;
                apply_cast_metadata_to_children(field_src, &mut cast_field, &alteration.path)?;
                *field_dest = cast_field;
                field_dest.try_set_id(field_src.parent_id, &mut next_field_id)?;
                if let Some(position) = field_src.unenforced_primary_key_position {
                    field_dest.unenforced_primary_key_position = Some(position);
                }
                if let Some(position) = field_src.unenforced_clustering_key_position {
                    field_dest.unenforced_clustering_key_position = Some(position);
                }

                cast_fields.push((field_src.clone(), field_dest.clone()));
            }
        }

        if !cast_fields.is_empty() {
            cast_fields = cast::expand_container_cast_fields(
                dataset.schema(),
                &mut new_schema,
                cast_fields,
                &mut next_field_id,
            )?;
        }

        new_schema.validate()?;
        new_schema.verify_primary_key()?;
        new_schema
    };

    // If any column being cast has an attached index, fail fast. Cast operations
    // rewrite the underlying column data and silently invalidate any index on the
    // affected column(s). The current behavior is to drop such indices without
    // warning, which has caused production incidents where vector search silently
    // regressed to brute-force scan. We require users to explicitly drop the
    // index before altering the column type, so the action is never silent. That
    // includes an index this build has no reader for: the cast reassigns the
    // field id, so carrying it forward is impossible and staying quiet about it
    // is the silent drop this guard exists to abolish.
    if !cast_fields.is_empty() {
        let indices = load_all_indices(dataset).await?;
        let schema = dataset.schema();
        let affected: Vec<&IndexMetadata> = indices
            .iter()
            .filter(|idx| {
                cast_fields
                    .iter()
                    .any(|(old, _)| cast_affects_index(old.id, idx, schema))
            })
            .collect();
        if !affected.is_empty() {
            let affected_cols = cast_fields
                .iter()
                .filter(|(old, _)| {
                    affected
                        .iter()
                        .any(|i| cast_affects_index(old.id, i, schema))
                })
                .map(|(old, _)| schema.field_path_minimal(old.id))
                .collect::<Result<Vec<_>>>()?;
            let affected_idx_names: Vec<String> = affected.iter().map(|i| i.name.clone()).collect();
            return Err(Error::invalid_input(format!(
                "Cannot cast column(s) [{}] to a new type: they have {} index(es) \
                 attached: [{}]. Cast rewrites column data and invalidates any index \
                 on the affected column(s). Drop the index(es) with drop_index() \
                 before altering, then recreate them after the cast completes.",
                affected_cols.join(", "),
                affected.len(),
                affected_idx_names.join(", "),
            )));
        }
    }

    if tightens_nullability && !cast_fields.is_empty() {
        return Err(Error::invalid_input(
            "cannot make a column non-nullable and cast columns in the same call: \
             apply the cast first, then the nullability change",
        ));
    }

    // A table carrying column-group state (including an empty B layout) must
    // not change its schema through the legacy `Project`/`Merge` paths. A
    // rename or nullability change reuses field ids, so one V2 composite of
    // `AlterField` actions expresses it and leaves group definitions, bases
    // and group-owned indices untouched. A cast reassigns field ids and
    // rewrites column data; moving that to `DropField`/`AddField` plus group
    // member actions is not implemented yet, so it is refused explicitly
    // instead of corrupting group membership. L0 tables keep the legacy path.
    if dataset.manifest.has_column_groups() {
        if !cast_fields.is_empty() {
            return Err(Error::not_supported(
                "Casting columns on a table with column-group state is not supported yet: a cast \
                 reassigns field ids and rewrites the column data, which requires the V2 \
                 DropField/AddField and group member actions. Rename or change nullability \
                 instead, or run the cast before creating column groups."
                    .to_string(),
            ));
        }
        let actions = plan_alter_field_actions(dataset.schema(), alterations)?;
        if actions.is_empty() {
            return Ok(());
        }
        let transaction = TransactionBuilder::new(
            dataset.manifest.version,
            composite_group_operation("alter columns", actions),
        )
        .transaction_properties(transaction_properties.map(Arc::new))
        .build();
        return dataset
            .apply_commit(transaction, &Default::default(), &Default::default())
            .await;
    }

    // If we aren't casting a column, we don't need to touch the fragments.
    let transaction_properties = transaction_properties.map(Arc::new);
    let transaction = if cast_fields.is_empty() {
        TransactionBuilder::new(
            dataset.manifest.version,
            Operation::Project {
                schema: new_schema,
                preserves_nullability: !tightens_nullability,
            },
        )
        .transaction_properties(transaction_properties)
        .build()
    } else {
        // Otherwise, we need to re-write the relevant fields.
        let field_order = dataset
            .schema()
            .fields_pre_order()
            .enumerate()
            .map(|(position, field)| (field.id, position))
            .collect::<HashMap<_, _>>();
        let mut ordered_cast_fields = cast_fields
            .iter()
            .map(|(old, new)| {
                let position = field_order.get(&old.id).copied().ok_or_else(|| {
                    Error::internal(format!(
                        "Could not find field id {} for column {} while casting",
                        old.id, old.name
                    ))
                })?;
                Ok((position, old, new))
            })
            .collect::<Result<Vec<_>>>()?;
        ordered_cast_fields.sort_by_key(|(position, _, _)| *position);

        let read_columns = ordered_cast_fields
            .iter()
            .map(|(_, old, _)| dataset.schema().field_path_minimal(old.id))
            .collect::<Result<Vec<_>>>()?;

        let new_ids = ordered_cast_fields
            .iter()
            .map(|(_, _, new)| new.id)
            .collect::<Vec<_>>();
        // This schema contains the exact field ids we want to write the new fields with.
        let new_col_schema = new_schema.project_by_ids(&new_ids, true);
        let output_schema = Arc::new(ArrowSchema::from(&new_col_schema));

        // A cast rewrites the column under a new field id, so data staged
        // against the pre-cast schema omits that id. A required recast field
        // reads as unmasked null. Even when a nested field is nullable, a
        // required top-level ancestor cannot safely synthesize the missing
        // child, following the same rule as `merge_introduces_required_field`.
        let cast_touches_required = cast_fields.iter().try_fold(
            false,
            |touches_required, (_old, new)| -> Result<bool> {
                if touches_required || !new.nullable {
                    return Ok(true);
                }
                let top_level = new_schema
                    .field_ancestry_by_id(new.id)
                    .and_then(|ancestry| ancestry.first().copied())
                    .ok_or_else(|| {
                        Error::internal(format!(
                            "Could not find field id {} for column {} while determining cast nullability",
                            new.id, new.name
                        ))
                    })?;
                Ok(!top_level.nullable)
            },
        )?;

        let mapper = move |batch: &RecordBatch| {
            if batch.num_columns() != output_schema.fields().len() {
                return Err(Error::internal(format!(
                    "Expected {} columns while casting dataset fields, got {}",
                    output_schema.fields().len(),
                    batch.num_columns()
                )));
            }

            let columns = batch
                .columns()
                .iter()
                .zip(output_schema.fields())
                .map(|(old_column, new_field)| {
                    cast::cast_column(new_field.name(), old_column, new_field.data_type())
                })
                .collect::<Result<Vec<_>>>()?;
            Ok(RecordBatch::try_new(output_schema.clone(), columns)?)
        };
        let mapper = Box::new(mapper);

        let source_fragments = dataset.get_fragments();
        let original_file_counts = source_fragments
            .iter()
            .map(|fragment| (fragment.id() as u64, fragment.metadata().files.len()))
            .collect::<HashMap<_, _>>();
        let result = add_columns_impl(
            &source_fragments,
            Some(read_columns),
            mapper,
            None,
            None,
            Some((new_col_schema, new_schema.clone())),
            None,
            None,
            None,
        )
        .await?;

        // Some data files may no longer contain any columns in the dataset (e.g. if every
        // remaining column has been altered into a different data file) and so we remove them
        let schema_field_ids = new_schema.field_ids().into_iter().collect::<Vec<_>>();
        let fragments = result
            .fragments
            .into_iter()
            .map(|mut frag| {
                let original_file_count =
                    original_file_counts.get(&frag.id).copied().ok_or_else(|| {
                        Error::internal(format!(
                            "Could not find source fragment {} after casting columns",
                            frag.id
                        ))
                    })?;
                let rewritten_field_ids = frag
                    .files
                    .iter()
                    .skip(original_file_count)
                    .flat_map(|file| file.fields.iter().copied())
                    .collect::<HashSet<_>>();
                // A child rewrite also supersedes recorded struct ancestor IDs.
                // V2.0 readers still use their physical headers from the file schema.
                for file in frag.files.iter_mut().take(original_file_count) {
                    file.fields = file
                        .fields
                        .iter()
                        .map(|field_id| {
                            if rewritten_field_ids.contains(field_id) {
                                TOMBSTONE_FIELD_ID
                            } else {
                                *field_id
                            }
                        })
                        .collect::<Vec<_>>()
                        .into();
                }
                // A file carrying a spilled row lineage sequence stays: its
                // reserved ids are never in the schema, and it is the only copy.
                let spilled = frag.spilled_row_lineage_field_ids();
                frag.files.retain(|f| {
                    f.fields
                        .iter()
                        .any(|field| schema_field_ids.contains(field) || spilled.contains(field))
                });
                Ok(frag)
            })
            .collect::<Result<Vec<_>>>()?;

        TransactionBuilder::new(
            dataset.manifest.version,
            Operation::Merge {
                schema: new_schema,
                fragments,
                preserves_nullability: !cast_touches_required,
            },
        )
        .transaction_properties(transaction_properties)
        .build()
    };

    // TODO: adjust the indices here for the new schema

    dataset
        .apply_commit(transaction, &Default::default(), &Default::default())
        .await?;

    Ok(())
}

/// Remove columns from the dataset.
///
/// This is a metadata-only operation and does not remove the data from the
/// underlying storage. In order to remove the data, you must subsequently
/// call `compact_files` to rewrite the data without the removed columns and
/// then call `cleanup_old_versions` to remove the old files.
/// The schema a [`drop_columns`] of `columns` would project to, validated
/// against the manifest without modifying the dataset.
///
/// Split out for a caller that must not write anything until the whole
/// projection is known to be valid against this revision: approximating the
/// rules here is easy to get wrong, because dropping a struct's last child
/// removes the struct, and a field whose data files disagree on metadata
/// semantics is refused outright.
///
/// [`drop_columns`] also checks the MemWAL index before committing.
/// It refuses to drop primary keys or columns used for sharding.
pub fn plan_drop_columns(dataset: &Dataset, columns: &[&str]) -> Result<Schema> {
    lance_table::format::plan_drop_columns(dataset.manifest.as_ref(), columns)
}

pub(super) async fn drop_columns(
    dataset: &mut Dataset,
    columns: &[&str],
    transaction_properties: Option<HashMap<String, String>>,
) -> Result<()> {
    let new_schema = plan_drop_columns(dataset, columns)?;

    // Compared by field id, not by the names asked for: dropping a struct
    // drops a key nested in it.
    let drops_key = dataset
        .schema()
        .unenforced_primary_key()
        .iter()
        .any(|key| new_schema.field_by_id(key.id).is_none());
    reject_on_mem_wal(
        dataset,
        drops_key.then_some(UnsupportedSchemaChange::DropKey),
    )
    .await?;

    // A table carrying column-group state (including an empty B layout) must
    // not drop fields through the legacy `Project` path: that would leave
    // group members dangling or silently empty groups. One V2 composite drops
    // the fields and updates or removes the affected groups atomically. L0
    // tables keep the legacy path.
    if dataset.manifest.has_column_groups() {
        return commit_schema_drop(dataset, &new_schema, transaction_properties, "drop columns")
            .await;
    }

    let transaction = TransactionBuilder::new(
        dataset.manifest.version,
        Operation::Project {
            schema: new_schema,
            preserves_nullability: true,
        },
    )
    .transaction_properties(transaction_properties.map(Arc::new))
    .build();

    dataset
        .apply_commit(transaction, &Default::default(), &Default::default())
        .await?;

    Ok(())
}

#[cfg(test)]
mod test {
    use std::{collections::HashMap, fs, num::NonZero, path::Path as StdPath, sync::Mutex};

    use crate::dataset::transaction::Transaction;

    use crate::index::DatasetIndexExt;
    use crate::session::index_caches::IndexMetadataKey;
    use crate::utils::test::{DatagenExt, FragmentCount, FragmentRowCount};
    use arrow_array::types::Int32Type;

    /// What the `add_columns` guard refuses, and what it lets through.
    ///
    /// Only a value that is null for every row is allowed: the WAL's rows are
    /// not there to be computed and take a null when they merge down, so
    /// anything else would leave them differing from the base table's rows.
    /// Folding decides it — an expression that reads a column or is volatile
    /// does not fold, and one that folds to a non-null literal is a value the
    /// WAL's rows would not get.
    #[tokio::test]
    async fn add_columns_on_a_mem_wal_table_allows_only_an_always_null_value() {
        use crate::dataset::mem_wal::DatasetMemWalExt;
        use arrow_array::Int64Array;

        // (expression, allowed, what the case is)
        let cases: &[(&str, bool, &str)] = &[
            ("cast(NULL as bigint)", true, "a typed null"),
            (
                "cast(NULL as timestamp)",
                true,
                "a typed null whose type carries a unit",
            ),
            (
                "arrow_cast(NULL, 'Timestamp(Microsecond, None)')",
                true,
                "the arrow_cast spelling of the same",
            ),
            (
                "cast(cast(NULL as int) as bigint)",
                true,
                "nested casts still fold to a null",
            ),
            ("NULL + 1", true, "arithmetic over a null folds to a null"),
            (
                "cast(true as boolean)",
                false,
                "a non-null constant: the base table's rows would get `true` and \
                 the WAL's rows a null",
            ),
            ("coalesce(NULL, 5)", false, "reads as null but folds to 5"),
            ("NULL IS NULL", false, "reads as null but folds to true"),
            ("value * 2", false, "reads a column, so it is per-row"),
            ("random()", false, "volatile, so it does not fold"),
            ("now()", false, "folds, but to a non-null timestamp"),
        ];

        for (expression, allowed, case) in cases {
            let schema = Arc::new(ArrowSchema::new(vec![
                ArrowField::new("id", DataType::Int64, false),
                ArrowField::new("value", DataType::Int64, true),
            ]));
            let batch = RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int64Array::from(vec![1i64])),
                    Arc::new(Int64Array::from(vec![Some(10i64)])),
                ],
            )
            .unwrap();
            let uri = format!("memory://mem_wal_add_guard_{}", uuid::Uuid::new_v4());
            let batches = RecordBatchIterator::new([Ok(batch)], schema.clone());
            let mut dataset = Dataset::write(batches, &uri, Some(WriteParams::default()))
                .await
                .unwrap();
            dataset
                .initialize_mem_wal()
                .unsharded()
                .execute()
                .await
                .unwrap();

            let result = dataset
                .add_columns(
                    NewColumnTransform::SqlExpressions(vec![(
                        "added".into(),
                        (*expression).to_string(),
                    )]),
                    None,
                    None,
                )
                .await;

            if *allowed {
                result.unwrap_or_else(|e| panic!("`{expression}` ({case}) must be allowed: {e}"));
            } else {
                let err = result
                    .err()
                    .unwrap_or_else(|| panic!("`{expression}` ({case}) must be refused"));
                assert!(
                    err.to_string().contains("cannot add a computed column"),
                    "`{expression}` ({case}) refused for the wrong reason: {err}"
                );
            }
        }
    }

    /// The fragment-level route is guarded too.
    ///
    /// It reaches `add_columns_to_fragments` without passing through
    /// `Dataset::add_columns`, so a guard on the dataset alone would let a
    /// caller compute the column a fragment at a time and commit the results
    /// as a `Merge` — the same wrong value by a longer road.
    #[tokio::test]
    async fn add_columns_on_a_fragment_of_a_mem_wal_table_is_refused() {
        use crate::dataset::mem_wal::DatasetMemWalExt;
        use arrow_array::Int64Array;

        let schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int64, false),
            ArrowField::new("value", DataType::Int64, true),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int64Array::from(vec![1i64])),
                Arc::new(Int64Array::from(vec![Some(10i64)])),
            ],
        )
        .unwrap();
        let uri = format!("memory://mem_wal_frag_guard_{}", uuid::Uuid::new_v4());
        let batches = RecordBatchIterator::new([Ok(batch)], schema.clone());
        let mut dataset = Dataset::write(batches, &uri, Some(WriteParams::default()))
            .await
            .unwrap();
        dataset
            .initialize_mem_wal()
            .unsharded()
            .execute()
            .await
            .unwrap();

        let fragment = dataset
            .get_fragments()
            .into_iter()
            .next()
            .expect("fragment");
        let err = fragment
            .add_columns(
                NewColumnTransform::SqlExpressions(vec![("doubled".into(), "value * 2".into())]),
                None,
                None,
            )
            .await
            .expect_err("the fragment route must be refused too");
        assert!(
            err.to_string().contains("cannot add a computed column"),
            "unexpected error: {err}"
        );

        // The all-null case is allowed here as well.
        fragment
            .add_columns(
                NewColumnTransform::SqlExpressions(vec![(
                    "empty".into(),
                    "cast(NULL as bigint)".into(),
                )]),
                None,
                None,
            )
            .await
            .expect("an always-null value must be allowed on a fragment too");
    }

    /// The guard reads nothing but the MemWAL's presence: every expression it
    /// refuses above is still allowed on a table without one.
    #[tokio::test]
    async fn add_columns_without_a_mem_wal_is_untouched_by_the_guard() {
        use arrow_array::Int64Array;

        for expression in ["cast(true as boolean)", "coalesce(NULL, 5)", "value * 2"] {
            let schema = Arc::new(ArrowSchema::new(vec![
                ArrowField::new("id", DataType::Int64, false),
                ArrowField::new("value", DataType::Int64, true),
            ]));
            let batch = RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int64Array::from(vec![1i64])),
                    Arc::new(Int64Array::from(vec![Some(10i64)])),
                ],
            )
            .unwrap();
            let uri = format!("memory://no_mem_wal_add_{}", uuid::Uuid::new_v4());
            let batches = RecordBatchIterator::new([Ok(batch)], schema.clone());
            let mut dataset = Dataset::write(batches, &uri, Some(WriteParams::default()))
                .await
                .unwrap();

            dataset
                .add_columns(
                    NewColumnTransform::SqlExpressions(vec![(
                        "added".into(),
                        expression.to_string(),
                    )]),
                    None,
                    None,
                )
                .await
                .unwrap_or_else(|e| panic!("`{expression}` must be unaffected: {e}"));
        }
    }

    /// Renaming a primary key column is refused; other columns rename freely.
    #[tokio::test]
    async fn alter_columns_on_a_mem_wal_table_refuses_renaming_the_key() {
        use crate::dataset::mem_wal::DatasetMemWalExt;
        use arrow_array::Int64Array;
        use lance_core::datatypes::{
            LANCE_UNENFORCED_PRIMARY_KEY, LANCE_UNENFORCED_PRIMARY_KEY_POSITION,
        };

        let key_meta = HashMap::from([
            (LANCE_UNENFORCED_PRIMARY_KEY.to_string(), "true".to_string()),
            (
                LANCE_UNENFORCED_PRIMARY_KEY_POSITION.to_string(),
                "0".to_string(),
            ),
        ]);
        let schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int64, false).with_metadata(key_meta),
            ArrowField::new("value", DataType::Int64, true),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int64Array::from(vec![1i64])),
                Arc::new(Int64Array::from(vec![Some(10i64)])),
            ],
        )
        .unwrap();
        let uri = format!("memory://mem_wal_rename_key_{}", uuid::Uuid::new_v4());
        let batches = RecordBatchIterator::new([Ok(batch)], schema.clone());
        let mut dataset = Dataset::write(batches, &uri, Some(WriteParams::default()))
            .await
            .unwrap();
        assert!(
            !dataset.schema().unenforced_primary_key().is_empty(),
            "the test table must declare a key for the guard to have anything to refuse"
        );
        dataset
            .initialize_mem_wal()
            .unsharded()
            .execute()
            .await
            .unwrap();

        let err = dataset
            .alter_columns(&[ColumnAlteration::new("id".into()).rename("key".into())])
            .await
            .expect_err("renaming the key must be refused");
        assert!(
            err.to_string()
                .contains("cannot rename a primary key column"),
            "unexpected error: {err}"
        );

        dataset
            .alter_columns(&[ColumnAlteration::new("value".into()).rename("amount".into())])
            .await
            .expect("renaming any other column must still be allowed");
        assert!(dataset.schema().field("amount").is_some());
    }

    /// Dropping a primary key column is refused; other columns drop freely.
    #[tokio::test]
    async fn drop_columns_on_a_mem_wal_table_refuses_dropping_the_key() {
        use crate::dataset::mem_wal::DatasetMemWalExt;
        use arrow_array::Int64Array;
        use lance_core::datatypes::{
            LANCE_UNENFORCED_PRIMARY_KEY, LANCE_UNENFORCED_PRIMARY_KEY_POSITION,
        };

        let key_meta = HashMap::from([
            (LANCE_UNENFORCED_PRIMARY_KEY.to_string(), "true".to_string()),
            (
                LANCE_UNENFORCED_PRIMARY_KEY_POSITION.to_string(),
                "0".to_string(),
            ),
        ]);
        let schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int64, false).with_metadata(key_meta),
            ArrowField::new("value", DataType::Int64, true),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int64Array::from(vec![1i64])),
                Arc::new(Int64Array::from(vec![Some(10i64)])),
            ],
        )
        .unwrap();
        let uri = format!("memory://mem_wal_drop_key_{}", uuid::Uuid::new_v4());
        let batches = RecordBatchIterator::new([Ok(batch)], schema.clone());
        let mut dataset = Dataset::write(batches, &uri, Some(WriteParams::default()))
            .await
            .unwrap();
        dataset
            .initialize_mem_wal()
            .unsharded()
            .execute()
            .await
            .unwrap();

        let err = dataset
            .drop_columns(&["id"])
            .await
            .expect_err("dropping the key must be refused");
        assert!(
            err.to_string().contains("cannot drop a primary key column"),
            "unexpected error: {err}"
        );

        dataset
            .drop_columns(&["value"])
            .await
            .expect("dropping any other column must still be allowed");
        assert!(dataset.schema().field("value").is_none());
    }

    #[tokio::test]
    async fn initialize_mem_wal_after_a_concurrent_drop() -> Result<()> {
        let mut dataset = gen_batch()
            .col("id", array::step::<Int32Type>())
            .col("tenant", array::step::<Int32Type>())
            .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(1))
            .await?;
        let mut stale = dataset.clone();
        dataset.drop_columns(&["tenant"]).await?;

        let error = stale
            .initialize_mem_wal()
            .identity_sharding("tenant")
            .execute()
            .await
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(
            error.to_string().contains("MemWAL sharding spec"),
            "{error}"
        );
        assert_eq!(
            dataset.latest_version_id().await?,
            dataset.version().version
        );

        // The same stale snapshot can still shard by a surviving column.
        stale
            .initialize_mem_wal()
            .identity_sharding("id")
            .execute()
            .await?;
        Ok(())
    }

    #[tokio::test]
    async fn drop_columns_on_a_mem_wal_table_preserves_sharding_sources() -> Result<()> {
        let mut dataset = gen_batch()
            .col("id", array::step::<Int32Type>())
            .col(
                "context",
                array::rand_struct(ArrowFields::from(vec![ArrowField::new(
                    "tenant",
                    DataType::Int32,
                    true,
                )])),
            )
            .col("unused", array::step::<Int32Type>())
            .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(1))
            .await?;
        dataset
            .initialize_mem_wal()
            .bucket_sharding("context.tenant", 4)
            .execute()
            .await?;
        dataset
            .alter_columns(&[ColumnAlteration::new("context.tenant".into()).rename("org".into())])
            .await?;

        let version = dataset.version().version;
        let error = dataset
            .drop_columns(&["unused", "context"])
            .await
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(error.to_string().contains("context.org"), "{error}");
        assert!(
            error.to_string().contains("MemWAL sharding spec"),
            "{error}"
        );
        assert_eq!(dataset.latest_version_id().await?, version);
        dataset.drop_columns(&["unused"]).await?;
        Ok(())
    }

    /// What the MemWAL guard refuses, and what it lets through.
    ///
    /// A retype and a genuine tightening are refused. Restating `nullable:
    /// false` on a column that already forbids nulls asks for nothing, so it
    /// is answered the same way a table without a MemWAL answers it.
    #[tokio::test]
    async fn alter_columns_on_a_mem_wal_table_refuses_only_what_it_must() {
        use crate::dataset::mem_wal::DatasetMemWalExt;
        use arrow_array::Int64Array;

        let schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int64, false),
            ArrowField::new("value", DataType::Int64, true),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int64Array::from(vec![1i64])),
                Arc::new(Int64Array::from(vec![Some(10i64)])),
            ],
        )
        .unwrap();
        let uri = format!("memory://mem_wal_alter_guard_{}", uuid::Uuid::new_v4());
        let batches = RecordBatchIterator::new([Ok(batch)], schema.clone());
        let mut dataset = Dataset::write(batches, &uri, Some(WriteParams::default()))
            .await
            .unwrap();
        dataset
            .initialize_mem_wal()
            .unsharded()
            .execute()
            .await
            .unwrap();

        let err = dataset
            .alter_columns(&[ColumnAlteration::new("value".into()).cast_to(DataType::Int32)])
            .await
            .expect_err("a retype must be refused");
        assert!(
            err.to_string().contains("cannot change a column's type"),
            "unexpected error: {err}"
        );

        let err = dataset
            .alter_columns(&[ColumnAlteration::new("value".into()).set_nullable(false)])
            .await
            .expect_err("tightening a nullable column must be refused");
        assert!(
            err.to_string()
                .contains("cannot make a column non-nullable"),
            "unexpected error: {err}"
        );

        // `id` already forbids nulls, so this asks for nothing.
        dataset
            .alter_columns(&[ColumnAlteration::new("id".into()).set_nullable(false)])
            .await
            .expect("restating a column's existing nullability must be allowed");
    }

    #[test]
    fn test_merge_introduces_required_field() {
        let schema = |fields: Vec<ArrowField>| Schema::try_from(&ArrowSchema::new(fields)).unwrap();
        let strukt = |name: &str, nullable: bool, children: Vec<ArrowField>| {
            ArrowField::new(
                name,
                DataType::Struct(ArrowFields::from(children)),
                nullable,
            )
        };
        let int = |name: &str, nullable: bool| ArrowField::new(name, DataType::Int32, nullable);

        let old = schema(vec![
            strukt("s", true, vec![int("a", true)]),
            strukt("r", false, vec![int("a", true)]),
        ]);
        // The first new node on each path decides, at any depth; any new node
        // under a non-nullable top-level column claims regardless.
        for (merged, expected) in [
            // A nullable new child under a non-nullable top-level column claims
            // by design, even though the reader can synthesize it.
            (
                schema(vec![
                    strukt("s", true, vec![int("a", true)]),
                    strukt("r", false, vec![int("a", true), int("b", true)]),
                ]),
                true,
            ),
            // Required new child under an existing parent: stale rows supply
            // the parent, so the child would read as unmasked null.
            (
                schema(vec![strukt(
                    "s",
                    true,
                    vec![int("a", true), int("b", false)],
                )]),
                true,
            ),
            (
                schema(vec![strukt(
                    "s",
                    true,
                    vec![int("a", true), int("b", true)],
                )]),
                false,
            ),
            // A wholly new nullable container masks its required inside.
            (
                schema(vec![
                    strukt("s", true, vec![int("a", true)]),
                    strukt("t", true, vec![int("c", false)]),
                ]),
                false,
            ),
            // Same, when the new container hangs under an existing parent.
            (
                schema(vec![strukt(
                    "s",
                    true,
                    vec![int("a", true), strukt("t", true, vec![int("c", false)])],
                )]),
                false,
            ),
            (
                schema(vec![
                    strukt("s", true, vec![int("a", true)]),
                    int("b", false),
                ]),
                true,
            ),
            (schema(vec![strukt("s", true, vec![int("a", true)])]), false),
        ] {
            assert_eq!(
                merge_introduces_required_field(&old, &merged),
                expected,
                "merged={merged:?}"
            );
        }
    }

    use crate::dataset::optimize::{CompactionOptions, compact_files};
    use crate::dataset::{InsertBuilder, WriteMode, WriteParams};
    use arrow_array::builder::BinaryBuilder;
    use arrow_array::cast::AsArray;
    use arrow_array::types::Float64Type;
    use arrow_array::{
        ArrayRef, BinaryArray, Date64Array, Decimal128Array, DictionaryArray, FixedSizeListArray,
        Float32Array, Float64Array, Int32Array, Int64Array, LargeStringArray, ListArray,
        RecordBatchIterator, StringArray, StructArray, TimestampNanosecondArray,
        TimestampSecondArray, UInt32Array, record_batch,
    };
    use arrow_buffer::{NullBuffer, OffsetBuffer};
    use arrow_cast::cast_with_options;
    use arrow_schema::TimeUnit;
    use lance_arrow::FixedSizeListArrayExt;

    use super::*;
    use arrow_schema::Fields as ArrowFields;
    use lance_core::datatypes::BLOB_V2_DESC_TYPE;
    use lance_core::utils::tempfile::TempStrDir;
    use lance_datagen::{array, gen_batch};
    use lance_file::version::{ConcreteFileVersion, LanceFileVersion};
    use lance_index::{IndexType, optimize::OptimizeOptions, scalar::ScalarIndexParams};
    use lance_table::format::{BasePath, DataFile};
    use rstest::rstest;

    // Used to validate that futures returned are Send.
    fn require_send<T: Send>(t: T) -> T {
        t
    }

    #[rstest]
    #[case::row_id("_rowid")]
    #[case::row_address("_rowaddr")]
    #[case::row_offset("_rowoffset")]
    #[case::created_version("_row_created_at_version")]
    #[case::updated_version("_row_last_updated_at_version")]
    #[tokio::test]
    async fn schema_changes_reject_reserved_column_names(#[case] name: &str) -> Result<()> {
        let batch = arrow_array::record_batch!(("id", Int32, [Some(1), None]))?;
        let reader = RecordBatchIterator::new([Ok(batch.clone())], batch.schema());
        let mut dataset = Dataset::write(
            reader,
            "memory://",
            Some(WriteParams {
                max_rows_per_file: 1,
                ..Default::default()
            }),
        )
        .await?;
        assert_eq!(dataset.get_fragments().len(), 2);
        let version = dataset.version().version;
        let error = dataset
            .alter_columns(&[ColumnAlteration::new("id".into()).rename(name.into())])
            .await
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains(&format!("path '{name}'")));
        assert!(error.to_string().contains("reserved name"));

        let output_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            name,
            DataType::Int32,
            true,
        )]));
        let output = RecordBatch::try_new(output_schema.clone(), vec![batch["id"].clone()])?;
        let transforms = [
            NewColumnTransform::SqlExpressions(vec![(name.into(), "id + 1".into())]),
            NewColumnTransform::AllNulls(output_schema.clone()),
            NewColumnTransform::Stream(
                RecordBatchIterator::new([Ok(output.clone())], output_schema.clone()).into_stream(),
            ),
            NewColumnTransform::Reader(Box::new(RecordBatchIterator::new(
                [Ok(output)],
                output_schema.clone(),
            ))),
            NewColumnTransform::BatchUDF(BatchUDF {
                mapper: Box::new(|_| {
                    panic!("reserved names must be rejected before running the UDF")
                }),
                output_schema,
                result_checkpoint: None,
            }),
        ];
        for transform in transforms {
            let error = dataset
                .add_columns(transform, None, None)
                .await
                .unwrap_err();
            assert!(matches!(error, Error::InvalidInput { .. }));
            assert!(error.to_string().contains(&format!("path '{name}'")));
            assert!(error.to_string().contains("reserved name"));
            assert_eq!(dataset.version().version, version);
        }
        let actual = dataset.scan().with_row_id().try_into_batch().await?;
        assert_eq!(actual["id"].as_ref(), batch["id"].as_ref());
        assert!(actual.column_by_name("_rowid").is_some());
        Ok(())
    }

    #[tokio::test]
    async fn schema_changes_allow_nested_system_column_names() -> Result<()> {
        let batch = arrow_array::record_batch!(("id", Int32, [1, 2]))?;
        let reader = RecordBatchIterator::new([Ok(batch.clone())], batch.schema());
        let mut dataset = Dataset::write(reader, "memory://", None).await?;
        dataset
            .add_columns(
                NewColumnTransform::AllNulls(Arc::new(ArrowSchema::new(vec![ArrowField::new(
                    "nested",
                    DataType::Struct(vec![ArrowField::new("_rowid", DataType::Int32, true)].into()),
                    true,
                )]))),
                None,
                None,
            )
            .await?;
        dataset
            .alter_columns(&[
                ColumnAlteration::new("nested._rowid".into()).rename("_rowaddr".into())
            ])
            .await?;
        assert!(dataset.schema().field("nested._rowaddr").is_some());
        assert_eq!(
            dataset
                .scan()
                .with_row_id()
                .try_into_batch()
                .await?
                .num_rows(),
            2
        );
        Ok(())
    }

    fn file_paths_in(dir: impl AsRef<StdPath>) -> Vec<String> {
        fn collect_files(
            base_dir: &StdPath,
            dir: &StdPath,
            files: &mut Vec<String>,
        ) -> std::io::Result<()> {
            if !dir.exists() {
                return Ok(());
            }
            for entry in std::fs::read_dir(dir)? {
                let path = entry?.path();
                if path.is_dir() {
                    collect_files(base_dir, &path, files)?;
                } else if path.is_file()
                    && path
                        .file_name()
                        .and_then(|name| name.to_str())
                        .is_some_and(|file_name| !file_name.starts_with('.'))
                {
                    files.push(
                        path.strip_prefix(base_dir)
                            .unwrap()
                            .to_string_lossy()
                            .to_string(),
                    );
                }
            }
            Ok(())
        }

        let base_dir = dir.as_ref();
        let mut files = Vec::new();
        collect_files(base_dir, base_dir, &mut files).unwrap();
        files.sort();
        files
    }

    fn data_file_paths_in(base_dir: &str) -> Vec<String> {
        file_paths_in(StdPath::new(base_dir).join("data"))
    }

    #[tokio::test]
    async fn test_append_columns_exprs() -> Result<()> {
        let num_rows = 5;
        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "id",
            DataType::Int32,
            false,
        )]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from_iter_values(0..num_rows as i32))],
        )?;
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema.clone());

        let test_dir = TempStrDir::default();
        let test_uri = &test_dir;
        let mut dataset = Dataset::write(
            reader,
            test_uri,
            Some(WriteParams {
                data_storage_version: Some(LanceFileVersion::Legacy),
                ..Default::default()
            }),
        )
        .await?;
        dataset.validate().await?;

        // Adding a duplicate column name will break
        let fut = dataset.add_columns(
            NewColumnTransform::SqlExpressions(vec![("id".into(), "id + 1".into())]),
            None,
            None,
        );
        // (Quick validation that the future is Send)
        let res = require_send(fut).await;
        assert!(matches!(res, Err(Error::InvalidInput { .. })));

        let version = dataset.version().version;
        let reserved_batch = record_batch!(("_rowid", Int32, [0, 1, 2, 3, 4]))?;
        let reserved_schema = reserved_batch.schema();
        let err = dataset
            .add_columns(
                NewColumnTransform::Reader(Box::new(RecordBatchIterator::new(
                    vec![Ok(reserved_batch)],
                    reserved_schema,
                ))),
                None,
                None,
            )
            .await
            .unwrap_err();
        assert!(matches!(&err, Error::InvalidInput { .. }), "{err}");
        assert!(err.to_string().contains("reserved name"), "{err}");
        assert_eq!(dataset.version().version, version);

        let err = dataset
            .add_columns(
                NewColumnTransform::SqlExpressions(vec![("".into(), "id + 1".into())]),
                None,
                None,
            )
            .await
            .unwrap_err();
        assert!(matches!(&err, Error::InvalidInput { .. }), "{err}");
        assert!(err.to_string().contains("empty name"), "{err}");
        assert_eq!(dataset.version().version, version);

        // Can add a column that is independent of any existing ones
        dataset
            .add_columns(
                NewColumnTransform::SqlExpressions(vec![("value".into(), "2 * random()".into())]),
                None,
                None,
            )
            .await?;

        // Can add a column derived from an existing one.
        dataset
            .add_columns(
                NewColumnTransform::SqlExpressions(vec![("double_id".into(), "2 * id".into())]),
                None,
                None,
            )
            .await?;

        // Can derive a column from existing ones across multiple data files.
        dataset
            .add_columns(
                NewColumnTransform::SqlExpressions(vec![(
                    "triple_id".into(),
                    "id + double_id".into(),
                )]),
                None,
                None,
            )
            .await?;

        // These can be read back, the dataset is valid
        dataset.validate().await?;

        let data = dataset.scan().try_into_batch().await?;
        let expected_schema = ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int32, false),
            ArrowField::new("value", DataType::Float64, true),
            ArrowField::new("double_id", DataType::Int32, false),
            ArrowField::new("triple_id", DataType::Int32, false),
        ]);
        assert_eq!(data.schema().as_ref(), &expected_schema);
        assert_eq!(data.num_rows(), num_rows);

        Ok(())
    }

    #[tokio::test]
    async fn test_add_columns_preserves_files_when_commit_status_is_unknown() -> Result<()> {
        use crate::utils::test::{AmbiguousCommitHandler, AmbiguousFailure};

        let num_rows = 5;
        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "id",
            DataType::Int32,
            false,
        )]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from_iter_values(0..num_rows))],
        )?;
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
        let test_dir = TempStrDir::default();
        let test_uri = test_dir.as_str();
        let handler = Arc::new(AmbiguousCommitHandler::default());
        let mut dataset = Dataset::write(
            reader,
            test_uri,
            Some(WriteParams {
                commit_handler: Some(handler.clone()),
                ..Default::default()
            }),
        )
        .await?;
        let files_before = data_file_paths_in(test_uri);

        handler.fail_next(AmbiguousFailure::LandAndError);
        handler
            .fail_resolve
            .store(true, std::sync::atomic::Ordering::SeqCst);
        let error = dataset
            .add_columns(
                NewColumnTransform::SqlExpressions(vec![("double_id".into(), "2 * id".into())]),
                None,
                None,
            )
            .await
            .expect_err("unverifiable commit outcome must be reported");
        assert!(
            error.is_commit_status_unknown(),
            "expected CommitStatusUnknown, got: {error:?}"
        );
        assert!(data_file_paths_in(test_uri).len() > files_before.len());

        handler
            .fail_resolve
            .store(false, std::sync::atomic::Ordering::SeqCst);
        let reopened = Dataset::open(test_uri).await?;
        let data = reopened.scan().try_into_batch().await?;
        let double_id = data
            .column_by_name("double_id")
            .unwrap()
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap();
        assert_eq!(double_id, &Int32Array::from(vec![0, 2, 4, 6, 8]));

        Ok(())
    }

    /// Regression test: when an entire read batch has been deleted, the updater
    /// yields a 0-row batch and the deleted rows must still be restored, because
    /// every data file in a fragment has to keep the same physical row count.
    ///
    /// A single fragment holds 150 rows and 50 consecutive rows are deleted. Read
    /// with batch_size=50 the deleted run lines up exactly with one read batch,
    /// which therefore arrives empty. The run is placed at the start, in the
    /// middle, and at the end because the restorer treats those positions
    /// differently: a deleted run that trails a live batch is greedily appended to
    /// it, while a run starting at row 0 has no preceding batch to absorb it.
    #[rstest]
    #[case::leading("i < 50", (50..150).collect::<Vec<i32>>())]
    #[case::middle("i >= 50 AND i < 100", (0..50).chain(100..150).collect::<Vec<i32>>())]
    #[case::trailing("i >= 100", (0..100).collect::<Vec<i32>>())]
    #[tokio::test]
    async fn test_add_columns_with_fully_deleted_batch(
        #[case] delete_predicate: &str,
        #[case] expected_live_ids: Vec<i32>,
        #[values(true, false)] new_column_nullable: bool,
    ) -> Result<()> {
        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "i",
            DataType::Int32,
            false,
        )]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from_iter_values(0..150))],
        )?;
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema.clone());

        let test_dir = TempStrDir::default();
        let test_uri = &test_dir;
        let mut dataset = Dataset::write(
            reader,
            test_uri,
            Some(WriteParams {
                max_rows_per_file: 200, // keep all rows in a single fragment
                ..Default::default()
            }),
        )
        .await?;

        dataset.delete(delete_predicate).await?;
        assert_eq!(dataset.count_rows(None).await?, 100);

        let new_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "j",
            DataType::Int32,
            new_column_nullable,
        )]));
        let new_batch = RecordBatch::try_new(
            new_schema.clone(),
            vec![Arc::new(Int32Array::from_iter_values(0..100))],
        )?;
        let reader = RecordBatchIterator::new(vec![Ok(new_batch)], new_schema.clone());

        // Read with batch_size=50 so the deleted rows form a full empty batch.
        dataset
            .add_columns(NewColumnTransform::Reader(Box::new(reader)), None, Some(50))
            .await?;
        dataset.validate().await?;

        let data = dataset.scan().try_into_batch().await?;
        assert_eq!(data.num_rows(), 100);
        assert_eq!(
            data.column_by_name("i").unwrap().as_ref(),
            &Int32Array::from(expected_live_ids)
        );
        assert_eq!(
            data.column_by_name("j").unwrap().as_ref(),
            &Int32Array::from_iter_values(0..100)
        );

        Ok(())
    }

    /// The handle a write returns keeps the dictionary values it was inferred with,
    /// and the manifest that another commit makes it reload does not.
    #[rstest]
    #[tokio::test]
    async fn test_add_columns_to_dictionary_dataset_after_other_commit(
        #[values(LanceFileVersion::Legacy, LanceFileVersion::Stable)]
        data_storage_version: LanceFileVersion,
    ) -> Result<()> {
        let dictionary: DictionaryArray<Int32Type> = ["a", "b", "a"].into_iter().collect();
        let batch = RecordBatch::try_from_iter([
            ("i", Arc::new(Int32Array::from(vec![0, 1, 2])) as ArrayRef),
            ("d", Arc::new(dictionary) as ArrayRef),
        ])?;
        let test_dir = TempStrDir::default();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            &test_dir,
            Some(WriteParams {
                max_rows_per_file: 2,
                data_storage_version: Some(data_storage_version),
                ..Default::default()
            }),
        )
        .await?;
        assert_eq!(dataset.get_fragments().len(), 2);

        let mut other = Dataset::open(&test_dir).await?;
        other.update_config([("key", "value")]).await?;

        dataset
            .add_columns(
                NewColumnTransform::SqlExpressions(vec![("j".into(), "i + 1".into())]),
                None,
                None,
            )
            .await?;
        dataset.validate().await?;

        let result = Dataset::open(&test_dir)
            .await?
            .scan()
            .try_into_batch()
            .await?;
        assert_eq!(&result["d"], &batch["d"]);
        assert_eq!(result["j"].as_primitive::<Int32Type>().values(), &[1, 2, 3]);
        Ok(())
    }

    /// A zero batch size cannot slice the fragment read into batches, so it must be
    /// rejected as invalid input instead of panicking in the read planner.
    #[tokio::test]
    async fn test_add_columns_rejects_zero_batch_size() -> Result<()> {
        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "i",
            DataType::Int32,
            false,
        )]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from_iter_values(0..10))],
        )?;
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
        let mut dataset = Dataset::write(reader, "memory://", None).await?;

        let new_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "j",
            DataType::Int32,
            false,
        )]));
        let new_batch = RecordBatch::try_new(
            new_schema.clone(),
            vec![Arc::new(Int32Array::from_iter_values(0..10))],
        )?;
        let reader = RecordBatchIterator::new(vec![Ok(new_batch)], new_schema);

        let err = dataset
            .add_columns(NewColumnTransform::Reader(Box::new(reader)), None, Some(0))
            .await
            .unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err:?}");
        assert!(
            err.to_string()
                .contains("batch_size must be greater than zero"),
            "{err}"
        );

        Ok(())
    }

    #[tokio::test]
    async fn test_add_columns_sql_reads_literal_column_names() -> Result<()> {
        let batch = arrow_array::record_batch!(
            ("a`b", Int64, [1, 2, 3, 4]),
            ("`c`", Int64, [10, 20, 30, 40])
        )?;
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            "memory://",
            Some(WriteParams {
                max_rows_per_file: 2,
                ..Default::default()
            }),
        )
        .await?;

        dataset
            .add_columns(
                NewColumnTransform::SqlExpressions(vec![(
                    "total".into(),
                    "`a``b` + ```c```".into(),
                )]),
                None,
                None,
            )
            .await?;

        let actual = dataset.scan().try_into_batch().await?;
        let expected = arrow_array::record_batch!(
            ("a`b", Int64, [1, 2, 3, 4]),
            ("`c`", Int64, [10, 20, 30, 40]),
            ("total", Int64, [11, 22, 33, 44])
        )?;
        assert_eq!(actual, expected);
        Ok(())
    }

    /// A leading deleted run longer than the batch size: the blanks it owes are deferred
    /// past several zero-row batches and then drained in bounded chunks.
    ///
    /// This is also the only test where deferred blanks and a restored batch are written
    /// in the same `Updater::update` call, so it is what pins their order. Swapping the
    /// two writes would put `payload` at physical rows 0..4 while `i` still lives at
    /// 20..24, and the assertions below would fail. The unit tests in `updater.rs` drive
    /// `restore` and the drain separately and cannot see that.
    #[tokio::test]
    async fn test_add_columns_chunks_nested_and_variable_width_blanks() -> Result<()> {
        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "i",
            DataType::Int32,
            false,
        )]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from_iter_values(0..25))],
        )?;
        let test_dir = TempStrDir::default();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch)], schema),
            &test_dir,
            Some(WriteParams {
                max_rows_per_file: 30,
                data_storage_version: Some(LanceFileVersion::V2_1),
                ..Default::default()
            }),
        )
        .await?;
        dataset.delete("i < 20").await?;

        let child = Arc::new(ArrowField::new("item", DataType::Int32, false));
        let lists = ListArray::try_new(
            child.clone(),
            OffsetBuffer::from_lengths([2; 5]),
            Arc::new(Int32Array::from_iter_values(0..10)),
            None,
        )?;
        let payload = BinaryArray::from(vec![
            &b"a"[..],
            &b"bb"[..],
            &b"ccc"[..],
            &b"dddd"[..],
            &b"eeeee"[..],
        ]);
        let new_schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("j", DataType::List(child), false),
            ArrowField::new("payload", DataType::Binary, false),
        ]));
        let new_batch = RecordBatch::try_new(
            new_schema.clone(),
            vec![Arc::new(lists.clone()), Arc::new(payload.clone())],
        )?;
        dataset
            .add_columns(
                NewColumnTransform::Reader(Box::new(RecordBatchIterator::new(
                    [Ok(new_batch)],
                    new_schema,
                ))),
                None,
                Some(5),
            )
            .await?;

        dataset.validate().await?;
        let data = dataset.scan().try_into_batch().await?;
        assert_eq!(
            data.column_by_name("i").unwrap().as_ref(),
            &Int32Array::from_iter_values(20..25)
        );
        assert_eq!(data.column_by_name("j").unwrap().as_ref(), &lists);
        assert_eq!(data.column_by_name("payload").unwrap().as_ref(), &payload);
        Ok(())
    }

    /// A JSON column reaches the writer as text and is re-encoded on the way in, so the
    /// blanks restored for its deleted rows have to survive that encoding. They do only
    /// because `jsonb` reads an empty value as the `null` document; this pins the whole
    /// path end to end so a stricter encoder cannot break `add_columns` silently.
    #[tokio::test]
    async fn test_add_columns_json_blanks_survive_encoding() -> Result<()> {
        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "i",
            DataType::Int32,
            false,
        )]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from_iter_values(0..6))],
        )?;
        let test_dir = TempStrDir::default();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch)], schema),
            &test_dir,
            Some(WriteParams {
                data_storage_version: Some(LanceFileVersion::V2_1),
                ..Default::default()
            }),
        )
        .await?;
        dataset.delete("i % 2 = 1").await?;

        let documents = (0..3)
            .map(|i| format!(r#"{{"n": {i}}}"#))
            .collect::<Vec<_>>();
        let json_field =
            ArrowField::new("j", DataType::Utf8, false).with_metadata(HashMap::from([(
                lance_arrow::ARROW_EXT_NAME_KEY.to_string(),
                lance_arrow::json::ARROW_JSON_EXT_NAME.to_string(),
            )]));
        let new_schema = Arc::new(ArrowSchema::new(vec![json_field]));
        let new_batch = RecordBatch::try_new(
            new_schema.clone(),
            vec![Arc::new(StringArray::from(documents.clone()))],
        )?;
        dataset
            .add_columns(
                NewColumnTransform::Reader(Box::new(RecordBatchIterator::new(
                    [Ok(new_batch)],
                    new_schema,
                ))),
                None,
                None,
            )
            .await?;

        dataset.validate().await?;
        let data = dataset.scan().try_into_batch().await?;
        let read_back = data
            .column_by_name("j")
            .unwrap()
            .as_string::<i32>()
            .iter()
            .map(|value| value.unwrap().to_string())
            .collect::<Vec<_>>();
        // JSONB round trips as canonical text, so compare parsed shape, not spacing.
        assert_eq!(
            read_back
                .iter()
                .map(|value| value.replace(' ', ""))
                .collect::<Vec<_>>(),
            documents
                .iter()
                .map(|value| value.replace(' ', ""))
                .collect::<Vec<_>>()
        );
        Ok(())
    }

    /// Types that could not receive a physical null before this change, now driven through
    /// a real writer rather than only through `add_blanks`: a nullable map and a nullable
    /// variable-width struct child. Map columns are only writable from V2_2 on -- V2_1
    /// rejects them outright and V2_0 has no encoding -- so the map arm of `blank_plan` is
    /// unreachable through a writer before then.
    #[rstest]
    #[case::v2_2(LanceFileVersion::V2_2)]
    #[case::v2_3(LanceFileVersion::V2_3)]
    #[tokio::test]
    async fn test_add_columns_null_blank_types_round_trip(
        #[case] version: LanceFileVersion,
    ) -> Result<()> {
        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "id",
            DataType::Int32,
            false,
        )]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from_iter_values(0..6))],
        )?;
        let test_dir = TempStrDir::default();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch)], schema),
            &test_dir,
            Some(WriteParams {
                data_storage_version: Some(version),
                ..Default::default()
            }),
        )
        .await?;
        dataset.delete("id % 2 = 1").await?;

        let entry_fields = ArrowFields::from(vec![
            ArrowField::new("keys", DataType::Int32, false),
            ArrowField::new("values", DataType::Int32, true),
        ]);
        let entries = StructArray::new(
            entry_fields.clone(),
            vec![
                Arc::new(Int32Array::from(vec![1, 2, 3])),
                Arc::new(Int32Array::from(vec![10, 20, 30])),
            ],
            None,
        );
        let entries_field = Arc::new(ArrowField::new(
            "entries",
            DataType::Struct(entry_fields),
            false,
        ));
        let maps = arrow_array::MapArray::try_new(
            entries_field.clone(),
            OffsetBuffer::from_lengths([1, 1, 1]),
            entries,
            None,
            false,
        )?;

        let struct_children =
            ArrowFields::from(vec![ArrowField::new("payload", DataType::Binary, true)]);
        let nested = StructArray::new(
            struct_children.clone(),
            vec![Arc::new(BinaryArray::from(vec![
                &b"aa"[..],
                &b"bb"[..],
                &b"cc"[..],
            ]))],
            None,
        );

        let new_schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("m", DataType::Map(entries_field, false), true),
            ArrowField::new("s", DataType::Struct(struct_children), true),
        ]));
        let new_batch = RecordBatch::try_new(
            new_schema.clone(),
            vec![Arc::new(maps.clone()), Arc::new(nested.clone())],
        )?;
        dataset
            .add_columns(
                NewColumnTransform::Reader(Box::new(RecordBatchIterator::new(
                    [Ok(new_batch)],
                    new_schema,
                ))),
                None,
                Some(1),
            )
            .await?;

        dataset.validate().await?;
        let data = dataset.scan().try_into_batch().await?;
        assert_eq!(
            data.column_by_name("id").unwrap().as_ref(),
            &Int32Array::from(vec![0, 2, 4])
        );
        assert_eq!(data.column_by_name("m").unwrap().as_ref(), &maps);
        assert_eq!(data.column_by_name("s").unwrap().as_ref(), &nested);
        Ok(())
    }

    /// View types take the same null / empty blanks as their non-view counterparts, and
    /// nothing else in the suite drives one through a writer.
    #[tokio::test]
    async fn test_add_columns_view_type_blanks_round_trip() -> Result<()> {
        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "id",
            DataType::Int32,
            false,
        )]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from_iter_values(0..6))],
        )?;
        let test_dir = TempStrDir::default();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch)], schema),
            &test_dir,
            Some(WriteParams {
                data_storage_version: Some(LanceFileVersion::V2_1),
                ..Default::default()
            }),
        )
        .await?;
        dataset.delete("id % 2 = 1").await?;

        let strings = arrow_array::StringViewArray::from(vec!["alpha", "beta", "gamma"]);
        let bytes = arrow_array::BinaryViewArray::from(vec![&b"aa"[..], &b"bb"[..], &b"cc"[..]]);
        let new_schema = Arc::new(ArrowSchema::new(vec![
            // Nullable takes a null blank, non-nullable an empty one.
            ArrowField::new("sv", DataType::Utf8View, true),
            ArrowField::new("bv", DataType::BinaryView, false),
        ]));
        let new_batch = RecordBatch::try_new(
            new_schema.clone(),
            vec![Arc::new(strings.clone()), Arc::new(bytes.clone())],
        )?;
        dataset
            .add_columns(
                NewColumnTransform::Reader(Box::new(RecordBatchIterator::new(
                    [Ok(new_batch)],
                    new_schema,
                ))),
                None,
                Some(1),
            )
            .await?;

        dataset.validate().await?;
        let data = dataset.scan().try_into_batch().await?;
        // Lance narrows view types to their non-view counterparts on write, so compare
        // values rather than array types.
        assert_eq!(
            data.column_by_name("sv").unwrap().as_ref(),
            &StringArray::from(vec!["alpha", "beta", "gamma"])
        );
        assert_eq!(
            data.column_by_name("bv").unwrap().as_ref(),
            &BinaryArray::from(vec![&b"aa"[..], &b"bb"[..], &b"cc"[..]])
        );
        Ok(())
    }

    /// The payload-amplification case that motivated the whole change, for the one shape
    /// that cannot take a null blank. A non-nullable blob v2 column gets the empty inline
    /// descriptor, so its blanks add no sidecar bytes; copying row zero would have written
    /// one packed sidecar copy per deleted row.
    #[tokio::test]
    async fn test_non_nullable_blob_blanks_add_no_sidecar_bytes() -> Result<()> {
        const PAYLOAD: usize = 128 * 1024;
        const LIVE_ROWS: usize = 5;

        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "id",
            DataType::Int32,
            false,
        )]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from_iter_values(
                0..2 * LIVE_ROWS as i32,
            ))],
        )?;
        let test_dir = TempStrDir::default();
        let test_uri = test_dir.as_str();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch)], schema),
            test_uri,
            Some(WriteParams {
                data_storage_version: Some(LanceFileVersion::V2_2),
                ..Default::default()
            }),
        )
        .await?;
        // Half the rows are deleted, so half the physical rows need blanks.
        dataset.delete("id % 2 = 1").await?;

        let output_schema = Arc::new(ArrowSchema::new(vec![crate::blob_field("blob", false)]));
        let mapper_schema = output_schema.clone();
        let mapper = move |batch: &RecordBatch| {
            let mut builder = crate::BlobArrayBuilder::new(batch.num_rows());
            for _ in 0..batch.num_rows() {
                builder.push_bytes(vec![7u8; PAYLOAD])?;
            }
            Ok(RecordBatch::try_new(
                mapper_schema.clone(),
                vec![builder.finish()?],
            )?)
        };
        dataset
            .add_columns(
                NewColumnTransform::BatchUDF(BatchUDF {
                    mapper: Box::new(mapper),
                    output_schema,
                    result_checkpoint: None,
                }),
                None,
                Some(1),
            )
            .await?;
        dataset.validate().await?;

        // Blob payload objects live under `_blobs/`, data files under `data/`; count both.
        // `file_paths_in` yields names relative to the directory it was given.
        let mut total_bytes = 0u64;
        for subdir in ["data", "_blobs"] {
            let dir = StdPath::new(test_uri).join(subdir);
            for name in file_paths_in(&dir) {
                total_bytes += std::fs::metadata(dir.join(&name))
                    .unwrap_or_else(|error| panic!("missing file {subdir}/{name}: {error}"))
                    .len();
            }
        }
        assert!(
            !data_file_paths_in(test_uri).is_empty(),
            "no data files were written"
        );
        let live_payload = (LIVE_ROWS * PAYLOAD) as u64;
        // Bound both sides: the upper bound is the point of the test, and the lower bound
        // keeps it from passing on a listing that never found the sidecar at all.
        assert!(
            total_bytes >= live_payload,
            "the live blobs are missing: only {total_bytes} bytes on disk"
        );
        // Copying row zero into each blank would have doubled this.
        assert!(
            total_bytes < live_payload * 3 / 2,
            "blanks amplified the blob payload: {total_bytes} bytes on disk for \
             {live_payload} bytes of live blobs"
        );
        Ok(())
    }

    /// The trailing counterpart of [`test_add_columns_chunks_nested_and_variable_width_blanks`].
    ///
    /// A deleted run at the end of a fragment is no longer absorbed wholesale into the
    /// last output batch; it is capped at the updater's batch size and paid off by the
    /// zero-row batches the reader emits for the fully deleted ranges that follow. That
    /// hand-off is only exercised through the real reader, so it needs its own test.
    #[tokio::test]
    async fn test_add_columns_chunks_trailing_deleted_run() -> Result<()> {
        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "i",
            DataType::Int32,
            false,
        )]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from_iter_values(0..25))],
        )?;
        let test_dir = TempStrDir::default();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch)], schema),
            &test_dir,
            Some(WriteParams {
                max_rows_per_file: 30,
                data_storage_version: Some(LanceFileVersion::V2_1),
                ..Default::default()
            }),
        )
        .await?;
        // Physical rows 5..25 are deleted, so four of the five read batches have no
        // live row at all.
        dataset.delete("i >= 5").await?;

        let payload = BinaryArray::from(vec![
            &b"a"[..],
            &b"bb"[..],
            &b"ccc"[..],
            &b"dddd"[..],
            &b"eeeee"[..],
        ]);
        let new_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "payload",
            DataType::Binary,
            false,
        )]));
        let new_batch = RecordBatch::try_new(new_schema.clone(), vec![Arc::new(payload.clone())])?;
        dataset
            .add_columns(
                NewColumnTransform::Reader(Box::new(RecordBatchIterator::new(
                    [Ok(new_batch)],
                    new_schema,
                ))),
                None,
                Some(5),
            )
            .await?;

        // validate() is what checks that the new data file has as many physical rows
        // as the fragment claims, which is the whole point of restoring blanks.
        dataset.validate().await?;
        let data = dataset.scan().try_into_batch().await?;
        assert_eq!(
            data.column_by_name("i").unwrap().as_ref(),
            &Int32Array::from_iter_values(0..5)
        );
        assert_eq!(data.column_by_name("payload").unwrap().as_ref(), &payload);
        Ok(())
    }

    /// Legacy (v1) is excluded from the cheap-blank optimization, so its blanks still
    /// copy row zero. Legacy files are a frozen compatibility surface, so pin the round
    /// trip anyway: write, delete, add columns, read the live rows back — the blanks sit
    /// at deleted positions and must not disturb the live values.
    #[tokio::test]
    async fn test_add_columns_legacy_blanks_round_trip() -> Result<()> {
        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "i",
            DataType::Int32,
            false,
        )]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from_iter_values(0..50))],
        )?;
        let test_dir = TempStrDir::default();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch)], schema),
            &test_dir,
            Some(WriteParams {
                max_rows_per_file: 100,
                max_rows_per_group: 10,
                data_storage_version: Some(LanceFileVersion::Legacy),
                ..Default::default()
            }),
        )
        .await?;
        // Interior deletions only: a legacy fragment cannot defer blanks, so every
        // row group has to keep at least one live row.
        dataset.delete("i % 10 = 3 OR i % 10 = 7").await?;

        let live = (0..50)
            .filter(|i| i % 10 != 3 && i % 10 != 7)
            .collect::<Vec<i32>>();
        // Every type `validate_nulls` whitelists for V1 that actually reaches the
        // null-blank path: Utf8, LargeUtf8, Binary and List. `b` is the same Binary type
        // on the empty-value path, which nullability rather than type selects. The
        // whitelist also names FixedSizeBinary and FixedSizeList, but both are fixed
        // width, so they plan as `Take` and never produce a null blank.
        let strings = StringArray::from_iter_values(live.iter().map(|i| format!("s{i}")));
        let large_strings =
            LargeStringArray::from_iter_values(live.iter().map(|i| format!("l{i}")));
        let nullable_binary = BinaryArray::from_iter_values(live.iter().map(|i| i.to_le_bytes()));
        let non_nullable = BinaryArray::from_iter_values(live.iter().map(|i| i.to_be_bytes()));
        // The child has to be nullable: a legacy file cannot round-trip a non-nullable
        // list child, independently of blanks. Adding `List(non-null Int32)` to a Legacy
        // dataset with no deletions at all fails the same way, in the v1 reader's schema
        // check, so that is a pre-existing legacy limitation and not this test's subject.
        let list_child = Arc::new(ArrowField::new("item", DataType::Int32, true));
        let lists = ListArray::try_new(
            list_child.clone(),
            OffsetBuffer::from_lengths(std::iter::repeat_n(2, live.len())),
            Arc::new(Int32Array::from_iter_values(0..2 * live.len() as i32)),
            None,
        )?;
        let new_schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("s", DataType::Utf8, true),
            ArrowField::new("ls", DataType::LargeUtf8, true),
            ArrowField::new("nb", DataType::Binary, true),
            ArrowField::new("b", DataType::Binary, false),
            ArrowField::new("l", DataType::List(list_child), true),
        ]));
        let new_batch = RecordBatch::try_new(
            new_schema.clone(),
            vec![
                Arc::new(strings.clone()),
                Arc::new(large_strings.clone()),
                Arc::new(nullable_binary.clone()),
                Arc::new(non_nullable.clone()),
                Arc::new(lists.clone()),
            ],
        )?;
        dataset
            .add_columns(
                NewColumnTransform::Reader(Box::new(RecordBatchIterator::new(
                    [Ok(new_batch)],
                    new_schema,
                ))),
                None,
                None,
            )
            .await?;

        dataset.validate().await?;
        let data = dataset.scan().try_into_batch().await?;
        assert_eq!(
            data.column_by_name("i").unwrap().as_ref(),
            &Int32Array::from(live)
        );
        assert_eq!(data.column_by_name("s").unwrap().as_ref(), &strings);
        assert_eq!(data.column_by_name("ls").unwrap().as_ref(), &large_strings);
        assert_eq!(
            data.column_by_name("nb").unwrap().as_ref(),
            &nullable_binary
        );
        assert_eq!(data.column_by_name("b").unwrap().as_ref(), &non_nullable);
        assert_eq!(data.column_by_name("l").unwrap().as_ref(), &lists);
        Ok(())
    }

    /// A blob column is written through a description column plus sidecar storage, and
    /// its blank is a null descriptor rather than a copy of row zero. Pin that a fragment
    /// with deleted rows still produces readable blobs, across all three size classes
    /// (inline, packed, dedicated).
    ///
    /// The non-nullable case cannot take a null blank: nulling both children would make
    /// the preprocessor emit a null descriptor, which the column cannot hold. It gets the
    /// empty inline descriptor instead -- `data` present and zero length, `uri` absent --
    /// which costs no sidecar bytes either. `test_non_nullable_blob_blanks_add_no_sidecar_bytes`
    /// is what pins that cost; this test pins the round trip.
    #[rstest]
    #[case::nullable(true)]
    #[case::non_nullable(false)]
    #[tokio::test]
    async fn test_add_columns_blob_blanks_round_trip(#[case] nullable: bool) -> Result<()> {
        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "id",
            DataType::Int32,
            false,
        )]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from_iter_values(0..6))],
        )?;
        let test_dir = TempStrDir::default();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch)], schema),
            &test_dir,
            Some(WriteParams {
                data_storage_version: Some(LanceFileVersion::V2_2),
                ..Default::default()
            }),
        )
        .await?;
        // Alternating deletions with a batch size of one means every other read batch
        // has no live row, so each blank has to come from the retained source.
        dataset.delete("id % 2 = 1").await?;

        const SIZES: [usize; 3] = [8, 128 * 1024, 5 * 1024 * 1024];
        let output_schema = Arc::new(ArrowSchema::new(vec![crate::blob_field("blob", nullable)]));
        let mapper_schema = output_schema.clone();
        let next_row = Arc::new(Mutex::new(0usize));
        let mapper = move |batch: &RecordBatch| {
            let mut builder = crate::BlobArrayBuilder::new(batch.num_rows());
            let mut next_row = next_row.lock().unwrap();
            for _ in 0..batch.num_rows() {
                builder.push_bytes(vec![7u8; SIZES[*next_row % SIZES.len()]])?;
                *next_row += 1;
            }
            Ok(RecordBatch::try_new(
                mapper_schema.clone(),
                vec![builder.finish()?],
            )?)
        };
        dataset
            .add_columns(
                NewColumnTransform::BatchUDF(BatchUDF {
                    mapper: Box::new(mapper),
                    output_schema,
                    result_checkpoint: None,
                }),
                None,
                Some(1),
            )
            .await?;

        dataset.validate().await?;
        let data = dataset.scan().with_row_id().try_into_batch().await?;
        assert_eq!(
            data.column_by_name("id").unwrap().as_ref(),
            &Int32Array::from(vec![0, 2, 4])
        );
        let row_ids = data
            .column_by_name(lance_core::ROW_ID)
            .unwrap()
            .as_primitive::<arrow_array::types::UInt64Type>()
            .values()
            .to_vec();

        let blobs = Arc::new(dataset).take_blobs(&row_ids, "blob").await?;
        let mut sizes = Vec::with_capacity(blobs.len());
        for blob in &blobs {
            let blob = blob.as_ref().expect("live rows must have a blob");
            assert_eq!(blob.read().await?.len() as u64, blob.size());
            sizes.push(blob.size() as usize);
        }
        assert_eq!(sizes, SIZES.to_vec());
        Ok(())
    }

    async fn add_columns_blob_dataset() -> Result<Dataset> {
        let mut blobs = crate::BlobArrayBuilder::new(3);
        blobs.push_bytes(b"abc")?;
        blobs.push_null()?;
        blobs.push_empty()?;
        let blobs = blobs.finish()?;
        let meta = StructArray::from(vec![(
            Arc::new(crate::blob_field("video", true)),
            blobs.clone(),
        )]);
        let schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int32, false),
            crate::blob_field("blob", true),
            ArrowField::new("meta", meta.data_type().clone(), false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![0, 1, 2])),
                blobs,
                Arc::new(meta),
            ],
        )?;
        let dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch)], schema),
            "memory://",
            Some(WriteParams {
                data_storage_version: Some(LanceFileVersion::V2_2),
                max_rows_per_file: 2,
                max_rows_per_group: 2,
                ..Default::default()
            }),
        )
        .await?;
        assert_eq!(dataset.get_fragments().len(), 2);
        Ok(dataset)
    }

    #[rstest]
    #[case::selected_columns(Some(vec!["blob", "meta.video", "_rowid", "_rowaddr"]))]
    #[case::all_columns(None)]
    #[tokio::test]
    async fn test_add_columns_udf_reads_blob_v2_descriptors(
        #[case] read_columns: Option<Vec<&str>>,
    ) -> Result<()> {
        let mut dataset = add_columns_blob_dataset().await?;
        let selected = read_columns.is_some();
        let output_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "missing",
            DataType::Boolean,
            false,
        )]));
        let mapper_schema = output_schema.clone();
        let mapper = move |batch: &RecordBatch| {
            assert_eq!(batch.column_by_name("id").is_some(), !selected);
            for name in ["_rowid", "_rowaddr"] {
                assert_eq!(batch.column_by_name(name).is_some(), selected);
            }
            let blob = &batch["blob"];
            let video = &batch["meta"].as_struct()["video"];
            assert_eq!(blob.data_type(), &*BLOB_V2_DESC_TYPE);
            assert_eq!(video.data_type(), &*BLOB_V2_DESC_TYPE);
            assert_eq!(blob.nulls(), video.nulls());
            assert_eq!(&blob.as_struct()["size"], &video.as_struct()["size"]);
            Ok(RecordBatch::try_new(
                mapper_schema.clone(),
                vec![Arc::new(arrow::compute::is_null(blob)?)],
            )?)
        };
        dataset
            .add_columns(
                NewColumnTransform::BatchUDF(BatchUDF {
                    mapper: Box::new(mapper),
                    output_schema,
                    result_checkpoint: None,
                }),
                read_columns.map(|columns| columns.into_iter().map(str::to_owned).collect()),
                None,
            )
            .await?;
        let result = dataset.scan().try_into_batch().await?;
        assert_eq!(
            result["missing"].as_boolean(),
            &arrow_array::BooleanArray::from(vec![false, true, false])
        );
        Ok(())
    }

    #[tokio::test]
    async fn test_add_columns_sql_reads_blob_v2_descriptors() -> Result<()> {
        let mut dataset = add_columns_blob_dataset().await?;
        dataset
            .add_columns(
                NewColumnTransform::SqlExpressions(vec![
                    ("bytes".into(), "meta.video.size".into()),
                    ("descriptor".into(), "blob".into()),
                ]),
                None,
                None,
            )
            .await?;
        dataset.validate().await?;
        let copy = dataset.schema().field("descriptor").unwrap();
        assert!(!copy.is_blob());
        assert_eq!(copy.data_type(), *BLOB_V2_DESC_TYPE);
        let result = dataset.scan().try_into_batch().await?;
        assert_eq!(&result["descriptor"], &result["blob"]);
        assert_eq!(
            result["bytes"].as_ref(),
            &arrow_array::UInt64Array::from(vec![Some(3), None, Some(0)])
        );
        Ok(())
    }

    async fn mixed_blob_dataset(nested: bool) -> Result<Dataset> {
        let legacy = |name: &str| {
            ArrowField::new(name, DataType::LargeBinary, true)
                .with_metadata(HashMap::from([(BLOB_META_KEY.into(), "true".into())]))
        };
        let old = arrow_array::LargeBinaryArray::from(vec![b"first".as_slice(), b"second"]);
        let modern: ArrayRef = Arc::new(arrow_array::LargeBinaryArray::from(vec![
            b"abc".as_slice(),
            b"longer",
        ]));
        let (field, modern) = if nested {
            let meta = StructArray::from(vec![(Arc::new(legacy("modern")), modern)]);
            (
                ArrowField::new("meta", meta.data_type().clone(), false),
                Arc::new(meta) as ArrayRef,
            )
        } else {
            (legacy("modern"), modern)
        };
        let schema = Arc::new(ArrowSchema::new(vec![legacy("old"), field]));
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(old), modern])?;
        let dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], schema),
            "memory://",
            Some(WriteParams {
                data_storage_version: Some(LanceFileVersion::V2_1),
                max_rows_per_file: 1,
                max_rows_per_group: 1,
                ..Default::default()
            }),
        )
        .await?;

        // Only the rewritten column is promoted to Blob v2 in the manifest.
        let modern = batch.project(&[1])?;
        let schema = dataset
            .schema()
            .project(&[if nested { "meta" } else { "modern" }])?;
        let mut replacements = Vec::new();
        for (i, fragment) in dataset.get_fragments().iter().enumerate() {
            replacements.push(
                fragment
                    .write_column_with_version(
                        futures::stream::iter([Ok(modern.slice(i, 1))]),
                        &schema,
                        ConcreteFileVersion::V2_2,
                    )
                    .await?,
            );
        }
        assert_eq!(replacements.len(), 2);
        let transaction = Transaction::new(
            dataset.version().version,
            Operation::DataReplacement {
                replacements,
                data_change: true,
            },
            None,
        );
        let dataset = crate::dataset::CommitBuilder::new(Arc::new(dataset))
            .execute(transaction)
            .await?;
        let old = dataset.schema().field("old").unwrap();
        assert!(old.is_blob() && !old.is_blob_v2());
        let path = if nested { "meta.modern" } else { "modern" };
        assert!(dataset.schema().field(path).unwrap().is_blob_v2());
        Ok(dataset)
    }

    fn assert_mixed_blob_values(result: &RecordBatch) {
        assert_eq!(
            result["old_copy"].as_ref(),
            &arrow_array::LargeBinaryArray::from(vec![b"first".as_slice(), b"second"])
        );
        assert_eq!(
            result["bytes"].as_ref(),
            &arrow_array::UInt64Array::from(vec![3, 6])
        );
    }

    #[rstest]
    #[case::top_level(false)]
    #[case::nested(true)]
    #[tokio::test]
    async fn test_add_columns_sql_mixed_blob_inputs(#[case] nested: bool) -> Result<()> {
        let mut dataset = mixed_blob_dataset(nested).await?;
        let path = if nested { "meta.modern" } else { "modern" };
        dataset
            .add_columns(
                NewColumnTransform::SqlExpressions(vec![
                    ("old_copy".into(), "old".into()),
                    ("bytes".into(), format!("{path}.size")),
                    ("descriptor".into(), path.into()),
                ]),
                None,
                None,
            )
            .await?;
        dataset.validate().await?;
        let result = dataset.scan().try_into_batch().await?;
        assert_eq!(result["descriptor"].data_type(), &*BLOB_V2_DESC_TYPE);
        let modern = if nested {
            &result["meta"].as_struct()["modern"]
        } else {
            &result["modern"]
        };
        assert_eq!(&result["descriptor"], modern);
        assert_mixed_blob_values(&result);
        Ok(())
    }

    #[rstest]
    #[case::all_columns(false)]
    #[case::selected_columns(true)]
    #[tokio::test]
    async fn test_add_columns_udf_mixed_blob_inputs(
        #[case] selected: bool,
        #[values(false, true)] nested: bool,
    ) -> Result<()> {
        let mut dataset = mixed_blob_dataset(nested).await?;
        let path = if nested { "meta.modern" } else { "modern" };
        let read_columns = selected.then(|| vec!["old".into(), path.into()]);
        let output_schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("old_copy", DataType::LargeBinary, true),
            ArrowField::new("bytes", DataType::UInt64, true),
        ]));
        let mapper_schema = output_schema.clone();
        let mapper = move |batch: &RecordBatch| {
            assert_eq!(batch["old"].data_type(), &DataType::LargeBinary);
            let modern = if nested {
                &batch["meta"].as_struct()["modern"]
            } else {
                &batch["modern"]
            };
            assert_eq!(modern.data_type(), &*BLOB_V2_DESC_TYPE);
            Ok(RecordBatch::try_new(
                mapper_schema.clone(),
                vec![batch["old"].clone(), modern.as_struct()["size"].clone()],
            )?)
        };
        dataset
            .add_columns(
                NewColumnTransform::BatchUDF(BatchUDF {
                    mapper: Box::new(mapper),
                    output_schema,
                    result_checkpoint: None,
                }),
                read_columns,
                None,
            )
            .await?;
        let result = dataset.scan().try_into_batch().await?;
        assert_mixed_blob_values(&result);
        Ok(())
    }

    #[rstest]
    #[case::selected_columns(Some(vec!["doc".to_string(), "s".to_string()]))]
    #[case::all_columns(None)]
    #[tokio::test]
    async fn test_add_columns_udf_reads_json_as_text(
        #[case] read_columns: Option<Vec<String>>,
    ) -> Result<()> {
        let json_field = |name: &str| {
            ArrowField::new(name, DataType::Utf8, true).with_metadata(HashMap::from([(
                ARROW_EXT_NAME_KEY.to_string(),
                lance_arrow::json::ARROW_JSON_EXT_NAME.to_string(),
            )]))
        };
        let docs: ArrayRef = Arc::new(StringArray::from(vec![
            Some(r#"{"a":1}"#),
            None,
            Some(r#"[2]"#),
        ]));
        let nested = StructArray::from(vec![(Arc::new(json_field("j")), docs.clone())]);
        let schema = Arc::new(ArrowSchema::new(vec![
            json_field("doc"),
            ArrowField::new("s", nested.data_type().clone(), false),
        ]));
        let batch = RecordBatch::try_new(schema.clone(), vec![docs.clone(), Arc::new(nested)])?;
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch)], schema),
            "memory://",
            None,
        )
        .await?;

        let inputs = Arc::new(Mutex::new(Vec::new()));
        let seen = inputs.clone();
        let output_schema = Arc::new(ArrowSchema::new(vec![json_field("copy")]));
        let mapper_schema = output_schema.clone();
        let mapper = move |batch: &RecordBatch| {
            seen.lock().unwrap().push(batch.clone());
            Ok(RecordBatch::try_new(
                mapper_schema.clone(),
                vec![batch["doc"].clone()],
            )?)
        };
        let result = dataset
            .add_columns(
                NewColumnTransform::BatchUDF(BatchUDF {
                    mapper: Box::new(mapper),
                    output_schema,
                    result_checkpoint: None,
                }),
                read_columns,
                None,
            )
            .await;

        let inputs = std::mem::take(&mut *inputs.lock().unwrap());
        assert_eq!(inputs.len(), 1);
        assert_eq!(&inputs[0]["doc"], &docs);
        assert_eq!(&inputs[0]["s"].as_struct()["j"], &docs);
        let input_schema = inputs[0].schema();
        assert!(lance_arrow::json::is_arrow_json_field(
            input_schema.field_with_name("doc")?
        ));

        result?;
        let data = dataset.scan().try_into_batch().await?;
        assert_eq!(&data["copy"], &docs);
        Ok(())
    }

    /// A legacy blob column added to a 2.2 table is stored as Blob v2, as
    /// `Dataset::write` does, so its promotion on commit never meets legacy
    /// pages in a 2.2 file.
    #[tokio::test]
    async fn test_add_columns_promotes_legacy_blob_input_at_v2_2() -> Result<()> {
        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "id",
            DataType::Int32,
            false,
        )]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from_iter_values(0..3))],
        )?;
        let test_dir = TempStrDir::default();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch)], schema),
            &test_dir,
            Some(WriteParams {
                data_storage_version: Some(LanceFileVersion::V2_2),
                ..Default::default()
            }),
        )
        .await?;

        let output_schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("blob", DataType::LargeBinary, true).with_metadata(HashMap::from([(
                lance_arrow::BLOB_META_KEY.to_string(),
                "true".to_string(),
            )])),
        ]));
        let mapper_schema = output_schema.clone();
        let mapper = move |batch: &RecordBatch| {
            let ids = batch["id"].as_primitive::<arrow_array::types::Int32Type>();
            let blobs = arrow_array::LargeBinaryArray::from_iter_values(
                ids.values()
                    .iter()
                    .map(|id| vec![*id as u8; *id as usize + 1]),
            );
            Ok(RecordBatch::try_new(
                mapper_schema.clone(),
                vec![Arc::new(blobs)],
            )?)
        };
        dataset
            .add_columns(
                NewColumnTransform::BatchUDF(BatchUDF {
                    mapper: Box::new(mapper),
                    output_schema,
                    result_checkpoint: None,
                }),
                None,
                None,
            )
            .await?;

        assert!(dataset.schema().field("blob").unwrap().is_blob_v2());
        let fragment = dataset.get_fragments().into_iter().next().unwrap();
        let data_file = fragment.metadata().files.last().unwrap().clone();
        let file_schema = crate::utils::test::data_file_schema(&dataset, &data_file.path).await;
        // The footer keeps the writer's view: a Blob v2 descriptor struct, where
        // the legacy layout keeps the large_binary input type.
        assert!(
            matches!(
                file_schema.field("blob").unwrap().data_type(),
                DataType::Struct(_)
            ),
            "{file_schema:?}"
        );

        let blobs = Arc::new(dataset)
            .take_blobs_by_indices(&[0, 1, 2], "blob")
            .await?;
        for (id, blob) in blobs.iter().enumerate() {
            assert_eq!(
                blob.as_ref().unwrap().read().await?.as_ref(),
                vec![id as u8; id + 1].as_slice()
            );
        }
        Ok(())
    }

    /// A legacy fragment whose trailing row group is entirely deleted cannot defer its
    /// blanks: that batch reaches `add_blanks` with no live row to copy, so the update
    /// is refused rather than writing a data file short of the deleted rows. Deferring
    /// is what a v2 fragment does instead, which
    /// `test_add_columns_with_fully_deleted_batch`'s trailing case covers.
    #[tokio::test]
    async fn test_add_columns_legacy_trailing_deleted_batch_errors() -> Result<()> {
        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "i",
            DataType::Int32,
            false,
        )]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from_iter_values(0..105))],
        )?;
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema.clone());

        let test_dir = TempStrDir::default();
        let test_uri = &test_dir;
        let mut dataset = Dataset::write(
            reader,
            test_uri,
            Some(WriteParams {
                max_rows_per_file: 200,
                max_rows_per_group: 50,
                data_storage_version: Some(LanceFileVersion::Legacy),
                ..Default::default()
            }),
        )
        .await?;

        // The last row group is [100, 105); deleting all of it leaves a trailing read
        // batch with no live rows, which legacy files cannot defer past.
        dataset.delete("i >= 100").await?;

        let new_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "j",
            DataType::Int32,
            true,
        )]));
        let new_batch = RecordBatch::try_new(
            new_schema.clone(),
            vec![Arc::new(Int32Array::from_iter_values(0..100))],
        )?;
        let reader = RecordBatchIterator::new(vec![Ok(new_batch)], new_schema.clone());

        let err = dataset
            .add_columns(NewColumnTransform::Reader(Box::new(reader)), None, None)
            .await
            .unwrap_err();

        assert!(
            matches!(err, Error::NotSupported { .. }),
            "expected NotSupported, got {err:?}"
        );
        // Match add_blanks' own wording, not the shared "run compaction" tail: the
        // stream-ended error in Updater::next carries that tail too, and this case
        // fails before the stream ever runs out.
        assert!(
            err.to_string().contains("missing too many rows in merge"),
            "expected the add_blanks rejection, got: {err}"
        );

        Ok(())
    }

    #[tokio::test]
    async fn test_add_columns_stream_batches_preserve_deleted_row_alignment() -> Result<()> {
        let source_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "i",
            DataType::Int32,
            false,
        )]));
        let source_batch = RecordBatch::try_new(
            source_schema.clone(),
            vec![Arc::new(Int32Array::from_iter_values(0..12))],
        )?;
        let mut dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(source_batch)], source_schema),
            "memory://stream-batch-deletion-alignment",
            Some(WriteParams {
                max_rows_per_file: 6,
                data_storage_version: Some(LanceFileVersion::V2_2),
                ..Default::default()
            }),
        )
        .await?;

        // This leaves a fully deleted read batch [4..6), as well as deleted
        // rows at the boundary of the neighboring read batches.
        dataset.delete("i >= 2 AND i < 10").await?;

        let output_schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("binary", DataType::Binary, true),
            ArrowField::new("string", DataType::Utf8, true),
            ArrowField::new("fixed", DataType::Int32, true),
        ]));
        let output_batch = RecordBatch::try_new(
            output_schema.clone(),
            vec![
                Arc::new(BinaryArray::from(vec![
                    Some(b"b0".as_ref()),
                    Some(b"b1".as_ref()),
                    Some(b"b10".as_ref()),
                    Some(b"b11".as_ref()),
                ])),
                Arc::new(StringArray::from(vec![
                    Some("s0"),
                    None,
                    Some("s10"),
                    Some("s11"),
                ])),
                Arc::new(Int32Array::from(
                    [0, 1, 10, 11]
                        .into_iter()
                        .map(|value| Some(value * 10))
                        .collect::<Vec<_>>(),
                )),
            ],
        )?;

        let reader = RecordBatchIterator::new(
            vec![
                Ok(output_batch.slice(0, 1)),
                Ok(output_batch.slice(1, 0)),
                Ok(output_batch.slice(1, 2)),
                Ok(output_batch.slice(3, 1)),
            ],
            output_schema.clone(),
        );
        dataset
            .add_columns(NewColumnTransform::Reader(Box::new(reader)), None, Some(4))
            .await?;

        let data = dataset.scan().try_into_batch().await?;
        assert_eq!(data.num_rows(), 4);
        let expected_binary = BinaryArray::from(vec![
            Some(b"b0".as_ref()),
            Some(b"b1".as_ref()),
            Some(b"b10".as_ref()),
            Some(b"b11".as_ref()),
        ]);
        let expected_string = StringArray::from(vec![Some("s0"), None, Some("s10"), Some("s11")]);
        let expected_fixed = Int32Array::from(vec![Some(0), Some(10), Some(100), Some(110)]);
        assert_eq!(
            data.column_by_name("binary").unwrap().as_ref(),
            &expected_binary
        );
        assert_eq!(
            data.column_by_name("string").unwrap().as_ref(),
            &expected_string
        );
        assert_eq!(
            data.column_by_name("fixed").unwrap().as_ref(),
            &expected_fixed
        );
        Ok(())
    }

    #[rstest]
    #[case::reader(false)]
    #[case::stream(true)]
    #[tokio::test]
    async fn test_add_columns_accepts_trailing_empty_batches(
        #[case] use_stream: bool,
    ) -> Result<()> {
        let source = record_batch!(("id", Int32, [1, 2, 3, 4]))?;
        let test_dir = TempStrDir::default();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(source.clone())], source.schema()),
            &test_dir,
            Some(WriteParams {
                max_rows_per_file: 2,
                ..Default::default()
            }),
        )
        .await?;
        let values = record_batch!(("value", Int32, [10, 20, 30, 40]))?;
        let empty = RecordBatch::new_empty(values.schema());
        let reader: Box<dyn RecordBatchReader + Send> = Box::new(RecordBatchIterator::new(
            [
                Ok(empty.clone()),
                Ok(values.clone()),
                Ok(empty.clone()),
                Ok(empty),
            ],
            values.schema(),
        ));
        let transform = if use_stream {
            NewColumnTransform::Stream(reader.into_stream())
        } else {
            NewColumnTransform::Reader(reader)
        };
        dataset.add_columns(transform, None, None).await?;
        let actual = dataset.scan().try_into_batch().await?;
        assert_eq!(actual.column_by_name("id").unwrap(), source.column(0));
        assert_eq!(actual.column_by_name("value").unwrap(), values.column(0));
        Ok(())
    }

    #[rstest]
    #[case::reader(false)]
    #[case::stream(true)]
    #[tokio::test]
    async fn test_add_columns_rejects_rows_or_errors_after_empty_batches(
        #[case] use_stream: bool,
    ) -> Result<()> {
        let source = record_batch!(("id", Int32, [1, 2, 3, 4]))?;
        let values = record_batch!(("value", Int32, [10, 20, 30, 40]))?;
        for (tail, expected_error) in [
            (
                Ok(values.slice(0, 1)),
                "Stream produced more values than expected for dataset",
            ),
            (
                Err(arrow_schema::ArrowError::ComputeError(
                    "backfill read failed".into(),
                )),
                "backfill read failed",
            ),
        ] {
            let test_dir = TempStrDir::default();
            let mut dataset = Dataset::write(
                RecordBatchIterator::new([Ok(source.clone())], source.schema()),
                &test_dir,
                Some(WriteParams {
                    max_rows_per_file: 2,
                    ..Default::default()
                }),
            )
            .await?;
            let version = dataset.version().version;
            let baseline_files = data_file_paths_in(test_dir.as_str());
            let reader: Box<dyn RecordBatchReader + Send> = Box::new(RecordBatchIterator::new(
                [
                    Ok(values.clone()),
                    Ok(RecordBatch::new_empty(values.schema())),
                    tail,
                ],
                values.schema(),
            ));
            let transform = if use_stream {
                NewColumnTransform::Stream(reader.into_stream())
            } else {
                NewColumnTransform::Reader(reader)
            };
            let err = dataset
                .add_columns(transform, None, None)
                .await
                .unwrap_err();
            assert!(
                err.to_string().contains(expected_error),
                "unexpected error: {err}"
            );
            assert_eq!(dataset.version().version, version);
            assert_eq!(data_file_paths_in(test_dir.as_str()), baseline_files);
            assert_eq!(dataset.scan().try_into_batch().await?, source);
        }
        Ok(())
    }

    #[ignore = "requires ~5 GiB RAM; run manually"]
    #[tokio::test]
    async fn test_add_columns_binary_column_over_2gib() -> Result<()> {
        const NUM_ROWS: usize = 1_100;
        const VALUE_SIZE: usize = 2 * 1024 * 1024;
        const STREAM_BATCH_SIZE: usize = 10;

        let source_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "i",
            DataType::Int32,
            false,
        )]));
        let source_batch = RecordBatch::try_new(
            source_schema.clone(),
            vec![Arc::new(Int32Array::from_iter_values(0..NUM_ROWS as i32))],
        )?;
        let mut dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(source_batch)], source_schema),
            "memory://add-columns-over-2gib",
            Some(WriteParams {
                max_rows_per_file: NUM_ROWS + 1,
                data_storage_version: Some(LanceFileVersion::V2_2),
                ..Default::default()
            }),
        )
        .await?;

        let output_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "payload",
            DataType::Binary,
            false,
        )]));
        let mut output_batches = Vec::with_capacity(NUM_ROWS / STREAM_BATCH_SIZE);
        for start in (0..NUM_ROWS).step_by(STREAM_BATCH_SIZE) {
            let end = (start + STREAM_BATCH_SIZE).min(NUM_ROWS);
            let mut builder = BinaryBuilder::with_capacity(end - start, (end - start) * VALUE_SIZE);
            for row in start..end {
                let mut value = vec![0; VALUE_SIZE];
                value[0] = (row % 251) as u8;
                builder.append_value(value);
            }
            output_batches.push(Ok(RecordBatch::try_new(
                output_schema.clone(),
                vec![Arc::new(builder.finish())],
            )?));
        }

        dataset
            .add_columns(
                NewColumnTransform::Reader(Box::new(RecordBatchIterator::new(
                    output_batches,
                    output_schema,
                ))),
                None,
                Some(NUM_ROWS as u32),
            )
            .await?;
        dataset.validate().await?;

        let mut scanner = dataset.scan();
        scanner.batch_size(STREAM_BATCH_SIZE);
        let mut stream = scanner.try_into_stream().await?;
        let mut rows_seen = 0;
        while let Some(batch) = stream.try_next().await? {
            let payload = batch
                .column_by_name("payload")
                .ok_or_else(|| Error::internal("payload column missing from scan"))?
                .as_any()
                .downcast_ref::<BinaryArray>()
                .ok_or_else(|| Error::internal("payload column has unexpected type"))?;
            for row in 0..payload.len() {
                assert_eq!(payload.value(row).len(), VALUE_SIZE);
                assert_eq!(payload.value(row)[0], ((rows_seen + row) % 251) as u8);
            }
            rows_seen += payload.len();
        }
        assert_eq!(rows_seen, NUM_ROWS);
        Ok(())
    }

    #[rstest]
    #[tokio::test]
    async fn test_add_columns_cleans_up_blob_v2_data_on_stream_error(
        #[values(
            ("inline", b"inline".to_vec()),
            ("packed", vec![1u8; 128 * 1024]),
            ("dedicated", vec![2u8; 5 * 1024 * 1024]),
            ("external", b"external".to_vec())
        )]
        blob_case: (&str, Vec<u8>),
    ) -> Result<()> {
        let (blob_kind, payload) = blob_case;
        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "id",
            DataType::Int32,
            false,
        )]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from_iter_values(0..1))],
        )?;
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema.clone());

        let test_dir = TempStrDir::default();
        let test_uri = test_dir.as_str();
        let external_dir = tempfile::tempdir()?;
        let external_path = external_dir.path().join("blob.bin");
        fs::write(&external_path, &payload)?;
        let external_baseline_files = file_paths_in(external_dir.path());
        let external_baseline_payload = fs::read(&external_path)?;

        let mut dataset = Dataset::write(
            reader,
            test_uri,
            Some(WriteParams {
                data_storage_version: Some(LanceFileVersion::V2_2),
                initial_bases: Some(vec![BasePath::new(
                    1,
                    external_dir.path().to_string_lossy().to_string(),
                    Some("external".to_string()),
                    false,
                )]),
                ..Default::default()
            }),
        )
        .await?;
        let baseline_files = data_file_paths_in(test_uri);

        let mut blob_builder = crate::BlobArrayBuilder::new(2);
        if blob_kind == "external" {
            blob_builder.push_uri(external_path.to_string_lossy())?;
        } else {
            blob_builder.push_bytes(payload)?;
        }
        blob_builder.push_bytes(b"extra")?;
        let blob_array = blob_builder.finish()?;
        let blob_schema = Arc::new(ArrowSchema::new(vec![crate::blob_field("blob", true)]));
        let blob_batch = RecordBatch::try_new(blob_schema.clone(), vec![blob_array])?;
        let reader = RecordBatchIterator::new(vec![Ok(blob_batch)], blob_schema);

        let err = dataset
            .add_columns(NewColumnTransform::Reader(Box::new(reader)), None, None)
            .await
            .unwrap_err();
        assert!(
            err.to_string()
                .contains("Stream produced more values than expected for dataset")
        );

        assert_eq!(
            data_file_paths_in(test_uri),
            baseline_files,
            "add_columns should clean up new data files and blob v2 sidecars on failure"
        );
        assert_eq!(
            file_paths_in(external_dir.path()),
            external_baseline_files,
            "cleanup must not delete external files"
        );
        assert_eq!(
            fs::read(&external_path)?,
            external_baseline_payload,
            "cleanup must not modify external files"
        );
        dataset.validate().await?;

        Ok(())
    }

    #[tokio::test]
    async fn test_fragment_add_columns_cleanup_owns_only_staged_files() -> Result<()> {
        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "id",
            DataType::Int32,
            false,
        )]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from_iter_values(0..2))],
        )?;
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);

        let test_dir = TempStrDir::default();
        let test_uri = test_dir.as_str();
        let external_dir = tempfile::tempdir()?;
        let external_path = external_dir.path().join("blob.bin");
        fs::write(&external_path, b"external")?;
        let external_baseline_files = file_paths_in(external_dir.path());
        let external_baseline_payload = fs::read(&external_path)?;

        let dataset = Dataset::write(
            reader,
            test_uri,
            Some(WriteParams {
                max_rows_per_file: 1,
                data_storage_version: Some(LanceFileVersion::V2_2),
                initial_bases: Some(vec![BasePath::new(
                    1,
                    external_dir.path().to_string_lossy().to_string(),
                    Some("external".to_string()),
                    false,
                )]),
                ..Default::default()
            }),
        )
        .await?;
        let fragments = dataset.get_fragments();
        assert_eq!(fragments.len(), 2);
        let baseline_files = data_file_paths_in(test_uri);

        let mut blob_builder = crate::BlobArrayBuilder::new(1);
        blob_builder.push_uri(external_path.to_string_lossy())?;
        let blob_schema = Arc::new(ArrowSchema::new(vec![crate::blob_field("blob", true)]));
        let blob_batch = RecordBatch::try_new(blob_schema.clone(), vec![blob_builder.finish()?])?;
        let blob_reader = RecordBatchIterator::new(vec![Ok(blob_batch)], blob_schema);

        let staged = fragments[0]
            .add_columns_with_cleanup(
                NewColumnTransform::Reader(Box::new(blob_reader)),
                None,
                None,
            )
            .await?;
        assert!(data_file_paths_in(test_uri).len() > baseline_files.len());

        staged.cleanup.cleanup().await;

        assert_eq!(
            data_file_paths_in(test_uri),
            baseline_files,
            "cleanup must remove only the staged fragment data"
        );
        assert_eq!(
            file_paths_in(external_dir.path()),
            external_baseline_files,
            "cleanup must preserve files in external bases"
        );
        assert_eq!(fs::read(external_path)?, external_baseline_payload);

        Ok(())
    }

    #[tokio::test]
    async fn test_cleanup_preserves_checkpointed_fragment_files() -> Result<()> {
        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "id",
            DataType::Int32,
            false,
        )]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from_iter_values(0..2))],
        )?;
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);

        let test_dir = TempStrDir::default();
        let test_uri = test_dir.as_str();
        let mut dataset = Dataset::write(
            reader,
            test_uri,
            Some(WriteParams {
                max_rows_per_file: 1,
                data_storage_version: Some(LanceFileVersion::V2_2),
                ..Default::default()
            }),
        )
        .await?;
        let original_fragments = dataset.get_fragments();
        assert_eq!(original_fragments.len(), 2);

        let data_dir = StdPath::new(test_uri).join("data");
        let cached_file = data_dir.join("checkpointed.lance");
        let cached_blob_dir = data_dir.join("checkpointed");
        fs::write(&cached_file, b"checkpointed data")?;
        fs::create_dir_all(&cached_blob_dir)?;
        fs::write(
            cached_blob_dir.join("00000000000000000000000000000001.blob"),
            b"blob",
        )?;

        let mut checkpointed_fragment = original_fragments[0].metadata().clone();
        checkpointed_fragment.files.push(DataFile::new(
            "checkpointed.lance",
            vec![dataset.manifest.max_field_id() + 1],
            vec![0],
            ConcreteFileVersion::V2_2,
            NonZero::new(17),
            None,
        ));

        #[derive(Default)]
        struct CheckpointedFragmentStore {
            fragment: Mutex<Option<Fragment>>,
        }

        impl UDFCheckpointStore for CheckpointedFragmentStore {
            fn get_batch(&self, _info: &BatchInfo) -> Result<Option<RecordBatch>> {
                Ok(None)
            }

            fn insert_batch(&self, _info: BatchInfo, _batch: RecordBatch) -> Result<()> {
                Ok(())
            }

            fn get_fragment(&self, fragment_id: u32) -> Result<Option<Fragment>> {
                if fragment_id == 0 {
                    Ok(self.fragment.lock().unwrap().clone())
                } else {
                    Ok(None)
                }
            }

            fn insert_fragment(&self, _fragment: Fragment) -> Result<()> {
                Ok(())
            }
        }

        let output_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "checkpointed",
            DataType::Int32,
            true,
        )]));
        checkpointed_fragment.metadata.insert(
            UDF_CHECKPOINT_CONTEXT.to_owned(),
            serde_json::to_string(&(
                checkpoint_context(&original_fragments[0], None, None, &output_schema)?,
                None::<String>,
            ))?,
        );
        let transforms = NewColumnTransform::BatchUDF(BatchUDF {
            mapper: Box::new(|_| Err(Error::invalid_input("injected UDF failure"))),
            output_schema,
            result_checkpoint: Some(Arc::new(CheckpointedFragmentStore {
                fragment: Mutex::new(Some(checkpointed_fragment)),
            })),
        });

        let err = dataset
            .add_columns(transforms, None, None)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("injected UDF failure"));

        assert!(
            cached_file.exists(),
            "cleanup must not delete fragment files restored from a checkpoint"
        );
        assert!(
            cached_blob_dir.exists(),
            "cleanup must not delete blob sidecars restored from a checkpoint"
        );

        Ok(())
    }

    #[tokio::test]
    async fn test_add_columns_cleans_current_blob_v2_writer_on_udf_error() -> Result<()> {
        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "id",
            DataType::Int32,
            false,
        )]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from_iter_values(0..2))],
        )?;
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);

        let test_dir = TempStrDir::default();
        let test_uri = test_dir.as_str();
        let mut dataset = Dataset::write(
            reader,
            test_uri,
            Some(WriteParams {
                data_storage_version: Some(LanceFileVersion::V2_2),
                ..Default::default()
            }),
        )
        .await?;
        let baseline_files = data_file_paths_in(test_uri);

        let call_count = Arc::new(Mutex::new(0usize));
        let mapper_call_count = call_count.clone();
        let output_schema = Arc::new(ArrowSchema::new(vec![crate::blob_field("blob", true)]));
        let mapper = move |batch: &RecordBatch| {
            let mut call_count = mapper_call_count.lock().unwrap();
            *call_count += 1;
            if *call_count == 2 {
                return Err(Error::invalid_input("injected UDF failure"));
            }

            let mut blob_builder = crate::BlobArrayBuilder::new(batch.num_rows());
            for _ in 0..batch.num_rows() {
                blob_builder.push_bytes(vec![7u8; 5 * 1024 * 1024])?;
            }
            Ok(RecordBatch::try_new(
                Arc::new(ArrowSchema::new(vec![crate::blob_field("blob", true)])),
                vec![blob_builder.finish()?],
            )?)
        };
        let transforms = NewColumnTransform::BatchUDF(BatchUDF {
            mapper: Box::new(mapper),
            output_schema,
            result_checkpoint: None,
        });

        let err = dataset
            .add_columns(transforms, None, Some(1))
            .await
            .unwrap_err();
        assert!(err.to_string().contains("injected UDF failure"));
        assert_eq!(
            data_file_paths_in(test_uri),
            baseline_files,
            "add_columns should clean files written by the current unfinished writer"
        );
        let blob_dir = StdPath::new(test_uri).join("_blobs");
        assert!(file_paths_in(&blob_dir).is_empty());
        // Failed uploads use the existing orphan policy. There is no concurrent
        // writer in this test, so explicit unverified cleanup can reclaim them.
        dataset
            .cleanup_with_policy(super::super::cleanup::CleanupPolicy {
                delete_unverified: true,
                ..Default::default()
            })
            .await?;
        assert!(file_paths_in(&blob_dir).is_empty());

        Ok(())
    }

    #[tokio::test]
    async fn test_add_columns_preserves_checkpointed_blob_v2_fragment_on_checkpoint_lookup_error()
    -> Result<()> {
        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "id",
            DataType::Int32,
            false,
        )]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from_iter_values(0..2))],
        )?;
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);

        let test_dir = TempStrDir::default();
        let test_uri = test_dir.as_str();
        let mut dataset = Dataset::write(
            reader,
            test_uri,
            Some(WriteParams {
                max_rows_per_file: 1,
                data_storage_version: Some(LanceFileVersion::V2_2),
                ..Default::default()
            }),
        )
        .await?;

        struct FailingLookupStore {
            inserted: Arc<Mutex<Option<Fragment>>>,
        }

        impl UDFCheckpointStore for FailingLookupStore {
            fn get_batch(&self, _info: &BatchInfo) -> Result<Option<RecordBatch>> {
                Ok(None)
            }

            fn insert_batch(&self, _info: BatchInfo, _batch: RecordBatch) -> Result<()> {
                Ok(())
            }

            fn get_fragment(&self, fragment_id: u32) -> Result<Option<Fragment>> {
                if fragment_id == 1 {
                    Err(Error::invalid_input("injected checkpoint lookup failure"))
                } else {
                    Ok(None)
                }
            }

            fn insert_fragment(&self, fragment: Fragment) -> Result<()> {
                *self.inserted.lock().unwrap() = Some(fragment);
                Ok(())
            }
        }

        let inserted = Arc::new(Mutex::new(None));
        let output_schema = Arc::new(ArrowSchema::new(vec![crate::blob_field("blob", true)]));
        let mapper = move |batch: &RecordBatch| {
            let mut blob_builder = crate::BlobArrayBuilder::new(batch.num_rows());
            for _ in 0..batch.num_rows() {
                blob_builder.push_bytes(vec![7u8; 5 * 1024 * 1024])?;
            }
            Ok(RecordBatch::try_new(
                Arc::new(ArrowSchema::new(vec![crate::blob_field("blob", true)])),
                vec![blob_builder.finish()?],
            )?)
        };
        let transforms = NewColumnTransform::BatchUDF(BatchUDF {
            mapper: Box::new(mapper),
            output_schema,
            result_checkpoint: Some(Arc::new(FailingLookupStore {
                inserted: inserted.clone(),
            })),
        });

        let err = dataset
            .add_columns(transforms, None, None)
            .await
            .unwrap_err();
        assert!(
            err.to_string()
                .contains("injected checkpoint lookup failure")
        );
        let inserted = inserted.lock().unwrap().clone().unwrap();
        let new_file = inserted
            .files
            .iter()
            .find(|file| {
                file.fields
                    .iter()
                    .any(|field| *field > dataset.manifest.max_field_id())
            })
            .expect("checkpoint should record the newly written data file");
        let new_file_path = StdPath::new(test_uri).join("data").join(&new_file.path);
        let new_blob_dir = new_file_path.with_extension("");
        assert!(
            new_file_path.exists(),
            "cleanup must not delete data files after checkpoint takes ownership"
        );
        assert!(
            !file_paths_in(&new_blob_dir).is_empty(),
            "cleanup must not delete blob sidecars after checkpoint takes ownership"
        );

        Ok(())
    }

    #[tokio::test]
    async fn test_add_columns_cleans_finished_blob_v2_writer_on_checkpoint_insert_error()
    -> Result<()> {
        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "id",
            DataType::Int32,
            false,
        )]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from_iter_values(0..1))],
        )?;
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);

        let test_dir = TempStrDir::default();
        let test_uri = test_dir.as_str();
        let mut dataset = Dataset::write(
            reader,
            test_uri,
            Some(WriteParams {
                data_storage_version: Some(LanceFileVersion::V2_2),
                ..Default::default()
            }),
        )
        .await?;
        let baseline_files = data_file_paths_in(test_uri);

        struct FailingInsertStore;

        impl UDFCheckpointStore for FailingInsertStore {
            fn get_batch(&self, _info: &BatchInfo) -> Result<Option<RecordBatch>> {
                Ok(None)
            }

            fn insert_batch(&self, _info: BatchInfo, _batch: RecordBatch) -> Result<()> {
                Ok(())
            }

            fn get_fragment(&self, _fragment_id: u32) -> Result<Option<Fragment>> {
                Ok(None)
            }

            fn insert_fragment(&self, _fragment: Fragment) -> Result<()> {
                Err(Error::invalid_input("injected checkpoint insert failure"))
            }
        }

        let output_schema = Arc::new(ArrowSchema::new(vec![crate::blob_field("blob", true)]));
        let mapper = move |batch: &RecordBatch| {
            let mut blob_builder = crate::BlobArrayBuilder::new(batch.num_rows());
            for _ in 0..batch.num_rows() {
                blob_builder.push_bytes(vec![7u8; 5 * 1024 * 1024])?;
            }
            Ok(RecordBatch::try_new(
                Arc::new(ArrowSchema::new(vec![crate::blob_field("blob", true)])),
                vec![blob_builder.finish()?],
            )?)
        };
        let transforms = NewColumnTransform::BatchUDF(BatchUDF {
            mapper: Box::new(mapper),
            output_schema,
            result_checkpoint: Some(Arc::new(FailingInsertStore)),
        });

        let err = dataset
            .add_columns(transforms, None, None)
            .await
            .unwrap_err();
        assert!(
            err.to_string()
                .contains("injected checkpoint insert failure")
        );
        assert_eq!(
            data_file_paths_in(test_uri),
            baseline_files,
            "add_columns should clean finished writer files when checkpoint insert fails"
        );

        Ok(())
    }

    #[tokio::test]
    async fn test_add_columns_cleans_blob_v2_files_on_declared_schema_merge_error() -> Result<()> {
        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "id",
            DataType::Int32,
            false,
        )]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from_iter_values(0..1))],
        )?;
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);

        let test_dir = TempStrDir::default();
        let test_uri = test_dir.as_str();
        let mut dataset = Dataset::write(
            reader,
            test_uri,
            Some(WriteParams {
                data_storage_version: Some(LanceFileVersion::V2_2),
                ..Default::default()
            }),
        )
        .await?;
        let baseline_files = data_file_paths_in(test_uri);

        let mapper = move |batch: &RecordBatch| {
            let mut blob_builder = crate::BlobArrayBuilder::new(batch.num_rows());
            for _ in 0..batch.num_rows() {
                blob_builder.push_bytes(vec![7u8; 5 * 1024 * 1024])?;
            }
            Ok(RecordBatch::try_new(
                Arc::new(ArrowSchema::new(vec![crate::blob_field("blob", true)])),
                vec![blob_builder.finish()?],
            )?)
        };
        let transforms = NewColumnTransform::BatchUDF(BatchUDF {
            mapper: Box::new(mapper),
            output_schema: Arc::new(ArrowSchema::new(vec![
                ArrowField::new("declared", DataType::Int32, true),
                ArrowField::new("declared", DataType::Int32, true),
            ])),
            result_checkpoint: None,
        });

        let err = dataset
            .add_columns(transforms, None, None)
            .await
            .unwrap_err();
        assert!(matches!(err, Error::Schema { .. }));
        assert_eq!(
            data_file_paths_in(test_uri),
            baseline_files,
            "add_columns should clean files written before declared schema merge fails"
        );

        Ok(())
    }

    #[tokio::test]
    async fn test_add_columns_preserves_checkpointed_blob_v2_fragment_after_later_failure()
    -> Result<()> {
        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "id",
            DataType::Int32,
            false,
        )]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from_iter_values(0..2))],
        )?;
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);

        let test_dir = TempStrDir::default();
        let test_uri = test_dir.as_str();
        let mut dataset = Dataset::write(
            reader,
            test_uri,
            Some(WriteParams {
                max_rows_per_file: 1,
                data_storage_version: Some(LanceFileVersion::V2_2),
                ..Default::default()
            }),
        )
        .await?;

        struct InsertThenFailStore {
            inserted: Arc<Mutex<Option<Fragment>>>,
        }

        impl UDFCheckpointStore for InsertThenFailStore {
            fn get_batch(&self, info: &BatchInfo) -> Result<Option<RecordBatch>> {
                if info.fragment_id == 1 {
                    Err(Error::invalid_input("injected later checkpoint failure"))
                } else {
                    Ok(None)
                }
            }

            fn insert_batch(&self, _info: BatchInfo, _batch: RecordBatch) -> Result<()> {
                Ok(())
            }

            fn get_fragment(&self, _fragment_id: u32) -> Result<Option<Fragment>> {
                Ok(None)
            }

            fn insert_fragment(&self, fragment: Fragment) -> Result<()> {
                *self.inserted.lock().unwrap() = Some(fragment);
                Ok(())
            }
        }

        let inserted = Arc::new(Mutex::new(None));
        let output_schema = Arc::new(ArrowSchema::new(vec![crate::blob_field("blob", true)]));
        let mapper = move |batch: &RecordBatch| {
            let mut blob_builder = crate::BlobArrayBuilder::new(batch.num_rows());
            for _ in 0..batch.num_rows() {
                blob_builder.push_bytes(vec![7u8; 5 * 1024 * 1024])?;
            }
            Ok(RecordBatch::try_new(
                Arc::new(ArrowSchema::new(vec![crate::blob_field("blob", true)])),
                vec![blob_builder.finish()?],
            )?)
        };
        let transforms = NewColumnTransform::BatchUDF(BatchUDF {
            mapper: Box::new(mapper),
            output_schema,
            result_checkpoint: Some(Arc::new(InsertThenFailStore {
                inserted: inserted.clone(),
            })),
        });

        let err = dataset
            .add_columns(transforms, None, None)
            .await
            .unwrap_err();
        assert!(
            err.to_string()
                .contains("injected later checkpoint failure")
        );

        let inserted = inserted.lock().unwrap().clone().unwrap();
        let new_file = inserted
            .files
            .iter()
            .find(|file| {
                file.fields
                    .iter()
                    .any(|field| *field > dataset.manifest.max_field_id())
            })
            .expect("checkpoint should record the newly written data file");
        let new_file_path = StdPath::new(test_uri).join("data").join(&new_file.path);
        let new_blob_dir = new_file_path.with_extension("");
        assert!(
            new_file_path.exists(),
            "cleanup must not delete data files after checkpoint takes ownership"
        );
        assert!(
            !file_paths_in(&new_blob_dir).is_empty(),
            "cleanup must not delete blob sidecars after checkpoint takes ownership"
        );

        Ok(())
    }

    #[rstest]
    #[tokio::test]
    async fn test_append_columns_udf(
        #[values(LanceFileVersion::Legacy, LanceFileVersion::Stable)]
        data_storage_version: LanceFileVersion,
    ) -> Result<()> {
        use arrow_array::Float64Array;

        let num_rows = 5;
        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "id",
            DataType::Int32,
            false,
        )]));

        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from_iter_values(0..num_rows as i32))],
        )?;
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema.clone());

        let test_dir = TempStrDir::default();
        let test_uri = &test_dir;
        let mut dataset = Dataset::write(
            reader,
            test_uri,
            Some(WriteParams {
                data_storage_version: Some(data_storage_version),
                ..Default::default()
            }),
        )
        .await?;
        dataset.validate().await?;

        // Adding a duplicate column name will break
        let transforms = NewColumnTransform::BatchUDF(BatchUDF {
            mapper: Box::new(|_| unimplemented!()),
            output_schema: Arc::new(ArrowSchema::new(vec![ArrowField::new(
                "id",
                DataType::Int32,
                false,
            )])),
            result_checkpoint: None,
        });
        let res = dataset.add_columns(transforms, None, None).await;
        assert!(matches!(res, Err(Error::InvalidInput { .. })));

        // Can add a column that independent (empty read_schema)
        let output_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "value",
            DataType::Float64,
            true,
        )]));
        let output_schema_ref = output_schema.clone();
        let mapper = move |batch: &RecordBatch| {
            Ok(RecordBatch::try_new(
                output_schema_ref.clone(),
                vec![Arc::new(Float64Array::from_iter_values(
                    (0..batch.num_rows()).map(|i| i as f64),
                ))],
            )?)
        };
        let transforms = NewColumnTransform::BatchUDF(BatchUDF {
            mapper: Box::new(mapper),
            output_schema,
            result_checkpoint: None,
        });
        dataset.add_columns(transforms, None, None).await?;

        // Can add a column that depends on another column (double id)
        let output_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "double_id",
            DataType::Int32,
            false,
        )]));
        let output_schema_ref = output_schema.clone();
        let mapper = move |batch: &RecordBatch| {
            let id = batch
                .column(0)
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap();
            Ok(RecordBatch::try_new(
                output_schema_ref.clone(),
                vec![Arc::new(Int32Array::from_iter_values(
                    id.values().iter().map(|i| i * 2),
                ))],
            )?)
        };
        let transforms = NewColumnTransform::BatchUDF(BatchUDF {
            mapper: Box::new(mapper),
            output_schema,
            result_checkpoint: None,
        });
        dataset.add_columns(transforms, None, None).await?;
        // These can be read back, the dataset is valid
        dataset.validate().await?;

        let data = dataset.scan().try_into_batch().await?;
        let expected_schema = ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int32, false),
            ArrowField::new("value", DataType::Float64, true),
            ArrowField::new("double_id", DataType::Int32, false),
        ]);
        assert_eq!(data.schema().as_ref(), &expected_schema);
        assert_eq!(data.num_rows(), num_rows);

        Ok(())
    }

    #[tokio::test]
    async fn test_append_columns_udf_cache() -> Result<()> {
        let num_rows = 100;
        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "id",
            DataType::Int32,
            false,
        )]));

        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from_iter_values(0..num_rows))],
        )?;
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema.clone());

        let test_dir = TempStrDir::default();
        let test_uri = &test_dir;
        let mut dataset = Dataset::write(
            reader,
            test_uri,
            Some(WriteParams {
                max_rows_per_file: 50,
                max_rows_per_group: 25,
                data_storage_version: Some(LanceFileVersion::Legacy),
                ..Default::default()
            }),
        )
        .await?;
        dataset.validate().await?;
        let checkpoint_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "double_id",
            DataType::Int32,
            false,
        )]));
        let checkpoint_schema_ref = checkpoint_schema.clone();
        let checkpoint_result = add_columns_impl(
            &dataset.get_fragments(),
            Some(vec!["id".to_string()]),
            Box::new(move |batch: &RecordBatch| {
                let id = batch
                    .column(0)
                    .as_any()
                    .downcast_ref::<Int32Array>()
                    .unwrap();
                Ok(RecordBatch::try_new(
                    checkpoint_schema_ref.clone(),
                    vec![Arc::new(Int32Array::from_iter_values(
                        id.values().iter().map(|i| i * 2),
                    ))],
                )?)
            }),
            None,
            None,
            None,
            Some(checkpoint_schema.as_ref()),
            None,
            None,
        )
        .await?;
        let mut cached_fragment = checkpoint_result.fragments[0].clone();
        cached_fragment.metadata.insert(
            UDF_CHECKPOINT_CONTEXT.to_owned(),
            serde_json::to_string(&(
                checkpoint_context(&dataset.get_fragments()[0], None, None, &checkpoint_schema)?,
                None::<String>,
            ))?,
        );

        struct RequestCounter {
            pub get_batch_requests: Mutex<Vec<BatchInfo>>,
            pub insert_batch_requests: Mutex<Vec<BatchInfo>>,
            pub get_fragment_requests: Mutex<Vec<u32>>,
            pub insert_fragment_requests: Mutex<Vec<u32>>,
            pub cached_fragment: Fragment,
            pub batch_context: String,
        }

        impl UDFCheckpointStore for RequestCounter {
            fn get_batch(&self, info: &BatchInfo) -> Result<Option<RecordBatch>> {
                self.get_batch_requests.lock().unwrap().push(info.clone());

                if info.fragment_id == 1 && info.batch_index == 0 {
                    let mut batch = RecordBatch::try_new(
                        Arc::new(ArrowSchema::new(vec![ArrowField::new(
                            "double_id",
                            DataType::Int32,
                            false,
                        )])),
                        vec![Arc::new(Int32Array::from_iter_values(50..75))],
                    )?;
                    batch.schema_metadata_mut().insert(
                        UDF_CHECKPOINT_CONTEXT.to_owned(),
                        serde_json::to_string(&(&self.batch_context, None::<String>))?,
                    );
                    Ok(Some(batch))
                } else {
                    Ok(None)
                }
            }

            fn insert_batch(&self, info: BatchInfo, _value: RecordBatch) -> Result<()> {
                self.insert_batch_requests.lock().unwrap().push(info);
                Ok(())
            }

            fn get_fragment(&self, fragment_id: u32) -> Result<Option<Fragment>> {
                self.get_fragment_requests.lock().unwrap().push(fragment_id);
                if fragment_id == 0 {
                    Ok(Some(self.cached_fragment.clone()))
                } else {
                    Ok(None)
                }
            }

            fn insert_fragment(&self, fragment: Fragment) -> Result<()> {
                self.insert_fragment_requests
                    .lock()
                    .unwrap()
                    .push(fragment.id as u32);
                Ok(())
            }
        }

        let request_counter = Arc::new(RequestCounter {
            get_batch_requests: Mutex::default(),
            insert_batch_requests: Mutex::default(),
            get_fragment_requests: Mutex::default(),
            insert_fragment_requests: Mutex::default(),
            cached_fragment,
            batch_context: checkpoint_context(
                &dataset.get_fragments()[1],
                None,
                None,
                &checkpoint_schema,
            )?,
        });

        let output_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "double_id",
            DataType::Int32,
            false,
        )]));
        let output_schema_ref = output_schema.clone();
        let mapper = move |batch: &RecordBatch| {
            let id = batch
                .column(0)
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap();
            Ok(RecordBatch::try_new(
                output_schema_ref.clone(),
                vec![Arc::new(Int32Array::from_iter_values(
                    id.values().iter().map(|i| i * 2),
                ))],
            )?)
        };
        let transforms = NewColumnTransform::BatchUDF(BatchUDF {
            mapper: Box::new(mapper),
            output_schema,
            result_checkpoint: Some(request_counter.clone()),
        });
        dataset.add_columns(transforms, None, None).await?;

        // Should have requested both fragments
        assert_eq!(
            request_counter
                .get_fragment_requests
                .lock()
                .unwrap()
                .as_slice(),
            &[0, 1]
        );
        // Should have only inserted the second fragment, since the first one was already cached
        assert_eq!(
            request_counter
                .insert_fragment_requests
                .lock()
                .unwrap()
                .as_slice(),
            &[1]
        );

        // Should have only requested the second two batches, since the first fragment was already cached
        assert_eq!(
            request_counter
                .get_batch_requests
                .lock()
                .unwrap()
                .as_slice(),
            &[
                BatchInfo {
                    fragment_id: 1,
                    batch_index: 0,
                },
                BatchInfo {
                    fragment_id: 1,
                    batch_index: 1,
                },
            ]
        );
        // Should have only saved the last batch, since the first batch of second fragment was already cached
        assert_eq!(
            request_counter
                .insert_batch_requests
                .lock()
                .unwrap()
                .as_slice(),
            &[BatchInfo {
                fragment_id: 1,
                batch_index: 1,
            },]
        );

        Ok(())
    }

    #[tokio::test]
    async fn test_add_column_all_nulls() -> Result<()> {
        let num_rows = 100;
        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "id",
            DataType::Int32,
            false,
        )]));

        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from_iter_values(0..num_rows))],
        )?;
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema.clone());

        let test_dir = TempStrDir::default();
        let test_uri = &test_dir;
        let mut dataset = Dataset::write(
            reader,
            test_uri,
            Some(WriteParams {
                max_rows_per_file: 50,
                max_rows_per_group: 25,
                data_storage_version: Some(LanceFileVersion::Stable),
                ..Default::default()
            }),
        )
        .await?;
        dataset.validate().await?;

        dataset
            .add_columns(
                NewColumnTransform::AllNulls(Arc::new(ArrowSchema::new(vec![ArrowField::new(
                    "nulls",
                    DataType::Int32,
                    true,
                )]))),
                None,
                None,
            )
            .await?;

        let data = dataset.scan().try_into_batch().await?;
        let expected_schema = ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int32, false),
            ArrowField::new("nulls", DataType::Int32, true),
        ]);
        assert_eq!(data.schema().as_ref(), &expected_schema);
        assert_eq!(data.num_rows(), num_rows as usize);

        // check that can't add non-nullable columns
        let err =
            dataset
                .add_columns(
                    NewColumnTransform::AllNulls(Arc::new(ArrowSchema::new(vec![
                        ArrowField::new("non_nulls", DataType::Int32, false),
                    ]))),
                    None,
                    None,
                )
                .await
                .unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput { .. }),
            "unexpected error: {err}"
        );

        let data = dataset.scan().try_into_batch().await?;
        let expected_schema = ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int32, false),
            ArrowField::new("nulls", DataType::Int32, true),
        ]);
        assert_eq!(data.schema().as_ref(), &expected_schema);
        assert_eq!(data.num_rows(), num_rows as usize);

        Ok(())
    }

    /// `AllNulls` accepts any nullable top-level column whatever its inner-field
    /// nullability (Map/List/Struct with non-null children); non-nullable ones are rejected.
    #[tokio::test]
    async fn test_add_column_all_nulls_nested() -> Result<()> {
        let num_rows = 100;
        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "id",
            DataType::Int32,
            false,
        )]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from_iter_values(0..num_rows))],
        )?;
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema.clone());

        let test_dir = TempStrDir::default();
        let mut dataset = Dataset::write(
            reader,
            &test_dir,
            Some(WriteParams {
                max_rows_per_file: 50,
                max_rows_per_group: 25,
                data_storage_version: Some(LanceFileVersion::Stable),
                ..Default::default()
            }),
        )
        .await?;

        let map_with_non_null_entries = DataType::Map(
            Arc::new(ArrowField::new(
                "entries",
                DataType::Struct(ArrowFields::from(vec![
                    ArrowField::new("key", DataType::Utf8, false),
                    ArrowField::new("value", DataType::Float64, true),
                ])),
                false,
            )),
            false,
        );
        let list_with_non_null_items =
            DataType::List(Arc::new(ArrowField::new("item", DataType::Utf8, false)));
        let struct_with_non_null_child =
            DataType::Struct(ArrowFields::from(vec![ArrowField::new(
                "a",
                DataType::Int32,
                false,
            )]));

        dataset
            .add_columns(
                NewColumnTransform::AllNulls(Arc::new(ArrowSchema::new(vec![
                    ArrowField::new("cutoffs", map_with_non_null_entries.clone(), true),
                    ArrowField::new("tags", list_with_non_null_items.clone(), true),
                    ArrowField::new("info", struct_with_non_null_child.clone(), true),
                ]))),
                None,
                None,
            )
            .await?;

        let data = dataset.scan().try_into_batch().await?;
        assert_eq!(data.num_rows(), num_rows as usize);
        for (name, expected_type) in [
            ("cutoffs", &map_with_non_null_entries),
            ("tags", &list_with_non_null_items),
            ("info", &struct_with_non_null_child),
        ] {
            let column = data.column_by_name(name).unwrap();
            assert_eq!(
                column.data_type(),
                expected_type,
                "type mismatch for {name}"
            );
            assert_eq!(
                column.null_count(),
                num_rows as usize,
                "column {name} should be all-null"
            );
        }

        // A non-nullable top-level field is still rejected, and the error names it.
        let err =
            dataset
                .add_columns(
                    NewColumnTransform::AllNulls(Arc::new(ArrowSchema::new(vec![
                        ArrowField::new("non_null_cutoffs", map_with_non_null_entries, false),
                    ]))),
                    None,
                    None,
                )
                .await
                .unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput { .. }),
            "unexpected error: {err}"
        );

        Ok(())
    }

    /// A schema-only child added under a `list<struct>` parent must read back
    /// with the parent's offsets, validity and siblings intact, without
    /// weakening the parent's declared nullability, and alongside later
    /// fragments that do carry the child. A NOT NULL parent, alone or inside
    /// a NOT NULL struct, used to panic in the placeholder reader.
    #[rstest]
    #[case::required_parent(false, false)]
    #[case::nullable_parent(true, false)]
    #[case::required_struct_wrapper(false, true)]
    #[tokio::test]
    async fn test_add_nested_child_under_parent_nullability(
        #[case] parent_nullable: bool,
        #[case] wrap_in_struct: bool,
    ) -> Result<()> {
        use arrow_array::cast::AsArray;
        use arrow_array::types::Int32Type;
        use arrow_buffer::{NullBuffer, OffsetBuffer};

        fn list_of(item: DataType) -> DataType {
            DataType::List(Arc::new(ArrowField::new("item", item, true)))
        }
        fn top_field(items: ArrowField, wrap: bool, wrapper_nullable: bool) -> ArrowField {
            if wrap {
                ArrowField::new(
                    "wrapper",
                    DataType::Struct(vec![items].into()),
                    wrapper_nullable,
                )
            } else {
                items
            }
        }
        fn top_column(items: ArrayRef, items_field: ArrowField, wrap: bool) -> ArrayRef {
            if wrap {
                Arc::new(StructArray::new(
                    vec![items_field].into(),
                    vec![items],
                    None,
                ))
            } else {
                items
            }
        }
        fn items_column(batch: &RecordBatch, wrap: bool) -> &ListArray {
            let column = if wrap {
                batch
                    .column_by_name("wrapper")
                    .unwrap()
                    .as_struct()
                    .column_by_name("items")
                    .unwrap()
            } else {
                batch.column_by_name("items").unwrap()
            };
            column.as_list::<i32>()
        }

        let name_fields = ArrowFields::from(vec![ArrowField::new("name", DataType::Utf8, true)]);
        let old_items_field = ArrowField::new(
            "items",
            list_of(DataType::Struct(name_fields.clone())),
            parent_nullable,
        );
        let old_schema = Arc::new(ArrowSchema::new(vec![top_field(
            old_items_field.clone(),
            wrap_in_struct,
            false,
        )]));
        // Rows: [{a}, {b}, null], [] and, for a nullable parent, null.
        let mut offsets = vec![0i32, 3, 3];
        let mut list_validity = None;
        if parent_nullable {
            offsets.push(3);
            list_validity = Some(NullBuffer::from(vec![true, true, false]));
        }
        let old_structs = StructArray::new(
            name_fields.clone(),
            vec![Arc::new(StringArray::from(vec![Some("a"), Some("b"), None])) as ArrayRef],
            Some(vec![true, true, false].into()),
        );
        let old_items = ListArray::new(
            Arc::new(ArrowField::new(
                "item",
                DataType::Struct(name_fields.clone()),
                true,
            )),
            OffsetBuffer::new(offsets.clone().into()),
            Arc::new(old_structs),
            list_validity,
        );
        let num_old_rows = old_items.len();
        let batch = RecordBatch::try_new(
            old_schema.clone(),
            vec![top_column(
                Arc::new(old_items),
                old_items_field,
                wrap_in_struct,
            )],
        )?;
        let reader = RecordBatchIterator::new(vec![Ok(batch)], old_schema.clone());
        let mut dataset = Dataset::write(
            reader,
            "memory://",
            Some(WriteParams {
                // One fragment per row so the placeholder is exercised per fragment.
                max_rows_per_file: 1,
                data_storage_version: Some(LanceFileVersion::V2_2),
                ..Default::default()
            }),
        )
        .await?;
        assert_eq!(dataset.get_fragments().len(), num_old_rows);

        let collections_field = ArrowField::new("collections", list_of(DataType::Int32), true);
        let added = ArrowField::new(
            "items",
            list_of(DataType::Struct(vec![collections_field.clone()].into())),
            true,
        );
        dataset
            .add_columns(
                NewColumnTransform::AllNulls(Arc::new(ArrowSchema::new(vec![top_field(
                    added,
                    wrap_in_struct,
                    true,
                )]))),
                None,
                None,
            )
            .await?;

        // Only the placeholder batch is nullable; the dataset schema keeps the
        // parent's declared nullability.
        let merged_fields = ArrowFields::from(vec![
            ArrowField::new("name", DataType::Utf8, true),
            collections_field,
        ]);
        let items_field = ArrowField::new(
            "items",
            list_of(DataType::Struct(merged_fields.clone())),
            parent_nullable,
        );
        let expected_schema =
            ArrowSchema::new(vec![top_field(items_field.clone(), wrap_in_struct, false)]);
        assert_eq!(ArrowSchema::from(dataset.schema()), expected_schema);

        let check_old_rows = |items: &ListArray| {
            assert_eq!(&items.value_offsets()[..offsets.len()], offsets.as_slice());
            assert_eq!(items.null_count(), usize::from(parent_nullable));
            if parent_nullable {
                assert!(items.is_null(2));
            }
            let structs = items.values().as_struct();
            assert!(structs.is_valid(0) && structs.is_valid(1) && structs.is_null(2));
            let names = structs.column_by_name("name").unwrap().as_string::<i32>();
            assert_eq!(names.value(0), "a");
            assert_eq!(names.value(1), "b");
            let collections = structs.column_by_name("collections").unwrap();
            assert!(collections.is_null(0) && collections.is_null(1) && collections.is_null(2));
        };

        let data = dataset.scan().try_into_batch().await?;
        assert_eq!(data.num_rows(), num_old_rows);
        assert_eq!(data.schema().fields(), expected_schema.fields());
        check_old_rows(items_column(&data, wrap_in_struct));

        // A fragment written after the addition carries real child values.
        let new_structs = StructArray::new(
            merged_fields.clone(),
            vec![
                Arc::new(StringArray::from(vec!["c"])) as ArrayRef,
                Arc::new(ListArray::from_iter_primitive::<Int32Type, _, _>(vec![
                    Some(vec![Some(1), Some(2)]),
                ])),
            ],
            None,
        );
        let new_items = ListArray::new(
            Arc::new(ArrowField::new(
                "item",
                DataType::Struct(merged_fields.clone()),
                true,
            )),
            OffsetBuffer::new(vec![0, 1].into()),
            Arc::new(new_structs),
            None,
        );
        let new_batch = RecordBatch::try_new(
            Arc::new(expected_schema.clone()),
            vec![top_column(Arc::new(new_items), items_field, wrap_in_struct)],
        )?;
        let dataset = InsertBuilder::new(Arc::new(dataset))
            .with_params(&WriteParams {
                mode: WriteMode::Append,
                ..Default::default()
            })
            .execute(vec![new_batch])
            .await?;
        assert_eq!(dataset.get_fragments().len(), num_old_rows + 1);

        let check_new_row = |items: &ListArray, row: usize, element: usize| {
            assert_eq!(items.value_length(row), 1);
            let structs = items.values().as_struct();
            assert_eq!(
                structs
                    .column_by_name("name")
                    .unwrap()
                    .as_string::<i32>()
                    .value(element),
                "c"
            );
            let collections = structs
                .column_by_name("collections")
                .unwrap()
                .as_list::<i32>();
            assert_eq!(
                collections
                    .value(element)
                    .as_primitive::<Int32Type>()
                    .values(),
                &[1, 2]
            );
        };

        let data = dataset.scan().try_into_batch().await?;
        assert_eq!(data.num_rows(), num_old_rows + 1);
        assert_eq!(data.schema().fields(), expected_schema.fields());
        let items = items_column(&data, wrap_in_struct);
        check_old_rows(items);
        check_new_row(items, num_old_rows, 3);

        // `take` shares the placeholder builder with the scan path.
        let taken = dataset
            .take(&[num_old_rows as u64, 0], dataset.schema().clone())
            .await?;
        assert_eq!(taken.schema().fields(), expected_schema.fields());
        let items = items_column(&taken, wrap_in_struct);
        assert_eq!(items.value_offsets(), &[0, 1, 4]);
        check_new_row(items, 0, 0);
        let collections = items
            .values()
            .as_struct()
            .column_by_name("collections")
            .unwrap();
        assert!(collections.is_null(1) && collections.is_null(2) && collections.is_null(3));
        Ok(())
    }

    async fn dataset_with_all_null_column(
        test_uri: &str,
        num_rows: usize,
        max_rows_per_file: Option<usize>,
        max_rows_per_group: Option<usize>,
    ) -> Result<Dataset> {
        let batch = arrow_array::record_batch!((
            "id",
            Int64,
            (1..=num_rows).map(|value| value as i64).collect::<Vec<_>>()
        ))?;
        let schema = batch.schema();
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
        let mut write_params = WriteParams {
            data_storage_version: Some(LanceFileVersion::Stable),
            ..Default::default()
        };
        if let Some(max_rows_per_file) = max_rows_per_file {
            write_params.max_rows_per_file = max_rows_per_file;
        }
        if let Some(max_rows_per_group) = max_rows_per_group {
            write_params.max_rows_per_group = max_rows_per_group;
        }

        let mut dataset = Dataset::write(reader, test_uri, Some(write_params)).await?;

        dataset
            .add_columns(
                NewColumnTransform::AllNulls(Arc::new(ArrowSchema::new(vec![ArrowField::new(
                    "x",
                    DataType::Int64,
                    true,
                )]))),
                None,
                None,
            )
            .await?;

        Ok(dataset)
    }

    fn assert_file_less_fragments(
        dataset: &Dataset,
        num_rows: usize,
        expected_fragment_rows: &[usize],
    ) {
        let fragments = dataset.get_fragments();
        assert_eq!(fragments.len(), expected_fragment_rows.len());
        let mut total_physical_rows = 0;
        for (fragment, expected_rows) in fragments.iter().zip(expected_fragment_rows) {
            assert!(
                fragment.metadata().files.is_empty(),
                "fragment {} should not contain data files",
                fragment.id()
            );
            assert_eq!(fragment.metadata().physical_rows, Some(*expected_rows));
            total_physical_rows += expected_rows;
        }
        assert_eq!(total_physical_rows, num_rows);
    }

    async fn dataset_with_only_all_null_column(
        test_uri: &str,
        num_rows: usize,
        max_rows_per_file: Option<usize>,
        max_rows_per_group: Option<usize>,
        expected_fragment_rows: &[usize],
    ) -> Result<Dataset> {
        let mut dataset =
            dataset_with_all_null_column(test_uri, num_rows, max_rows_per_file, max_rows_per_group)
                .await?;

        dataset.drop_columns(&["id"]).await?;

        let dataset = Dataset::open(test_uri).await?;
        assert_file_less_fragments(&dataset, num_rows, expected_fragment_rows);
        dataset.validate().await?;

        Ok(dataset)
    }

    #[rstest]
    #[case::single_fragment(9, None, None, &[9])]
    #[case::multi_fragment(8, Some(4), Some(2), &[4, 4])]
    #[tokio::test]
    async fn test_scan_all_null_column_after_dropping_only_physical_column(
        #[case] num_rows: usize,
        #[case] max_rows_per_file: Option<usize>,
        #[case] max_rows_per_group: Option<usize>,
        #[case] expected_fragment_rows: &[usize],
    ) -> Result<()> {
        let test_dir = TempStrDir::default();
        let dataset = dataset_with_only_all_null_column(
            &test_dir,
            num_rows,
            max_rows_per_file,
            max_rows_per_group,
            expected_fragment_rows,
        )
        .await?;

        assert_eq!(dataset.count_rows(None).await?, num_rows);

        let data = dataset.scan().try_into_batch().await?;

        let expected_schema = ArrowSchema::new(vec![ArrowField::new("x", DataType::Int64, true)]);
        assert_eq!(data.schema().as_ref(), &expected_schema);
        assert_eq!(data.num_rows(), num_rows);

        let x = data["x"].as_any().downcast_ref::<Int64Array>().unwrap();
        assert_eq!(x.len(), num_rows);
        assert_eq!(x.null_count(), num_rows);

        let mut scanner = dataset.scan();
        // Start in the first fragment and cross into the second when present.
        let offset = if expected_fragment_rows.len() > 1 {
            expected_fragment_rows[0] - 2
        } else {
            2
        };
        scanner.limit(Some(3), Some(offset as i64))?;
        let limited = scanner.try_into_batch().await?;
        assert_eq!(limited.num_rows(), 3);
        let x = limited["x"].as_any().downcast_ref::<Int64Array>().unwrap();
        assert_eq!(x.null_count(), 3);

        Ok(())
    }

    #[rstest]
    #[case::single_fragment(9, None, None, &[9])]
    #[case::multi_fragment(8, Some(4), Some(2), &[4, 4])]
    #[tokio::test]
    async fn test_append_readded_column_after_dropping_only_physical_column(
        #[case] num_existing_rows: usize,
        #[case] max_rows_per_file: Option<usize>,
        #[case] max_rows_per_group: Option<usize>,
        #[case] expected_fragment_rows: &[usize],
    ) -> Result<()> {
        let test_dir = TempStrDir::default();
        let mut dataset = dataset_with_only_all_null_column(
            &test_dir,
            num_existing_rows,
            max_rows_per_file,
            max_rows_per_group,
            expected_fragment_rows,
        )
        .await?;

        dataset
            .add_columns(
                NewColumnTransform::AllNulls(Arc::new(ArrowSchema::new(vec![ArrowField::new(
                    "id",
                    DataType::Int64,
                    true,
                )]))),
                None,
                None,
            )
            .await?;

        let append_batch =
            arrow_array::record_batch!(("x", Int64, [None::<i64>]), ("id", Int64, [Some(42_i64)]))?;
        let append_schema = append_batch.schema();
        dataset
            .append(
                RecordBatchIterator::new(vec![Ok(append_batch)], append_schema),
                Some(WriteParams {
                    mode: WriteMode::Append,
                    ..Default::default()
                }),
            )
            .await?;

        let dataset = Dataset::open(&test_dir).await?;
        dataset.validate().await?;
        let data = dataset.scan().try_into_batch().await?;

        let expected_schema = ArrowSchema::new(vec![
            ArrowField::new("x", DataType::Int64, true),
            ArrowField::new("id", DataType::Int64, true),
        ]);
        assert_eq!(data.schema().as_ref(), &expected_schema);
        assert_eq!(data.num_rows(), num_existing_rows + 1);

        let x = data["x"].as_any().downcast_ref::<Int64Array>().unwrap();
        assert_eq!(x.len(), num_existing_rows + 1);
        assert_eq!(x.null_count(), num_existing_rows + 1);

        let id = data["id"].as_any().downcast_ref::<Int64Array>().unwrap();
        assert_eq!(id.len(), num_existing_rows + 1);
        for row_idx in 0..num_existing_rows {
            assert!(id.is_null(row_idx));
        }
        assert_eq!(id.value(num_existing_rows), 42);

        Ok(())
    }

    #[rstest]
    #[case::single_fragment(8, vec![8])]
    #[case::multi_fragment(4, vec![4, 4])]
    #[tokio::test]
    async fn test_scan_file_less_fragments_with_deletions_after_dropping_only_physical_column(
        #[case] rows_per_fragment: usize,
        #[case] expected_fragment_rows: Vec<usize>,
    ) -> Result<()> {
        let num_rows = 8;
        let test_dir = TempStrDir::default();
        let mut dataset =
            dataset_with_all_null_column(&test_dir, num_rows, Some(rows_per_fragment), Some(2))
                .await?;

        let delete_result = dataset.delete("id = 2 OR id = 6").await?;
        assert_eq!(delete_result.num_deleted_rows, 2);
        assert_eq!(dataset.count_deleted_rows().await?, 2);

        dataset.drop_columns(&["id"]).await?;

        let dataset = Dataset::open(&test_dir).await?;
        assert_file_less_fragments(&dataset, num_rows, &expected_fragment_rows);
        assert_eq!(dataset.count_rows(None).await?, num_rows - 2);

        let fragments = dataset.get_fragments();
        assert!(
            fragments
                .iter()
                .all(|fragment| fragment.metadata().deletion_file.is_some())
        );
        dataset.validate().await?;

        let data = dataset.scan().try_into_batch().await?;

        let expected_schema = ArrowSchema::new(vec![ArrowField::new("x", DataType::Int64, true)]);
        assert_eq!(data.schema().as_ref(), &expected_schema);
        assert_eq!(data.num_rows(), num_rows - 2);

        let x = data["x"].as_any().downcast_ref::<Int64Array>().unwrap();
        assert_eq!(x.len(), num_rows - 2);
        assert_eq!(x.null_count(), num_rows - 2);

        let limited = dataset
            .scan()
            .limit(Some(3), Some(2))?
            .try_into_batch()
            .await?;
        assert_eq!(limited.num_rows(), 3);
        assert_eq!(limited["x"].null_count(), 3);

        Ok(())
    }

    #[tokio::test]
    async fn test_add_column_all_nulls_legacy() -> Result<()> {
        let num_rows = 100;
        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "id",
            DataType::Int32,
            false,
        )]));

        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from_iter_values(0..num_rows))],
        )?;
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema.clone());

        let test_dir = TempStrDir::default();
        let test_uri = &test_dir;
        let mut dataset = Dataset::write(
            reader,
            test_uri,
            Some(WriteParams {
                max_rows_per_file: 50,
                max_rows_per_group: 25,
                data_storage_version: Some(LanceFileVersion::Legacy),
                ..Default::default()
            }),
        )
        .await?;
        dataset.validate().await?;

        let err =
            dataset
                .add_columns(
                    NewColumnTransform::AllNulls(Arc::new(ArrowSchema::new(vec![
                        ArrowField::new("nulls", DataType::Int32, true),
                    ]))),
                    None,
                    None,
                )
                .await
                .unwrap_err();
        assert!(
            err.to_string()
                .contains("Cannot add all-null columns to legacy dataset version")
        );

        Ok(())
    }

    async fn prepare_dataset(version: LanceFileVersion) -> Result<Dataset> {
        // id: int32
        // people: list<struct<name: utf8, age: int32, city: utf8>>
        let person_struct_type = DataType::Struct(ArrowFields::from(vec![
            ArrowField::new("name", DataType::Utf8, false),
            ArrowField::new("age", DataType::Int32, false),
            ArrowField::new("city", DataType::Utf8, false),
        ]));

        let list_of_struct_type = DataType::List(Arc::new(ArrowField::new(
            "item",
            person_struct_type.clone(),
            false,
        )));

        let schema = Arc::new(ArrowSchema::new_with_metadata(
            vec![
                ArrowField::new("id", DataType::Int32, false),
                ArrowField::new("people", list_of_struct_type.clone(), false),
            ],
            HashMap::<String, String>::new(),
        ));

        // Data: 3 rows, people is a list of 2, 3, 1 structs
        let all_names = StringArray::from(vec!["Alice", "Bob", "Charlie", "David", "Eve", "Frank"]);
        let all_ages = Int32Array::from(vec![25, 30, 35, 28, 32, 40]);
        let all_cities = StringArray::from(vec![
            "Beijing",
            "Shanghai",
            "Guangzhou",
            "Shenzhen",
            "Hangzhou",
            "Chengdu",
        ]);
        let all_struct = StructArray::new(
            ArrowFields::from(vec![
                ArrowField::new("name", DataType::Utf8, false),
                ArrowField::new("age", DataType::Int32, false),
                ArrowField::new("city", DataType::Utf8, false),
            ]),
            vec![
                Arc::new(all_names) as ArrayRef,
                Arc::new(all_ages) as ArrayRef,
                Arc::new(all_cities) as ArrayRef,
            ],
            None,
        );

        let all_people = ListArray::new(
            Arc::new(ArrowField::new("item", person_struct_type, false)),
            arrow_buffer::OffsetBuffer::new(arrow_buffer::ScalarBuffer::from(vec![
                0i32, 2i32, 5i32, 6i32,
            ])),
            Arc::new(all_struct),
            None,
        );

        let ids = Int32Array::from(vec![1, 2, 3]);
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(ids) as ArrayRef, Arc::new(all_people) as ArrayRef],
        )?;

        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema.clone());
        let dataset = Dataset::write(
            reader,
            "memory://test",
            Some(WriteParams {
                data_storage_version: Some(version),
                ..Default::default()
            }),
        )
        .await?;

        // Verify schema
        assert_eq!(dataset.schema().fields.len(), 2);
        assert_eq!(dataset.schema().fields[0].name, "id");
        assert_eq!(dataset.schema().fields[1].name, "people");

        Ok(dataset)
    }

    #[rstest]
    #[tokio::test]
    async fn test_drop_list_struct_sub_columns_legacy(
        #[values(
            LanceFileVersion::Legacy,
            LanceFileVersion::V2_0,
            LanceFileVersion::V2_1
        )]
        version: LanceFileVersion,
    ) -> Result<()> {
        let mut dataset = prepare_dataset(version).await?;

        // drop sub-column city from list(struct)
        dataset.drop_columns(&["people.item.city"]).await?;
        dataset.validate().await?;

        // people column has been fully removed
        assert_eq!(dataset.schema().fields.len(), 1);
        assert_eq!(dataset.schema().fields[0].name, "id");

        Ok(())
    }

    #[rstest]
    #[tokio::test]
    async fn test_drop_list_struct_sub_columns(
        #[values(LanceFileVersion::V2_2)] version: LanceFileVersion,
    ) -> Result<()> {
        let mut dataset = prepare_dataset(version).await?;

        // drop sub-column city from list(struct)
        dataset.drop_columns(&["people.item.city"]).await?;
        dataset.validate().await?;

        // people.item only contains name, age
        let expected_schema = ArrowSchema::new_with_metadata(
            vec![
                ArrowField::new("id", DataType::Int32, false),
                ArrowField::new(
                    "people",
                    DataType::List(Arc::new(ArrowField::new(
                        "item",
                        DataType::Struct(ArrowFields::from(vec![
                            ArrowField::new("name", DataType::Utf8, false),
                            ArrowField::new("age", DataType::Int32, false),
                        ])),
                        false,
                    ))),
                    false,
                ),
            ],
            HashMap::<String, String>::new(),
        );
        assert_eq!(ArrowSchema::from(dataset.schema()), expected_schema);

        // Verify data
        let batch = dataset.scan().try_into_batch().await?;
        assert_eq!(batch.num_rows(), 3);
        assert_eq!(batch.num_columns(), 2);

        let list_array = batch
            .column(1)
            .as_any()
            .downcast_ref::<ListArray>()
            .unwrap();
        let list_value = list_array.value(0);
        let struct_array = list_value.as_any().downcast_ref::<StructArray>().unwrap();
        assert!(struct_array.column_by_name("city").is_none());

        Ok(())
    }

    #[tokio::test]
    async fn mixed_exact_versions_reject_ambiguous_nested_drop() -> Result<()> {
        let dataset = prepare_dataset(LanceFileVersion::V2_0).await?;
        let batch = dataset.scan().try_into_batch().await?;
        let params = WriteParams {
            mode: WriteMode::Append,
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        };
        let mut dataset = InsertBuilder::new(Arc::new(dataset))
            .with_params(&params)
            .execute(vec![batch])
            .await?;

        let error = dataset
            .drop_columns(&["people.item.city"])
            .await
            .unwrap_err();
        assert!(matches!(error, Error::NotSupported { .. }));
        assert!(error.to_string().contains("different metadata semantics"));

        Ok(())
    }

    #[rstest]
    #[case(LanceFileVersion::V2_0, ConcreteFileVersion::V2_2, true)]
    #[case(LanceFileVersion::V2_2, ConcreteFileVersion::V2_0, false)]
    #[tokio::test]
    async fn nested_drop_uses_only_affected_file_versions(
        #[case] default: LanceFileVersion,
        #[case] target: ConcreteFileVersion,
        #[case] preserves_people: bool,
    ) -> Result<()> {
        let dataset = prepare_dataset(default).await?;
        let batch = dataset
            .scan()
            .project(&["people"])?
            .try_into_batch()
            .await?;
        let schema = dataset.schema().project(&["people"])?;
        let replacement = dataset.get_fragments()[0]
            .write_column_with_version(futures::stream::iter([Ok(batch)]), &schema, target)
            .await?;
        let transaction = Transaction::new(
            dataset.version().version,
            Operation::DataReplacement {
                replacements: vec![replacement],
                data_change: true,
            },
            None,
        );
        let mut dataset = crate::dataset::CommitBuilder::new(Arc::new(dataset))
            .execute(transaction)
            .await?;
        dataset.drop_columns(&["people.item.city"]).await?;
        assert_eq!(dataset.schema().field("people").is_some(), preserves_people);
        assert!(dataset.schema().field("people.item.city").is_none());
        assert_eq!(dataset.scan().try_into_batch().await?.num_rows(), 3);
        dataset.validate().await?;
        Ok(())
    }

    #[rstest]
    #[tokio::test]
    async fn test_rename_columns(
        #[values(LanceFileVersion::Legacy, LanceFileVersion::Stable)]
        data_storage_version: LanceFileVersion,
    ) -> Result<()> {
        use std::collections::HashMap;

        use arrow_array::{ArrayRef, StructArray};

        let metadata: HashMap<String, String> = [("k1".into(), "v1".into())].into();

        let schema = Arc::new(ArrowSchema::new_with_metadata(
            vec![
                ArrowField::new("a", DataType::Int32, false),
                ArrowField::new(
                    "b",
                    DataType::Struct(ArrowFields::from(vec![ArrowField::new(
                        "c",
                        DataType::Int32,
                        true,
                    )])),
                    true,
                ),
            ],
            metadata.clone(),
        ));

        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![1, 2])),
                Arc::new(StructArray::from(vec![(
                    Arc::new(ArrowField::new("c", DataType::Int32, true)),
                    Arc::new(Int32Array::from(vec![1, 2])) as ArrayRef,
                )])),
            ],
        )?;

        let test_dir = TempStrDir::default();
        let test_uri = &test_dir;

        let batches = RecordBatchIterator::new(vec![Ok(batch)], schema.clone());
        let mut dataset = Dataset::write(
            batches,
            test_uri,
            Some(WriteParams {
                data_storage_version: Some(data_storage_version),
                ..Default::default()
            }),
        )
        .await?;

        let original_fragments = dataset.fragments().to_vec();

        // Rename a top-level column
        dataset
            .alter_columns(&[ColumnAlteration::new("a".into())
                .rename("x".into())
                .set_nullable(true)])
            .await?;
        dataset.validate().await?;
        assert_eq!(dataset.manifest.version, 2);
        assert_eq!(dataset.fragments().as_ref(), &original_fragments);

        let expected_schema = ArrowSchema::new_with_metadata(
            vec![
                ArrowField::new("x", DataType::Int32, true),
                ArrowField::new(
                    "b",
                    DataType::Struct(ArrowFields::from(vec![ArrowField::new(
                        "c",
                        DataType::Int32,
                        true,
                    )])),
                    true,
                ),
            ],
            metadata.clone(),
        );
        assert_eq!(&ArrowSchema::from(dataset.schema()), &expected_schema);

        // Rename to duplicate name fails
        let err = dataset
            .alter_columns(&[ColumnAlteration::new("b".into()).rename("x".into())])
            .await
            .unwrap_err();
        assert!(err.to_string().contains("Duplicate field name \"x\""));

        // Rename a nested column.
        dataset
            .alter_columns(&[ColumnAlteration::new("b.c".into()).rename("d".into())])
            .await?;
        dataset.validate().await?;
        assert_eq!(dataset.manifest.version, 3);
        assert_eq!(dataset.fragments().as_ref(), &original_fragments);

        let expected_schema = ArrowSchema::new_with_metadata(
            vec![
                ArrowField::new("x", DataType::Int32, true),
                ArrowField::new(
                    "b",
                    DataType::Struct(ArrowFields::from(vec![ArrowField::new(
                        "d",
                        DataType::Int32,
                        true,
                    )])),
                    true,
                ),
            ],
            metadata.clone(),
        );
        assert_eq!(&ArrowSchema::from(dataset.schema()), &expected_schema);

        let err = dataset
            .alter_columns(&[ColumnAlteration::new("x".into()).rename("_rowid".into())])
            .await
            .unwrap_err();
        assert!(matches!(&err, Error::InvalidInput { .. }), "{err}");
        assert!(err.to_string().contains("reserved name"), "{err}");
        assert_eq!(dataset.manifest.version, 3);

        let err = dataset
            .alter_columns(&[ColumnAlteration::new("x".into()).rename("".into())])
            .await
            .unwrap_err();
        assert!(matches!(&err, Error::InvalidInput { .. }), "{err}");
        assert!(err.to_string().contains("empty name"), "{err}");
        assert_eq!(dataset.manifest.version, 3);

        dataset
            .alter_columns(&[ColumnAlteration::new("b.d".into()).rename("_rowid".into())])
            .await?;
        assert_eq!(dataset.manifest.version, 4);
        assert!(dataset.schema().field("b._rowid").is_some());

        dataset
            .alter_columns(&[ColumnAlteration::new("x".into()).rename("y".into())])
            .await?;
        assert_eq!(dataset.manifest.version, 5);
        assert!(dataset.schema().field("b._rowid").is_some());

        dataset
            .alter_columns(&[ColumnAlteration::new("b._rowid".into()).rename("d".into())])
            .await?;
        assert_eq!(dataset.manifest.version, 6);

        let mut restored = dataset.checkout_version(5).await?;
        restored.restore().await?;
        assert_eq!(restored.manifest.version, 7);
        assert!(restored.schema().field("b._rowid").is_some());
        assert!(restored.schema().field("y").is_some());

        Ok(())
    }

    #[rstest]
    #[tokio::test]
    async fn test_set_not_null_succeeds(
        #[values(LanceFileVersion::Legacy, LanceFileVersion::Stable)]
        data_storage_version: LanceFileVersion,
    ) -> Result<()> {
        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "a",
            DataType::Int32,
            true,
        )]));

        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from_iter_values([1, 2, 3]))],
        )?;
        let test_dir = TempStrDir::default();
        let test_uri = &test_dir;
        let mut dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema.clone()),
            test_uri,
            Some(WriteParams {
                data_storage_version: Some(data_storage_version),
                ..Default::default()
            }),
        )
        .await?;

        let original_fragments = dataset.fragments().to_vec();
        dataset
            .alter_columns(&[ColumnAlteration::new("a".into()).set_nullable(false)])
            .await?;
        dataset.validate().await?;

        assert_eq!(dataset.manifest.version, 2);
        assert_eq!(dataset.fragments().as_ref(), &original_fragments);
        assert_eq!(
            &ArrowSchema::from(dataset.schema()),
            &ArrowSchema::new(vec![ArrowField::new("a", DataType::Int32, false)])
        );

        Ok(())
    }

    #[rstest]
    #[tokio::test]
    async fn test_set_not_null_succeeds_nested(
        #[values(LanceFileVersion::Legacy, LanceFileVersion::Stable)]
        data_storage_version: LanceFileVersion,
    ) -> Result<()> {
        use arrow_array::{ArrayRef, StructArray};

        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "b",
            DataType::Struct(ArrowFields::from(vec![ArrowField::new(
                "c",
                DataType::Int32,
                true,
            )])),
            false,
        )]));

        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(StructArray::from(vec![(
                Arc::new(ArrowField::new("c", DataType::Int32, true)),
                Arc::new(Int32Array::from(vec![1, 2, 3])) as ArrayRef,
            )]))],
        )?;
        let test_dir = TempStrDir::default();
        let test_uri = &test_dir;
        let mut dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema.clone()),
            test_uri,
            Some(WriteParams {
                data_storage_version: Some(data_storage_version),
                ..Default::default()
            }),
        )
        .await?;

        let original_fragments = dataset.fragments().to_vec();
        dataset
            .alter_columns(&[ColumnAlteration::new("b.c".into()).set_nullable(false)])
            .await?;
        dataset.validate().await?;

        assert_eq!(dataset.fragments().as_ref(), &original_fragments);
        assert_eq!(
            &ArrowSchema::from(dataset.schema()),
            &ArrowSchema::new(vec![ArrowField::new(
                "b",
                DataType::Struct(ArrowFields::from(vec![ArrowField::new(
                    "c",
                    DataType::Int32,
                    false
                )])),
                false
            )])
        );

        Ok(())
    }

    #[rstest]
    #[tokio::test]
    async fn test_set_not_null_fails_with_nulls(
        #[values(LanceFileVersion::Stable)] data_storage_version: LanceFileVersion,
    ) -> Result<()> {
        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "a",
            DataType::Int32,
            true,
        )]));

        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from(vec![Some(1), None, Some(3)]))],
        )?;
        let test_dir = TempStrDir::default();
        let test_uri = &test_dir;
        let mut dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema.clone()),
            test_uri,
            Some(WriteParams {
                data_storage_version: Some(data_storage_version),
                ..Default::default()
            }),
        )
        .await?;

        let err = dataset
            .alter_columns(&[ColumnAlteration::new("a".into()).set_nullable(false)])
            .await
            .unwrap_err();
        assert!(err.to_string().contains("contains NULL values"));
        assert_eq!(
            &ArrowSchema::from(dataset.schema()),
            &ArrowSchema::new(vec![ArrowField::new("a", DataType::Int32, true)])
        );

        Ok(())
    }

    #[rstest]
    #[tokio::test]
    async fn test_set_not_null_fails_with_nulls_nested(
        #[values(LanceFileVersion::Stable)] data_storage_version: LanceFileVersion,
    ) -> Result<()> {
        use arrow_array::{ArrayRef, StructArray};

        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "b",
            DataType::Struct(ArrowFields::from(vec![ArrowField::new(
                "c",
                DataType::Int32,
                true,
            )])),
            false,
        )]));

        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(StructArray::from(vec![(
                Arc::new(ArrowField::new("c", DataType::Int32, true)),
                Arc::new(Int32Array::from(vec![Some(1), None, Some(3)])) as ArrayRef,
            )]))],
        )?;
        let test_dir = TempStrDir::default();
        let test_uri = &test_dir;
        let mut dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema.clone()),
            test_uri,
            Some(WriteParams {
                data_storage_version: Some(data_storage_version),
                ..Default::default()
            }),
        )
        .await?;

        let err = dataset
            .alter_columns(&[ColumnAlteration::new("b.c".into()).set_nullable(false)])
            .await
            .unwrap_err();
        assert!(err.to_string().contains("contains NULL values"));
        assert_eq!(
            &ArrowSchema::from(dataset.schema()),
            &ArrowSchema::new(vec![ArrowField::new(
                "b",
                DataType::Struct(ArrowFields::from(vec![ArrowField::new(
                    "c",
                    DataType::Int32,
                    true
                )])),
                false
            )])
        );

        Ok(())
    }

    /// Deleting the rows that hold NULL leaves their values in the data files, where
    /// `add_columns` reads them back, so the column can be made non-nullable only after
    /// compaction has removed them.
    #[rstest]
    #[case::v2_0(LanceFileVersion::V2_0, false)]
    #[case::stable(LanceFileVersion::Stable, false)]
    #[case::stable_row_ids(LanceFileVersion::Stable, true)]
    #[tokio::test]
    async fn test_set_not_null_fails_with_nulls_in_deleted_rows(
        #[case] data_storage_version: LanceFileVersion,
        #[case] enable_stable_row_ids: bool,
    ) -> Result<()> {
        use crate::dataset::optimize::{CompactionOptions, compact_files};

        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "a",
            DataType::Int32,
            true,
        )]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from(vec![
                Some(1),
                None,
                Some(3),
                None,
            ]))],
        )?;
        let test_dir = TempStrDir::default();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema.clone()),
            &test_dir,
            Some(WriteParams {
                max_rows_per_file: 2,
                data_storage_version: Some(data_storage_version),
                enable_stable_row_ids,
                ..Default::default()
            }),
        )
        .await?;
        dataset.delete("a IS NULL").await?;

        let not_null = [ColumnAlteration::new("a".into()).set_nullable(false)];
        let err = dataset.alter_columns(&not_null).await.unwrap_err();
        assert!(
            err.to_string()
                .contains("deleted rows still store NULL values"),
            "{err}"
        );
        assert!(dataset.schema().field("a").unwrap().nullable);

        compact_files(
            &mut dataset,
            CompactionOptions {
                materialize_deletions_threshold: 0.0,
                ..Default::default()
            },
            None,
        )
        .await?;
        dataset.alter_columns(&not_null).await?;
        dataset
            .add_columns(
                NewColumnTransform::SqlExpressions(vec![("b".into(), "a * 2".into())]),
                None,
                None,
            )
            .await?;
        let batch = dataset.scan().try_into_batch().await?;
        assert_eq!(
            batch["b"].as_ref(),
            &Int32Array::from(vec![2, 6]) as &dyn Array
        );
        dataset.validate().await?;

        Ok(())
    }

    /// In a deleted row, a NULL child under a valid struct stops the child from
    /// becoming non-nullable; a NULL struct does not, since it masks the child.
    #[rstest]
    #[case::null_child(false, false)]
    #[case::null_parent(true, true)]
    #[tokio::test]
    async fn test_set_not_null_nested_with_nulls_in_deleted_rows(
        #[case] parent_null: bool,
        #[case] succeeds: bool,
    ) -> Result<()> {
        use arrow_array::StructArray;
        use arrow_buffer::NullBuffer;

        let c = ArrowField::new("c", DataType::Int32, true);
        let schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int32, false),
            ArrowField::new("b", DataType::Struct(vec![c.clone()].into()), true),
        ]));
        let b = StructArray::new(
            vec![c].into(),
            vec![Arc::new(Int32Array::from(vec![Some(1), None, Some(3)]))],
            parent_null.then(|| NullBuffer::from(vec![true, false, true])),
        );
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from(vec![0, 1, 2])), Arc::new(b)],
        )?;
        let test_dir = TempStrDir::default();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema.clone()),
            &test_dir,
            None,
        )
        .await?;
        dataset.delete("id = 1").await?;

        let result = dataset
            .alter_columns(&[ColumnAlteration::new("b.c".into()).set_nullable(false)])
            .await;
        if !succeeds {
            let err = result.unwrap_err();
            assert!(
                err.to_string()
                    .contains("deleted rows still store NULL values"),
                "{err}"
            );
            assert!(dataset.schema().field("b.c").unwrap().nullable);
            return Ok(());
        }
        result?;
        dataset
            .add_columns(
                NewColumnTransform::SqlExpressions(vec![("d".into(), "b.c + 1".into())]),
                None,
                None,
            )
            .await?;
        let batch = dataset.scan().try_into_batch().await?;
        assert_eq!(
            batch["d"].as_ref(),
            &Int32Array::from(vec![2, 4]) as &dyn Array
        );

        Ok(())
    }

    /// An overlay shadows a base value only on read, so a NULL the base file still
    /// stores under it keeps the column from becoming non-nullable until compaction
    /// folds the overlay in. A non-NULL base value under an overlay does not.
    #[rstest]
    #[case::live_row(None, false, false)]
    #[case::deleted_row(None, true, false)]
    #[case::base_not_null(Some(1), false, true)]
    #[tokio::test]
    async fn test_set_not_null_with_overlaid_base_values(
        #[case] base_value: Option<i32>,
        #[case] delete_overlaid_row: bool,
        #[case] succeeds: bool,
    ) -> Result<()> {
        use crate::dataset::WriteDestination;
        use crate::dataset::optimize::{CompactionOptions, compact_files};
        use arrow_array::UInt64Array;

        let schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int32, false),
            ArrowField::new("x", DataType::Int32, true),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![0, 1, 2, 3, 4, 5])),
                Arc::new(Int32Array::from(vec![
                    Some(0),
                    Some(1),
                    Some(2),
                    Some(3),
                    base_value,
                    Some(5),
                ])),
            ],
        )?;
        let test_dir = TempStrDir::default();
        let dataset = Arc::new(
            Dataset::write(
                RecordBatchIterator::new(vec![Ok(batch)], schema.clone()),
                &test_dir,
                Some(WriteParams {
                    max_rows_per_file: 3,
                    ..Default::default()
                }),
            )
            .await?,
        );
        // Overlay id 4, offset 1 of the second fragment, with x = 100.
        let x_id = dataset.schema().field("x").unwrap().id;
        let mut writer = dataset
            .get_fragment(1)
            .unwrap()
            .write_overlay(&dataset.schema().project_by_ids(&[x_id], true))
            .await
            .unwrap();
        let overlay = RecordBatch::try_new(
            Arc::new(ArrowSchema::new(vec![
                ArrowField::new("_rowaddr", DataType::UInt64, false),
                ArrowField::new("x", DataType::Int32, true),
            ])),
            vec![
                Arc::new(UInt64Array::from(vec![(1 << 32) | 1])),
                Arc::new(Int32Array::from(vec![100])),
            ],
        )?;
        writer.write_batch(&overlay).await?;
        let group = writer.finish().await?.unwrap();
        let read_version = dataset.version().version;
        let mut dataset = Dataset::commit(
            WriteDestination::Dataset(dataset),
            Operation::DataOverlay {
                groups: vec![group],
            },
            Some(read_version),
            None,
            None,
            Arc::new(Default::default()),
            false,
        )
        .await?;
        if delete_overlaid_row {
            dataset.delete("id = 4").await?;
        }

        let not_null = [ColumnAlteration::new("x".into()).set_nullable(false)];
        if succeeds {
            dataset.alter_columns(&not_null).await?;
        } else {
            let err = dataset.alter_columns(&not_null).await.unwrap_err();
            assert!(
                err.to_string().contains("data overlays hide NULL values"),
                "{err}"
            );
            assert!(dataset.schema().field("x").unwrap().nullable);
            compact_files(
                &mut dataset,
                CompactionOptions {
                    // Keep the fragments' size from making them candidates.
                    target_rows_per_fragment: 3,
                    max_overlays_per_fragment: Some(0),
                    ..Default::default()
                },
                None,
            )
            .await?;
            dataset.alter_columns(&not_null).await?;
        }
        dataset
            .add_columns(
                NewColumnTransform::SqlExpressions(vec![("y".into(), "x * 2".into())]),
                None,
                None,
            )
            .await?;
        let batch = dataset.scan().try_into_batch().await?;
        let expected = if delete_overlaid_row {
            vec![0, 2, 4, 6, 10]
        } else {
            vec![0, 2, 4, 6, 200, 10]
        };
        assert_eq!(
            batch["y"].as_ref(),
            &Int32Array::from(expected) as &dyn Array
        );
        dataset.validate().await?;

        Ok(())
    }

    #[rstest]
    #[tokio::test]
    async fn test_cast_column(
        #[values(LanceFileVersion::Legacy, LanceFileVersion::Stable)]
        data_storage_version: LanceFileVersion,
    ) -> Result<()> {
        // Create a table with 2 scalar columns, 1 vector column

        use arrow::datatypes::{Int32Type, Int64Type};
        use arrow_array::{Float16Array, Float32Array, Int64Array, ListArray};
        use half::f16;
        use lance_arrow::FixedSizeListArrayExt;
        use lance_index::{IndexType, scalar::ScalarIndexParams};
        use lance_linalg::distance::MetricType;
        use lance_testing::datagen::generate_random_array;

        use crate::index::vector::VectorIndexParams;
        let schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("i", DataType::Int32, false),
            ArrowField::new("f", DataType::Float32, false),
            ArrowField::new(
                "vec",
                DataType::FixedSizeList(
                    Arc::new(ArrowField::new("item", DataType::Float32, true)),
                    128,
                ),
                false,
            ),
            ArrowField::new("l", DataType::new_list(DataType::Int32, true), true),
        ]));

        let nrows = 512;
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from_iter_values(0..nrows)),
                Arc::new(Float32Array::from_iter_values((0..nrows).map(|i| i as f32))),
                Arc::new(
                    <arrow_array::FixedSizeListArray as FixedSizeListArrayExt>::try_new_from_values(
                        generate_random_array(128 * nrows as usize),
                        128,
                    )
                    .unwrap(),
                ),
                Arc::new(ListArray::from_iter_primitive::<Int32Type, _, _>(
                    (0..nrows).map(|i| Some(vec![Some(i), Some(i + 1)])),
                )),
            ],
        )?;

        let test_dir = TempStrDir::default();
        let test_uri = &test_dir;

        let mut dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch.clone())], schema.clone()),
            test_uri,
            Some(WriteParams {
                data_storage_version: Some(data_storage_version),
                ..Default::default()
            }),
        )
        .await?;

        let params = VectorIndexParams::ivf_pq(10, 8, 2, MetricType::L2, 50);
        dataset
            .create_index(&["vec"], IndexType::Vector, None, &params, false)
            .await?;
        dataset
            .create_index(
                &["i"],
                IndexType::Scalar,
                None,
                &ScalarIndexParams::default(),
                false,
            )
            .await?;
        dataset.validate().await?;

        let indices = dataset.load_indices().await?;
        assert_eq!(indices.len(), 2);

        // Cast a scalar column to another type, nullability
        dataset
            .alter_columns(&[ColumnAlteration::new("f".into())
                .cast_to(DataType::Float16)
                .set_nullable(true)])
            .await?;
        dataset.validate().await?;
        let expected_schema = ArrowSchema::new(vec![
            ArrowField::new("i", DataType::Int32, false),
            ArrowField::new("f", DataType::Float16, true),
            ArrowField::new(
                "vec",
                DataType::FixedSizeList(
                    Arc::new(ArrowField::new("item", DataType::Float32, true)),
                    128,
                ),
                false,
            ),
            ArrowField::new("l", DataType::new_list(DataType::Int32, true), true),
        ]);
        assert_eq!(&ArrowSchema::from(dataset.schema()), &expected_schema);

        // Each fragment gains a file with the new columns
        dataset.fragments().iter().for_each(|f| {
            assert_eq!(f.files.len(), 2);
        });

        // Cast scalar column with index. The index must be dropped first; cast
        // is now a fail-fast operation when an index is attached, see
        // test_alter_columns_cast_fails_with_attached_index for that path.
        dataset.drop_index("i_idx").await?;
        dataset
            .alter_columns(&[ColumnAlteration::new("i".into()).cast_to(DataType::Int64)])
            .await?;
        dataset.validate().await?;

        let expected_schema = ArrowSchema::new(vec![
            ArrowField::new("i", DataType::Int64, false),
            ArrowField::new("f", DataType::Float16, true),
            ArrowField::new(
                "vec",
                DataType::FixedSizeList(
                    Arc::new(ArrowField::new("item", DataType::Float32, true)),
                    128,
                ),
                false,
            ),
            ArrowField::new("l", DataType::new_list(DataType::Int32, true), true),
        ]);
        assert_eq!(&ArrowSchema::from(dataset.schema()), &expected_schema);

        // The scalar index on `i` is gone (we dropped it); the vector index on
        // `vec` is still present.
        let indices = dataset.load_indices().await?;
        assert_eq!(indices.len(), 1);

        // Each fragment gains a file with the new columns
        dataset.fragments().iter().for_each(|f| {
            assert_eq!(f.files.len(), 3);
        });

        // Cast vector column. Drop its index first (same reason as above).
        dataset.drop_index("vec_idx").await?;
        dataset
            .alter_columns(&[
                ColumnAlteration::new("vec".into()).cast_to(DataType::FixedSizeList(
                    Arc::new(ArrowField::new("item", DataType::Float16, true)),
                    128,
                )),
            ])
            .await?;
        dataset.validate().await?;

        // Finally, case list column to show we can handle children.
        dataset
            .alter_columns(&[ColumnAlteration::new("l".into())
                .cast_to(DataType::new_list(DataType::Int64, true))])
            .await?;
        dataset.validate().await?;

        let expected_schema = ArrowSchema::new(vec![
            ArrowField::new("i", DataType::Int64, false),
            ArrowField::new("f", DataType::Float16, true),
            ArrowField::new(
                "vec",
                DataType::FixedSizeList(
                    Arc::new(ArrowField::new("item", DataType::Float16, true)),
                    128,
                ),
                false,
            ),
            ArrowField::new("l", DataType::new_list(DataType::Int64, true), true),
        ]);
        assert_eq!(&ArrowSchema::from(dataset.schema()), &expected_schema);

        // We currently lose the index when casting a column
        let indices = dataset.load_indices().await?;
        assert_eq!(indices.len(), 0);

        // Each fragment gains a file with the new columns, but then the original file is dropped
        dataset.fragments().iter().for_each(|f| {
            assert_eq!(f.files.len(), 4);
        });

        let expected_data = RecordBatch::try_new(
            Arc::new(expected_schema),
            vec![
                Arc::new(Int64Array::from_iter_values(0..nrows as i64)),
                Arc::new(Float16Array::from_iter_values(
                    (0..nrows).map(|i| f16::from_f32(i as f32)),
                )),
                cast_with_options(
                    batch["vec"].as_ref(),
                    &DataType::FixedSizeList(
                        Arc::new(ArrowField::new("item", DataType::Float16, true)),
                        128,
                    ),
                    &Default::default(),
                )?,
                Arc::new(ListArray::from_iter_primitive::<Int64Type, _, _>(
                    (0..nrows as i64).map(|i| Some(vec![Some(i), Some(i + 1)])),
                )),
            ],
        )?;
        let actual_data = dataset.scan().try_into_batch().await?;
        assert_eq!(actual_data, expected_data);

        Ok(())
    }

    /// A byte target can give the two files of a split list column different batches.
    #[rstest]
    #[case::automatic(None)]
    #[case::small(Some(1000))]
    #[case::medium(Some(100_000))]
    #[tokio::test]
    async fn test_cast_list_struct_child_byte_sized_batches(
        #[case] batch_size_bytes: Option<u64>,
        #[values(LanceFileVersion::V2_1, LanceFileVersion::Stable)]
        data_storage_version: LanceFileVersion,
    ) -> Result<()> {
        // Row `i` holds `i % 4` items of about 16 KiB, so a scan picks a byte target.
        let table = |c: DataType| -> Result<RecordBatch> {
            let values = (0..2000).flat_map(|row| vec![row; row as usize % 4]);
            let values = Arc::new(Int32Array::from_iter_values(values)) as ArrayRef;
            let wide = values
                .as_primitive::<Int32Type>()
                .values()
                .iter()
                .map(|value| value.to_string().repeat(16 * 1024 / 4));
            let items = Arc::new(StructArray::from(RecordBatch::try_from_iter([
                ("c", arrow_cast::cast(&values, &c)?),
                (
                    "d",
                    Arc::new(StringArray::from_iter_values(wide)) as ArrayRef,
                ),
            ])?));
            let item = Arc::new(ArrowField::new("item", items.data_type().clone(), true));
            let offsets = OffsetBuffer::from_lengths((0..2000).map(|row| row % 4));
            let list = Arc::new(ListArray::new(item, offsets, items, None)) as ArrayRef;
            Ok(RecordBatch::try_from_iter_with_nullable([(
                "l", list, true,
            )])?)
        };
        let mut dataset = InsertBuilder::new("memory://")
            .with_params(&WriteParams {
                data_storage_version: Some(data_storage_version),
                ..Default::default()
            })
            .execute(vec![table(DataType::Int32)?])
            .await?;
        dataset
            .alter_columns(&[ColumnAlteration::new("l.item.c".into()).cast_to(DataType::Int64)])
            .await?;

        let mut scan = dataset.scan();
        if let Some(batch_size_bytes) = batch_size_bytes {
            scan.batch_size_bytes(batch_size_bytes);
        }
        let batches = scan
            .try_into_stream()
            .await?
            .try_collect::<Vec<_>>()
            .await?;
        assert!(batches.len() > 1);
        let schema = batches[0].schema();
        let batch = arrow::compute::concat_batches(&schema, &batches)?;
        assert_eq!(batch, table(DataType::Int64)?);
        Ok(())
    }

    #[rstest]
    #[tokio::test]
    async fn test_cast_columns_reversed_order(
        #[values(LanceFileVersion::Legacy, LanceFileVersion::Stable)]
        data_storage_version: LanceFileVersion,
    ) -> Result<()> {
        use arrow_array::Int64Array;

        let schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("a", DataType::Int32, false).with_metadata(HashMap::from([
                ("comment".to_string(), "identifier".to_string()),
                ("owner".to_string(), "analytics".to_string()),
                ("vendor:annotation".to_string(), "retain".to_string()),
            ])),
            ArrowField::new("b", DataType::Int32, false).with_metadata(HashMap::from([
                ("comment".to_string(), "measurement".to_string()),
                ("owner".to_string(), "analytics".to_string()),
                ("vendor:annotation".to_string(), "retain".to_string()),
            ])),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![1, 2])),
                Arc::new(Int32Array::from(vec![10, 20])),
            ],
        )?;

        let test_dir = TempStrDir::default();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            &test_dir,
            Some(WriteParams {
                data_storage_version: Some(data_storage_version),
                max_rows_per_file: 1,
                ..Default::default()
            }),
        )
        .await?;
        assert_eq!(dataset.fragments().len(), 2);

        dataset
            .alter_columns(&[
                ColumnAlteration::new("b".into()).cast_to(DataType::Int64),
                ColumnAlteration::new("a".into()).cast_to(DataType::Int64),
            ])
            .await?;
        dataset.validate().await?;

        let dataset = Dataset::open(&test_dir).await?;
        for (name, comment) in [("a", "identifier"), ("b", "measurement")] {
            let field = dataset.schema().field(name).unwrap();
            assert_eq!(
                field.metadata.get("comment").map(String::as_str),
                Some(comment),
                "ordinary field metadata missing after cast"
            );
            assert_eq!(
                field.metadata.get("owner").map(String::as_str),
                Some("analytics"),
                "ordinary field metadata missing after cast"
            );
            assert_eq!(
                field.metadata.get("vendor:annotation").map(String::as_str),
                Some("retain"),
                "ordinary field metadata missing after cast"
            );
        }

        let data = dataset.scan().try_into_batch().await?;
        assert_eq!(data["a"].as_ref(), &Int64Array::from(vec![1, 2]));
        assert_eq!(data["b"].as_ref(), &Int64Array::from(vec![10, 20]));

        Ok(())
    }

    #[tokio::test]
    async fn test_cast_column_resets_write_only_metadata() -> Result<()> {
        let batch = record_batch!(("a", Int32, [1, 2]))?;
        let test_dir = TempStrDir::default();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            &test_dir,
            Some(WriteParams {
                max_rows_per_file: 1,
                ..Default::default()
            }),
        )
        .await?;
        assert_eq!(dataset.fragments().len(), 2);

        let original_field_id = {
            let field = &mut Arc::make_mut(&mut dataset.manifest).schema.fields[0];
            let original_field_id = field.id;
            for key in RESET_ON_CAST_METADATA {
                let value = if key == LANCE_FIELD_ID_KEY {
                    original_field_id.to_string()
                } else if key == GENERAL_META_KEY {
                    "on".to_string()
                } else {
                    "reset".to_string()
                };
                field.metadata.insert(key.to_string(), value);
            }
            original_field_id
        };

        dataset
            .alter_columns(&[ColumnAlteration::new("a".into()).cast_to(DataType::Int64)])
            .await?;
        dataset.validate().await?;

        let dataset = Dataset::open(&test_dir).await?;
        let field = dataset.schema().field("a").unwrap();
        assert_eq!(field.data_type(), DataType::Int64);
        assert_ne!(field.id, original_field_id);
        for key in RESET_ON_CAST_METADATA {
            assert!(
                !field.metadata.contains_key(key),
                "{key} must be reset by a cast"
            );
        }
        let data = dataset.scan().try_into_batch().await?;
        assert_eq!(data["a"].as_ref(), &Int64Array::from(vec![1, 2]));
        Ok(())
    }

    #[rstest]
    #[case::legacy_blob_on_field(BLOB_META_KEY, "true", false)]
    #[case::legacy_blob_on_ancestor(BLOB_META_KEY, "true", true)]
    #[case::arrow_extension_on_field(ARROW_EXT_NAME_KEY, "vendor.extension", false)]
    #[case::arrow_extension_on_ancestor(ARROW_EXT_NAME_KEY, "vendor.extension", true)]
    #[case::arrow_extension_metadata(ARROW_EXT_META_KEY, "{}", false)]
    #[case::blob_v2(ARROW_EXT_NAME_KEY, lance_arrow::BLOB_V2_EXT_NAME, false)]
    #[case::unknown_lance("lance:future", "value", false)]
    #[case::unknown_lance_schema("lance-schema:future", "value", false)]
    #[case::unknown_lance_encoding("lance-encoding:future", "value", false)]
    #[case::unknown_arrow("ARROW:future", "value", false)]
    #[tokio::test]
    async fn test_cast_column_rejects_unsafe_reserved_metadata(
        #[case] key: &str,
        #[case] value: &str,
        #[case] on_ancestor: bool,
    ) -> Result<()> {
        let child_field = Arc::new(ArrowField::new("c", DataType::Int32, false));
        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "b",
            DataType::Struct(ArrowFields::from(vec![child_field.clone()])),
            false,
        )]));
        let struct_array = StructArray::try_new(
            ArrowFields::from(vec![child_field]),
            vec![Arc::new(Int32Array::from(vec![1, 2, 3]))],
            None,
        )?;
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(struct_array)])?;
        let test_dir = TempStrDir::default();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], schema),
            &test_dir,
            Some(WriteParams {
                max_rows_per_file: 2,
                ..Default::default()
            }),
        )
        .await?;
        assert_eq!(dataset.fragments().len(), 2);

        let parent = &mut Arc::make_mut(&mut dataset.manifest).schema.fields[0];
        if on_ancestor {
            parent.metadata.insert(key.to_string(), value.to_string());
        } else {
            parent.children[0]
                .metadata
                .insert(key.to_string(), value.to_string());
        }
        let original_schema = dataset.schema().clone();
        let original_fragments = dataset.fragments().to_vec();
        let original_version = dataset.version().version;

        let error = dataset
            .alter_columns(&[ColumnAlteration::new("b.c".into()).cast_to(DataType::Int64)])
            .await
            .expect_err("unsafe reserved metadata must reject the cast");
        assert!(matches!(error, Error::InvalidInput { .. }));
        let message = error.to_string();
        assert!(
            message.contains("Cannot cast column \"b.c\""),
            "unexpected error: {message}"
        );
        assert!(message.contains(key), "unexpected error: {message}");
        assert_eq!(dataset.schema(), &original_schema);
        assert_eq!(dataset.fragments().as_ref(), &original_fragments);
        assert_eq!(dataset.version().version, original_version);

        let reopened = Dataset::open(&test_dir).await?;
        assert_eq!(reopened.version().version, original_version);
        assert_eq!(reopened.scan().try_into_batch().await?, batch);
        Ok(())
    }

    /// Writes `values` as a nullable column "x", one row per fragment.
    async fn write_cast_source(values: ArrayRef, test_dir: &TempStrDir) -> Result<Dataset> {
        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "x",
            values.data_type().clone(),
            true,
        )]));
        let batch = RecordBatch::try_new(schema.clone(), vec![values])?;
        let num_rows = batch.num_rows();
        let dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            test_dir,
            Some(WriteParams {
                max_rows_per_file: 1,
                ..Default::default()
            }),
        )
        .await?;
        assert_eq!(dataset.fragments().len(), num_rows);
        Ok(dataset)
    }

    fn f64_list(values: Vec<Option<Vec<Option<f64>>>>) -> ArrayRef {
        Arc::new(ListArray::from_iter_primitive::<Float64Type, _, _>(values))
    }

    fn dictionary_f64(keys: Vec<i32>, values: Vec<Option<f64>>) -> ArrayRef {
        Arc::new(
            DictionaryArray::<Int32Type>::try_new(
                Int32Array::from(keys),
                Arc::new(Float64Array::from(values)) as ArrayRef,
            )
            .unwrap(),
        )
    }

    fn struct_f64(values: Vec<(Option<f64>, Option<f64>)>) -> ArrayRef {
        Arc::new(StructArray::from(vec![
            (
                Arc::new(ArrowField::new("a", DataType::Float64, true)),
                Arc::new(Float64Array::from_iter(values.iter().map(|v| v.0))) as ArrayRef,
            ),
            (
                Arc::new(ArrowField::new("b", DataType::Float64, true)),
                Arc::new(Float64Array::from_iter(values.iter().map(|v| v.1))) as ArrayRef,
            ),
        ]))
    }

    // The first row is always representable, so the failure comes from a later
    // fragment after earlier ones have been rewritten.
    #[rstest]
    #[case::int_overflow(
        Arc::new(Int64Array::from(vec![1, 1 << 40])),
        DataType::Int32,
        "Can't cast value"
    )]
    #[case::float_overflow(
        Arc::new(Float64Array::from(vec![1.5, 1e300])),
        DataType::Float32,
        "value 1e300 cannot be represented"
    )]
    #[case::half_float_overflow(
        Arc::new(Float32Array::from(vec![1.5, 1e6])),
        DataType::Float16,
        "value 1000000.0 cannot be represented"
    )]
    #[case::nested_float_overflow(
        f64_list(vec![Some(vec![Some(1.5)]), Some(vec![Some(2.0), Some(-1e300)])]),
        DataType::new_list(DataType::Float32, true),
        "value -1e300 cannot be represented"
    )]
    #[case::timestamp_unit(
        Arc::new(TimestampNanosecondArray::from(vec![
            1_000_000_001_000_000_000,
            1_000_000_001_500_000_000,
        ])),
        DataType::Timestamp(TimeUnit::Second, None),
        "value 2001-09-09T01:46:41.500 cannot be represented"
    )]
    #[case::timestamp_to_date(
        Arc::new(TimestampSecondArray::from(vec![0, 6_000])),
        DataType::Date32,
        "value 1970-01-01T01:40:00 cannot be represented"
    )]
    #[case::decimal_scale(
        Arc::new(Decimal128Array::from(vec![100, 125]).with_precision_and_scale(10, 2).unwrap()),
        DataType::Decimal128(10, 0),
        "value 1.25 cannot be represented"
    )]
    #[case::decimal_scale_round_up(
        Arc::new(Decimal128Array::from(vec![100, 250]).with_precision_and_scale(10, 2).unwrap()),
        DataType::Decimal128(10, 0),
        "value 2.50 cannot be represented"
    )]
    #[case::date64_time_of_day(
        Arc::new(Date64Array::from(vec![86_400_000, 86_400_000 + 43_200_000])),
        DataType::Date32,
        "value 1970-01-02T12:00:00 cannot be represented"
    )]
    #[case::dictionary_value(
        dictionary_f64(vec![0, 1], vec![Some(1.5), Some(1e300)]),
        DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Float32)),
        "value 1e300 cannot be represented"
    )]
    #[tokio::test]
    async fn test_cast_column_rejects_unrepresentable_values(
        #[case] values: ArrayRef,
        #[case] to_type: DataType,
        #[case] expected_error: &str,
    ) -> Result<()> {
        let test_dir = TempStrDir::default();
        let mut dataset = write_cast_source(values.clone(), &test_dir).await?;
        let version = dataset.version().version;

        let err = dataset
            .alter_columns(&[ColumnAlteration::new("x".into()).cast_to(to_type)])
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains(expected_error),
            "unexpected error: {err}"
        );

        let dataset = Dataset::open(&test_dir).await?;
        assert_eq!(dataset.version().version, version);
        let data = dataset.scan().try_into_batch().await?;
        assert_eq!(&data["x"], &values);
        Ok(())
    }

    #[rstest]
    #[case::whole_seconds(
        Arc::new(TimestampNanosecondArray::from(vec![
            Some(1_000_000_001_000_000_000),
            None,
        ])),
        DataType::Timestamp(TimeUnit::Second, None)
    )]
    #[case::add_timezone(
        Arc::new(TimestampSecondArray::from(vec![Some(0), Some(1_000_000_001)])),
        DataType::Timestamp(TimeUnit::Millisecond, Some("+07:00".into()))
    )]
    #[case::remove_timezone(
        Arc::new(TimestampSecondArray::from(vec![Some(0), Some(1_000_000_001)]).with_timezone("+07:00")),
        DataType::Timestamp(TimeUnit::Millisecond, None)
    )]
    #[case::midnight_to_date(
        Arc::new(TimestampNanosecondArray::from(vec![Some(0), Some(86_400_000_000_000), None])),
        DataType::Date32
    )]
    #[case::local_midnight_to_date(
        // 2020-01-01T00:00:00+07:00
        Arc::new(TimestampSecondArray::from(vec![1_577_811_600]).with_timezone("+07:00")),
        DataType::Date32
    )]
    #[case::whole_decimal(
        Arc::new(
            Decimal128Array::from(vec![Some(100), Some(-200), None])
                .with_precision_and_scale(10, 2)
                .unwrap()
        ),
        DataType::Decimal128(10, 0)
    )]
    #[case::float_precision(
        Arc::new(Float64Array::from(vec![
            Some(1.5),
            Some(0.1),
            Some(f64::NAN),
            Some(f64::NEG_INFINITY),
            None,
        ])),
        DataType::Float32
    )]
    #[case::nested_float_precision(
        f64_list(vec![Some(vec![Some(0.1), None]), None, Some(vec![Some(1e30)])]),
        DataType::new_list(DataType::Float32, true)
    )]
    #[case::vector_to_half_float(
        Arc::new(
            FixedSizeListArray::try_new_from_values(Float32Array::from(vec![0.1, -2.5, 3.0, 4.0]), 2)
                .unwrap()
        ),
        DataType::FixedSizeList(Arc::new(ArrowField::new("item", DataType::Float16, true)), 2)
    )]
    #[case::date64_whole_days(
        Arc::new(Date64Array::from(vec![Some(0), Some(86_400_000), None])),
        DataType::Date32
    )]
    // Only the values of the referenced entries are checked.
    #[case::dictionary_value(
        dictionary_f64(vec![0, 1], vec![Some(1.5), Some(2.5)]),
        DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Float32))
    )]
    #[case::dictionary_unused_value(
        dictionary_f64(vec![0, 2], vec![Some(1.5), Some(1e300), Some(2.5)]),
        DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Float32))
    )]
    #[tokio::test]
    async fn test_cast_column_keeps_representable_values(
        #[case] values: ArrayRef,
        #[case] to_type: DataType,
    ) -> Result<()> {
        let test_dir = TempStrDir::default();
        let mut dataset = write_cast_source(values.clone(), &test_dir).await?;

        dataset
            .alter_columns(&[ColumnAlteration::new("x".into()).cast_to(to_type.clone())])
            .await?;
        dataset.validate().await?;

        let data = dataset.scan().try_into_batch().await?;
        assert_eq!(data["x"].data_type(), &to_type);
        assert_eq!(&data["x"], &arrow_cast::cast(&values, &to_type)?);
        Ok(())
    }

    /// A fixed size list keeps the items of a null slot, but a reader cannot
    /// observe them, so they must not fail the cast. They are kept only when
    /// the null slot shares a fragment with another row.
    #[tokio::test]
    async fn test_cast_column_ignores_items_of_a_null_list_slot() -> Result<()> {
        let values = Arc::new(
            FixedSizeListArray::try_new(
                Arc::new(ArrowField::new("item", DataType::Float64, true)),
                2,
                Arc::new(Float64Array::from(vec![1e300, 0.5, 1.5, 2.5])) as ArrayRef,
                Some(NullBuffer::from(vec![false, true])),
            )
            .unwrap(),
        ) as ArrayRef;
        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "x",
            values.data_type().clone(),
            true,
        )]));
        let batch = RecordBatch::try_new(schema.clone(), vec![values.clone()])?;
        let test_dir = TempStrDir::default();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            &test_dir,
            None,
        )
        .await?;
        let to_type = DataType::FixedSizeList(
            Arc::new(ArrowField::new("item", DataType::Float32, true)),
            2,
        );

        dataset
            .alter_columns(&[ColumnAlteration::new("x".into()).cast_to(to_type.clone())])
            .await?;
        dataset.validate().await?;

        let dataset = Dataset::open(&test_dir).await?;
        let data = dataset.scan().try_into_batch().await?;
        assert_eq!(data["x"].data_type(), &to_type);
        assert!(data["x"].is_null(0));
        assert_eq!(
            arrow_cast::display::array_value_to_string(&data["x"], 1)?,
            "[1.5, 2.5]"
        );
        Ok(())
    }

    /// A sliced list keeps the items outside its window, but a reader cannot
    /// observe them, so they must not fail the cast. `alter_columns` reads
    /// whole batches, so this guards the check itself rather than a dataset.
    #[test]
    fn test_cast_column_ignores_list_items_outside_the_slice() -> Result<()> {
        let list = ListArray::from_iter_primitive::<Float64Type, _, _>(vec![
            Some(vec![Some(1e300), Some(9.0)]),
            Some(vec![Some(1.5)]),
        ]);
        let sliced: ArrayRef = Arc::new(list.slice(1, 1));
        let to_type = DataType::new_list(DataType::Float32, true);

        let casted = cast::cast_column("x", &sliced, &to_type)?;
        assert_eq!(&casted, &arrow_cast::cast(&sliced, &to_type)?);
        assert_eq!(
            arrow_cast::display::array_value_to_string(&casted, 0)?,
            "[1.5]"
        );
        Ok(())
    }

    /// Casting a nested field casts its struct wrapper. The sibling keeps its
    /// type and its values.
    #[tokio::test]
    async fn test_cast_column_casts_one_struct_field() -> Result<()> {
        let test_dir = TempStrDir::default();
        let values = struct_f64(vec![(Some(1.5), Some(0.1)), (Some(2.5), Some(0.2))]);
        let mut dataset = write_cast_source(values.clone(), &test_dir).await?;

        dataset
            .alter_columns(&[ColumnAlteration::new("x.a".into()).cast_to(DataType::Float32)])
            .await?;
        dataset.validate().await?;

        let data = dataset.scan().try_into_batch().await?;
        let struct_array = data["x"].as_struct();
        assert_eq!(
            struct_array.data_type(),
            &DataType::Struct(
                vec![
                    Arc::new(ArrowField::new("a", DataType::Float32, true)),
                    Arc::new(ArrowField::new("b", DataType::Float64, true)),
                ]
                .into()
            )
        );
        assert_eq!(
            struct_array.column(0),
            &arrow_cast::cast(values.as_struct().column(0), &DataType::Float32)?
        );
        assert_eq!(struct_array.column(1), values.as_struct().column(1));
        Ok(())
    }

    /// Casting two children in one call casts one struct holding both, so the
    /// later child is checked too, and a failure leaves the table untouched.
    #[tokio::test]
    async fn test_cast_column_casts_struct_siblings() -> Result<()> {
        let siblings = [
            ColumnAlteration::new("x.a".into()).cast_to(DataType::Float32),
            ColumnAlteration::new("x.b".into()).cast_to(DataType::Float32),
        ];

        let test_dir = TempStrDir::default();
        let values = struct_f64(vec![(Some(1.5), Some(5.0)), (Some(2.5), Some(1e300))]);
        let mut dataset = write_cast_source(values.clone(), &test_dir).await?;
        let version = dataset.version().version;

        let err = dataset.alter_columns(&siblings).await.unwrap_err();
        assert!(
            err.to_string()
                .contains("value 1e300 cannot be represented"),
            "unexpected error: {err}"
        );
        let dataset = Dataset::open(&test_dir).await?;
        assert_eq!(dataset.version().version, version);
        assert_eq!(&dataset.scan().try_into_batch().await?["x"], &values);

        let test_dir = TempStrDir::default();
        let values = struct_f64(vec![(Some(1.5), Some(0.5)), (Some(2.5), Some(3.5))]);
        let mut dataset = write_cast_source(values.clone(), &test_dir).await?;
        dataset.alter_columns(&siblings).await?;
        dataset.validate().await?;

        let data = dataset.scan().try_into_batch().await?;
        let struct_array = data["x"].as_struct();
        assert_eq!(
            struct_array.data_type(),
            &DataType::Struct(
                vec![
                    Arc::new(ArrowField::new("a", DataType::Float32, true)),
                    Arc::new(ArrowField::new("b", DataType::Float32, true)),
                ]
                .into()
            )
        );
        for (child, original) in struct_array
            .columns()
            .iter()
            .zip(values.as_struct().columns())
        {
            assert_eq!(child, &arrow_cast::cast(original, &DataType::Float32)?);
        }
        Ok(())
    }

    #[rstest]
    #[case::rename(ColumnAlteration::new("v".into()).rename("w".into()))]
    #[case::nullability(ColumnAlteration::new("v".into()).set_nullable(true))]
    #[case::cast(ColumnAlteration::new("v".into()).cast_to(DataType::Utf8))]
    #[tokio::test]
    async fn test_cast_then_alter_same_column(
        #[case] mut following: ColumnAlteration,
        #[values(false, true)] is_nested: bool,
    ) -> Result<()> {
        let values = record_batch!(("v", Utf8, [Some("x"), None]))?;
        let batch = if is_nested {
            following.path = "b.v".into();
            RecordBatch::try_from_iter(vec![(
                "b",
                Arc::new(StructArray::from(values)) as ArrayRef,
            )])?
        } else {
            values
        };
        let path = following.path.clone();
        let test_dir = TempStrDir::default();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            &test_dir,
            Some(WriteParams {
                max_rows_per_file: 1,
                ..Default::default()
            }),
        )
        .await?;
        assert_eq!(dataset.fragments().len(), 2);
        let original_schema = dataset.schema().clone();
        let original_fragments = dataset.fragments().to_vec();
        let original_version = dataset.version().version;

        let error = dataset
            .alter_columns(&[
                ColumnAlteration::new(path.clone()).cast_to(DataType::LargeUtf8),
                following,
            ])
            .await
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains(&format!("Column \"{path}\"")));
        assert!(error.to_string().contains("earlier type change"));
        assert_eq!(dataset.schema(), &original_schema);
        assert_eq!(dataset.fragments().as_ref(), &original_fragments);
        assert_eq!(dataset.version().version, original_version);

        let dataset = Dataset::open(&test_dir).await?;
        assert_eq!(dataset.schema(), &original_schema);
        assert_eq!(dataset.fragments().as_ref(), &original_fragments);
        assert_eq!(dataset.version().version, original_version);
        assert_eq!(dataset.scan().try_into_batch().await?, batch);
        dataset.validate().await?;
        Ok(())
    }

    #[rstest]
    #[case::combined(vec![vec![
        ColumnAlteration::new("v".into())
            .cast_to(DataType::LargeUtf8)
            .rename("w".into()),
    ]])]
    #[case::rename_then_cast(vec![vec![
        ColumnAlteration::new("v".into()).rename("w".into()),
        ColumnAlteration::new("v".into()).cast_to(DataType::LargeUtf8),
    ]])]
    #[case::separate_calls(vec![
        vec![ColumnAlteration::new("v".into()).cast_to(DataType::LargeUtf8)],
        vec![ColumnAlteration::new("v".into()).rename("w".into())],
    ])]
    #[tokio::test]
    async fn test_cast_and_rename_same_column(
        #[case] calls: Vec<Vec<ColumnAlteration>>,
    ) -> Result<()> {
        let batch = record_batch!(("v", Utf8, [Some("x"), None]))?;
        let test_dir = TempStrDir::default();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            &test_dir,
            Some(WriteParams {
                max_rows_per_file: 1,
                ..Default::default()
            }),
        )
        .await?;
        assert_eq!(dataset.fragments().len(), 2);

        for alterations in &calls {
            dataset.alter_columns(alterations).await?;
        }

        let dataset = Dataset::open(&test_dir).await?;
        let expected = record_batch!(("w", LargeUtf8, [Some("x"), None]))?;
        assert_eq!(dataset.version().version, 1 + calls.len() as u64);
        assert_eq!(dataset.scan().try_into_batch().await?, expected);
        dataset.validate().await?;
        Ok(())
    }

    #[rstest]
    #[tokio::test]
    async fn test_cast_nested_column(
        #[values(
            LanceFileVersion::Legacy,
            LanceFileVersion::V2_0,
            LanceFileVersion::V2_1,
            LanceFileVersion::Stable
        )]
        data_storage_version: LanceFileVersion,
    ) -> Result<()> {
        use arrow_array::{Int64Array, cast::AsArray};

        let child_metadata = HashMap::from([
            ("comment".to_string(), "nested identifier".to_string()),
            ("vendor:annotation".to_string(), "retain".to_string()),
        ]);
        let child_field = Arc::new(
            ArrowField::new("c", DataType::Int32, false).with_metadata(child_metadata.clone()),
        );
        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "b",
            DataType::Struct(ArrowFields::from(vec![child_field.clone()])),
            false,
        )]));
        let struct_array = StructArray::try_new(
            ArrowFields::from(vec![child_field]),
            vec![Arc::new(Int32Array::from(vec![1, 2, 3]))],
            None,
        )?;
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(struct_array)])?;

        let test_dir = TempStrDir::default();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            &test_dir,
            Some(WriteParams {
                data_storage_version: Some(data_storage_version),
                max_rows_per_file: 2,
                ..Default::default()
            }),
        )
        .await?;
        assert_eq!(dataset.fragments().len(), 2);

        dataset
            .alter_columns(&[ColumnAlteration::new("b.c".into()).cast_to(DataType::Int64)])
            .await?;
        dataset.validate().await?;

        let expected_schema = ArrowSchema::new(vec![ArrowField::new(
            "b",
            DataType::Struct(ArrowFields::from(vec![
                ArrowField::new("c", DataType::Int64, false).with_metadata(child_metadata),
            ])),
            false,
        )]);
        assert_eq!(&ArrowSchema::from(dataset.schema()), &expected_schema);

        let data = dataset.scan().try_into_batch().await?;
        let struct_array = data["b"].as_struct();
        assert_eq!(
            struct_array.column_by_name("c").unwrap().as_ref(),
            &Int64Array::from(vec![1, 2, 3])
        );

        Ok(())
    }

    #[rstest]
    #[case::v2_0(LanceFileVersion::V2_0)]
    #[case::v2_1(LanceFileVersion::V2_1)]
    #[case::stable(LanceFileVersion::Stable)]
    #[tokio::test]
    async fn test_cast_nested_column_with_siblings(
        #[case] data_storage_version: LanceFileVersion,
    ) -> Result<()> {
        let children = record_batch!(
            ("c", Int32, [Some(1), None, Some(3)]),
            ("d", Int32, [10, 20, 30])
        )?;
        let batch = RecordBatch::try_from_iter(vec![
            ("b", Arc::new(StructArray::from(children)) as ArrayRef),
            (
                "created_at",
                Arc::new(Int32Array::from(vec![1, 2, 3])) as ArrayRef,
            ),
        ])?;
        let test_dir = TempStrDir::default();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            &test_dir,
            Some(WriteParams {
                data_storage_version: Some(data_storage_version),
                max_rows_per_file: 2,
                ..Default::default()
            }),
        )
        .await?;
        assert_eq!(dataset.fragments().len(), 2);
        dataset
            .alter_columns(&[ColumnAlteration::new("b.c".into()).cast_to(DataType::Int64)])
            .await?;

        let children = record_batch!(
            ("c", Int64, [Some(1), None, Some(3)]),
            ("d", Int32, [10, 20, 30])
        )?;
        let expected = RecordBatch::try_from_iter(vec![
            ("b", Arc::new(StructArray::from(children)) as ArrayRef),
            ("created_at", batch["created_at"].clone()),
        ])?;
        let mut dataset = Dataset::open(&test_dir).await?;
        assert_eq!(dataset.scan().try_into_batch().await?, expected);
        dataset.validate().await?;

        let metrics = compact_files(&mut dataset, Default::default(), None).await?;
        assert_eq!(metrics.fragments_removed, 2);
        assert_eq!(metrics.fragments_added, 1);
        assert_eq!(dataset.scan().try_into_batch().await?, expected);
        dataset.validate().await?;
        Ok(())
    }

    /// Casting a struct child inside a list leaves its siblings in the original file,
    /// where reading them still needs the list and struct headers.
    #[rstest]
    #[tokio::test]
    async fn test_cast_list_struct_child_with_siblings(
        #[values(
            LanceFileVersion::V2_0,
            LanceFileVersion::V2_1,
            LanceFileVersion::Stable
        )]
        data_storage_version: LanceFileVersion,
        #[values(false, true)] large: bool,
        #[values(false, true)] in_struct: bool,
    ) -> Result<()> {
        // Three rows: two items, null and one item.
        let table = |c: ArrayRef| -> Result<RecordBatch> {
            let d = Arc::new(StringArray::from(vec![Some("x"), None, Some("z")])) as ArrayRef;
            let items = Arc::new(StructArray::from(RecordBatch::try_from_iter([
                ("c", c),
                ("d", d),
            ])?));
            let item = Arc::new(ArrowField::new("item", items.data_type().clone(), true));
            let nulls = Some(vec![true, false, true].into());
            let list: ArrayRef = if large {
                let offsets = OffsetBuffer::from_lengths([2, 0, 1]);
                Arc::new(arrow_array::LargeListArray::new(
                    item, offsets, items, nulls,
                ))
            } else {
                let offsets = OffsetBuffer::from_lengths([2, 0, 1]);
                Arc::new(ListArray::new(item, offsets, items, nulls))
            };
            let column = if in_struct {
                Arc::new(StructArray::from(RecordBatch::try_from_iter([(
                    "l", list,
                )])?))
            } else {
                list
            };
            let after = Arc::new(Int32Array::from(vec![1, 2, 3])) as ArrayRef;
            Ok(RecordBatch::try_from_iter_with_nullable([
                ("b", column, true),
                ("after", after, true),
            ])?)
        };
        let batch = table(Arc::new(Int32Array::from(vec![Some(1), None, Some(3)])))?;
        let expected = table(Arc::new(Int64Array::from(vec![Some(1), None, Some(3)])))?;

        let test_dir = TempStrDir::default();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            &test_dir,
            Some(WriteParams {
                data_storage_version: Some(data_storage_version),
                max_rows_per_file: 2,
                ..Default::default()
            }),
        )
        .await?;
        let path = if in_struct { "b.l.item.c" } else { "b.item.c" };
        dataset
            .alter_columns(&[ColumnAlteration::new(path.into()).cast_to(DataType::Int64)])
            .await?;

        let mut dataset = Dataset::open(&test_dir).await?;
        assert_eq!(dataset.scan().try_into_batch().await?, expected);
        dataset.validate().await?;

        let metrics = compact_files(&mut dataset, Default::default(), None).await?;
        assert_eq!(metrics.fragments_removed, 2);
        assert_eq!(dataset.scan().try_into_batch().await?, expected);
        Ok(())
    }

    #[rstest]
    #[tokio::test]
    async fn test_cast_nested_columns_with_swapped_names(
        #[values(LanceFileVersion::V2_0, LanceFileVersion::Stable)]
        data_storage_version: LanceFileVersion,
        #[values(false, true)] reverse_alterations: bool,
    ) -> Result<()> {
        let children = record_batch!(
            ("first", Int32, [Some(12), None, Some(34)]),
            ("second", Int32, [Some(98), Some(76), None]),
            ("untouched", Int32, [1, 2, 3])
        )?;
        let batch = RecordBatch::try_from_iter(vec![(
            "parent",
            Arc::new(StructArray::from(children)) as ArrayRef,
        )])?;
        let test_dir = TempStrDir::default();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            &test_dir,
            Some(WriteParams {
                data_storage_version: Some(data_storage_version),
                max_rows_per_file: 2,
                ..Default::default()
            }),
        )
        .await?;
        assert_eq!(dataset.fragments().len(), 2);

        let mut alterations = [
            ColumnAlteration::new("parent.first".into())
                .rename("second".into())
                .cast_to(DataType::Int64),
            ColumnAlteration::new("parent.second".into())
                .rename("first".into())
                .cast_to(DataType::Int64),
        ];
        if reverse_alterations {
            alterations.reverse();
        }
        dataset.alter_columns(&alterations).await?;

        let expected = record_batch!(
            ("second", Int64, [Some(12), None, Some(34)]),
            ("first", Int64, [Some(98), Some(76), None]),
            ("untouched", Int32, [1, 2, 3])
        )?;
        let expected = RecordBatch::try_from_iter(vec![(
            "parent",
            Arc::new(StructArray::from(expected)) as ArrayRef,
        )])?;
        let dataset = Dataset::open(&test_dir).await?;
        assert_eq!(dataset.version().version, 2);
        assert_eq!(dataset.scan().try_into_batch().await?, expected);
        dataset.validate().await?;
        Ok(())
    }

    /// A cast inside a list stores no items for rows that were already deleted, while the
    /// original file still has them.
    #[rstest]
    #[tokio::test]
    async fn test_cast_list_struct_child_after_delete(
        #[values(LanceFileVersion::V2_1, LanceFileVersion::Stable)]
        data_storage_version: LanceFileVersion,
        #[values(false, true)] enable_stable_row_ids: bool,
        #[values(false, true)] update: bool,
    ) -> Result<()> {
        // Row `i` holds `i + 1` items.
        let table = |c: DataType| -> Result<RecordBatch> {
            let ids = Arc::new(Int32Array::from_iter_values(0..6)) as ArrayRef;
            let values = (0..6).flat_map(|row| vec![row; row as usize + 1]);
            let values = Arc::new(Int32Array::from_iter_values(values)) as ArrayRef;
            let items = Arc::new(StructArray::from(RecordBatch::try_from_iter([
                ("c", arrow_cast::cast(&values, &c)?),
                ("d", values),
            ])?));
            let item = Arc::new(ArrowField::new("item", items.data_type().clone(), true));
            let list = ListArray::new(item, OffsetBuffer::from_lengths(1..=6), items, None);
            let list = Arc::new(list) as ArrayRef;
            Ok(RecordBatch::try_from_iter_with_nullable([
                ("id", ids, true),
                ("l", list, true),
            ])?)
        };
        let batch = table(DataType::Int32)?;
        let mut dataset = InsertBuilder::new("memory://")
            .with_params(&WriteParams {
                data_storage_version: Some(data_storage_version),
                enable_stable_row_ids,
                ..Default::default()
            })
            .execute(vec![batch])
            .await?;
        let mut live = if update {
            // Moves rows 1 and 4 to a new fragment and deletes them from the first one.
            dataset = crate::dataset::UpdateBuilder::new(Arc::new(dataset))
                .update_where("id = 1 OR id = 4")?
                .set("id", "id")?
                .build()?
                .execute()
                .await?
                .new_dataset
                .as_ref()
                .clone();
            vec![0, 2, 3, 5, 1, 4]
        } else {
            dataset.delete("id = 1 OR id = 4").await?;
            vec![0, 2, 3, 5]
        };
        dataset
            .alter_columns(&[ColumnAlteration::new("l.item.c".into()).cast_to(DataType::Int64)])
            .await?;

        let table = table(DataType::Int64)?;
        let expected = arrow::compute::take_record_batch(&table, &UInt32Array::from(live.clone()))?;
        assert_eq!(dataset.scan().try_into_batch().await?, expected);
        let filtered = dataset.scan().filter("id >= 0")?.try_into_batch().await?;
        assert_eq!(filtered, expected);

        let mut scan = dataset.scan();
        scan.with_row_id().include_deleted_rows();
        let all = scan.try_into_batch().await?;
        assert_eq!(all.num_rows(), if update { 8 } else { 6 });
        let is_live = arrow::compute::is_not_null(&all["_rowid"])?;
        let all = arrow::compute::filter_record_batch(&all, &is_live)?;
        assert_eq!(all.project(&[0, 1])?, expected);

        // A row deleted after the cast has its items in both files and keeps them.
        dataset.delete("id = 2").await?;
        let mut scan = dataset.scan();
        scan.with_row_id().include_deleted_rows();
        let all = scan.try_into_batch().await?.project(&[0, 1])?;
        assert_eq!(all.slice(2, 1), table.slice(2, 1));

        live.retain(|row| *row != 2);
        let expected = arrow::compute::take_record_batch(&table, &UInt32Array::from(live))?;
        let options = CompactionOptions {
            materialize_deletions_threshold: 0.0,
            ..Default::default()
        };
        compact_files(&mut dataset, options, None).await?;
        assert_eq!(dataset.count_deleted_rows().await?, 0);
        assert_eq!(dataset.scan().try_into_batch().await?, expected);
        Ok(())
    }

    /// Casting one field of a struct leaves the lists beside it in a single file, so a
    /// deleted row keeps their items.
    #[rstest]
    #[tokio::test]
    async fn test_cast_beside_list_keeps_deleted_items(
        #[values(LanceFileVersion::V2_1, LanceFileVersion::Stable)]
        data_storage_version: LanceFileVersion,
        #[values(false, true)] delete_first: bool,
    ) -> Result<()> {
        let items = ListArray::from_iter_primitive::<Int32Type, _, _>(
            (0..3).map(|row| Some(vec![Some(row); row as usize + 1])),
        );
        let items = Arc::new(items) as ArrayRef;
        let tags = Arc::new(Int32Array::from_iter_values(0..3)) as ArrayRef;
        let s = StructArray::from(RecordBatch::try_from_iter_with_nullable([
            ("tag", tags.clone(), true),
            ("items", items.clone(), true),
        ])?);
        let s = Arc::new(s) as ArrayRef;
        let batch = RecordBatch::try_from_iter_with_nullable([("id", tags, true), ("s", s, true)])?;
        let mut dataset = InsertBuilder::new("memory://")
            .with_params(&WriteParams {
                data_storage_version: Some(data_storage_version),
                ..Default::default()
            })
            .execute(vec![batch])
            .await?;

        if delete_first {
            dataset.delete("id = 1").await?;
        }
        dataset
            .alter_columns(&[ColumnAlteration::new("s.tag".into()).cast_to(DataType::Int64)])
            .await?;
        if !delete_first {
            dataset.delete("id = 1").await?;
        }

        let mut scan = dataset.scan();
        scan.with_row_id().include_deleted_rows();
        let all = scan.try_into_batch().await?;
        assert_eq!(all["_rowid"].null_count(), 1);
        assert_eq!(&all["s"].as_struct()["items"], &items);
        Ok(())
    }

    #[rstest]
    #[case::list("list")]
    #[case::large_list("large")]
    #[case::fixed_size_list("fixed")]
    #[tokio::test]
    async fn test_cast_list_struct_columns_with_swapped_names(#[case] layout: &str) -> Result<()> {
        let wrap = |children: RecordBatch| -> ArrayRef {
            let item = Arc::new(ArrowField::new(
                "item",
                DataType::Struct(children.schema().fields().clone()),
                true,
            ));
            let values: ArrayRef = Arc::new(StructArray::from(children));
            let nulls = Some(arrow_buffer::NullBuffer::from(vec![true, false, true]));
            match layout {
                "list" => Arc::new(ListArray::new(
                    item,
                    OffsetBuffer::from_lengths([2, 0, 1]),
                    values,
                    nulls,
                )),
                "large" => Arc::new(arrow_array::LargeListArray::new(
                    item,
                    OffsetBuffer::from_lengths([2, 0, 1]),
                    values,
                    nulls,
                )),
                "fixed" => Arc::new(FixedSizeListArray::new(item, 1, values, nulls)),
                _ => unreachable!(),
            }
        };
        let children = record_batch!(
            ("first", Int32, [Some(12), Some(34), None]),
            ("second", Int32, [Some(98), None, Some(76)]),
            ("untouched", Int32, [1, 2, 3])
        )?;
        let batch = RecordBatch::try_from_iter([("parent", wrap(children))])?;
        let test_dir = TempStrDir::default();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            &test_dir,
            Some(WriteParams {
                data_storage_version: Some(LanceFileVersion::Stable),
                max_rows_per_file: 2,
                ..Default::default()
            }),
        )
        .await?;
        dataset
            .alter_columns(&[
                ColumnAlteration::new("parent.item.second".into())
                    .rename("first".into())
                    .cast_to(DataType::Int64),
                ColumnAlteration::new("parent.item.first".into())
                    .rename("second".into())
                    .cast_to(DataType::Int64),
            ])
            .await?;
        let expected = record_batch!(
            ("second", Int64, [Some(12), Some(34), None]),
            ("first", Int64, [Some(98), None, Some(76)]),
            ("untouched", Int32, [1, 2, 3])
        )?;
        let expected = RecordBatch::try_from_iter([("parent", wrap(expected))])?;
        let dataset = Dataset::open(&test_dir).await?;
        assert_eq!(dataset.version().version, 2);
        assert_eq!(dataset.scan().try_into_batch().await?, expected);
        dataset.validate().await?;
        Ok(())
    }

    #[rstest]
    #[case::two_fragments(false)]
    #[case::delete_middle_row(true)]
    #[tokio::test]
    async fn test_cast_one_fixed_size_list_struct_child(
        #[case] delete_middle_row: bool,
    ) -> Result<()> {
        let make_batch = |a_col: ArrayRef,
                          a_type: DataType,
                          b_vals: Vec<i32>,
                          ids: Vec<i32>,
                          list_nulls: Vec<bool>,
                          item_nulls: Option<Vec<bool>>,
                          child_nullable: bool|
         -> Result<RecordBatch> {
            let fields = ArrowFields::from(vec![
                ArrowField::new("a", a_type, child_nullable),
                ArrowField::new("b", DataType::Int32, child_nullable),
            ]);
            let values: ArrayRef = Arc::new(StructArray::new(
                fields.clone(),
                vec![a_col, Arc::new(Int32Array::from(b_vals))],
                item_nulls.map(NullBuffer::from),
            ));
            let item = Arc::new(ArrowField::new("item", DataType::Struct(fields), true));
            let v: ArrayRef = Arc::new(FixedSizeListArray::new(
                item,
                2,
                values,
                Some(NullBuffer::from(list_nulls)),
            ));
            let schema = Arc::new(ArrowSchema::new(vec![
                ArrowField::new("id", DataType::Int32, false),
                ArrowField::new("v", v.data_type().clone(), true),
            ]));
            Ok(RecordBatch::try_new(
                schema,
                vec![Arc::new(Int32Array::from(ids)), v],
            )?)
        };

        let (batch, expected, max_rows_per_file) = if delete_middle_row {
            // Non-nullable children with a null first live row: casting copies
            // the first live row into the deleted slot, so the new file holds a
            // null row where the old file holds a valid row.
            let initial = make_batch(
                Arc::new(Int32Array::from(vec![0, 0, 1, 2, 3, 4, 5, 6])),
                DataType::Int32,
                vec![0, 0, 10, 20, 30, 40, 50, 60],
                vec![0, 1, 2, 3],
                vec![false, true, true, true],
                None,
                false,
            )?;
            let expected = make_batch(
                Arc::new(Int64Array::from(vec![0, 0, 1, 2, 5, 6])),
                DataType::Int64,
                vec![0, 0, 10, 20, 50, 60],
                vec![0, 1, 3],
                vec![false, true, true],
                None,
                false,
            )?;
            (initial, expected, 4)
        } else {
            let initial = make_batch(
                Arc::new(Int32Array::from(vec![
                    Some(1),
                    None,
                    Some(3),
                    Some(4),
                    Some(5),
                    Some(6),
                    Some(7),
                    Some(8),
                ])),
                DataType::Int32,
                vec![10, 20, 30, 40, 50, 60, 70, 80],
                vec![0, 1, 2, 3],
                vec![true, false, true, true],
                Some(vec![true, true, true, true, false, true, true, true]),
                true,
            )?;
            let expected = make_batch(
                Arc::new(Int64Array::from(vec![
                    Some(1),
                    None,
                    Some(3),
                    Some(4),
                    Some(5),
                    Some(6),
                    Some(7),
                    Some(8),
                ])),
                DataType::Int64,
                vec![10, 20, 30, 40, 50, 60, 70, 80],
                vec![0, 1, 2, 3],
                vec![true, false, true, true],
                Some(vec![true, true, true, true, false, true, true, true]),
                true,
            )?;
            (initial, expected, 2)
        };

        let test_dir = TempStrDir::default();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            &test_dir,
            Some(WriteParams {
                data_storage_version: Some(LanceFileVersion::Stable),
                max_rows_per_file,
                ..Default::default()
            }),
        )
        .await?;
        if delete_middle_row {
            dataset.delete("id = 2").await?;
        } else {
            assert_eq!(dataset.get_fragments().len(), 2);
        }

        dataset
            .alter_columns(&[ColumnAlteration::new("v.item.a".into()).cast_to(DataType::Int64)])
            .await?;

        let mut dataset = Dataset::open(&test_dir).await?;
        assert_eq!(dataset.scan().try_into_batch().await?, expected);
        let row_indices = (0..expected.num_rows() as u64).collect::<Vec<_>>();
        assert_eq!(
            dataset.take(&row_indices, dataset.schema().clone()).await?,
            expected
        );
        dataset.validate().await?;

        let metrics = compact_files(&mut dataset, Default::default(), None).await?;
        if !delete_middle_row {
            assert_eq!(metrics.fragments_removed, 2);
            assert_eq!(metrics.fragments_added, 1);
        }
        assert_eq!(dataset.scan().try_into_batch().await?, expected);
        dataset.validate().await?;
        Ok(())
    }

    #[rstest]
    #[tokio::test]
    async fn test_add_columns_reader_non_nullable_fixed_size_list_under_nullable_struct_compacts(
        #[values(false, true)] enable_stable_row_ids: bool,
        #[values(false, true)] values_nullable: bool,
    ) -> Result<()> {
        let make_column = |child: &str, rows: usize| -> ArrayRef {
            let items: ArrayRef = Arc::new(StructArray::new(
                ArrowFields::from(vec![ArrowField::new(child, DataType::Int32, false)]),
                vec![Arc::new(Int32Array::from(
                    (0..(rows * 2) as i32).collect::<Vec<_>>(),
                ))],
                None,
            ));
            let item = Arc::new(ArrowField::new("item", items.data_type().clone(), true));
            let nulls = Some(NullBuffer::from(
                (0..rows).map(|row| row != 0).collect::<Vec<_>>(),
            ));
            let list: ArrayRef = Arc::new(FixedSizeListArray::new(item, 2, items, nulls.clone()));
            Arc::new(StructArray::new(
                ArrowFields::from(vec![ArrowField::new(
                    "values",
                    list.data_type().clone(),
                    values_nullable,
                )]),
                vec![list],
                nulls,
            ))
        };

        let test_dir = TempStrDir::default();
        let batch = RecordBatch::try_from_iter([
            (
                "id",
                Arc::new(Int32Array::from(vec![0, 1, 2, 3])) as ArrayRef,
            ),
            ("v", make_column("b", 4)),
        ])?;
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            test_dir.as_str(),
            Some(WriteParams {
                enable_stable_row_ids,
                ..Default::default()
            }),
        )
        .await?;
        dataset.delete("id = 2").await?;

        let added = RecordBatch::try_from_iter([("v", make_column("a", 3))])?;
        let added_schema = added.schema();
        dataset
            .add_columns(
                NewColumnTransform::Reader(Box::new(RecordBatchIterator::new(
                    [Ok(added)],
                    added_schema,
                ))),
                None,
                None,
            )
            .await?;

        let scanned = dataset.scan().try_into_batch().await?;
        assert_eq!(scanned.num_rows(), 3);
        assert!(dataset.schema().field("v.values.item.a").is_some());

        let filtered = dataset.scan().filter("id >= 0")?.try_into_batch().await?;
        assert_eq!(filtered.num_rows(), 3);

        let mut scan_deleted = dataset.scan();
        scan_deleted.with_row_id().include_deleted_rows();
        let with_deleted = scan_deleted.try_into_batch().await?;
        assert_eq!(with_deleted.num_rows(), 4);
        let deleted_ids = with_deleted
            .column_by_name("id")
            .unwrap()
            .as_primitive::<Int32Type>();
        let deleted_v = with_deleted.column_by_name("v").unwrap().as_struct();
        let deleted_row = (0..4).find(|&row| deleted_ids.value(row) == 2).unwrap();
        assert!(deleted_v.is_null(deleted_row));

        compact_files(
            &mut dataset,
            CompactionOptions {
                materialize_deletions_threshold: 0.0,
                ..Default::default()
            },
            None,
        )
        .await?;

        let compacted = dataset.scan().try_into_batch().await?;
        assert_eq!(compacted.num_rows(), 3);
        let ids = compacted
            .column_by_name("id")
            .unwrap()
            .as_primitive::<Int32Type>();
        assert_eq!(ids.values().as_ref(), &[0, 1, 3]);
        let v = compacted.column_by_name("v").unwrap().as_struct();
        assert!(v.is_null(0));
        assert!(v.is_valid(1));
        assert!(v.is_valid(2));
        let values = v.column_by_name("values").unwrap().as_fixed_size_list();
        let items = values.values().as_struct();
        let b_vals = items
            .column_by_name("b")
            .unwrap()
            .as_primitive::<Int32Type>();
        let a_vals = items
            .column_by_name("a")
            .unwrap()
            .as_primitive::<Int32Type>();
        assert_eq!(&b_vals.values()[2..6], &[2, 3, 6, 7]);
        assert_eq!(&a_vals.values()[2..6], &[2, 3, 4, 5]);
        dataset.validate().await?;
        Ok(())
    }

    async fn list_element_schema_dataset() -> Result<Dataset> {
        let values = record_batch!(
            ("age", Int32, [25, 35, 40, 28]),
            ("city", Utf8, ["a", "b", "c", "d"])
        )?;
        let item = Arc::new(ArrowField::new(
            "item",
            DataType::Struct(values.schema().fields().clone()),
            true,
        ));
        let people = ListArray::new(
            item,
            OffsetBuffer::from_lengths([1, 1, 1, 1]),
            Arc::new(StructArray::from(values)),
            None,
        );
        let batch = RecordBatch::try_from_iter(vec![
            (
                "id",
                Arc::new(Int32Array::from(vec![1, 2, 3, 4])) as ArrayRef,
            ),
            ("people", Arc::new(people) as ArrayRef),
        ])?;
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            "memory://",
            Some(WriteParams {
                max_rows_per_file: 2,
                data_storage_version: Some(LanceFileVersion::Stable),
                ..Default::default()
            }),
        )
        .await?;
        assert_eq!(dataset.fragments().len(), 2);
        dataset
            .create_index(
                &["people"],
                IndexType::Scalar,
                Some("people_age".to_string()),
                &ScalarIndexParams::new("listelement".to_string())
                    .with_params(&serde_json::json!({"keys": ["age"]})),
                false,
            )
            .await?;
        Ok(dataset)
    }

    #[tokio::test]
    async fn test_cast_list_element_indexed_key_requires_drop() -> Result<()> {
        let mut dataset = list_element_schema_dataset().await?;
        let version = dataset.version().version;
        let schema = dataset.schema().clone();
        let indices = load_all_indices(&dataset).await?;
        let cast = ColumnAlteration::new("people.item.age".to_string()).cast_to(DataType::Int64);
        let error = dataset
            .alter_columns(std::slice::from_ref(&cast))
            .await
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(error.to_string().contains("age"), "{error}");
        assert!(error.to_string().contains("people_age"), "{error}");
        assert!(error.to_string().contains("drop_index"), "{error}");
        assert_eq!(dataset.version().version, version);
        assert_eq!(dataset.schema(), &schema);
        assert_eq!(load_all_indices(&dataset).await?.as_ref(), indices.as_ref());

        dataset.drop_index("people_age").await?;
        dataset.alter_columns(&[cast]).await?;
        assert_eq!(
            dataset
                .schema()
                .field("people.item.age")
                .unwrap()
                .data_type(),
            DataType::Int64
        );
        dataset
            .create_index(
                &["people"],
                IndexType::Scalar,
                Some("people_age".to_string()),
                &ScalarIndexParams::new("listelement".to_string())
                    .with_params(&serde_json::json!({"keys": ["age"]})),
                false,
            )
            .await?;
        for use_scalar_index in [false, true] {
            let mut scan = dataset.scan();
            scan.project(&["id"])?
                .filter("any_element(people, 'age >= 35')")?
                .use_scalar_index(use_scalar_index);
            if use_scalar_index {
                let plan = scan.explain_plan(true).await?;
                assert!(plan.contains("ListElement(people"), "{plan}");
            }
            let batch = scan.try_into_batch().await?;
            let mut ids = batch["id"].as_primitive::<Int32Type>().values().to_vec();
            ids.sort_unstable();
            assert_eq!(ids, [2, 3]);
        }
        dataset.validate().await?;
        Ok(())
    }

    #[rstest]
    #[case::drop(None)]
    #[case::cast(Some(DataType::LargeUtf8))]
    #[tokio::test]
    async fn test_list_element_unindexed_sibling_preserves_index(
        #[case] cast_type: Option<DataType>,
    ) -> Result<()> {
        let mut dataset = list_element_schema_dataset().await?;
        let index = load_all_indices(&dataset).await?[0].clone();
        if let Some(cast_type) = cast_type {
            dataset
                .alter_columns(&[
                    ColumnAlteration::new("people.item.city".to_string()).cast_to(cast_type)
                ])
                .await?;
        } else {
            dataset.drop_columns(&["people.item.city"]).await?;
        }
        let retained = load_all_indices(&dataset).await?;
        assert_eq!(retained.len(), 1);
        assert_eq!(retained[0].uuid, index.uuid);
        assert_eq!(retained[0].fields, index.fields);
        let mut scan = dataset.scan();
        scan.project(&["id"])?
            .filter("any_element(people, 'age >= 35')")?;
        let batch = scan.try_into_batch().await?;
        let mut ids = batch["id"].as_primitive::<Int32Type>().values().to_vec();
        ids.sort_unstable();
        assert_eq!(ids, [2, 3]);
        // Casting can rewrite the list and withdraw coverage; optimization
        // restores the index using the keys that are still present.
        dataset
            .optimize_indices(&OptimizeOptions::default())
            .await?;
        for use_scalar_index in [false, true] {
            let mut scan = dataset.scan();
            scan.project(&["id"])?
                .filter("any_element(people, 'age >= 35')")?
                .use_scalar_index(use_scalar_index);
            if use_scalar_index {
                let plan = scan.explain_plan(true).await?;
                assert!(plan.contains("ListElement(people"), "{plan}");
            }
            let batch = scan.try_into_batch().await?;
            let mut ids = batch["id"].as_primitive::<Int32Type>().values().to_vec();
            ids.sort_unstable();
            assert_eq!(ids, [2, 3]);
        }
        dataset.validate().await?;
        Ok(())
    }

    /// Cast on a column with an attached index must fail fast rather than
    /// silently dropping the index. This guards against the historical behavior
    /// where cast would rewrite column data and the index would vanish without
    /// any error or warning, causing vector search to silently regress to a
    /// brute-force scan.
    #[rstest]
    #[tokio::test]
    async fn test_alter_columns_cast_fails_with_attached_index(
        #[values(LanceFileVersion::Legacy, LanceFileVersion::Stable)]
        data_storage_version: LanceFileVersion,
    ) -> Result<()> {
        use lance_arrow::FixedSizeListArrayExt;
        use lance_index::IndexType;
        use lance_linalg::distance::MetricType;
        use lance_testing::datagen::generate_random_array;

        use crate::index::vector::VectorIndexParams;

        // Build a small dataset with one indexed vector column.
        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "vec",
            DataType::FixedSizeList(
                Arc::new(ArrowField::new("item", DataType::Float32, true)),
                64,
            ),
            false,
        )]));
        let nrows = 256;
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(
                <arrow_array::FixedSizeListArray as FixedSizeListArrayExt>::try_new_from_values(
                    generate_random_array(64 * nrows as usize),
                    64,
                )
                .unwrap(),
            )],
        )?;

        let test_dir = TempStrDir::default();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema.clone()),
            &test_dir,
            Some(WriteParams {
                data_storage_version: Some(data_storage_version),
                ..Default::default()
            }),
        )
        .await?;

        // Any attached vector index blocks the cast; IVF_FLAT exercises that
        // ownership contract without unrelated quantizer training.
        let params = VectorIndexParams::ivf_flat(1, MetricType::L2);
        dataset
            .create_index(&["vec"], IndexType::Vector, None, &params, false)
            .await?;

        let indices_before = dataset.load_indices().await?;
        assert_eq!(indices_before.len(), 1, "precondition: index exists");
        let index_name = indices_before[0].name.clone();

        // Attempting to cast the indexed column must fail with a clear message
        // that names the offending index(es).
        let result = dataset
            .alter_columns(&[
                ColumnAlteration::new("vec".into()).cast_to(DataType::FixedSizeList(
                    Arc::new(ArrowField::new("item", DataType::Float16, true)),
                    64,
                )),
            ])
            .await;
        let err = result.expect_err("cast on indexed column should fail");
        let msg = err.to_string();
        assert!(
            msg.contains("vec") && msg.contains(&index_name),
            "error should mention column and index name, got: {msg}"
        );
        assert!(
            msg.contains("drop_index"),
            "error should suggest the remediation, got: {msg}"
        );

        // The dataset must be unchanged: schema is still float32, index still present.
        assert_eq!(
            dataset.schema().field("vec").unwrap().data_type(),
            DataType::FixedSizeList(
                Arc::new(ArrowField::new("item", DataType::Float32, true)),
                64,
            ),
        );
        let indices_after = dataset.load_indices().await?;
        assert_eq!(indices_after.len(), 1, "index should still exist");
        assert_eq!(indices_after[0].name, index_name);

        // Sanity check: after dropping the index, the same cast should succeed.
        dataset.drop_index(&index_name).await?;
        dataset
            .alter_columns(&[
                ColumnAlteration::new("vec".into()).cast_to(DataType::FixedSizeList(
                    Arc::new(ArrowField::new("item", DataType::Float16, true)),
                    64,
                )),
            ])
            .await?;
        assert_eq!(
            dataset.schema().field("vec").unwrap().data_type(),
            DataType::FixedSizeList(
                Arc::new(ArrowField::new("item", DataType::Float16, true)),
                64,
            ),
        );

        Ok(())
    }

    /// The index goes into the session's index cache because decode and
    /// commit reject a `fields` that omits a carried column.
    #[rstest]
    #[case::suffix(&["key", "carried"])]
    #[case::keys_only(&["key"])]
    #[tokio::test]
    async fn test_alter_columns_cast_fails_with_covering_index(#[case] fields: &[&str]) {
        for (column, refused) in [("key", true), ("carried", true), ("other", false)] {
            let dataset = lance_datagen::gen_batch()
                .col("key", lance_datagen::array::step::<Int32Type>())
                .col("carried", lance_datagen::array::step::<Int32Type>())
                .col("other", lance_datagen::array::step::<Int32Type>())
                .into_ram_dataset(FragmentCount::from(1), FragmentRowCount::from(4))
                .await
                .unwrap();
            let field_id = |name: &str| dataset.schema().field_id(name).unwrap();
            let covered = lance_table::format::IndexMetadata {
                uuid: uuid::Uuid::new_v4(),
                name: "covered".to_string(),
                fields: fields.iter().map(|name| field_id(name)).collect(),
                covering_fields: vec![field_id("carried")],
                dataset_version: dataset.manifest.version,
                fragment_bitmap: Some(dataset.fragment_bitmap().as_ref().clone()),
                index_details: None,
                index_version: 0,
                created_at: None,
                base_id: None,
                files: None,
                clustering_id: None,
                metadata: Default::default(),
                local_fragment_aliases: Default::default(),
                minor_version: 0,
                column_group_id: None,
                content_digest: None,
            };
            let metadata_key = IndexMetadataKey {
                version: dataset.manifest.version,
                store_identity: &dataset.table_state.storage.store_prefix,
                e_tag: dataset.table_state.manifest_location.e_tag.as_deref(),
            };
            dataset
                .index_cache
                .insert_with_key(&metadata_key, Arc::new(vec![covered]))
                .await;

            let mut dataset = dataset;
            let error = dataset
                .alter_columns(&[ColumnAlteration::new(column.into()).cast_to(DataType::Int64)])
                .await
                .err()
                .map(|err| err.to_string());
            if refused {
                let names_both = error.as_ref().is_some_and(|msg| {
                    msg.contains(&format!("[{column}]")) && msg.contains("[covered]")
                });
                assert!(
                    names_both,
                    "fields {fields:?}: casting {column} should name it and the index, got {error:?}"
                );
            } else {
                assert_eq!(error, None, "fields {fields:?}: casting {column}");
            }
        }
    }

    #[test]
    fn test_is_upcast_downcast_dictionary() {
        use DataType::*;

        let dict_i32_utf8 = Dictionary(Box::new(Int32), Box::new(Utf8));
        let dict_i16_utf8 = Dictionary(Box::new(Int16), Box::new(Utf8));
        let dict_i32_large_utf8 = Dictionary(Box::new(Int32), Box::new(LargeUtf8));
        let dict_i32_int64 = Dictionary(Box::new(Int32), Box::new(Int64));
        let stable = LanceFileVersion::Stable.resolve();
        let legacy = LanceFileVersion::Legacy.resolve();

        // Dict(_, Utf8) -> Utf8 / LargeUtf8 (decode direction): both versions.
        assert!(is_upcast_downcast(&dict_i32_utf8, &Utf8, stable));
        assert!(is_upcast_downcast(&dict_i32_utf8, &LargeUtf8, stable));
        assert!(is_upcast_downcast(&dict_i32_utf8, &Utf8, legacy));
        assert!(is_upcast_downcast(&dict_i32_utf8, &LargeUtf8, legacy));

        // Utf8 / LargeUtf8 -> Dict(_, Utf8) (encode direction): stable only.
        assert!(is_upcast_downcast(&Utf8, &dict_i32_utf8, stable));
        assert!(is_upcast_downcast(&LargeUtf8, &dict_i32_utf8, stable));
        assert!(!is_upcast_downcast(&Utf8, &dict_i32_utf8, legacy));
        assert!(!is_upcast_downcast(&LargeUtf8, &dict_i32_utf8, legacy));

        // Dict -> Dict with compatible value types, including different index
        // types. Stable only; Legacy can't materialize a fresh dictionary.
        assert!(is_upcast_downcast(&dict_i32_utf8, &dict_i16_utf8, stable));
        assert!(is_upcast_downcast(
            &dict_i32_utf8,
            &dict_i32_large_utf8,
            stable
        ));
        assert!(!is_upcast_downcast(&dict_i32_utf8, &dict_i16_utf8, legacy));

        // Dict(_, Int64) <-> integer types (peel applies to non-string families).
        assert!(is_upcast_downcast(&dict_i32_int64, &Int32, stable));
        assert!(is_upcast_downcast(&Int32, &dict_i32_int64, stable));
        assert!(is_upcast_downcast(&dict_i32_int64, &Int32, legacy));
        assert!(!is_upcast_downcast(&Int32, &dict_i32_int64, legacy));

        // Cross-family casts must still be rejected after peeling.
        assert!(!is_upcast_downcast(&dict_i32_utf8, &Int32, stable));
        assert!(!is_upcast_downcast(&Int32, &dict_i32_utf8, stable));
        assert!(!is_upcast_downcast(&dict_i32_utf8, &Boolean, stable));
        assert!(!is_upcast_downcast(&Boolean, &dict_i32_utf8, stable));
    }

    #[rstest]
    #[tokio::test]
    async fn test_cast_dictionary_to_string(
        #[values(LanceFileVersion::Legacy, LanceFileVersion::Stable)]
        data_storage_version: LanceFileVersion,
    ) -> Result<()> {
        use arrow_array::DictionaryArray;
        use arrow_array::types::Int32Type;

        let dict_type = DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8));
        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "d",
            dict_type.clone(),
            false,
        )]));

        let values = ["alpha", "beta", "gamma", "alpha", "beta"];
        let dict_array: DictionaryArray<Int32Type> = values.iter().copied().collect();
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(dict_array)])?;

        let test_dir = TempStrDir::default();
        let test_uri = &test_dir;

        let mut dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch.clone())], schema.clone()),
            test_uri,
            Some(WriteParams {
                data_storage_version: Some(data_storage_version),
                ..Default::default()
            }),
        )
        .await?;

        dataset
            .alter_columns(&[ColumnAlteration::new("d".into()).cast_to(DataType::Utf8)])
            .await?;
        dataset.validate().await?;
        assert_eq!(
            dataset.schema().field("d").unwrap().data_type(),
            DataType::Utf8
        );
        let scanned = dataset.scan().try_into_batch().await?;
        let decoded = scanned.column_by_name("d").unwrap();
        let expected_decoded = StringArray::from(values.to_vec());
        assert_eq!(
            decoded.as_ref(),
            &expected_decoded as &dyn arrow_array::Array
        );

        // Cross-family casts must still be rejected even through a dictionary.
        let err = dataset
            .alter_columns(&[ColumnAlteration::new("d".into()).cast_to(DataType::Int32)])
            .await
            .unwrap_err();
        assert!(err.to_string().contains("Cannot cast column"));

        Ok(())
    }

    // Stable can materialize a fresh Dictionary column via alter; Legacy
    // cannot, because its writer requires `field.dictionary` metadata to be
    // pre-populated, so the cast is rejected upfront with a clean error.
    #[rstest]
    #[tokio::test]
    async fn test_cast_string_to_dictionary(
        #[values(LanceFileVersion::Legacy, LanceFileVersion::Stable)]
        data_storage_version: LanceFileVersion,
    ) -> Result<()> {
        use arrow_array::DictionaryArray;
        use arrow_array::types::Int32Type;

        let dict_type = DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8));
        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "s",
            DataType::Utf8,
            false,
        )]));

        let values = ["alpha", "beta", "gamma", "alpha", "beta"];
        let string_array = StringArray::from(values.to_vec());
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(string_array)])?;

        let test_dir = TempStrDir::default();
        let test_uri = &test_dir;

        let mut dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch.clone())], schema.clone()),
            test_uri,
            Some(WriteParams {
                data_storage_version: Some(data_storage_version),
                ..Default::default()
            }),
        )
        .await?;

        let result = dataset
            .alter_columns(&[ColumnAlteration::new("s".into()).cast_to(dict_type.clone())])
            .await;

        match data_storage_version {
            LanceFileVersion::Legacy => {
                let err = result.unwrap_err();
                assert!(
                    err.to_string().contains("Cannot cast column"),
                    "expected upfront rejection on Legacy, got: {err}"
                );
            }
            _ => {
                result?;
                dataset.validate().await?;
                assert_eq!(
                    dataset.schema().field("s").unwrap().data_type(),
                    dict_type.clone()
                );
                let scanned = dataset.scan().try_into_batch().await?;
                let encoded = scanned.column_by_name("s").unwrap();
                let expected_encoded: DictionaryArray<Int32Type> = values.iter().copied().collect();
                assert_eq!(
                    encoded.as_ref(),
                    &expected_encoded as &dyn arrow_array::Array
                );
            }
        }

        Ok(())
    }

    /// Planning validates without writing, which is what a caller relying on
    /// it to gate an earlier commit depends on. A struct's last child taking
    /// the struct with it is the case a survivor approximation gets wrong.
    #[tokio::test]
    async fn test_plan_drop_columns_validates_without_committing() -> Result<()> {
        use arrow_array::{ArrayRef, Int32Array, StructArray};
        use arrow_schema::Fields;

        let inner = Arc::new(Int32Array::from(vec![1, 2]));
        let nested = StructArray::from(vec![(
            Arc::new(ArrowField::new("only", DataType::Int32, true)),
            inner as ArrayRef,
        )]);
        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "parent",
            DataType::Struct(Fields::from(vec![ArrowField::new(
                "only",
                DataType::Int32,
                true,
            )])),
            true,
        )]));
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(nested)])?;
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().to_str().unwrap();
        let dataset = Dataset::write(reader, uri, None).await?;
        let version = dataset.version().version;

        // Dropping the struct's only child empties the struct, so this is the
        // all-columns case even though no top-level name was mentioned.
        let err = dataset.plan_drop_columns(&["parent.only"]).unwrap_err();
        assert!(err.to_string().contains("Cannot drop all columns"), "{err}");
        let err = dataset.plan_drop_columns(&["nope"]).unwrap_err();
        assert!(err.to_string().contains("does not exist"), "{err}");

        // Nothing was written by either attempt.
        assert_eq!(dataset.version().version, version);
        assert_eq!(Dataset::open(uri).await?.version().version, version);
        Ok(())
    }

    #[rstest]
    #[case::literal_backtick("a`b", "`a``b`")]
    #[case::quoted_name("`a`", "```a```")]
    #[tokio::test]
    async fn test_drop_columns_literal_field_names(
        #[case] field_name: &str,
        #[case] field_path: &str,
    ) -> Result<()> {
        let batch = record_batch!(
            (field_name, Int32, [Some(7), None]),
            ("keep", Int32, [9, 10])
        )?;
        let test_dir = TempStrDir::default();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            &test_dir,
            Some(WriteParams {
                max_rows_per_file: 1,
                ..Default::default()
            }),
        )
        .await?;
        let original_fragments = dataset.fragments().to_vec();
        assert_eq!(original_fragments.len(), 2);
        let expected_schema = dataset.schema().project(&["keep"])?;

        assert_eq!(dataset.plan_drop_columns(&[field_path])?, expected_schema);
        assert_eq!(Dataset::open(&test_dir).await?.version().version, 1);

        dataset.drop_columns(&[field_path]).await?;
        let reopened = Dataset::open(&test_dir).await?;
        assert_eq!(reopened.version().version, 2);
        assert_eq!(reopened.schema(), &expected_schema);
        assert_eq!(reopened.fragments().as_ref(), &original_fragments);
        assert_eq!(
            reopened.scan().try_into_batch().await?,
            batch.project(&[1])?
        );
        reopened.validate().await?;
        Ok(())
    }

    #[rstest]
    #[tokio::test]
    async fn test_drop_columns(
        #[values(LanceFileVersion::Legacy, LanceFileVersion::Stable)]
        data_storage_version: LanceFileVersion,
    ) -> Result<()> {
        use std::collections::HashMap;

        use arrow_array::{ArrayRef, Float32Array, StructArray};

        let metadata: HashMap<String, String> = [("k1".into(), "v1".into())].into();

        let schema = Arc::new(ArrowSchema::new_with_metadata(
            vec![
                ArrowField::new("i", DataType::Int32, false),
                ArrowField::new(
                    "s",
                    DataType::Struct(ArrowFields::from(vec![
                        ArrowField::new("d", DataType::Int32, true),
                        ArrowField::new("l", DataType::Int32, true),
                    ])),
                    true,
                ),
                ArrowField::new("x", DataType::Float32, false),
            ],
            metadata.clone(),
        ));

        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![1, 2])),
                Arc::new(StructArray::from(vec![
                    (
                        Arc::new(ArrowField::new("d", DataType::Int32, true)),
                        Arc::new(Int32Array::from(vec![1, 2])) as ArrayRef,
                    ),
                    (
                        Arc::new(ArrowField::new("l", DataType::Int32, true)),
                        Arc::new(Int32Array::from(vec![1, 2])),
                    ),
                ])),
                Arc::new(Float32Array::from(vec![1.0, 2.0])),
            ],
        )?;

        let test_dir = TempStrDir::default();
        let test_uri = &test_dir;

        let batches = RecordBatchIterator::new(vec![Ok(batch)], schema.clone());
        let mut dataset = Dataset::write(
            batches,
            test_uri,
            Some(WriteParams {
                data_storage_version: Some(data_storage_version),
                ..Default::default()
            }),
        )
        .await?;

        let lance_schema = dataset.schema().clone();
        let original_fragments = dataset.fragments().to_vec();

        dataset.drop_columns(&["x"]).await?;
        dataset.validate().await?;

        let expected_schema = lance_schema.project(&["i", "s"])?;
        assert_eq!(dataset.schema(), &expected_schema);

        assert_eq!(dataset.version().version, 2);
        assert_eq!(dataset.fragments().as_ref(), &original_fragments);

        dataset.drop_columns(&["s.d"]).await?;
        dataset.validate().await?;

        let expected_schema = expected_schema.project(&["i", "s.l"])?;
        assert_eq!(dataset.schema(), &expected_schema);

        let expected_data = RecordBatch::try_new(
            Arc::new(ArrowSchema::from(&expected_schema)),
            vec![
                Arc::new(Int32Array::from(vec![1, 2])),
                Arc::new(StructArray::from(vec![(
                    Arc::new(ArrowField::new("l", DataType::Int32, true)),
                    Arc::new(Int32Array::from(vec![1, 2])) as ArrayRef,
                )])),
            ],
        )?;
        let actual_data = dataset.scan().try_into_batch().await?;
        assert_eq!(actual_data, expected_data);

        assert_eq!(dataset.version().version, 3);
        assert_eq!(dataset.fragments().as_ref(), &original_fragments);

        Ok(())
    }

    #[rstest]
    #[tokio::test]
    async fn test_drop_add_columns(
        #[values(LanceFileVersion::Legacy, LanceFileVersion::Stable)]
        data_storage_version: LanceFileVersion,
    ) -> Result<()> {
        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "i",
            DataType::Int32,
            false,
        )]));
        let batch =
            RecordBatch::try_new(schema.clone(), vec![Arc::new(Int32Array::from(vec![1, 2]))])?;

        let test_dir = TempStrDir::default();
        let test_uri = &test_dir;

        let batches = RecordBatchIterator::new(vec![Ok(batch)], schema.clone());
        let mut dataset = Dataset::write(
            batches,
            test_uri,
            Some(WriteParams {
                data_storage_version: Some(data_storage_version),
                ..Default::default()
            }),
        )
        .await?;
        dataset.migrate_to_non_reusable_field_ids().await?;
        assert!(dataset.manifest.uses_non_reusable_field_ids());
        assert_eq!(dataset.manifest.max_field_id(), 0);

        // Test we can add 1 column, drop it, then add another column. Validate
        // the field ids are as expected.
        dataset
            .add_columns(
                NewColumnTransform::SqlExpressions(vec![("x".into(), "i + 1".into())]),
                Some(vec!["i".into()]),
                None,
            )
            .await?;
        assert_eq!(dataset.manifest.max_field_id(), 1);

        dataset.drop_columns(&["x"]).await?;
        assert_eq!(dataset.manifest.max_field_id(), 1);

        dataset
            .add_columns(
                NewColumnTransform::SqlExpressions(vec![("y".into(), "2 * i".into())]),
                Some(vec!["i".into()]),
                None,
            )
            .await?;
        assert_eq!(dataset.manifest.max_field_id(), 2);

        let data = dataset.scan().try_into_batch().await?;
        let expected_data = RecordBatch::try_new(
            Arc::new(schema.try_with_column(ArrowField::new("y", DataType::Int32, false))?),
            vec![
                Arc::new(Int32Array::from(vec![1, 2])),
                Arc::new(Int32Array::from(vec![2, 4])),
            ],
        )?;
        assert_eq!(data, expected_data);
        dataset.drop_columns(&["y"]).await?;
        assert_eq!(dataset.manifest.max_field_id(), 2);

        // Test we can add 2 columns, drop 1, then add another column. Validate
        // the field ids are as expected.
        dataset
            .add_columns(
                NewColumnTransform::SqlExpressions(vec![
                    ("a".into(), "i + 3".into()),
                    ("b".into(), "i + 7".into()),
                ]),
                Some(vec!["i".into()]),
                None,
            )
            .await?;
        assert_eq!(dataset.manifest.max_field_id(), 4);

        dataset.drop_columns(&["b"]).await?;
        // Even though we dropped a column, we still have the fragment with a and
        // b. So it should still act as if that field id is still in play.
        assert_eq!(dataset.manifest.max_field_id(), 4);

        dataset
            .add_columns(
                NewColumnTransform::SqlExpressions(vec![("c".into(), "i + 11".into())]),
                Some(vec!["i".into()]),
                None,
            )
            .await?;
        assert_eq!(dataset.manifest.max_field_id(), 5);

        let data = dataset.scan().try_into_batch().await?;
        let expected_schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("i", DataType::Int32, false),
            ArrowField::new("a", DataType::Int32, false),
            ArrowField::new("c", DataType::Int32, false),
        ]));
        let expected_data = RecordBatch::try_new(
            expected_schema,
            vec![
                Arc::new(Int32Array::from(vec![1, 2])),
                Arc::new(Int32Array::from(vec![4, 5])),
                Arc::new(Int32Array::from(vec![12, 13])),
            ],
        )?;
        assert_eq!(data, expected_data);

        Ok(())
    }

    #[tokio::test]
    async fn test_new_column_sql_to_all_nulls_transform_optimizer() {
        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "a",
            DataType::Int32,
            false,
        )]));

        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from_iter(0..100))],
        )
        .unwrap();
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema.clone());
        let test_dir = TempStrDir::default();
        let test_uri = &test_dir;
        let mut dataset = Dataset::write(
            reader,
            test_uri,
            Some(WriteParams {
                max_rows_per_file: 50,
                max_rows_per_group: 25,
                data_storage_version: Some(LanceFileVersion::Stable),
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        dataset.validate().await.unwrap();

        let manifest_before = dataset.manifest.clone();

        // Add all null column
        dataset
            .add_columns(
                NewColumnTransform::SqlExpressions(vec![(
                    "b".to_string(),
                    "CAST(NULL AS int)".to_string(),
                )]),
                None,
                None,
            )
            .await
            .unwrap();
        let manifest_after = dataset.manifest.clone();

        // Check that this is a metadata-only operation (the fragments don't change)
        assert_eq!(&manifest_before.fragments, &manifest_after.fragments);

        // check that the new field was added to the schema
        let expected_schema = ArrowSchema::new(vec![
            ArrowField::new("a", DataType::Int32, false),
            ArrowField::new("b", DataType::Int32, true),
        ]);
        assert_eq!(ArrowSchema::from(dataset.schema()), expected_schema);
    }

    #[tokio::test]
    async fn test_new_column_sql_to_all_nulls_transform_optimizer_legacy() {
        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "a",
            DataType::Int32,
            false,
        )]));

        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from_iter(0..100))],
        )
        .unwrap();
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema.clone());
        let test_dir = TempStrDir::default();
        let test_uri = &test_dir;
        let mut dataset = Dataset::write(
            reader,
            test_uri,
            Some(WriteParams {
                max_rows_per_file: 50,
                max_rows_per_group: 25,
                data_storage_version: Some(LanceFileVersion::Legacy),
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        dataset.validate().await.unwrap();

        // Add all null column ...
        // This is basically a smoke test to ensure we don't try to use the all-nulls
        // transform optimizer where it's not supported, and then blow up when we try
        // to apply the transform
        dataset
            .add_columns(
                NewColumnTransform::SqlExpressions(vec![(
                    "b".to_string(),
                    "CAST(NULL AS int)".to_string(),
                )]),
                None,
                None,
            )
            .await
            .unwrap();

        // check that the new field was added to the schema
        let expected_schema = ArrowSchema::new(vec![
            ArrowField::new("a", DataType::Int32, false),
            ArrowField::new("b", DataType::Int32, true),
        ]);
        assert_eq!(ArrowSchema::from(dataset.schema()), expected_schema);
    }

    #[test]
    fn test_check_field_conflict() {
        // same struct
        let field1 = ArrowField::new(
            "test",
            DataType::Struct(vec![ArrowField::new("a", DataType::Int32, false)].into()),
            false,
        );
        let field2 = ArrowField::new(
            "test",
            DataType::Struct(vec![ArrowField::new("a", DataType::Int32, false)].into()),
            false,
        );
        assert!(check_field_conflict(&field1, &field2, &ConcreteFileVersion::V2_2).is_err());

        // different struct
        let field1 = ArrowField::new(
            "test",
            DataType::Struct(vec![ArrowField::new("a", DataType::Int32, false)].into()),
            false,
        );
        let field2 = ArrowField::new(
            "test",
            DataType::Struct(vec![ArrowField::new("b", DataType::Int32, false)].into()),
            false,
        );
        assert!(check_field_conflict(&field1, &field2, &ConcreteFileVersion::V2_2).is_ok());

        // same nested struct
        let inner_struct1 = ArrowField::new(
            "inner",
            DataType::Struct(vec![ArrowField::new("x", DataType::Int32, false)].into()),
            false,
        );
        let inner_struct2 = ArrowField::new(
            "inner",
            DataType::Struct(vec![ArrowField::new("x", DataType::Int32, false)].into()),
            false,
        );
        let field1 = ArrowField::new("test", DataType::Struct(vec![inner_struct1].into()), false);
        let field2 = ArrowField::new("test", DataType::Struct(vec![inner_struct2].into()), false);
        assert!(check_field_conflict(&field1, &field2, &ConcreteFileVersion::V2_2).is_err());

        // basic type with different name
        let field1 = ArrowField::new("test1", DataType::Int32, false);
        let field2 = ArrowField::new("test2", DataType::Int32, false);
        assert!(check_field_conflict(&field1, &field2, &ConcreteFileVersion::V2_2).is_ok());

        // basic type with same name
        let field1 = ArrowField::new("test", DataType::Int32, false);
        let field2 = ArrowField::new("test", DataType::Int32, false);
        assert!(check_field_conflict(&field1, &field2, &ConcreteFileVersion::V2_2).is_err());

        // different basic type
        let field1 = ArrowField::new("test", DataType::Int32, false);
        let field2 = ArrowField::new("test", DataType::Float64, false);
        assert!(check_field_conflict(&field1, &field2, &ConcreteFileVersion::V2_2).is_err());

        // partial conflict
        let field1 = ArrowField::new(
            "test",
            DataType::Struct(
                vec![
                    ArrowField::new("a", DataType::Int32, false),
                    ArrowField::new("b", DataType::Utf8, false),
                ]
                .into(),
            ),
            false,
        );
        let field2 = ArrowField::new(
            "test",
            DataType::Struct(
                vec![
                    ArrowField::new("a", DataType::Int32, false),
                    ArrowField::new("c", DataType::Utf8, false),
                ]
                .into(),
            ),
            false,
        );
        assert!(check_field_conflict(&field1, &field2, &ConcreteFileVersion::V2_2).is_err());

        // same list
        let field1 = ArrowField::new(
            "test",
            DataType::List(Arc::new(ArrowField::new("item", DataType::Int32, true))),
            false,
        );
        let field2 = ArrowField::new(
            "test",
            DataType::List(Arc::new(ArrowField::new("item", DataType::Int32, true))),
            false,
        );
        assert!(check_field_conflict(&field1, &field2, &ConcreteFileVersion::V2_2).is_err());

        // list with struct
        let field1 = ArrowField::new(
            "test",
            DataType::List(Arc::new(ArrowField::new(
                "item",
                DataType::Struct(vec![ArrowField::new("a", DataType::Int32, false)].into()),
                false,
            ))),
            false,
        );
        let field2 = ArrowField::new(
            "test",
            DataType::List(Arc::new(ArrowField::new(
                "item",
                DataType::Struct(vec![ArrowField::new("a", DataType::Int32, false)].into()),
                false,
            ))),
            false,
        );
        assert!(check_field_conflict(&field1, &field2, &ConcreteFileVersion::V2_2).is_err());

        // list with different struct
        let field1 = ArrowField::new(
            "test",
            DataType::List(Arc::new(ArrowField::new(
                "item",
                DataType::Struct(vec![ArrowField::new("a", DataType::Int32, false)].into()),
                false,
            ))),
            false,
        );
        let field2 = ArrowField::new(
            "test",
            DataType::List(Arc::new(ArrowField::new(
                "item",
                DataType::Struct(vec![ArrowField::new("b", DataType::Int32, false)].into()),
                false,
            ))),
            false,
        );
        assert!(check_field_conflict(&field1, &field2, &ConcreteFileVersion::V2_2).is_ok());

        // list of struct and basic
        let field1 = ArrowField::new(
            "test",
            DataType::List(Arc::new(ArrowField::new(
                "item",
                DataType::Struct(vec![ArrowField::new("a", DataType::Int32, false)].into()),
                false,
            ))),
            false,
        );
        let field2 = ArrowField::new(
            "test",
            DataType::List(Arc::new(ArrowField::new("item", DataType::Int32, true))),
            false,
        );
        assert!(check_field_conflict(&field1, &field2, &ConcreteFileVersion::V2_2).is_err());

        // FixedSizeList with struct
        let field1 = ArrowField::new(
            "test",
            DataType::FixedSizeList(
                Arc::new(ArrowField::new(
                    "item",
                    DataType::Struct(vec![ArrowField::new("a", DataType::Int32, false)].into()),
                    false,
                )),
                2,
            ),
            false,
        );
        let field2 = ArrowField::new(
            "test",
            DataType::FixedSizeList(
                Arc::new(ArrowField::new(
                    "item",
                    DataType::Struct(vec![ArrowField::new("a", DataType::Int32, false)].into()),
                    false,
                )),
                2,
            ),
            false,
        );
        assert!(check_field_conflict(&field1, &field2, &ConcreteFileVersion::V2_2).is_err());

        // FixedSizeList with different struct
        let field1 = ArrowField::new(
            "test",
            DataType::FixedSizeList(
                Arc::new(ArrowField::new(
                    "item",
                    DataType::Struct(vec![ArrowField::new("a", DataType::Int32, false)].into()),
                    false,
                )),
                2,
            ),
            false,
        );
        let field2 = ArrowField::new(
            "test",
            DataType::FixedSizeList(
                Arc::new(ArrowField::new(
                    "item",
                    DataType::Struct(vec![ArrowField::new("b", DataType::Int32, false)].into()),
                    false,
                )),
                2,
            ),
            false,
        );
        assert!(check_field_conflict(&field1, &field2, &ConcreteFileVersion::V2_2).is_ok());

        // LargeList with struct
        let field1 = ArrowField::new(
            "test",
            DataType::LargeList(Arc::new(ArrowField::new(
                "item",
                DataType::Struct(vec![ArrowField::new("a", DataType::Int32, false)].into()),
                false,
            ))),
            false,
        );
        let field2 = ArrowField::new(
            "test",
            DataType::LargeList(Arc::new(ArrowField::new(
                "item",
                DataType::Struct(vec![ArrowField::new("a", DataType::Int32, false)].into()),
                false,
            ))),
            false,
        );
        assert!(check_field_conflict(&field1, &field2, &ConcreteFileVersion::V2_2).is_err());

        // LargeList with different struct
        let field1 = ArrowField::new(
            "test",
            DataType::LargeList(Arc::new(ArrowField::new(
                "item",
                DataType::Struct(vec![ArrowField::new("a", DataType::Int32, false)].into()),
                false,
            ))),
            false,
        );
        let field2 = ArrowField::new(
            "test",
            DataType::LargeList(Arc::new(ArrowField::new(
                "item",
                DataType::Struct(vec![ArrowField::new("b", DataType::Int32, false)].into()),
                false,
            ))),
            false,
        );
        assert!(check_field_conflict(&field1, &field2, &ConcreteFileVersion::V2_2).is_ok());

        // packed struct
        let mut packed_meta = HashMap::new();
        packed_meta.insert(PACKED_STRUCT_META_KEY.to_string(), "true".to_string());

        let packed_field = ArrowField::new(
            "packed",
            DataType::Struct(vec![ArrowField::new("foo", DataType::Int32, false)].into()),
            false,
        )
        .with_metadata(packed_meta.clone());

        let field1 = ArrowField::new("test", DataType::Struct(vec![packed_field].into()), false);
        let field2 = ArrowField::new(
            "test",
            DataType::Struct(vec![ArrowField::new("b", DataType::Int32, false)].into()),
            false,
        );
        assert!(check_field_conflict(&field1, &field2, &ConcreteFileVersion::V2_2).is_ok());

        let new_packed_field = ArrowField::new(
            "new_packed",
            DataType::Struct(vec![ArrowField::new("foo", DataType::Int32, false)].into()),
            false,
        )
        .with_metadata(packed_meta.clone());
        let field3 = ArrowField::new(
            "test",
            DataType::Struct(vec![new_packed_field].into()),
            false,
        );
        assert!(check_field_conflict(&field1, &field3, &ConcreteFileVersion::V2_2).is_ok());

        let conflict_field = ArrowField::new(
            "packed",
            DataType::Struct(vec![ArrowField::new("new_col", DataType::Int32, false)].into()),
            false,
        )
        .with_metadata(packed_meta);
        let field4 = ArrowField::new("test", DataType::Struct(vec![conflict_field].into()), false);
        assert!(check_field_conflict(&field1, &field4, &ConcreteFileVersion::V2_2).is_err());
    }

    #[rstest]
    #[case::namespaced_false(&[("lance-encoding:packed", "false")], false)]
    #[case::namespaced_truthy(&[("packed", "false"), ("lance-encoding:packed", "1")], true)]
    #[case::legacy_truthy(&[("packed", "YES"), ("lance-encoding:packed", "false")], true)]
    fn test_check_field_conflict_packed_metadata(
        #[case] metadata: &[(&str, &str)],
        #[case] is_packed: bool,
    ) {
        let left = ArrowField::new(
            "s",
            DataType::Struct(vec![ArrowField::new("a", DataType::Int32, false)].into()),
            false,
        )
        .with_metadata(
            metadata
                .iter()
                .map(|(key, value)| (key.to_string(), value.to_string()))
                .collect(),
        );
        let right = ArrowField::new(
            "s",
            DataType::Struct(vec![ArrowField::new("b", DataType::Int32, false)].into()),
            false,
        );
        for (left, right) in [(&left, &right), (&right, &left)] {
            let result = check_field_conflict(left, right, &ConcreteFileVersion::V2_2);
            if is_packed {
                let error = result.unwrap_err();
                assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
                assert!(error.to_string().contains("packed struct"), "{error}");
            } else {
                result.unwrap();
            }
        }
    }

    /// Table creation rejects a nullable primary key; altering one afterwards
    /// reached the same state without passing that check.
    #[tokio::test]
    async fn test_alter_columns_cannot_make_a_primary_key_nullable() -> Result<()> {
        let pk = ArrowField::new("id", DataType::Int32, false).with_metadata(HashMap::from([(
            "lance-schema:unenforced-primary-key:position".to_string(),
            "1".to_string(),
        )]));
        let schema = Arc::new(ArrowSchema::new(vec![
            pk,
            ArrowField::new("value", DataType::Int32, true),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![1, 2])),
                Arc::new(Int32Array::from(vec![10, 20])),
            ],
        )?;
        let test_dir = TempStrDir::default();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            &test_dir,
            None,
        )
        .await?;

        let err = dataset
            .alter_columns(&[ColumnAlteration::new("id".into()).set_nullable(true)])
            .await
            .expect_err("making a primary key nullable must be rejected");
        assert!(
            err.to_string().contains("must not be nullable"),
            "unexpected error: {err}"
        );

        // Specific to the key: other columns may still be altered.
        dataset
            .alter_columns(&[ColumnAlteration::new("value".into()).rename("val".into())])
            .await?;
        assert!(!dataset.schema().unenforced_primary_key()[0].nullable);

        Ok(())
    }

    #[rstest]
    #[case::reader(false)]
    #[case::stream(true)]
    #[tokio::test]
    async fn test_add_columns_via_stream_rejects_unsupported_nulls(#[case] use_stream: bool) {
        // Legacy files cannot store integer nulls: a new column of [1, NULL, 3] must
        // fail, matching the hash-join based merge path, instead of being silently
        // written and read back as [1, 0, 3].
        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "id",
            DataType::Int32,
            false,
        )]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from_iter_values(0..3))],
        )
        .unwrap();
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema.clone());

        let test_dir = TempStrDir::default();
        let mut dataset = Dataset::write(
            reader,
            &test_dir,
            Some(WriteParams {
                data_storage_version: Some(LanceFileVersion::Legacy),
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        let values =
            arrow_array::record_batch!(("value", Int32, [Some(1), None, Some(3)])).unwrap();
        let values_schema = values.schema();
        // `Reader` and `Stream` share `add_columns_from_stream` today, but a future
        // refactor could split them, so both variants are exercised directly.
        let values_reader: Box<dyn RecordBatchReader + Send> =
            Box::new(RecordBatchIterator::new(vec![Ok(values)], values_schema));
        let transform = if use_stream {
            NewColumnTransform::Stream(values_reader.into_stream())
        } else {
            NewColumnTransform::Reader(values_reader)
        };

        let err = dataset
            .add_columns(transform, None, None)
            .await
            .unwrap_err();
        let message = err.to_string();
        assert!(
            message.contains("Column 'value'") && message.contains("not supported"),
            "unexpected error: {}",
            message
        );
    }

    #[tokio::test]
    async fn test_schema_evolution_with_transaction_properties() {
        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "a",
            DataType::Int32,
            false,
        )]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from(vec![1, 2, 3, 4]))],
        )
        .unwrap();
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);

        let test_dir = lance_core::utils::tempfile::TempStrDir::default();
        let mut dataset = Dataset::write(reader, &test_dir, None).await.unwrap();

        let add_props = HashMap::from([("op".to_string(), "add-col".to_string())]);
        dataset
            .add_columns_with_transaction_properties(
                NewColumnTransform::SqlExpressions(vec![("b".into(), "a * 2".into())]),
                None,
                None,
                Some(add_props.clone()),
            )
            .await
            .unwrap();
        let txn = dataset.read_transaction().await.unwrap().unwrap();
        assert_eq!(txn.transaction_properties.as_deref(), Some(&add_props));

        let rename_props = HashMap::from([("op".to_string(), "rename-col".to_string())]);
        dataset
            .alter_columns_with_transaction_properties(
                &[ColumnAlteration::new("b".into()).rename("b2".into())],
                Some(rename_props.clone()),
            )
            .await
            .unwrap();
        let txn = dataset.read_transaction().await.unwrap().unwrap();
        assert_eq!(txn.transaction_properties.as_deref(), Some(&rename_props));

        let cast_props = HashMap::from([("op".to_string(), "cast-col".to_string())]);
        dataset
            .alter_columns_with_transaction_properties(
                &[ColumnAlteration::new("b2".into()).cast_to(DataType::Int64)],
                Some(cast_props.clone()),
            )
            .await
            .unwrap();
        let txn = dataset.read_transaction().await.unwrap().unwrap();
        assert_eq!(txn.transaction_properties.as_deref(), Some(&cast_props));

        let drop_props = HashMap::from([("op".to_string(), "drop-col".to_string())]);
        dataset
            .drop_columns_with_transaction_properties(&["b2"], Some(drop_props.clone()))
            .await
            .unwrap();
        let txn = dataset.read_transaction().await.unwrap().unwrap();
        assert_eq!(txn.transaction_properties.as_deref(), Some(&drop_props));
    }

    async fn make_memory_plan_fragments(
        num_fragments: usize,
        rows_per_fragment: usize,
    ) -> (TempStrDir, Vec<FileFragment>) {
        let dir = TempStrDir::default();
        let total = num_fragments * rows_per_fragment;
        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "id",
            DataType::Int32,
            false,
        )]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from_iter_values(0..total as i32))],
        )
        .unwrap();
        let dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch)], schema),
            &dir,
            Some(WriteParams {
                max_rows_per_file: rows_per_fragment,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let frags = dataset.get_fragments();
        assert_eq!(frags.len(), num_fragments);
        (dir, frags)
    }

    #[tokio::test]
    async fn test_plan_add_columns_concurrency_bounds_memory() {
        assert_eq!(
            add_columns_memory_budget_bytes(Some(256 * 1024 * 1024)),
            32 * 1024 * 1024
        );
        assert_eq!(
            add_columns_memory_budget_bytes(None),
            ADD_COLUMNS_DEFAULT_MEMORY_BUDGET_BYTES
        );
        assert_eq!(
            add_columns_memory_budget_bytes(Some(4 * 1024 * 1024 * 1024)),
            ADD_COLUMNS_DEFAULT_MEMORY_BUDGET_BYTES
        );
        assert_eq!(add_columns_memory_budget_bytes(Some(0)), 0);

        let (_dir, small_frags) = make_memory_plan_fragments(8, 4).await;
        let fixed_read = ArrowSchema::new(vec![ArrowField::new("id", DataType::Int32, false)]);
        let var_read = ArrowSchema::new(vec![ArrowField::new("s", DataType::Utf8, true)]);

        let var_out = ArrowSchema::new(vec![ArrowField::new("p", DataType::Binary, true)]);
        let var_write = Schema::try_from(&var_out).unwrap();
        let plan = plan_add_columns_concurrency(
            64,
            ADD_COLUMNS_DEFAULT_MEMORY_BUDGET_BYTES,
            ConcreteFileVersion::V2_1,
            &small_frags,
            &fixed_read,
            Some(&var_out),
            Some(&var_write),
            Some(1),
        );
        assert_eq!(plan.parallelism, 1);
        assert!(plan.file_writer_options.is_none());

        let fixed_out = ArrowSchema::new(vec![ArrowField::new("c", DataType::Int32, false)]);
        let fixed_write = Schema::try_from(&fixed_out).unwrap();
        let plan = plan_add_columns_concurrency(
            64,
            ADD_COLUMNS_DEFAULT_MEMORY_BUDGET_BYTES,
            ConcreteFileVersion::V2_1,
            &small_frags,
            &var_read,
            Some(&fixed_out),
            Some(&fixed_write),
            Some(1),
        );
        assert_eq!(plan.parallelism, 1);
        assert!(plan.file_writer_options.is_none());

        for (io_limit, budget) in [
            (64, 0),
            (64, 1),
            (1, ADD_COLUMNS_DEFAULT_MEMORY_BUDGET_BYTES),
        ] {
            let plan = plan_add_columns_concurrency(
                io_limit,
                budget,
                ConcreteFileVersion::V2_1,
                &small_frags,
                &fixed_read,
                Some(&fixed_out),
                Some(&fixed_write),
                Some(1),
            );
            assert_eq!(plan.parallelism, 1);
            assert!(plan.file_writer_options.is_none());
        }

        let wide_3m = ArrowSchema::new(vec![ArrowField::new(
            "p",
            DataType::FixedSizeBinary(3 * 1024 * 1024),
            true,
        )]);
        let wide_3m_write = Schema::try_from(&wide_3m).unwrap();
        let plan = plan_add_columns_concurrency(
            64,
            ADD_COLUMNS_DEFAULT_MEMORY_BUDGET_BYTES,
            ConcreteFileVersion::V2_1,
            &small_frags,
            &fixed_read,
            Some(&wide_3m),
            Some(&wide_3m_write),
            Some(1),
        );
        assert!(plan.parallelism <= 2, "got {}", plan.parallelism);

        let wide_32m = ArrowSchema::new(vec![ArrowField::new(
            "p",
            DataType::FixedSizeBinary(32 * 1024 * 1024),
            true,
        )]);
        let wide_32m_write = Schema::try_from(&wide_32m).unwrap();
        let plan = plan_add_columns_concurrency(
            64,
            ADD_COLUMNS_DEFAULT_MEMORY_BUDGET_BYTES,
            ConcreteFileVersion::V2_1,
            &small_frags,
            &fixed_read,
            Some(&wide_32m),
            Some(&wide_32m_write),
            Some(1),
        );
        assert_eq!(plan.parallelism, 1);
        assert!(plan.file_writer_options.is_none());

        let (_big_dir, big_frags) = make_memory_plan_fragments(64, 10_000).await;
        let ten_cols = ArrowSchema::new(
            (0..10)
                .map(|i| ArrowField::new(format!("c{i}"), DataType::Int32, false))
                .collect::<Vec<_>>(),
        );
        let ten_write = Schema::try_from(&ten_cols).unwrap();
        let plan = plan_add_columns_concurrency(
            64,
            ADD_COLUMNS_DEFAULT_MEMORY_BUDGET_BYTES,
            ConcreteFileVersion::V2_1,
            &big_frags,
            &fixed_read,
            Some(&ten_cols),
            Some(&ten_write),
            Some(1024),
        );
        assert!(
            (2..64).contains(&plan.parallelism),
            "expected bounded parallelism in 2..64, got {}",
            plan.parallelism
        );
        assert!(
            plan.file_writer_options
                .as_ref()
                .and_then(|opts| opts.data_cache_bytes)
                .is_some(),
            "expected data_cache_bytes cap for multi-column concurrent updates"
        );

        let (_vec_dir, vec_frags) = make_memory_plan_fragments(64, 1_024).await;
        let vec_2048_read = ArrowSchema::new(vec![ArrowField::new(
            "vector",
            DataType::FixedSizeList(
                Arc::new(ArrowField::new("item", DataType::Float32, false)),
                2_048,
            ),
            false,
        )]);
        let plan = plan_add_columns_concurrency(
            64,
            ADD_COLUMNS_DEFAULT_MEMORY_BUDGET_BYTES,
            ConcreteFileVersion::V2_1,
            &vec_frags,
            &vec_2048_read,
            Some(&fixed_out),
            Some(&fixed_write),
            Some(8),
        );
        assert_eq!(plan.parallelism, 3);
        assert!(plan.file_writer_options.is_some());

        let plan = plan_add_columns_concurrency(
            64,
            add_columns_memory_budget_bytes(Some(256 * 1024 * 1024)),
            ConcreteFileVersion::V2_1,
            &vec_frags,
            &vec_2048_read,
            Some(&fixed_out),
            Some(&fixed_write),
            Some(8),
        );
        assert_eq!(plan.parallelism, 1);
        assert!(plan.file_writer_options.is_none());

        let vec_8192_read = ArrowSchema::new(vec![ArrowField::new(
            "vector",
            DataType::FixedSizeList(
                Arc::new(ArrowField::new("item", DataType::Float32, false)),
                8_192,
            ),
            false,
        )]);
        let plan = plan_add_columns_concurrency(
            64,
            ADD_COLUMNS_DEFAULT_MEMORY_BUDGET_BYTES,
            ConcreteFileVersion::V2_1,
            &vec_frags,
            &vec_8192_read,
            Some(&fixed_out),
            Some(&fixed_write),
            Some(8),
        );
        assert_eq!(plan.parallelism, 1);
        assert!(plan.file_writer_options.is_none());
    }

    /// V2 schema changes on a table carrying column-group state (scheme B).
    ///
    /// These tests pin the group-aware paths for `drop_columns`,
    /// `drop_column_group`, `name_column_group` and `alter_columns`: only a B
    /// table takes them, definitions change through the V2 group actions in
    /// one atomic composite, group ids/bases/high-water marks are preserved,
    /// and an L0 table keeps the legacy behavior.
    mod column_group_schema_v2 {
        use std::sync::Arc;

        use arrow_array::cast::AsArray;
        use arrow_array::{
            Array, ArrayRef, Int32Array, RecordBatch, RecordBatchIterator, StructArray,
        };
        use arrow_schema::{DataType, Field as ArrowField, Fields, Schema as ArrowSchema};
        use lance_core::Error;
        use lance_core::utils::tempfile::TempStrDir;
        use lance_index::IndexType;
        use lance_index::scalar::ScalarIndexParams;
        use lance_table::feature_flags::FLAG_COLUMN_GROUP_LAYOUT;
        use lance_table::format::BasePath;

        use crate::dataset::{
            ColumnAlteration, ColumnGroupInfo, ColumnGroupKey, ColumnGroupMode, ColumnGroupSpec,
            ColumnGroupWriteMode, Dataset, NewColumnTransform, WriteParams,
        };
        use crate::index::DatasetIndexExt;

        const ROWS: usize = 8;
        const NAMED: (&str, &str) = ("traffic_light", "v1");

        fn flat_schema() -> Arc<ArrowSchema> {
            Arc::new(ArrowSchema::new(vec![
                ArrowField::new("id", DataType::Int32, false),
                ArrowField::new("a", DataType::Int32, true),
                ArrowField::new("b", DataType::Int32, false),
                ArrowField::new("c", DataType::Int32, true),
            ]))
        }

        fn flat_batch(schema: &Arc<ArrowSchema>) -> RecordBatch {
            let id: ArrayRef = Arc::new(Int32Array::from_iter_values(0..ROWS as i32));
            let a: ArrayRef = Arc::new(Int32Array::from_iter_values(100..100 + ROWS as i32));
            let b: ArrayRef = Arc::new(Int32Array::from_iter_values(200..200 + ROWS as i32));
            let c: ArrayRef = Arc::new(Int32Array::from(vec![
                Some(1),
                None,
                Some(3),
                None,
                Some(5),
                None,
                Some(7),
                None,
            ]));
            RecordBatch::try_new(schema.clone(), vec![id, a, b, c]).unwrap()
        }

        /// A B table whose initial four columns form one anonymous root group.
        async fn write_grouped(uri: &str, initial_bases: Option<Vec<BasePath>>) -> Dataset {
            let schema = flat_schema();
            let batch = flat_batch(&schema);
            let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
            Dataset::write(
                reader,
                uri,
                Some(WriteParams {
                    max_rows_per_file: ROWS,
                    column_groups: ColumnGroupMode::Fixed(4),
                    initial_bases,
                    skip_auto_cleanup: true,
                    ..Default::default()
                }),
            )
            .await
            .unwrap()
        }

        /// Add a new named group whose columns copy `source`.
        async fn add_named_group(
            dataset: &mut Dataset,
            key: (&str, &str),
            source: &str,
            columns: &[&str],
            base_id: Option<u32>,
        ) {
            let expressions = columns
                .iter()
                .map(|column| (column.to_string(), source.to_string()))
                .collect();
            dataset
                .add_columns_with_groups(
                    NewColumnTransform::SqlExpressions(expressions),
                    None,
                    None,
                    ColumnGroupSpec {
                        key: ColumnGroupKey {
                            name: key.0.to_string(),
                            version: key.1.to_string(),
                        },
                        mode: ColumnGroupWriteMode::NewGeneration,
                        columns: columns.iter().map(|column| (*column).to_string()).collect(),
                        base_id,
                    },
                )
                .await
                .unwrap();
        }

        async fn int_values(dataset: &Dataset, column: &str) -> Vec<i32> {
            let batch = dataset
                .scan()
                .project(&[column])
                .unwrap()
                .try_into_batch()
                .await
                .unwrap();
            batch
                .column(0)
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap()
                .values()
                .to_vec()
        }

        fn named_group(groups: &[ColumnGroupInfo], name: &str) -> ColumnGroupInfo {
            groups
                .iter()
                .find(|group| group.name.as_deref() == Some(name))
                .unwrap_or_else(|| panic!("missing named column group `{name}`"))
                .clone()
        }

        fn anonymous_group(groups: &[ColumnGroupInfo]) -> ColumnGroupInfo {
            groups
                .iter()
                .find(|group| group.name.is_none())
                .expect("missing anonymous column group")
                .clone()
        }

        fn registered_false_base(dataset: &Dataset) -> u32 {
            let base = dataset
                .manifest()
                .base_paths
                .iter()
                .find(|(_, base)| !base.is_dataset_root)
                .expect("expected a registered data-only base");
            *base.0
        }

        #[tokio::test]
        async fn drop_columns_updates_group_members_and_leaves_other_groups_alone() {
            let dir = TempStrDir::default();
            let uri = dir.as_ref();
            let mut dataset = write_grouped(uri, None).await;
            add_named_group(&mut dataset, NAMED, "id", &["tl_red", "tl_yellow"], None).await;

            let before = dataset.list_column_groups().unwrap();
            assert_eq!(before.len(), 2);
            let base_before = anonymous_group(&before);
            let named_before = named_group(&before, NAMED.0);
            let high_water = dataset.manifest().max_column_group_id;
            let version = dataset.manifest().version;
            let a_id = dataset.schema().field("a").unwrap().id;
            let expected_b = int_values(&dataset, "b").await;
            let expected_tl = int_values(&dataset, "tl_red").await;

            dataset.drop_columns(&["a"]).await.unwrap();

            assert_eq!(dataset.manifest().version, version + 1);
            assert!(dataset.schema().field("a").is_none());
            assert_eq!(int_values(&dataset, "b").await, expected_b);
            assert_eq!(int_values(&dataset, "tl_red").await, expected_tl);
            assert_eq!(dataset.manifest().max_column_group_id, high_water);

            let after = dataset.list_column_groups().unwrap();
            assert_eq!(after.len(), 2);
            let base_after = after
                .iter()
                .find(|group| group.group_id == base_before.group_id)
                .expect("the base group keeps its id");
            assert_eq!(base_after.base_id, base_before.base_id);
            assert_eq!(base_after.field_ids.len(), 3);
            assert!(!base_after.field_ids.contains(&a_id));
            assert_eq!(base_after.field_names, vec!["id", "b", "c"]);

            // The unaffected group keeps its object pointer as well as its id.
            let named_after = named_group(&after, NAMED.0);
            assert_eq!(named_after.field_ids, named_before.field_ids);
            assert_eq!(named_after.base_id, named_before.base_id);
            assert_eq!(named_after.manifest_path, named_before.manifest_path);
            assert_eq!(named_after.manifest_size, named_before.manifest_size);

            let reopened = Dataset::open(uri).await.unwrap();
            assert_eq!(reopened.list_column_groups().unwrap().len(), 2);
            assert!(reopened.schema().field("a").is_none());
            assert_eq!(int_values(&reopened, "b").await, expected_b);
            assert_eq!(int_values(&reopened, "tl_yellow").await, expected_tl);
        }

        #[tokio::test]
        async fn drop_columns_drops_the_group_with_its_last_member_and_never_reuses_the_id() {
            let dir = TempStrDir::default();
            let uri = dir.as_ref();
            let mut dataset = write_grouped(uri, None).await;
            add_named_group(&mut dataset, NAMED, "id", &["tl_red", "tl_yellow"], None).await;

            let before = dataset.list_column_groups().unwrap();
            let base_before = anonymous_group(&before);
            let named_before = named_group(&before, NAMED.0);
            let high_water = dataset.manifest().max_column_group_id.unwrap();
            let expected_tl = int_values(&dataset, "tl_red").await;

            dataset.drop_columns(&["id", "a", "b", "c"]).await.unwrap();

            assert!(dataset.schema().field("id").is_none());
            let after = dataset.list_column_groups().unwrap();
            assert_eq!(after.len(), 1);
            assert!(
                after
                    .iter()
                    .all(|group| group.group_id != base_before.group_id)
            );
            let named_after = named_group(&after, NAMED.0);
            assert_eq!(named_after.field_ids, named_before.field_ids);
            assert_eq!(named_after.manifest_path, named_before.manifest_path);
            // The high-water mark survives dropping the group, so its id is
            // never handed out again.
            assert_eq!(dataset.manifest().max_column_group_id, Some(high_water));
            assert_eq!(dataset.manifest().column_manifests.len(), 1);
            assert_ne!(
                dataset.manifest().reader_feature_flags & FLAG_COLUMN_GROUP_LAYOUT,
                0
            );
            assert_eq!(int_values(&dataset, "tl_yellow").await, expected_tl);

            add_named_group(
                &mut dataset,
                ("fresh", "v1"),
                "tl_red",
                &["fresh_col"],
                None,
            )
            .await;
            let fresh = named_group(&dataset.list_column_groups().unwrap(), "fresh");
            assert_eq!(fresh.group_id, high_water + 1);
            assert_eq!(dataset.manifest().max_column_group_id, Some(high_water + 1));
        }

        fn nested_schema() -> Arc<ArrowSchema> {
            Arc::new(ArrowSchema::new(vec![
                ArrowField::new("id", DataType::Int32, false),
                ArrowField::new(
                    "s",
                    DataType::Struct(Fields::from(vec![
                        ArrowField::new("a", DataType::Int32, true),
                        ArrowField::new("b", DataType::Int32, true),
                    ])),
                    true,
                ),
            ]))
        }

        async fn write_nested_grouped(uri: &str) -> Dataset {
            let schema = nested_schema();
            let id: ArrayRef = Arc::new(Int32Array::from_iter_values(0..ROWS as i32));
            let a: ArrayRef = Arc::new(Int32Array::from_iter_values(100..100 + ROWS as i32));
            let b: ArrayRef = Arc::new(Int32Array::from_iter_values(200..200 + ROWS as i32));
            let s = StructArray::new(
                Fields::from(vec![
                    ArrowField::new("a", DataType::Int32, true),
                    ArrowField::new("b", DataType::Int32, true),
                ]),
                vec![a, b],
                None,
            );
            let batch =
                RecordBatch::try_new(schema.clone(), vec![id, Arc::new(s) as ArrayRef]).unwrap();
            let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
            Dataset::write(
                reader,
                uri,
                Some(WriteParams {
                    max_rows_per_file: ROWS,
                    column_groups: ColumnGroupMode::Fixed(2),
                    skip_auto_cleanup: true,
                    ..Default::default()
                }),
            )
            .await
            .unwrap()
        }

        #[tokio::test]
        async fn drop_columns_drops_nested_fields_deepest_first() {
            let dir = TempStrDir::default();
            let uri = dir.as_ref();
            let mut dataset = write_nested_grouped(uri).await;
            let group_before = dataset.list_column_groups().unwrap().remove(0);
            let s_id = dataset.schema().field("s").unwrap().id;
            assert_eq!(group_before.field_ids.len(), 2);
            assert!(group_before.field_ids.contains(&s_id));

            // Dropping a nested child drops only that field; the top-level
            // member and the group definition stay unchanged.
            dataset.drop_columns(&["s.a"]).await.unwrap();
            assert!(dataset.schema().field("s.a").is_none());
            assert!(dataset.schema().field("s.b").is_some());
            let groups = dataset.list_column_groups().unwrap();
            assert_eq!(groups.len(), 1);
            assert_eq!(groups[0].group_id, group_before.group_id);
            assert_eq!(groups[0].field_ids, group_before.field_ids);
            let batch = dataset
                .scan()
                .project(&["s"])
                .unwrap()
                .try_into_batch()
                .await
                .unwrap();
            let b = batch
                .column(0)
                .as_struct()
                .column_by_name("b")
                .unwrap()
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap();
            assert_eq!(
                b.values().to_vec(),
                (200..200 + ROWS as i32).collect::<Vec<_>>()
            );

            // Dropping the whole struct drops its remaining child first and
            // then removes the member from the group.
            let mut reopened = Dataset::open(uri).await.unwrap();
            reopened.drop_columns(&["s"]).await.unwrap();
            assert!(reopened.schema().field("s").is_none());
            let groups = reopened.list_column_groups().unwrap();
            assert_eq!(groups.len(), 1);
            assert_eq!(groups[0].group_id, group_before.group_id);
            assert_eq!(
                groups[0].field_ids,
                vec![reopened.schema().field("id").unwrap().id]
            );
            assert_eq!(
                int_values(&reopened, "id").await,
                (0..ROWS as i32).collect::<Vec<_>>()
            );
        }

        #[tokio::test]
        async fn drop_column_group_drops_members_and_group_atomically() {
            let dir = TempStrDir::default();
            let uri = dir.as_ref();
            let mut dataset = write_grouped(uri, None).await;
            add_named_group(&mut dataset, NAMED, "id", &["tl_red", "tl_yellow"], None).await;

            let before = dataset.list_column_groups().unwrap();
            let base_before = anonymous_group(&before);
            let high_water = dataset.manifest().max_column_group_id;
            let version = dataset.manifest().version;
            let expected_id = int_values(&dataset, "id").await;

            dataset.drop_column_group(NAMED.0, NAMED.1).await.unwrap();

            assert_eq!(dataset.manifest().version, version + 1);
            assert!(dataset.schema().field("tl_red").is_none());
            assert!(dataset.schema().field("tl_yellow").is_none());
            let after = dataset.list_column_groups().unwrap();
            assert_eq!(after.len(), 1);
            let base_after = anonymous_group(&after);
            assert_eq!(base_after.group_id, base_before.group_id);
            assert_eq!(base_after.field_ids, base_before.field_ids);
            assert_eq!(
                base_after.manifest_path, base_before.manifest_path,
                "an unrelated group object must not be rewritten"
            );
            assert_eq!(dataset.manifest().max_column_group_id, high_water);
            assert_eq!(int_values(&dataset, "id").await, expected_id);

            let error = dataset
                .drop_column_group(NAMED.0, NAMED.1)
                .await
                .unwrap_err();
            assert!(error.to_string().contains("does not exist"), "{error}");
            assert_eq!(dataset.manifest().version, version + 1);

            let reopened = Dataset::open(uri).await.unwrap();
            assert_eq!(reopened.list_column_groups().unwrap().len(), 1);
            assert!(reopened.schema().field("tl_red").is_none());
            assert_eq!(int_values(&reopened, "id").await, expected_id);
        }

        #[tokio::test]
        async fn drop_column_group_clears_its_owned_indices_in_the_same_operation() {
            let dir = TempStrDir::default();
            let uri = dir.as_ref();
            let base_dir = TempStrDir::default();
            let base_path = format!("file://{}", base_dir.as_ref());
            let mut dataset = write_grouped(
                uri,
                Some(vec![BasePath::new(
                    1,
                    base_path,
                    Some("labels".into()),
                    false,
                )]),
            )
            .await;
            let base_id = registered_false_base(&dataset);
            add_named_group(&mut dataset, NAMED, "id", &["tl_red", "tl_yellow"], None).await;
            let group = named_group(&dataset.list_column_groups().unwrap(), NAMED.0);

            // Build a group-owned index (a fast index placed on the registered
            // base) so dropping the group has index metadata to clear first.
            dataset
                .create_index_on_base(
                    &["tl_red"],
                    IndexType::BTree,
                    Some("tl_red_idx".to_string()),
                    &ScalarIndexParams::default(),
                    true,
                    base_id,
                )
                .await
                .unwrap();
            let indices = dataset.load_indices_by_name("tl_red_idx").await.unwrap();
            assert_eq!(indices.len(), 1);
            assert_eq!(indices[0].column_group_id, Some(group.group_id));

            dataset.drop_column_group(NAMED.0, NAMED.1).await.unwrap();

            assert!(
                dataset
                    .load_indices_by_name("tl_red_idx")
                    .await
                    .unwrap()
                    .is_empty()
            );
            assert!(dataset.schema().field("tl_red").is_none());
            assert_eq!(dataset.list_column_groups().unwrap().len(), 1);
            assert_ne!(
                dataset.manifest().reader_feature_flags & FLAG_COLUMN_GROUP_LAYOUT,
                0
            );

            let reopened = Dataset::open(uri).await.unwrap();
            assert!(
                reopened
                    .load_indices_by_name("tl_red_idx")
                    .await
                    .unwrap()
                    .is_empty()
            );
            assert!(reopened.schema().field("tl_red").is_none());
            assert_eq!(reopened.list_column_groups().unwrap().len(), 1);
        }

        #[tokio::test]
        async fn full_drop_of_a_non_root_group_is_refused_conservatively() {
            let dir = TempStrDir::default();
            let uri = dir.as_ref();
            let base_dir = TempStrDir::default();
            let base_path = format!("file://{}", base_dir.as_ref());
            let mut dataset = write_grouped(
                uri,
                Some(vec![BasePath::new(
                    1,
                    base_path,
                    Some("labels".into()),
                    false,
                )]),
            )
            .await;
            let base_id = registered_false_base(&dataset);
            add_named_group(
                &mut dataset,
                NAMED,
                "id",
                &["tl_red", "tl_yellow"],
                Some(base_id),
            )
            .await;
            let group = named_group(&dataset.list_column_groups().unwrap(), NAMED.0);
            assert_eq!(group.base_id, Some(base_id));
            let version = dataset.manifest().version;

            let error = dataset
                .drop_column_group(NAMED.0, NAMED.1)
                .await
                .unwrap_err();
            assert!(matches!(error, Error::NotSupported { .. }), "{error:?}");
            assert!(
                error.to_string().contains("stores its data on base"),
                "{error}"
            );
            assert_eq!(dataset.manifest().version, version);
            assert!(dataset.schema().field("tl_red").is_some());

            // Dropping only part of a non-root group is allowed: the group
            // keeps its id, base and remaining member.
            dataset.drop_columns(&["tl_red"]).await.unwrap();
            assert!(dataset.schema().field("tl_red").is_none());
            let after_partial = dataset.list_column_groups().unwrap();
            let group_after = named_group(&after_partial, NAMED.0);
            assert_eq!(group_after.group_id, group.group_id);
            assert_eq!(group_after.base_id, Some(base_id));
            assert_eq!(group_after.field_names, vec!["tl_yellow"]);

            // Dropping its last member would drop the whole group, which is
            // refused conservatively for a non-root base as well.
            let version = dataset.manifest().version;
            let error = dataset.drop_columns(&["tl_yellow"]).await.unwrap_err();
            assert!(matches!(error, Error::NotSupported { .. }), "{error:?}");
            assert_eq!(dataset.manifest().version, version);
            assert!(dataset.schema().field("tl_yellow").is_some());

            let reopened = Dataset::open(uri).await.unwrap();
            assert_eq!(
                int_values(&reopened, "tl_yellow").await,
                (0..ROWS as i32).collect::<Vec<_>>()
            );
        }

        #[tokio::test]
        async fn name_column_group_updates_only_the_definition() {
            let dir = TempStrDir::default();
            let uri = dir.as_ref();
            let mut dataset = write_grouped(uri, None).await;
            let before = dataset.list_column_groups().unwrap();
            assert_eq!(before.len(), 1);
            let group = before[0].clone();
            let high_water = dataset.manifest().max_column_group_id;
            let version = dataset.manifest().version;

            dataset
                .name_column_group(group.group_id, "price", "v1")
                .await
                .unwrap();
            assert_eq!(dataset.manifest().version, version + 1);
            let after = dataset.list_column_groups().unwrap();
            assert_eq!(after.len(), 1);
            let named = &after[0];
            assert_eq!(named.group_id, group.group_id);
            assert_eq!(named.name.as_deref(), Some("price"));
            assert_eq!(named.version.as_deref(), Some("v1"));
            assert_eq!(named.field_ids, group.field_ids);
            assert_eq!(named.base_id, group.base_id);
            assert_eq!(named.manifest_path, group.manifest_path);
            assert_eq!(named.manifest_size, group.manifest_size);
            assert_eq!(dataset.manifest().max_column_group_id, high_water);

            // Renaming again keeps the id and the object pointer.
            dataset
                .name_column_group(group.group_id, "cost", "v2")
                .await
                .unwrap();
            let mut renamed = dataset.list_column_groups().unwrap();
            let renamed = renamed.remove(0);
            assert_eq!(
                (renamed.name.as_deref(), renamed.version.as_deref()),
                (Some("cost"), Some("v2"))
            );
            assert_eq!(renamed.manifest_path, group.manifest_path);

            let reopened = Dataset::open(uri).await.unwrap();
            let listed = reopened.list_column_groups().unwrap();
            assert_eq!(listed[0].name.as_deref(), Some("cost"));
            assert_eq!(listed[0].manifest_path, group.manifest_path);

            // Another group may not take a key that is already in use.
            add_named_group(&mut dataset, ("other", "v1"), "id", &["other_col"], None).await;
            let other_id = named_group(&dataset.list_column_groups().unwrap(), "other").group_id;
            let version = dataset.manifest().version;
            let error = dataset
                .name_column_group(other_id, "cost", "v2")
                .await
                .unwrap_err();
            assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
            assert!(error.to_string().contains("already names group"), "{error}");
            assert_eq!(dataset.manifest().version, version);

            // Empty, overlong and unknown keys fail before any commit.
            let error = dataset
                .name_column_group(other_id, "", "v1")
                .await
                .unwrap_err();
            assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
            let error = dataset
                .name_column_group(other_id, &"x".repeat(129), "v1")
                .await
                .unwrap_err();
            assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
            let error = dataset.name_column_group(99, "x", "v1").await.unwrap_err();
            assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
            assert_eq!(dataset.manifest().version, version);
        }

        #[tokio::test]
        async fn alter_columns_on_b_layout_uses_alter_field_actions() {
            let dir = TempStrDir::default();
            let uri = dir.as_ref();
            let mut dataset = write_grouped(uri, None).await;
            let group_before = dataset.list_column_groups().unwrap().remove(0);
            let a_id = dataset.schema().field("a").unwrap().id;
            let a_values = int_values(&dataset, "a").await;
            let version = dataset.manifest().version;

            dataset
                .alter_columns(&[ColumnAlteration::new("a".into())
                    .rename("a2".into())
                    .set_nullable(false)])
                .await
                .unwrap();
            assert_eq!(dataset.manifest().version, version + 1);
            let renamed = dataset.schema().field("a2").expect("renamed column");
            assert_eq!(renamed.id, a_id, "a rename keeps the field id");
            assert!(!renamed.nullable);
            assert!(dataset.schema().field("a").is_none());
            assert_eq!(int_values(&dataset, "a2").await, a_values);
            let group_after = dataset.list_column_groups().unwrap().remove(0);
            assert_eq!(group_after.group_id, group_before.group_id);
            assert_eq!(group_after.base_id, group_before.base_id);
            assert_eq!(
                group_after.field_ids, group_before.field_ids,
                "group membership is by field id, so a rename leaves it unchanged"
            );
            assert_eq!(
                group_after.manifest_path, group_before.manifest_path,
                "a rename does not rebuild the group object"
            );

            // Tightening a column that still holds NULLs is refused, unchanged.
            let version = dataset.manifest().version;
            let error = dataset
                .alter_columns(&[ColumnAlteration::new("c".into()).set_nullable(false)])
                .await
                .unwrap_err();
            assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
            assert!(
                error.to_string().contains("contains NULL values"),
                "{error}"
            );
            assert_eq!(dataset.manifest().version, version);

            // A cast reassigns field ids; it is refused on the B layout for now.
            let error = dataset
                .alter_columns(&[ColumnAlteration::new("b".into()).cast_to(DataType::Int64)])
                .await
                .unwrap_err();
            assert!(matches!(error, Error::NotSupported { .. }), "{error:?}");
            assert!(error.to_string().contains("Casting columns"), "{error}");
            assert_eq!(dataset.manifest().version, version);

            // Renaming onto a sibling is refused without publishing anything.
            let error = dataset
                .alter_columns(&[ColumnAlteration::new("a2".into()).rename("b".into())])
                .await
                .unwrap_err();
            assert!(matches!(error, Error::Schema { .. }), "{error:?}");
            assert!(
                error.to_string().contains("Duplicate field name"),
                "{error}"
            );
            assert_eq!(dataset.manifest().version, version);

            // A top-level system name is refused by the apply layer.
            let error = dataset
                .alter_columns(&[ColumnAlteration::new("a2".into()).rename("_rowid".into())])
                .await
                .unwrap_err();
            assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
            assert!(error.to_string().contains("reserved name"), "{error}");
            assert_eq!(dataset.manifest().version, version);

            let reopened = Dataset::open(uri).await.unwrap();
            assert!(reopened.schema().field("a2").is_some());
            assert!(reopened.schema().field("a").is_none());
            assert_eq!(
                reopened.list_column_groups().unwrap()[0].field_ids,
                group_before.field_ids
            );
        }

        #[tokio::test]
        async fn drop_column_group_on_an_empty_s2_group_removes_only_that_group() {
            let dir = TempStrDir::default();
            let uri = dir.as_ref();
            let schema = flat_schema();
            let empty = RecordBatch::new_empty(schema.clone());
            let reader = RecordBatchIterator::new(vec![Ok(empty)], schema);
            let mut dataset = Dataset::write(
                reader,
                uri,
                Some(WriteParams {
                    max_rows_per_file: ROWS,
                    column_groups: ColumnGroupMode::Fixed(2),
                    skip_auto_cleanup: true,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
            // A zero-row create persists S2 groups (members, no data files):
            // `[id, a]` and `[b, c]`.
            let before = dataset.list_column_groups().unwrap();
            assert_eq!(before.len(), 2);
            let target = before[0].clone();
            let other = before[1].clone();
            assert!(dataset.manifest().fragments.is_empty());
            dataset
                .name_column_group(target.group_id, "empty_group", "v1")
                .await
                .unwrap();
            let high_water = dataset.manifest().max_column_group_id;
            let version = dataset.manifest().version;

            dataset
                .drop_column_group("empty_group", "v1")
                .await
                .unwrap();
            assert_eq!(dataset.manifest().version, version + 1);
            assert!(dataset.schema().field("id").is_none());
            assert!(dataset.schema().field("a").is_none());
            assert!(dataset.schema().field("b").is_some());
            assert!(dataset.schema().field("c").is_some());
            let after = dataset.list_column_groups().unwrap();
            assert_eq!(after.len(), 1);
            assert_eq!(after[0].group_id, other.group_id);
            assert_eq!(after[0].field_ids, other.field_ids);
            assert_eq!(
                after[0].manifest_path, other.manifest_path,
                "the surviving S2 group object must not be rewritten"
            );
            assert_eq!(dataset.manifest().max_column_group_id, high_water);
            assert_ne!(
                dataset.manifest().reader_feature_flags & FLAG_COLUMN_GROUP_LAYOUT,
                0
            );

            let reopened = Dataset::open(uri).await.unwrap();
            assert_eq!(reopened.count_rows(None).await.unwrap(), 0);
            assert_eq!(reopened.list_column_groups().unwrap().len(), 1);
            assert!(reopened.schema().field("id").is_none());
            assert!(reopened.schema().field("b").is_some());
        }
    }

    mod column_group_q4 {
        use std::sync::Arc;

        use arrow_array::{Array, ArrayRef, Int32Array, RecordBatch, RecordBatchIterator};
        use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
        use bytes::Bytes;
        use futures::stream::TryStreamExt;
        use lance_core::Error;
        use lance_core::utils::tempfile::TempStrDir;
        use lance_file::version::LanceFileVersion;
        use lance_index::IndexType;
        use lance_index::scalar::ScalarIndexParams;
        use lance_table::format::{BasePath, ColumnManifest, IndexMetadata};
        use lance_table::io::column_manifest::read_column_manifest_checked;
        use lance_table::io::manifest::read_manifest_indexes;

        use crate::dataset::{
            ColumnGroupInfo, ColumnGroupKey, ColumnGroupMode, ColumnGroupSpec,
            ColumnGroupWriteMode, Dataset, NewColumnTransform, WriteParams,
        };
        use crate::index::DatasetIndexExt;

        use super::super::move_column_group_with_limit;

        const ROWS: usize = 8;
        const NAMED: (&str, &str) = ("traffic_light", "v1");

        fn q4_schema() -> Arc<ArrowSchema> {
            Arc::new(ArrowSchema::new(vec![
                ArrowField::new("id", DataType::Int32, false),
                ArrowField::new("a", DataType::Int32, true),
                ArrowField::new("b", DataType::Int32, false),
                ArrowField::new("c", DataType::Int32, true),
            ]))
        }

        /// Two fragments so a group has more than one data file to move and the
        /// action-count estimate is non-trivial.
        fn q4_batches(schema: &Arc<ArrowSchema>, fragments: usize) -> Vec<RecordBatch> {
            (0..fragments)
                .map(|fragment| {
                    let base = (fragment * 1000) as i32;
                    let columns = vec![
                        Arc::new(Int32Array::from_iter_values(0..ROWS as i32)) as ArrayRef,
                        Arc::new(Int32Array::from_iter_values(
                            (100 + base)..(100 + base + ROWS as i32),
                        )) as ArrayRef,
                        Arc::new(Int32Array::from_iter_values(
                            (200 + base)..(200 + base + ROWS as i32),
                        )) as ArrayRef,
                        Arc::new(Int32Array::from_iter_values(
                            (300 + base)..(300 + base + ROWS as i32),
                        )) as ArrayRef,
                    ];
                    RecordBatch::try_new(schema.clone(), columns).unwrap()
                })
                .collect()
        }

        struct Q4Bases {
            base1: tempfile::TempDir,
            base2: tempfile::TempDir,
            base1_id: u32,
            base2_id: u32,
        }

        /// An anonymous root group (`id`, `a`, `b`, `c`) plus two registered
        /// false bases.
        async fn write_q4_dataset(uri: &str) -> (Dataset, Q4Bases) {
            let base1 = tempfile::tempdir().unwrap();
            let base2 = tempfile::tempdir().unwrap();
            let schema = q4_schema();
            let batches = q4_batches(&schema, 2);
            let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema);
            let dataset = Dataset::write(
                reader,
                uri,
                Some(WriteParams {
                    max_rows_per_file: ROWS,
                    column_groups: ColumnGroupMode::Fixed(4),
                    initial_bases: Some(vec![
                        BasePath::new(
                            1,
                            format!("file://{}", base1.path().display()),
                            Some("q4-base-a".into()),
                            false,
                        ),
                        BasePath::new(
                            2,
                            format!("file://{}", base2.path().display()),
                            Some("q4-base-b".into()),
                            false,
                        ),
                    ]),
                    skip_auto_cleanup: true,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
            let base1_id = base_id_for_path(&dataset, base1.path());
            let base2_id = base_id_for_path(&dataset, base2.path());
            (
                dataset,
                Q4Bases {
                    base1,
                    base2,
                    base1_id,
                    base2_id,
                },
            )
        }

        fn base_id_for_path(dataset: &Dataset, path: &std::path::Path) -> u32 {
            let needle = path.to_str().unwrap();
            dataset
                .manifest()
                .base_paths
                .iter()
                .find_map(|(id, base)| base.path.contains(needle).then_some(*id))
                .unwrap_or_else(|| {
                    panic!(
                        "base at {needle} is not registered: {:?}",
                        dataset.manifest().base_paths
                    )
                })
        }

        /// Add a named one-column group copying `source` onto `base_id`.
        async fn add_named_group(
            dataset: &mut Dataset,
            key: (&str, &str),
            source: &str,
            columns: &[&str],
            base_id: Option<u32>,
        ) {
            let expressions = columns
                .iter()
                .map(|column| (column.to_string(), source.to_string()))
                .collect();
            dataset
                .add_columns_with_groups(
                    NewColumnTransform::SqlExpressions(expressions),
                    None,
                    None,
                    ColumnGroupSpec {
                        key: ColumnGroupKey {
                            name: key.0.to_string(),
                            version: key.1.to_string(),
                        },
                        mode: ColumnGroupWriteMode::NewGeneration,
                        columns: columns.iter().map(|column| (*column).to_string()).collect(),
                        base_id,
                    },
                )
                .await
                .unwrap();
        }

        fn group_info(dataset: &Dataset, name: &str) -> ColumnGroupInfo {
            dataset
                .list_column_groups()
                .unwrap()
                .into_iter()
                .find(|group| group.name.as_deref() == Some(name))
                .unwrap_or_else(|| panic!("missing group `{name}`"))
        }

        async fn group_object(dataset: &Dataset, group_id: u32) -> ColumnManifest {
            let reference = dataset
                .manifest()
                .column_manifests
                .iter()
                .find(|reference| reference.group_id == group_id)
                .expect("group reference");
            let (store, path) = dataset
                .table_view()
                .group_manifest_location(reference)
                .await
                .unwrap();
            read_column_manifest_checked(
                store.as_ref(),
                &path,
                &reference.manifest_path,
                reference.manifest_size,
            )
            .await
            .unwrap()
        }

        async fn root_indexes(dataset: &Dataset) -> Vec<IndexMetadata> {
            read_manifest_indexes(
                dataset.table_state.storage.as_ref(),
                dataset.manifest_location(),
                dataset.manifest(),
            )
            .await
            .unwrap()
        }

        async fn index_by_name(dataset: &Dataset, name: &str) -> IndexMetadata {
            let mut found = dataset.load_indices_by_name(name).await.unwrap();
            assert_eq!(found.len(), 1, "index `{name}` should have one segment");
            found.remove(0)
        }

        async fn int_values(dataset: &Dataset, column: &str) -> Vec<i32> {
            let batch = dataset
                .scan()
                .project(&[column])
                .unwrap()
                .try_into_batch()
                .await
                .unwrap();
            batch
                .column(0)
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap()
                .values()
                .to_vec()
        }

        async fn filtered_rows(dataset: &Dataset, filter: &str) -> usize {
            let batches = dataset
                .scan()
                .filter(filter)
                .unwrap()
                .try_into_stream()
                .await
                .unwrap()
                .try_collect::<Vec<_>>()
                .await
                .unwrap();
            batches.iter().map(|batch| batch.num_rows()).sum()
        }

        /// With no co-located index, Q4 commits its V2 data transaction once.
        /// The group id, high-water mark and unrelated groups do not change,
        /// the old version still reads from the source base, and the old group
        /// object stays for it.
        #[tokio::test]
        async fn move_group_without_colocated_index_commits_once() {
            let dir = TempStrDir::default();
            let uri = dir.as_ref();
            let (mut dataset, bases) = write_q4_dataset(uri).await;
            add_named_group(&mut dataset, NAMED, "a", &["tl_red"], Some(bases.base1_id)).await;

            let before = dataset.list_column_groups().unwrap();
            let moved_before = group_info(&dataset, "traffic_light");
            let root_before = before
                .iter()
                .find(|group| group.group_id != moved_before.group_id)
                .unwrap()
                .clone();
            assert_eq!(moved_before.base_id, Some(bases.base1_id));
            let expected_tl = int_values(&dataset, "tl_red").await;
            let expected_a = int_values(&dataset, "a").await;
            let version_before = dataset.version_id();
            let high_water = dataset.manifest().max_column_group_id;
            let old_object = bases.base1.path().join(&moved_before.manifest_path);
            assert!(old_object.is_file(), "precondition: group object on base 1");

            dataset
                .move_column_group("traffic_light", "v1", bases.base2_id)
                .await
                .unwrap();

            assert_eq!(
                dataset.version_id(),
                version_before + 1,
                "a group without a co-located index moves in one data commit"
            );
            assert_eq!(dataset.manifest().max_column_group_id, high_water);
            let moved_after = group_info(&dataset, "traffic_light");
            assert_eq!(moved_after.group_id, moved_before.group_id);
            assert_eq!(moved_after.base_id, Some(bases.base2_id));
            assert_eq!(moved_after.field_ids, moved_before.field_ids);
            let root_after = dataset
                .list_column_groups()
                .unwrap()
                .into_iter()
                .find(|group| group.group_id == root_before.group_id)
                .unwrap();
            assert_eq!(root_after.base_id, None);
            assert_eq!(
                root_after.manifest_path, root_before.manifest_path,
                "an unrelated root group object must not be rewritten"
            );
            let group = group_object(&dataset, moved_after.group_id).await;
            assert!(!group.fragments.is_empty());
            assert!(
                group
                    .fragments
                    .iter()
                    .flat_map(|fragment| fragment.files.iter())
                    .all(|file| file.base_id == Some(bases.base2_id)),
                "all moved group files must live on the target base"
            );
            assert!(
                old_object.is_file(),
                "the old version's group object must stay on the source base"
            );

            let reopened = Dataset::open(uri).await.unwrap();
            assert_eq!(int_values(&reopened, "tl_red").await, expected_tl);
            assert_eq!(int_values(&reopened, "a").await, expected_a);
            let old = reopened.checkout_version(version_before).await.unwrap();
            assert_eq!(
                group_info(&old, "traffic_light").base_id,
                Some(bases.base1_id)
            );
            assert_eq!(int_values(&old, "tl_red").await, expected_tl);
            assert_eq!(int_values(&old, "a").await, expected_a);
        }

        /// A co-located group-owned index moves in a second commit with the
        /// same UUID, owner, files and content digest. The version between the
        /// commits is readable; an index relocation failure leaves that
        /// intermediate version, and retrying converges without touching data.
        #[tokio::test]
        async fn colocated_index_follows_the_group_in_a_second_commit_and_retry_converges() {
            let dir = TempStrDir::default();
            let uri = dir.as_ref();
            let (mut dataset, bases) = write_q4_dataset(uri).await;
            add_named_group(&mut dataset, NAMED, "a", &["tl_red"], Some(bases.base1_id)).await;
            let group = group_info(&dataset, "traffic_light");
            dataset
                .create_index_on_base(
                    &["tl_red"],
                    IndexType::BTree,
                    Some("tl_idx".to_string()),
                    &ScalarIndexParams::default(),
                    true,
                    bases.base1_id,
                )
                .await
                .unwrap();
            dataset
                .create_index(
                    &["tl_red"],
                    IndexType::BTree,
                    Some("tl_global".to_string()),
                    &ScalarIndexParams::default(),
                    true,
                )
                .await
                .unwrap();

            let colocated = index_by_name(&dataset, "tl_idx").await;
            assert_eq!(colocated.column_group_id, Some(group.group_id));
            assert_eq!(colocated.base_id, Some(bases.base1_id));
            let global = index_by_name(&dataset, "tl_global").await;
            assert_eq!(global.column_group_id, None);
            assert_eq!(global.base_id, None);
            let uuid = colocated.uuid;
            let digest = colocated.content_digest.clone();
            let files = colocated.files.clone().expect("digest-bearing index files");
            assert!(!files.is_empty());
            let expected = int_values(&dataset, "tl_red").await;
            let version_before = dataset.version_id();
            let group_id = group.group_id;

            // Block only the second commit: an unexpected object already sits
            // in the relocation target directory.
            let target_store = dataset.storage(Some(bases.base2_id)).await.unwrap();
            let target_index_dir = dataset
                .index_dir_for_base(Some(bases.base2_id))
                .unwrap()
                .join(uuid.to_string());
            let stray = target_index_dir.clone().join("stray.idx");
            target_store
                .put(&stray, &Bytes::from_static(b"stray"))
                .await
                .unwrap();
            let error = dataset
                .move_column_group("traffic_light", "v1", bases.base2_id)
                .await
                .unwrap_err();
            assert!(
                error.to_string().contains("unexpected object"),
                "unexpected error: {error}"
            );

            // Intermediate version: the data commit landed, the index did not.
            let intermediate = Dataset::open(uri).await.unwrap();
            assert_eq!(
                intermediate.version_id(),
                version_before + 1,
                "only the data commit should have landed"
            );
            let mid_group = group_info(&intermediate, "traffic_light");
            assert_eq!(mid_group.group_id, group_id);
            assert_eq!(mid_group.base_id, Some(bases.base2_id));
            let mid_index = index_by_name(&intermediate, "tl_idx").await;
            assert_eq!(mid_index.uuid, uuid);
            assert_eq!(mid_index.base_id, Some(bases.base1_id));
            assert_eq!(mid_index.column_group_id, Some(group_id));
            assert_eq!(mid_index.content_digest, digest);
            let mid_global = index_by_name(&intermediate, "tl_global").await;
            assert_eq!(mid_global.base_id, None);
            assert_eq!(mid_global.column_group_id, None);
            let mid_root_names: Vec<String> = root_indexes(&intermediate)
                .await
                .into_iter()
                .map(|index| index.name)
                .collect();
            assert_eq!(
                mid_root_names,
                vec!["tl_global".to_string()],
                "the root section must not hold a copy of the group-owned index"
            );
            assert_eq!(int_values(&intermediate, "tl_red").await, expected);
            assert!(
                filtered_rows(&intermediate, "tl_red = 100").await > 0,
                "the co-located index must still answer queries in the intermediate version"
            );

            // Retry after clearing the obstruction: only the index commit lands.
            let intermediate_store = intermediate.storage(Some(bases.base2_id)).await.unwrap();
            intermediate_store.delete(&stray).await.unwrap();
            let mut retry = intermediate;
            retry
                .move_column_group("traffic_light", "v1", bases.base2_id)
                .await
                .unwrap();
            assert_eq!(
                retry.version_id(),
                version_before + 2,
                "the retry must commit only the index relocation"
            );
            // Reopen so the index-section position matches the committed
            // manifest bytes; the in-memory manifest of the committing handle
            // is not refreshed with the written section offset.
            let finished = Dataset::open(uri).await.unwrap();
            assert_eq!(finished.version_id(), version_before + 2);
            let final_index = index_by_name(&finished, "tl_idx").await;
            assert_eq!(final_index.uuid, uuid, "relocation keeps the segment UUID");
            assert_eq!(final_index.column_group_id, Some(group_id));
            assert_eq!(final_index.base_id, Some(bases.base2_id));
            assert_eq!(
                final_index.content_digest, digest,
                "relocation keeps the content digest"
            );
            assert_eq!(
                final_index.files,
                Some(files.clone()),
                "relocation keeps the same files (path/size/digest)"
            );
            let final_target_dir = finished
                .index_dir_for_base(Some(bases.base2_id))
                .unwrap()
                .join(uuid.to_string());
            let final_target_store = finished.storage(Some(bases.base2_id)).await.unwrap();
            for file in &files {
                assert!(
                    final_target_store
                        .exists(&final_target_dir.clone().join(file.path.as_str()))
                        .await
                        .unwrap(),
                    "index file {} must exist on the target base",
                    file.path
                );
                assert!(
                    bases
                        .base1
                        .path()
                        .join(uuid.to_string())
                        .join(file.path.as_str())
                        .is_file(),
                    "the source copy of {} must stay for old versions",
                    file.path
                );
            }
            let final_global = index_by_name(&finished, "tl_global").await;
            assert_eq!(final_global.base_id, None);
            assert_eq!(final_global.column_group_id, None);
            let final_root_names: Vec<String> = root_indexes(&finished)
                .await
                .into_iter()
                .map(|index| index.name)
                .collect();
            assert_eq!(final_root_names, vec!["tl_global".to_string()]);
            assert_eq!(int_values(&finished, "tl_red").await, expected);
            assert!(filtered_rows(&finished, "tl_red = 100").await > 0);

            // The version before the move reads from the source base.
            let old = finished.checkout_version(version_before).await.unwrap();
            assert_eq!(
                group_info(&old, "traffic_light").base_id,
                Some(bases.base1_id)
            );
            assert_eq!(
                index_by_name(&old, "tl_idx").await.base_id,
                Some(bases.base1_id)
            );
            assert_eq!(int_values(&old, "tl_red").await, expected);

            // A further call is a no-op: data is already there and the index
            // is already relocated.
            let mut again = Dataset::open(uri).await.unwrap();
            again
                .move_column_group("traffic_light", "v1", bases.base2_id)
                .await
                .unwrap();
            assert_eq!(
                again.version_id(),
                version_before + 2,
                "a repeated move must not allocate a version"
            );
        }

        /// A root group (data base `None`) moves to a false base. Its explicit
        /// fast index on another base and its root/global index stay put; the
        /// intermediate state moves the group object and data only.
        #[tokio::test]
        async fn root_group_moves_to_false_base_leaving_explicit_fast_and_global_indices() {
            let dir = TempStrDir::default();
            let uri = dir.as_ref();
            let (mut dataset, bases) = write_q4_dataset(uri).await;
            let root_before = dataset
                .list_column_groups()
                .unwrap()
                .into_iter()
                .find(|group| group.base_id.is_none())
                .expect("the anonymous root group");
            let root_group = root_before.group_id;
            dataset
                .name_column_group(root_group, "root_group", "v1")
                .await
                .unwrap();

            // A group-owned index placed explicitly on the other false base,
            // and a root/global index over the same group's fields.
            dataset
                .create_index_on_base(
                    &["a"],
                    IndexType::BTree,
                    Some("fast_a".to_string()),
                    &ScalarIndexParams::default(),
                    true,
                    bases.base2_id,
                )
                .await
                .unwrap();
            dataset
                .create_index(
                    &["b"],
                    IndexType::BTree,
                    Some("global_b".to_string()),
                    &ScalarIndexParams::default(),
                    true,
                )
                .await
                .unwrap();
            let fast = index_by_name(&dataset, "fast_a").await;
            assert_eq!(fast.column_group_id, Some(root_group));
            assert_eq!(fast.base_id, Some(bases.base2_id));
            let global = index_by_name(&dataset, "global_b").await;
            assert_eq!(global.column_group_id, None);
            assert_eq!(global.base_id, None);
            let expected_a = int_values(&dataset, "a").await;
            let expected_b = int_values(&dataset, "b").await;
            let version_before = dataset.version_id();

            dataset
                .move_column_group("root_group", "v1", bases.base1_id)
                .await
                .unwrap();

            assert_eq!(
                dataset.version_id(),
                version_before + 1,
                "explicit fast and root/global indices must not trigger an index commit"
            );
            let moved = group_info(&dataset, "root_group");
            assert_eq!(moved.group_id, root_group);
            assert_eq!(moved.base_id, Some(bases.base1_id));
            let fast_after = index_by_name(&dataset, "fast_a").await;
            assert_eq!(fast_after.uuid, fast.uuid);
            assert_eq!(fast_after.column_group_id, Some(root_group));
            assert_eq!(
                fast_after.base_id,
                Some(bases.base2_id),
                "an explicit fast index must stay on its base"
            );
            let global_after = index_by_name(&dataset, "global_b").await;
            assert_eq!(global_after.uuid, global.uuid);
            assert_eq!(global_after.column_group_id, None);
            assert_eq!(global_after.base_id, None);
            let reopened = Dataset::open(uri).await.unwrap();
            let root_names: Vec<String> = root_indexes(&reopened)
                .await
                .into_iter()
                .map(|index| index.name)
                .collect();
            assert_eq!(
                root_names,
                vec!["global_b".to_string()],
                "the root section keeps only the root/global index"
            );
            let group = group_object(&dataset, root_group).await;
            assert!(!group.fragments.is_empty());
            assert!(
                group
                    .fragments
                    .iter()
                    .flat_map(|fragment| fragment.files.iter())
                    .all(|file| file.base_id == Some(bases.base1_id)),
                "the root group's data files must move to the target base"
            );

            assert_eq!(int_values(&reopened, "a").await, expected_a);
            assert_eq!(int_values(&reopened, "b").await, expected_b);
            assert!(
                filtered_rows(&reopened, "a = 100").await > 0,
                "the explicit fast index still answers from its base"
            );
            let old = reopened.checkout_version(version_before).await.unwrap();
            assert_eq!(group_info(&old, "root_group").base_id, None);
            assert_eq!(
                index_by_name(&old, "fast_a").await.base_id,
                Some(bases.base2_id)
            );
            assert_eq!(int_values(&old, "a").await, expected_a);
        }

        /// Q4 refuses a target base that is not registered in the read version
        /// and a registered dataset-root base, before copying or committing.
        #[tokio::test]
        async fn move_group_rejects_unregistered_and_true_bases() {
            let dir = TempStrDir::default();
            let uri = dir.as_ref();
            let (mut dataset, bases) = write_q4_dataset(uri).await;
            add_named_group(&mut dataset, NAMED, "a", &["tl_red"], Some(bases.base1_id)).await;
            let version_before = dataset.version_id();
            let error = dataset
                .move_column_group("traffic_light", "v1", 99)
                .await
                .unwrap_err();
            assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
            assert!(error.to_string().contains("not registered"), "{error}");
            assert_eq!(dataset.version_id(), version_before);
            assert_eq!(
                group_info(&dataset, "traffic_light").base_id,
                Some(bases.base1_id)
            );

            // A base that is registered but points at another dataset's root
            // (`is_dataset_root == true`) cannot hold group data.
            let true_dir = TempStrDir::default();
            let data_base = tempfile::tempdir().unwrap();
            let true_base = tempfile::tempdir().unwrap();
            let schema = q4_schema();
            let batches = q4_batches(&schema, 2);
            let mut dataset = Dataset::write(
                RecordBatchIterator::new(batches.into_iter().map(Ok), schema),
                true_dir.as_ref(),
                Some(WriteParams {
                    max_rows_per_file: ROWS,
                    column_groups: ColumnGroupMode::Fixed(4),
                    initial_bases: Some(vec![
                        BasePath::new(
                            1,
                            format!("file://{}", data_base.path().display()),
                            Some("q4-data".into()),
                            false,
                        ),
                        BasePath::new(
                            2,
                            format!("file://{}", true_base.path().display()),
                            Some("other-root".into()),
                            true,
                        ),
                    ]),
                    skip_auto_cleanup: true,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
            let data_id = base_id_for_path(&dataset, data_base.path());
            let true_id = base_id_for_path(&dataset, true_base.path());
            assert!(dataset.manifest().base_paths[&true_id].is_dataset_root);
            add_named_group(&mut dataset, NAMED, "a", &["tl_red"], Some(data_id)).await;
            let version_before = dataset.version_id();
            let error = dataset
                .move_column_group("traffic_light", "v1", true_id)
                .await
                .unwrap_err();
            assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
            assert!(
                error.to_string().contains("is_dataset_root=true"),
                "{error}"
            );
            assert_eq!(dataset.version_id(), version_before);
            assert_eq!(group_info(&dataset, "traffic_light").base_id, Some(data_id));
            assert_eq!(
                std::fs::read_dir(true_base.path()).unwrap().count(),
                0,
                "a refused move must not write anything to the true base"
            );
        }

        /// The Q4 data commit refuses a plan above the action limit before
        /// copying or committing; the boundary value is allowed.
        #[tokio::test]
        async fn move_group_refuses_a_plan_above_the_data_action_limit() {
            let dir = TempStrDir::default();
            let uri = dir.as_ref();
            let (mut dataset, bases) = write_q4_dataset(uri).await;
            add_named_group(&mut dataset, NAMED, "a", &["tl_red"], Some(bases.base1_id)).await;
            let group = group_info(&dataset, "traffic_light");
            let file_count: usize = group_object(&dataset, group.group_id)
                .await
                .fragments
                .iter()
                .map(|fragment| fragment.files.len())
                .sum();
            assert!(file_count >= 1, "precondition: group has data files");
            let needed = 2 * file_count + 1;
            let version_before = dataset.version_id();
            let error = move_column_group_with_limit(
                &mut dataset,
                "traffic_light",
                "v1",
                bases.base2_id,
                needed - 1,
            )
            .await
            .unwrap_err();
            assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
            let message = error.to_string();
            assert!(
                message.contains("Q4 data action limit") && message.contains("resource limit"),
                "{message}"
            );
            assert_eq!(
                dataset.version_id(),
                version_before,
                "a refused move must not commit"
            );
            assert_eq!(
                group_info(&dataset, "traffic_light").base_id,
                Some(bases.base1_id)
            );
            assert_eq!(
                std::fs::read_dir(bases.base2.path()).unwrap().count(),
                0,
                "a refused move must not copy data to the target base"
            );

            // The same move at the boundary is allowed.
            move_column_group_with_limit(
                &mut dataset,
                "traffic_light",
                "v1",
                bases.base2_id,
                needed,
            )
            .await
            .unwrap();
            assert_eq!(dataset.version_id(), version_before + 1);
            assert_eq!(
                group_info(&dataset, "traffic_light").base_id,
                Some(bases.base2_id)
            );
        }

        /// A legacy V1 file can only be tombstoned whole. When V1 data spans
        /// more than one group, moving one group cannot split the file, so Q4
        /// refuses it before committing.
        #[tokio::test]
        async fn legacy_v1_cross_group_data_is_refused() {
            let dir = TempStrDir::default();
            let uri = dir.as_ref();
            let base = tempfile::tempdir().unwrap();
            let schema = q4_schema();
            let batches = q4_batches(&schema, 2);
            let mut dataset = Dataset::write(
                RecordBatchIterator::new(batches.into_iter().map(Ok), schema),
                uri,
                Some(WriteParams {
                    max_rows_per_file: ROWS,
                    data_storage_version: Some(LanceFileVersion::Legacy),
                    column_groups: ColumnGroupMode::Fixed(2),
                    initial_bases: Some(vec![BasePath::new(
                        1,
                        format!("file://{}", base.path().display()),
                        Some("q4-v1".into()),
                        false,
                    )]),
                    skip_auto_cleanup: true,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
            let target_base = base_id_for_path(&dataset, base.path());
            let groups = dataset.list_column_groups().unwrap();
            assert_eq!(
                groups.len(),
                2,
                "Fixed(2) persists two group definitions even though V1 writes one file"
            );
            let group_id = groups
                .iter()
                .find(|group| group.field_names.contains(&"a".to_string()))
                .expect("a group holds column `a`")
                .group_id;
            dataset
                .name_column_group(group_id, "first", "v1")
                .await
                .unwrap();
            let version_before = dataset.version_id();
            let error = dataset
                .move_column_group("first", "v1", target_base)
                .await
                .unwrap_err();
            assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
            assert!(error.to_string().contains("legacy V1"), "{error}");
            assert_eq!(dataset.version_id(), version_before);
            assert_eq!(group_info(&dataset, "first").base_id, None);
            assert_eq!(
                std::fs::read_dir(base.path()).unwrap().count(),
                0,
                "a refused V1 move must not write to the target base"
            );
        }
    }
}
