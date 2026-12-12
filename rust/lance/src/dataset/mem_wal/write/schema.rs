// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Writer schema derivation, batch validation, and tombstone shaping.

use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::{Array, ArrayRef, BooleanArray, RecordBatch, RecordBatchOptions, new_null_array};
use arrow_schema::{Field as ArrowField, Schema as ArrowSchema};
use lance_arrow::dictionary::trim_batch_dictionaries;
use lance_arrow::json::{
    arrow_json_to_lance_json, convert_json_columns, has_json_fields, is_json_field, json_field,
};
use lance_core::datatypes::FieldId;
use lance_core::datatypes::Schema;
use lance_core::{Error, Result};
use lance_encoding::encoder::{ArrayFieldEncodingStrategy, FieldEncodingStrategy};

use super::super::reconcile::{
    Plan, children_of, rebind_identity_schema, relabel_to, with_children, without_field_ids,
};
use super::super::{TOMBSTONE, relax_non_pk_nullability, schema_with_tombstone};
use super::config::ShardWriterConfig;
use crate::blob::logical_to_prepared_blob_schema;
use crate::dataset::blob::BlobPreprocessor;
use crate::dataset::mem_wal::index::{IndexStore, MemIndexSpec, validate_index_specs};
use crate::dataset::mem_wal::memtable::{CacheConfig, MemTable, pk_bloom_filter_bytes};
use crate::dataset::mem_wal::wal::WriterCursors;
use crate::dataset::write::dictionary_budget::DictionaryValueBudget;

mod views;

/// Whether two maintained sets describe the same indexes.
pub(super) fn same_index_set(current: &[MemIndexSpec], next: &[MemIndexSpec]) -> bool {
    if current.len() != next.len() {
        return false;
    }
    // Names are unique within a set, so ordering by name is canonical.
    fn by_name(specs: &[MemIndexSpec]) -> Vec<&MemIndexSpec> {
        let mut specs: Vec<&MemIndexSpec> = specs.iter().collect();
        specs.sort_unstable_by(|a, b| a.name.cmp(&b.name));
        specs
    }
    by_name(current)
        .into_iter()
        .zip(by_name(next))
        .all(|(a, b)| a.same_index(b))
}

/// Pair each primary-key column name with its field id (both derived from the
/// schema's primary key, in the same order) for [`IndexStore::enable_pk_index`].
fn pk_index_columns(pk_columns: &[String], pk_field_ids: &[FieldId]) -> Vec<(String, FieldId)> {
    pk_columns
        .iter()
        .cloned()
        .zip(pk_field_ids.iter().copied())
        .collect()
}

/// Validate and encode JSON, reporting whether any views still need materializing.
///
/// Check nullability here before appending, or a bad batch would fail every replay.
pub(super) fn prepare_logical_batches(
    logical_schema: &Arc<ArrowSchema>,
    v2_0_schema: Option<&Schema>,
    batches: &mut [RecordBatch],
) -> Result<bool> {
    let mut pending = false;
    for (i, batch) in batches.iter_mut().enumerate() {
        let (_, has_views) = prepare_logical_batch(logical_schema, v2_0_schema, i, batch)?;
        pending |= has_views;
    }
    Ok(pending)
}

/// Expand the validated view columns only after admission.
pub(super) fn materialize_views(batches: &mut [RecordBatch], target: &ArrowSchema) -> Result<()> {
    for (i, batch) in batches.iter_mut().enumerate() {
        views::materialize(batch, target, i, false)?;
    }
    Ok(())
}

/// Reject a single WAL-only `put()` whose batches carry distinct Arrow
/// schemas/metadata: Arrow IPC emits one Schema message per WAL entry, so
/// mixing differing metadata inside one atomic WAL-only write cannot preserve
/// both callers' metadata in a single entry. MemTable mode conforms every
/// batch to one storage schema in [`Incoming::shape`] and does not need this
/// restriction.
pub(super) fn validate_wal_only_batch_schemas(batches: &[RecordBatch]) -> Result<()> {
    let Some(first_schema) = batches.first().map(RecordBatch::schema_ref) else {
        return Ok(());
    };
    for (i, batch) in batches.iter().enumerate().skip(1) {
        let actual = batch.schema_ref();
        if !Arc::ptr_eq(first_schema, actual) && first_schema.as_ref() != actual.as_ref() {
            return Err(Error::invalid_input(format!(
                "batch {i} has different Arrow schema/metadata from batch 0 within the same WAL-only put; \
                 send batches with distinct metadata in separate put() calls"
            )));
        }
    }
    Ok(())
}

fn prepare_logical_batch(
    logical_schema: &Arc<ArrowSchema>,
    v2_0_schema: Option<&Schema>,
    i: usize,
    batch: &mut RecordBatch,
) -> Result<(RecordBatch, bool)> {
    let mut view_fields = None;
    let schema = batch.schema();
    let mut json_columns = Vec::new();
    // Later steps match columns by position, so check names here too.
    for (col, (expected, actual)) in logical_schema
        .fields()
        .iter()
        .zip(schema.fields())
        .enumerate()
    {
        if expected.name() != actual.name() {
            return Err(Error::invalid_input(format!(
                "batch {i} column {col} is named '{}', but the base table schema \
                 declares '{}' at that position",
                actual.name(),
                expected.name()
            )));
        }
        let expected = if expected.data_type() != actual.data_type()
            && super::writer::contains_views(actual.data_type())
        {
            let input = views::input_field(expected, actual.data_type());
            if input == *expected {
                expected
            } else {
                // Arrow can skip checking nested names and metadata. Rebuilding
                // this column would silently replace a conflicting declaration.
                let array_type = batch.column(col).data_type();
                if actual.data_type() != array_type {
                    return Err(Error::invalid_input(format!(
                        "batch {i} column '{}' declares {} but its array has type {array_type}",
                        actual.name(),
                        actual.data_type()
                    )));
                }
                let fields = view_fields.get_or_insert_with(|| logical_schema.fields().to_vec());
                fields[col] = input;
                &fields[col]
            }
        } else {
            expected
        };
        // The table stores JSON as JSONB and a caller sends Arrow JSON text.
        // Encode a column only when that gives the type the table declares.
        // Every other column is left for the check below, so a string column
        // that the caller marked as Arrow JSON is stored as it is.
        if expected.data_type() != actual.data_type() && has_json_fields(expected) {
            let jsonb = arrow_json_to_lance_json(actual);
            if with_plain_json_fields(&jsonb).data_type()
                == with_plain_json_fields(expected).data_type()
            {
                json_columns.push((col, jsonb));
            }
        }
    }
    let pending = view_fields.is_some();
    let logical_schema = match view_fields {
        Some(fields) => Arc::new(ArrowSchema::new_with_metadata(
            fields,
            logical_schema.metadata().clone(),
        )),
        None => logical_schema.clone(),
    };
    // Keep the encoded columns so the memtable and WAL store the same values
    // we validate here.
    if !json_columns.is_empty() && schema.fields().len() == logical_schema.fields().len() {
        let mut fields = schema.fields().to_vec();
        let mut columns = batch.columns().to_vec();
        for (col, jsonb) in json_columns {
            let data_type = logical_schema.field(col).data_type();
            let column = RecordBatch::try_new(
                Arc::new(ArrowSchema::new(vec![fields[col].clone()])),
                vec![columns[col].clone()],
            )
            .and_then(|column| convert_json_columns(&column))
            .map_err(|e| Error::invalid_input(format!("batch {i}: {e}")))?;
            columns[col] = relabel_to(column.column(0), data_type)?;
            fields[col] = Arc::new(jsonb.with_data_type(data_type.clone()));
        }
        let schema = ArrowSchema::new_with_metadata(fields, schema.metadata().clone());
        *batch = RecordBatch::try_new(Arc::new(schema), columns)
            .map_err(|e| Error::invalid_input(format!("batch {i}: {e}")))?;
    }
    let logical = RecordBatch::try_new(logical_schema, batch.columns().to_vec()).map_err(|e| {
        Error::invalid_input(format!(
            "batch {i} does not match the base table schema: {e}"
        ))
    })?;
    if let Some(lance_schema) = v2_0_schema {
        // File version 2.0 cannot store a null struct, so the flush would fail.
        let strategy = ArrayFieldEncodingStrategy::new();
        for (column, field) in logical.columns().iter().zip(&lance_schema.fields) {
            strategy.validate_array(column.as_ref(), field)?;
        }
    }
    Ok((logical, pending))
}

/// `field` with each JSON field in it reduced to its name and nullability.
///
/// Producers label a JSON field differently: PyArrow sends an empty
/// `ARROW:extension:metadata`, `json_field` sends none. Below the top level
/// those labels are part of the column's type, so two columns that hold the
/// same JSON can differ in them.
fn with_plain_json_fields(field: &ArrowField) -> ArrowField {
    if is_json_field(field) {
        return json_field(field.name(), field.is_nullable());
    }
    let Some(children) = children_of(field.data_type()) else {
        return field.clone();
    };
    let children = children
        .iter()
        .map(|child| Arc::new(with_plain_json_fields(child)))
        .collect();
    field
        .clone()
        .with_data_type(with_children(field.data_type(), children))
}

// The outgoing generation's dictionary values do not count against a fresh
// fragment. All batches in the incoming write must still fit together.
fn validate_fresh_dictionary_capacity(schema: &ArrowSchema, batches: &[RecordBatch]) -> Result<()> {
    if let Some(budget) = DictionaryValueBudget::try_new(schema)? {
        budget.reserve(batches)?;
    }
    Ok(())
}

/// A batch a caller just handed in, under the storage schema.
///
/// A live batch has already been validated against the logical schema, so its
/// columns are the right ones in the right order, and any ids it carries are the
/// caller's rather than the table's. Dropping them leaves matching by name.
///
/// A replayed entry is the opposite: its ids are the table's, and they are what
/// survives a rename.
fn conform_live_batch(
    batch: RecordBatch,
    storage_schema: &Arc<ArrowSchema>,
    pk_columns: &[String],
) -> Result<RecordBatch> {
    let plain = Arc::new(without_field_ids(batch.schema().as_ref()));
    let batch = RecordBatch::try_new_with_options(
        plain,
        batch.columns().to_vec(),
        &RecordBatchOptions::new().with_row_count(Some(batch.num_rows())),
    )
    .map_err(|e| Error::invalid_input(format!("bind a live batch to its own schema: {e}")))?;
    conform_to_storage_schema(batch, storage_schema, pk_columns)
}

/// Re-label `batch` to the storage schema, matching columns by **field id**
/// where both sides carry one, and by **name** otherwise.
///
/// A column the schema declares and the batch lacks is filled with typed nulls,
/// `_tombstone` with `false`; a column the schema does not declare is dropped.
/// This is what a replayed entry looks like once the schema has moved on.
///
/// Ids are tried first because a name match across a rename would null the new
/// name and drop the old one, losing the values. Entries without ids fall back
/// to names.
///
/// A column whose scalar type has moved is an error rather than a cast: a table
/// with a MemWAL refuses a retype, so a disagreement here is one to surface.
///
/// A primary key the batch does not carry is an error — there is no value to
/// invent.
pub(super) fn conform_to_storage_schema(
    batch: RecordBatch,
    storage_schema: &Arc<ArrowSchema>,
    pk_columns: &[String],
) -> Result<RecordBatch> {
    let plan = Plan::resolve(batch.schema().as_ref(), storage_schema, pk_columns)?;
    if plan.is_identity() {
        return rebind_identity_schema(batch, storage_schema);
    }
    plan.apply(&batch)
}

/// Recursive heap size estimate of a `HashMap<String, String>`.
fn string_map_heap_bytes(map: &std::collections::HashMap<String, String>) -> usize {
    if map.capacity() == 0 {
        return 0;
    }
    let buckets = map
        .capacity()
        .saturating_mul(8)
        .div_ceil(7)
        .saturating_add(1)
        .max(4)
        .checked_next_power_of_two()
        .unwrap_or(usize::MAX / 64);
    let table_bytes = buckets
        .saturating_mul(std::mem::size_of::<(String, String)>().saturating_add(1))
        .saturating_add(16);
    let entries_bytes: usize = map
        .iter()
        .map(|(k, v)| k.capacity().saturating_add(v.capacity()))
        .sum();
    table_bytes.saturating_add(entries_bytes)
}

fn arrow_field_heap_bytes(field: &ArrowField) -> usize {
    const ARC_INNER_BYTES: usize = 24;
    let mut bytes = ARC_INNER_BYTES
        .saturating_add(std::mem::size_of::<ArrowField>())
        .saturating_add(field.name().capacity())
        .saturating_add(string_map_heap_bytes(field.metadata()));
    match field.data_type() {
        arrow_schema::DataType::List(child)
        | arrow_schema::DataType::LargeList(child)
        | arrow_schema::DataType::ListView(child)
        | arrow_schema::DataType::LargeListView(child)
        | arrow_schema::DataType::FixedSizeList(child, _)
        | arrow_schema::DataType::Map(child, _) => {
            bytes = bytes.saturating_add(arrow_field_heap_bytes(child));
        }
        arrow_schema::DataType::Struct(fields) => {
            bytes = bytes.saturating_add(
                fields
                    .len()
                    .saturating_mul(std::mem::size_of::<Arc<ArrowField>>()),
            );
            for child in fields {
                bytes = bytes.saturating_add(arrow_field_heap_bytes(child));
            }
        }
        arrow_schema::DataType::Union(fields, _) => {
            for (_, child) in fields.iter() {
                bytes = bytes.saturating_add(arrow_field_heap_bytes(child));
            }
        }
        arrow_schema::DataType::RunEndEncoded(run_ends, values) => {
            bytes = bytes
                .saturating_add(arrow_field_heap_bytes(run_ends))
                .saturating_add(arrow_field_heap_bytes(values));
        }
        arrow_schema::DataType::Timestamp(_, Some(tz)) => {
            bytes = bytes.saturating_add(tz.len().saturating_add(ARC_INNER_BYTES));
        }
        _ => {}
    }
    bytes
}

/// Recursive heap size estimate of an Arrow `Schema`, including `Fields` slice,
/// per-field `ArcInner`/names/metadata `HashMap`s, nested `DataType` children,
/// and top-level schema metadata.
pub fn schema_heap_bytes(schema: &ArrowSchema) -> usize {
    const ARC_INNER_BYTES: usize = 24;
    let mut bytes = ARC_INNER_BYTES
        .saturating_add(std::mem::size_of::<ArrowSchema>())
        .saturating_add(string_map_heap_bytes(schema.metadata()))
        .saturating_add(
            schema
                .fields()
                .len()
                .saturating_mul(std::mem::size_of::<Arc<ArrowField>>()),
        );
    for field in schema.fields() {
        bytes = bytes.saturating_add(arrow_field_heap_bytes(field));
    }
    bytes
}

fn lance_field_heap_bytes(field: &lance_core::datatypes::Field) -> usize {
    let mut bytes = std::mem::size_of::<lance_core::datatypes::Field>()
        .saturating_add(field.name.capacity())
        .saturating_add(string_map_heap_bytes(&field.metadata))
        .saturating_add(
            field
                .children
                .capacity()
                .saturating_mul(std::mem::size_of::<lance_core::datatypes::Field>()),
        );
    for child in &field.children {
        bytes = bytes.saturating_add(lance_field_heap_bytes(child));
    }
    bytes
}

/// Recursive heap size estimate of a Lance [`Schema`].
pub fn lance_schema_heap_bytes(schema: &Schema) -> usize {
    let mut bytes = std::mem::size_of::<Schema>()
        .saturating_add(string_map_heap_bytes(&schema.metadata))
        .saturating_add(
            schema
                .fields
                .capacity()
                .saturating_mul(std::mem::size_of::<lance_core::datatypes::Field>()),
        );
    for field in &schema.fields {
        bytes = bytes.saturating_add(lance_field_heap_bytes(field));
    }
    bytes
}

/// Additional heap bytes `arrow_schema_with_field_ids` + `WriterSchema::try_new`
/// materialize on top of [`lance_schema_heap_bytes`]:
/// - Per-field `stamp_field_id` metadata `HashMap` + `"lance:field_id"` key/value
///   strings allocated even when source field metadata is empty (`384 B` per field),
/// - Blob v2 logical-to-prepared 2→6 child expansion (`4 * 512 B` per Blob v2 field).
pub fn schema_stamp_and_blob_expansion_bytes(schema: &Schema) -> usize {
    const PER_FIELD_STAMP_BYTES: usize = 384;
    const PER_BLOB_V2_PREPARED_EXPANSION_BYTES: usize = 4 * 512;

    let mut field_count = 0usize;
    let mut blob_field_count = 0usize;
    for field in schema.fields_pre_order() {
        field_count = field_count.saturating_add(1);
        if field.is_blob_v2() {
            blob_field_count = blob_field_count.saturating_add(1);
        }
    }
    field_count
        .saturating_mul(PER_FIELD_STAMP_BYTES)
        .saturating_add(blob_field_count.saturating_mul(PER_BLOB_V2_PREPARED_EXPANSION_BYTES))
}

/// Estimate transient heap scratch `MemTable::normalize_batches` may allocate
/// when `batches` contain `Dictionary` columns (`trim_batch_dictionaries`) or
/// `Struct` columns (`push_struct_nulls_down`). Returns `0` when neither is
/// present.
pub(super) fn estimate_normalization_scratch_bytes(batches: &[RecordBatch]) -> usize {
    fn field_has_dict_or_struct(dt: &arrow_schema::DataType) -> bool {
        match dt {
            arrow_schema::DataType::Dictionary(_, _) | arrow_schema::DataType::Struct(_) => true,
            arrow_schema::DataType::List(f)
            | arrow_schema::DataType::LargeList(f)
            | arrow_schema::DataType::ListView(f)
            | arrow_schema::DataType::LargeListView(f)
            | arrow_schema::DataType::FixedSizeList(f, _)
            | arrow_schema::DataType::Map(f, _) => field_has_dict_or_struct(f.data_type()),
            arrow_schema::DataType::Union(fields, _) => fields
                .iter()
                .any(|(_, f)| field_has_dict_or_struct(f.data_type())),
            arrow_schema::DataType::RunEndEncoded(_, v) => field_has_dict_or_struct(v.data_type()),
            _ => false,
        }
    }

    fn struct_pushdown_scratch(array: &dyn arrow_array::Array) -> usize {
        let Some(s) = array.as_any().downcast_ref::<arrow_array::StructArray>() else {
            return 0;
        };
        if s.num_columns() == 0 {
            return 0;
        }
        let rows = s.len();
        let bitmap_bytes = ((rows.div_ceil(8)).saturating_add(63) & !63).saturating_add(64);
        let mut total = s
            .num_columns()
            .saturating_mul(std::mem::size_of::<ArrayRef>().saturating_add(bitmap_bytes))
            .saturating_add(256);
        for child in s.columns() {
            total = total.saturating_add(struct_pushdown_scratch(child.as_ref()));
        }
        total
    }

    let mut total = 0usize;
    for batch in batches {
        let schema = batch.schema_ref();
        if !schema
            .fields()
            .iter()
            .any(|f| field_has_dict_or_struct(f.data_type()))
        {
            continue;
        }
        total = total.saturating_add(
            batch
                .num_columns()
                .saturating_mul(std::mem::size_of::<ArrayRef>())
                .saturating_add(128),
        );
        for col in batch.columns() {
            if col.as_any_dictionary_opt().is_some() {
                total = total.saturating_add(col.get_array_memory_size().saturating_add(256));
            } else if matches!(col.data_type(), arrow_schema::DataType::Struct(_)) {
                total = total.saturating_add(struct_pushdown_scratch(col.as_ref()));
            }
        }
    }
    total
}

/// Build a tombstone batch from a key-only `keys` batch: primary keys carried
/// through, `_tombstone` true, every other column null.
///
/// Non-PK columns are nullable in the storage schema however the base table
/// declares them — that is what lets a strict table have tombstones at all.
/// Primary keys are not, so the validation below still rejects a null,
/// mistyped, or missing key.
fn build_tombstone_batch(
    keys: &RecordBatch,
    storage_schema: &Arc<ArrowSchema>,
    pk_columns: &[String],
) -> Result<RecordBatch> {
    let n = keys.num_rows();
    let mut columns: Vec<ArrayRef> = Vec::with_capacity(storage_schema.fields().len());
    for field in storage_schema.fields() {
        let name = field.name();
        if name == TOMBSTONE {
            columns.push(Arc::new(BooleanArray::from(vec![true; n])));
        } else if pk_columns.iter().any(|c| c == name) {
            let col = keys.column_by_name(name).ok_or_else(|| {
                Error::invalid_input(format!(
                    "delete keys batch is missing primary key column '{}'",
                    name
                ))
            })?;
            columns.push(col.clone());
        } else {
            columns.push(new_null_array(field.data_type(), n));
        }
    }
    RecordBatch::try_new(storage_schema.clone(), columns).map_err(|e| {
        Error::invalid_input(format!(
            "failed to build tombstone batch (do the delete keys match the primary key?): {}",
            e
        ))
    })
}

/// The schema a memtable-mode writer checks writes against, and what is
/// derived from it.
///
/// Each memtable keeps the one it was created under, even after
/// [`ShardWriter::evolve_schema`] or [`ShardWriter::replace_index_configs`].
#[derive(Clone)]
pub(in crate::dataset::mem_wal) struct WriterSchema {
    /// The base table's schema as the caller passed it, without field ids.
    /// Caller input is checked against it.
    pub(super) logical: Arc<ArrowSchema>,
    /// What memtables, WAL entries and generations store: `logical` with field
    /// ids, `_tombstone` added, and non-PK columns nullable.
    pub(super) storage: Arc<ArrowSchema>,
    /// `storage` with Blob v2 payload columns replaced by their prepared
    /// descriptors. Memtables are created under this one.
    pub(super) prepared: Arc<ArrowSchema>,
    /// `storage` as a Lance schema, for validating index specs and resolving
    /// FTS field ids.
    pub(super) lance_schema: Schema,
    pub(super) pk_field_ids: Vec<FieldId>,
    /// Primary-key column names, for each memtable's PK-position index.
    pub(super) pk_columns: Vec<String>,
    pub(super) index_specs: Arc<[MemIndexSpec]>,
    pub(super) v2_0_schema: Option<Schema>,
}

impl WriterSchema {
    /// Resolve the writer schema for `open()` or empty-memtable sizing,
    /// enforcing the WAL-only maintained-index incompatibility check without
    /// running the built-in backpressure ceiling check.
    pub(in crate::dataset::mem_wal) fn prepare_for_open(
        schema: &ArrowSchema,
        index_specs: Vec<MemIndexSpec>,
        enable_memtable: bool,
    ) -> Result<Option<Self>> {
        if !enable_memtable {
            if !index_specs.is_empty() {
                return Err(Error::invalid_input(
                    "indexes require enable_memtable = true; \
                     WAL-only mode does not maintain in-memory indexes",
                ));
            }
            return Ok(None);
        }
        Self::try_new(schema, index_specs).map(Some)
    }

    /// Resident bytes an empty memtable reserves under this schema: every
    /// maintained in-memory index (plus PK index / superseded log) and the
    /// fixed PK bloom filter. Matches `ShardMemory::active_bytes()` on a
    /// freshly opened empty memtable.
    pub(in crate::dataset::mem_wal) fn empty_memtable_reserved_bytes(
        &self,
        max_rows: usize,
        max_batches: usize,
    ) -> Result<usize> {
        let indexes = self.new_index_store(max_rows, max_batches)?;
        Ok(indexes
            .resident_bytes()
            .saturating_add(pk_bloom_filter_bytes()))
    }

    /// Check the default writer before committing a table's settings and the
    /// actual writer before it claims a shard.
    pub(in crate::dataset::mem_wal) fn for_open(
        schema: &ArrowSchema,
        index_specs: Vec<MemIndexSpec>,
        config: &ShardWriterConfig,
    ) -> Result<Option<Self>> {
        let Some(writer) = Self::prepare_for_open(schema, index_specs, config.enable_memtable)?
        else {
            return Ok(None);
        };
        if config.backpressure.is_none() {
            // The freeze threshold counts row bytes, but backpressure also
            // counts the index reservation, even before the first insert.
            let reserved = writer.empty_memtable_reserved_bytes(
                config.max_memtable_rows,
                config.max_memtable_batches,
            )?;
            let needed = reserved.saturating_add(config.max_memtable_size);
            if needed > config.max_unflushed_memtable_bytes {
                return Err(Error::invalid_input(format!(
                    "in-memory indexes reserve {reserved} bytes at \
                     max_memtable_rows={}, and max_memtable_size={} must fit alongside them, \
                     needing {needed} bytes; max_unflushed_memtable_bytes={} is below that, \
                     so the active memtable would cross the backpressure ceiling before \
                     accruing enough row bytes to freeze, stalling every write. Raise \
                     max_unflushed_memtable_bytes to at least {needed}, or lower \
                     max_memtable_rows / max_memtable_size",
                    config.max_memtable_rows,
                    config.max_memtable_size,
                    config.max_unflushed_memtable_bytes,
                )));
            }
        }
        Ok(Some(writer))
    }

    /// Derive the writer's schemas from the caller's, which should carry field
    /// ids under `lance:field_id`.
    pub(in crate::dataset::mem_wal) fn try_new(
        schema: &ArrowSchema,
        index_specs: Vec<MemIndexSpec>,
    ) -> Result<Self> {
        // lance owns `_tombstone` and appends it here — idempotent across reopens.
        let tombstoned = schema_with_tombstone(schema);
        let pk_fields = Schema::try_from(tombstoned.as_ref())?;
        let pk_fields = pk_fields.unenforced_primary_key();
        let pk_field_ids: Vec<FieldId> = pk_fields.iter().map(|f| f.id).collect();
        let pk_columns: Vec<String> = pk_fields.iter().map(|f| f.name.clone()).collect();
        // Widen only now that the primary key is known — a tombstone nulls
        // every non-PK column, and PK detection needs the strict schema.
        let storage = relax_non_pk_nullability(&tombstoned, &pk_columns);
        let prepared = Arc::new(logical_to_prepared_blob_schema(storage.as_ref())?);
        Self {
            // No field ids: a caller's batch has none, and Arrow compares
            // struct children in full.
            logical: Arc::new(without_field_ids(schema)),
            lance_schema: Schema::try_from(storage.as_ref())?,
            storage,
            prepared,
            pk_field_ids,
            pk_columns,
            index_specs: Arc::from([]),
            v2_0_schema: None,
        }
        .with_index_specs(index_specs)
    }

    /// The same schema with `index_specs` instead.
    ///
    /// A bad config is rejected before any row is accepted, since it would
    /// fail every insert, including WAL replay.
    pub(super) fn with_index_specs(&self, index_specs: Vec<MemIndexSpec>) -> Result<Self> {
        validate_index_specs(
            &index_specs,
            self.storage.as_ref(),
            &self.lance_schema,
            &self.pk_columns,
        )?;
        Ok(Self {
            index_specs: index_specs.into(),
            ..self.clone()
        })
    }

    fn delete_key_columns(&self) -> Result<&[String]> {
        if self.pk_columns.is_empty() {
            return Err(Error::invalid_input(
                "delete requires a primary key, but this shard has no primary key columns",
            ));
        }
        Ok(&self.pk_columns)
    }

    /// Whether this schema contains any Blob v2 field (at any depth), so puts
    /// prepare managed Blob v2 payloads before the WAL append.
    pub(super) fn has_blob_v2(&self) -> bool {
        self.storage != self.prepared
    }

    /// Check shaped input against a fresh generation before rotating the current one.
    pub(super) fn validate_before_freeze(&self, batches: &[RecordBatch]) -> Result<()> {
        validate_fresh_dictionary_capacity(&self.prepared, batches)?;
        if self.has_blob_v2() {
            for batch in batches {
                BlobPreprocessor::validate_mem_wal_batch(batch)?;
            }
        }
        Ok(())
    }

    /// Whether switching between the two would change nothing stored or indexed.
    pub(super) fn is_equivalent(&self, other: &Self) -> bool {
        self.storage == other.storage
            && self.logical == other.logical
            && same_index_set(&self.index_specs, &other.index_specs)
    }

    /// A new memtable under this schema at the given generation and offset.
    ///
    /// Always binds an `IndexStore`, even with no indexes: readers use its
    /// `indexed_count` to avoid showing rows before they are durable.
    pub(super) fn new_memtable(
        &self,
        generation: u64,
        global_offset: usize,
        max_memtable_rows: usize,
        max_memtable_batches: usize,
        cursors: &Arc<WriterCursors>,
    ) -> Result<MemTable> {
        let mut memtable = MemTable::with_capacity_at(
            self.prepared.clone(),
            generation,
            self.pk_field_ids.clone(),
            CacheConfig::default(),
            max_memtable_batches,
            global_offset,
        )?;
        let mut indexes = self.new_index_store(max_memtable_rows, max_memtable_batches)?;
        indexes.set_durability(Arc::clone(cursors), global_offset);
        memtable.set_indexes_arc(Arc::new(indexes));
        Ok(memtable)
    }

    fn new_index_store(&self, max_rows: usize, max_batches: usize) -> Result<IndexStore> {
        let mut indexes =
            IndexStore::from_specs(&self.index_specs, &self.lance_schema, max_rows, max_batches)?;
        if !self.pk_columns.is_empty() {
            indexes.enable_pk_index(&pk_index_columns(&self.pk_columns, &self.pk_field_ids));
        }
        Ok(indexes)
    }

    /// Construct a read-only `MemTable` shell for WAL recovery before attaching
    /// its recovery `IndexStore` under the shared index gate.
    pub(super) fn new_read_only_memtable_shell(
        &self,
        generation: u64,
        global_offset: usize,
        max_memtable_batches: usize,
        disable_dictionary_budget: bool,
    ) -> Result<MemTable> {
        MemTable::with_capacity_at_read_only(
            self.prepared.clone(),
            generation,
            self.pk_field_ids.clone(),
            CacheConfig::default(),
            max_memtable_batches,
            global_offset,
            disable_dictionary_budget,
        )
    }

    /// Construct a read-only `IndexStore` (with `durability = None`, so
    /// `visible_count() == indexed_count()`) for WAL recovery, invoking
    /// `before_each` and `after_each` around each plugin construction.
    pub(super) fn new_read_only_index_store<FBefore, FAfter>(
        &self,
        max_rows: usize,
        max_batches: usize,
        before_each: FBefore,
        after_each: FAfter,
    ) -> Result<IndexStore>
    where
        FBefore: FnMut(&str) -> Result<()>,
        FAfter: FnMut(&IndexStore, &str) -> Result<()>,
    {
        let mut indexes = IndexStore::from_specs_for_recovery(
            &self.index_specs,
            &self.lance_schema,
            max_rows,
            max_batches,
            before_each,
            after_each,
        )?;
        if !self.pk_columns.is_empty() {
            indexes.enable_pk_index(&pk_index_columns(&self.pk_columns, &self.pk_field_ids));
        }
        Ok(indexes)
    }
}

/// A memtable-mode write, before it is shaped to its memtable's schema.
///
/// The writer checks the schema under its lock before using the shaped rows.
#[derive(Clone)]
pub(super) enum Incoming {
    /// Rows in the logical schema.
    Rows(Vec<RecordBatch>),
    /// Key-only batches, each becoming one tombstone batch.
    Tombstones(Vec<RecordBatch>),
}

impl Incoming {
    /// Number of batches the insert will append.
    pub(super) fn batch_count(&self) -> usize {
        match self {
            Self::Rows(batches) | Self::Tombstones(batches) => batches.len(),
        }
    }

    /// Number of rows the insert will append.
    pub(super) fn row_count(&self) -> usize {
        match self {
            Self::Rows(batches) | Self::Tombstones(batches) => {
                batches.iter().map(|b| b.num_rows()).sum()
            }
        }
    }

    /// Drop the dictionary entries no key addresses. Arrow panics on a dictionary with
    /// more entries than its keys address when a Blob write rebuilds the rows, which
    /// comes before the memtable drops them.
    pub(super) fn trim_dictionaries(&mut self) {
        match self {
            Self::Rows(batches) | Self::Tombstones(batches) => {
                for batch in batches {
                    *batch = trim_batch_dictionaries(batch.clone());
                }
            }
        }
    }

    /// Validate a write before a pressure-driven freeze. The schema can change
    /// during admission, so the eventual insert still checks the current schema.
    pub(super) fn validate_before_freeze(&mut self, schema: &WriterSchema) -> Result<()> {
        match self {
            Self::Rows(batches) => {
                let has_blobs = schema.has_blob_v2();
                for (i, batch) in batches.iter_mut().enumerate() {
                    // The caller may omit the field metadata identifying a Blob.
                    let (mut logical, pending) = prepare_logical_batch(
                        &schema.logical,
                        schema.v2_0_schema.as_ref(),
                        i,
                        batch,
                    )?;
                    if pending {
                        views::materialize(&mut logical, &schema.logical, i, true)?;
                    }
                    if has_blobs {
                        BlobPreprocessor::validate_mem_wal_batch(&logical)?;
                    }
                }
                validate_fresh_dictionary_capacity(&schema.prepared, batches)
            }
            Self::Tombstones(keys) => {
                // Use the same Arrow checks as insertion, but avoid allocating
                // null arrays for every non-key column while under pressure.
                let pk = schema.delete_key_columns()?;
                let fields = schema
                    .prepared
                    .fields()
                    .iter()
                    .filter(|field| pk.contains(field.name()))
                    .cloned()
                    .collect::<Vec<_>>();
                let key_schema = Arc::new(ArrowSchema::new(fields));
                for batch in keys.iter() {
                    build_tombstone_batch(batch, &key_schema, pk)?;
                }
                validate_fresh_dictionary_capacity(&key_schema, keys)
            }
        }
    }

    /// The batches to insert, under `schema`'s storage schema.
    pub(super) fn shape(self, schema: &WriterSchema) -> Result<Vec<RecordBatch>> {
        match self {
            Self::Rows(mut batches) => {
                if prepare_logical_batches(
                    &schema.logical,
                    schema.v2_0_schema.as_ref(),
                    &mut batches,
                )? {
                    materialize_views(&mut batches, &schema.logical)?;
                }
                // Callers pass logical-shaped batches and never name
                // `_tombstone`.
                batches
                    .into_iter()
                    .map(|b| conform_live_batch(b, &schema.storage, &schema.pk_columns))
                    .collect()
            }
            Self::Tombstones(keys) => {
                let pk = schema.delete_key_columns()?;
                keys.iter()
                    .map(|k| build_tombstone_batch(k, &schema.prepared, pk))
                    .collect()
            }
        }
    }
}

#[cfg(test)]
mod tests;
