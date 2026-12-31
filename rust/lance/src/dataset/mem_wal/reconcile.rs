// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Bringing a batch written under one schema to the schema in force now.
//!
//! A MemWAL holds rows written under older schemas, read and replayed against
//! the current one. That resolution happens once, here, and drives both replay
//! and scans.
//!
//! Columns match by **field id**. A rename keeps the id and changes the name, so
//! the same name under a different id is a different column. Names are used only
//! where no id exists, as in a batch a caller just handed in.
//!
//! A table with a MemWAL refuses type changes, so an id that disappears
//! normally means the column was dropped.

use std::collections::HashMap;
use std::sync::Arc;

use arrow::array::ArrayData;
use arrow_array::{
    Array, ArrayRef, BooleanArray, FixedSizeListArray, GenericListArray, RecordBatch,
    RecordBatchOptions, StructArray,
};
use arrow_buffer::BooleanBuffer;
use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema, SchemaRef};
use lance_core::datatypes::{BlobV2Layout, LANCE_FIELD_ID_KEY};
use lance_core::{Error, Result};

use super::TOMBSTONE;
use crate::blob::{blob_v2_layout, logical_to_prepared_blob_field};

/// The lance field id an Arrow field carries, if it carries one.
///
/// Lance writes `-1` for a field it has not assigned an id to yet. Treating
/// that as an id would pair every unassigned column with every other, so a
/// negative id counts as none at all.
pub(super) fn field_id_of(field: &ArrowField) -> Option<i32> {
    field
        .metadata()
        .get(LANCE_FIELD_ID_KEY)
        .and_then(|v| v.parse::<i32>().ok())
        .filter(|id| *id >= 0)
}

/// `column` under `data_type`, which differs from its own only in the field
/// metadata it carries, such as field ids.
///
/// The two describe the same values as two different Arrow types, because the
/// metadata sits inside the type. Only the labels differ, so this relabels the
/// array rather than converting it.
pub(super) fn relabel_to(column: &ArrayRef, data_type: &DataType) -> Result<ArrayRef> {
    if column.data_type() == data_type {
        return Ok(column.clone());
    }
    relabel_data(&column.to_data(), data_type).map(arrow_array::make_array)
}

/// [`relabel_to`] over one array's data, and its children's in turn. Arrow
/// validates a container against the child types its own type declares, so a
/// label that moved at any depth has to move at every level below it.
fn relabel_data(data: &ArrayData, data_type: &DataType) -> Result<ArrayData> {
    let children = children_of(data_type);
    let child_data = match children {
        Some(fields) if fields.len() == data.child_data().len() => data
            .child_data()
            .iter()
            .zip(fields.iter())
            .map(|(child, field)| relabel_data(child, field.data_type()))
            .collect::<Result<Vec<_>>>()?,
        _ => data.child_data().to_vec(),
    };
    data.clone()
        .into_builder()
        .data_type(data_type.clone())
        .child_data(child_data)
        .build()
        .map_err(|e| {
            Error::invalid_input(format!(
                "a {} column cannot be read as {data_type}: {e}",
                data.data_type()
            ))
        })
}

/// [`without_field_ids`] for a type rather than a schema, for the nested types a
/// reconciliation builds.
pub(super) fn without_field_ids_in(data_type: &DataType) -> DataType {
    let one = ArrowSchema::new(vec![ArrowField::new("", data_type.clone(), true)]);
    without_field_ids(&one).field(0).data_type().clone()
}

/// `field` without its Lance field id, keeping the rest of its metadata.
pub(super) fn without_field_id(field: &ArrowField) -> ArrowField {
    let mut field = field.clone();
    field.metadata_mut().remove(LANCE_FIELD_ID_KEY);
    field
}

/// `schema` without the field ids, for comparing against what a caller sends.
///
/// Ids belong to the stored schema, where identity has to survive a rename. A
/// caller's batch carries none, and Arrow compares a struct's children by their
/// full field — metadata included — so a stamped schema would reject it.
pub(super) fn without_field_ids(schema: &ArrowSchema) -> ArrowSchema {
    fn strip(field: &ArrowField) -> ArrowField {
        let field = without_field_id(field);
        let Some(children) = children_of(field.data_type()) else {
            return field;
        };
        let children: arrow_schema::Fields = children.iter().map(|c| Arc::new(strip(c))).collect();
        let data_type = with_children(field.data_type(), children);
        field.with_data_type(data_type)
    }
    let fields: Vec<ArrowField> = schema.fields().iter().map(|f| strip(f)).collect();
    ArrowSchema::new_with_metadata(fields, schema.metadata().clone())
}

/// Where one target column's values come from.
#[derive(Debug, Clone)]
enum Source {
    /// The source column at this index, as it stands.
    Take(usize),
    /// The source column at this index, whose struct children need their own
    /// resolution.
    Nested(usize, Vec<Self>, DataType),
    /// The source does not have this column: rows written before it existed
    /// hold no value for it.
    Null(DataType),
    /// `_tombstone`, which a generation written before deletes existed does not
    /// carry. Its rows are all live.
    Live,
}

/// One resolution of a source schema against a target schema.
pub struct Plan {
    target: SchemaRef,
    sources: Vec<Source>,
    /// Whether the source already is the target, so applying changes nothing.
    identity: bool,
}

impl Plan {
    /// The same plan emitting the table's plain Arrow schema.
    ///
    /// Resolution needs ids on the target, but a reader is handed the table's
    /// plain schema. Since the ids sit inside a nested column's type, a struct
    /// built to the id-carrying target is a different Arrow type from the one
    /// the caller declared. Only replay keeps them, writing back into the
    /// memtable's id-carrying storage schema.
    pub(crate) fn emitting_plain_schema(mut self) -> Self {
        fn strip(source: &mut Source) {
            match source {
                Source::Nested(_, children, data_type) => {
                    *data_type = without_field_ids_in(data_type);
                    children.iter_mut().for_each(strip);
                }
                Source::Null(data_type) => *data_type = without_field_ids_in(data_type),
                _ => {}
            }
        }
        self.sources.iter_mut().for_each(strip);
        self.target = Arc::new(without_field_ids(&self.target));
        self
    }

    /// Resolve `source` against `target`, or say why it cannot be done.
    ///
    /// `pk_columns` may not be filled with nulls: a row with no primary key
    /// cannot be placed, so an absent one is an error rather than a null.
    pub(crate) fn resolve(
        source: &ArrowSchema,
        target: &SchemaRef,
        pk_columns: &[String],
    ) -> Result<Self> {
        if source.fields() == target.fields() {
            return Ok(Self {
                target: Arc::clone(target),
                sources: Vec::new(),
                identity: true,
            });
        }
        // An id match takes its source column; a name match may then only take
        // one nothing has claimed. A rename frees a name for another column to
        // use, and it is the id that says which column is really which.
        let claimed = claimed_by_id(source.fields(), target.fields());
        let mut sources = Vec::with_capacity(target.fields().len());
        for field in target.fields() {
            sources.push(resolve_field(
                field,
                source.fields(),
                &claimed,
                pk_columns,
                true,
            )?);
        }
        Ok(Self {
            target: Arc::clone(target),
            sources,
            identity: false,
        })
    }

    /// Conservative upper bound on heap bytes allocated by [`Self::resolve`]
    /// for a single non-identity plan (`claimed_by_id` map/vector across
    /// `source` fields + exact-capacity recursive `Vec<Source>` slots and
    /// `DataType` clone allocations across `target` fields). Identity plans
    /// allocate `0` bytes.
    pub(crate) fn estimate_resolve_bytes(source: &ArrowSchema, target: &ArrowSchema) -> usize {
        if source.fields() == target.fields() {
            return 0;
        }
        fn source_scratch_bytes(fields: &[arrow_schema::FieldRef]) -> usize {
            let base = claimed_by_id_bytes(fields);
            fields.iter().fold(base, |acc, f| {
                acc.saturating_add(child_field_refs(f.data_type()).map_or(0, source_scratch_bytes))
            })
        }
        fn datatype_clone_bytes(dt: &DataType) -> usize {
            match dt {
                DataType::Dictionary(k, v) => std::mem::size_of::<DataType>()
                    .saturating_mul(2)
                    .saturating_add(datatype_clone_bytes(k))
                    .saturating_add(datatype_clone_bytes(v)),
                _ => 0,
            }
        }
        fn target_source_bytes(dt: &DataType) -> usize {
            let base = std::mem::size_of::<Source>().saturating_add(datatype_clone_bytes(dt));
            child_field_refs(dt).map_or(base, |children| {
                children.iter().fold(base, |acc, f| {
                    acc.saturating_add(target_source_bytes(f.data_type()))
                })
            })
        }
        let target_bytes = target.fields().iter().fold(0usize, |acc, f| {
            acc.saturating_add(target_source_bytes(f.data_type()))
        });
        source_scratch_bytes(source.fields()).saturating_add(target_bytes)
    }

    /// The schema a batch has after [`Self::apply`].
    pub(crate) fn target(&self) -> &SchemaRef {
        &self.target
    }

    /// Whether the source schema already is the target, so applying this plan
    /// would produce the batch it was given.
    pub(crate) fn is_identity(&self) -> bool {
        self.identity
    }

    /// Estimate newly materialized buffer bytes (null arrays + `_tombstone`
    /// bitmap) that [`Self::apply`] will allocate for `batch`.
    ///
    /// Used on the default internal-budget path (`memory_budget: None`) so
    /// wide-column schema evolution rejects oversized null-array materialization
    /// before allocating, without charging non-buffer struct headers against
    /// cooperative `max_resident_bytes`.
    pub(crate) fn estimate_buffer_allocated_bytes(&self, batch: &RecordBatch) -> usize {
        if self.identity {
            return 0;
        }
        let rows = batch.num_rows();
        self.sources.iter().fold(0usize, |acc, source| {
            acc.saturating_add(estimate_source_bytes(source, batch.columns(), rows, false))
        })
    }

    /// Estimate full heap-inclusive newly allocated bytes (64B-aligned buffers,
    /// `64 B` buffer owners, Arrow array structs, nested container rebuilds,
    /// `FixedSizeList` null-expansion scratch, `Dictionary` struct scratch, and
    /// output `RecordBatch` `Vec<ArrayRef>`) that [`Self::apply`] (or identity
    /// schema rebinding) will allocate for `batch`.
    pub(crate) fn estimate_allocated_bytes(&self, batch: &RecordBatch) -> usize {
        let rows = batch.num_rows();
        let col_vec_bytes = self
            .target
            .fields()
            .len()
            .saturating_mul(std::mem::size_of::<ArrayRef>());
        if self.identity {
            return if Arc::ptr_eq(batch.schema_ref(), &self.target) {
                0
            } else {
                // Rebinding outer SchemaRef + nested container Arc<Fields>/FieldRef
                // allocates only new container structs & `Vec<ArrayRef>`, zero buffers.
                col_vec_bytes.saturating_add(self.target.fields().iter().fold(0usize, |acc, f| {
                    acc.saturating_add(rebind_container_overhead(f.data_type()))
                }))
            };
        }
        self.sources.iter().fold(col_vec_bytes, |acc, source| {
            acc.saturating_add(estimate_source_bytes(source, batch.columns(), rows, true))
        })
    }

    /// `batch` under the target schema.
    pub(crate) fn apply(&self, batch: &RecordBatch) -> Result<RecordBatch> {
        if self.identity {
            return rebind_identity_schema(batch.clone(), &self.target);
        }
        let rows = batch.num_rows();
        let columns = self
            .sources
            .iter()
            .zip(self.target.fields())
            .map(|(source, field)| take_column(source, batch.columns(), rows, field.name()))
            .collect::<Result<Vec<_>>>()?;
        RecordBatch::try_new_with_options(
            Arc::clone(&self.target),
            columns,
            &RecordBatchOptions::new().with_row_count(Some(rows)),
        )
        .map_err(|e| Error::invalid_input(format!("reconcile a batch to the schema: {e}")))
    }
}

/// Rebind an identity-schema `batch` (where `batch.schema().fields() == target.fields()`)
/// onto `target`'s shared `Arc<Schema>` and nested container `Fields`/`FieldRef`
/// `Arc`s without copying any backing Arrow buffers.
///
/// Drops per-entry IPC decoded `Schema`/`Fields` immediately so `BatchStore`
/// does not retain `O(entries)` redundant schema copies.
pub fn rebind_identity_schema(batch: RecordBatch, target: &SchemaRef) -> Result<RecordBatch> {
    if Arc::ptr_eq(batch.schema_ref(), target) {
        return Ok(batch);
    }
    let rows = batch.num_rows();
    let (_schema, columns, _) = batch.into_parts();
    let rebound_columns = columns
        .into_iter()
        .zip(target.fields().iter())
        .map(|(col, field)| rebind_column_type(col, field.data_type()))
        .collect::<Result<Vec<_>>>()?;
    RecordBatch::try_new_with_options(
        Arc::clone(target),
        rebound_columns,
        &RecordBatchOptions::new().with_row_count(Some(rows)),
    )
    .map_err(|e| Error::invalid_input(format!("rebind batch to shared schema: {e}")))
}

fn rebind_column_type(col: ArrayRef, target: &DataType) -> Result<ArrayRef> {
    match target {
        DataType::Struct(target_fields) => {
            let s = col
                .as_any()
                .downcast_ref::<StructArray>()
                .ok_or_else(|| Error::invalid_input("expected StructArray during schema rebind"))?;
            let children = s
                .columns()
                .iter()
                .zip(target_fields.iter())
                .map(|(c, f)| rebind_column_type(Arc::clone(c), f.data_type()))
                .collect::<Result<Vec<_>>>()?;
            Ok(Arc::new(
                StructArray::try_new(target_fields.clone(), children, s.nulls().cloned())
                    .map_err(|e| Error::invalid_input(format!("rebind StructArray: {e}")))?,
            ))
        }
        DataType::List(target_elem) => {
            let l = col
                .as_any()
                .downcast_ref::<GenericListArray<i32>>()
                .ok_or_else(|| Error::invalid_input("expected ListArray during schema rebind"))?;
            let child = rebind_column_type(Arc::clone(l.values()), target_elem.data_type())?;
            Ok(Arc::new(
                GenericListArray::<i32>::try_new(
                    Arc::clone(target_elem),
                    l.offsets().clone(),
                    child,
                    l.nulls().cloned(),
                )
                .map_err(|e| Error::invalid_input(format!("rebind ListArray: {e}")))?,
            ))
        }
        DataType::LargeList(target_elem) => {
            let l = col
                .as_any()
                .downcast_ref::<GenericListArray<i64>>()
                .ok_or_else(|| {
                    Error::invalid_input("expected LargeListArray during schema rebind")
                })?;
            let child = rebind_column_type(Arc::clone(l.values()), target_elem.data_type())?;
            Ok(Arc::new(
                GenericListArray::<i64>::try_new(
                    Arc::clone(target_elem),
                    l.offsets().clone(),
                    child,
                    l.nulls().cloned(),
                )
                .map_err(|e| Error::invalid_input(format!("rebind LargeListArray: {e}")))?,
            ))
        }
        DataType::FixedSizeList(target_elem, size) => {
            let l = col
                .as_any()
                .downcast_ref::<FixedSizeListArray>()
                .ok_or_else(|| {
                    Error::invalid_input("expected FixedSizeListArray during schema rebind")
                })?;
            let child = rebind_column_type(Arc::clone(l.values()), target_elem.data_type())?;
            Ok(Arc::new(
                FixedSizeListArray::try_new(
                    Arc::clone(target_elem),
                    *size,
                    child,
                    l.nulls().cloned(),
                )
                .map_err(|e| Error::invalid_input(format!("rebind FixedSizeListArray: {e}")))?,
            ))
        }
        DataType::Map(target_entries, sorted) => {
            let m = col
                .as_any()
                .downcast_ref::<arrow_array::MapArray>()
                .ok_or_else(|| Error::invalid_input("expected MapArray during schema rebind"))?;
            let entries_ref: ArrayRef = Arc::new(m.entries().clone());
            let rebound = rebind_column_type(entries_ref, target_entries.data_type())?;
            let rebound_struct = rebound
                .as_any()
                .downcast_ref::<StructArray>()
                .ok_or_else(|| Error::invalid_input("rebound MapArray entries not StructArray"))?
                .clone();
            Ok(Arc::new(
                arrow_array::MapArray::try_new(
                    Arc::clone(target_entries),
                    m.offsets().clone(),
                    rebound_struct,
                    m.nulls().cloned(),
                    *sorted,
                )
                .map_err(|e| Error::invalid_input(format!("rebind MapArray: {e}")))?,
            ))
        }
        _ => Ok(col),
    }
}

fn rebind_container_overhead(data_type: &DataType) -> usize {
    match data_type {
        DataType::Struct(fields) => 160usize
            .saturating_add(fields.len().saturating_mul(std::mem::size_of::<ArrayRef>()))
            .saturating_add(fields.iter().fold(0usize, |acc, f| {
                acc.saturating_add(rebind_container_overhead(f.data_type()))
            })),
        DataType::List(elem)
        | DataType::LargeList(elem)
        | DataType::FixedSizeList(elem, _)
        | DataType::Map(elem, _) => {
            160usize.saturating_add(rebind_container_overhead(elem.data_type()))
        }
        _ => 0,
    }
}

#[inline]
fn align_64_buf(bytes: usize, include_overhead: bool) -> usize {
    if bytes == 0 {
        return 0;
    }
    if include_overhead {
        ((bytes.saturating_add(63)) & !63).saturating_add(64)
    } else {
        (bytes.saturating_add(63)) & !63
    }
}

fn estimate_null_array_bytes(data_type: &DataType, rows: usize, include_overhead: bool) -> usize {
    let struct_hdr = if include_overhead { 160 } else { 0 };
    let validity = align_64_buf(rows.div_ceil(8), include_overhead);
    match data_type {
        DataType::Null => struct_hdr,
        DataType::Boolean => struct_hdr
            .saturating_add(validity)
            .saturating_add(align_64_buf(rows.div_ceil(8), include_overhead)),
        DataType::Int8 | DataType::UInt8 => struct_hdr
            .saturating_add(validity)
            .saturating_add(align_64_buf(rows, include_overhead)),
        DataType::Int16 | DataType::UInt16 | DataType::Float16 => struct_hdr
            .saturating_add(validity)
            .saturating_add(align_64_buf(rows.saturating_mul(2), include_overhead)),
        DataType::Int32
        | DataType::UInt32
        | DataType::Float32
        | DataType::Date32
        | DataType::Time32(_)
        | DataType::Decimal32(_, _)
        | DataType::Interval(arrow_schema::IntervalUnit::YearMonth) => struct_hdr
            .saturating_add(validity)
            .saturating_add(align_64_buf(rows.saturating_mul(4), include_overhead)),
        DataType::Int64
        | DataType::UInt64
        | DataType::Float64
        | DataType::Date64
        | DataType::Time64(_)
        | DataType::Timestamp(_, _)
        | DataType::Duration(_)
        | DataType::Decimal64(_, _)
        | DataType::Interval(arrow_schema::IntervalUnit::DayTime) => struct_hdr
            .saturating_add(validity)
            .saturating_add(align_64_buf(rows.saturating_mul(8), include_overhead)),
        DataType::Decimal128(_, _)
        | DataType::Interval(arrow_schema::IntervalUnit::MonthDayNano) => struct_hdr
            .saturating_add(validity)
            .saturating_add(align_64_buf(rows.saturating_mul(16), include_overhead)),
        DataType::Decimal256(_, _) => struct_hdr
            .saturating_add(validity)
            .saturating_add(align_64_buf(rows.saturating_mul(32), include_overhead)),
        DataType::FixedSizeBinary(w) => {
            struct_hdr
                .saturating_add(validity)
                .saturating_add(align_64_buf(
                    rows.saturating_mul((*w).max(0) as usize),
                    include_overhead,
                ))
        }
        DataType::Utf8 | DataType::Binary => {
            struct_hdr
                .saturating_add(validity)
                .saturating_add(align_64_buf(
                    rows.saturating_add(1).saturating_mul(4),
                    include_overhead,
                ))
        }
        DataType::LargeUtf8 | DataType::LargeBinary => struct_hdr
            .saturating_add(validity)
            .saturating_add(align_64_buf(
                rows.saturating_add(1).saturating_mul(8),
                include_overhead,
            )),
        DataType::Utf8View | DataType::BinaryView => struct_hdr
            .saturating_add(validity)
            .saturating_add(align_64_buf(rows.saturating_mul(16), include_overhead)),
        DataType::List(elem) | DataType::Map(elem, _) => struct_hdr
            .saturating_add(validity)
            .saturating_add(align_64_buf(
                rows.saturating_add(1).saturating_mul(4),
                include_overhead,
            ))
            .saturating_add(estimate_null_array_bytes(
                elem.data_type(),
                0,
                include_overhead,
            )),
        DataType::LargeList(elem) => struct_hdr
            .saturating_add(validity)
            .saturating_add(align_64_buf(
                rows.saturating_add(1).saturating_mul(8),
                include_overhead,
            ))
            .saturating_add(estimate_null_array_bytes(
                elem.data_type(),
                0,
                include_overhead,
            )),
        DataType::ListView(elem) => struct_hdr
            .saturating_add(validity)
            .saturating_add(
                align_64_buf(rows.saturating_mul(4), include_overhead).saturating_mul(2),
            )
            .saturating_add(estimate_null_array_bytes(
                elem.data_type(),
                0,
                include_overhead,
            )),
        DataType::LargeListView(elem) => struct_hdr
            .saturating_add(validity)
            .saturating_add(
                align_64_buf(rows.saturating_mul(8), include_overhead).saturating_mul(2),
            )
            .saturating_add(estimate_null_array_bytes(
                elem.data_type(),
                0,
                include_overhead,
            )),
        DataType::FixedSizeList(elem, size) => {
            let child_rows = rows.saturating_mul((*size).max(0) as usize);
            // `arrow_array::new_null_array` expands `nulls.expand(*size)` for
            // non-nullable child structs (`child_rows.div_ceil(8)` bitmap).
            let expand_scratch = if include_overhead && !elem.is_nullable() {
                align_64_buf(child_rows.div_ceil(8), true)
            } else {
                0
            };
            struct_hdr
                .saturating_add(validity)
                .saturating_add(expand_scratch)
                .saturating_add(estimate_null_array_bytes(
                    elem.data_type(),
                    child_rows,
                    include_overhead,
                ))
        }
        DataType::Struct(fields) => {
            let vec_bytes = if include_overhead {
                fields.len().saturating_mul(std::mem::size_of::<ArrayRef>())
            } else {
                0
            };
            fields.iter().fold(
                struct_hdr
                    .saturating_add(validity)
                    .saturating_add(vec_bytes),
                |acc, f| {
                    acc.saturating_add(estimate_null_array_bytes(
                        f.data_type(),
                        rows,
                        include_overhead,
                    ))
                },
            )
        }
        DataType::Dictionary(key_dt, val_dt) => struct_hdr
            .saturating_add(estimate_null_array_bytes(key_dt, rows, include_overhead))
            .saturating_add(estimate_null_array_bytes(val_dt, 0, include_overhead)),
        DataType::RunEndEncoded(run_ends, values) => struct_hdr
            .saturating_add(estimate_null_array_bytes(
                run_ends.data_type(),
                1,
                include_overhead,
            ))
            .saturating_add(estimate_null_array_bytes(
                values.data_type(),
                1,
                include_overhead,
            )),
        DataType::Union(fields, mode) => {
            let type_ids = align_64_buf(rows, include_overhead);
            let offsets = match mode {
                arrow_schema::UnionMode::Dense => {
                    align_64_buf(rows.saturating_mul(4), include_overhead)
                }
                arrow_schema::UnionMode::Sparse => 0,
            };
            fields.iter().fold(
                struct_hdr.saturating_add(type_ids).saturating_add(offsets),
                |acc, (_, f)| {
                    acc.saturating_add(estimate_null_array_bytes(
                        f.data_type(),
                        rows,
                        include_overhead,
                    ))
                },
            )
        }
    }
}

fn estimate_source_bytes(
    source: &Source,
    columns: &[ArrayRef],
    rows: usize,
    include_overhead: bool,
) -> usize {
    match source {
        Source::Take(_) => 0,
        Source::Live => {
            let struct_hdr: usize = if include_overhead { 160 } else { 0 };
            struct_hdr.saturating_add(align_64_buf(rows.div_ceil(8), include_overhead))
        }
        Source::Null(dt) => estimate_null_array_bytes(dt, rows, include_overhead),
        Source::Nested(i, children, to) => {
            let hdr: usize = if include_overhead { 160 } else { 0 };
            match to {
                DataType::List(_) => {
                    let child_rows = columns
                        .get(*i)
                        .and_then(|c| c.as_any().downcast_ref::<GenericListArray<i32>>())
                        .map_or(0, |l| l.values().len());
                    let child_slice = columns
                        .get(*i)
                        .and_then(|c| c.as_any().downcast_ref::<GenericListArray<i32>>())
                        .map(|l| std::slice::from_ref(l.values()))
                        .unwrap_or(&[]);
                    hdr.saturating_add(estimate_source_bytes(
                        &children[0],
                        child_slice,
                        child_rows,
                        include_overhead,
                    ))
                }
                DataType::LargeList(_) => {
                    let child_rows = columns
                        .get(*i)
                        .and_then(|c| c.as_any().downcast_ref::<GenericListArray<i64>>())
                        .map_or(0, |l| l.values().len());
                    let child_slice = columns
                        .get(*i)
                        .and_then(|c| c.as_any().downcast_ref::<GenericListArray<i64>>())
                        .map(|l| std::slice::from_ref(l.values()))
                        .unwrap_or(&[]);
                    hdr.saturating_add(estimate_source_bytes(
                        &children[0],
                        child_slice,
                        child_rows,
                        include_overhead,
                    ))
                }
                DataType::FixedSizeList(_, _) => {
                    let child_rows = columns
                        .get(*i)
                        .and_then(|c| c.as_any().downcast_ref::<FixedSizeListArray>())
                        .map_or(0, |l| l.values().len());
                    let child_slice = columns
                        .get(*i)
                        .and_then(|c| c.as_any().downcast_ref::<FixedSizeListArray>())
                        .map(|l| std::slice::from_ref(l.values()))
                        .unwrap_or(&[]);
                    hdr.saturating_add(estimate_source_bytes(
                        &children[0],
                        child_slice,
                        child_rows,
                        include_overhead,
                    ))
                }
                DataType::Map(_, _) => {
                    let entries = columns
                        .get(*i)
                        .and_then(|c| c.as_any().downcast_ref::<arrow_array::MapArray>())
                        .map(|m| (m.entries().len(), Arc::new(m.entries().clone()) as ArrayRef));
                    match entries {
                        Some((child_rows, entries_ref)) => {
                            hdr.saturating_add(estimate_source_bytes(
                                &children[0],
                                std::slice::from_ref(&entries_ref),
                                child_rows,
                                include_overhead,
                            ))
                        }
                        None => hdr,
                    }
                }
                DataType::Struct(target_children) => {
                    let vec_bytes = if include_overhead {
                        target_children
                            .len()
                            .saturating_mul(std::mem::size_of::<ArrayRef>())
                    } else {
                        0
                    };
                    let struct_cols = columns
                        .get(*i)
                        .and_then(|c| c.as_any().downcast_ref::<StructArray>())
                        .map(|s| s.columns())
                        .unwrap_or(&[]);
                    children
                        .iter()
                        .fold(hdr.saturating_add(vec_bytes), |acc, child| {
                            acc.saturating_add(estimate_source_bytes(
                                child,
                                struct_cols,
                                rows,
                                include_overhead,
                            ))
                        })
                }
                _ => hdr,
            }
        }
    }
}

fn resolve_field(
    field: &ArrowField,
    source_fields: &[arrow_schema::FieldRef],
    claimed: &[bool],
    pk_columns: &[String],
    // `_tombstone` is a column of the batch, not a name that means anything
    // inside one. A struct child may legitimately be called that, and at depth
    // it is an ordinary field: absent from the source it is null, like any
    // other. `pk_columns` is emptied at depth for the same reason.
    top_level: bool,
) -> Result<Source> {
    let name = field.name();
    let index = source_index(field, source_fields, claimed);

    let Some(index) = index else {
        if top_level && name == TOMBSTONE {
            return Ok(Source::Live);
        }
        if pk_columns.iter().any(|c| c == name) {
            return Err(Error::invalid_input(format!(
                "batch is missing primary key column `{name}` declared by the schema"
            )));
        }
        return Ok(Source::Null(field.data_type().clone()));
    };

    let source = &source_fields[index];
    // A nested column's children are part of the array's own type, metadata
    // included, so the array is rebuilt under the target's children even when
    // nothing about them moved — otherwise the batch disagrees with the schema
    // it is built under. The leaves are reused, so it costs a pointer copy.
    if is_nested(field.data_type()) {
        return Ok(Source::Nested(
            index,
            resolve_children(source, field)?,
            field.data_type().clone(),
        ));
    }
    if source.data_type() == field.data_type() {
        return Ok(Source::Take(index));
    }
    // Same column, different type. A MemWAL table refuses type changes, so
    // report it rather than convert.
    Err(Error::invalid_input(format!(
        "column `{name}` is stored as {} and the schema declares {}; a column's type \
         cannot change on a table with a MemWAL",
        source.data_type(),
        field.data_type()
    )))
}

/// The source field `field` resolves to.
fn source_index(
    field: &ArrowField,
    source_fields: &[arrow_schema::FieldRef],
    claimed: &[bool],
) -> Option<usize> {
    let by_id = field_id_of(field).and_then(|id| {
        source_fields
            .iter()
            .position(|f| field_id_of(f) == Some(id))
    });
    // Ids first. The name fallback is asymmetric on purpose: it fires for a
    // target field carrying no id, and for one whose id no source field has --
    // an id-bearing target against an unstamped source still matches by name.
    let by_name = || {
        source_fields
            .iter()
            .position(|f| f.name() == field.name())
            .filter(|i| !claimed[*i])
    };
    match field_id_of(field) {
        // The target names an identity: only that identity answers for it,
        // unless the source has none to be matched on.
        Some(_) => by_id.or_else(|| {
            source_fields
                .iter()
                .all(|f| field_id_of(f).is_none())
                .then(by_name)
                .flatten()
        }),
        None => by_name(),
    }
}

/// `target` with each blob v2 field the source holds writer-prepared, at any
/// depth, typed prepared, so resolution keeps the reference it carries instead
/// of rebuilding the declared logical layout. Fields pair up as resolution
/// pairs them. A blob held as descriptors is an error: resolved as declared, it
/// would come back empty.
pub(super) fn with_prepared_blobs_held(
    source: &arrow_schema::Fields,
    target: &arrow_schema::Fields,
) -> Result<arrow_schema::Fields> {
    let claimed = claimed_by_id(source, target);
    target
        .iter()
        .map(|field| {
            let Some(held) = source_index(field, source, &claimed).map(|i| &source[i]) else {
                return Ok(Arc::clone(field));
            };
            if blob_v2_layout(field).is_some() {
                return match blob_v2_layout(held) {
                    Some(BlobV2Layout::Prepared) => {
                        Ok(Arc::new(logical_to_prepared_blob_field(field)?))
                    }
                    Some(BlobV2Layout::Descriptor) => Err(Error::invalid_input(format!(
                        "blob column `{}` is held as descriptors, which carry no data to \
                         reconcile; read it prepared or logical",
                        held.name()
                    ))),
                    _ => Ok(Arc::clone(field)),
                };
            }
            let (Some(held_children), Some(children)) = (
                children_of(held.data_type()),
                children_of(field.data_type()),
            ) else {
                return Ok(Arc::clone(field));
            };
            let children = with_prepared_blobs_held(&held_children, &children)?;
            Ok(Arc::new(field.as_ref().clone().with_data_type(
                with_children(field.data_type(), children),
            )))
        })
        .collect()
}

/// `data_type` holding `children`, for a type [`children_of`] returns them for.
pub(super) fn with_children(data_type: &DataType, children: arrow_schema::Fields) -> DataType {
    match data_type {
        DataType::List(_) => DataType::List(Arc::clone(&children[0])),
        DataType::LargeList(_) => DataType::LargeList(Arc::clone(&children[0])),
        DataType::FixedSizeList(_, size) => {
            DataType::FixedSizeList(Arc::clone(&children[0]), *size)
        }
        DataType::Map(_, sorted) => DataType::Map(Arc::clone(&children[0]), *sorted),
        _ => DataType::Struct(children),
    }
}

/// Borrowed child field slice of a nested type, without cloning `ArrowField`
/// names or metadata.
fn child_field_refs(data_type: &DataType) -> Option<&[arrow_schema::FieldRef]> {
    match data_type {
        DataType::Struct(children) => Some(children.as_ref()),
        DataType::List(element)
        | DataType::LargeList(element)
        | DataType::FixedSizeList(element, _)
        | DataType::Map(element, _) => Some(std::slice::from_ref(element)),
        _ => None,
    }
}

/// Whether this type carries its children inside its own type, so an array of
/// it has to be rebuilt rather than taken as it stands.
fn is_nested(data_type: &DataType) -> bool {
    child_field_refs(data_type).is_some()
}

/// The child fields of a nested type, if it has them.
pub(super) fn children_of(data_type: &DataType) -> Option<arrow_schema::Fields> {
    match data_type {
        DataType::Struct(children) => Some(children.clone()),
        // A list has exactly one child: its element. Its name is part of the
        // type, so it is resolved like any other.
        DataType::List(element) | DataType::LargeList(element) => {
            Some(vec![element.as_ref().clone()].into())
        }
        DataType::FixedSizeList(element, _) => Some(vec![element.as_ref().clone()].into()),
        // A map's child is its entries struct, which carries the key and value
        // as children of its own.
        DataType::Map(entries, _) => Some(vec![entries.as_ref().clone()].into()),
        _ => None,
    }
}

/// How each of `field`'s children is produced from `source`'s.
fn resolve_children(source: &ArrowField, field: &ArrowField) -> Result<Vec<Source>> {
    let (Some(source_children), Some(target_children)) = (
        child_field_refs(source.data_type()),
        child_field_refs(field.data_type()),
    ) else {
        return Err(Error::invalid_input(format!(
            "column `{}` is stored as {} and the schema declares {}; a column's type \
             cannot change on a table with a MemWAL",
            field.name(),
            source.data_type(),
            field.data_type()
        )));
    };
    // Prepared Blob children have fixed roles and order. The complete
    // input layout has a position field id that the generation's logical
    // layout does not retain. Align the prepared values by role while
    // rebuilding the array with the target's field metadata.
    if blob_v2_layout(source) == Some(BlobV2Layout::Prepared)
        && blob_v2_layout(field) == Some(BlobV2Layout::Prepared)
    {
        return Ok((0..target_children.len()).map(Source::Take).collect());
    }
    let claimed = claimed_by_id(source_children, target_children);
    let mut children = Vec::with_capacity(target_children.len());
    for child in target_children {
        children.push(resolve_field(child, source_children, &claimed, &[], false)?);
    }
    Ok(children)
}

/// Upper bound on heap bytes allocated by [`claimed_by_id`] for `source`.
fn claimed_by_id_bytes(source: &[arrow_schema::FieldRef]) -> usize {
    if source.is_empty() {
        return 0;
    }
    let vec_bytes = source.len();
    if source.len() == 1 {
        return vec_bytes;
    }
    let id_count = source.iter().filter(|f| field_id_of(f).is_some()).count();
    if id_count == 0 {
        return vec_bytes;
    }
    // `HashMap::<i32, usize>::with_capacity(id_count)` allocates once with
    // hashbrown's 7/8 load factor (`ceil(n * 8 / 7)`, min 4, next power of
    // two) for `(i32, usize)` entries + 1 control byte/bucket + trailing
    // `Group::WIDTH` control bytes and alignment padding (<= 64 B).
    let needed = id_count.saturating_mul(8).div_ceil(7).max(4);
    let buckets = needed.checked_next_power_of_two().unwrap_or(needed);
    let map_bytes = buckets
        .saturating_mul(std::mem::size_of::<(i32, usize)>().saturating_add(1))
        .saturating_add(64);
    vec_bytes.saturating_add(map_bytes)
}

/// Source columns an id match has taken, which a name match may not take again.
fn claimed_by_id(
    source: &[arrow_schema::FieldRef],
    target: &[arrow_schema::FieldRef],
) -> Vec<bool> {
    if source.is_empty() {
        return Vec::new();
    }
    let mut claimed = vec![false; source.len()];
    if source.len() == 1 {
        if let Some(sid) = field_id_of(&source[0]) {
            claimed[0] = target.iter().any(|f| field_id_of(f) == Some(sid));
        }
        return claimed;
    }
    let id_count = source.iter().filter(|f| field_id_of(f).is_some()).count();
    if id_count == 0 {
        return claimed;
    }
    let mut by_id: HashMap<i32, usize> = HashMap::with_capacity(id_count);
    for (i, f) in source.iter().enumerate() {
        if let Some(id) = field_id_of(f) {
            by_id.insert(id, i);
        }
    }
    for field in target {
        if let Some(i) = field_id_of(field).and_then(|id| by_id.get(&id)) {
            claimed[*i] = true;
        }
    }
    claimed
}

/// One list column rebuilt around a reconciled element, for either offset width.
fn rebuild_list<O: arrow_array::OffsetSizeTrait>(
    column: &ArrayRef,
    element_source: &Source,
    target: &DataType,
    name: &str,
) -> Result<ArrayRef> {
    let list = column
        .as_any()
        .downcast_ref::<GenericListArray<O>>()
        .ok_or_else(|| Error::invalid_input(format!("column `{name}` is not a list")))?;
    let Some(element) = children_of(target).and_then(|c| c.first().cloned()) else {
        unreachable!("a list target has an element");
    };
    let child = take_column(
        element_source,
        std::slice::from_ref(list.values()),
        list.values().len(),
        element.name(),
    )?;
    Ok(Arc::new(
        GenericListArray::<O>::try_new(
            element,
            list.offsets().clone(),
            child,
            list.nulls().cloned(),
        )
        .map_err(|e| Error::invalid_input(format!("rebuild list column `{name}`: {e}")))?,
    ))
}

/// One stored column under the type the caller declared.
fn take_column(source: &Source, columns: &[ArrayRef], rows: usize, name: &str) -> Result<ArrayRef> {
    match source {
        Source::Take(i) => Ok(Arc::clone(&columns[*i])),
        // A list is rebuilt around its element: the offsets and the validity say
        // which rows hold what, and only the element's own type moves. The two
        // offset widths are different array types and neither downcasts to the
        // other.
        Source::Nested(i, children, to @ DataType::List(_)) => {
            rebuild_list::<i32>(&columns[*i], &children[0], to, name)
        }
        Source::Nested(i, children, to @ DataType::LargeList(_)) => {
            rebuild_list::<i64>(&columns[*i], &children[0], to, name)
        }
        // A map is its entries struct behind offsets. The sortedness flag is
        // part of the type, so it comes from the target with the rest of it.
        Source::Nested(i, children, to @ DataType::Map(_, sorted)) => {
            let map = columns[*i]
                .as_any()
                .downcast_ref::<arrow_array::MapArray>()
                .ok_or_else(|| Error::invalid_input(format!("column `{name}` is not a map")))?;
            let Some(entries) = children_of(to).and_then(|c| c.first().cloned()) else {
                unreachable!("a map target has an entries field");
            };
            let stored_entries: ArrayRef = Arc::new(map.entries().clone());
            let rebuilt = take_column(
                &children[0],
                std::slice::from_ref(&stored_entries),
                map.entries().len(),
                entries.name(),
            )?;
            let rebuilt = rebuilt
                .as_any()
                .downcast_ref::<StructArray>()
                .ok_or_else(|| {
                    Error::invalid_input(format!("map column `{name}` entries are not a struct"))
                })?
                .clone();
            Ok(Arc::new(
                arrow_array::MapArray::try_new(
                    entries,
                    map.offsets().clone(),
                    rebuilt,
                    map.nulls().cloned(),
                    *sorted,
                )
                .map_err(|e| Error::invalid_input(format!("rebuild map column `{name}`: {e}")))?,
            ))
        }
        // A fixed-size list is rebuilt the same way, keeping its width.
        Source::Nested(i, children, to @ DataType::FixedSizeList(_, _)) => {
            let DataType::FixedSizeList(_, size) = to else {
                unreachable!("matched above");
            };
            let list = columns[*i]
                .as_any()
                .downcast_ref::<FixedSizeListArray>()
                .ok_or_else(|| {
                    Error::invalid_input(format!("column `{name}` is not a fixed-size list"))
                })?;
            let Some(element) = children_of(to).and_then(|c| c.first().cloned()) else {
                unreachable!("a fixed-size list target has an element");
            };
            let child = take_column(
                &children[0],
                std::slice::from_ref(list.values()),
                list.values().len(),
                element.name(),
            )?;
            Ok(Arc::new(
                FixedSizeListArray::try_new(element, *size, child, list.nulls().cloned()).map_err(
                    |e| {
                        Error::invalid_input(format!(
                            "rebuild fixed-size list column `{name}`: {e}"
                        ))
                    },
                )?,
            ))
        }
        Source::Nested(i, children, to) => {
            let DataType::Struct(target_children) = to else {
                unreachable!("Nested is only built for a struct or list target");
            };
            let struct_array = columns[*i]
                .as_any()
                .downcast_ref::<StructArray>()
                .ok_or_else(|| Error::invalid_input(format!("column `{name}` is not a struct")))?;
            let built = children
                .iter()
                .zip(target_children)
                .map(|(child, field)| {
                    take_column(child, struct_array.columns(), rows, field.name())
                })
                .collect::<Result<Vec<_>>>()?;
            Ok(Arc::new(
                StructArray::try_new(
                    target_children.clone(),
                    built,
                    struct_array.nulls().cloned(),
                )
                .map_err(|e| {
                    Error::invalid_input(format!("rebuild struct column `{name}`: {e}"))
                })?,
            ))
        }
        Source::Null(ty) => Ok(arrow_array::new_null_array(ty, rows)),
        Source::Live => Ok(Arc::new(BooleanArray::new(
            BooleanBuffer::new_unset(rows),
            None,
        ))),
    }
}

#[cfg(test)]
mod relabel_tests {
    use super::*;
    use arrow_array::{
        Array, FixedSizeListArray, Int64Array, LargeListArray, ListArray, StructArray,
    };
    use arrow_buffer::{NullBuffer, OffsetBuffer};
    use arrow_schema::Fields;

    /// A nested column resolves by the field ids Lance puts on its children.
    /// If Lance starts giving children to a type [`is_nested`] does not know,
    /// those ids go unrestored and the column falls back to matching by name --
    /// the failure this module exists to prevent. So every type Lance gives
    /// children to has to be one we recurse into.
    #[test]
    fn every_type_lance_gives_children_to_is_one_we_recurse_into() {
        let item = || Arc::new(ArrowField::new("item", DataType::Int64, true));
        let a_struct = || Fields::from(vec![ArrowField::new("a", DataType::Int64, true)]);
        let entries = Arc::new(ArrowField::new(
            "entries",
            DataType::Struct(Fields::from(vec![
                ArrowField::new("key", DataType::Int64, false),
                ArrowField::new("value", DataType::Int64, true),
            ])),
            false,
        ));
        let candidates = [
            DataType::Int64,
            DataType::Struct(a_struct()),
            DataType::List(item()),
            DataType::LargeList(item()),
            DataType::FixedSizeList(item(), 2),
            DataType::FixedSizeList(
                Arc::new(ArrowField::new("item", DataType::Struct(a_struct()), true)),
                2,
            ),
            DataType::Map(entries, false),
            DataType::ListView(item()),
            DataType::LargeListView(item()),
            DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
            DataType::RunEndEncoded(
                Arc::new(ArrowField::new("run_ends", DataType::Int32, false)),
                item(),
            ),
        ];
        for data_type in candidates {
            let field = ArrowField::new("c", data_type.clone(), true);
            // A type Lance refuses outright can never reach a MemWAL.
            let Ok(lance) = lance_core::datatypes::Field::try_from(&field) else {
                continue;
            };
            if !lance.children.is_empty() {
                assert!(
                    is_nested(&data_type),
                    "Lance gives {data_type:?} children, so reconcile must recurse into it"
                );
            }
            if let Some(children) = children_of(&data_type) {
                assert_eq!(
                    with_children(&data_type, children),
                    data_type,
                    "rebuilding {data_type:?} from its own children gives it back"
                );
            }
        }
    }

    fn stamped(name: &str, data_type: DataType, id: i32) -> ArrowField {
        ArrowField::new(name, data_type, true).with_metadata(HashMap::from([(
            LANCE_FIELD_ID_KEY.to_string(),
            id.to_string(),
        )]))
    }

    /// Relabel `column` to its own type with the field ids stripped, and check
    /// that nothing but the labels moved.
    fn strip_and_check(column: ArrayRef) -> ArrayRef {
        let plain = without_field_ids_in(column.data_type());
        let out = relabel_to(&column, &plain).expect("relabel");
        assert_eq!(out.data_type(), &plain, "every level is relabelled");
        assert_eq!(out.len(), column.len(), "row count is preserved");
        assert_eq!(
            out.null_count(),
            column.null_count(),
            "validity is preserved"
        );
        out
    }

    /// Arrow validates a struct against the child types its own type declares,
    /// so a relabel that stops at the outer level produces a rejected array.
    #[test]
    fn relabel_reaches_a_nested_child() {
        let inner_stamped = stamped("b", DataType::Int64, 3);
        let middle_stamped = stamped(
            "inner",
            DataType::Struct(Fields::from(vec![inner_stamped.clone()])),
            2,
        );
        let outer_stamped = DataType::Struct(Fields::from(vec![middle_stamped.clone()]));

        let leaf = Arc::new(Int64Array::from(vec![Some(7)])) as ArrayRef;
        let middle = StructArray::new(
            Fields::from(vec![inner_stamped]),
            vec![Arc::clone(&leaf)],
            None,
        );
        let outer = Arc::new(StructArray::new(
            Fields::from(vec![middle_stamped]),
            vec![Arc::new(middle) as ArrayRef],
            None,
        )) as ArrayRef;
        assert_eq!(outer.data_type(), &outer_stamped);

        let plain = without_field_ids_in(&outer_stamped);
        let relabelled = relabel_to(&outer, &plain).expect("relabel a nested column");
        assert_eq!(relabelled.data_type(), &plain, "every level is relabelled");

        // The values have to survive, not just the type.
        let as_struct = relabelled
            .as_any()
            .downcast_ref::<StructArray>()
            .expect("a struct");
        let middle = as_struct
            .column(0)
            .as_any()
            .downcast_ref::<StructArray>()
            .expect("a nested struct");
        let values = middle
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("the leaf");
        assert_eq!(values.value(0), 7);
    }

    /// A map is a nested container like any other: its entries carry field ids
    /// of their own, so a rename inside one has to resolve by id rather than
    /// read as a changed type.
    #[test]
    fn a_renamed_field_inside_a_map_resolves_by_id() {
        let entry = |value: &str| {
            ArrowField::new(
                "entries",
                DataType::Struct(Fields::from(vec![
                    stamped("key", DataType::Int64, 2).with_nullable(false),
                    stamped(value, DataType::Int64, 3),
                ])),
                false,
            )
        };
        let keys = Arc::new(Int64Array::from(vec![1, 2])) as ArrayRef;
        let values = Arc::new(Int64Array::from(vec![10, 20])) as ArrayRef;
        let entries = StructArray::new(
            Fields::from(vec![
                stamped("key", DataType::Int64, 2).with_nullable(false),
                stamped("old", DataType::Int64, 3),
            ]),
            vec![keys, values],
            None,
        );
        let column = Arc::new(
            arrow_array::MapArray::try_new(
                Arc::new(entry("old")),
                arrow_buffer::OffsetBuffer::new(vec![0, 2].into()),
                entries,
                None,
                false,
            )
            .unwrap(),
        ) as ArrayRef;

        let source = ArrowSchema::new(vec![stamped(
            "m",
            DataType::Map(Arc::new(entry("old")), false),
            1,
        )]);
        let target: SchemaRef = Arc::new(ArrowSchema::new(vec![stamped(
            "m",
            DataType::Map(Arc::new(entry("new")), false),
            1,
        )]));
        let batch = RecordBatch::try_new(Arc::new(source.clone()), vec![column]).unwrap();

        let plan = Plan::resolve(&source, &target, &[]).expect("a rename inside a map resolves");
        let out = plan.apply(&batch).expect("apply");
        let map = out
            .column(0)
            .as_any()
            .downcast_ref::<arrow_array::MapArray>()
            .expect("a map");
        assert_eq!(
            map.entries().column_names(),
            vec!["key", "new"],
            "the renamed entry arrives under its new name"
        );
        let vals = map
            .entries()
            .column(1)
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("values");
        assert_eq!(
            (vals.value(0), vals.value(1)),
            (10, 20),
            "carrying its values"
        );
        assert_eq!(map.value_length(0), 2, "and its offsets");
    }

    /// A struct whose parent is null at one row, and whose child is null at
    /// another: both levels of validity have to survive the relabel.
    /// `_tombstone` names a column of the batch, not a field inside one. A
    /// struct child may legitimately carry that name, and at depth it is an
    /// ordinary field: absent from the source it is null like any other, not
    /// the live-row marker. Treating it as the marker also fails outright when
    /// the child is not Boolean.
    #[test]
    fn a_struct_child_named_like_the_tombstone_is_an_ordinary_field() {
        let kept = stamped("kept", DataType::Int64, 2);
        let source = ArrowSchema::new(vec![
            stamped("id", DataType::Int64, 0),
            stamped(
                "info",
                DataType::Struct(Fields::from(vec![kept.clone()])),
                1,
            ),
        ]);
        // The table declares a child with the tombstone's name that the
        // generation never stored -- and typed Int64, which the live marker
        // could not be built as.
        let target = Arc::new(ArrowSchema::new(vec![
            stamped("id", DataType::Int64, 0),
            stamped(
                "info",
                DataType::Struct(Fields::from(vec![
                    kept.clone(),
                    stamped(TOMBSTONE, DataType::Int64, 3),
                ])),
                1,
            ),
        ]));
        let batch = RecordBatch::try_new(
            Arc::new(source.clone()),
            vec![
                Arc::new(Int64Array::from(vec![1])) as ArrayRef,
                Arc::new(StructArray::new(
                    Fields::from(vec![kept]),
                    vec![Arc::new(Int64Array::from(vec![7])) as ArrayRef],
                    None,
                )),
            ],
        )
        .expect("a batch under the source schema");

        let out = Plan::resolve(&source, &target, &["id".to_string()])
            .expect("a nested field named like the tombstone resolves")
            .emitting_plain_schema()
            .apply(&batch)
            .expect("and applies");
        let info = out
            .column_by_name("info")
            .expect("info")
            .as_any()
            .downcast_ref::<StructArray>()
            .expect("a struct");
        assert!(
            info.column_by_name(TOMBSTONE)
                .expect("the child")
                .is_null(0),
            "a child the generation never stored is null, whatever it is called"
        );
    }

    #[test]
    fn a_null_parent_and_a_null_child_both_survive() {
        let child = stamped("b", DataType::Int64, 3);
        let values = Arc::new(Int64Array::from(vec![Some(1), None, Some(3)])) as ArrayRef;
        let column = Arc::new(StructArray::new(
            Fields::from(vec![child]),
            vec![values],
            Some(NullBuffer::from(vec![true, true, false])),
        )) as ArrayRef;

        let out = strip_and_check(column);
        let out = out.as_any().downcast_ref::<StructArray>().expect("struct");
        assert!(out.is_null(2), "the null parent stays null");
        let inner = out
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("the child");
        assert_eq!(inner.value(0), 1);
        assert!(inner.is_null(1), "the null child stays null");
    }

    /// A list carries offsets and its own validity, and the element carries
    /// values: an empty list, a null list and a null element in one column.
    #[test]
    fn a_lists_offsets_and_validity_survive() {
        let element = stamped(
            "item",
            DataType::Struct(Fields::from(vec![stamped("b", DataType::Int64, 4)])),
            3,
        );
        let leaf = Arc::new(Int64Array::from(vec![Some(1), None, Some(3)])) as ArrayRef;
        let inner = Arc::new(StructArray::new(
            Fields::from(vec![stamped("b", DataType::Int64, 4)]),
            vec![leaf],
            None,
        )) as ArrayRef;
        // Rows: [two elements], [], null.
        let column = Arc::new(ListArray::new(
            Arc::new(element),
            OffsetBuffer::new(vec![0, 2, 2, 3].into()),
            inner,
            Some(NullBuffer::from(vec![true, true, false])),
        )) as ArrayRef;

        let out = strip_and_check(column);
        let out = out.as_any().downcast_ref::<ListArray>().expect("list");
        assert_eq!(out.value_length(0), 2, "the first row keeps two elements");
        assert_eq!(out.value_length(1), 0, "the empty list stays empty");
        assert!(out.is_null(2), "the null list stays null");
    }

    /// `LargeList` is a different offset width, and neither array downcasts to
    /// the other.
    #[test]
    fn a_large_lists_offsets_survive() {
        let element = stamped("item", DataType::Int64, 3);
        let values = Arc::new(Int64Array::from(vec![1, 2, 3])) as ArrayRef;
        let column = Arc::new(LargeListArray::new(
            Arc::new(element),
            OffsetBuffer::new(vec![0i64, 2, 3].into()),
            values,
            None,
        )) as ArrayRef;

        let out = strip_and_check(column);
        let out = out
            .as_any()
            .downcast_ref::<LargeListArray>()
            .expect("a large list, not a list");
        assert_eq!(out.value_length(0), 2);
        assert_eq!(out.value_length(1), 1);
    }

    /// A fixed-size list's width lives in its type, so a relabel must carry it.
    #[test]
    fn a_fixed_size_lists_width_survives() {
        let element = stamped("item", DataType::Int64, 3);
        let values = Arc::new(Int64Array::from(vec![1, 2, 3, 4])) as ArrayRef;
        let column =
            Arc::new(FixedSizeListArray::new(Arc::new(element), 2, values, None)) as ArrayRef;

        let out = strip_and_check(column);
        assert!(
            matches!(out.data_type(), DataType::FixedSizeList(_, 2)),
            "the width is part of the type, got {:?}",
            out.data_type()
        );
    }

    /// A sliced array carries a non-zero offset into its buffers. Relabelling
    /// must not reinterpret that as a full array.
    #[test]
    fn a_slice_keeps_its_offset() {
        let child = stamped("b", DataType::Int64, 3);
        let values = Arc::new(Int64Array::from(vec![1, 2, 3, 4])) as ArrayRef;
        let whole = StructArray::new(Fields::from(vec![child]), vec![values], None);
        let column = Arc::new(whole.slice(2, 2)) as ArrayRef;

        let out = strip_and_check(column);
        let out = out.as_any().downcast_ref::<StructArray>().expect("struct");
        let inner = out
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("the child");
        assert_eq!(
            (0..out.len()).map(|i| inner.value(i)).collect::<Vec<_>>(),
            vec![3, 4],
            "the slice reads its own rows, not the array's first ones"
        );
    }

    /// An empty batch has no values to check, so the schema is the whole
    /// contract.
    #[test]
    fn an_empty_column_is_still_relabelled() {
        let child = stamped("b", DataType::Int64, 3);
        let column = Arc::new(StructArray::new(
            Fields::from(vec![child]),
            vec![Arc::new(Int64Array::from(Vec::<i64>::new())) as ArrayRef],
            None,
        )) as ArrayRef;
        let out = strip_and_check(column);
        assert_eq!(out.len(), 0);
    }

    #[test]
    fn estimate_resolve_bytes_covers_wide_target_and_exact_vec_capacity() {
        let source = ArrowSchema::new(vec![
            stamped("id", DataType::Int64, 0),
            stamped("v0", DataType::Int64, 1),
        ]);
        let mut target_fields = vec![
            stamped("id", DataType::Int64, 0),
            stamped("v0", DataType::Int64, 1),
        ];
        for i in 1..511 {
            target_fields.push(stamped(&format!("v{i}"), DataType::Int64, i + 1));
        }
        target_fields.push(ArrowField::new(TOMBSTONE, DataType::Boolean, false));
        assert_eq!(target_fields.len(), 513);
        let target = Arc::new(ArrowSchema::new(target_fields));

        let estimate = Plan::estimate_resolve_bytes(&source, &target);
        let plan = Plan::resolve(&source, &target, &["id".to_string()]).expect("resolve");
        assert!(!plan.is_identity());
        assert_eq!(
            plan.sources.capacity(),
            target.fields().len(),
            "Plan::resolve must preallocate exact target length without geometric growth"
        );
        let lower_bound = plan.sources.capacity() * std::mem::size_of::<Source>()
            + claimed_by_id_bytes(source.fields());
        assert!(
            estimate >= lower_bound,
            "estimate {estimate} < lower_bound {lower_bound}"
        );
    }

    #[test]
    fn estimate_resolve_bytes_covers_hashbrown_bucket_rounding_and_nested_children() {
        let mut source_fields: Vec<ArrowField> = (0..896)
            .map(|i| stamped(&format!("c{i}"), DataType::Int64, i))
            .collect();
        let nested_struct_fields = Fields::from(vec![
            stamped("a", DataType::Int64, 10_001),
            stamped("b", DataType::Utf8, 10_002),
            stamped("c", DataType::Boolean, 10_003),
        ]);
        let base_elem = stamped("item", DataType::Struct(nested_struct_fields), 10_000);
        let mut heavy_meta = base_elem.metadata().clone();
        heavy_meta.insert("lance:doc".to_string(), "x".repeat(4096));
        let list_elem = base_elem.with_metadata(heavy_meta);
        source_fields.push(stamped("nested", DataType::List(Arc::new(list_elem)), 896));
        assert_eq!(source_fields.len(), 897);
        let source = ArrowSchema::new(source_fields);

        // Target drops most columns and evolves the nested struct by adding a field.
        let evolved_struct = Fields::from(vec![
            stamped("a", DataType::Int64, 10_001),
            stamped("b", DataType::Utf8, 10_002),
            stamped("c", DataType::Boolean, 10_003),
            stamped("d", DataType::Int32, 10_004),
            stamped("e", DataType::Float64, 10_005),
        ]);
        let target = Arc::new(ArrowSchema::new(vec![
            stamped("c0", DataType::Int64, 0),
            stamped(
                "nested",
                DataType::List(Arc::new(stamped(
                    "item",
                    DataType::Struct(evolved_struct),
                    10_000,
                ))),
                896,
            ),
        ]));

        // 897 distinct IDs require 2048 hashbrown buckets at 7/8 load factor.
        let expected_min_map = 2048 * (std::mem::size_of::<(i32, usize)>() + 1) + 897;
        assert!(
            claimed_by_id_bytes(source.fields()) >= expected_min_map,
            "claimed_by_id_bytes {} < 2048-bucket floor {}",
            claimed_by_id_bytes(source.fields()),
            expected_min_map
        );

        let estimate = Plan::estimate_resolve_bytes(&source, &target);
        let plan = Plan::resolve(&source, &target, &["c0".to_string()]).expect("resolve");
        assert_eq!(plan.sources.capacity(), target.fields().len());
        fn actual_source_cap_bytes(sources: &[Source], cap: usize) -> usize {
            let mut total = cap * std::mem::size_of::<Source>();
            for src in sources {
                if let Source::Nested(_, children, _) = src {
                    assert_eq!(
                        children.capacity(),
                        children.len(),
                        "resolve_children must preallocate exact child length"
                    );
                    total += actual_source_cap_bytes(children, children.capacity());
                }
            }
            total
        }
        let actual_sources = actual_source_cap_bytes(&plan.sources, plan.sources.capacity());
        let lower_bound = expected_min_map + actual_sources;
        assert!(
            estimate >= lower_bound,
            "estimate {estimate} < lower_bound {lower_bound}"
        );
    }

    /// Nothing to change is the fast path, and it has to return the same
    /// arrays rather than a rebuilt approximation of them.
    #[test]
    fn a_column_already_in_the_target_shape_is_returned_as_it_stands() {
        let plain = ArrowField::new("b", DataType::Int64, true);
        let column = Arc::new(StructArray::new(
            Fields::from(vec![plain]),
            vec![Arc::new(Int64Array::from(vec![1, 2])) as ArrayRef],
            None,
        )) as ArrayRef;
        let out = relabel_to(&column, column.data_type()).expect("relabel");
        assert_eq!(out.data_type(), column.data_type());
        assert_eq!(out.len(), 2);
    }
}
