// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::ops::Range;
use std::sync::Arc;

use arrow_array::types::UInt64Type;
use arrow_array::{
    Array, ArrayRef, FixedSizeListArray, GenericListArray, MapArray, OffsetSizeTrait, RecordBatch,
    StructArray, UInt32Array, cast::AsArray, make_array,
};
use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
use futures::future::BoxFuture;
use futures::{FutureExt, StreamExt, TryFutureExt};
use lance_core::cache::LanceCache;
use lance_core::datatypes::{
    BLOB_DESC_LANCE_FIELD, BLOB_V2_DESC_FIELDS, BlobKind, Field as LanceField, Schema,
};
use lance_core::utils::io_stats::IoStatsRecorder;
use lance_core::{Error, Result};
use lance_encoding::decoder::{ColumnInfo, FilterExpression, PageEncoding};
use lance_encoding::format::metadata::page_layout::Layout;
use lance_file::reader::{
    ProjectedFileReader, ReadEstimate, ReadEstimates, ReaderProjection, structural_fields_by_column,
};
use lance_file::version::ConcreteFileVersion;
use lance_file::{LanceEncodingsIo, versions as file_versions};
use lance_io::ReadBatchParams;
use lance_io::scheduler::FileScheduler;
use lance_table::format::{DataFile, Fragment};
use lance_table::utils::stream::{ReadBatchTask, ReadBatchTaskStream};
use object_store::path::Path;

use super::GenericFileReader;
use super::decoded_width::FileWidths;
use crate::packed_struct;
use crate::read_budget::DecodedColumnWidths;

/// Request the legacy descriptor layout for the blobs a file stores that way.
/// Adaptation belongs at the dataset boundary so the released file readers
/// retain their original behavior.
fn legacy_blob_read_schema<'a>(schema: &'a Schema, legacy_blobs: &HashSet<i32>) -> Cow<'a, Schema> {
    fn adapt(field: &mut LanceField, legacy_blobs: &HashSet<i32>) {
        if field.is_blob_v2() && legacy_blobs.contains(&field.id) {
            // Drop the Blob v2 packing marker along with its descriptor children.
            field.metadata.clone_from(&BLOB_DESC_LANCE_FIELD.metadata);
            field
                .logical_type
                .clone_from(&BLOB_DESC_LANCE_FIELD.logical_type);
            field.children.clone_from(&BLOB_DESC_LANCE_FIELD.children);
        } else {
            for child in &mut field.children {
                adapt(child, legacy_blobs);
            }
        }
    }
    if legacy_blobs.is_empty()
        || !schema
            .fields_pre_order()
            .any(|field| field.is_blob_v2() && legacy_blobs.contains(&field.id))
    {
        return Cow::Borrowed(schema);
    }
    let mut schema = schema.clone();
    for field in &mut schema.fields {
        adapt(field, legacy_blobs);
    }
    Cow::Owned(schema)
}

pub(super) type PackedStructLayouts = HashMap<i32, Vec<LanceField>>;

/// The manifest maps packed parents to columns without describing their children.
/// Validate their identity and keep layouts that differ from the requested shape.
pub(super) fn packed_struct_layouts(
    projection: &Schema,
    field_id_to_column_idx: &BTreeMap<u32, u32>,
    stored_schema: Option<&Schema>,
    num_columns: usize,
    data_file: &DataFile,
    fragment: Option<&Fragment>,
    path: &Path,
) -> Result<PackedStructLayouts> {
    let mut layouts = HashMap::new();
    if !matches!(
        data_file.file_version()?,
        ConcreteFileVersion::V2_1 | ConcreteFileVersion::V2_2
    ) {
        return Ok(layouts);
    }
    let mut packed_fields = projection
        .fields_pre_order()
        .filter_map(|field| {
            // Historical files with a packing flag but separate child columns have
            // no physical mapping for the parent.
            if field.is_packed_struct() && !field.is_blob() {
                field_id_to_column_idx
                    .get(&(field.id as u32))
                    .map(|&index| (field, index as usize))
            } else {
                None
            }
        })
        .peekable();
    if packed_fields.peek().is_none() {
        return Ok(layouts);
    }
    let stored_fields = stored_schema.map(structural_fields_by_column);
    for (field, index) in packed_fields {
        let corrupt = |detail| {
            Error::corrupt_file(
                path.clone(),
                format!(
                    "packed struct '{}' (field ID {}, physical column {index}): {detail}",
                    field.name, field.id
                ),
            )
        };
        let stored = match &stored_fields {
            Some(fields) if fields.len() != num_columns => {
                // Historical packing flags can make footer-derived slots
                // unreliable. Preserve the manifest ID lookup for those files.
                stored_schema.and_then(|schema| schema.field_by_id(field.id))
            }
            fields => fields
                .as_ref()
                .and_then(|fields| fields.get(index).copied()),
        }
        .ok_or_else(|| corrupt("stored parent is missing".into()))?;
        let mapped_ids = packed_struct::mapped_child_ids(fragment, data_file, field.id)?;
        let (children, _) = packed_struct::resolve_children(field, stored, mapped_ids.as_deref())
            .map_err(corrupt)?;
        if children.as_ref() != field.children.as_slice() {
            layouts.insert(field.id, children.into_owned());
        }
    }
    Ok(layouts)
}

pub(super) fn read_projection(
    version: ConcreteFileVersion,
    schema: &Schema,
    field_id_to_column_idx: &BTreeMap<u32, u32>,
    legacy_blobs: &HashSet<i32>,
    packed_layouts: &PackedStructLayouts,
) -> Result<ReaderProjection> {
    fn restore(fields: &mut [LanceField], packed_layouts: &PackedStructLayouts) {
        for field in fields {
            if let Some(layout) = packed_layouts.get(&field.id) {
                field.children.clone_from(layout);
            } else {
                restore(&mut field.children, packed_layouts);
            }
        }
    }

    let mut schema = legacy_blob_read_schema(schema, legacy_blobs);
    if !packed_layouts.is_empty() {
        restore(&mut schema.to_mut().fields, packed_layouts);
    }
    file_versions::reader_projection_from_field_ids(
        version,
        schema.as_ref(),
        field_id_to_column_idx,
    )
}

/// Restore dataset fields before batches from different file layouts are combined.
/// Legacy blob payloads become inline extents in the same file.
fn normalize_batch(
    batch: RecordBatch,
    schema: &Schema,
    decoded_schema: &Schema,
    legacy_blobs: &HashSet<i32>,
) -> Result<RecordBatch> {
    fn adapt(
        array: &ArrayRef,
        field: &LanceField,
        decoded_field: &LanceField,
        legacy_blobs: &HashSet<i32>,
    ) -> Result<ArrayRef> {
        if field.is_blob_v2() {
            if !legacy_blobs.contains(&field.id) {
                return Ok(array.clone());
            }
            let descriptors = array.as_struct();
            let positions = descriptors.column(0).as_primitive::<UInt64Type>();
            let sizes = descriptors.column(1).as_primitive::<UInt64Type>();
            let valid = (0..array.len())
                .map(|i| {
                    descriptors.is_valid(i)
                        && positions.is_valid(i)
                        && sizes.is_valid(i)
                        && !(sizes.value(i) == 0 && positions.value(i) != 0)
                })
                .collect::<Vec<_>>();
            return Ok(Arc::new(StructArray::try_new(
                BLOB_V2_DESC_FIELDS.clone(),
                vec![
                    Arc::new(arrow_array::UInt8Array::from(vec![
                        BlobKind::Inline as u8;
                        array.len()
                    ])),
                    Arc::new(arrow_array::UInt64Array::new(
                        positions.values().clone(),
                        None,
                    )),
                    Arc::new(arrow_array::UInt64Array::new(sizes.values().clone(), None)),
                    Arc::new(arrow_array::UInt32Array::from(vec![0; array.len()])),
                    Arc::new(arrow_array::StringArray::from(vec![""; array.len()])),
                ],
                Some(arrow_buffer::NullBuffer::from(valid)),
            )?));
        }
        if field == decoded_field {
            return Ok(array.clone());
        }
        match field.data_type() {
            DataType::Struct(fields) => {
                let values = array.as_struct();
                if fields.is_empty() {
                    return Ok(Arc::new(StructArray::new_empty_fields(
                        values.len(),
                        values.nulls().cloned(),
                    )));
                }
                let decoded_by_id: HashMap<_, _> = decoded_field
                    .children
                    .iter()
                    .enumerate()
                    .map(|(index, field)| (field.id, (index, field)))
                    .collect();
                let columns = field
                    .children
                    .iter()
                    .map(|child| {
                        let &(index, decoded_child) =
                            decoded_by_id.get(&child.id).ok_or_else(|| {
                                Error::internal(format!(
                                    "decoded struct '{}' is missing child field ID {}",
                                    field.name, child.id
                                ))
                            })?;
                        adapt(values.column(index), child, decoded_child, legacy_blobs)
                    })
                    .collect::<Result<Vec<_>>>()?;
                Ok(Arc::new(StructArray::try_new(
                    fields,
                    columns,
                    values.nulls().cloned(),
                )?))
            }
            DataType::List(_) => adapt_list::<i32>(array, field, decoded_field, legacy_blobs),
            DataType::LargeList(_) => adapt_list::<i64>(array, field, decoded_field, legacy_blobs),
            DataType::FixedSizeList(item, size) if !field.children.is_empty() => {
                let list = array.as_fixed_size_list();
                let values = adapt(
                    list.values(),
                    &field.children[0],
                    &decoded_field.children[0],
                    legacy_blobs,
                )?;
                Ok(Arc::new(FixedSizeListArray::try_new_with_length(
                    item,
                    size,
                    values,
                    list.nulls().cloned(),
                    list.len(),
                )?))
            }
            DataType::Map(entries, sorted) => {
                let map = array.as_map();
                let entries_array = Arc::new(map.entries().clone()) as ArrayRef;
                let values = adapt(
                    &entries_array,
                    &field.children[0],
                    &decoded_field.children[0],
                    legacy_blobs,
                )?;
                Ok(Arc::new(MapArray::try_new(
                    entries,
                    map.offsets().clone(),
                    values.as_struct().clone(),
                    map.nulls().cloned(),
                    sorted,
                )?))
            }
            data_type @ DataType::Timestamp(..) if array.data_type() != &data_type => {
                // The validated timestamp has the same unit and epoch. Only
                // its Arrow time zone annotation changes.
                Ok(make_array(
                    array
                        .to_data()
                        .into_builder()
                        .data_type(data_type)
                        .build()?,
                ))
            }
            _ => Ok(array.clone()),
        }
    }
    fn adapt_list<O: OffsetSizeTrait>(
        array: &ArrayRef,
        field: &LanceField,
        decoded_field: &LanceField,
        legacy_blobs: &HashSet<i32>,
    ) -> Result<ArrayRef> {
        let list = array.as_list::<O>();
        let child = &field.children[0];
        Ok(Arc::new(GenericListArray::<O>::try_new(
            Arc::new(ArrowField::from(child)),
            list.offsets().clone(),
            adapt(
                list.values(),
                child,
                &decoded_field.children[0],
                legacy_blobs,
            )?,
            list.nulls().cloned(),
        )?))
    }
    let columns = batch
        .columns()
        .iter()
        .zip(schema.fields.iter().zip(&decoded_schema.fields))
        .map(|(array, (field, decoded_field))| adapt(array, field, decoded_field, legacy_blobs))
        .collect::<Result<Vec<_>>>()?;
    Ok(RecordBatch::try_new(
        Arc::new(ArrowSchema::from(schema)),
        columns,
    )?)
}

/// Find the projected blob fields whose column a 2.2 data file stores in the
/// legacy layout.
///
/// The single-fragment writers skip the Blob v2 promotion, so a 2.2 file can keep
/// a legacy blob column after the table has promoted it. Only the legacy encoder
/// writes blob page layouts, and the decoder dispatches on the same signal.
pub(super) fn legacy_blob_fields<'a>(
    projection: &Schema,
    field_id_to_column_idx: &BTreeMap<u32, u32>,
    column_at_physical_index: impl Fn(u32) -> Option<&'a ColumnInfo>,
) -> HashSet<i32> {
    projection
        .fields_pre_order()
        .filter(|field| {
            field.is_blob_v2()
                && field_id_to_column_idx
                    .get(&(field.id as u32))
                    .and_then(|&column_index| column_at_physical_index(column_index))
                    .is_some_and(|column| {
                        column.page_infos.iter().any(|page| {
                            matches!(
                                &page.encoding,
                                PageEncoding::Structural(layout)
                                    if matches!(layout.layout, Some(Layout::BlobLayout(_)))
                            )
                        })
                    })
        })
        .map(|field| field.id)
        .collect()
}

#[derive(Debug)]
pub(super) struct FileLayouts {
    pub(super) legacy_blobs: Arc<HashSet<i32>>,
    pub(super) packed_structs: PackedStructLayouts,
}

#[derive(Debug, Clone)]
pub(super) struct Reader {
    reader: Arc<ProjectedFileReader>,
    projection: Arc<Schema>,
    field_id_to_column_idx: Arc<BTreeMap<u32, u32>>,
    /// Manifest `(field_id, column_index)` slots for byte attribution.
    ///
    /// `None` on an ordinary projected open. Repeated tombstones share a field
    /// id, so the read map cannot reconstruct those column boundaries, and
    /// only storage statistics need them.
    stats_field_slots: Option<Arc<[(i32, i32)]>>,
    layouts: Arc<FileLayouts>,
    default_priority: u32,
    file_scheduler: FileScheduler,
    decoded_widths: Option<Arc<FileWidths>>,
    observe_units: bool,
}

impl Reader {
    pub(super) fn new(
        reader: Arc<ProjectedFileReader>,
        projection: Arc<Schema>,
        mut field_id_to_column_idx: Arc<BTreeMap<u32, u32>>,
        stats_field_slots: Option<Arc<[(i32, i32)]>>,
        layouts: FileLayouts,
        default_priority: u32,
        file_scheduler: FileScheduler,
    ) -> Self {
        if reader.version() == ConcreteFileVersion::V2_0 {
            // A child rewrite can tombstone its ancestor IDs in the manifest,
            // but V2.0 still needs those physical headers to read other children.
            // Recover only structural headers, leaving superseded values excluded.
            let missing_headers = projection
                .fields_pre_order()
                .filter(|field| {
                    field.logical_type.is_struct()
                        && !field.is_packed_struct()
                        && !field.is_blob()
                        && !field_id_to_column_idx.contains_key(&(field.id as u32))
                })
                .map(|field| field.id)
                .collect::<HashSet<_>>();
            if !missing_headers.is_empty() {
                let (field_ids, column_indices) =
                    file_versions::data_file_columns(reader.version(), reader.schema());
                Arc::make_mut(&mut field_id_to_column_idx).extend(
                    field_ids
                        .into_iter()
                        .zip(column_indices)
                        .filter(|(field_id, _)| missing_headers.contains(field_id))
                        .map(|(field_id, column_index)| (field_id as u32, column_index as u32)),
                );
            }
        }
        Self {
            reader,
            projection,
            field_id_to_column_idx,
            stats_field_slots,
            layouts: Arc::new(layouts),
            default_priority,
            file_scheduler,
            decoded_widths: None,
            observe_units: false,
        }
    }

    pub(super) fn enable_decoded_widths(&mut self, cache: LanceCache) {
        self.decoded_widths =
            FileWidths::new(cache, self.reader.num_rows(), &self.projection).map(Arc::new);
    }

    async fn read_tasks(
        &self,
        reader: &ProjectedFileReader,
        params: ReadBatchParams,
        batch_size: u32,
        output_schema: Arc<Schema>,
    ) -> Result<ReadBatchTaskStream> {
        let projection = read_projection(
            reader.version(),
            &output_schema,
            self.field_id_to_column_idx.as_ref(),
            &self.layouts.legacy_blobs,
            &self.layouts.packed_structs,
        )?;
        let decoded_schema = projection.schema.clone();
        let legacy_blobs = self.layouts.legacy_blobs.clone();
        let needs_normalization = (!self.layouts.packed_structs.is_empty()
            || !legacy_blobs.is_empty())
            && decoded_schema.as_ref() != output_schema.as_ref();
        let mut observation = self.decoded_widths.as_ref().and_then(|widths| {
            if needs_normalization || !Arc::ptr_eq(&output_schema, &self.projection) {
                return None;
            }
            let range = widths.contiguous_range(&params, self.observe_units)?;
            Some((widths.clone(), range.start))
        });
        Ok(reader
            .read_tasks(
                params,
                batch_size,
                Some(projection),
                FilterExpression::no_filter(),
            )
            .await?
            .map(move |task| {
                let output_schema = output_schema.clone();
                let decoded_schema = decoded_schema.clone();
                let legacy_blobs = legacy_blobs.clone();
                let measured_batch = observation.as_mut().map(|(widths, next_row)| {
                    let start = *next_row;
                    *next_row += u64::from(task.num_rows);
                    (widths.clone(), start..*next_row)
                });
                ReadBatchTask {
                    task: async move {
                        let batch = task.task.await?;
                        if let Some((widths, range)) = measured_batch {
                            widths.observe(range, &batch).await;
                        }
                        if needs_normalization {
                            normalize_batch(batch, &output_schema, &decoded_schema, &legacy_blobs)
                        } else {
                            Ok(batch)
                        }
                    }
                    .boxed(),
                    num_rows: task.num_rows,
                }
            })
            .boxed())
    }
}

/// Column boundaries for byte attribution.
///
/// `slots` is `data_file.fields` zipped with `column_indices`. Every
/// non-negative column index is a boundary, including each repeated tombstone
/// (`-2`). Keying the read map by field id would keep only the last tombstone
/// and treat the earlier column as a continuation of the previous field.
///
/// `field_id_to_column_idx` may also name a v2.0 structural header whose slot
/// was tombstoned. That header is still the field's bytes, so it replaces the
/// tombstone on its column. A replaced value column is not put back, and its
/// tombstone stays a boundary.
fn column_byte_owners(
    slots: &[(i32, i32)],
    field_id_to_column_idx: &BTreeMap<u32, u32>,
) -> BTreeMap<u32, u32> {
    let mut owners = BTreeMap::new();
    let mut slotted_field_ids = HashSet::new();
    for &(field_id, column_index) in slots {
        if column_index < 0 {
            continue;
        }
        owners.insert(column_index as u32, field_id as u32);
        slotted_field_ids.insert(field_id as u32);
    }
    for (&field_id, &column_idx) in field_id_to_column_idx {
        if !slotted_field_ids.contains(&field_id) {
            owners.insert(column_idx, field_id);
        }
    }
    owners
}

/// Bytes of a column with no boundary extend the field that owns the previous
/// column. Columns before the first boundary stay on field 0, matching the
/// historical default.
fn attribute_column_bytes(owners: &BTreeMap<u32, u32>, column_sizes: &[u64]) -> Vec<(u32, u64)> {
    let mut stats = Vec::with_capacity(column_sizes.len());
    let mut current_field_id = 0;
    for (column_idx, size_bytes) in column_sizes.iter().copied().enumerate() {
        if let Some(field_id) = owners.get(&(column_idx as u32)) {
            current_field_id = *field_id;
        }
        stats.push((current_field_id, size_bytes));
    }
    stats
}

impl GenericFileReader for Reader {
    fn read_range_tasks(
        &self,
        range: Range<u64>,
        batch_size: u32,
        projection: Arc<Schema>,
    ) -> BoxFuture<'_, Result<ReadBatchTaskStream>> {
        self.read_tasks(
            &self.reader,
            ReadBatchParams::Range(range.start as usize..range.end as usize),
            batch_size,
            projection,
        )
        .boxed()
    }

    fn read_ranges_tasks(
        &self,
        ranges: Arc<[Range<u64>]>,
        batch_size: u32,
        projection: Arc<Schema>,
    ) -> BoxFuture<'_, Result<ReadBatchTaskStream>> {
        self.read_tasks(
            &self.reader,
            ReadBatchParams::Ranges(ranges),
            batch_size,
            projection,
        )
        .boxed()
    }

    fn read_all_tasks(
        &self,
        batch_size: u32,
        projection: Arc<Schema>,
    ) -> BoxFuture<'_, Result<ReadBatchTaskStream>> {
        self.read_tasks(
            &self.reader,
            ReadBatchParams::RangeFull,
            batch_size,
            projection,
        )
        .boxed()
    }

    fn take_all_tasks(
        &self,
        indices: &[u32],
        batch_size: u32,
        projection: Arc<Schema>,
        take_priority: Option<u32>,
    ) -> BoxFuture<'_, Result<ReadBatchTaskStream>> {
        let indices = UInt32Array::from(indices.to_vec());
        async move {
            let reader = if let Some(take_priority) = take_priority {
                let op_priority = ((take_priority as u64) << 32) | self.default_priority as u64;
                let scheduler = self.file_scheduler.with_priority(op_priority);
                Arc::new(
                    self.reader
                        .with_scheduler(Arc::new(LanceEncodingsIo::new(scheduler))),
                )
            } else {
                self.reader.clone()
            };
            self.read_tasks(
                &reader,
                ReadBatchParams::Indices(indices),
                batch_size,
                projection,
            )
            .await
        }
        .boxed()
    }

    fn storage_stats(&self) -> Result<Vec<(u32, u64)>> {
        let file_statistics = self.reader.file_statistics().ok_or_else(|| {
            Error::internal("storage_stats requires full file metadata".to_string())
        })?;
        // The owner map is built here and not stored on the reader, so cloning
        // a reader does not copy it. Ordinary projected opens never allocate
        // the slots this uses.
        let slots = self.stats_field_slots.as_deref().ok_or_else(|| {
            Error::internal("storage_stats requires full file metadata".to_string())
        })?;
        let owners = column_byte_owners(slots, self.field_id_to_column_idx.as_ref());
        let column_sizes = file_statistics
            .columns
            .iter()
            .map(|col| col.size_bytes)
            .collect::<Vec<_>>();
        Ok(attribute_column_bytes(&owners, &column_sizes))
    }

    fn projection(&self) -> &Arc<Schema> {
        &self.projection
    }

    /// Return the number of rows in the file
    fn len(&self) -> u32 {
        self.reader.num_rows() as u32
    }

    fn clone_box(&self) -> Box<dyn GenericFileReader> {
        Box::new(self.clone())
    }

    fn estimate_read(
        &self,
        ranges: Arc<[Range<u64>]>,
        projection: Arc<Schema>,
    ) -> BoxFuture<'_, Result<ReadEstimate>> {
        self.estimate_read_for_budget(ranges, projection)
            .map_ok(ReadEstimates::initial)
            .boxed()
    }

    fn estimate_read_for_budget(
        &self,
        ranges: Arc<[Range<u64>]>,
        projection: Arc<Schema>,
    ) -> BoxFuture<'_, Result<ReadEstimates>> {
        self.estimate_read_with_decoded_widths(ranges, projection, None)
    }

    fn estimate_read_with_decoded_widths<'a>(
        &'a self,
        ranges: Arc<[Range<u64>]>,
        projection: Arc<Schema>,
        widths: Option<&'a DecodedColumnWidths>,
    ) -> BoxFuture<'a, Result<ReadEstimates>> {
        async move {
            let projection = read_projection(
                self.reader.version(),
                &projection,
                self.field_id_to_column_idx.as_ref(),
                &self.layouts.legacy_blobs,
                &self.layouts.packed_structs,
            )?;
            let physical_schema = &projection.schema;
            let mut widths = widths.map_or_else(BTreeMap::new, |hints| {
                hints.for_projection(physical_schema.as_ref())
            });
            // A matching file mean supersedes the caller's initial estimate.
            if let Some(observed) = &self.decoded_widths {
                widths.extend(observed.load(physical_schema.as_ref()).await);
            }
            self.reader
                .estimate_read_with_decoded_widths(&ranges, projection, &widths)
                .await
        }
        .boxed()
    }

    fn observe_widths_across_units(&mut self) {
        self.observe_units = true;
    }

    fn with_io_stats(&self, stats: Arc<dyn IoStatsRecorder>) -> Box<dyn GenericFileReader> {
        Box::new(Self {
            reader: Arc::new(self.reader.with_io_stats(stats.clone())),
            // Takes with an explicit priority use this scheduler to build their I/O handle.
            file_scheduler: self.file_scheduler.with_io_stats(stats),
            ..self.clone()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rstest::rstest;

    const TOMBSTONE: u32 = -2i32 as u32;

    #[rstest]
    #[case::missing_child(0, [1, 3], DataType::Int32, "child field ID 2 is missing")]
    #[case::duplicate_child(0, [2, 2], DataType::Int32, "duplicate stored child field ID 2")]
    #[case::incompatible_type(0, [1, 2], DataType::Int64, "child field ID 2 has stored type Int64")]
    #[case::wrong_parent(4, [1, 2], DataType::Int32, "replacement footer does not match")]
    fn test_packed_struct_layout_validation(
        #[case] stored_parent_id: i32,
        #[case] stored_child_ids: [i32; 2],
        #[case] stored_type: DataType,
        #[case] expected_message: &str,
    ) {
        let field = ArrowField::new(
            "s",
            DataType::Struct(
                vec![
                    ArrowField::new("a", DataType::Int32, true),
                    ArrowField::new("b", stored_type, true),
                ]
                .into(),
            ),
            true,
        )
        .with_metadata(HashMap::from([("packed".to_string(), "true".to_string())]));
        let mut stored = Schema::try_from(&ArrowSchema::new(vec![field])).unwrap();
        let mut requested = stored.clone();
        requested.fields[0].id = 0;
        requested.fields[0].children.remove(0);
        requested.fields[0].children[0].id = 2;
        requested.fields[0].children[0].logical_type =
            stored.fields[0].children[0].logical_type.clone();
        stored.fields[0].id = stored_parent_id;
        for (child, id) in stored.fields[0].children.iter_mut().zip(stored_child_ids) {
            child.id = id;
        }

        let path = Path::from("data/packed.lance");
        let error = packed_struct_layouts(
            &requested,
            &BTreeMap::from([(0, 0)]),
            Some(&stored),
            1,
            &DataFile::new(
                "packed.lance",
                vec![0],
                vec![0],
                ConcreteFileVersion::V2_2,
                None,
                None,
            ),
            None,
            &path,
        )
        .unwrap_err();
        assert!(matches!(error, Error::CorruptFile { .. }), "{error}");
        let message = error.to_string();
        assert!(message.contains(path.as_ref()), "{message}");
        assert!(
            message.contains("packed struct 's' (field ID 0, physical column 0)"),
            "{message}"
        );
        assert!(message.contains(expected_message), "{message}");
    }

    #[test]
    fn test_normalize_packed_struct_preserves_empty_struct_validity() {
        let child = Arc::new(ArrowField::new("old", DataType::UInt32, false));
        let packed = StructArray::from(vec![(
            child,
            Arc::new(UInt32Array::from(vec![11, 22])) as ArrayRef,
        )]);
        let empty = Arc::new(StructArray::new_empty_fields(
            2,
            Some(vec![true, false].into()),
        )) as ArrayRef;
        let packed_field = ArrowField::new("s", packed.data_type().clone(), false)
            .with_metadata(HashMap::from([("packed".into(), "true".into())]));
        let batch = RecordBatch::try_new(
            Arc::new(ArrowSchema::new(vec![
                packed_field,
                ArrowField::new("empty", empty.data_type().clone(), true),
            ])),
            vec![Arc::new(packed), empty.clone()],
        )
        .unwrap();

        let decoded = Schema::try_from(batch.schema_ref().as_ref()).unwrap();
        let mut output = decoded.clone();
        output.fields[0].children[0].name = "renamed".into();
        let normalized = normalize_batch(batch, &output, &decoded, &HashSet::new()).unwrap();
        assert_eq!(normalized["s"].as_struct().column_names(), ["renamed"]);
        assert!(Arc::ptr_eq(normalized.column(1), &empty));
        assert_eq!(normalized["empty"].len(), 2);
        assert!(normalized["empty"].is_valid(0));
        assert!(normalized["empty"].is_null(1));
    }

    #[test]
    fn repeated_tombstone_slots_do_not_extend_the_previous_field() {
        // Aligned replacement of two columns leaves field ids [0, -2, -2].
        // A field-id map keeps only the last -2, so sizes [10, 20, 30] would
        // bill field 0 for 30 bytes. Each tombstone is its own column.
        let slots = [(0, 0), (-2, 1), (-2, 2)];
        let owners = column_byte_owners(&slots, &BTreeMap::from([(0, 0), (TOMBSTONE, 2)]));
        assert_eq!(
            attribute_column_bytes(&owners, &[10, 20, 30]),
            vec![(0, 10), (TOMBSTONE, 20), (TOMBSTONE, 30)]
        );
    }

    #[test]
    fn column_without_a_slot_extends_the_previous_field() {
        // A list can occupy two columns while only the first has a field slot.
        // Children stored with column index -1 are not boundaries.
        let slots = [(0, 0), (1, -1), (2, -1), (3, 1), (4, 3)];
        let owners = column_byte_owners(&slots, &BTreeMap::from([(0, 0), (3, 1), (4, 3)]));
        assert_eq!(
            attribute_column_bytes(&owners, &[10, 20, 30, 40]),
            vec![(0, 10), (3, 20), (3, 30), (4, 40)]
        );
    }

    #[test]
    fn recovered_structural_header_keeps_its_column() {
        // V2.0 puts a tombstoned struct header back on its column. The other
        // tombstone is a replaced value column and must not join field 0.
        let slots = [(0, 0), (-2, 1), (-2, 2)];
        let owners = column_byte_owners(&slots, &BTreeMap::from([(0, 0), (7, 1), (TOMBSTONE, 2)]));
        assert_eq!(
            attribute_column_bytes(&owners, &[10, 20, 30]),
            vec![(0, 10), (7, 20), (TOMBSTONE, 30)]
        );
    }
}
