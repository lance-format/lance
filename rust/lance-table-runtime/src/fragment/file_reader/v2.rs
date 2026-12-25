// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::borrow::Cow;
use std::collections::{BTreeMap, HashSet};
use std::ops::Range;
use std::sync::Arc;

use arrow_array::types::UInt64Type;
use arrow_array::{
    Array, ArrayRef, GenericListArray, OffsetSizeTrait, RecordBatch, StructArray, UInt32Array,
    cast::AsArray,
};
use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
use futures::future::BoxFuture;
use futures::{FutureExt, StreamExt, TryFutureExt};
use lance_core::cache::LanceCache;
use lance_core::datatypes::{
    BLOB_DESC_LANCE_FIELD, BLOB_V2_DESC_FIELDS, BlobKind, Field as LanceField, FieldId, Schema,
};
use lance_core::utils::io_stats::IoStatsRecorder;
use lance_core::{Error, Result};
use lance_encoding::decoder::{ColumnInfo, FilterExpression, PageEncoding};
use lance_encoding::format::metadata::page_layout::Layout;
use lance_file::reader::{ProjectedFileReader, ReadEstimate, ReadEstimates};
use lance_file::version::ConcreteFileVersion;
use lance_file::{LanceEncodingsIo, versions as file_versions};
use lance_io::ReadBatchParams;
use lance_io::read_budget::ReadMemoryBudget;
use lance_io::scheduler::FileScheduler;
use lance_table::utils::stream::{ReadBatchTask, ReadBatchTaskStream};

use super::GenericFileReader;
use super::decoded_width::FileWidths;
use crate::read_budget::DecodedColumnWidths;

/// Request the legacy descriptor layout for the blobs a file stores that way.
/// Adaptation belongs at the dataset boundary so the released file readers
/// retain their original behavior.
pub(super) fn legacy_blob_read_schema<'a>(
    schema: &'a Schema,
    legacy_blobs: &HashSet<FieldId>,
) -> Cow<'a, Schema> {
    fn adapt(field: &mut LanceField, legacy_blobs: &HashSet<FieldId>) {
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

/// A legacy payload is an Inline Blob v2 extent in the same data file. Normalize
/// before batches from different file versions are concatenated or materialized.
fn normalize_legacy_blob_batch(
    batch: RecordBatch,
    schema: &Schema,
    legacy_blobs: &HashSet<FieldId>,
) -> Result<RecordBatch> {
    fn adapt(
        array: &ArrayRef,
        field: &LanceField,
        legacy_blobs: &HashSet<FieldId>,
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
        match field.data_type() {
            DataType::Struct(_) => {
                let values = array.as_struct();
                let columns = values
                    .columns()
                    .iter()
                    .zip(&field.children)
                    .map(|(array, field)| adapt(array, field, legacy_blobs))
                    .collect::<Result<Vec<_>>>()?;
                let fields = field
                    .children
                    .iter()
                    .map(ArrowField::from)
                    .collect::<Vec<_>>();
                Ok(Arc::new(StructArray::try_new(
                    fields.into(),
                    columns,
                    values.nulls().cloned(),
                )?))
            }
            DataType::List(_) => adapt_list::<i32>(array, field, legacy_blobs),
            DataType::LargeList(_) => adapt_list::<i64>(array, field, legacy_blobs),
            _ => Ok(array.clone()),
        }
    }
    fn adapt_list<O: OffsetSizeTrait>(
        array: &ArrayRef,
        field: &LanceField,
        legacy_blobs: &HashSet<FieldId>,
    ) -> Result<ArrayRef> {
        let list = array.as_list::<O>();
        let child = &field.children[0];
        Ok(Arc::new(GenericListArray::<O>::try_new(
            Arc::new(ArrowField::from(child)),
            list.offsets().clone(),
            adapt(list.values(), child, legacy_blobs)?,
            list.nulls().cloned(),
        )?))
    }
    let columns = batch
        .columns()
        .iter()
        .zip(&schema.fields)
        .map(|(array, field)| adapt(array, field, legacy_blobs))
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
    field_id_to_column_idx: &BTreeMap<FieldId, u32>,
    column_at_physical_index: impl Fn(u32) -> Option<&'a ColumnInfo>,
) -> HashSet<FieldId> {
    projection
        .fields_pre_order()
        .filter(|field| {
            field.is_blob_v2()
                && field_id_to_column_idx
                    .get(&field.id)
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

#[derive(Debug, Clone)]
pub(super) struct Reader {
    reader: Arc<ProjectedFileReader>,
    projection: Arc<Schema>,
    field_id_to_column_idx: Arc<BTreeMap<FieldId, u32>>,
    /// Manifest `(field_id, column_index)` slots for byte attribution.
    ///
    /// `None` on an ordinary projected open. Repeated tombstones share a field
    /// id, so the read map cannot reconstruct those column boundaries, and
    /// only storage statistics need them.
    stats_field_slots: Option<Arc<[(i32, i32)]>>,
    /// The blob fields this file stores in the legacy layout.
    legacy_blobs: Arc<HashSet<FieldId>>,
    default_priority: u32,
    file_scheduler: FileScheduler,
    decoded_widths: Option<Arc<FileWidths>>,
    observe_units: bool,
    budget: Option<Arc<ReadMemoryBudget>>,
}

impl Reader {
    pub(super) fn new(
        reader: Arc<ProjectedFileReader>,
        projection: Arc<Schema>,
        mut field_id_to_column_idx: Arc<BTreeMap<FieldId, u32>>,
        stats_field_slots: Option<Arc<[(i32, i32)]>>,
        legacy_blobs: Arc<HashSet<FieldId>>,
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
                    let logical_type = &field.logical_type;
                    (logical_type.is_struct()
                        || logical_type.is_list()
                        || logical_type.is_large_list())
                        && !field.is_packed_struct()
                        && !field.is_blob()
                        && !field_id_to_column_idx.contains_key(&field.id)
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
                        .map(|(field_id, column_index)| (field_id, column_index as u32)),
                );
            }
        }
        Self {
            reader,
            projection,
            field_id_to_column_idx,
            stats_field_slots,
            legacy_blobs,
            default_priority,
            file_scheduler,
            decoded_widths: None,
            observe_units: false,
            budget: None,
        }
    }

    pub(super) fn enable_budgeted_reads(
        &mut self,
        cache: LanceCache,
        budget: Arc<ReadMemoryBudget>,
    ) {
        self.budget = Some(budget);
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
        let physical_schema = legacy_blob_read_schema(&output_schema, &self.legacy_blobs);
        let has_legacy_blobs = matches!(&physical_schema, Cow::Owned(_));
        let projection = file_versions::reader_projection_from_field_ids(
            reader.version(),
            physical_schema.as_ref(),
            self.field_id_to_column_idx.as_ref(),
        )?;
        let legacy_blobs = self.legacy_blobs.clone();
        let mut observation = self.decoded_widths.as_ref().and_then(|widths| {
            if has_legacy_blobs || !Arc::ptr_eq(&output_schema, &self.projection) {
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
                        if has_legacy_blobs {
                            normalize_legacy_blob_batch(batch, &output_schema, &legacy_blobs)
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
    field_id_to_column_idx: &BTreeMap<FieldId, u32>,
) -> BTreeMap<u32, FieldId> {
    let mut owners = BTreeMap::new();
    let mut slotted_field_ids = HashSet::new();
    for &(field_id, column_index) in slots {
        if column_index < 0 {
            continue;
        }
        owners.insert(column_index as u32, FieldId::from(field_id));
        slotted_field_ids.insert(FieldId::from(field_id));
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
fn attribute_column_bytes(
    owners: &BTreeMap<u32, FieldId>,
    column_sizes: &[u64],
) -> Vec<(FieldId, u64)> {
    let mut stats = Vec::with_capacity(column_sizes.len());
    let mut current_field_id = FieldId::from(0);
    for (column_idx, size_bytes) in column_sizes.iter().copied().enumerate() {
        if let Some(field_id) = owners.get(&(column_idx as u32)) {
            current_field_id = *field_id;
        }
        stats.push((current_field_id, size_bytes));
    }
    stats
}

impl GenericFileReader for Reader {
    fn is_legacy_blob(&self, field_id: FieldId) -> bool {
        self.legacy_blobs.contains(&field_id)
    }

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

    fn storage_stats(&self) -> Result<Vec<(FieldId, u64)>> {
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

    fn footer_rows(&self) -> u64 {
        self.reader.num_rows()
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
            let physical_schema = legacy_blob_read_schema(&projection, &self.legacy_blobs);
            let projection = file_versions::reader_projection_from_field_ids(
                self.reader.version(),
                physical_schema.as_ref(),
                self.field_id_to_column_idx.as_ref(),
            )?;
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
        if let Some(budget) = self.budget.take() {
            Arc::make_mut(&mut self.reader)
                .enable_unit_pages(budget, self.file_scheduler.max_iop_size());
        }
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

    #[rstest::rstest]
    #[case::zero(0)]
    #[case::maximum(i32::MAX)]
    #[case::row_id(-3)]
    #[case::unknown_reserved(-6)]
    fn repeated_tombstone_slots_do_not_extend_the_previous_field(#[case] field_id: i32) {
        // Aligned replacement of two columns leaves two tombstoned slots.
        // A field-id map keeps only the last -2, so sizes [10, 20, 30] would
        // bill the first field for 30 bytes. Each tombstone is its own column.
        let slots = [(field_id, 0), (-2, 1), (-2, 2)];
        let owners = column_byte_owners(
            &slots,
            &BTreeMap::from([(FieldId::from(field_id), 0), (FieldId::TOMBSTONE, 2)]),
        );
        assert_eq!(
            attribute_column_bytes(&owners, &[10, 20, 30]),
            vec![
                (FieldId::from(field_id), 10),
                (FieldId::TOMBSTONE, 20),
                (FieldId::TOMBSTONE, 30),
            ]
        );
    }

    #[test]
    fn column_without_a_slot_extends_the_previous_field() {
        // A list can occupy two columns while only the first has a field slot.
        // Children stored with column index -1 are not boundaries.
        let slots = [(0, 0), (1, -1), (2, -1), (3, 1), (4, 3)];
        let owners = column_byte_owners(
            &slots,
            &BTreeMap::from([
                (FieldId::from(0), 0),
                (FieldId::from(3), 1),
                (FieldId::from(4), 3),
            ]),
        );
        assert_eq!(
            attribute_column_bytes(&owners, &[10, 20, 30, 40]),
            vec![
                (FieldId::from(0), 10),
                (FieldId::from(3), 20),
                (FieldId::from(3), 30),
                (FieldId::from(4), 40),
            ]
        );
    }

    #[test]
    fn recovered_structural_header_keeps_its_column() {
        // V2.0 puts a tombstoned struct header back on its column. The other
        // tombstone is a replaced value column and must not join field 0.
        let slots = [(0, 0), (-2, 1), (-2, 2)];
        let owners = column_byte_owners(
            &slots,
            &BTreeMap::from([
                (FieldId::from(0), 0),
                (FieldId::from(7), 1),
                (FieldId::TOMBSTONE, 2),
            ]),
        );
        assert_eq!(
            attribute_column_bytes(&owners, &[10, 20, 30]),
            vec![
                (FieldId::from(0), 10),
                (FieldId::from(7), 20),
                (FieldId::TOMBSTONE, 30),
            ]
        );
    }
}
