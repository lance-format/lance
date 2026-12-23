// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! The write strategy for a partial-schema merge insert in
//! [`MergeInsertWriteMode::Auto`](super::MergeInsertWriteMode::Auto).
//!
//! The source omits some table columns, so the matched rows can be written two
//! ways, and one is chosen for the whole merge:
//!
//! - **Patch** attaches a data file holding only the supplied columns to every
//!   matched fragment. It writes the supplied columns of the whole fragment,
//!   however few rows matched.
//! - **Move** gathers the omitted columns of the matched rows, writes whole rows
//!   into new fragments, and deletes the old rows. It writes only the matched
//!   rows, but every column of them.
//!
//! Each matched fragment is priced both ways from its stored column sizes, and
//! the merge moves only if that is cheaper in total. A tie patches.

use super::exec::{MergeInsertWriteResult, all_preserving_field_ids};
use super::{INDEXED_JOIN_BATCH_ROWS, MergeInsertBudget};
use crate::Dataset;
use crate::dataset::blob::BlobPayloadInventory;
use crate::dataset::scanner::BATCH_SIZE_FALLBACK;
use crate::dataset::write::{
    TargetBaseInfo, WriteParams, cleanup_data_fragments, write_fragments_internal_impl,
};
use crate::io::exec::take::batch::array_size;
use arrow_array::{RecordBatch, UInt64Array};
use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema, SchemaRef};
use datafusion::physical_plan::SendableRecordBatchStream;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use futures::{StreamExt, TryStreamExt, stream};
use lance_arrow::json::convert_lance_json_to_arrow;
use lance_core::datatypes::{Field, OnMissing, OnTypeMismatch, Schema, format_field_path_minimal};
use lance_core::{Error, ROW_ADDR, Result};
use lance_datafusion::chunker::chunk_concat_stream;
use lance_file::version::ConcreteFileVersion;
use lance_select::RowAddrTreeMap;
use lance_table_runtime::write::{DeletionWriteOptions, write_deletions};
use lance_table_runtime::{TakeOptions, TakeProjection, TakeSelection};
use roaring::RoaringTreemap;
use std::collections::{BTreeMap, HashSet};
use std::sync::{Arc, Mutex};

/// How many rows the join matched, per target fragment.
#[derive(Debug, Default)]
pub(super) struct MatchCounts {
    fragments: BTreeMap<u32, usize>,
    /// Rows with no target address, which only a new fragment can hold.
    unmatched: usize,
    /// Average row size of the batch with the widest rows, in bytes.
    row_bytes: usize,
}

impl MatchCounts {
    pub(super) fn observe(&mut self, batch: &RecordBatch) -> Result<()> {
        for addr in row_addrs(batch)?.iter() {
            match addr {
                Some(addr) => *self.fragments.entry((addr >> 32) as u32).or_default() += 1,
                None => self.unmatched += 1,
            }
        }
        if batch.num_rows() > 0 {
            let mut bytes = 0;
            for column in batch.columns() {
                bytes += array_size(column.as_ref())?;
            }
            self.row_bytes = self.row_bytes.max(bytes / batch.num_rows());
        }
        Ok(())
    }
}

fn row_addrs(batch: &RecordBatch) -> Result<&UInt64Array> {
    batch
        .column_by_name(ROW_ADDR)
        .and_then(|column| column.as_any().downcast_ref::<UInt64Array>())
        .ok_or_else(|| {
            Error::internal(format!(
                "Merge insert update batch has no UInt64 {ROW_ADDR} column"
            ))
        })
}

/// The top-level table fields the source supplies, other than the join keys.
fn supplied_fields<'a>(table: &'a Schema, source: &ArrowSchema, on: &[String]) -> Vec<&'a Field> {
    table
        .fields
        .iter()
        .filter(|field| source.column_with_name(&field.name).is_some() && !on.contains(&field.name))
        .collect()
}

/// Whether `source` supplies every nested field of `target`.
///
/// A source that names only some fields of a struct is patched in place, which
/// leaves the other fields stored where they are. Moving the row would have to
/// merge the struct field by field.
fn supplies_whole(target: &DataType, source: &DataType) -> bool {
    match (target, source) {
        (DataType::Struct(target), DataType::Struct(source)) => {
            target.len() == source.len()
                && target.iter().all(|field| {
                    source.find(field.name()).is_some_and(|(_, supplied)| {
                        supplies_whole(field.data_type(), supplied.data_type())
                    })
                })
        }
        (
            DataType::List(target)
            | DataType::LargeList(target)
            | DataType::FixedSizeList(target, _)
            | DataType::Map(target, _),
            DataType::List(source)
            | DataType::LargeList(source)
            | DataType::FixedSizeList(source, _)
            | DataType::Map(source, _),
        ) => supplies_whole(target.data_type(), source.data_type()),
        (DataType::Struct(_), _) | (_, DataType::Struct(_)) => false,
        _ => true,
    }
}

fn collect_field_ids(field: &Field, ids: &mut HashSet<i32>) {
    ids.insert(field.id);
    for child in &field.children {
        collect_field_ids(child, ids);
    }
}

/// Decides whether moving the matched rows writes fewer bytes than patching
/// columns. Returns how many rows a move should gather at once, or `None` to
/// patch.
///
/// For each matched fragment, patching writes the supplied columns of every row
/// in it, and moving writes every column of the matched rows only. Sizes are the
/// stored bytes of the fragment, so the comparison ignores encoding.
///
/// Anything that cannot be priced or moved stays on patch: rows to insert,
/// stable row ids, blob columns, a source that names only part of a struct, a
/// source with no column besides the join keys, and fragments without a
/// physical row count. V1 files record no column sizes, so they price at zero
/// and tie.
pub(super) async fn plan_move(
    dataset: &Dataset,
    source: &ArrowSchema,
    on: &[String],
    counts: &MatchCounts,
) -> Result<Option<usize>> {
    let table = dataset.schema();
    let supplied = supplied_fields(table, source, on);
    let supplies_whole_columns = supplied.iter().all(|field| {
        source.field_with_name(&field.name).is_ok_and(|from| {
            supplies_whole(ArrowField::from(*field).data_type(), from.data_type())
        })
    });
    if counts.unmatched > 0
        || counts.fragments.is_empty()
        || supplied.is_empty()
        || !supplies_whole_columns
        || dataset.manifest.uses_stable_row_ids()
        || table
            .fields_pre_order()
            .any(|field| field.is_blob() || field.is_blob_v2())
    {
        return Ok(None);
    }

    let mut patched_ids = HashSet::new();
    for field in &supplied {
        collect_field_ids(field, &mut patched_ids);
    }
    let patched_ids = &patched_ids;

    let matched: Vec<(u32, usize)> = counts.fragments.iter().map(|(&id, &n)| (id, n)).collect();
    let prices: Vec<Option<FragmentPrice>> = stream::iter(matched)
        .map(|(fragment_id, matched)| price_fragment(dataset, fragment_id, matched, patched_ids))
        .buffer_unordered(dataset.table_state.storage.io_parallelism())
        .try_collect()
        .await?;

    let mut patch_bytes = 0;
    let mut move_bytes = 0;
    let mut omitted_row_bytes = 0;
    for price in prices {
        let Some(price) = price else {
            return Ok(None);
        };
        patch_bytes += price.patch_bytes;
        move_bytes += price.move_bytes;
        omitted_row_bytes = omitted_row_bytes.max(price.omitted_row_bytes);
    }
    Ok((move_bytes < patch_bytes)
        .then(|| gather_rows(omitted_row_bytes + counts.row_bytes as u128)))
}

/// How many rows of `row_bytes` a move gathers at once: a scan batch, or fewer
/// when the rows are so wide that it would exceed the merge's byte limit, but
/// no fewer than the join already puts in a batch.
fn gather_rows(row_bytes: u128) -> usize {
    let limit = MergeInsertBudget::MAX_BATCH_BYTES as u128;
    let rows = limit / row_bytes.max(1);
    rows.clamp(INDEXED_JOIN_BATCH_ROWS as u128, BATCH_SIZE_FALLBACK as u128) as usize
}

/// What the two strategies would write for one fragment.
struct FragmentPrice {
    patch_bytes: u128,
    move_bytes: u128,
    /// Average stored size of the columns a move has to read, per row.
    omitted_row_bytes: u128,
}

/// Prices one fragment, or returns `None` when it has no physical row count to
/// scale by.
async fn price_fragment(
    dataset: &Dataset,
    fragment_id: u32,
    matched: usize,
    patched_ids: &HashSet<i32>,
) -> Result<Option<FragmentPrice>> {
    let fragment = dataset.get_fragment(fragment_id as usize).ok_or_else(|| {
        Error::internal(format!(
            "Merge insert matched fragment {fragment_id}, which is not in the dataset"
        ))
    })?;
    let Some(physical_rows) = fragment.metadata().physical_rows.filter(|rows| *rows > 0) else {
        return Ok(None);
    };
    let stored = fragment.storage_stats().await?;
    let total: u128 = stored.iter().map(|(_, bytes)| *bytes as u128).sum();
    let patch: u128 = stored
        .iter()
        .filter(|(field_id, _)| patched_ids.contains(&(*field_id as i32)))
        .map(|(_, bytes)| *bytes as u128)
        .sum();
    let physical_rows = physical_rows as u128;
    Ok(Some(FragmentPrice {
        patch_bytes: patch,
        move_bytes: total * matched as u128 / physical_rows,
        omitted_row_bytes: (total - patch) / physical_rows,
    }))
}

/// Completes the matched rows with the columns the source omits.
struct RowCompleter {
    dataset: Arc<Dataset>,
    omitted: TakeProjection,
    output: SchemaRef,
    /// Physical addresses of the rows read so far, pushed in ascending order.
    moved: Arc<Mutex<RoaringTreemap>>,
}

impl RowCompleter {
    /// Reads the omitted columns of the rows `batch` updates and joins them to
    /// its supplied columns. `batch` is sorted by `_rowaddr` and may span
    /// fragments, which are read concurrently.
    async fn complete(&self, batch: RecordBatch) -> Result<RecordBatch> {
        let addrs = row_addrs(&batch)?.values();
        {
            let mut moved = self.moved.lock().unwrap();
            for &addr in addrs {
                // Rows arrive in ascending address order, so a repeat means two
                // source rows matched the same target row.
                if moved.try_push(addr).is_err() {
                    return Err(Error::invalid_input(
                        "Ambiguous merge insert: a target row matched multiple source rows",
                    ));
                }
            }
        }

        let gathered = self
            .dataset
            .table_view()
            .take_with_options_with_io_stats(
                TakeSelection::RowAddresses(addrs),
                &self.omitted,
                TakeOptions::default(),
                None,
            )
            .await?;
        let gathered = convert_lance_json_to_arrow(&gathered).map_err(Error::from)?;

        let columns = self
            .output
            .fields()
            .iter()
            .map(|field| {
                batch
                    .column_by_name(field.name())
                    .or_else(|| gathered.column_by_name(field.name()))
                    .cloned()
                    .ok_or_else(|| {
                        Error::internal(format!(
                            "Column {} is neither supplied nor read back",
                            field.name()
                        ))
                    })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(RecordBatch::try_new(self.output.clone(), columns)?)
    }
}

/// Writes the matched rows as whole rows into new fragments and deletes them
/// from the fragments they came from.
///
/// `rows` yields the source rows in address order. They are completed
/// `gather_rows` at a time and written through a single stream, so no more than
/// one gathered batch is held at once, however many rows match. A batch covers
/// as many fragments as its rows come from, so the number of reads that wait
/// for each other grows with the matched rows, not with the matched fragments.
///
/// Like an explicit [`MergeInsertWriteMode::RewriteRows`](super::MergeInsertWriteMode::RewriteRows),
/// the new fragments carry no index coverage, so an index over the table no
/// longer covers the moved rows.
#[allow(
    clippy::too_many_arguments,
    reason = "Row move path forwards write config, bases, and blob payload inventory"
)]
pub(super) async fn move_rows(
    dataset: &Arc<Dataset>,
    source: &ArrowSchema,
    on: &[String],
    rows: SendableRecordBatchStream,
    gather_rows: usize,
    write_version: ConcreteFileVersion,
    write_params: &WriteParams,
    target_bases_info: &Option<Vec<TargetBaseInfo>>,
    created_blob_payloads: Option<BlobPayloadInventory>,
    pending_data_uploads: Option<lance_io::object_writer::PendingSinglePutCollector>,
) -> Result<MergeInsertWriteResult> {
    let table = dataset.schema();
    let supplied: HashSet<&str> = supplied_fields(table, source, on)
        .into_iter()
        .map(|field| field.name.as_str())
        .collect();
    // `Schema::project` takes field paths, so quote names that contain a backtick.
    let omitted = table.project(
        &table
            .fields
            .iter()
            .filter(|field| !supplied.contains(field.name.as_str()))
            .map(|field| format_field_path_minimal(&[&field.name]))
            .collect::<Vec<_>>(),
    )?;
    // Gathered columns change type when Lance JSON is converted back to Arrow
    // JSON, so ask an empty batch what the converted schema is.
    let gathered_schema = convert_lance_json_to_arrow(&RecordBatch::new_empty(Arc::new(
        ArrowSchema::from(&omitted),
    )))
    .map_err(Error::from)?
    .schema();
    let output = Arc::new(ArrowSchema::new(
        table
            .fields
            .iter()
            .map(|field| {
                let name = field.name.as_str();
                let from = if supplied.contains(name) {
                    source.field_with_name(name)
                } else {
                    gathered_schema.field_with_name(name)
                };
                from.cloned().map_err(Error::from)
            })
            .collect::<Result<Vec<_>>>()?,
    ));

    let moved = Arc::new(Mutex::new(RoaringTreemap::new()));
    let completer = Arc::new(RowCompleter {
        dataset: dataset.clone(),
        omitted: TakeProjection::try_new(dataset.manifest.clone(), &omitted)?,
        output: output.clone(),
        moved: moved.clone(),
    });
    let rows = chunk_concat_stream(rows, gather_rows).and_then(move |batch| {
        let completer = completer.clone();
        async move { Ok(completer.complete(batch).await?) }
    });
    // Struct children are encoded by position, and the source may order them
    // differently from the table, so write them in the source's order.
    let write_schema =
        table.project_by_schema(output.as_ref(), OnMissing::Error, OnTypeMismatch::Error)?;
    let rows: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(output, rows));

    let (new_fragments, _) = write_fragments_internal_impl(
        write_version,
        Some(dataset.as_ref()),
        dataset.table_state.storage.clone(),
        &dataset.table_state.base,
        write_schema,
        lance_datafusion::utils::from_datafusion_stream(rows),
        write_params.clone(),
        target_bases_info.clone(),
        None,
        None,
        false,
        false,
        created_blob_payloads.clone(),
        None,
        pending_data_uploads.clone(),
    )
    .await?;

    let moved = std::mem::take(&mut *moved.lock().unwrap());
    match write_deletions(
        dataset.table_view(),
        &moved,
        &DeletionWriteOptions::default(),
    )
    .await
    {
        Ok(deletions) => Ok(MergeInsertWriteResult::RewriteRows {
            deletions,
            updated_fragments: Vec::new(),
            inserted_fragments: new_fragments,
            fields_for_preserving_frag_bitmap: all_preserving_field_ids(dataset.schema()),
            affected_rows: Some(RowAddrTreeMap::from(moved)),
        }),
        Err(error) => {
            if let Some(pending) = &pending_data_uploads {
                let _ = pending.wait_all().await;
            }
            cleanup_data_fragments(
                &dataset.table_state.storage,
                &dataset.table_state.base,
                target_bases_info.as_deref(),
                &new_fragments,
            )
            .await;
            if let Some(payloads) = &created_blob_payloads {
                payloads.delete_all().await;
            }
            Err(error)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_schema::Fields;

    fn point(fields: &[&str]) -> DataType {
        DataType::Struct(Fields::from(
            fields
                .iter()
                .map(|name| ArrowField::new(*name, DataType::Int32, true))
                .collect::<Vec<_>>(),
        ))
    }

    fn list_of(item: DataType) -> DataType {
        DataType::List(Arc::new(ArrowField::new("item", item, true)))
    }

    #[test]
    fn test_gather_rows_bounds_batch_bytes() {
        assert_eq!(gather_rows(0), BATCH_SIZE_FALLBACK);
        assert_eq!(gather_rows(100), BATCH_SIZE_FALLBACK);
        assert_eq!(gather_rows(100 * 1024), 256);
        assert_eq!(gather_rows(1 << 40), INDEXED_JOIN_BATCH_ROWS);
    }

    #[test]
    fn test_supplies_whole() {
        assert!(supplies_whole(&point(&["x", "y"]), &point(&["y", "x"])));
        assert!(!supplies_whole(&point(&["x", "y"]), &point(&["x"])));
        assert!(supplies_whole(
            &list_of(point(&["x", "y"])),
            &list_of(point(&["x", "y"]))
        ));
        assert!(!supplies_whole(
            &list_of(point(&["x", "y"])),
            &list_of(point(&["x"]))
        ));
        assert!(supplies_whole(&DataType::Utf8, &DataType::Utf8View));
    }
}
