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
use super::job::fixed_width_bytes;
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
use arrow_select::concat::concat_batches;
use datafusion::common::Result as DFResult;
use datafusion::physical_plan::SendableRecordBatchStream;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use futures::{Stream, StreamExt, TryStreamExt, stream};
use lance_arrow::json::convert_lance_json_to_arrow;
use lance_core::datatypes::{Field, OnMissing, OnTypeMismatch, Schema, format_field_path_minimal};
use lance_core::{Error, ROW_ADDR, Result};
use lance_datafusion::chunker::chunk_concat_stream;
use lance_datafusion::dataframe::BatchStreamGrouper;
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
}

impl MatchCounts {
    pub(super) fn observe(&mut self, batch: &RecordBatch) -> Result<()> {
        for addr in row_addrs(batch)?.iter() {
            match addr {
                Some(addr) => *self.fragments.entry((addr >> 32) as u32).or_default() += 1,
                None => self.unmatched += 1,
            }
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

/// Whether moving the matched rows writes fewer bytes than patching columns.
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
pub(super) async fn prefers_moving(
    dataset: &Dataset,
    source: &ArrowSchema,
    on: &[String],
    counts: &MatchCounts,
) -> Result<bool> {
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
        return Ok(false);
    }

    let mut patched_ids = HashSet::new();
    for field in &supplied {
        collect_field_ids(field, &mut patched_ids);
    }
    let patched_ids = &patched_ids;

    let matched: Vec<(u32, usize)> = counts.fragments.iter().map(|(&id, &n)| (id, n)).collect();
    let prices: Vec<Option<(u128, u128)>> = stream::iter(matched)
        .map(|(fragment_id, matched)| price_fragment(dataset, fragment_id, matched, patched_ids))
        .buffer_unordered(dataset.table_state.storage.io_parallelism())
        .try_collect()
        .await?;

    let mut patch_bytes = 0;
    let mut move_bytes = 0;
    for price in prices {
        let Some((patch, moved)) = price else {
            return Ok(false);
        };
        patch_bytes += patch;
        move_bytes += moved;
    }
    Ok(move_bytes < patch_bytes)
}

/// The bytes patching and moving would write for one fragment, or `None` when
/// the fragment has no physical row count to scale by.
async fn price_fragment(
    dataset: &Dataset,
    fragment_id: u32,
    matched: usize,
    patched_ids: &HashSet<i32>,
) -> Result<Option<(u128, u128)>> {
    let loaded = dataset.load_file_fragment(fragment_id as usize).await?;
    let fragment = loaded.ok_or_else(|| {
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
    Ok(Some((
        patch,
        total * matched as u128 / physical_rows as u128,
    )))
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

/// Physical write settings used when [`move_rows`] rewrites matched rows into new fragments.
pub(super) struct MoveRowsTarget<'a> {
    pub(super) write_version: ConcreteFileVersion,
    pub(super) write_params: &'a WriteParams,
    pub(super) target_bases_info: &'a Option<Vec<TargetBaseInfo>>,
    pub(super) deletion_write_options: Option<&'a DeletionWriteOptions>,
    pub(super) created_blob_payloads: Option<BlobPayloadInventory>,
    pub(super) pending_data_uploads: Option<lance_io::object_writer::PendingSinglePutCollector>,
}

/// Bits a value of `data_type` takes in memory, with one validity bit per value
/// at every level, or `None` for a type whose values vary in size.
fn fixed_width_bits(data_type: &DataType) -> Option<u64> {
    let bits = match data_type {
        DataType::Boolean => 1,
        DataType::FixedSizeList(item, len) => {
            fixed_width_bits(item.data_type())?.checked_mul(u64::try_from(*len).ok()?)?
        }
        DataType::Struct(fields) => fields
            .iter()
            .map(|field| fixed_width_bits(field.data_type()))
            .sum::<Option<u64>>()?,
        other => fixed_width_bytes(other)?.checked_mul(8)?,
    };
    bits.checked_add(1)
}

/// Joins the sorted source `rows` into the batches a move completes one at a
/// time, so that the omitted columns of a batch are read together. The column
/// `fragment_column` of `rows` holds the number of the fragment a row lies in.
///
/// The bytes of a batch are bounded before its omitted columns are read. If all
/// of them have a fixed width, a batch takes as many rows as a scan batch while
/// its decoded rows stay within the merge's byte limit. Otherwise only their
/// stored size is known, and a compressed value can decode to many times that,
/// so a batch holds the rows of one fragment, or those of several up to
/// `INDEXED_JOIN_BATCH_ROWS`. That is also the limit where a dictionary column has
/// 8-bit keys: they address at least that many values, one for each row.
fn gather_batches(
    rows: SendableRecordBatchStream,
    fragment_column: &str,
    omitted: &ArrowSchema,
) -> impl Stream<Item = DFResult<RecordBatch>> + Send + use<> {
    let omitted_row_bits = omitted
        .fields()
        .iter()
        .map(|field| fixed_width_bits(field.data_type()))
        .sum::<Option<u64>>();
    let has_8_bit_keys = rows.schema().fields().iter().any(|field| {
        matches!(field.data_type(), DataType::Dictionary(key, _)
            if matches!(key.as_ref(), DataType::Int8 | DataType::UInt8))
    });
    let (groups, max_rows) = if omitted_row_bits.is_some() {
        let groups = chunk_concat_stream(rows, INDEXED_JOIN_BATCH_ROWS);
        let max_rows = if has_8_bit_keys {
            INDEXED_JOIN_BATCH_ROWS
        } else {
            BATCH_SIZE_FALLBACK
        };
        (groups.boxed(), max_rows)
    } else {
        let groups = BatchStreamGrouper::new(rows, fragment_column.into())
            .map_ok(|(_, batches)| stream::iter(batches.into_iter().map(Ok)))
            .try_flatten();
        (groups.boxed(), INDEXED_JOIN_BATCH_ROWS)
    };
    let known_bytes = move |group: &RecordBatch| -> Result<u64> {
        let omitted = omitted_row_bits.unwrap_or(0);
        let mut bytes = omitted.saturating_mul(group.num_rows() as u64).div_ceil(8);
        for column in group.columns() {
            bytes = bytes.saturating_add(array_size(column.as_ref())? as u64);
        }
        Ok(bytes)
    };

    // The second part of the state is a group that did not fit the last batch.
    stream::try_unfold((groups, None), move |(mut groups, mut next)| async move {
        if next.is_none() {
            next = groups.try_next().await?;
        }
        let Some(first) = next.take() else {
            return Ok(None);
        };
        let mut num_rows = first.num_rows();
        let mut bytes = known_bytes(&first)?;
        let mut batch = vec![first];
        while let Some(group) = groups.try_next().await? {
            num_rows += group.num_rows();
            bytes = bytes.saturating_add(known_bytes(&group)?);
            if num_rows > max_rows || bytes > MergeInsertBudget::MAX_BATCH_BYTES as u64 {
                next = Some(group);
                break;
            }
            batch.push(group);
        }
        Ok(Some((
            concat_batches(&batch[0].schema(), &batch)?,
            (groups, next),
        )))
    })
}

/// Writes the matched rows as whole rows into new fragments and deletes them
/// from the fragments they came from.
///
/// `rows` yields the source rows in address order, each with the number of its
/// fragment in the helper column `fragment_column`. They are completed one batch
/// of [`gather_batches`] at a time and written through a single stream, so no
/// more than one gathered batch is held at once, however many rows match. A
/// batch covers as many fragments as its rows come from, so the number of reads
/// that wait for each other grows with the matched rows, not with the matched
/// fragments.
///
/// Like an explicit [`MergeInsertWriteMode::RewriteRows`](super::MergeInsertWriteMode::RewriteRows),
/// the new fragments carry no index coverage, so an index over the table no
/// longer covers the moved rows.
pub(super) async fn move_rows(
    dataset: &Arc<Dataset>,
    source: &ArrowSchema,
    on: &[String],
    rows: SendableRecordBatchStream,
    fragment_column: &str,
    target: MoveRowsTarget<'_>,
) -> Result<MergeInsertWriteResult> {
    let pending_data_uploads = target.pending_data_uploads;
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
    let rows = gather_batches(rows, fragment_column, &gathered_schema).and_then(move |batch| {
        let completer = completer.clone();
        async move { Ok(completer.complete(batch).await?) }
    });
    // Struct children are encoded by position, and the source may order them
    // differently from the table, so write them in the source's order.
    let write_schema =
        table.project_by_schema(output.as_ref(), OnMissing::Error, OnTypeMismatch::Error)?;
    let rows: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(output, rows));

    let (new_fragments, _) = write_fragments_internal_impl(
        target.write_version,
        Some(dataset.as_ref()),
        dataset.table_state.storage.clone(),
        &dataset.table_state.base,
        write_schema,
        lance_datafusion::utils::from_datafusion_stream(rows),
        target.write_params.clone(),
        target.target_bases_info.clone(),
        None,
        None,
        false,
        false,
        target.created_blob_payloads.clone(),
        None,
        pending_data_uploads.clone(),
    )
    .await?;

    let moved = std::mem::take(&mut *moved.lock().unwrap());
    match write_deletions(
        dataset.table_view(),
        &moved,
        target
            .deletion_write_options
            .unwrap_or(&DeletionWriteOptions::default()),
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
                target.target_bases_info.as_deref(),
                &new_fragments,
            )
            .await;
            if let Some(payloads) = &target.created_blob_payloads {
                payloads.delete_all().await;
            }
            Err(error)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::{ArrayRef, StringArray, cast::AsArray};
    use arrow_schema::Fields;
    use rstest::rstest;

    fn struct_of(field: DataType) -> DataType {
        DataType::Struct(Fields::from(vec![ArrowField::new("f", field, true)]))
    }

    fn point(fields: &[&str]) -> DataType {
        DataType::Struct(Fields::from(
            fields
                .iter()
                .map(|name| ArrowField::new(*name, DataType::Int32, true))
                .collect::<Vec<_>>(),
        ))
    }

    fn vector_of(item: DataType, size: i32) -> DataType {
        DataType::FixedSizeList(Arc::new(ArrowField::new("item", item, true)), size)
    }

    fn list_of(item: DataType) -> DataType {
        DataType::List(Arc::new(ArrowField::new("item", item, true)))
    }

    /// Source rows with a string of the given length each, `per_fragment` in a
    /// fragment, in batches of 1,000.
    fn source_rows(lengths: &[usize], per_fragment: usize) -> SendableRecordBatchStream {
        let batches: Vec<_> = lengths
            .chunks(1000)
            .enumerate()
            .map(|(i, lengths)| {
                let rows = (i * 1000..).take(lengths.len());
                let fragments = rows.clone().map(|row| (row / per_fragment) as u64);
                let addrs = rows.map(|row| (((row / per_fragment) << 32) + row) as u64);
                let text = lengths.iter().map(|&n| "x".repeat(n));
                RecordBatch::try_from_iter([
                    (
                        ROW_ADDR,
                        Arc::new(UInt64Array::from_iter_values(addrs)) as ArrayRef,
                    ),
                    (
                        "_fragment_id",
                        Arc::new(UInt64Array::from_iter_values(fragments)),
                    ),
                    ("text", Arc::new(StringArray::from_iter_values(text))),
                ])
                .unwrap()
            })
            .collect();
        Box::pin(RecordBatchStreamAdapter::new(
            batches[0].schema(),
            stream::iter(batches.into_iter().map(Ok)),
        ))
    }

    #[rstest]
    #[case::narrow(vec![10; 9000], 50, vec![DataType::Int64, point(&["x", "y"])], vec![8192, 808])]
    // 60 KiB vectors: 426 rows fit the limit, which is three groups of 128.
    #[case::wide_vectors(vec![10; 1000], 50, vec![vector_of(DataType::Float32, 15 * 1024)], vec![384, 384, 232])]
    #[case::vectors_over_the_limit(vec![10; 300], 300, vec![vector_of(DataType::Float32, 1 << 18)], vec![128, 128, 44])]
    // Two groups hold 24 MiB of values and 3 MiB of validity bits.
    #[case::validity_of_the_items(vec![10; 256], 50, vec![vector_of(DataType::UInt8, 96 * 1024)], vec![128, 128])]
    // Two groups of 150 KB rows do not fit together, although the average row is far smaller.
    #[case::uneven_source([vec![10; 128], vec![150_000; 256], vec![10; 616]].concat(), 50, vec![DataType::Int64], vec![256, 744])]
    #[case::strings_few_per_fragment(vec![10; 300], 1, vec![DataType::Int64, DataType::Utf8], vec![128, 128, 44])]
    #[case::strings_two_fragments_fit(vec![10; 300], 50, vec![DataType::Utf8], vec![100, 100, 100])]
    #[case::strings_many_per_fragment(vec![10; 900], 300, vec![DataType::Utf8], vec![300, 300, 300])]
    #[case::nested_lists(vec![10; 300], 1, vec![struct_of(list_of(DataType::Int8))], vec![128, 128, 44])]
    #[tokio::test]
    async fn test_gather_batches_bounds_decoded_bytes(
        #[case] lengths: Vec<usize>,
        #[case] per_fragment: usize,
        #[case] omitted: Vec<DataType>,
        #[case] expected: Vec<usize>,
    ) {
        let omitted = ArrowSchema::new(
            omitted
                .into_iter()
                .enumerate()
                .map(|(i, data_type)| ArrowField::new(format!("c{i}"), data_type, true))
                .collect::<Vec<_>>(),
        );
        let batches: Vec<_> = gather_batches(
            source_rows(&lengths, per_fragment),
            "_fragment_id",
            &omitted,
        )
        .try_collect()
        .await
        .unwrap();
        let sizes: Vec<_> = batches.iter().map(|batch| batch.num_rows()).collect();
        assert_eq!(sizes, expected);

        let rows = concat_batches(&batches[0].schema(), &batches).unwrap();
        let read: Vec<_> = rows["text"]
            .as_string::<i32>()
            .iter()
            .map(|s| s.unwrap().len())
            .collect();
        assert_eq!(read, lengths);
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
