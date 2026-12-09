// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::MergeInsertBudget;
use super::adaptive::{FragmentWriteCost, MovePlan, fixed_row_bytes, move_plan};
use super::analysis::AnalysisScope;
use super::update_fragments::{PackedPatch, PatchSink};
use crate::Dataset;
use crate::dataset::fragment::FileFragment;
use crate::dataset::rowids::load_spilled_row_lineage;
use crate::dataset::update_join::SortedPatchCursor;
use crate::dataset::utils::SchemaAdapter;
use arrow_array::{Array, OffsetSizeTrait, RecordBatch, UInt64Array, cast::AsArray};
use arrow_schema::{DataType, SchemaRef};
use datafusion::physical_plan::{SendableRecordBatchStream, stream::RecordBatchStreamAdapter};
use futures::{StreamExt, TryStreamExt, stream};
use lance_arrow::{DataTypeExt, RecordBatchExt, iter_binary_array, iter_str_array};
use lance_core::datatypes::{OnMissing, OnTypeMismatch};
use lance_core::{Error, ROW_ADDR, ROW_ID, Result};
use lance_file::version::ConcreteFileVersion;
use lance_table::rowids::version::refresh_row_latest_update_meta_for_bitmap;
use roaring::RoaringBitmap;
use std::collections::BTreeMap;
use std::sync::Arc;
use tokio::sync::mpsc;
use tokio::task::JoinSet;

pub(super) fn count_matches(batch: &RecordBatch, counts: &mut BTreeMap<u32, usize>) -> Result<()> {
    let addresses = row_addresses(batch)?;
    let mut values = addresses.values().as_ref();
    while let Some(&first) = values.first() {
        let id = (first >> 32) as u32;
        let len = values
            .iter()
            .take_while(|addr| (**addr >> 32) as u32 == id)
            .count();
        *counts.entry(id).or_default() += len;
        values = &values[len..];
    }
    Ok(())
}

/// How many matched rows one fragment hands to the updater at once: none when
/// its columns are patched. A stale posting moves rows in the byte-capped input
/// batches already, so a forced plan takes its matches at once instead of
/// paying one read per row of a window priced for a different comparison.
fn take_window(plan: MovePlan, matched: usize, priced: usize) -> Option<usize> {
    match plan {
        MovePlan::Patch => None,
        MovePlan::Move => Some(priced),
        MovePlan::Forced => Some(matched),
    }
}

/// Address sorting can put the widest rows together even when every input
/// batch has a small average width. Bound both sort and updater windows using
/// column maxima measured while the joined stream is already being spooled.
pub(super) fn limit_batch_rows(
    batch: &RecordBatch,
    byte_limit: usize,
    rows: usize,
) -> Result<usize> {
    if rows <= 1 {
        return Ok(rows);
    }
    let width = batch.columns().iter().try_fold(0usize, |bytes, column| {
        Ok::<_, Error>(bytes.saturating_add(max_value_bytes(column.as_ref())?))
    })?;
    Ok(rows.min((byte_limit / width.max(1)).max(1)))
}

fn max_value_bytes(array: &dyn Array) -> Result<usize> {
    fn max_span<O: OffsetSizeTrait>(offsets: &[O]) -> usize {
        offsets
            .windows(2)
            .map(|pair| pair[1].as_usize() - pair[0].as_usize())
            .max()
            .unwrap_or(0)
    }
    // Include offsets / validity along with variable-width payloads; the
    // buffer fallback covers uncommon physical types without reading values.
    let bytes = match array.data_type() {
        DataType::Null | DataType::Boolean => 1,
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => iter_str_array(array)
            .flatten()
            .map(str::len)
            .max()
            .unwrap_or(0)
            .saturating_add(16),
        DataType::Binary | DataType::LargeBinary | DataType::BinaryView => {
            iter_binary_array(array)?
                .flatten()
                .map(<[u8]>::len)
                .max()
                .unwrap_or(0)
                .saturating_add(16)
        }
        DataType::Struct(_) => array
            .as_struct()
            .columns()
            .iter()
            .try_fold(0usize, |sum, child| {
                Ok::<_, Error>(sum.saturating_add(max_value_bytes(child.as_ref())?))
            })?,
        DataType::List(_) => {
            let list = array.as_list::<i32>();
            max_span(list.value_offsets())
                .saturating_mul(max_value_bytes(list.values().as_ref())?)
                .saturating_add(4)
        }
        DataType::LargeList(_) => {
            let list = array.as_list::<i64>();
            max_span(list.value_offsets())
                .saturating_mul(max_value_bytes(list.values().as_ref())?)
                .saturating_add(8)
        }
        DataType::FixedSizeList(_, size) => (*size as usize).saturating_mul(max_value_bytes(
            array.as_fixed_size_list().values().as_ref(),
        )?),
        DataType::Map(_, _) => {
            let map = array.as_map();
            max_span(map.value_offsets())
                .saturating_mul(max_value_bytes(map.entries())?)
                .saturating_add(4)
        }
        DataType::Dictionary(_, _) => {
            max_value_bytes(array.as_any_dictionary().values().as_ref())?.saturating_add(8)
        }
        ty => ty
            .byte_width_opt()
            .unwrap_or_else(|| array.get_buffer_memory_size()),
    };
    Ok(bytes.saturating_add(1))
}

pub(super) fn row_addresses(batch: &RecordBatch) -> Result<&UInt64Array> {
    batch
        .column_by_name(ROW_ADDR)
        .and_then(|values| values.as_any().downcast_ref::<UInt64Array>())
        .filter(|values| values.null_count() == 0)
        .ok_or_else(|| {
            Error::internal("adaptive MERGE requires a physical address for every match")
        })
}

pub(super) struct SortedFragments<'a> {
    pub(super) dataset: &'a Arc<Dataset>,
    pub(super) cost: &'a FragmentWriteCost,
    pub(super) rows: mpsc::Sender<RecordBatch>,
    pub(super) versions: (u64, ConcreteFileVersion),
    pub(super) budget: MergeInsertBudget,
    pub(super) batch_rows: usize,
    pub(super) diagnostics: Option<Arc<AnalysisScope>>,
}

impl SortedFragments<'_> {
    /// Route the sorted batches using counts from the joined-input replay.
    /// No consumer holds all of a fragment's matched payloads in memory.
    pub(super) async fn write(
        &self,
        counts: BTreeMap<u32, usize>,
        mut input: SendableRecordBatchStream,
        projection: &[usize],
        patched: Arc<PatchSink>,
    ) -> Result<()> {
        let source = input.schema();
        let addr = source.index_of(ROW_ADDR)?;
        let mut columns = vec![addr];
        columns.extend(
            projection
                .iter()
                .copied()
                .filter(|&i| i != addr && source.field(i).name() != ROW_ID),
        );
        let schema = Arc::new(source.project(&columns)?);
        let io_limit = self.dataset.table_state.object_store.io_parallelism();
        let plans: Vec<_> = stream::iter(counts)
            .map(|(id, count)| async move {
                let fragment = self.dataset.get_fragment(id as usize).ok_or_else(|| {
                    Error::internal(format!(
                        "adaptive MERGE fragment {id} missing at version {}",
                        self.dataset.version_id()
                    ))
                })?;
                let cost = self
                    .cost
                    .fragment_cost(&fragment, count, self.budget.batch_bytes)
                    .await?;
                Ok::<_, Error>((fragment, count, cost))
            })
            .buffered(io_limit)
            .try_collect()
            .await?;
        let plan = move_plan(plans.iter().map(|(_, _, cost)| cost));
        let mut plans = stream::iter(plans.into_iter().map(|(fragment, count, cost)| {
            Ok::<_, Error>((fragment, count, take_window(plan, count, cost.take)))
        }));
        let mut tasks = JoinSet::new();
        let mut pending: Option<RecordBatch> = None;
        let result = async {
            while let Some((fragment, count, take)) = plans.try_next().await? {
                let id = fragment.id() as u64;
                let (sender, max_rows) = if let Some(take) = take {
                    (self.rows.clone(), take)
                } else {
                    if tasks.len() >= self.budget.fragment_partitions.min(io_limit) {
                        tasks.join_next().await.unwrap()??;
                    }
                    let (sender, receiver) = mpsc::channel(1);
                    let schema = schema.clone();
                    let patched = patched.clone();
                    let diagnostics = self.diagnostics.clone();
                    let versions = self.versions;
                    let whole_columns = self.cost.whole_columns;
                    let batch_rows = self.batch_rows.min(super::INDEXED_JOIN_BATCH_ROWS) as u32;
                    let batch_bytes = self.budget.batch_bytes;
                    tasks.spawn(async move {
                        let stream = stream::unfold(receiver, |mut receiver| async move {
                            receiver.recv().await.map(|batch| (Ok(batch), receiver))
                        });
                        let stream = Box::pin(RecordBatchStreamAdapter::new(schema, stream));
                        let (written, offsets) = write_dense(fragment, count, stream, batch_rows, batch_bytes, versions, whole_columns).await?;
                        if let Some(scope) = diagnostics {
                            scope.patches.lock().unwrap().push(written.clone());
                        }
                        if let Some(offsets) = offsets {
                            patched.offsets.lock().unwrap().insert(written.id, offsets);
                        }
                        patched.fragments.lock().unwrap().push(written);
                        Ok::<_, Error>(())
                    });
                    (sender, usize::MAX)
                };
                let mut remaining = count;
                let mut previous = None;
                while remaining != 0 {
                    let batch = match pending.take() {
                        Some(batch) => batch,
                        None => {
                            let batch = input.try_next().await?.ok_or_else(|| Error::internal(
                                format!("adaptive MERGE ended with {remaining} matches missing in fragment {id}")
                            ))?;
                            if batch.num_rows() == 0 { continue; }
                            batch.project(&columns)?
                        }
                    };
                    let len = remaining.min(batch.num_rows()).min(max_rows);
                    let slice = batch.slice(0, len);
                    let addresses = row_addresses(&slice)?;
                    for &address in addresses.values() {
                        if (address >> 32) != id || previous.is_some_and(|last| last >= address) {
                            return Err(Error::invalid_input(format!(
                                "adaptive MERGE expected distinct sorted addresses in fragment {id}, got {address}"
                            )));
                        }
                        previous = Some(address);
                    }
                    if len < batch.num_rows() {
                        pending = Some(batch.slice(len, batch.num_rows() - len));
                    }
                    sender.send(slice).await.map_err(|_| Error::execution(
                        format!("adaptive MERGE writer for fragment {id} stopped")
                    ))?;
                    remaining -= len;
                }
            }
            if pending.is_some() || input.try_any(|batch| futures::future::ready(batch.num_rows() != 0)).await? {
                return Err(Error::internal("adaptive MERGE sort returned more matches than were staged"));
            }
            Ok(())
        }.await;
        // Let every writer release its unfinished file or register its completed
        // output for cleanup. Preserve a writer's error when its sender closed.
        let mut writer_result = Ok(());
        while let Some(outcome) = tasks.join_next().await {
            if let Err(error) = outcome.map_err(Error::from).and_then(|r| r) {
                writer_result = Err(error);
            }
        }
        writer_result.and(result)
    }
}

async fn write_dense(
    fragment: FileFragment,
    count: usize,
    input: SendableRecordBatchStream,
    batch_size: u32,
    batch_bytes: usize,
    (current_version, write_version): (u64, ConcreteFileVersion),
    whole_columns: bool,
) -> Result<(lance_table::format::Fragment, Option<RoaringBitmap>)> {
    let schema = input.schema();

    let dataset = fragment.dataset();
    let full = fragment.metadata().deletion_file.is_none()
        && fragment.metadata().physical_rows == Some(count);
    let (mut written, offsets) = if full
        && whole_columns
        && write_version == dataset.manifest().data_storage_format.lance_file_format()
    {
        // The aligned updater checks every address and reads no old payload.
        let written = fragment
            .update_columns_from_stream(input, Some(batch_size))
            .await?;
        (written.fragment, written.matched_offsets)
    } else {
        partial_patch(
            &fragment,
            schema,
            input,
            batch_size,
            batch_bytes,
            write_version,
            count,
        )
        .await?
    };

    if dataset.manifest().uses_stable_row_ids() {
        let refreshed = async {
            let spilled = if full {
                Arc::default()
            } else {
                load_spilled_row_lineage(dataset, [&written]).await?
            };
            refresh_row_latest_update_meta_for_bitmap(
                &mut written,
                &offsets,
                current_version,
                dataset.version_id(),
                &spilled,
            )
        }
        .await;
        if let Err(error) = refreshed {
            super::MergeInsertJob::cleanup_staged_fragments(dataset, None, &[], &[written]).await;
            return Err(error);
        }
        Ok((written, Some(offsets)))
    } else {
        Ok((written, None))
    }
}

async fn open_patch_updater(
    fragment: &FileFragment,
    write_schema: lance_core::datatypes::Schema,
    batch_size: u32,
    batch_bytes: usize,
    write_version: ConcreteFileVersion,
) -> Result<crate::dataset::updater::Updater> {
    // Fixed-width targets can be limited from their schema. For variable
    // widths, bound each loaded prefix before the decoder materializes it.
    let target_bytes = write_schema.fields.iter().try_fold(9usize, |sum, field| {
        sum.checked_add(fixed_row_bytes(&field.data_type())?)
    });
    let row_cap = |budget: usize, width: usize| {
        batch_size.min((budget / width).clamp(1, u32::MAX as usize) as u32)
    };
    let (rows, limit) = match target_bytes {
        Some(bytes) => (row_cap(batch_bytes, bytes), None),
        None if fragment.metadata().deletion_file.is_some() => {
            // The restorer synthesizes empty lists and strings and fills structs
            // child by child. Reserve their offsets and validity independently of
            // the size of live values decoded from the file.
            fn blank_width(field: &lance_core::datatypes::Field) -> Option<usize> {
                if field.is_blob_v2() {
                    return None;
                }
                match field.data_type() {
                    DataType::Utf8
                    | DataType::LargeUtf8
                    | DataType::Binary
                    | DataType::LargeBinary
                    | DataType::List(_)
                    | DataType::LargeList(_) => Some(16),
                    DataType::Map(entries, _) if !entries.is_nullable() => Some(16),
                    DataType::Struct(_) => field
                        .children
                        .iter()
                        .try_fold(1usize, |sum, child| sum.checked_add(blank_width(child)?)),
                    ty => fixed_row_bytes(&ty),
                }
            }
            let blank_bytes = write_schema
                .fields
                .iter()
                .try_fold(9usize, |sum, field| sum.checked_add(blank_width(field)?));
            match blank_bytes {
                Some(bytes) => (
                    row_cap(batch_bytes / 2, bytes),
                    Some((batch_bytes / 2) as u64),
                ),
                None => (1, None),
            }
        }
        None => (batch_size, Some(batch_bytes as u64)),
    };
    fragment
        .updater_for_patch(write_schema, Some(rows), limit, write_version)
        .await
}

async fn partial_patch(
    fragment: &FileFragment,
    schema: SchemaRef,
    input: SendableRecordBatchStream,
    batch_size: u32,
    batch_bytes: usize,
    write_version: ConcreteFileVersion,
    count: usize,
) -> Result<(lance_table::format::Fragment, RoaringBitmap)> {
    let dataset = fragment.dataset();

    let write_arrow = schema.project(&(1..schema.fields().len()).collect::<Vec<_>>())?;
    let mut write_schema = dataset.schema().project_by_schema(
        &write_arrow,
        OnMissing::Error,
        OnTypeMismatch::Error,
    )?;
    // Retained values can be null even when the incoming patch cannot be.
    let payload = arrow_schema::Schema::from(&write_schema);
    let fields =
        std::iter::once(schema.fields()[0].clone()).chain(payload.fields().iter().cloned());
    let physical = Arc::new(arrow_schema::Schema::new(fields.collect::<Vec<_>>()));
    let packed = PackedPatch::expand(&mut write_schema, dataset.schema());
    let adapter = SchemaAdapter::new(schema);
    let target = physical.clone();
    let input = input.and_then(move |batch| {
        futures::future::ready(
            adapter
                .to_physical_batch(batch)
                .and_then(|batch| Ok(batch.project_by_schema(&target)?))
                .map_err(Into::into),
        )
    });
    let stream = Box::pin(RecordBatchStreamAdapter::new(physical.clone(), input));
    let mut cursor = SortedPatchCursor::try_new(stream, fragment.id() as u32, false).await?;
    let mut updater = open_patch_updater(
        fragment,
        write_schema,
        batch_size,
        batch_bytes,
        write_version,
    )
    .await?;
    let mut offsets = RoaringBitmap::new();
    let result = async {
        while let Some(batch) = updater.next().await? {
            let original = batch.project_by_schema(physical.as_ref())?;
            let (merged, _, _) = cursor.merge_batch(&original, &mut offsets).await?;
            let merged = match &packed {
                Some(packed) => packed.complete(&merged, batch)?,
                None => merged,
            };
            updater.update(merged).await?;
        }
        cursor.ensure_exhausted()?;
        if offsets.len() != count as u64 {
            return Err(Error::internal(format!(
                "adaptive MERGE applied {} of {count} rows in fragment {}",
                offsets.len(),
                fragment.id()
            )));
        }
        updater.finish().await
    }
    .await;
    match result {
        Ok(written) => Ok((written, offsets)),
        Err(error) => {
            updater.cleanup_unfinished_writer().await;
            Err(error)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::adaptive::FragmentCost;
    use super::*;
    use crate::dataset::write::InsertBuilder;
    use arrow_array::{Int32Array, StringArray};
    use arrow_schema::{DataType, Field, Schema};
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Patching a column does not depend on how many rows match, but moving
    /// them pays one read per take. A dense fragment keeps its patch bytes.
    #[tokio::test]
    async fn adaptive_merge_keeps_patch_bytes_of_a_heavily_matched_fragment() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("value", DataType::Int32, false),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from_iter_values(0..1024)) as arrow_array::ArrayRef,
                Arc::new(Int32Array::from_iter_values(0..1024)),
            ],
        )
        .unwrap();
        let source = batch.project(&[0, 1]).unwrap();
        let dataset = Arc::new(
            InsertBuilder::new("memory://heavily-matched")
                .execute(vec![batch])
                .await
                .unwrap(),
        );
        let cost = FragmentWriteCost::new(&dataset, &source.schema(), &["id".into()])
            .await
            .unwrap();
        let fragment = &dataset.get_fragments()[0];
        // Below one carried row per batch, so every matched row costs a take.
        let dense = cost.fragment_cost(fragment, 512, 16).await.unwrap();
        let light = cost.fragment_cost(fragment, 1, 16).await.unwrap();
        assert_eq!(
            dense.patch_bytes, light.patch_bytes,
            "a column patch does not grow with the matched row count"
        );
        assert!(dense.move_bytes > light.move_bytes);
        let sparse = |patch_bytes| FragmentCost {
            take: 1,
            needs_move: false,
            move_bytes: 100,
            patch_bytes,
        };
        assert_eq!(
            move_plan([&dense, &sparse(10_000), &sparse(10_000)]),
            MovePlan::Patch,
            "two cheap patches outweigh one dense fragment's move"
        );
    }

    /// One stale posting forces every fragment to move, but only the fragment
    /// whose window was priced may keep it: the others take their matches at
    /// once, as the byte-capped input batches already bound the read.
    #[test]
    fn a_forced_move_takes_every_other_fragment_at_once() {
        let posting = FragmentCost {
            take: 900,
            needs_move: true,
            move_bytes: 0,
            patch_bytes: 0,
        };
        assert_eq!(move_plan([&posting]), MovePlan::Forced);
        assert_eq!(take_window(MovePlan::Patch, 900, 1), None);
        assert_eq!(take_window(MovePlan::Move, 900, 64), Some(64));
        assert_eq!(take_window(MovePlan::Forced, 900, 1), Some(900));
    }

    #[rstest::rstest]
    #[case::wide_payload("payload", "id")]
    #[case::wide_join_key("id", "payload")]
    #[tokio::test]
    async fn adaptive_merge_bounds_gathers_of_skewed_omitted_values(
        #[case] wide_column: &str,
        #[case] fixed_column: &str,
        #[values(8, 1024)] patch_width: usize,
    ) {
        use crate::dataset::{ProjectionRequest, TakeBuilder};
        use arrow_array::BinaryArray;
        use rand::{RngCore, SeedableRng};

        let mut rng = rand::rngs::StdRng::seed_from_u64(1);

        let wide = "x".repeat(8192);
        let target = RecordBatch::try_from_iter([
            (
                fixed_column,
                Arc::new(Int32Array::from_iter_values(0..512)) as arrow_array::ArrayRef,
            ),
            (
                "value",
                Arc::new(BinaryArray::from_iter_values((0..512).map(|_| {
                    let mut value = vec![0; patch_width];
                    rng.fill_bytes(&mut value);
                    value
                }))),
            ),
            (
                wide_column,
                Arc::new(StringArray::from_iter_values(
                    (0..512).map(|n| if n < 4 { wide.as_str() } else { "" }),
                )),
            ),
        ])
        .unwrap();
        let source = target
            .project(&[target.schema().index_of("id").unwrap(), 1])
            .unwrap();
        let dataset = Arc::new(
            InsertBuilder::new("memory://skewed-sparse")
                .execute(vec![target])
                .await
                .unwrap(),
        );
        let cost = FragmentWriteCost::new(&dataset, &source.schema(), &["id".into()])
            .await
            .unwrap();
        let budget = 12 * 1024;
        let fragment = &dataset.get_fragments()[0];
        let fragment_cost = cost.fragment_cost(fragment, 4, budget).await.unwrap();
        let moves = move_plan([&fragment_cost]) == MovePlan::Move;
        // Only the larger patch pays for four separate reads of variable-width values.
        if patch_width == 8 {
            assert!(!moves);
            return;
        }
        assert!(
            moves,
            "moving four matches should save a large column patch"
        );
        let window = fragment_cost.take;
        let projection = Arc::new(
            ProjectionRequest::try_from_columns(["payload", "id"], dataset.schema())
                .unwrap()
                .into_projection_plan(dataset.clone())
                .unwrap(),
        );
        let mut largest = 0;
        for chunk in [0, 1, 2, 3].chunks(window) {
            let carried = TakeBuilder::try_new_from_addresses(
                dataset.clone(),
                chunk.to_vec(),
                projection.clone(),
            )
            .unwrap()
            .execute()
            .await
            .unwrap();
            let values = carried[wide_column].as_string::<i32>();
            largest = largest.max(carried.get_array_memory_size());
            assert!(values.iter().all(|v| v == Some(wide.as_str())));
        }
        assert!(
            (8192..=budget).contains(&largest),
            "largest take was {largest} bytes"
        );
    }

    #[tokio::test]
    async fn adaptive_merge_dense_reader_bounds_old_values() {
        let wide = "x".repeat(8192);
        use arrow_array::builder::{Int32Builder, ListBuilder, MapBuilder, StringBuilder};
        let mut list = ListBuilder::new(StringBuilder::new());
        let mut map = MapBuilder::new(None, StringBuilder::new(), Int32Builder::new());
        for i in 0..32 {
            list.values().append_value(format!("value-{}", i % 11));
            list.append(true);
            map.keys().append_value("key");
            map.values().append_value(i % 11);
            map.append(true).unwrap();
        }
        let nested = arrow_array::StructArray::from(vec![(
            Arc::new(Field::new("child", DataType::Utf8, true)),
            Arc::new(StringArray::from_iter_values(
                (0..32).map(|i| format!("value-{}", i % 11)),
            )) as arrow_array::ArrayRef,
        )]);
        let target = RecordBatch::try_from_iter([
            (
                "id",
                Arc::new(Int32Array::from_iter_values(0..32)) as arrow_array::ArrayRef,
            ),
            (
                "short",
                Arc::new(StringArray::from_iter_values((0..32).map(|_| "small"))),
            ),
            ("list", Arc::new(list.finish())),
            ("map", Arc::new(map.finish())),
            ("nested", Arc::new(nested)),
            (
                "skew",
                Arc::new(StringArray::from_iter_values((0..32).map(|i| {
                    if (12..16).contains(&i) {
                        wide.as_str()
                    } else {
                        "s"
                    }
                }))),
            ),
            (
                "value",
                Arc::new(StringArray::from_iter_values(
                    (0..32).map(|_| wide.as_str()),
                )),
            ),
        ])
        .unwrap();
        let dataset = InsertBuilder::new("memory://dense-target-window")
            .execute(vec![target])
            .await
            .unwrap();
        let fragment = &dataset.get_fragments()[0];
        let version = dataset.manifest().data_storage_format.lance_file_format();
        let budget = 12 * 1024;
        for column in ["value", "short", "id", "skew", "list", "nested", "map"] {
            let mut updater = open_patch_updater(
                fragment,
                dataset.schema().project(&[column]).unwrap(),
                128,
                budget,
                version,
            )
            .await
            .unwrap();
            let mut start = 0;
            let mut windows = Vec::new();
            while let Some(batch) = updater.next().await.unwrap() {
                let end = start + batch.num_rows();
                assert!(
                    batch.get_array_memory_size() <= budget,
                    "{column}[{start}..{end}]: {} bytes",
                    batch.get_array_memory_size()
                );
                if column == "skew" {
                    for row in start..end {
                        let expected = if (12..16).contains(&row) {
                            wide.as_str()
                        } else {
                            "s"
                        };
                        assert_eq!(
                            batch[column].as_string::<i32>().value(row - start),
                            expected
                        );
                    }
                }
                let output = batch
                    .project(&[batch.schema().index_of(column).unwrap()])
                    .unwrap();
                updater.update(output).await.unwrap();
                windows.push(start..end);
                start = end;
            }
            updater.finish().await.unwrap();
            assert_eq!(start, 32);
            match column {
                "short" | "id" | "list" | "nested" | "map" => assert_eq!(windows.len(), 1),
                "value" => assert_eq!(windows.len(), 32),
                _ => {
                    assert!(
                        windows.iter().any(|w| w.end <= 12 && w.len() > 1),
                        "{windows:?}"
                    );
                    assert!(
                        windows.iter().any(|w| w.start >= 16 && w.len() > 1),
                        "{windows:?}"
                    );
                    assert!(
                        windows
                            .iter()
                            .filter(|w| w.contains(&13) || w.contains(&14))
                            .all(|w| w.len() == 1)
                    );
                }
            }
        }
    }

    #[tokio::test]
    async fn adaptive_merge_dense_input_releases_consumed_payload_batches() {
        let target = RecordBatch::try_from_iter([
            (
                "id",
                Arc::new(Int32Array::from_iter_values(0..257)) as arrow_array::ArrayRef,
            ),
            ("value", Arc::new(StringArray::from(vec!["original"; 257]))),
            ("other", Arc::new(Int32Array::from_iter_values(0..257))),
        ])
        .unwrap();
        let dataset = Arc::new(
            InsertBuilder::new("memory://streamed-dense")
                .execute(vec![target])
                .await
                .unwrap(),
        );
        let schema = Arc::new(Schema::new(vec![
            Field::new(ROW_ADDR, DataType::UInt64, false),
            Field::new("value", DataType::Utf8, false),
        ]));
        let cost = FragmentWriteCost::new(&dataset, &schema, &["id".into()])
            .await
            .unwrap();
        let samples = Arc::new(AtomicUsize::new(0));
        let peak = samples.clone();
        let batch_schema = schema.clone();
        let buffers = Mutex::new(Vec::<arrow_buffer::Buffer>::new());
        let payload_for = |part| {
            // Short leading rows and large values interspersed in other batches.
            let wide = "x".repeat(1024);
            StringArray::from_iter_values((0..8).map(|i| {
                if part > 0 && i % 4 == 0 {
                    wide.as_str()
                } else {
                    ""
                }
            }))
        };
        let mut batch_rows = 128;
        for part in 0..32 {
            let sample = RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(UInt64Array::from_iter_values(part * 8..part * 8 + 8)),
                    Arc::new(payload_for(part)),
                ],
            )
            .unwrap();
            batch_rows = limit_batch_rows(&sample, 2048, batch_rows).unwrap();
        }
        assert_eq!(batch_rows, 1);
        let batches = stream::iter((0..32).map(move |part| {
            let payload = payload_for(part);
            let mut buffers = buffers.lock().unwrap();
            // One reference per allocation belongs to this probe. Every other
            // reference holds the original bytes for an in-flight patch.
            buffers.push(payload.values().clone());
            let bytes: usize = buffers
                .iter()
                .filter(|b| b.strong_count() > 1)
                .map(|b| b.len())
                .sum();
            peak.fetch_max(bytes, Ordering::Relaxed);
            Ok(RecordBatch::try_new(
                batch_schema.clone(),
                vec![
                    Arc::new(UInt64Array::from_iter_values(part * 8..part * 8 + 8)),
                    Arc::new(payload),
                ],
            )?)
        }));
        let (rows, receiver) = mpsc::channel(1);
        drop(receiver);
        let sink = Arc::new(PatchSink::default());
        SortedFragments {
            dataset: &dataset,
            cost: &cost,
            rows,
            versions: (
                2,
                dataset.manifest().data_storage_format.lance_file_format(),
            ),
            budget: MergeInsertBudget {
                batch_bytes: 2048,
                sorted_source_bytes: 2048,
                fragment_partitions: 1,
            },
            batch_rows,
            diagnostics: None,
        }
        .write(
            BTreeMap::from([(0, 256)]),
            Box::pin(RecordBatchStreamAdapter::new(schema, batches)),
            &[0, 1],
            sink.clone(),
        )
        .await
        .unwrap();
        assert_eq!(sink.fragments.lock().unwrap().len(), 1);
        let peak = samples.load(Ordering::Relaxed);
        assert!(
            (2048..=6 * 2048).contains(&peak),
            "retained {peak} of {} patch bytes",
            31 * 2048
        );
    }
}
