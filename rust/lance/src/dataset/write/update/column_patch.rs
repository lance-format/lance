// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use arrow_array::{Array, RecordBatch, UInt64Array};
use arrow_schema::{Schema as ArrowSchema, SchemaRef};
use datafusion::datasource::memory::MemorySourceConfig;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{ExecutionPlan, SendableRecordBatchStream};
use datafusion::prelude::Expr;
use futures::StreamExt;
use lance_core::datatypes::Projection;
use lance_core::utils::address::RowAddress;
use lance_core::{ROW_ADDR, ROW_ID};
use lance_datafusion::exec::{LanceExecutionOptions, execute_plan, new_session_context};
use lance_select::RowAddrSelection;
use lance_table::format::Fragment;

use super::super::column_patch::{
    PatchReplay, can_patch, can_patch_field_name, narrow_scalar_width, wide_omitted_field,
};
use super::super::merge_insert::{
    MergeInsertJob, PatchedFragments, adaptive::estimate_write_bytes,
    merge_insert_execution_options,
};
use super::{
    CommitBuilder, DeletionWriteOptions, Error, LanceSchema, Result, RetryExecutor, RowAddrTreeMap,
    RowInput, UncommittedUpdate, UpdateJob, UpdatePlan, UpdateResult, WriteParams,
};
use crate::Dataset;
use crate::dataset::blob::field_contains_blob_v2;
use crate::dataset::transaction::UpdateMode::RewriteColumns;
use crate::dataset::transaction::{Operation, TransactionBuilder, UpdatedFragmentOffsets};

mod lookahead;
use lookahead::SparseLookahead;

const PATCH_READ_WRITE_FACTOR: u128 = 2;
const MIN_ROWS_FOR_FILTER_SAMPLE: usize = 1_000_000;
const FILTER_SAMPLE_ROWS: usize = 8192;
const MIN_FILTER_SAMPLE_MATCHES: u64 = 16;
const MAX_RETAINED_MATCH_ROWS: usize = 16_384;
const MAX_RETAINED_MATCH_BYTES: usize = 8 * 1024 * 1024;

enum Strategy {
    NoMatches,
    Rows(RowInput),
    Columns {
        plan: UpdatePlan,
        selection: Option<RowAddrTreeMap>,
        count: u64,
        execution_options: LanceExecutionOptions,
    },
}

/// Owns patch publication and its replay guard for one committed update.
#[derive(Clone)]
pub(super) struct CommittingUpdate {
    job: UpdateJob,
    replay: Arc<PatchReplay>,
}

impl CommittingUpdate {
    pub(super) fn new(job: UpdateJob) -> Self {
        Self {
            job,
            replay: Arc::default(),
        }
    }
}

pub(super) enum PreparedUpdate {
    NoMatches,
    Rows(UncommittedUpdate),
    Columns {
        updated_fragments: Vec<Fragment>,
        fields_modified: Vec<u32>,
        matched_offsets: UpdatedFragmentOffsets,
        rows_updated: u64,
    },
}

impl RetryExecutor<Dataset> for CommittingUpdate {
    type Data = PreparedUpdate;
    type Result = UpdateResult;

    async fn execute_impl(&self) -> Result<Self::Data> {
        let (plan, spill_budget) = self.job.plan_row_rewrite()?;
        let input = if self.replay.check(&self.job.dataset).await? {
            RowInput::Filter
        } else {
            match select(&self.job, &plan).await? {
                Strategy::NoMatches => return Ok(PreparedUpdate::NoMatches),
                Strategy::Rows(input) => input,
                Strategy::Columns {
                    plan,
                    selection,
                    count,
                    execution_options,
                } => {
                    return execute(&self.job, plan, selection, count, execution_options).await;
                }
            }
        };
        self.job
            .clone()
            .execute_rows(plan, spill_budget, input)
            .await
            .map(PreparedUpdate::Rows)
    }

    async fn commit(&self, dataset: Arc<Dataset>, data: Self::Data) -> Result<Self::Result> {
        match data {
            PreparedUpdate::NoMatches => Ok(UpdateResult {
                new_dataset: dataset,
                rows_updated: 0,
            }),
            PreparedUpdate::Rows(rows) => self.job.commit_impl(dataset, rows).await,
            PreparedUpdate::Columns {
                updated_fragments,
                fields_modified,
                matched_offsets,
                rows_updated,
            } => {
                let transaction = TransactionBuilder::new(
                    dataset.version_id(),
                    Operation::Update {
                        removed_fragment_ids: vec![],
                        updated_fragments,
                        new_fragments: vec![],
                        fields_modified,
                        mem_wal_dir_id: None,
                        compacted_sstables: vec![],
                        fields_for_preserving_frag_bitmap: vec![],
                        update_mode: Some(RewriteColumns),
                        inserted_rows_filter: None,
                        updated_fragment_offsets: Some(matched_offsets),
                    },
                )
                .transaction_properties(self.job.transaction_properties.clone())
                .build();
                let new_dataset = self
                    .replay
                    .commit(
                        dataset.clone(),
                        CommitBuilder::new(dataset).with_inserted_row_count(0),
                        transaction,
                    )
                    .await?;
                Ok(UpdateResult {
                    new_dataset: Arc::new(new_dataset),
                    rows_updated,
                })
            }
        }
    }

    fn update_dataset(&mut self, dataset: Arc<Dataset>) {
        self.job.dataset = dataset;
    }
}

async fn select(job: &UpdateJob, row_plan: &UpdatePlan) -> Result<Strategy> {
    let dataset = &job.dataset;
    let paths = job.updates.keys().collect::<Vec<_>>();
    let [path] = paths.as_slice() else {
        return Ok(Strategy::Rows(RowInput::Filter));
    };
    let [name] = path.as_slice() else {
        return Ok(Strategy::Rows(RowInput::Filter));
    };
    if !can_patch_field_name(name) {
        return Ok(Strategy::Rows(RowInput::Filter));
    }
    let Some(field) = dataset
        .schema()
        .fields
        .iter()
        .find(|field| &field.name == name)
    else {
        return Ok(Strategy::Rows(RowInput::Filter));
    };
    let Some(width) = narrow_scalar_width(&field.data_type()) else {
        return Ok(Strategy::Rows(RowInput::Filter));
    };
    if !dataset.schema().fields.iter().any(wide_omitted_field)
        || !can_patch(dataset, job.write_version)
        || job.deletion_options != DeletionWriteOptions::default()
    {
        return Ok(Strategy::Rows(RowInput::Filter));
    }
    let execution_options = merge_insert_execution_options();
    if execution_options.max_temp_directory_size() == 0 {
        return Ok(Strategy::Rows(RowInput::Filter));
    }

    let mut counts = Vec::new();
    let mut retained = None;
    let mut lookahead = None;
    let selection = if let Some(condition) = &job.condition {
        if condition.is_volatile() {
            return Ok(Strategy::Rows(RowInput::Filter));
        }
        let projection = if can_sample_filter(dataset, condition) {
            let reusable = reusable_projection(dataset, row_plan, condition);
            if reusable.is_none() && sparse_filter_sample(job, condition).await {
                return Ok(Strategy::Rows(RowInput::Filter));
            }
            reusable
        } else {
            None
        };
        let mut scanner = job.scan();
        if projection.is_some() {
            scanner.with_row_id();
        }
        scanner
            .with_row_address()
            .project_with_schema(projection.as_ref().unwrap_or(&LanceSchema::default()))?
            .filter_expr(condition.clone());
        let mut stream = scanner
            .try_into_dfstream(scanner.execution_options())
            .await?;
        if projection.is_some() {
            let schema = stream.schema();
            lookahead = SparseLookahead::try_new(job, row_plan, schema.clone());
            retained = Some(RetainedMatches::new(schema));
        }
        let mut selected = RowAddrTreeMap::new();
        while let Some(batch) = lookahead::next_match(&mut lookahead, &mut stream).await {
            let batch = batch?;
            let addresses = batch
                .column_by_name(ROW_ADDR)
                .and_then(|column| column.as_any().downcast_ref::<UInt64Array>())
                .ok_or_else(|| Error::internal("Update match scan did not return row addresses"))?;
            if addresses.null_count() != 0 {
                return Err(Error::internal(
                    "Update match scan returned a null row address",
                ));
            }
            selected.extend(addresses.values().iter().copied());
            if retained
                .as_mut()
                .is_some_and(|matches| !matches.retain(&batch, addresses))
            {
                retained = None;
                lookahead = None;
            } else if let (Some(matches), Some(gather)) = (&retained, &mut lookahead)
                && !gather.accept_matches(dataset, &selected, matches)
            {
                lookahead = None;
            }
        }
        for (&fragment, selection) in selected.iter() {
            let RowAddrSelection::Partial(offsets) = selection else {
                return Err(Error::internal(
                    "Update match scan returned unbounded offsets",
                ));
            };
            counts.push((fragment, offsets.len() as usize));
        }
        Some(selected)
    } else {
        for fragment in dataset.fragments().iter() {
            let Some(rows) = fragment.num_rows() else {
                return Ok(Strategy::Rows(RowInput::Filter));
            };
            if rows > 0 {
                counts.push((fragment.id as u32, rows));
            }
        }
        None
    };
    let count = counts.iter().map(|(_, count)| *count as u64).sum();
    if count == 0 {
        return Ok(Strategy::NoMatches);
    }

    // Price both the replacement file and its full-fragment read on partial
    // coverage. The matched-row write estimate alone must cover both.
    if file_size_cost_bounds(dataset, &counts, width)
        .is_some_and(|(patch, moved)| moved < PATCH_READ_WRITE_FACTOR * patch)
    {
        return row_strategy(job, row_plan, selection, retained, lookahead);
    }
    let prices = estimate_write_bytes(dataset, &counts, &[field.id].into(), width).await?;
    if prices.is_some_and(|(patch, moved)| patch > 0 && moved >= PATCH_READ_WRITE_FACTOR * patch) {
        let plan = UpdatePlan::try_new_with_projection(dataset, &job.updates, true)?;
        // SET is compiled against the logical Blob V2 layout. The row writer
        // converts descriptors before evaluating expressions that read blobs.
        if plan.scan_schema.fields.iter().any(field_contains_blob_v2) {
            return row_strategy(job, row_plan, selection, retained, lookahead);
        }
        Ok(Strategy::Columns {
            plan,
            selection,
            count,
            execution_options,
        })
    } else {
        row_strategy(job, row_plan, selection, retained, lookahead)
    }
}

fn reusable_projection(
    dataset: &Dataset,
    row_plan: &UpdatePlan,
    condition: &Expr,
) -> Option<LanceSchema> {
    if dataset.manifest.uses_stable_row_ids()
        || dataset
            .schema()
            .fields_pre_order()
            .any(|field| field.is_blob() || field.is_blob_v2())
    {
        return None;
    }
    let columns = condition.column_refs();
    let mut projection = row_plan.scan_schema.clone();
    projection
        .fields
        .retain(|field| columns.iter().any(|column| column.name == field.name));
    (!projection.fields.is_empty() && projection.fields.len() == columns.len())
        .then_some(projection)
}

struct RetainedMatches {
    schema: SchemaRef,
    batches: Vec<RecordBatch>,
    rows: usize,
    bytes: usize,
    last_address: Option<u64>,
}

impl RetainedMatches {
    fn new(schema: SchemaRef) -> Self {
        Self {
            schema,
            batches: Vec::new(),
            rows: 0,
            bytes: 0,
            last_address: None,
        }
    }

    fn retain(&mut self, batch: &RecordBatch, addresses: &UInt64Array) -> bool {
        let Some(&first) = addresses.values().first() else {
            return true;
        };
        let rows = self.rows.saturating_add(batch.num_rows());
        let bytes = self.bytes.saturating_add(batch.get_array_memory_size());
        if rows > MAX_RETAINED_MATCH_ROWS || bytes > MAX_RETAINED_MATCH_BYTES {
            return false;
        }
        // Address-style row-ID capture requires strictly increasing IDs.
        let row_ids = batch
            .column_by_name(ROW_ID)
            .and_then(|array| array.as_any().downcast_ref::<UInt64Array>());
        if !row_ids.is_some_and(|ids| ids.null_count() == 0 && ids.values() == addresses.values())
            || self.last_address.is_some_and(|last| last >= first)
            || addresses.values().windows(2).any(|pair| pair[0] >= pair[1])
        {
            return false;
        }
        self.rows = rows;
        self.bytes = bytes;
        self.last_address = addresses.values().last().copied();
        self.batches.push(batch.clone());
        true
    }
}

fn row_strategy(
    job: &UpdateJob,
    row_plan: &UpdatePlan,
    selection: Option<RowAddrTreeMap>,
    retained: Option<RetainedMatches>,
    lookahead: Option<SparseLookahead>,
) -> Result<Strategy> {
    let Some(retained) = retained else {
        return Ok(Strategy::Rows(
            selection.map_or(RowInput::Filter, RowInput::Selection),
        ));
    };
    if let Some(stream) = lookahead.and_then(|lookahead| lookahead.finish(&retained)) {
        return Ok(Strategy::Rows(RowInput::Prepared(stream)));
    }
    let input = MemorySourceConfig::try_new_exec(&[retained.batches], retained.schema, None)?;
    let stream = RowGather::try_new(job, row_plan, input)?.execute()?;
    Ok(Strategy::Rows(RowInput::Prepared(stream)))
}

struct RowGather {
    plan: Arc<dyn ExecutionPlan>,
    schema: SchemaRef,
    indices: Vec<usize>,
    options: LanceExecutionOptions,
}

impl RowGather {
    fn try_new(
        job: &UpdateJob,
        row_plan: &UpdatePlan,
        input: Arc<dyn ExecutionPlan>,
    ) -> Result<Self> {
        let projection =
            Projection::from_schema(job.dataset.clone(), &row_plan.scan_schema)?.with_row_id();
        let scanner = job.scan();
        let gather = scanner.take_current(input, projection)?;
        let gathered_schema = gather.schema();
        // Restore the row writer's schema and keep only the identity it captures.
        let data_schema = ArrowSchema::from(&row_plan.scan_schema);
        let mut fields = data_schema.fields().to_vec();
        fields.push(gathered_schema.field_with_name(ROW_ID)?.clone().into());
        let schema = Arc::new(ArrowSchema::new_with_metadata(
            fields,
            data_schema.metadata().clone(),
        ));
        let indices = schema
            .fields()
            .iter()
            .map(|field| gathered_schema.index_of(field.name()))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(Self {
            plan: gather,
            schema,
            indices,
            options: scanner.execution_options(),
        })
    }

    fn execute(self) -> Result<SendableRecordBatchStream> {
        let schema = self.schema.clone();
        let stream = execute_plan(self.plan, self.options)?.map(move |batch| {
            let batch = batch?;
            let columns = self
                .indices
                .iter()
                .map(|&idx| batch.column(idx).clone())
                .collect();
            Ok(RecordBatch::try_new(schema.clone(), columns)?)
        });
        Ok(Box::pin(RecordBatchStreamAdapter::new(self.schema, stream)))
    }
}

fn can_sample_filter(dataset: &Dataset, condition: &Expr) -> bool {
    let physical_rows = dataset
        .fragments()
        .iter()
        .filter_map(|fragment| fragment.physical_rows)
        .sum::<usize>();
    physical_rows >= MIN_ROWS_FOR_FILTER_SAMPLE
        && condition.column_refs().into_iter().all(|column| {
            dataset
                .schema()
                .field(&column.name)
                .is_some_and(|field| narrow_scalar_width(&field.data_type()).is_some())
        })
}

/// A small sample from the start, middle and end can send sparse filters
/// straight to the original row scan.
/// The sample only chooses a strategy. The update evaluates the full predicate
/// on the pinned snapshot before choosing any rows to change.
async fn sparse_filter_sample(job: &UpdateJob, condition: &Expr) -> bool {
    let dataset = &job.dataset;
    let fragments = dataset.fragments();
    let mut sampled_fragments = Vec::with_capacity(3);
    let mut sampled_rows = 0;
    let mut sample = RowAddrTreeMap::new();
    for (position, fragment) in [
        fragments.first(),
        fragments.get(fragments.len() / 2),
        fragments.last(),
    ]
    .into_iter()
    .flatten()
    .enumerate()
    {
        let Some(rows) = fragment
            .physical_rows
            .filter(|rows| *rows >= FILTER_SAMPLE_ROWS)
        else {
            continue;
        };
        let offset = (rows - FILTER_SAMPLE_ROWS) * position / 2;
        let start = u64::from(RowAddress::new_from_parts(
            fragment.id as u32,
            offset as u32,
        ));
        sampled_rows += sample.insert_range(start..start + FILTER_SAMPLE_ROWS as u64);
        sampled_fragments.push(fragment.clone());
    }
    if sampled_rows == 0 {
        return false;
    }
    sampled_fragments.dedup_by_key(|fragment| fragment.id);

    let mut scanner = job.scan();
    if scanner
        .project_with_schema(&LanceSchema::default())
        .is_err()
    {
        return true;
    }
    scanner
        .with_row_address()
        .with_fragments(sampled_fragments)
        .with_physical_row_addr_prefilter(sample)
        .filter_expr(condition.clone());
    // A failed sample leaves the original update responsible for evaluating the predicate.
    scanner.count_rows().await.unwrap_or_default() * (FILTER_SAMPLE_ROWS as u64)
        < MIN_FILTER_SAMPLE_MATCHES * sampled_rows
}

/// Bound the write estimates with manifest sizes before reading column metadata.
/// Total file size bounds stored column bytes from above. The scalar width
/// gives the same replacement-byte floor used by the detailed estimate.
fn file_size_cost_bounds(
    dataset: &crate::Dataset,
    counts: &[(u32, usize)],
    width: usize,
) -> Option<(u128, u128)> {
    counts
        .iter()
        .try_fold((0, 0), |(patch, moved), &(id, matched)| {
            let fragment = dataset.manifest.find_present_fragment(u64::from(id))?;
            let physical_rows = fragment.physical_rows.filter(|rows| *rows > 0)? as u128;
            let bytes = fragment
                .referenced_lance_files()
                .try_fold(0, |total, file| {
                    Some(total + u128::from(file.file_size_bytes.get()?.get()))
                })?;
            Some((
                patch + physical_rows * width as u128,
                moved + bytes * matched as u128 / physical_rows,
            ))
        })
}

async fn execute(
    job: &UpdateJob,
    plan: UpdatePlan,
    selection: Option<RowAddrTreeMap>,
    count: u64,
    execution_options: LanceExecutionOptions,
) -> Result<PreparedUpdate> {
    let mut scanner = job.scan();
    scanner
        .with_row_address()
        .project_with_schema(&plan.scan_schema)?;
    if let Some(selection) = selection {
        scanner.with_physical_row_addr_prefilter(selection);
    }
    let stream = scanner
        .try_into_dfstream(scanner.execution_options())
        .await?;
    let input_schema = stream.schema();
    let address = Arc::new(
        input_schema
            .field_with_name(ROW_ADDR)?
            .clone()
            .with_nullable(false),
    );
    let fields = job
        .dataset
        .schema()
        .fields
        .iter()
        .filter(|field| plan.updates.contains_key(&field.name))
        .map(|field| Arc::new(arrow_schema::Field::from(field)))
        .chain(std::iter::once(address))
        .collect::<Vec<_>>();
    let output_schema = Arc::new(ArrowSchema::new(fields));
    let schema = output_schema.clone();
    let stream = stream.map(move |batch| {
        UpdateJob::apply_updates(batch?, &plan.updates, &plan.blob_columns, &schema)
    });
    let stream = Box::pin(RecordBatchStreamAdapter::new(output_schema, stream));

    let session = new_session_context(&execution_options);
    let PatchedFragments {
        updated_fragments,
        fields_modified,
        matched_offsets,
        ..
    } = MergeInsertJob::update_fragments(
        job.dataset.clone(),
        stream,
        None,
        &session,
        &execution_options,
        (
            job.dataset.version_id().saturating_add(1),
            job.write_version,
        ),
        &[],
        Arc::new(WriteParams::default()),
        false,
    )
    .await?;
    Ok(PreparedUpdate::Columns {
        updated_fragments,
        fields_modified,
        matched_offsets,
        rows_updated: count,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    use arrow_array::cast::AsArray;
    use arrow_array::types::{Float32Type, Int32Type};
    use arrow_array::{FixedSizeListArray, Int32Array, RecordBatchIterator};
    use arrow_schema::{DataType, Field};
    use lance_file::version::LanceFileVersion;

    use crate::dataset::UpdateBuilder;

    #[tokio::test]
    async fn sparse_rewrite_reuses_matches_and_prices_dense_tail() {
        const ROWS: i32 = 1_000_000;
        const VECTOR_WIDTH: i32 = 32;
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, true),
            Field::new("key", DataType::Int32, false),
            Field::new("flag", DataType::Int32, false),
            Field::new(
                "vector",
                DataType::FixedSizeList(
                    Arc::new(Field::new("item", DataType::Float32, true)),
                    VECTOR_WIDTH,
                ),
                false,
            ),
        ]));
        let batch_schema = schema.clone();
        let batches = (0..ROWS).step_by(10_000).map(move |start| {
            let keys = start..start + 10_000;
            let ids = Int32Array::from_iter(keys.clone().map(|id| (id % 1979 != 0).then_some(id)));
            let vectors = FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
                keys.clone()
                    .map(|id| Some((0..VECTOR_WIDTH).map(move |dim| Some((id + dim) as f32)))),
                VECTOR_WIDTH,
            );
            RecordBatch::try_new(
                batch_schema.clone(),
                vec![
                    Arc::new(ids),
                    Arc::new(Int32Array::from_iter_values(keys)),
                    Arc::new(Int32Array::from(vec![-1; 10_000])),
                    Arc::new(vectors),
                ],
            )
        });
        let dir = tempfile::tempdir().unwrap();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new(batches, schema),
            dir.path().to_str().unwrap(),
            Some(WriteParams {
                data_storage_version: Some(LanceFileVersion::V2_2),
                max_rows_per_file: 100_000,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        dataset.delete("key IN (1, 500001)").await.unwrap();
        let dataset = Arc::new(dataset);
        let build = |condition| {
            UpdateBuilder::new(dataset.clone())
                .update_where(condition)
                .unwrap()
                .set("flag", "id * 3")
                .unwrap()
                .build()
                .unwrap()
        };

        let sparse = build("id % 1000 = 1");
        let plan = sparse.plan_row_rewrite().unwrap().0;
        assert!(matches!(
            select(&sparse, &plan).await.unwrap(),
            Strategy::Rows(RowInput::Prepared(_))
        ));
        let updated = sparse.execute().await.unwrap();
        let result = updated
            .new_dataset
            .scan()
            .project(&["key", "id", "flag", "vector"])
            .unwrap()
            .filter("flag != -1")
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        let expected: std::collections::BTreeSet<_> = (1..ROWS)
            .step_by(1000)
            .filter(|&id| id % 1979 != 0 && id != 1 && id != 500001)
            .collect();
        let keys = result["key"].as_primitive::<Int32Type>();
        assert_eq!(updated.rows_updated as usize, expected.len());
        assert_eq!(result.num_rows(), expected.len());
        assert_eq!(
            keys.values()
                .iter()
                .copied()
                .collect::<std::collections::BTreeSet<_>>(),
            expected
        );
        let ids = result["id"].as_primitive::<Int32Type>();
        let flags = result["flag"].as_primitive::<Int32Type>();
        for (row, &key) in keys.values().iter().enumerate() {
            assert!(!ids.is_null(row));
            assert_eq!(ids.value(row), key);
            assert_eq!(flags.value(row), key * 3);
            let vector = result["vector"].as_fixed_size_list().value(row);
            assert!(
                vector
                    .as_primitive::<Float32Type>()
                    .values()
                    .iter()
                    .enumerate()
                    .all(|(dim, &value)| value == (key + dim as i32) as f32)
            );
        }

        let overflow = build("id % 50 = 1");
        let plan = overflow.plan_row_rewrite().unwrap().0;
        assert!(matches!(
            select(&overflow, &plan).await.unwrap(),
            Strategy::Rows(RowInput::Selection(_))
        ));

        let skew = build("id % 1000 < 1 + (id - id % 750000)");
        let plan = skew.plan_row_rewrite().unwrap().0;
        assert!(matches!(
            select(&skew, &plan).await.unwrap(),
            Strategy::Columns { .. }
        ));

        let empty = build("id < 0");
        let plan = empty.plan_row_rewrite().unwrap().0;
        assert!(matches!(
            select(&empty, &plan).await.unwrap(),
            Strategy::NoMatches
        ));
    }

    #[test]
    fn retained_match_budget_charges_sliced_arrow_buffers() {
        let addresses = UInt64Array::from_iter_values(0..(MAX_RETAINED_MATCH_BYTES / 8) as u64);
        let addresses = addresses.slice(0, 1);
        let batch = RecordBatch::try_from_iter([
            (
                ROW_ADDR,
                Arc::new(addresses.clone()) as arrow_array::ArrayRef,
            ),
            (ROW_ID, Arc::new(addresses.clone()) as arrow_array::ArrayRef),
        ])
        .unwrap();
        assert!(batch.get_array_memory_size() > MAX_RETAINED_MATCH_BYTES);
        assert!(!RetainedMatches::new(batch.schema()).retain(&batch, &addresses));
    }
}
