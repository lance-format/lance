// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use arrow_array::{Array, UInt64Array};
use arrow_schema::Schema as ArrowSchema;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::prelude::Expr;
use futures::StreamExt;
use lance_core::ROW_ADDR;
use lance_core::utils::address::RowAddress;
use lance_datafusion::exec::{LanceExecutionOptions, new_session_context};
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
    UncommittedUpdate, UpdateJob, UpdatePlan, UpdateResult, WriteParams,
};
use crate::Dataset;
use crate::dataset::blob::field_contains_blob_v2;
use crate::dataset::transaction::UpdateMode::RewriteColumns;
use crate::dataset::transaction::{Operation, Transaction, UpdatedFragmentOffsets};

const PATCH_READ_WRITE_FACTOR: u128 = 2;
const MIN_ROWS_FOR_FILTER_SAMPLE: usize = 1_000_000;
const FILTER_SAMPLE_ROWS: usize = 8192;
const MIN_FILTER_SAMPLE_MATCHES: u64 = 16;

enum Strategy {
    NoMatches,
    Rows(Option<RowAddrTreeMap>),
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
        let selected_rows = if self.replay.check(&self.job.dataset).await? {
            None
        } else {
            match select(&self.job).await? {
                Strategy::NoMatches => return Ok(PreparedUpdate::NoMatches),
                Strategy::Rows(selection) => selection,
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
            .execute_rows(plan, spill_budget, selected_rows)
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
                let transaction = Transaction::new(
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
                    None,
                );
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

async fn select(job: &UpdateJob) -> Result<Strategy> {
    let dataset = &job.dataset;
    let paths = job.updates.keys().collect::<Vec<_>>();
    let [path] = paths.as_slice() else {
        return Ok(Strategy::Rows(None));
    };
    let [name] = path.as_slice() else {
        return Ok(Strategy::Rows(None));
    };
    if !can_patch_field_name(name) {
        return Ok(Strategy::Rows(None));
    }
    let Some(field) = dataset
        .schema()
        .fields
        .iter()
        .find(|field| &field.name == name)
    else {
        return Ok(Strategy::Rows(None));
    };
    let Some(width) = narrow_scalar_width(&field.data_type()) else {
        return Ok(Strategy::Rows(None));
    };
    if !dataset.schema().fields.iter().any(wide_omitted_field)
        || !can_patch(dataset, job.write_version)
        || job.deletion_options != DeletionWriteOptions::default()
    {
        return Ok(Strategy::Rows(None));
    }
    let execution_options = merge_insert_execution_options();
    if execution_options.max_temp_directory_size() == 0 {
        return Ok(Strategy::Rows(None));
    }

    let mut counts = Vec::new();
    let selection = if let Some(condition) = &job.condition {
        if condition.is_volatile() || sparse_filter_sample(job, condition).await {
            return Ok(Strategy::Rows(None));
        }
        let mut scanner = job.scan();
        scanner
            .with_row_address()
            .project_with_schema(&LanceSchema::default())?
            .filter_expr(condition.clone());
        let mut stream = scanner
            .try_into_dfstream(scanner.execution_options())
            .await?;
        let mut selected = RowAddrTreeMap::new();
        while let Some(batch) = stream.next().await {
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
                return Ok(Strategy::Rows(None));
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
        return Ok(Strategy::Rows(selection));
    }
    let prices = estimate_write_bytes(dataset, &counts, &[field.id].into(), width).await?;
    if prices.is_some_and(|(patch, moved)| patch > 0 && moved >= PATCH_READ_WRITE_FACTOR * patch) {
        let plan = UpdatePlan::try_new_with_projection(dataset, &job.updates, true)?;
        // SET is compiled against the logical Blob V2 layout. The row writer
        // converts descriptors before evaluating expressions that read blobs.
        if plan.scan_schema.fields.iter().any(field_contains_blob_v2) {
            return Ok(Strategy::Rows(selection));
        }
        Ok(Strategy::Columns {
            plan,
            selection,
            count,
            execution_options,
        })
    } else {
        Ok(Strategy::Rows(selection))
    }
}

/// A small sample from the start, middle and end can send sparse filters
/// straight to the original row scan.
/// The sample only chooses a strategy. The update evaluates the full predicate
/// on the pinned snapshot before choosing any rows to change.
async fn sparse_filter_sample(job: &UpdateJob, condition: &Expr) -> bool {
    let dataset = &job.dataset;
    let physical_rows = dataset
        .fragments()
        .iter()
        .filter_map(|fragment| fragment.physical_rows)
        .sum::<usize>();
    if physical_rows < MIN_ROWS_FOR_FILTER_SAMPLE
        || !condition.column_refs().into_iter().all(|column| {
            dataset
                .schema()
                .field(&column.name)
                .is_some_and(|field| narrow_scalar_width(&field.data_type()).is_some())
        })
    {
        return false;
    }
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
