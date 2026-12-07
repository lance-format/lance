// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::{MergeInsertJob, MergeInsertParams};
use crate::Dataset;
use crate::dataset::fragment::FileFragment;
use crate::dataset::utils::make_rowid_capture_stream;
use crate::dataset::write::{
    TargetBaseInfo, WriteParams, cleanup_data_fragments, write_fragments_internal_impl,
};
use crate::dataset::{ProjectionRequest, TakeBuilder};
use arrow_array::{RecordBatch, UInt64Array};
use arrow_schema::{DataType, Schema, SchemaRef};
use futures::{StreamExt, stream};
use lance_arrow::DataTypeExt;
use lance_core::datatypes::{OnMissing, OnTypeMismatch};
use lance_core::{Error, ROW_ADDR, ROW_CREATED_AT_VERSION, ROW_ID, Result};
use lance_io::scheduler::{ScanScheduler, SchedulerConfig};
use lance_io::stream::RecordBatchStreamAdapter;
use lance_table::format::Fragment;
use roaring::RoaringTreemap;
use std::collections::HashSet;
use std::sync::Arc;
use tokio::sync::mpsc;

pub(super) struct FragmentWriteCost {
    scheduler: Arc<ScanScheduler>,
    live_fields: HashSet<u32>,
    patch_fields: HashSet<u32>,
    carries_blob: bool,
    carried_row_bytes: Option<usize>,
    pub(super) whole_columns: bool,
}

impl FragmentWriteCost {
    pub(super) fn new(dataset: &Dataset, source: &Schema, on: &[String]) -> Result<Self> {
        let schema = dataset.schema();
        let updates_column =
            |name: &String| source.column_with_name(name).is_some() && !on.contains(name);
        let names: Vec<_> = schema
            .fields
            .iter()
            .filter(|field| updates_column(&field.name))
            .map(|field| field.name.as_str())
            .collect();
        let indices = names
            .iter()
            .map(|name| source.index_of(name))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let supplied = schema
            .project_by_schema(
                &source.project(&indices)?,
                OnMissing::Error,
                OnTypeMismatch::Error,
            )?
            .field_ids();
        // Moving a row needs all its unmodified values. An omitted child of a
        // supplied struct still lives in its original file, alongside the parent.
        let whole_columns = supplied.len() == schema.project(&names)?.field_ids().len();
        // Row IDs and creation versions are at most two nullable UInt64 values.
        let carried_row_bytes = schema
            .fields
            .iter()
            .filter(|field| !updates_column(&field.name))
            .try_fold(18usize, |sum, field| {
                sum.checked_add(fixed_row_bytes(&field.data_type())?)
            });
        Ok(Self {
            whole_columns,
            carried_row_bytes,
            scheduler: ScanScheduler::new(
                dataset.table_state.object_store.clone(),
                SchedulerConfig::max_bandwidth(&dataset.table_state.object_store),
            ),
            patch_fields: supplied.into_iter().map(|id| id as u32).collect(),
            live_fields: schema.field_ids().into_iter().map(|id| id as u32).collect(),
            // A descriptor's page size cannot bound the cost of copying its managed payload.
            carries_blob: schema.fields_pre_order().any(|field| field.is_blob()),
        })
    }

    /// The number of matched rows to take at once when moving them is cheaper.
    pub(super) async fn sparse_batch_size(
        &self,
        fragment: &FileFragment,
        matched: usize,
        batch_bytes: usize,
    ) -> Result<Option<usize>> {
        let Some(rows) = fragment.metadata().physical_rows else {
            return Ok(None);
        };
        if self.carries_blob || !self.whole_columns || matched == 0 || matched >= rows {
            return Ok(None);
        }
        let stats = fragment
            .storage_stats_with(fragment.dataset().schema(), self.scheduler.clone())
            .await?;
        let mut total = 0u128;
        let mut patch = 0u128;
        for (id, bytes) in stats {
            if self.live_fields.contains(&id) {
                total += u128::from(bytes);
                if self.patch_fields.contains(&id) {
                    patch += u128::from(bytes);
                }
            }
        }
        // Disk bytes do not bound the decoded values of the particular rows
        // gathered by a take.
        let rows_per_take = self.carried_row_bytes.map_or(1, |bytes| {
            (batch_bytes / bytes).clamp(1, super::INDEXED_JOIN_BATCH_ROWS)
        });
        // Each separate take misses the opportunity to coalesce its reads with
        // the previous take. The I/O scheduler trades one additional request
        // for gaps up to the store's configured block size.
        let extra_takes = matched.div_ceil(rows_per_take) - 1;
        let request_cost =
            extra_takes as u128 * fragment.dataset().table_state.object_store.block_size() as u128;
        let patch_bytes_after_requests = patch.saturating_sub(request_cost);
        Ok(
            ((matched as u128) * total < (rows as u128) * patch_bytes_after_requests)
                .then_some(rows_per_take),
        )
    }
}

/// Upper bound per decoded value, including a validity byte at each level.
pub(super) fn fixed_row_bytes(ty: &DataType) -> Option<usize> {
    let bytes = match ty {
        DataType::Null | DataType::Boolean => 1,
        DataType::Struct(fields) => fields.iter().try_fold(0usize, |sum, field| {
            sum.checked_add(fixed_row_bytes(field.data_type())?)
        })?,
        DataType::FixedSizeList(child, size) => {
            fixed_row_bytes(child.data_type())?.checked_mul(usize::try_from(*size).ok()?)?
        }
        other => other.byte_width_opt()?,
    };
    bytes.checked_add(1)
}

#[derive(Debug, Default)]
pub(super) struct MovedRows {
    pub addresses: RoaringTreemap,
    pub fields_modified: Vec<u32>,
    pub updated: Vec<Fragment>,
    pub removed: Vec<u64>,
    pub new_fragments: Vec<Fragment>,
}

/// Write all sparse source fragments through one data stream, so a single
/// matched row in each of many fragments still produces full-sized files.
pub(super) async fn write_sparse_rows(
    dataset: Arc<Dataset>,
    params: &MergeInsertParams,
    write_params: &WriteParams,
    target_bases: Option<Vec<TargetBaseInfo>>,
    mut receiver: mpsc::Receiver<RecordBatch>,
) -> Result<MovedRows> {
    let Some(first) = receiver.recv().await else {
        return Ok(MovedRows::default());
    };
    let source = first.schema();
    let written_fields: Vec<_> = dataset
        .schema()
        .fields
        .iter()
        .filter(|f| source.column_with_name(&f.name).is_some())
        .map(|f| f.name.as_str())
        .collect();
    let fields_modified = dataset
        .schema()
        .project(&written_fields)?
        .field_ids()
        .into_iter()
        .map(|id| id as u32)
        .collect();
    let stable = dataset.manifest().uses_stable_row_ids();
    let spill_budget = params.carried_lineage_spill_budget(&dataset)?;
    let mut omitted: Vec<_> = dataset
        .schema()
        .fields
        .iter()
        .filter(|field| source.column_with_name(&field.name).is_none())
        .map(|field| field.name.as_str())
        .collect();
    omitted.push(ROW_ID);
    if spill_budget.is_some() {
        omitted.push(ROW_CREATED_AT_VERSION);
    }
    let projection = Arc::new(
        ProjectionRequest::try_from_columns(omitted, dataset.schema())?
            .into_projection_plan(dataset.clone())?,
    );
    let take_schema = projection.output_schema()?;
    let mut output_fields = Vec::new();
    let mut columns = Vec::new();
    for name in dataset
        .schema()
        .fields
        .iter()
        .map(|f| f.name.as_str())
        .chain(std::iter::once(ROW_ID))
        .chain(spill_budget.map(|_| ROW_CREATED_AT_VERSION))
    {
        if let Ok(i) = source.index_of(name) {
            output_fields.push(source.fields()[i].clone());
            columns.push((true, i));
        } else {
            let i = take_schema.index_of(name)?;
            output_fields.push(take_schema.fields()[i].clone());
            columns.push((false, i));
        }
    }
    let out_schema: SchemaRef = Arc::new(Schema::new(output_fields));
    let batches = stream::once(async { first })
        .chain(stream::unfold(receiver, |mut rx| async move {
            rx.recv().await.map(|batch| (batch, rx))
        }));
    let addresses = Arc::new(std::sync::Mutex::new(RoaringTreemap::new()));
    let wide = batches.then({
        let dataset = dataset.clone();
        let out_schema = out_schema.clone();
        let addresses = addresses.clone();
        move |batch| {
            let take = projection.clone();
            let dataset = dataset.clone();
            let out_schema = out_schema.clone();
            let addresses = addresses.clone();
            let columns = columns.clone();
            async move {
                let addrs = batch[ROW_ADDR]
                    .as_any()
                    .downcast_ref::<UInt64Array>()
                    .ok_or_else(|| Error::internal("adaptive MERGE requires UInt64 row addresses"))?
                    .values()
                    .to_vec();
                addresses.lock().unwrap().extend(addrs.iter().copied());
                let carried = TakeBuilder::try_new_from_addresses(dataset, addrs, take)?
                    .execute()
                    .await?;
                if carried.num_rows() != batch.num_rows() {
                    return Err(Error::internal(
                        "adaptive MERGE could not read every matched row at its pinned address",
                    ));
                }
                let arrays = columns
                    .iter()
                    .map(|&(from_source, i)| {
                        if from_source {
                            batch.column(i)
                        } else {
                            carried.column(i)
                        }
                        .clone()
                    })
                    .collect();
                Ok(RecordBatch::try_new(out_schema, arrays)?)
            }
        }
    });
    let wide = Box::pin(RecordBatchStreamAdapter::new(out_schema, wide));
    let (stream, lineage) = make_rowid_capture_stream(wide, stable)?;
    let (mut new_fragments, _) = write_fragments_internal_impl(
        params.write_version(&dataset),
        Some(&dataset),
        dataset.table_state.object_store.clone(),
        &dataset.table_state.base,
        dataset.schema().clone(),
        stream,
        write_params.clone(),
        target_bases.clone(),
        None,
        None,
        false,
        false,
        None,
        None,
    )
    .await?;
    let captured = lineage.try_recv();
    let result = async {
        let captured = captured.map_err(|err| {
            Error::internal(format!("adaptive MERGE row lineage is incomplete: {err}"))
        })?;
        if let Some(ids) = captured.row_id_sequence() {
            super::exec::FullSchemaMergeInsertExec::place_updated_lineage(
                &dataset,
                &mut new_fragments,
                ids,
                captured.created_at_sequence(),
                spill_budget,
            )
            .await?;
        }
        let addresses = Arc::try_unwrap(addresses).unwrap().into_inner().unwrap();
        let (updated, removed) = MergeInsertJob::apply_deletions(&dataset, &addresses).await?;
        Ok((addresses, updated, removed))
    }
    .await;
    match result {
        Ok((addresses, updated, removed)) => Ok(MovedRows {
            addresses,
            fields_modified,
            updated,
            removed,
            new_fragments,
        }),
        Err(err) => {
            cleanup_data_fragments(
                &dataset.table_state.object_store,
                &dataset.table_state.base,
                target_bases.as_deref(),
                &new_fragments,
            )
            .await;
            Err(err)
        }
    }
}
