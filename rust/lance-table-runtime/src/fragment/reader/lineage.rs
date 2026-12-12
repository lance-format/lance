// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Read spilled system columns for sparse physical fragment reads.

use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::UInt64Type;
use arrow_array::{Array, UInt64Array};
use arrow_schema::Field as ArrowField;
use futures::future::try_join_all;
use futures::{FutureExt, StreamExt, stream, try_join};
use lance_arrow::RecordBatchExt;
use lance_core::datatypes::FieldId;
use lance_core::{
    Error, ROW_CREATED_AT_VERSION_FIELD, ROW_ID_FIELD, ROW_LAST_UPDATED_AT_VERSION_FIELD, Result,
};
use lance_encoding::decoder::FilterExpression;
use lance_file::reader::ProjectedFileReader;
use lance_io::ReadBatchParams;
use lance_io::read_budget::{QueryId, Reservation};
use lance_table::format::{
    Fragment, ROW_CREATED_AT_VERSION_FIELD_ID, ROW_ID_FIELD_ID,
    ROW_LAST_UPDATED_AT_VERSION_FIELD_ID, RowDatasetVersionSequence,
};
use lance_table::rowids::version::RowDatasetVersionRun;
use lance_table::utils::stream::{
    ReadBatchTask, ReadBatchTaskStream, RowIdAndDeletesConfig, wrap_with_row_id_and_delete_tasks,
};
use tokio::sync::OnceCell;

use super::FragmentReader;
use crate::fragment::{FragReadConfig, FragmentReadContext};
use crate::rowids::{
    RowVersionKind, SpilledColumnValues, cached_spilled_column,
    load_row_version_sequence_from_context, load_whole_spilled_column, open_spilled_column,
};

// For small fragments, cache the complete sequence rather than making a
// projected lineage read for every sparse request.
const MIN_SPARSE_LINEAGE_FRAGMENT_ROWS: usize = 64 * 1024;
// A whole-column load temporarily holds the decoded values and the cached
// sequence it builds. Preserve that fast path when both fit in a small
// fraction of the read budget, without re-reading pages on every lookup.
const MAX_WHOLE_LINEAGE_WORKING_BYTES: u64 = 256 * 1024 * 1024;
// The whole-column loader may read up to five 4 MiB pages, or buffer
// decoded UInt64 batches. Allow for the temporary decode buffers too.
const WHOLE_LINEAGE_READAHEAD_BYTES: u64 = 20 * 1024 * 1024;

#[derive(Debug)]
pub(super) struct SpilledLineage {
    ctx: FragmentReadContext,
    read_config: FragReadConfig,
    fragment: Fragment,
    budget_owner: Arc<()>,
    columns: Vec<SpilledLineageColumn>,
}

#[derive(Debug)]
struct SpilledLineageColumn {
    field_id: FieldId,
    prepared: OnceCell<SparseLineageRead>,
}

#[derive(Clone, Debug)]
pub(super) enum SparseLineageRead {
    Whole {
        values: SpilledColumnValues,
        _reservation: Option<Arc<Reservation>>,
    },
    Projected(ProjectedFileReader),
}

impl SpilledLineageColumn {
    async fn prepare(
        &self,
        lineage: &SpilledLineage,
        num_rows: usize,
    ) -> Result<&SparseLineageRead> {
        self.prepared
            .get_or_try_init(|| async {
                if let Some(values) =
                    cached_spilled_column(&lineage.ctx, &lineage.fragment, self.field_id).await?
                {
                    return Ok(SparseLineageRead::Whole {
                        values,
                        _reservation: None,
                    });
                }
                let decoded_bytes = (num_rows as u64).saturating_mul(size_of::<u64>() as u64);
                let retained_bytes = if self.field_id == ROW_ID_FIELD_ID {
                    decoded_bytes
                } else {
                    // At worst there is one version run per row. Include
                    // growth slack for non-compressible version sequences.
                    (num_rows as u64).saturating_mul(2 * size_of::<RowDatasetVersionRun>() as u64)
                };
                let working_bytes = decoded_bytes
                    .saturating_add(retained_bytes)
                    .saturating_add(WHOLE_LINEAGE_READAHEAD_BYTES);
                if let Some(reservation) =
                    lineage.try_admit_cache_fill(working_bytes, retained_bytes)
                {
                    let values =
                        load_whole_spilled_column(&lineage.ctx, &lineage.fragment, self.field_id)
                            .await?;
                    let reservation = reservation.map(|reservation| {
                        // The decode scratch is gone. Keep the reservation
                        // for the sequence while this reader uses it.
                        reservation.resize(retained_bytes);
                        Arc::new(reservation)
                    });
                    return Ok(SparseLineageRead::Whole {
                        values,
                        _reservation: reservation,
                    });
                }
                self.open_projected(lineage, num_rows)
                    .await
                    .map(SparseLineageRead::Projected)
            })
            .await
    }

    async fn open_projected(
        &self,
        lineage: &SpilledLineage,
        num_rows: usize,
    ) -> Result<ProjectedFileReader> {
        let reader = open_spilled_column(
            &lineage.ctx,
            &lineage.fragment,
            self.field_id,
            &lineage.read_config,
        )
        .await?;
        if reader.num_rows() != num_rows as u64 {
            return Err(Error::corrupt_file_named(
                &format!("fragment {}", lineage.fragment.id),
                format!(
                    "spilled lineage field {} has {} rows, expected {num_rows}",
                    self.field_id,
                    reader.num_rows(),
                ),
            ));
        }
        Ok(reader)
    }
}

async fn read_selected_lineage_column(
    reader: &ProjectedFileReader,
    field: &ArrowField,
    params: ReadBatchParams,
    num_rows: u32,
) -> Result<UInt64Array> {
    if num_rows == 0 {
        return Ok(UInt64Array::from(Vec::<u64>::new()));
    }
    let mut tasks = reader
        .read_tasks(params, num_rows, None, FilterExpression::no_filter())
        .await?;
    let mut values = Vec::new();
    while let Some(task) = tasks.next().await {
        let batch = task.task.await?;
        let column = batch
            .column_by_name(field.name())
            .and_then(|column| column.as_primitive_opt::<UInt64Type>());
        let Some(column) = column else {
            return Err(Error::corrupt_file_named(
                field.name(),
                "spilled lineage projection did not produce a UInt64 column",
            ));
        };
        if column.null_count() != 0 || column.len() > num_rows as usize - values.len() {
            return Err(Error::corrupt_file_named(
                field.name(),
                "spilled lineage projection returned nulls or too many rows",
            ));
        }
        if values.is_empty() && column.len() == num_rows as usize {
            if tasks.next().await.is_some() {
                return Err(Error::corrupt_file_named(
                    field.name(),
                    "spilled lineage projection returned more rows than requested",
                ));
            }
            return Ok(column.clone());
        }
        values.extend_from_slice(column.values());
    }
    if values.len() != num_rows as usize {
        return Err(Error::corrupt_file_named(
            field.name(),
            format!(
                "spilled lineage projection returned {} rows, expected {num_rows}",
                values.len()
            ),
        ));
    }
    Ok(UInt64Array::from(values))
}

impl SpilledLineage {
    pub(super) fn new(
        ctx: FragmentReadContext,
        read_config: FragReadConfig,
        fragment: Fragment,
        field_ids: Vec<FieldId>,
    ) -> Self {
        Self {
            ctx,
            read_config,
            fragment,
            budget_owner: Arc::new(()),
            columns: field_ids
                .into_iter()
                .map(|field_id| SpilledLineageColumn {
                    field_id,
                    prepared: OnceCell::new(),
                })
                .collect(),
        }
    }

    fn try_admit_cache_fill(
        &self,
        working_bytes: u64,
        retained_bytes: u64,
    ) -> Option<Option<Reservation>> {
        // Only fill a cache that can retain the sequence after decoding.
        let capacity = self.ctx.storage().metadata_cache.capacity_bytes()?;
        if working_bytes > MAX_WHOLE_LINEAGE_WORKING_BYTES || retained_bytes > capacity as u64 {
            return None;
        }
        let Some(budget) = self.ctx.read_budget() else {
            return Some(None);
        };
        if working_bytes > budget.limit() / 2
            || budget.reserved_bytes().saturating_add(working_bytes) > budget.limit()
        {
            return None;
        }

        // A read may already hold its payload unit. Do not wait for more
        // memory while holding it; projection is the bounded fallback.
        let reservation = budget
            .reader(QueryId::of(&self.budget_owner))
            .admission()
            .reserve(working_bytes)
            .now_or_never()?;
        // Admission may allow a first-read overdraft. Prefilling is optional
        // and must leave that overdraft available for the actual read.
        if budget.reserved_bytes() > budget.limit() {
            return None;
        }
        Some(Some(reservation))
    }
}

impl FragmentReader {
    pub(super) async fn open_sparse_lineage(
        &self,
        selected_rows: u64,
    ) -> Result<Vec<(ArrowField, SparseLineageRead)>> {
        let Some(lineage) = &self.spilled_lineage else {
            return Ok(Vec::new());
        };
        if selected_rows == 0
            || self.num_physical_rows < MIN_SPARSE_LINEAGE_FRAGMENT_ROWS
            || selected_rows > self.num_physical_rows as u64 / 4
        {
            return Ok(Vec::new());
        }
        let mut readers = Vec::with_capacity(lineage.columns.len());
        for column in &lineage.columns {
            let field = match column.field_id {
                ROW_ID_FIELD_ID if self.with_row_id => ROW_ID_FIELD.clone(),
                ROW_LAST_UPDATED_AT_VERSION_FIELD_ID if self.with_row_last_updated_at_version => {
                    ROW_LAST_UPDATED_AT_VERSION_FIELD.clone()
                }
                ROW_CREATED_AT_VERSION_FIELD_ID if self.with_row_created_at_version => {
                    ROW_CREATED_AT_VERSION_FIELD.clone()
                }
                _ => continue,
            };
            let reader = column.prepare(lineage, self.num_physical_rows).await?;
            let reader = match (reader, &self.io_stats) {
                (SparseLineageRead::Projected(reader), Some(stats)) => {
                    SparseLineageRead::Projected(reader.with_io_stats(stats.clone()))
                }
                _ => reader.clone(),
            };
            readers.push((field, reader));
        }
        Ok(readers)
    }

    async fn version_sequence(
        &self,
        kind: RowVersionKind,
        prepared: Option<&SparseLineageRead>,
    ) -> Result<Option<Arc<RowDatasetVersionSequence>>> {
        if let Some(SparseLineageRead::Whole {
            values: SpilledColumnValues::Versions(versions),
            ..
        }) = prepared
        {
            return Ok(Some(versions.clone()));
        }
        if let Some(lineage) = &self.spilled_lineage
            && lineage
                .columns
                .iter()
                .any(|column| column.field_id == kind.field_id())
        {
            return load_row_version_sequence_from_context(&lineage.ctx, &lineage.fragment, kind)
                .await;
        }
        Ok(match kind {
            RowVersionKind::CreatedAt => self.created_at_sequence.clone(),
            RowVersionKind::LastUpdatedAt => self.last_updated_at_sequence.clone(),
        })
    }

    pub(super) async fn finalize_read_tasks(
        &self,
        tasks: ReadBatchTaskStream,
        params: ReadBatchParams,
        selected_rows: u64,
    ) -> Result<ReadBatchTaskStream> {
        if selected_rows == 0 {
            return Ok(stream::empty().boxed());
        }
        let lineage = Arc::new(self.open_sparse_lineage(selected_rows).await?);
        let prepared = |field: &ArrowField| {
            lineage
                .iter()
                .find(|(projected, _)| projected.name() == field.name())
                .map(|(_, read)| read)
        };
        let row_ids = prepared(&ROW_ID_FIELD);
        let last_updated = prepared(&ROW_LAST_UPDATED_AT_VERSION_FIELD);
        let created = prepared(&ROW_CREATED_AT_VERSION_FIELD);
        let projected = |column: Option<&SparseLineageRead>| {
            matches!(column, Some(SparseLineageRead::Projected(_)))
        };
        let with_row_id = self.with_row_id && !projected(row_ids);
        let with_row_last_updated_at_version =
            self.with_row_last_updated_at_version && !projected(last_updated);
        let with_row_created_at_version = self.with_row_created_at_version && !projected(created);
        let config = RowIdAndDeletesConfig {
            deletion_vector: self.deletion_vec.clone(),
            row_id_sequence: match row_ids {
                Some(SparseLineageRead::Whole {
                    values: SpilledColumnValues::RowIds(ids),
                    ..
                }) => Some(ids.clone()),
                _ if with_row_id => self.row_id_sequence().await?,
                _ => None,
            },
            make_deletions_null: self.make_deletions_null,
            with_row_id,
            with_row_addr: self.with_row_addr,
            with_row_last_updated_at_version,
            with_row_created_at_version,
            last_updated_at_sequence: if with_row_last_updated_at_version {
                self.version_sequence(RowVersionKind::LastUpdatedAt, last_updated)
                    .await?
            } else {
                None
            },
            created_at_sequence: if with_row_created_at_version {
                self.version_sequence(RowVersionKind::CreatedAt, created)
                    .await?
            } else {
                None
            },
            params: params.clone(),
            total_num_rows: self.num_physical_rows as u32,
        };
        let tasks = if lineage.iter().any(|(_, column)| projected(Some(column))) {
            let lineage = lineage.clone();
            let mut rows_seen = 0;
            tasks
                .map(move |task| {
                    let num_rows = task.num_rows;
                    let start = rows_seen;
                    rows_seen += num_rows as usize;
                    let lineage = lineage.clone();
                    let params = params.clone();
                    ReadBatchTask {
                        num_rows,
                        task: async move {
                            let selection = params.slice(start, num_rows as usize)?;
                            let columns =
                                try_join_all(lineage.iter().filter_map(|(field, column)| {
                                    let SparseLineageRead::Projected(reader) = column else {
                                        return None;
                                    };
                                    let selection = selection.clone();
                                    Some(async move {
                                        let values = read_selected_lineage_column(
                                            reader, field, selection, num_rows,
                                        )
                                        .await?;
                                        Ok::<_, Error>((field.clone(), values))
                                    })
                                }));
                            let (mut batch, columns) = try_join!(task.task, columns)?;
                            for (field, values) in columns {
                                batch = batch.try_with_column(field, Arc::new(values))?;
                            }
                            Ok(batch)
                        }
                        .boxed(),
                    }
                })
                .boxed()
        } else {
            tasks
        };
        let output_schema = Arc::new(self.output_schema.clone());
        Ok(
            wrap_with_row_id_and_delete_tasks(tasks, self.fragment_id as u32, config)
                .map(move |batch_task| {
                    let output_schema = output_schema.clone();
                    let lineage = lineage.clone();
                    ReadBatchTask {
                        num_rows: batch_task.num_rows,
                        task: async move {
                            // Keep any admitted whole sequence charged while
                            // the read task still references its values.
                            let _lineage = lineage;
                            let batch = batch_task.task.await?;
                            if batch.schema().as_ref() == output_schema.as_ref() {
                                Ok(batch)
                            } else {
                                batch.project_by_schema(&output_schema).map_err(Error::from)
                            }
                        }
                        .boxed(),
                    }
                })
                .boxed(),
        )
    }
}
