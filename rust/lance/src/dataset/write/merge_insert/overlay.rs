// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Streaming data-overlay writer shared by the indexed and plan merge-insert paths.

use std::sync::Arc;

use arrow_array::{Array, cast::AsArray, types::UInt64Type};
use datafusion::execution::context::SessionContext;
use datafusion::execution::memory_pool::MemoryConsumer;
use datafusion::logical_expr::col;
use datafusion::physical_plan::{SendableRecordBatchStream, stream::RecordBatchStreamAdapter};
use futures::{StreamExt, TryStreamExt};
use lance_core::utils::address::RowAddress;
use lance_core::{Error, ROW_ADDR, Result};
use lance_datafusion::exec::LanceExecutionOptions;
use lance_datafusion::spill::materialize_stream_with_reservation;
use lance_file::version::ConcreteFileVersion;
use lance_file::writer::FileWriterOptions;
use lance_table::format::DataFile;
use lance_table::transaction::DataOverlayGroup;
use lance_table_runtime::write::cleanup_data_files;

use super::exec::MergeInsertWriteResult;
use super::job::fragment_update_session_context;
use super::update_fragments::execute_fragment_sort;
use super::{MergeInsertBudget, MergeInsertJob, analysis};
use crate::Dataset;
use crate::datafusion::dataframe::SessionContextExt;
use crate::dataset::overlay::writer::OverlayWriter;

/// All staged overlay data files belonging to `groups` (for cleanup and commit artifacts).
pub(super) fn overlay_files(groups: &[DataOverlayGroup]) -> impl Iterator<Item = &DataFile> {
    groups
        .iter()
        .flat_map(|group| &group.overlays)
        .map(|overlay| &overlay.data_file)
}

impl MergeInsertJob {
    /// Both engines supply deduplicated matches. Drop join keys before
    /// staging so they are neither spilled nor covered by the overlay.
    pub(super) async fn write_overlays(
        dataset: Arc<Dataset>,
        source: SendableRecordBatchStream,
        spill_ctx: &SessionContext,
        options: &LanceExecutionOptions,
        write_version: ConcreteFileVersion,
        on: &[String],
        file_writer_options: Option<&FileWriterOptions>,
    ) -> Result<MergeInsertWriteResult> {
        let source_schema = source.schema();
        let mut projection = Vec::with_capacity(source_schema.fields().len());
        projection.push(source_schema.index_of(ROW_ADDR)?);
        let mut field_ids = Vec::with_capacity(source_schema.fields().len());
        for field in &dataset.schema().fields {
            if !on.contains(&field.name)
                && let Some((idx, _)) = source_schema.column_with_name(&field.name)
            {
                projection.push(idx);
                field_ids.push(field.id);
            }
        }
        let overlay_schema = dataset.schema().project_by_ids(&field_ids, true);
        let projected_stream = Box::pin(RecordBatchStreamAdapter::new(
            Arc::new(source_schema.project(&projection)?),
            source.map(move |batch| Ok(batch?.project(&projection)?)),
        ));

        // Release the indexed join's reservation before sorting. Large inputs
        // spill under the same memory budget as the source.
        let budget = MergeInsertBudget::new(options);
        let reservation = MemoryConsumer::new("MergeInsertOverlayMaterialize")
            .register(&spill_ctx.runtime_env().memory_pool);
        let (materialized_stream, materialization_metrics) = materialize_stream_with_reservation(
            projected_stream,
            spill_ctx.runtime_env(),
            budget.sorted_source_bytes,
            "materializing merge insert overlay rows",
            reservation,
        )
        .await?;
        if let Some(scope) = analysis::scope(spill_ctx) {
            scope
                .materializations
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(materialization_metrics);
        }

        let session_ctx = fragment_update_session_context(spill_ctx, options);
        let sorted = session_ctx
            .read_one_shot(materialized_stream)?
            .sort(vec![col(ROW_ADDR).sort(true, true)])?;
        let mut sorted_stream =
            execute_fragment_sort(sorted, &session_ctx, options, "fragment_overlay_sort").await?;

        let writer_options = file_writer_options.cloned().unwrap_or_default();
        let mut groups = Vec::new();
        let mut active: Option<(u32, OverlayWriter)> = None;
        let result: Result<()> = async {
            while let Some(batch) = sorted_stream.try_next().await? {
                // Keep the writer open across batches without buffering the fragment.
                let addrs = batch
                    .column_by_name(ROW_ADDR)
                    .ok_or_else(|| Error::internal("Missing _rowaddr in overlay input"))?
                    .as_primitive_opt::<UInt64Type>()
                    .ok_or_else(|| Error::internal("Expected UInt64 _rowaddr in overlay input"))?;
                if addrs.null_count() != 0 {
                    return Err(Error::internal("Matched overlay row has a null _rowaddr"));
                }
                let fragment_id = |addr: &u64| RowAddress::from(*addr).fragment_id();
                let mut start = 0;
                for rows in addrs
                    .values()
                    .chunk_by(|a, b| fragment_id(a) == fragment_id(b))
                {
                    let id = fragment_id(&rows[0]);
                    if let Some((_, writer)) = active.take_if(|(current, _)| *current != id) {
                        groups.extend(Box::pin(writer.finish()).await?);
                    }
                    let writer = match &mut active {
                        Some((_, writer)) => writer,
                        None => {
                            let fragment = dataset.get_fragment(id as usize).ok_or_else(|| {
                                Error::internal(format!(
                                    "Merge result refers to missing fragment {id}"
                                ))
                            })?;
                            let open = fragment
                                .as_runtime()
                                .write_overlay_with_version_and_options(
                                    &overlay_schema,
                                    write_version,
                                    writer_options.clone(),
                                );
                            let writer = Box::pin(open).await?;
                            &mut active.insert((id, writer)).1
                        }
                    };
                    writer.write_batch(&batch.slice(start, rows.len())).await?;
                    start += rows.len();
                }
            }
            if let Some((_, writer)) = active.take() {
                groups.extend(Box::pin(writer.finish()).await?);
            }
            Ok(())
        }
        .await;

        // Until the output is handed off to CommitArtifacts we own both the
        // active upload and all files finished for preceding fragments.
        if let Err(err) = result {
            if let Some((_, writer)) = active {
                writer.abort().await;
            }
            let files: Vec<_> = overlay_files(&groups).cloned().collect();
            let table = &dataset.table_state;
            cleanup_data_files(&table.storage, &table.base, None, &files).await;
            return Err(err);
        }
        Ok(MergeInsertWriteResult::DataOverlay { groups })
    }
}
