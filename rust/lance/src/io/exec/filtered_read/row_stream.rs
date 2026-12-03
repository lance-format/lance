// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Delivery of selected rows through the terminal projection read.

use super::*;

impl RowStreamRead {
    /// For unique selected keys, gather the carried columns into the storage
    /// batch's order. Each decoded payload batch passes through independently.
    /// Repeated keys (e.g. list-element hits) use occurrence-aware expansion.
    async fn unordered_batch(
        self: Arc<Self>,
        batch: RecordBatch,
        batch_index: u32,
        decode_parallelism: usize,
    ) -> DataFusionResult<BoxStream<'static, DataFusionResult<MaterializedBlobBatch>>> {
        let keys = self.key_array(&batch, "input")?;
        let positions: HashMap<u64, u32> = keys
            .iter()
            .enumerate()
            .filter_map(|(i, key)| key.map(|key| (key, i as u32)))
            .collect();
        if positions.len() != keys.len() - keys.null_count() {
            let admission = self.materialization_context.admission(None);
            let batches = self
                .execute_batch(batch, batch_index, admission, decode_parallelism)
                .await?;
            return Ok(futures::stream::iter(batches.into_iter().map(Ok)).boxed());
        }

        let (plan, options) = self.plan_batch(keys).await?;
        let read = self.planned_read(plan, options, batch_index)?;
        let carried = batch.project_by_schema(self.carried_schema.as_ref())?;
        let budget = self
            .source
            .read_options
            .file_reader_options
            .as_ref()
            .and_then(|o| o.batch_size_bytes);
        let tasks = futures::stream::unfold(read, |read| async move {
            let item = read.task_stream.lock().await.next().await?;
            Some((item, read))
        });
        Ok(tasks
            .try_buffered(decode_parallelism)
            .map_err(DataFusionError::from)
            .map_ok(|parts| futures::stream::iter(parts.into_iter().map(Ok::<_, DataFusionError>)))
            .try_flatten()
            .and_then(move |part| {
                let result = (|| {
                    let read_keys = self.key_array(part.batch(), "read")?;
                    let indices = read_keys
                        .values()
                        .iter()
                        .map(|key| {
                            positions.get(key).copied().ok_or_else(|| {
                                DataFusionError::Internal(format!(
                                    "row-stream read returned unrequested key {key}"
                                ))
                            })
                        })
                        .collect::<DataFusionResult<Vec<_>>>()?;
                    let carried = arrow_select::take::take_record_batch(
                        &carried,
                        &UInt32Array::from(indices),
                    )?;
                    let payload = part
                        .batch()
                        .project_by_schema(self.source.new_fields_schema.as_ref())?;
                    let merged =
                        carried.merge_with_schema(&payload, self.output_schema.as_ref())?;
                    let output = part.with_batch(merged);
                    if let Some(budget) = budget {
                        Ok(output.split_by_bytes((budget * 2) as usize)?)
                    } else {
                        Ok(vec![output])
                    }
                })();
                future::ready(result)
            })
            .map_ok(|parts| futures::stream::iter(parts.into_iter().map(Ok)))
            .try_flatten()
            .boxed())
    }

    pub(super) fn apply(
        self: Arc<Self>,
        input: SendableRecordBatchStream,
        fixed_row_limit: Option<usize>,
    ) -> impl Stream<Item = DataFusionResult<RecordBatch>> {
        let batch_target_rows = self
            .source
            .read_options
            .batch_size
            .map(|batch_size| batch_size as usize)
            .unwrap_or_else(|| get_default_batch_size().unwrap_or(BATCH_SIZE_FALLBACK));
        let on_result = self.clone();
        let on_done = self.clone();
        // Bound the number of input keys before fetching and concatenating their
        // columns. A row-only coalescer passes large input batches through whole.
        // A large scattered list of narrow winners can keep many wide decoder
        // allocations active. Group only the selected keys by physical address;
        // the join still carries every occurrence's score and metadata.
        let options = &self.source.read_options;
        let storage_key = if self
            .source
            .plan
            .schema()
            .column_with_name(ROW_ADDR)
            .is_some()
        {
            Some(ROW_ADDR)
        } else if !self.dataset.manifest.uses_stable_row_ids() {
            Some(ROW_ID)
        } else {
            None
        };
        let key_window = fixed_row_limit
            .filter(|&rows| {
                rows < batch_target_rows && options.selected_page_rows.is_some_and(|k| k > rows)
            })
            .and_then(|_| {
                let key_schema = input.schema();
                if !key_schema
                    .fields()
                    .iter()
                    .all(|field| schema_fixes_width(field.data_type()))
                {
                    return None;
                }
                let width = estimated_bytes_per_row(
                    key_schema.as_ref(),
                    self.dataset.schema(),
                    &MeasuredWidths::default(),
                )?;
                let budget = options.file_reader_options.as_ref()?.batch_size_bytes?;
                // One input copy, the permutation vector and one permuted copy.
                let per_key = 2.0 * width + std::mem::size_of::<u32>() as f64;
                Some(((budget as f64 / per_key) as usize).clamp(1, u32::MAX as usize))
            });
        let layout = key_window.zip(storage_key);
        let input = if let Some((window, name)) = layout {
            let schema = input.schema();
            let grouped = StrictBatchSizeStream::new(input, window).and_then(move |batch| {
                future::ready((|| {
                    let keys = batch.column_by_name(name).ok_or_else(|| {
                        DataFusionError::Internal(format!("missing physical take key {name}"))
                    })?;
                    let order = arrow::compute::sort_to_indices(keys, None, None)?;
                    Ok(arrow_select::take::take_record_batch(&batch, &order)?)
                })())
            });
            Box::pin(RecordBatchStreamAdapter::new(schema, grouped)) as SendableRecordBatchStream
        } else {
            input
        };
        // The decoder, storage and Arrow output can simultaneously own wide
        // buffers. Spend a fraction of the existing byte target on each
        // physical run, and finish it before allocating for the next.
        let fixed_row_limit = if layout.is_some() {
            fixed_row_limit.map(|n| (n / 8).max(1))
        } else {
            fixed_row_limit
        };
        let batches = if let Some(rows) = fixed_row_limit.filter(|&rows| rows < batch_target_rows) {
            StrictBatchSizeStream::new(input, rows).left_stream()
        } else if self.scan_budget.is_none() {
            coalesce_batches(input, batch_target_rows)
                .left_stream()
                .right_stream()
        } else {
            let this = self.clone();
            // Each batch is read under one reservation, so a large input batch
            // is split too.
            futures::stream::once(async move {
                StrictBatchSizeStream::new(input, this.budgeted_batch_rows(batch_target_rows).await)
            })
            .flatten()
            .right_stream()
            .right_stream()
        };
        let batches = if self.source.read_options.unordered_row_stream
            && self.source.materialization_output_schema.is_none()
        {
            let (active_batches, decode_parallelism) = if layout.is_some() {
                (1, 1)
            } else {
                (ROW_STREAM_CONCURRENT_BATCHES, self.decode_parallelism())
            };
            batches
                .enumerate()
                .map(move |(i, batch)| {
                    let this = self.clone();
                    futures::stream::once(async move {
                        this.unordered_batch(batch?, i as u32, decode_parallelism)
                            .await
                    })
                    .try_flatten()
                    .boxed()
                })
                .flatten_unordered(active_batches)
                .left_stream()
        } else {
            batches
                .enumerate()
                .map(move |(batch_index, batch)| {
                    let batch = batch?;
                    let this = self.clone();
                    let admission = this.materialization_context.admission(
                        this.scan_budget
                            .as_ref()
                            .map(|scan_budget| scan_budget.payload_reader().admission()),
                    );
                    let decode_parallelism = this.decode_parallelism();
                    DataFusionResult::Ok(
                        // SpawnedTask aborts on drop: cancelling the query
                        // cancels in-flight batches
                        SpawnedTask::spawn(capture_compute_concurrency(
                            this.execute_batch(
                                batch,
                                batch_index as u32,
                                admission,
                                decode_parallelism,
                            )
                            .in_current_span(),
                        ))
                        .map(|res| match res {
                            Ok(result) => result,
                            Err(join_error) => Err(DataFusionError::External(Box::new(join_error))),
                        }),
                    )
                })
                .boxed()
                .try_buffered(ROW_STREAM_CONCURRENT_BATCHES)
                .map_ok(|batches| futures::stream::iter(batches.into_iter().map(Ok)))
                .try_flatten()
                .right_stream()
        };
        batches
            .map_ok(MaterializedBlobBatch::into_batch)
            .map(move |result| {
                on_result
                    .global_metrics
                    .io_metrics
                    .record(&on_result.scan_scheduler);
                match on_result
                    .baseline_metrics
                    .record_poll(Poll::Ready(Some(result)))
                {
                    Poll::Ready(Some(result)) => result,
                    _ => unreachable!("record_poll returned a different poll state"),
                }
            })
            .finally(move || {
                on_done.baseline_metrics.done();
                on_done
                    .global_metrics
                    .io_metrics
                    .record(&on_done.scan_scheduler);
            })
    }
}

/// Counts futures actually under poll at the storage/decode boundary. The
/// yield lets eligible sibling tasks start even on an in-memory fixture.
#[cfg(test)]
#[derive(Debug, Default)]
pub(super) struct DecodeProbe {
    active: AtomicUsize,
    peak: AtomicUsize,
    polls: AtomicUsize,
}

#[cfg(test)]
impl DecodeProbe {
    pub(super) fn observe(
        self: Arc<Self>,
        task: MaterializedReadBatchesFut,
    ) -> MaterializedReadBatchesFut {
        async move {
            self.polls.fetch_add(1, Ordering::Relaxed);
            let active = self.active.fetch_add(1, Ordering::Relaxed) + 1;
            self.peak.fetch_max(active, Ordering::Relaxed);
            tokio::task::yield_now().await;
            let result = task.await;
            self.active.fetch_sub(1, Ordering::Relaxed);
            result
        }
        .boxed()
    }
}

#[cfg(test)]
mod tests;
