// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Align bounded overlay takes with physical base rows during a full fragment read.

use std::ops::Range;
use std::sync::Arc;

use arrow_array::{ArrayRef, RecordBatch, new_empty_array};
use futures::future::{self, try_join_all};
use futures::{FutureExt, StreamExt, TryStreamExt, stream};
use lance_core::{Error, Result};
use lance_table::utils::stream::{
    PendingReadBatch, ReadBatchFut, ReadBatchTask, ReadBatchTaskStream,
};

use super::{
    FetchedAtomicField, LoadedAtomicField, OverlayRouting, assemble_overlay_batch, descend_by_ids,
    route_contiguous,
};

/// Read only the winning ordinals in each physical window. Each overlay decoder
/// determines its own chunk boundaries, which need not match the base or another field.
pub fn merge_bounded_overlays(
    base: ReadBatchTaskStream,
    plans: Arc<Vec<LoadedAtomicField>>,
    limit: u64,
) -> ReadBatchTaskStream {
    let mut start = 0;
    base.map(move |task| {
        let offset = start;
        start += task.num_rows;
        open_window(task, offset, plans.clone(), limit)
    })
    .buffered(1)
    .try_flatten()
    .map(|result| {
        result.unwrap_or_else(|error| ReadBatchTask {
            num_rows: 0,
            task: future::ready(Err(error)).boxed(),
        })
    })
    .boxed()
}

struct OverlayTake {
    tasks: ReadBatchTaskStream,
    /// Physical offsets in this window of the winning ordinals, in take order.
    rows: Vec<u32>,
    consumed: usize,
    pending: Option<PendingReadBatch>,
    singleton: bool,
}

impl OverlayTake {
    async fn load_chunk(&mut self) -> Result<()> {
        if self.pending.is_some() || self.consumed == self.rows.len() {
            return Ok(());
        }
        let Some(task) = self.tasks.next().await else {
            return Err(Error::internal(format!(
                "bounded overlay take ended after {} of {} values",
                self.consumed,
                self.rows.len()
            )));
        };
        if task.num_rows == 0 {
            // Decoder errors arrive in zero-row tasks.
            task.task.await?;
            return Err(Error::internal(
                "bounded overlay take returned an empty chunk",
            ));
        }
        if task.num_rows as usize > self.rows.len() - self.consumed {
            return Err(Error::internal(
                "bounded overlay take exceeded its requested ordinals",
            ));
        }
        self.singleton = task.num_rows == 1;
        self.pending = Some(PendingReadBatch::new(task));
        Ok(())
    }

    /// First physical row that cannot be included in this output batch.
    fn end(&self, start: u32, window_end: u32) -> u32 {
        let Some(chunk) = &self.pending else {
            return window_end;
        };
        if self.singleton {
            let row = self.rows[self.consumed];
            // This value may exceed the budget even by itself.
            return if start < row { row } else { row + 1 };
        }
        self.rows
            .get(self.consumed + chunk.remaining() as usize)
            .copied()
            .unwrap_or(window_end)
    }

    fn take(&mut self, count: u32) -> Result<ReadBatchFut> {
        let chunk = self
            .pending
            .as_mut()
            .ok_or_else(|| Error::internal("missing bounded overlay chunk"))?;
        if count > chunk.remaining() {
            return Err(Error::internal(
                "bounded overlay slice crosses a decoder chunk",
            ));
        }
        let result = chunk.take(count);
        self.consumed += count as usize;
        if chunk.remaining() == 0 {
            self.pending = None;
        }
        Ok(result)
    }
}

struct WindowField {
    routing: OverlayRouting,
    takes: Vec<Option<OverlayTake>>,
}

impl WindowField {
    /// Localize the existing routing to one output slice. Each selected value
    /// is consumed once in ascending order, including across decoder boundaries.
    fn slice_routing(&mut self, range: Range<u32>) -> OverlayRouting {
        if range.start == 0 && range.end as usize == self.routing.indices.len() {
            return std::mem::take(&mut self.routing);
        }
        let mut ordinals = vec![Vec::new(); self.takes.len()];
        let mut any_overlay = false;
        let indices = self.routing.indices[range.start as usize..range.end as usize]
            .iter()
            .enumerate()
            .map(|(row, &(source, position))| {
                if source == 0 {
                    (0, row)
                } else {
                    any_overlay = true;
                    let requested = &mut ordinals[source - 1];
                    let local_position = requested.len();
                    requested.push(self.routing.offsets_in_overlay[source - 1][position]);
                    (source, local_position)
                }
            })
            .collect();
        OverlayRouting {
            indices,
            offsets_in_overlay: ordinals,
            any_overlay,
        }
    }

    fn slice(&mut self, range: Range<u32>) -> Result<(OverlayRouting, Vec<Option<ReadBatchFut>>)> {
        let routing = self.slice_routing(range);
        let reads = self
            .takes
            .iter_mut()
            .zip(&routing.offsets_in_overlay)
            .map(|(take, ordinals)| {
                if ordinals.is_empty() {
                    return Ok(None);
                }
                let take = take
                    .as_mut()
                    .ok_or_else(|| Error::internal("missing requested overlay take"))?;
                Ok(Some(take.take(ordinals.len() as u32)?))
            })
            .collect::<Result<_>>()?;
        Ok((routing, reads))
    }
}

struct Window {
    base: RecordBatch,
    position: u32,
    fields: Vec<WindowField>,
    plans: Arc<Vec<LoadedAtomicField>>,
}

impl Window {
    async fn next_task(&mut self) -> Result<Option<ReadBatchTask>> {
        let start = self.position;
        let window_end = self.base.num_rows() as u32;
        if start == window_end {
            return Ok(None);
        }
        // Poll every sibling: waiting on one reader first can leave another
        // reader holding the I/O quota it needs.
        try_join_all(
            self.fields
                .iter_mut()
                .flat_map(|f| f.takes.iter_mut().flatten())
                .map(OverlayTake::load_chunk),
        )
        .await?;
        let end = self
            .fields
            .iter()
            .flat_map(|f| f.takes.iter().flatten())
            .map(|take| take.end(start, window_end))
            .min()
            .unwrap_or(window_end);
        let field_reads = self
            .fields
            .iter_mut()
            .map(|field| field.slice(start..end))
            .collect::<Result<Vec<_>>>()?;
        let num_rows = end - start;
        let base = self.base.slice(start as usize, num_rows as usize);
        let plans = self.plans.clone();
        self.position = end;
        let task = async move {
            let resolved = try_join_all(plans.iter().zip(field_reads).map(
                |(plan, (routing, reads))| async move {
                    if !routing.any_overlay {
                        return Ok::<_, Error>((plan, None));
                    }
                    let field = &plan.fetch_projection.fields[0];
                    let fetched = try_join_all(reads.into_iter().map(|read| async move {
                        let top_level: ArrayRef = match read {
                            Some(read) => read.await?.column(0).clone(),
                            None => new_empty_array(&field.data_type()),
                        };
                        let value = descend_by_ids(&top_level, field, &plan.ancestor_ids)?;
                        Ok::<_, Error>(FetchedAtomicField { top_level, value })
                    }))
                    .await?;
                    Ok((plan, Some((routing, fetched))))
                },
            ))
            .await?;
            assemble_overlay_batch(base, resolved)
        }
        .boxed();
        Ok(Some(ReadBatchTask { task, num_rows }))
    }
}

type WindowStream = futures::stream::BoxStream<'static, Result<ReadBatchTask>>;

async fn open_window(
    base: ReadBatchTask,
    start: u32,
    plans: Arc<Vec<LoadedAtomicField>>,
    limit: u64,
) -> Result<WindowStream> {
    let rows = base.num_rows;
    let routings: Vec<_> = plans
        .iter()
        .map(|plan| {
            let coverage = plan
                .overlays_newest_first
                .iter()
                .map(|overlay| overlay.coverage.as_ref())
                .collect::<Vec<_>>();
            route_contiguous(start, rows as usize, &coverage)
        })
        .collect();
    let sources = routings
        .iter()
        .flat_map(|r| &r.offsets_in_overlay)
        .filter(|rows| !rows.is_empty())
        .count();
    if sources == 0 {
        return Ok(stream::once(future::ready(Ok(base))).boxed());
    }
    let per_source = limit / sources as u64;
    let open = try_join_all(
        plans
            .iter()
            .zip(routings)
            .map(|(plan, routing)| async move {
                let mut positions = routing
                    .offsets_in_overlay
                    .iter()
                    .map(|o| Vec::with_capacity(o.len()))
                    .collect::<Vec<_>>();
                for (physical, &(source, _)) in routing.indices.iter().enumerate() {
                    if source > 0 {
                        positions[source - 1].push(physical as u32);
                    }
                }
                let takes = try_join_all(
                    plan.overlays_newest_first
                        .iter()
                        .zip(&routing.offsets_in_overlay)
                        .zip(positions)
                        .map(|((overlay, ordinals), rows)| async move {
                            if rows.is_empty() {
                                return Ok::<_, Error>(None);
                            }
                            let tasks = overlay
                                .reader
                                .take_bounded(ordinals, plan.fetch_projection.clone(), per_source)
                                .await?;
                            Ok(Some(OverlayTake {
                                tasks,
                                rows,
                                consumed: 0,
                                pending: None,
                                singleton: false,
                            }))
                        }),
                )
                .await?;
                Ok::<_, Error>(WindowField { routing, takes })
            }),
    );
    let (base, fields) = future::try_join(base.task, open).await?;
    if base.num_rows() != rows as usize {
        return Err(Error::internal(format!(
            "base read returned {} rows, expected {rows}",
            base.num_rows()
        )));
    }
    let window = Window {
        base,
        fields,
        plans,
        position: 0,
    };
    Ok(stream::try_unfold(window, |mut window| async move {
        Ok(window.next_task().await?.map(|task| (task, window)))
    })
    .boxed())
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::{Array, StringArray, cast::AsArray};

    #[tokio::test]
    async fn bounded_overlay_aligns_dense_chunks_and_isolates_oversized_values() {
        // Two fields' byte limits produce different boundaries in the same
        // physical window. Ordinary values are decoded once in hundreds, while
        // an oversized value on a sparse physical row must stand alone.
        let wide = "x".repeat(65_536);
        let chunks = vec![
            StringArray::from(vec!["first"; 200]),
            StringArray::from(vec![wide.as_str()]),
            StringArray::from(vec!["last"; 230]),
        ];
        let rows: Vec<u32> = (2..202).chain([400]).chain(450..680).collect();
        let source = chunks.into_iter().map(|values| {
            let rows = values.len() as u32;
            let batch =
                RecordBatch::try_from_iter([("value", Arc::new(values) as ArrayRef)]).unwrap();
            ReadBatchTask {
                num_rows: rows,
                task: future::ready(Ok(batch)).boxed(),
            }
        });
        let mut take = OverlayTake {
            tasks: stream::iter(source).boxed(),
            rows,
            consumed: 0,
            pending: None,
            singleton: false,
        };
        let mut start = 0;
        let mut output = Vec::new();
        let mut batches = Vec::new();
        while start < 700 {
            take.load_chunk().await.unwrap();
            // Another field ends its chunk halfway through the first take.
            let sibling_end = if start < 100 { 100 } else { 700 };
            let end = take.end(start, 700).min(sibling_end);
            let count = take.rows[take.consumed..].partition_point(|&row| row < end);
            if count > 0 {
                let batch = take.take(count as u32).unwrap().await.unwrap();
                let values = batch["value"].as_string::<i32>();
                output.extend(values.iter().map(|s| s.unwrap().to_owned()));
            }
            batches.push(start..end);
            start = end;
        }
        assert_eq!(batches, [0..100, 100..400, 400..401, 401..700]);
        assert_eq!(output.len(), 431);
        assert!(output[..200].iter().all(|s| s == "first"));
        assert_eq!(output[200], wide);
        assert!(output[201..].iter().all(|s| s == "last"));
        assert!(take.tasks.next().await.is_none());
    }
}
