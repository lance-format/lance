// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use arrow_array::RecordBatch;
use arrow_schema::SchemaRef;
use datafusion::error::Result as DataFusionResult;
use datafusion::physical_plan::{SendableRecordBatchStream, stream::RecordBatchStreamAdapter};
use futures::{StreamExt, stream};
use lance_datafusion::exec::OneShotExec;
use lance_select::RowAddrSelection;
use tokio::sync::oneshot;

use super::{MAX_RETAINED_MATCH_ROWS, RetainedMatches, RowGather, UpdateJob, UpdatePlan};
use crate::Dataset;
use crate::io::exec::filtered_read::FilteredReadExec;
use lance_select::RowAddrTreeMap;

const MAX_LOOKAHEAD_ROWS: usize = 4_096;
const MAX_LOOKAHEAD_BYTES: usize = 16 * 1024 * 1024;
const LOOKAHEAD_FRAGMENTS: std::ops::RangeInclusive<usize> = 8..=32;
/// One match per 400 physical rows, only for suppressing speculative work.
const MIN_PHYSICAL_ROWS_PER_MATCH: u128 = 400;

/// The source can start one gather group before the exact selection completes.
/// The suffix remains unavailable until the final strategy selects row writes.
pub(super) struct SparseLookahead {
    prefix: Option<oneshot::Sender<Vec<RecordBatch>>>,
    suffix: oneshot::Sender<Vec<RecordBatch>>,
    stream: SendableRecordBatchStream,
    first: Option<RecordBatch>,
    rows: usize,
}

impl SparseLookahead {
    pub(super) fn try_new(job: &UpdateJob, plan: &UpdatePlan, schema: SchemaRef) -> Option<Self> {
        let (prefix, prefix_input) = oneshot::channel::<Vec<RecordBatch>>();
        let (suffix, suffix_input) = oneshot::channel::<Vec<RecordBatch>>();
        let input = stream::iter([prefix_input, suffix_input])
            .then(|input| async {
                stream::iter(input.await.unwrap_or_default().into_iter().map(Ok))
            })
            .flatten();
        let input = Arc::new(OneShotExec::new(Box::pin(RecordBatchStreamAdapter::new(
            schema, input,
        ))));
        let gather = RowGather::try_new(job, plan, input).ok()?;
        let rows = gather
            .plan
            .downcast_ref::<FilteredReadExec>()?
            .row_stream_lookahead_rows(MAX_LOOKAHEAD_ROWS, MAX_LOOKAHEAD_BYTES)?;
        Some(Self {
            prefix: Some(prefix),
            suffix,
            stream: gather.execute().ok()?,
            first: None,
            rows,
        })
    }

    pub(super) fn accept_matches(
        &mut self,
        dataset: &Dataset,
        selected: &RowAddrTreeMap,
        matches: &RetainedMatches,
    ) -> bool {
        if matches.rows < self.rows || self.prefix.is_none() {
            return true;
        }
        if !is_sparse_prefix(dataset, selected, matches.rows) {
            return false;
        }
        self.send_prefix(matches)
    }

    fn send_prefix(&mut self, matches: &RetainedMatches) -> bool {
        let mut remaining = self.rows;
        let mut batches = Vec::new();
        for batch in &matches.batches {
            let take = remaining.min(batch.num_rows());
            batches.push(batch.slice(0, take));
            remaining -= take;
            if remaining == 0 {
                break;
            }
        }
        debug_assert_eq!(remaining, 0);
        tracing::trace!(rows = self.rows, "starting sparse UPDATE read lookahead");
        self.prefix
            .take()
            .is_some_and(|sender| sender.send(batches).is_ok())
    }

    pub(super) fn finish(self, matches: &RetainedMatches) -> Option<SendableRecordBatchStream> {
        if self.prefix.is_some() {
            return None;
        }
        let mut remaining = self.rows;
        let suffix = matches
            .batches
            .iter()
            .filter_map(|batch| {
                let skip = remaining.min(batch.num_rows());
                remaining -= skip;
                (skip < batch.num_rows()).then(|| batch.slice(skip, batch.num_rows() - skip))
            })
            .collect();
        self.suffix.send(suffix).ok()?;
        let schema = self.stream.schema();
        let stream = stream::iter(self.first.map(Ok)).chain(self.stream);
        Some(Box::pin(RecordBatchStreamAdapter::new(schema, stream)))
    }
}

pub(super) async fn next_match(
    lookahead: &mut Option<SparseLookahead>,
    matches: &mut SendableRecordBatchStream,
) -> Option<DataFusionResult<RecordBatch>> {
    if let Some(gather) = lookahead
        && gather.prefix.is_none()
        && gather.first.is_none()
    {
        tokio::select! {
            next = matches.next() => return next,
            output = gather.stream.next() => {
                match output {
                    Some(Ok(batch)) if batch.get_array_memory_size() <= MAX_LOOKAHEAD_BYTES => {
                        gather.first = Some(batch);
                    }
                    _ => *lookahead = None,
                }
            }
        }
    }
    matches.next().await
}

fn is_sparse_prefix(dataset: &Dataset, selected: &RowAddrTreeMap, matched_rows: usize) -> bool {
    let mut prefix_rows = 0u128;
    let mut fragments = 0;
    for (&id, selection) in selected.iter() {
        let RowAddrSelection::Partial(offsets) = selection else {
            return false;
        };
        let Some(rows) = dataset
            .manifest
            .find_present_fragment(u64::from(id))
            .and_then(|fragment| fragment.physical_rows)
        else {
            return false;
        };
        let rows = rows as u128;
        if u128::from(offsets.len()) * MIN_PHYSICAL_ROWS_PER_MATCH > rows {
            return false;
        }
        fragments += 1;
        prefix_rows += rows;
    }
    if !LOOKAHEAD_FRAGMENTS.contains(&fragments) {
        return false;
    }
    // Avoid speculative reads when this prefix already suggests the bounded
    // match retention will overflow. The decision still uses exact counts.
    let total_rows = dataset
        .fragments()
        .iter()
        .try_fold(0usize, |sum, fragment| {
            sum.checked_add(fragment.physical_rows?)
        });
    total_rows.is_some_and(|total| {
        matched_rows as u128 * total as u128 <= MAX_RETAINED_MATCH_ROWS as u128 * prefix_rows
    })
}

#[cfg(test)]
mod tests {
    use arrow_array::{cast::AsArray, record_batch, types::Int32Type};
    use datafusion::error::DataFusionError;
    use futures::{TryStreamExt, poll};
    use rstest::rstest;

    use super::*;

    fn matches() -> RetainedMatches {
        let batches = vec![
            record_batch!(("id", Int32, [0, 1])).unwrap(),
            record_batch!(("id", Int32, [2, 3])).unwrap(),
            record_batch!(("id", Int32, [4, 5])).unwrap(),
        ];
        RetainedMatches {
            schema: batches[0].schema(),
            batches,
            rows: 6,
            bytes: 0,
            last_address: None,
        }
    }

    fn gather<F, S>(schema: SchemaRef, output: F) -> SparseLookahead
    where
        F: FnOnce(oneshot::Receiver<Vec<RecordBatch>>, oneshot::Receiver<Vec<RecordBatch>>) -> S,
        S: futures::Stream<Item = DataFusionResult<RecordBatch>> + Send + 'static,
    {
        let (prefix, first) = oneshot::channel();
        let (suffix, tail) = oneshot::channel();
        SparseLookahead {
            prefix: Some(prefix),
            suffix,
            stream: Box::pin(RecordBatchStreamAdapter::new(schema, output(first, tail))),
            first: None,
            rows: 3,
        }
    }

    #[rstest]
    #[case::pending(false)]
    #[case::ready(true)]
    #[tokio::test]
    async fn lookahead_handoff_preserves_the_split_batch(#[case] ready: bool) {
        let matched = matches();
        let schema = matched.schema.clone();
        let gather = gather(schema.clone(), |first, tail| {
            stream::iter([first, tail])
                .then(|batches| async { stream::iter(batches.await.unwrap().into_iter().map(Ok)) })
                .flatten()
        });
        let mut scan: SendableRecordBatchStream =
            Box::pin(RecordBatchStreamAdapter::new(schema, stream::pending()));
        let mut lookahead = Some(gather);
        assert!(lookahead.as_mut().unwrap().send_prefix(&matched));
        if ready {
            let mut read = Box::pin(next_match(&mut lookahead, &mut scan));
            assert!(poll!(read.as_mut()).is_pending());
            drop(read);
            assert!(lookahead.as_ref().unwrap().first.is_some());
        }
        let output = lookahead
            .unwrap()
            .finish(&matched)
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        let ids = output
            .iter()
            .flat_map(|batch| {
                batch["id"]
                    .as_primitive::<Int32Type>()
                    .values()
                    .iter()
                    .copied()
            })
            .collect::<Vec<_>>();
        assert_eq!(ids, (0..6).collect::<Vec<_>>());
        assert_eq!(
            output.iter().map(RecordBatch::num_rows).collect::<Vec<_>>(),
            [2, 1, 1, 2]
        );
    }

    #[tokio::test]
    async fn lookahead_read_error_leaves_the_exact_matches_available() {
        let matched = matches();
        let schema = matched.schema.clone();
        let gather = gather(schema.clone(), |first, _| {
            stream::once(async {
                first.await.unwrap();
                Err(DataFusionError::Execution("test gather read error".into()))
            })
        });
        let mut scan: SendableRecordBatchStream =
            Box::pin(RecordBatchStreamAdapter::new(schema, stream::pending()));
        let mut lookahead = Some(gather);
        assert!(lookahead.as_mut().unwrap().send_prefix(&matched));
        let mut read = Box::pin(next_match(&mut lookahead, &mut scan));
        assert!(poll!(read.as_mut()).is_pending());
        drop(read);
        assert!(lookahead.is_none());
        assert_eq!(
            matched
                .batches
                .iter()
                .map(RecordBatch::num_rows)
                .sum::<usize>(),
            6
        );
    }
}
