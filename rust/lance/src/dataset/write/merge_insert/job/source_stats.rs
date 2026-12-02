// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::time::Duration;

use datafusion::datasource::MemTable;
use datafusion::physical_plan::{SendableRecordBatchStream, stream::RecordBatchStreamAdapter};
use futures::{StreamExt, stream};
use lance_arrow::memory::MemoryAccumulator;
use lance_core::Result;

const MAX_BYTES: usize = 8 * 1024 * 1024;
const MAX_ROWS: usize = 64 * 1024;
const MAX_BATCHES: usize = 32;
const TIMEOUT: Duration = Duration::from_millis(50);

pub(super) enum ProbedSource {
    Complete(MemTable),
    Streaming(SendableRecordBatchStream),
}

/// Limit the Arrow buffer capacities held by the prefix. An already-polled
/// batch may exceed the budget and ownership tracked outside Arrow is excluded.
/// Explicit EOF is the only signal that makes the prefix exact.
pub(super) async fn probe(mut input: SendableRecordBatchStream) -> Result<ProbedSource> {
    let schema = input.schema();
    let deadline = tokio::time::Instant::now() + TIMEOUT;
    let mut batches = Vec::new();
    let mut memory = MemoryAccumulator::default();
    let mut rows = 0usize;
    let pending = loop {
        // A ready batch can win over the timer in timeout_at.
        if tokio::time::Instant::now() >= deadline {
            break None;
        }
        match tokio::time::timeout_at(deadline, input.next()).await {
            Ok(None) => {
                let table = MemTable::try_new(schema, vec![batches])?;
                return Ok(ProbedSource::Complete(table));
            }
            Ok(Some(Ok(batch))) => {
                rows = rows.saturating_add(batch.num_rows());
                memory.record_batch(&batch);
                if memory.total() > MAX_BYTES || rows > MAX_ROWS || batches.len() == MAX_BATCHES {
                    break Some(Ok(batch));
                }
                batches.push(batch);
            }
            Ok(Some(Err(error))) => break Some(Err(error)),
            Err(_) => break None,
        }
    };

    let prefix = stream::iter(batches.into_iter().map(Ok).chain(pending));
    Ok(ProbedSource::Streaming(Box::pin(
        RecordBatchStreamAdapter::new(schema, prefix.chain(input)),
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::{RecordBatch, UInt32Array, record_batch};
    use datafusion::error::DataFusionError;
    use futures::TryStreamExt;
    use std::sync::Arc;

    #[tokio::test(start_paused = true)]
    async fn timeout_keeps_one_shot_input_in_order() {
        let first = record_batch!(("id", UInt32, [1])).unwrap();
        let second = record_batch!(("id", UInt32, [2])).unwrap();
        let expected = vec![first.clone(), second.clone()];
        let source = stream::iter([Ok(first.clone())]).chain(stream::once(async move {
            tokio::time::sleep(TIMEOUT * 2).await;
            Ok(second)
        }));
        let input = Box::pin(RecordBatchStreamAdapter::new(first.schema(), source));
        let ProbedSource::Streaming(rest) = probe(input).await.unwrap() else {
            panic!("the source was still pending");
        };
        assert_eq!(rest.try_collect::<Vec<_>>().await.unwrap(), expected);
    }

    #[tokio::test]
    async fn empty_and_exact_limit_eof_preserve_declared_schema() {
        let batch = record_batch!(("id", UInt32, [1])).unwrap();
        let schema = batch.schema();
        for batches in [Vec::new(), vec![batch; MAX_BATCHES]] {
            let input = Box::pin(RecordBatchStreamAdapter::new(
                schema.clone(),
                stream::iter(batches.into_iter().map(Ok)),
            ));
            let ProbedSource::Complete(table) = probe(input).await.unwrap() else {
                panic!("the source reached EOF within the limit");
            };
            use datafusion::catalog::TableProvider;
            assert_eq!(table.schema(), schema);
        }
    }

    #[tokio::test]
    async fn oversized_batch_stops_probing_and_preserves_typed_error() {
        let batch = record_batch!(("id", UInt32, [1])).unwrap();
        let oversized = RecordBatch::try_new(
            batch.schema(),
            vec![Arc::new(UInt32Array::from_value(7, MAX_ROWS + 1))],
        )
        .unwrap();
        let source =
            stream::iter([Ok(batch.clone()), Ok(oversized.clone())]).chain(stream::once(async {
                Err(DataFusionError::External("source error".into()))
            }));
        let input = Box::pin(RecordBatchStreamAdapter::new(batch.schema(), source));
        let ProbedSource::Streaming(mut rest) = probe(input).await.unwrap() else {
            panic!("the second batch exceeded the row limit");
        };
        assert_eq!(rest.next().await.unwrap().unwrap(), batch);
        assert_eq!(rest.next().await.unwrap().unwrap(), oversized);
        assert!(matches!(
            rest.next().await,
            Some(Err(DataFusionError::External(_)))
        ));
        assert!(rest.next().await.is_none());
    }
}
