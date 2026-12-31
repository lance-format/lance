// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashMap;
use std::future::Future;
use std::sync::Arc;

use arrow::datatypes::UInt64Type;
use arrow_array::{RecordBatch, cast::AsArray};
use datafusion::error::{DataFusionError, Result as DataFusionResult};
use futures::{Stream, StreamExt, TryStreamExt, stream};
use lance_core::ROW_ID;
use lance_core::utils::address::RowAddress;
use lance_table::format::IndexMetadata;
use roaring::RoaringBitmap;

use super::translate_hits_to_row_ids;
use crate::dataset::rowids::{FragmentRowIdLookup, live_row_addr_to_row_id_lookup};
use crate::{Dataset, Error, Result};

fn hit_fragments(segments: &[IndexMetadata], batch: &RecordBatch) -> Result<Vec<u32>> {
    if batch.num_rows() == 0 {
        return Ok(Vec::new());
    }
    let addresses = batch
        .column_by_name(ROW_ID)
        .ok_or_else(|| Error::internal("vector search result has no row-id column"))?
        .as_primitive::<UInt64Type>();
    let fragments: RoaringBitmap = addresses
        .values()
        .iter()
        .map(|&addr| RowAddress::from(addr).fragment_id())
        .collect();
    // A segment without a bitmap may cover any live fragment.
    Ok(fragments
        .iter()
        .filter(|id| {
            segments.iter().any(|segment| {
                segment
                    .fragment_bitmap
                    .as_ref()
                    .is_none_or(|bitmap| bitmap.contains(*id))
            })
        })
        .collect())
}

/// Batch IVF and WARP have already merged the top-k across all segments.
pub(super) async fn translate_top_k_to_row_ids(
    dataset: &Dataset,
    segments: &[IndexMetadata],
    address_domain: bool,
    batch: RecordBatch,
) -> DataFusionResult<RecordBatch> {
    if !address_domain || !dataset.manifest.uses_stable_row_ids() || batch.num_rows() == 0 {
        return Ok(batch);
    }
    let fragments = hit_fragments(segments, &batch)?;
    let lookup = live_row_addr_to_row_id_lookup(dataset, fragments).await?;
    translate_hits_to_row_ids(batch, lookup)
}

/// Keep one lookup per segment: another segment's coverage must not make a
/// stale hit live. Direct take already combines the selected segments.
pub(super) fn translate_hit_stream(
    dataset: Arc<Dataset>,
    indices: Arc<Vec<IndexMetadata>>,
    segment: Option<usize>,
    address_domain: bool,
    hits: impl Stream<Item = DataFusionResult<RecordBatch>> + Send + 'static,
) -> stream::BoxStream<'static, DataFusionResult<RecordBatch>> {
    if !address_domain || !dataset.manifest.uses_stable_row_ids() {
        return hits.boxed();
    }
    let batches = hits.map(move |batch| {
        let batch = batch?;
        let segments = match segment {
            Some(i) => std::slice::from_ref(&indices[i]),
            None => indices.as_slice(),
        };
        let ids = hit_fragments(segments, &batch)?;
        Ok((batch, ids))
    });
    let ctx = Arc::new(dataset.table_view().read_context());
    let parallelism = dataset.table_state.storage.io_parallelism();
    load_and_translate(batches, parallelism, move |id| async move {
        let Some(fragment) = dataset.find_fragment(u64::from(id)) else {
            return Ok(None);
        };
        FragmentRowIdLookup::load(&ctx, fragment).await.map(Some)
    })
    .boxed()
}

/// One ordered window of fragment loads spans partition boundaries. Attach
/// each batch to its last new fragment (or a no-op if it has none). This
/// bounds both I/O and queued batches, even when every hit is a repeat.
fn load_and_translate<Fut>(
    batches: impl Stream<Item = DataFusionResult<(RecordBatch, Vec<u32>)>>,
    parallelism: usize,
    load: impl FnOnce(u32) -> Fut + Clone,
) -> impl Stream<Item = DataFusionResult<RecordBatch>>
where
    Fut: Future<Output = Result<Option<FragmentRowIdLookup>>>,
{
    let mut scheduled = RoaringBitmap::new();
    let loads = batches
        .map_ok(move |(batch, mut ids)| {
            ids.retain(|id| scheduled.insert(*id));
            let last = ids.pop();
            let jobs = ids
                .into_iter()
                .map(|id| (Some(id), None))
                .chain(std::iter::once((last, Some(batch))));
            stream::iter(jobs.map(Ok::<_, DataFusionError>))
        })
        .try_flatten()
        .map(move |job| {
            let load = load.clone();
            async move {
                let (id, batch) = job?;
                let entry = match id {
                    Some(id) => load(id).await?.map(|lookup| (id, lookup)),
                    None => None,
                };
                Ok::<_, DataFusionError>((entry, batch))
            }
        })
        .buffered(parallelism);

    // Ordered delivery means every previously scheduled lookup is available
    // when a batch needs it, even if a later load completed first.
    stream::try_unfold(
        (Box::pin(loads), HashMap::new()),
        |(mut loads, mut fragments)| async move {
            while let Some((entry, batch)) = loads.try_next().await? {
                if let Some((id, lookup)) = entry {
                    fragments.insert(id, lookup);
                }
                if let Some(mut batch) = batch {
                    if batch.num_rows() != 0 {
                        batch = translate_hits_to_row_ids(batch, |addr| {
                            let address = RowAddress::from(addr);
                            fragments
                                .get(&address.fragment_id())?
                                .get(address.row_offset())
                        })?;
                    }
                    return Ok(Some((batch, (loads, fragments))));
                }
            }
            Ok(None)
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use lance_table::rowids::RowIdSequence;
    use tokio::sync::{mpsc, oneshot};
    use tokio_stream::wrappers::UnboundedReceiverStream;

    #[tokio::test]
    async fn pipelines_loads_across_batches_in_order() {
        let addr = |id| u64::from(RowAddress::new_from_parts(id, 0));
        let hits =
            arrow_array::record_batch!((ROW_ID, UInt64, [addr(0), addr(0), addr(1), addr(2)]))
                .unwrap();
        let (send, input) = mpsc::unbounded_channel();
        let batches = UnboundedReceiverStream::new(input);
        let (start, mut started) = mpsc::unbounded_channel();
        let mut results = load_and_translate(batches, 2, move |id| async move {
            let (release, wait) = oneshot::channel();
            start.send((id, release)).unwrap();
            wait.await.unwrap();
            let row = 100 + u64::from(id);
            let sequence = Arc::new(RowIdSequence::from(row..row + 1));
            Ok(Some(FragmentRowIdLookup::new(sequence, None)))
        })
        .boxed();

        send.send(Ok((hits.slice(0, 1), vec![0]))).unwrap();
        assert!(futures::poll!(results.next()).is_pending());
        let (first, release_first) = started.try_recv().unwrap();
        // The next batches arrive while fragment 0 is pending. Only
        // fragment 1 should join it in the two-slot window.
        send.send(Ok((hits.slice(1, 2), vec![0, 1]))).unwrap();
        send.send(Ok((hits.slice(3, 1), vec![2]))).unwrap();
        assert!(futures::poll!(results.next()).is_pending());
        let (second, release_second) = started.try_recv().unwrap();
        assert_eq!((first, second), (0, 1));
        assert!(started.try_recv().is_err());
        release_second.send(()).unwrap();
        assert!(futures::poll!(results.next()).is_pending());
        release_first.send(()).unwrap();
        for expected in [&[100][..], &[100, 101]] {
            let batch = results.try_next().await.unwrap().unwrap();
            assert_eq!(
                batch[ROW_ID].as_primitive::<UInt64Type>().values(),
                expected
            );
        }
        assert!(futures::poll!(results.next()).is_pending());
        let (third, release_third) = started.try_recv().unwrap();
        assert_eq!(third, 2);
        release_third.send(()).unwrap();
        let last = results.try_next().await.unwrap().unwrap();
        assert_eq!(last[ROW_ID].as_primitive::<UInt64Type>().values(), &[102]);
        drop(send);
        assert!(results.try_next().await.unwrap().is_none());
        assert!(started.try_recv().is_err());
    }

    #[tokio::test]
    async fn failed_load_stops_translation_before_repeated_hits() {
        let hits = arrow_array::record_batch!((ROW_ID, UInt64, [0])).unwrap();
        let batches = stream::iter([
            Ok((hits.slice(0, 0), vec![])),
            Ok((hits.clone(), vec![0])),
            Ok((hits, vec![0])),
        ]);
        let mut results = load_and_translate(batches, 3, |_| async {
            Err(Error::io("lineage read failed"))
        })
        .boxed();
        assert_eq!(results.try_next().await.unwrap().unwrap().num_rows(), 0);
        let err = results.try_next().await.unwrap_err();
        assert!(matches!(err, DataFusionError::External(_)));
        assert!(err.to_string().contains("lineage read failed"));
        assert!(results.try_next().await.unwrap().is_none());
    }
}
