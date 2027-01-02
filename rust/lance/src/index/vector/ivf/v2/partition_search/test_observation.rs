// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::future::Future;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use tokio::sync::Semaphore;

use super::*;

tokio::task_local! {
    static SEARCH_TRACE: Arc<SearchTrace>;
}

#[derive(Default)]
pub(in crate::index::vector::ivf::v2) struct SearchTrace {
    pub force_whole: bool,
    pub use_pinned_bytes_for_scheduling: bool,
    pub chunk_bytes: Option<usize>,
    pub streaming_batch_cap: Option<usize>,
    pub task_bytes: Option<usize>,
    pub prepare_gate: Option<(usize, Arc<Semaphore>)>,
    pub chunks: Mutex<Vec<ChunkTrace>>,
    pub prepared: Mutex<Vec<PreparedProbe>>,
    pub pins: Count,
    pub pinned_bytes: Count,
    pub prepared_bytes: Count,
    pub scoring_bytes: Count,
}

#[derive(Debug, PartialEq, Eq)]
pub(in crate::index::vector::ivf::v2) struct ChunkTrace {
    pub probes: Vec<PreparedProbe>,
    pub ranges: Vec<Range<usize>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::index::vector::ivf::v2) struct PreparedProbe {
    pub partition: usize,
    pub scheduling_bytes: usize,
    pub pinned_bytes: usize,
}

#[derive(Default)]
pub(in crate::index::vector::ivf::v2) struct Count {
    pub current: AtomicUsize,
    pub peak: AtomicUsize,
}

impl Count {
    fn add(&self, amount: usize) {
        let current = self.current.fetch_add(amount, Ordering::Relaxed) + amount;
        self.peak.fetch_max(current, Ordering::Relaxed);
    }

    fn remove(&self, amount: usize) {
        self.current.fetch_sub(amount, Ordering::Relaxed);
    }
}

impl SearchTrace {
    pub(in crate::index::vector::ivf::v2) async fn scope<T>(
        self: &Arc<Self>,
        query: impl Future<Output = T>,
    ) -> T {
        SEARCH_TRACE.scope(self.clone(), query).await
    }
}

pub(in crate::index::vector::ivf::v2) fn current() -> Option<Arc<SearchTrace>> {
    SEARCH_TRACE.try_with(Arc::clone).ok()
}

pub(super) fn record_chunk<'a>(
    chunk: impl Iterator<Item = &'a dyn PreparedPartition>,
    ranges: &[Range<usize>],
) {
    if let Some(trace) = current() {
        trace.chunks.lock().unwrap().push(ChunkTrace {
            probes: chunk.map(|probe| probe.observation().unwrap()).collect(),
            ranges: ranges.to_vec(),
        });
    }
}

pub(super) fn observe_prepare(
    trace: Option<Arc<SearchTrace>>,
    partition: usize,
    prepared: BoxFuture<'static, Result<Box<dyn PreparedPartition>>>,
) -> BoxFuture<'static, Result<Box<dyn PreparedPartition>>> {
    let Some(trace) = trace else {
        return prepared;
    };
    Box::pin(async move {
        if let Some((gated_partition, gate)) = &trace.prepare_gate
            && partition == *gated_partition
        {
            // Closing the semaphore releases speculative prepare after stream EOF.
            let _ = gate.acquire().await;
        }
        let prepared = prepared.await?;
        let pinned_bytes = prepared.pinned_size_bytes();
        let probe = PreparedProbe {
            partition,
            scheduling_bytes: if trace.use_pinned_bytes_for_scheduling {
                pinned_bytes
            } else {
                prepared.size_bytes()
            },
            pinned_bytes,
        };
        trace.prepared.lock().unwrap().push(probe);
        trace.pins.add(1);
        trace.pinned_bytes.add(probe.pinned_bytes);
        trace.prepared_bytes.add(probe.pinned_bytes);
        Ok(Box::new(ObservedPartition {
            prepared,
            pin: PinTrace {
                trace,
                probe,
                scoring: false,
            },
        }) as Box<dyn PreparedPartition>)
    })
}

struct ObservedPartition {
    prepared: Box<dyn PreparedPartition>,
    pin: PinTrace,
}

struct PinTrace {
    trace: Arc<SearchTrace>,
    probe: PreparedProbe,
    scoring: bool,
}

impl PinTrace {
    fn begin_scoring(&mut self) {
        self.trace.prepared_bytes.remove(self.probe.pinned_bytes);
        self.trace.scoring_bytes.add(self.probe.pinned_bytes);
        self.scoring = true;
    }
}

impl Drop for PinTrace {
    fn drop(&mut self) {
        let stage = if self.scoring {
            &self.trace.scoring_bytes
        } else {
            &self.trace.prepared_bytes
        };
        stage.remove(self.probe.pinned_bytes);
        self.trace.pinned_bytes.remove(self.probe.pinned_bytes);
        self.trace.pins.remove(1);
    }
}

impl PreparedPartition for ObservedPartition {
    fn size_bytes(&self) -> usize {
        self.pin.probe.scheduling_bytes
    }

    fn observation(&self) -> Option<PreparedProbe> {
        Some(self.pin.probe)
    }

    fn search(
        mut self: Box<Self>,
        metrics: &dyn MetricsCollector,
        scratch: &mut QueryScratch,
    ) -> Result<RecordBatch> {
        self.pin.begin_scoring();
        self.prepared.search(metrics, scratch)
    }

    fn accumulate_topk(
        mut self: Box<Self>,
        heap: &mut BinaryHeap<OrderedNode<u64>>,
        scratch: &mut QueryScratch,
        metrics: &dyn MetricsCollector,
    ) -> Result<()> {
        self.pin.begin_scoring();
        self.prepared.accumulate_topk(heap, scratch, metrics)
    }
}
