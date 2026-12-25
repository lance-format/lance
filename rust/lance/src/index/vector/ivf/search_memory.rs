// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::any::Any;
use std::future::Future;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use datafusion::execution::memory_pool::{
    MemoryConsumer, MemoryLimit, MemoryPool, MemoryReservation,
};
use futures::future::Either;
use futures::{Stream, StreamExt, stream};
use tokio::sync::Notify;

use lance_index::vector::VectorIndex;
use lance_io::read_budget::Reservation;

use super::v2::quantized_partition_inputs;

/// One registration and one progress exception for an IVF search across all of
/// its segments. Request admission must budget for the peak of one partition:
/// even a full task pool must let an idle search start one probe. Recorded
/// payload bytes measure encoded storage, so the admission estimate must also
/// allow for decoding and scoring scratch.
pub struct PartitionSearchMemory {
    consumer: MemoryReservation,
    admissions: Mutex<()>,
    in_flight: AtomicUsize,
    released: Notify,
}

/// When the layout cannot size a partition before loading it, only that
/// partition can run until its buffers are released.
const UNKNOWN_SIZE_IN_FLIGHT: usize = usize::MAX;

impl PartitionSearchMemory {
    pub(crate) fn for_pool(pool: &Arc<dyn MemoryPool>) -> Option<Arc<Self>> {
        if matches!(pool.memory_limit(), MemoryLimit::Infinite) {
            return None;
        }
        Some(Arc::new(Self {
            consumer: MemoryConsumer::new("IVF partition search").register(pool),
            admissions: Mutex::new(()),
            in_flight: AtomicUsize::new(0),
            released: Notify::new(),
        }))
    }

    fn try_reserve(self: &Arc<Self>, bytes: Option<usize>) -> Option<Arc<PartitionReservation>> {
        // Serialize the decision to overdraw across segments. Drops return the
        // charge and update the count without acquiring the admission lock.
        let _admission = self
            .admissions
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if self.in_flight.load(Ordering::Acquire) == UNKNOWN_SIZE_IN_FLIGHT {
            return None;
        }
        let reserved = self.consumer.new_empty();
        if let Some(bytes) = bytes {
            if bytes != 0 && reserved.try_grow(bytes).is_err() {
                if self.in_flight.load(Ordering::Acquire) != 0 {
                    return None;
                }
                reserved.grow(bytes);
            }
            self.in_flight.fetch_add(1, Ordering::Release);
        } else {
            if self.in_flight.load(Ordering::Acquire) != 0 {
                return None;
            }
            self.in_flight
                .store(UNKNOWN_SIZE_IN_FLIGHT, Ordering::Release);
        }
        Some(Arc::new(PartitionReservation {
            pool: Some(PoolAdmission {
                search: self.clone(),
                reserved,
                is_unknown_size: bytes.is_none(),
            }),
            read: Mutex::default(),
            resident: OnceLock::new(),
            admitted: OnceLock::new(),
        }))
    }

    async fn reserve(self: &Arc<Self>, bytes: Option<usize>) -> Arc<PartitionReservation> {
        loop {
            // Observe releases that race with the admission attempt, including
            // the last in-flight probe, which hands off the progress exception.
            let released = self.released.notified();
            tokio::pin!(released);
            released.as_mut().enable();
            if let Some(reservation) = self.try_reserve(bytes) {
                return reservation;
            }
            released.await;
        }
    }
}

/// Kept by the prepared buffers, including work already sent to the CPU pool.
pub struct PartitionReservation {
    pool: Option<PoolAdmission>,
    /// Read memory budget charges for partition data no cache keeps.
    read: Mutex<Vec<Reservation>>,
    /// Pin fully resident quantized inputs so eviction after a zero-byte
    /// admission cannot force a reload.
    resident: OnceLock<ResidentInputs>,
    /// The segment search and partition that admitted this reservation.
    admitted: OnceLock<(Arc<()>, usize)>,
}

/// Type-erased cache entries for the loader of the same index and partition.
pub type ResidentInputs = Arc<dyn Any + Send + Sync>;

/// Inputs available at admission for a quantized batch search.
pub enum PartitionInputs {
    /// All required entries are pinned for the loader.
    Resident(ResidentInputs),
    /// Estimated bytes to load the partition, including any unpinned entries.
    Load(u64),
}

impl PartitionReservation {
    /// The holder of a partition searched without a task-pool limit.
    pub(crate) fn unpooled() -> Arc<Self> {
        Arc::new(Self {
            pool: None,
            read: Mutex::default(),
            resident: OnceLock::new(),
            admitted: OnceLock::new(),
        })
    }

    /// Return the pinned inputs if their type matches the loader.
    pub(crate) fn resident<T: Send + Sync + 'static>(&self) -> Option<Arc<T>> {
        self.resident.get()?.clone().downcast().ok()
    }

    /// A positive task reservation replaces the read charge. Unpooled searches
    /// and zero-byte admissions keep the read charge through scoring.
    pub(crate) fn hold_read(&self, reservation: Reservation) {
        if self
            .pool
            .as_ref()
            .is_none_or(|pool| pool.reserved.size() == 0)
        {
            self.read
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(reservation);
        }
    }
}

struct PoolAdmission {
    search: Arc<PartitionSearchMemory>,
    reserved: MemoryReservation,
    is_unknown_size: bool,
}

impl Drop for PoolAdmission {
    fn drop(&mut self) {
        self.reserved.free();
        if self.is_unknown_size {
            self.search.in_flight.store(0, Ordering::Release);
        } else {
            self.search.in_flight.fetch_sub(1, Ordering::Release);
        }
        self.search.released.notify_waiters();
    }
}

/// The loader determines which cache entries count toward admission.
/// For example, RaBitQ reranking bypasses the plane cache.
#[derive(Clone, Copy)]
enum PartitionLoad {
    Search,
    QuantizedBatch { is_reranking: bool },
}

/// A segment's size metadata paired with the common search reservation.
#[derive(Clone)]
pub struct SegmentSearchMemory {
    search: Arc<PartitionSearchMemory>,
    /// Shared by the clones of one segment's search to identify its admissions.
    segment: Arc<()>,
    partition_bytes: Option<Arc<[u64]>>,
    index: Option<(Arc<dyn VectorIndex>, PartitionLoad)>,
}

impl SegmentSearchMemory {
    pub(crate) fn new(search: Arc<PartitionSearchMemory>, index: &Arc<dyn VectorIndex>) -> Self {
        Self::with_load(search, index, PartitionLoad::Search)
    }

    pub(crate) fn for_quantized_batch(
        search: Arc<PartitionSearchMemory>,
        index: &Arc<dyn VectorIndex>,
        is_reranking: bool,
    ) -> Self {
        Self::with_load(
            search,
            index,
            PartitionLoad::QuantizedBatch { is_reranking },
        )
    }

    fn with_load(
        search: Arc<PartitionSearchMemory>,
        index: &Arc<dyn VectorIndex>,
        load: PartitionLoad,
    ) -> Self {
        let partition_bytes = match index.ivf_partition_payload_bytes() {
            Ok(bytes) => bytes.map(Arc::from),
            Err(error) => {
                // Size metadata is advisory for search. Reading the partition
                // still performs the ordinary format and partition validation.
                tracing::debug!(%error, "IVF partition payload sizes are unavailable");
                None
            }
        };
        Self {
            search,
            segment: Arc::default(),
            partition_bytes,
            index: Some((index.clone(), load)),
        }
    }

    /// Prefer the loader's estimate or pinned inputs over the recorded payload.
    /// Without a usable size the partition runs alone.
    async fn inputs(&self, partition: usize) -> (Option<usize>, Option<ResidentInputs>) {
        let load = match &self.index {
            Some((index, PartitionLoad::Search)) => index.ivf_partition_load_bytes(partition).await,
            Some((index, PartitionLoad::QuantizedBatch { is_reranking })) => {
                match quantized_partition_inputs(index.as_ref(), partition, *is_reranking).await {
                    Ok(Some(PartitionInputs::Resident(entries))) => {
                        return (Some(0), Some(entries));
                    }
                    Ok(Some(PartitionInputs::Load(bytes))) => Ok(Some(bytes)),
                    Ok(None) => Ok(None),
                    Err(error) => Err(error),
                }
            }
            None => Ok(None),
        }
        .unwrap_or_else(|error| {
            tracing::debug!(%error, partition, "IVF partition load size is unavailable");
            None
        });
        let bytes = load
            .or_else(|| {
                self.partition_bytes
                    .as_ref()
                    .and_then(|bytes| bytes.get(partition).copied())
            })
            .and_then(|bytes| usize::try_from(bytes).ok());
        (bytes, None)
    }

    pub(crate) async fn try_reserve(&self, partition: usize) -> Option<Arc<PartitionReservation>> {
        let (bytes, resident) = self.inputs(partition).await;
        let reservation = self.search.try_reserve(bytes)?;
        Some(self.admit(reservation, partition, resident))
    }

    pub(crate) async fn reserve(&self, partition: usize) -> Arc<PartitionReservation> {
        let (bytes, resident) = self.inputs(partition).await;
        let reservation = self.search.reserve(bytes).await;
        self.admit(reservation, partition, resident)
    }

    fn admit(
        &self,
        reservation: Arc<PartitionReservation>,
        partition: usize,
        resident: Option<ResidentInputs>,
    ) -> Arc<PartitionReservation> {
        if let Some(resident) = resident {
            let _ = reservation.resident.set(resident);
        }
        let _ = reservation.admitted.set((self.segment.clone(), partition));
        reservation
    }

    /// Whether this segment's search admitted `reservation` for `partition`.
    pub(crate) fn admitted(&self, reservation: &PartitionReservation, partition: usize) -> bool {
        reservation
            .admitted
            .get()
            .is_some_and(|(segment, id)| Arc::ptr_eq(segment, &self.segment) && *id == partition)
    }
}

#[cfg(test)]
impl SegmentSearchMemory {
    pub(crate) fn with_partition_bytes(search: Arc<PartitionSearchMemory>, bytes: &[u64]) -> Self {
        Self {
            search,
            segment: Arc::default(),
            partition_bytes: Some(Arc::from(bytes)),
            index: None,
        }
    }
}

// The cross-crate VectorIndex trait has no execution context. Keep the scope
// to individual calls made by the physical search plan. Native IVF captures
// the context before returning streams or handing off work to another task.
tokio::task_local! {
    static SEARCH_MEMORY: Option<SegmentSearchMemory>;
    static PARTITION_MEMORY: Option<Arc<PartitionReservation>>;
}

pub async fn with_search_memory<F: Future>(
    memory: Option<SegmentSearchMemory>,
    search: F,
) -> F::Output {
    SEARCH_MEMORY.scope(memory, search).await
}

pub fn search_memory() -> Option<SegmentSearchMemory> {
    SEARCH_MEMORY.try_with(Clone::clone).ok().flatten()
}

/// Runs `search` for one partition in `reservation`'s scope, or, when no task
/// pool limits the search, in the scope of a new holder.
pub async fn with_partition_memory<F: Future>(
    reservation: Option<Arc<PartitionReservation>>,
    search: F,
) -> F::Output {
    let reservation = reservation.unwrap_or_else(PartitionReservation::unpooled);
    PARTITION_MEMORY.scope(Some(reservation), search).await
}

/// Runs `load` with a new partition holder and returns the holder too, for a
/// caller that scores what it loaded after `load` returns: dropping the holder
/// releases the read reservations it keeps.
pub async fn with_partition_holder<F: Future>(load: F) -> (F::Output, Arc<PartitionReservation>) {
    let holder = PartitionReservation::unpooled();
    let output = with_partition_memory(Some(holder.clone()), load).await;
    (output, holder)
}

pub fn partition_memory() -> Option<Arc<PartitionReservation>> {
    PARTITION_MEMORY.try_with(Clone::clone).ok().flatten()
}

pub struct AdmittedPartition<T> {
    pub(crate) probe: T,
    pub(crate) reservation: Option<Arc<PartitionReservation>>,
}

/// Admit partitions in the order they will be consumed. If a chunk cannot
/// obtain its next reservation, emit `None` before waiting. This lets the
/// consumer score its partially prepared chunk and release its own capacity.
pub fn admit_partitions<T, St, F>(
    partitions: St,
    memory: Option<SegmentSearchMemory>,
    partition_id: F,
) -> impl Stream<Item = Option<AdmittedPartition<T>>>
where
    St: Stream<Item = T> + Unpin,
    F: Fn(&T) -> usize + Clone,
{
    let Some(memory) = memory else {
        return Either::Left(partitions.map(|probe| {
            Some(AdmittedPartition {
                probe,
                reservation: Some(PartitionReservation::unpooled()),
            })
        }));
    };
    Either::Right(stream::unfold(
        (partitions, None),
        move |(mut partitions, waiting)| {
            let memory = memory.clone();
            let partition_id = partition_id.clone();
            async move {
                if let Some((probe, id)) = waiting {
                    let reservation = Some(memory.reserve(id).await);
                    return Some((
                        Some(AdmittedPartition { probe, reservation }),
                        (partitions, None),
                    ));
                }
                let probe = partitions.next().await?;
                let id = partition_id(&probe);
                match memory.try_reserve(id).await {
                    Some(reservation) => Some((
                        Some(AdmittedPartition {
                            probe,
                            reservation: Some(reservation),
                        }),
                        (partitions, None),
                    )),
                    None => Some((None, (partitions, Some((probe, id))))),
                }
            }
        },
    ))
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;
    use std::task::Poll;

    use datafusion::execution::memory_pool::{GreedyMemoryPool, TrackConsumersPool};
    use futures::poll;
    use lance_io::read_budget::{QueryId, ReadMemoryBudget};

    use super::*;

    #[tokio::test]
    async fn ivf_admission_shares_one_progress_exception_and_recovers_parallelism() {
        let tracked = Arc::new(TrackConsumersPool::new(
            GreedyMemoryPool::new(10),
            NonZeroUsize::MIN,
        ));
        let pool: Arc<dyn MemoryPool> = tracked.clone();
        let other = MemoryConsumer::new("other operator").register(&pool);
        other.try_grow(10).unwrap();
        let search = PartitionSearchMemory::for_pool(&pool).unwrap();
        let first = SegmentSearchMemory::with_partition_bytes(search.clone(), &[4]);
        let second = first.clone();

        let active = first.reserve(0).await;
        assert_eq!(pool.reserved(), 14);
        assert!(tracked.report_top(2).contains("IVF partition search"));
        let waiting = second.reserve(0);
        tokio::pin!(waiting);
        assert!(matches!(poll!(&mut waiting), Poll::Pending));
        assert_eq!(pool.reserved(), 14);

        drop(other);
        drop(active);
        let first = waiting.await;
        let second = search.try_reserve(Some(4)).unwrap();
        assert!(search.try_reserve(Some(4)).is_none());
        assert_eq!(pool.reserved(), 8);
        drop((first, second));
        assert_eq!(pool.reserved(), 0);
    }

    #[rstest::rstest]
    #[case::charged(Some(4), 0)]
    #[case::zero_bytes(Some(0), 2)]
    #[case::unknown_size(None, 2)]
    #[tokio::test]
    async fn ivf_pool_charge_replaces_the_read_charge_only_when_nonzero(
        #[case] admitted: Option<usize>,
        #[case] read_held: u64,
    ) {
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(8));
        let search = PartitionSearchMemory::for_pool(&pool).unwrap();
        let budget = Arc::new(ReadMemoryBudget::new(8));
        let partition = search.try_reserve(admitted).unwrap();
        let read = budget
            .reader(QueryId::unique())
            .admission()
            .reserve(2)
            .await;
        partition.hold_read(read);
        assert_eq!(pool.reserved(), admitted.unwrap_or_default());
        assert_eq!(budget.reserved_bytes(), read_held);
        drop(partition);
        assert_eq!(budget.reserved_bytes(), 0);
        assert_eq!(pool.reserved(), 0);
    }

    #[tokio::test]
    async fn ivf_cancelled_preparation_releases_its_reservation() {
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(4));
        let search = PartitionSearchMemory::for_pool(&pool).unwrap();
        let segment = SegmentSearchMemory::with_partition_bytes(search.clone(), &[4, 1]);
        let preparing = admit_partitions(stream::iter([0, 1]), Some(segment), |id| *id)
            .map(|probe| async move {
                let _preparing = probe?;
                std::future::pending::<Option<()>>().await
            })
            .buffered(2);
        let mut preparing = Box::pin(preparing);
        assert!(matches!(poll!(preparing.next()), Poll::Pending));
        assert_eq!(pool.reserved(), 4);
        drop(preparing);
        assert_eq!(pool.reserved(), 0);
        assert!(search.try_reserve(Some(4)).is_some());
    }

    #[tokio::test]
    async fn ivf_admission_identifies_its_segment_and_partition() {
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(8));
        let search = PartitionSearchMemory::for_pool(&pool).unwrap();
        let segment = SegmentSearchMemory::with_partition_bytes(search.clone(), &[2, 4]);
        let other = SegmentSearchMemory::with_partition_bytes(search, &[2, 4]);
        let admitted = segment.try_reserve(0).await.unwrap();
        assert!(segment.clone().admitted(&admitted, 0));
        assert!(!segment.admitted(&admitted, 1));
        assert!(!other.admitted(&admitted, 0));
        assert!(!segment.admitted(&PartitionReservation::unpooled(), 0));
    }

    #[tokio::test]
    async fn ivf_admission_flushes_before_waiting_for_capacity() {
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(8));
        let search = PartitionSearchMemory::for_pool(&pool).unwrap();
        let segment = SegmentSearchMemory::with_partition_bytes(search, &[4, 4, 1]);
        let prepared = admit_partitions(stream::iter([0, 1, 2]), Some(segment), |id| *id);
        tokio::pin!(prepared);
        let first = prepared.next().await.unwrap().unwrap();
        let second = prepared.next().await.unwrap().unwrap();
        assert_eq!((first.probe, second.probe), (0, 1));
        assert_eq!(pool.reserved(), 8);
        assert!(prepared.next().await.unwrap().is_none());
        let waiting = prepared.next();
        tokio::pin!(waiting);
        assert!(matches!(poll!(&mut waiting), Poll::Pending));
        drop(first);
        let third = waiting.await.unwrap().unwrap();
        assert_eq!(third.probe, 2);
        assert_eq!(pool.reserved(), 5);
        drop((second, third));
        assert_eq!(pool.reserved(), 0);
    }
}
