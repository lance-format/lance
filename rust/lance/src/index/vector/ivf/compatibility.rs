// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Vector segment query contracts and validation before transaction publication.

#[cfg(test)]
use std::sync::atomic::{AtomicUsize, Ordering};
use std::{
    borrow::Cow,
    collections::{BTreeMap, HashMap},
    ops::Range,
    sync::Arc,
};

use arrow_schema::DataType;
use bytes::{Bytes, BytesMut};
use futures::{FutureExt, StreamExt, TryStreamExt, future::BoxFuture, stream};
use lance_core::{
    Error, Result,
    cache::{CacheKey, LanceCache},
    deepsize::DeepSizeOf,
    utils::io_stats::IoStatsRecorder,
};
use lance_file::{
    reader::{FOOTER_LEN, FileReader, FileReaderOptions},
    versions::OpenedFileReader,
};
use lance_index::{
    INDEX_AUXILIARY_FILE_NAME, INDEX_FILE_NAME, INDEX_METADATA_SCHEMA_KEY, IndexMetadata,
    IndexType,
    metrics::NoOpMetricsCollector,
    vector::{
        VectorIndex,
        bq::builder::RabitQuantizer,
        flat::index::{FlatBinQuantizer, FlatIndex, FlatQuantizer},
        hnsw::HNSW,
        pq::ProductQuantizer,
        quantizer::QuantizationType,
        sq::ScalarQuantizer,
        v3::subindex::SubIndexType,
    },
};
use lance_io::storage::Path;
use lance_io::{
    scheduler::{FileScheduler, ScanScheduler, SchedulerConfig},
    storage::Storage,
    traits::Reader,
    utils::{CachedFileSize, read_version},
};
use lance_linalg::distance::DistanceType;
use lance_table::{
    format::{IndexMetadata as TableIndexMetadata, Manifest},
    transaction::action::Action,
};
use uuid::Uuid;

use super::v2::{IVFIndex, IvfOpenContext};
use crate::{
    dataset::{Dataset, transaction::Operation},
    index::{
        DatasetIndexExt,
        append::is_definition_only_segment,
        frag_reuse::{
            CompatibilityFriSession, OpenPurpose, SegmentRemappingPlan,
            open_row_id_remapping_with_session,
        },
        loading::resolve_index_column,
        vector::{
            check_vector_identity_domain,
            utils::{get_vector_type, infer_vector_dim},
        },
    },
};

/// Maximum initial tail bytes read by Tier-1 compatibility probing before
/// inspecting the 40-byte Lance v2 footer and GBO table.
const COMPAT_INITIAL_TAIL_READ_BYTES: u64 = 64 * 1024;

/// Maximum total metadata bytes (GBO + column metadata + schema) permitted
/// during concurrent Tier-1 compatibility probing. Larger declarations route
/// sequentially to Tier-2 fallback before issuing expanded reads or allocations.
const MAX_COMPAT_METADATA_BYTES: u64 = 8 * 1024 * 1024;

const LANCE_MAGIC: &[u8; 4] = b"LANC";

#[cfg(test)]
#[derive(Default)]
struct CompatOpenStats {
    full_opens: AtomicUsize,
    live_indices: AtomicUsize,
    max_live_indices: AtomicUsize,
}

#[cfg(test)]
tokio::task_local! {
    static COMPAT_OPEN_STATS: Arc<CompatOpenStats>;
}

/// Run an async operation under isolated task-local compatibility open-stats
/// instrumentation and return `(result, (full_opens, max_live_indices))`.
#[cfg(test)]
pub async fn with_compatibility_open_stats<F, T>(fut: F) -> (T, (usize, usize))
where
    F: std::future::Future<Output = T>,
{
    let stats = Arc::new(CompatOpenStats::default());
    let output = COMPAT_OPEN_STATS.scope(stats.clone(), fut).await;
    (
        output,
        (
            stats.full_opens.load(Ordering::SeqCst),
            stats.max_live_indices.load(Ordering::SeqCst),
        ),
    )
}

#[cfg(test)]
struct LiveCompatIndexGuard {
    stats: Option<Arc<CompatOpenStats>>,
}

#[cfg(test)]
impl LiveCompatIndexGuard {
    fn enter() -> Self {
        let stats = COMPAT_OPEN_STATS.try_with(Arc::clone).ok();
        if let Some(stats) = &stats {
            stats.full_opens.fetch_add(1, Ordering::SeqCst);
            let live = stats.live_indices.fetch_add(1, Ordering::SeqCst) + 1;
            stats.max_live_indices.fetch_max(live, Ordering::SeqCst);
        }
        Self { stats }
    }
}

#[cfg(test)]
impl Drop for LiveCompatIndexGuard {
    fn drop(&mut self) {
        if let Some(stats) = &self.stats {
            stats.live_indices.fetch_sub(1, Ordering::SeqCst);
        }
    }
}

/// Compact descriptor of a vector segment's query compatibility contract.
///
/// Extracted either from Tier-1 lightweight header + storage-metadata probing
/// (`full_opens == 0`) or from a single sequentially opened and immediately
/// dropped `Arc<dyn VectorIndex>` on Tier-2 fallback (`max_live <= 1`).
#[derive(Clone, Copy, Debug)]
pub struct VectorQueryCompatibility {
    metric_type: DistanceType,
    dimension: usize,
    sub_index_type: (SubIndexType, QuantizationType),
    quantizer_type: QuantizationType,
}

impl VectorQueryCompatibility {
    pub fn new(
        metric_type: DistanceType,
        dimension: usize,
        sub_index_type: (SubIndexType, QuantizationType),
        quantizer_type: QuantizationType,
    ) -> Self {
        Self {
            metric_type,
            dimension,
            sub_index_type,
            quantizer_type,
        }
    }

    pub fn from_index(index: &dyn VectorIndex) -> Self {
        Self {
            metric_type: index.metric_type(),
            dimension: super::vector_index_dimension(index),
            sub_index_type: index.sub_index_type(),
            quantizer_type: index.quantizer().quantization_type(),
        }
    }

    pub fn validate_segment(&self, idx: usize, other: &Self, operation: &str) -> Result<()> {
        if other.metric_type != self.metric_type {
            return Err(Error::index(format!(
                "{operation}: vector index segment {idx} has metric {:?}, expected {:?}",
                other.metric_type, self.metric_type
            )));
        }
        if other.dimension != self.dimension {
            return Err(Error::index(format!(
                "{operation}: vector index segment {idx} has dimension {}, expected {}",
                other.dimension, self.dimension
            )));
        }
        if std::mem::discriminant(&other.sub_index_type.0)
            != std::mem::discriminant(&self.sub_index_type.0)
            || other.sub_index_type.1 != self.sub_index_type.1
        {
            return Err(Error::index(format!(
                "{operation}: vector index segment {idx} has type {:?}, expected {:?}",
                other.sub_index_type, self.sub_index_type
            )));
        }
        if other.quantizer_type != self.quantizer_type {
            return Err(Error::index(format!(
                "{operation}: vector index segment {idx} has quantizer {:?}, expected {:?}",
                other.quantizer_type, self.quantizer_type
            )));
        }
        Ok(())
    }
}

/// Outcome of a concurrent Tier-1 lightweight compatibility probe for one segment.
pub enum CompatProbe {
    Resolved(VectorQueryCompatibility, VectorQueryContract),
    NeedsFullOpen,
}

/// Per-call handoff of already-validated vector segment query contracts from
/// `decide_segment_commit` to `validate_committed_vector_segments`.
///
/// Scoped strictly to a single `commit_existing_index_segments` invocation so
/// `validate_committed_vector_segments` does not redundantly re-probe or
/// Tier-2 full-open the exact same immutable segment metadata twice within one
/// commit attempt, while still validating any concurrent rebase additions or
/// raw `Operation::CreateIndex` commits from scratch.
#[derive(Clone, Debug, Default)]
pub struct PrevalidatedVectorContracts {
    entries: Arc<std::sync::Mutex<HashMap<Uuid, (TableIndexMetadata, VectorQueryContract)>>>,
}

impl PrevalidatedVectorContracts {
    pub fn clear(&self) {
        self.entries
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clear();
    }

    pub fn insert(&self, segment: TableIndexMetadata, contract: VectorQueryContract) {
        self.entries
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .insert(segment.uuid, (segment, contract));
    }

    pub fn get(&self, segment: &TableIndexMetadata) -> Option<VectorQueryContract> {
        self.entries
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .get(&segment.uuid)
            .filter(|(prev, _)| prev == segment)
            .map(|(_, contract)| *contract)
    }
}

pub(super) enum BoundedFileProbe {
    Ready {
        scheduler: FileScheduler,
        tail: Bytes,
        metadata_bytes: u64,
        needs_expanded_read: bool,
    },
    NeedsFullOpen,
}

/// Private range-reader wrapper that serves subranges within the already-fetched
/// `<= 64 KiB` tail directly from memory so `FileReader::try_open_for_dispatch`
/// / `FileReader::try_open` never issues a duplicate GET for the footer/metadata
/// while bypassing `SmallReader` whole-file reads.
#[derive(Debug)]
struct TailCachedRangeReader {
    inner: Arc<dyn Reader>,
    file_len: u64,
    tail_start: u64,
    tail: Bytes,
}

impl DeepSizeOf for TailCachedRangeReader {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        self.inner.deep_size_of_children(context) + self.tail.len()
    }
}

impl TailCachedRangeReader {
    fn slice_from_tail(&self, range: &Range<u64>) -> Option<Bytes> {
        if range.start >= self.tail_start && range.end <= self.file_len && range.start <= range.end
        {
            let rel_start = usize::try_from(range.start - self.tail_start).ok()?;
            let rel_end = usize::try_from(range.end - self.tail_start).ok()?;
            if rel_end <= self.tail.len() {
                return Some(self.tail.slice(rel_start..rel_end));
            }
        }
        None
    }

    fn split_overlapping_range(&self, range: &Range<u64>) -> Option<(Range<u64>, Bytes)> {
        if range.start < self.tail_start
            && range.end > self.tail_start
            && range.end <= self.file_len
        {
            let tail_prefix_len = usize::try_from(range.end - self.tail_start).ok()?;
            if tail_prefix_len <= self.tail.len() {
                return Some((
                    range.start..self.tail_start,
                    self.tail.slice(0..tail_prefix_len),
                ));
            }
        }
        None
    }

    fn stitch_prefix_and_tail(
        prefix_fut: BoxFuture<'static, lance_io::storage::Result<Bytes>>,
        tail_suffix: Bytes,
    ) -> BoxFuture<'static, lance_io::storage::Result<Bytes>> {
        async move {
            let prefix = prefix_fut.await?;
            let mut out = BytesMut::with_capacity(prefix.len() + tail_suffix.len());
            out.extend_from_slice(&prefix);
            out.extend_from_slice(&tail_suffix);
            Ok(out.freeze())
        }
        .boxed()
    }

    fn plan_batch(&self, ranges: Vec<Range<u64>>) -> (Vec<TailBatchPiece>, Vec<Range<u64>>) {
        let mut pieces = Vec::with_capacity(ranges.len());
        let mut remote = Vec::new();
        for range in ranges {
            if range.start == range.end {
                pieces.push(TailBatchPiece::Fixed(Bytes::new()));
            } else if let Some(bytes) = self.slice_from_tail(&range) {
                pieces.push(TailBatchPiece::Fixed(bytes));
            } else if let Some((prefix_range, tail_suffix)) = self.split_overlapping_range(&range) {
                remote.push(prefix_range);
                pieces.push(TailBatchPiece::Split(tail_suffix));
            } else {
                remote.push(range);
                pieces.push(TailBatchPiece::Remote);
            }
        }
        (pieces, remote)
    }

    fn assemble_batch(
        path: &Path,
        pieces: Vec<TailBatchPiece>,
        remote: Vec<Bytes>,
    ) -> lance_io::storage::Result<Vec<Bytes>> {
        let expected_remote = pieces
            .iter()
            .filter(|piece| !matches!(piece, TailBatchPiece::Fixed(_)))
            .count();
        if remote.len() != expected_remote {
            return Err(lance_io::storage::Error::Generic {
                store: "TailCachedRangeReader",
                source: format!(
                    "batched read for {path} returned {} remote ranges, expected {expected_remote}",
                    remote.len()
                )
                .into(),
            });
        }
        let mut remote = remote.into_iter();
        let mut out = Vec::with_capacity(pieces.len());
        for piece in pieces {
            match piece {
                TailBatchPiece::Fixed(bytes) => out.push(bytes),
                TailBatchPiece::Remote => out.push(remote.next().unwrap()),
                TailBatchPiece::Split(tail_suffix) => {
                    let prefix = remote.next().unwrap();
                    let mut combined = BytesMut::with_capacity(prefix.len() + tail_suffix.len());
                    combined.extend_from_slice(&prefix);
                    combined.extend_from_slice(&tail_suffix);
                    out.push(combined.freeze());
                }
            }
        }
        Ok(out)
    }
}

enum TailBatchPiece {
    Fixed(Bytes),
    Remote,
    Split(Bytes),
}

fn split_remote_batches(
    ranges: Vec<Range<u64>>,
    max_ranges: usize,
    max_bytes: u64,
) -> Vec<Vec<Range<u64>>> {
    let max_ranges = max_ranges.max(1);
    let mut batches = Vec::new();
    let mut current = Vec::new();
    let mut current_bytes = 0u64;
    for range in ranges {
        let len = range.end.saturating_sub(range.start);
        if !current.is_empty()
            && (current.len() >= max_ranges || current_bytes.saturating_add(len) > max_bytes)
        {
            batches.push(std::mem::take(&mut current));
            current_bytes = 0;
        }
        if len > max_bytes {
            batches.push(vec![range]);
            continue;
        }
        current.push(range);
        current_bytes = current_bytes.saturating_add(len);
        if current.len() >= max_ranges {
            batches.push(std::mem::take(&mut current));
            current_bytes = 0;
        }
    }
    if !current.is_empty() {
        batches.push(current);
    }
    batches
}

fn fetch_tail_remote_batch(
    inner: Arc<dyn Reader>,
    batch: Vec<Range<u64>>,
    stats: Option<Arc<dyn IoStatsRecorder>>,
) -> BoxFuture<'static, lance_io::storage::Result<Vec<Bytes>>> {
    if batch.len() == 1 {
        let range = batch[0].clone();
        let fut = match stats {
            Some(stats) => inner.get_range_with_stats_u64(range, stats),
            None => inner.get_range_u64(range),
        };
        async move { fut.await.map(|bytes| vec![bytes]) }.boxed()
    } else if let Some(stats) = stats {
        inner.get_ranges_with_stats_u64(batch, stats)
    } else {
        inner.get_ranges_u64(batch)
    }
}

async fn fetch_tail_remote_batches(
    inner: Arc<dyn Reader>,
    batches: Vec<Vec<Range<u64>>>,
    stats: Option<Arc<dyn IoStatsRecorder>>,
) -> lance_io::storage::Result<Vec<Bytes>> {
    if batches.is_empty() {
        return Ok(Vec::new());
    }
    if batches.len() == 1 {
        return fetch_tail_remote_batch(inner, batches.into_iter().next().unwrap(), stats).await;
    }
    let parallelism = inner.io_parallelism().max(1);
    let futures = batches
        .into_iter()
        .map(|batch| fetch_tail_remote_batch(inner.clone(), batch, stats.clone()));
    let results: Vec<Vec<Bytes>> = futures::stream::iter(futures)
        .buffered(parallelism)
        .try_collect()
        .await?;
    Ok(results.into_iter().flatten().collect())
}

impl Reader for TailCachedRangeReader {
    fn path(&self) -> &Path {
        self.inner.path()
    }

    fn block_size(&self) -> usize {
        self.inner.block_size()
    }

    fn io_parallelism(&self) -> usize {
        self.inner.io_parallelism()
    }

    #[allow(deprecated)]
    fn size(&self) -> BoxFuture<'_, lance_io::storage::Result<usize>> {
        let len = self.file_len;
        futures::future::ready(usize::try_from(len).map_err(|_| {
            lance_io::storage::Error::Generic {
                store: "TailCachedRangeReader",
                source: format!("file length {len} exceeds usize::MAX").into(),
            }
        }))
        .boxed()
    }

    fn size_u64(&self) -> BoxFuture<'_, lance_io::storage::Result<u64>> {
        futures::future::ready(Ok(self.file_len)).boxed()
    }

    fn try_get_range_sync(&self, range: Range<u64>) -> Option<lance_io::storage::Result<Bytes>> {
        self.slice_from_tail(&range).map(Ok)
    }

    fn get_all(&self) -> BoxFuture<'_, lance_io::storage::Result<Bytes>> {
        self.inner.get_all()
    }

    #[allow(deprecated)]
    fn get_range(
        &self,
        range: Range<usize>,
    ) -> BoxFuture<'static, lance_io::storage::Result<Bytes>> {
        let u64_range = range.start as u64..range.end as u64;
        if let Some(bytes) = self.slice_from_tail(&u64_range) {
            return futures::future::ready(Ok(bytes)).boxed();
        }
        if let Some((prefix_range, tail_suffix)) = self.split_overlapping_range(&u64_range) {
            return Self::stitch_prefix_and_tail(
                self.inner.get_range_u64(prefix_range),
                tail_suffix,
            );
        }
        self.inner.get_range(range)
    }

    fn get_range_u64(
        &self,
        range: Range<u64>,
    ) -> BoxFuture<'static, lance_io::storage::Result<Bytes>> {
        if let Some(bytes) = self.slice_from_tail(&range) {
            return futures::future::ready(Ok(bytes)).boxed();
        }
        if let Some((prefix_range, tail_suffix)) = self.split_overlapping_range(&range) {
            return Self::stitch_prefix_and_tail(
                self.inner.get_range_u64(prefix_range),
                tail_suffix,
            );
        }
        self.inner.get_range_u64(range)
    }

    #[allow(deprecated)]
    fn get_range_with_stats(
        &self,
        range: Range<usize>,
        stats: Arc<dyn IoStatsRecorder>,
    ) -> BoxFuture<'static, lance_io::storage::Result<Bytes>> {
        let u64_range = range.start as u64..range.end as u64;
        if let Some(bytes) = self.slice_from_tail(&u64_range) {
            return futures::future::ready(Ok(bytes)).boxed();
        }
        if let Some((prefix_range, tail_suffix)) = self.split_overlapping_range(&u64_range) {
            return Self::stitch_prefix_and_tail(
                self.inner.get_range_with_stats_u64(prefix_range, stats),
                tail_suffix,
            );
        }
        self.inner.get_range_with_stats(range, stats)
    }

    fn get_range_with_stats_u64(
        &self,
        range: Range<u64>,
        stats: Arc<dyn IoStatsRecorder>,
    ) -> BoxFuture<'static, lance_io::storage::Result<Bytes>> {
        if let Some(bytes) = self.slice_from_tail(&range) {
            return futures::future::ready(Ok(bytes)).boxed();
        }
        if let Some((prefix_range, tail_suffix)) = self.split_overlapping_range(&range) {
            return Self::stitch_prefix_and_tail(
                self.inner.get_range_with_stats_u64(prefix_range, stats),
                tail_suffix,
            );
        }
        self.inner.get_range_with_stats_u64(range, stats)
    }

    fn max_batched_ranges(&self) -> usize {
        self.inner.max_batched_ranges()
    }

    fn max_batched_read_bytes(&self) -> u64 {
        self.inner.max_batched_read_bytes()
    }

    fn get_ranges_u64(
        &self,
        ranges: Vec<Range<u64>>,
    ) -> BoxFuture<'static, lance_io::storage::Result<Vec<Bytes>>> {
        let (pieces, remote) = self.plan_batch(ranges);
        let path = self.path().clone();
        if remote.is_empty() {
            return futures::future::ready(Self::assemble_batch(&path, pieces, Vec::new())).boxed();
        }
        let inner = self.inner.clone();
        let batches = split_remote_batches(
            remote,
            inner.max_batched_ranges(),
            inner.max_batched_read_bytes(),
        );
        Box::pin(async move {
            let remote = fetch_tail_remote_batches(inner, batches, None).await?;
            Self::assemble_batch(&path, pieces, remote)
        })
    }

    fn get_ranges_after_sync_miss_u64(
        &self,
        ranges: Vec<Range<u64>>,
    ) -> BoxFuture<'static, lance_io::storage::Result<Vec<Bytes>>> {
        // `try_get_range_sync` only serves the cached tail; everything else
        // reaches the inner reader without a prior inner sync probe.
        self.get_ranges_u64(ranges)
    }

    fn get_ranges_with_stats_u64(
        &self,
        ranges: Vec<Range<u64>>,
        stats: Arc<dyn IoStatsRecorder>,
    ) -> BoxFuture<'static, lance_io::storage::Result<Vec<Bytes>>> {
        let (pieces, remote) = self.plan_batch(ranges);
        let path = self.path().clone();
        if remote.is_empty() {
            return futures::future::ready(Self::assemble_batch(&path, pieces, Vec::new())).boxed();
        }
        let inner = self.inner.clone();
        let batches = split_remote_batches(
            remote,
            inner.max_batched_ranges(),
            inner.max_batched_read_bytes(),
        );
        Box::pin(async move {
            let remote = fetch_tail_remote_batches(inner, batches, Some(stats)).await?;
            Self::assemble_batch(&path, pieces, remote)
        })
    }

    fn get_ranges_with_stats_after_sync_miss_u64(
        &self,
        ranges: Vec<Range<u64>>,
        stats: Arc<dyn IoStatsRecorder>,
    ) -> BoxFuture<'static, lance_io::storage::Result<Vec<Bytes>>> {
        self.get_ranges_with_stats_u64(ranges, stats)
    }
}

/// Open a range reader (bypassing whole-object `SmallReader`), fetch at most
/// [`COMPAT_INITIAL_TAIL_READ_BYTES`] from EOF, and validate footer / GBO /
/// column-metadata / schema byte bounds BEFORE handing off to `FileReader`.
async fn open_bounded_compat_file(
    storage: &Storage,
    scheduler: &Arc<ScanScheduler>,
    path: &Path,
    known_size: Option<u64>,
    metadata_size_hint: Option<u64>,
) -> Result<BoundedFileProbe> {
    open_bounded_range_file(
        storage,
        scheduler,
        path,
        known_size,
        metadata_size_hint,
        COMPAT_INITIAL_TAIL_READ_BYTES,
    )
    .await
}

/// Open a range reader (bypassing whole-object `SmallReader`), fetch at most
/// `initial_tail_bytes` from EOF, and validate footer / GBO / column-metadata /
/// schema byte bounds BEFORE handing off to `FileReader`.
pub(super) async fn open_bounded_range_file(
    storage: &Storage,
    scheduler: &Arc<ScanScheduler>,
    path: &Path,
    known_size: Option<u64>,
    metadata_size_hint: Option<u64>,
    initial_tail_bytes: u64,
) -> Result<BoundedFileProbe> {
    if metadata_size_hint.is_some_and(|hint| hint > MAX_COMPAT_METADATA_BYTES) {
        return Ok(BoundedFileProbe::NeedsFullOpen);
    }

    let base_reader: Arc<dyn Reader> = storage.open_range_reader(path, known_size).await?.into();
    let file_len = match known_size {
        Some(size) => size,
        None => base_reader.size_u64().await?,
    };
    if file_len < FOOTER_LEN as u64 {
        return Ok(BoundedFileProbe::NeedsFullOpen);
    }

    let tail_len = file_len.min(initial_tail_bytes.max(FOOTER_LEN as u64));
    let tail_start = file_len - tail_len;
    let tail = base_reader.get_range_u64(tail_start..file_len).await?;
    if tail.len() < FOOTER_LEN {
        return Ok(BoundedFileProbe::NeedsFullOpen);
    }

    let mut metadata_bytes = 0u64;
    let mut needs_expanded_read = false;

    let footer_slice = &tail[tail.len() - FOOTER_LEN..];
    if &footer_slice[36..40] == LANCE_MAGIC {
        let major_version = u16::from_le_bytes([footer_slice[32], footer_slice[33]]);
        let minor_version = u16::from_le_bytes([footer_slice[34], footer_slice[35]]);
        if matches!((major_version, minor_version), (0, 0) | (0, 1) | (0, 2)) {
            return Ok(BoundedFileProbe::NeedsFullOpen);
        }

        let column_meta_start = u64::from_le_bytes(footer_slice[0..8].try_into().unwrap());
        let global_buff_offsets_start =
            u64::from_le_bytes(footer_slice[16..24].try_into().unwrap());
        let num_global_buffers = u32::from_le_bytes(footer_slice[24..28].try_into().unwrap());

        if num_global_buffers > 0 {
            let footer_start = file_len - FOOTER_LEN as u64;
            let Some(gbo_bytes) = u64::from(num_global_buffers).checked_mul(16) else {
                return Ok(BoundedFileProbe::NeedsFullOpen);
            };
            if gbo_bytes > MAX_COMPAT_METADATA_BYTES {
                return Ok(BoundedFileProbe::NeedsFullOpen);
            }
            // Reject displaced GBO tables pre-dispatch so no expanded suffix read occurs.
            if global_buff_offsets_start.checked_add(gbo_bytes) != Some(footer_start) {
                return Ok(BoundedFileProbe::NeedsFullOpen);
            }
            let Some(cmo_bytes) = global_buff_offsets_start.checked_sub(column_meta_start) else {
                return Ok(BoundedFileProbe::NeedsFullOpen);
            };
            if cmo_bytes > MAX_COMPAT_METADATA_BYTES {
                return Ok(BoundedFileProbe::NeedsFullOpen);
            }

            let (schema_pos, schema_size) = if global_buff_offsets_start >= tail_start {
                let rel = (global_buff_offsets_start - tail_start) as usize;
                if rel + 16 > tail.len() {
                    return Ok(BoundedFileProbe::NeedsFullOpen);
                }
                (
                    u64::from_le_bytes(tail[rel..rel + 8].try_into().unwrap()),
                    u64::from_le_bytes(tail[rel + 8..rel + 16].try_into().unwrap()),
                )
            } else {
                let gbo0 = base_reader
                    .get_range_u64(global_buff_offsets_start..global_buff_offsets_start + 16)
                    .await?;
                if gbo0.len() < 16 {
                    return Ok(BoundedFileProbe::NeedsFullOpen);
                }
                (
                    u64::from_le_bytes(gbo0[0..8].try_into().unwrap()),
                    u64::from_le_bytes(gbo0[8..16].try_into().unwrap()),
                )
            };

            if schema_pos
                .checked_add(schema_size)
                .is_none_or(|end| end > file_len)
            {
                return Ok(BoundedFileProbe::NeedsFullOpen);
            }

            let total_meta_bytes = gbo_bytes
                .saturating_add(cmo_bytes)
                .saturating_add(schema_size);
            if schema_size > MAX_COMPAT_METADATA_BYTES
                || total_meta_bytes > MAX_COMPAT_METADATA_BYTES
            {
                return Ok(BoundedFileProbe::NeedsFullOpen);
            }

            metadata_bytes = total_meta_bytes;
            needs_expanded_read = global_buff_offsets_start < tail_start || schema_pos < tail_start;
        }
    }

    let cached_reader: Arc<dyn Reader> = Arc::new(TailCachedRangeReader {
        inner: base_reader,
        file_len,
        tail_start,
        tail: tail.clone(),
    });
    let file_scheduler = scheduler
        .open_reader(cached_reader)
        .with_metadata_read_size(tail_len as usize)?;
    Ok(BoundedFileProbe::Ready {
        scheduler: file_scheduler,
        tail,
        metadata_bytes,
        needs_expanded_read,
    })
}

/// Strictly bounded, non-admitting Tier-2 compatibility full open.
///
/// Tracks `full_opens` and `max_live_indices`, runs under
/// `index_cache.without_admission` with `disable_resident_columns = true` and
/// `validate_quantizer_at_open = true`, extracts the small descriptor `T`, and
/// immediately drops the `Arc<dyn VectorIndex>` before returning.
pub async fn open_compatibility_index_bounded<T>(
    dataset: &Dataset,
    column: &str,
    segment: &TableIndexMetadata,
    staged: Option<&SegmentRemappingPlan>,
    fri_session: Option<&CompatibilityFriSession>,
    extract: impl FnOnce(&dyn VectorIndex) -> T,
) -> Result<T> {
    #[cfg(test)]
    let _live_guard = LiveCompatIndexGuard::enter();
    let index = dataset
        .open_vector_index_from_metadata_for_compatibility(column, segment, staged, fri_session)
        .await?;
    let descriptor = extract(index.as_ref());
    drop(index);
    Ok(descriptor)
}

/// Tier-1 lightweight compatibility probe for a single staged or retained
/// vector index segment.
///
/// Reuses `#11213` (`VectorQueryContract::from_file_metadata`), `#11423`
/// (`element_type` + `index_type` dispatch), and `#11429`
/// (`shape::probe_ivf_header_shape`) alongside the exact existing
/// `IvfQuantizationStorage::try_new_with_remapper` decoder and `FileReader`
/// column-metadata validation without downloading centroid tensors or admitting
/// any cache entries (`full_opens == 0` for all current built-in IVF types).
pub async fn probe_vector_segment_compatibility(
    dataset: &Dataset,
    column: &str,
    segment: &TableIndexMetadata,
    staged: Option<&SegmentRemappingPlan>,
    fri_session: &CompatibilityFriSession,
) -> Result<CompatProbe> {
    if !segment.local_fragment_aliases.is_empty() {
        return Err(Error::not_supported(format!(
            "Vector segment {} stores provisional fragment ids",
            segment.uuid
        )));
    }

    // Validate FRI openability using the per-decision shared plan under
    // disabled index-cache admission (never pollutes `dataset.index_cache`).
    let _ = dataset
        .index_cache
        .without_admission(open_row_id_remapping_with_session(
            dataset,
            segment,
            staged,
            OpenPurpose::Maintenance,
            &NoOpMetricsCollector,
            Some(fri_session),
        ))
        .await?;

    let storage = dataset.storage_for_index(segment).await?;
    let index_dir = dataset.indice_files_dir(segment)?;
    let uuid = &segment.uuid;
    let index_file = index_dir
        .clone()
        .join(uuid.to_string())
        .join(INDEX_FILE_NAME);
    let aux_file = index_dir
        .clone()
        .join(uuid.to_string())
        .join(INDEX_AUXILIARY_FILE_NAME);

    let file_sizes = segment.file_size_map();
    let file_metadata_sizes = segment.file_metadata_size_map();
    let index_known_size = file_sizes.get(INDEX_FILE_NAME).copied();
    let aux_known_size = file_sizes.get(INDEX_AUXILIARY_FILE_NAME).copied();
    let index_meta_hint = file_metadata_sizes.get(INDEX_FILE_NAME).copied();
    let aux_meta_hint = file_metadata_sizes.get(INDEX_AUXILIARY_FILE_NAME).copied();

    let scheduler = ScanScheduler::new(storage.clone(), SchedulerConfig::max_bandwidth(&storage));
    let no_cache = LanceCache::no_cache();

    let open_index = async {
        let BoundedFileProbe::Ready {
            scheduler: file_scheduler,
            tail,
            ..
        } = open_bounded_compat_file(
            &storage,
            &scheduler,
            &index_file,
            index_known_size,
            index_meta_hint,
        )
        .await?
        else {
            return Ok(None);
        };
        let opened = match FileReader::try_open_for_dispatch(
            file_scheduler.clone(),
            None,
            Default::default(),
            &no_cache,
            FileReaderOptions::default(),
        )
        .await
        {
            Ok(opened) => opened,
            Err(err @ Error::CorruptFile { .. }) => {
                // Preserve `loading.rs:2049-2075` fallback for short legacy v0.1 files
                // using the already-fetched bounded tail (never reopening through `SmallReader`).
                if let Ok((major, minor)) = read_version(&tail)
                    && matches!((major, minor), (0, 0) | (0, 1) | (0, 2))
                {
                    return Ok(None);
                }
                return Err(err);
            }
            Err(err) => return Err(err),
        };
        Ok::<_, Error>(Some((file_scheduler, opened)))
    };

    let open_aux = |known_size: Option<u64>| {
        let storage = storage.clone();
        let scheduler = scheduler.clone();
        let aux_file = aux_file.clone();
        let no_cache = no_cache.clone();
        async move {
            let BoundedFileProbe::Ready {
                scheduler: file_scheduler,
                ..
            } = open_bounded_compat_file(
                &storage,
                &scheduler,
                &aux_file,
                known_size,
                aux_meta_hint,
            )
            .await?
            else {
                return Ok(None);
            };
            let reader = FileReader::try_open(
                file_scheduler,
                None,
                Default::default(),
                &no_cache,
                FileReaderOptions::default(),
            )
            .await?;
            Ok::<_, Error>(Some(reader))
        }
    };

    // Inspect `index_res` FIRST before unwrapping `aux_res`, matching
    // `loading.rs:1975-2040`: legacy v0.2 fixtures can carry a legacy
    // `auxiliary.idx` whose v2 `FileReader::try_open` returns `VersionConflict`.
    let (index_res, aux_res) = if let Some(aux_size) = aux_known_size {
        let (idx_res, aux_res) = tokio::join!(open_index, open_aux(Some(aux_size)));
        (idx_res, Some(aux_res))
    } else {
        (open_index.await, None)
    };

    let (index_file_scheduler, mut index_reader) = match index_res {
        Ok(Some((file_scheduler, OpenedFileReader::Current(reader)))) => (file_scheduler, reader),
        Ok(Some((_, OpenedFileReader::V1 { .. }))) | Ok(None) => {
            drop(aux_res);
            return Ok(CompatProbe::NeedsFullOpen);
        }
        Err(err) => {
            drop(aux_res);
            return Err(err);
        }
    };
    index_reader.clear_retained_global_buffers();

    let index_metadata: IndexMetadata = serde_json::from_str(
        index_reader
            .schema()
            .metadata
            .get(INDEX_METADATA_SCHEMA_KEY)
            .ok_or(Error::index("Index Metadata not found".to_owned()))?,
    )?;

    // Reject/route non-built-in or extension index types to Tier 2 so the
    // canonical opener owns their exact error or extension dispatch.
    let Ok(contract) = VectorQueryContract::from_file_metadata(&index_metadata) else {
        drop(aux_res);
        return Ok(CompatProbe::NeedsFullOpen);
    };

    let (field_path, field) = resolve_index_column(dataset.schema(), segment, column)?;
    let (_, element_type) = get_vector_type(dataset.schema(), &field_path)?;

    let Some(storage_reader) = (match aux_res {
        Some(res) => res?,
        None => open_aux(None).await?,
    }) else {
        return Ok(CompatProbe::NeedsFullOpen);
    };
    check_vector_identity_domain(storage_reader.schema(), segment)?;

    let open_context = IvfOpenContext {
        rabit_scan_factory: dataset.session.rabit_scan_factory.clone(),
        origin_latency_hint: dataset.session.index_origin_latency(),
        resident_columns: dataset.session.index_resident_columns(),
        request_planner: dataset.session.ivf_request_planner().cloned(),
        file_cache: None,
        file_owner: None,
        resident_columns_handle: None,
        io_stats: None,
        disable_resident_columns: true,
        validate_quantizer_at_open: true,
    };

    let compat = match index_metadata.index_type.as_str() {
        "IVF_FLAT" => match element_type {
            DataType::Float16 | DataType::Float32 | DataType::Float64 => {
                IVFIndex::<FlatIndex, FlatQuantizer>::probe_query_compatibility_from_readers(
                    storage,
                    &index_dir,
                    uuid,
                    &index_file_scheduler,
                    &index_reader,
                    storage_reader,
                    &open_context,
                )
                .await?
            }
            DataType::UInt8 => {
                IVFIndex::<FlatIndex, FlatBinQuantizer>::probe_query_compatibility_from_readers(
                    storage,
                    &index_dir,
                    uuid,
                    &index_file_scheduler,
                    &index_reader,
                    storage_reader,
                    &open_context,
                )
                .await?
            }
            _ => {
                return Err(Error::index(format!(
                    "the field type {} is not supported for FLAT index",
                    field.data_type()
                )));
            }
        },
        "IVF_PQ" => {
            IVFIndex::<FlatIndex, ProductQuantizer>::probe_query_compatibility_from_readers(
                storage,
                &index_dir,
                uuid,
                &index_file_scheduler,
                &index_reader,
                storage_reader,
                &open_context,
            )
            .await?
        }
        "IVF_SQ" => {
            IVFIndex::<FlatIndex, ScalarQuantizer>::probe_query_compatibility_from_readers(
                storage,
                &index_dir,
                uuid,
                &index_file_scheduler,
                &index_reader,
                storage_reader,
                &open_context,
            )
            .await?
        }
        "IVF_RQ" => {
            IVFIndex::<FlatIndex, RabitQuantizer>::probe_query_compatibility_from_readers(
                storage,
                &index_dir,
                uuid,
                &index_file_scheduler,
                &index_reader,
                storage_reader,
                &open_context,
            )
            .await?
        }
        "IVF_HNSW_FLAT" => match element_type {
            DataType::UInt8 => {
                IVFIndex::<HNSW, FlatBinQuantizer>::probe_query_compatibility_from_readers(
                    storage,
                    &index_dir,
                    uuid,
                    &index_file_scheduler,
                    &index_reader,
                    storage_reader,
                    &open_context,
                )
                .await?
            }
            _ => {
                IVFIndex::<HNSW, FlatQuantizer>::probe_query_compatibility_from_readers(
                    storage,
                    &index_dir,
                    uuid,
                    &index_file_scheduler,
                    &index_reader,
                    storage_reader,
                    &open_context,
                )
                .await?
            }
        },
        "IVF_HNSW_RQ" => {
            IVFIndex::<HNSW, RabitQuantizer>::probe_query_compatibility_from_readers(
                storage,
                &index_dir,
                uuid,
                &index_file_scheduler,
                &index_reader,
                storage_reader,
                &open_context,
            )
            .await?
        }
        "IVF_HNSW_SQ" => {
            IVFIndex::<HNSW, ScalarQuantizer>::probe_query_compatibility_from_readers(
                storage,
                &index_dir,
                uuid,
                &index_file_scheduler,
                &index_reader,
                storage_reader,
                &open_context,
            )
            .await?
        }
        "IVF_HNSW_PQ" => {
            IVFIndex::<HNSW, ProductQuantizer>::probe_query_compatibility_from_readers(
                storage,
                &index_dir,
                uuid,
                &index_file_scheduler,
                &index_reader,
                storage_reader,
                &open_context,
            )
            .await?
        }
        _ => None,
    };

    Ok(match compat {
        Some(compat) => CompatProbe::Resolved(compat, contract),
        None => CompatProbe::NeedsFullOpen,
    })
}

/// What a search ranks a vector segment by: its metric and its index type.
/// Merging the distances of segments that differ in either ranks part of the
/// data by the wrong one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VectorQueryContract {
    metric: DistanceType,
    /// `IndexType::Vector` for an index extension, which names no type this
    /// build knows; it matches only another such segment.
    index_type: IndexType,
}

impl VectorQueryContract {
    pub(crate) fn metric(&self) -> DistanceType {
        self.metric
    }

    pub(crate) fn index_type(&self) -> IndexType {
        self.index_type
    }

    /// The contract of an opened segment, from the two accessors every
    /// vector index implements, legacy ones included.
    pub(crate) fn of_index(index: &dyn VectorIndex) -> Self {
        Self {
            metric: index.metric_type(),
            index_type: index.index_type(),
        }
    }

    /// The contract an index file of the current format records in its
    /// schema: the type the opener dispatches on, and the metric the opened
    /// index ranks by.
    pub(super) fn from_file_metadata(metadata: &IndexMetadata) -> Result<Self> {
        let index_type = IndexType::try_from(metadata.index_type.as_str())?;
        // The opener opens these files only as one of the IVF types.
        if !index_type.is_vector() || index_type == IndexType::Vector {
            return Err(Error::index(format!(
                "Unsupported index type: {}",
                metadata.index_type
            )));
        }
        Ok(Self {
            metric: DistanceType::try_from(metadata.distance_type.as_str())?,
            index_type,
        })
    }
}

impl std::fmt::Display for VectorQueryContract {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.index_type {
            // Its `Display` says IVF_PQ.
            IndexType::Vector => write!(f, "metric {:?}, an index extension's type", self.metric),
            index_type => write!(f, "metric {:?}, type {index_type}", self.metric),
        }
    }
}

/// Refuses an index addition that would leave the segments of one index name
/// keyed on different columns, or its vector segments under different query
/// contracts. The index APIs compare the contracts of opened segments with
/// [`super::validate_vector_query_compatibility`]; a raw transaction reaches the
/// commit without them, so each commit attempt compares every segment the new
/// manifest keeps under each name the transaction adds to, retained ones
/// included, whatever their details say: a search merges all of them once it
/// picks the name, and one this build would leave out as too new, a newer
/// build merges. The caller of a raw transaction sets every field of the
/// segment metadata, so each contract is read from the segment's own index
/// file, and a file that cannot be read refuses the commit.
///
/// A search opens every segment of the name it picks as a vector segment, so
/// when some segments of a name have an index file, all of them need one: a
/// scalar segment on the same column, or a vector segment whose file is gone,
/// would fail every search. A name none of whose segments has one, such as a
/// zone map on a vector-typed column, is not a vector index.
pub async fn validate_committed_vector_segments(
    dataset: &Dataset,
    operation: &Operation,
    proposed_manifest: &Manifest,
    proposed_indices: &[TableIndexMetadata],
    prevalidated: Option<&PrevalidatedVectorContracts>,
) -> Result<()> {
    let is_create_index = matches!(operation, Operation::CreateIndex { .. });
    let mut segments_by_name: BTreeMap<&str, Vec<&TableIndexMetadata>> = match operation {
        Operation::CreateIndex { new_indices, .. } => new_indices
            .iter()
            .map(|index| (index.name.as_str(), Vec::new()))
            .collect(),
        Operation::CompositeOperation(composite) => composite
            .iter_actions()
            .filter_map(|action| match action {
                Action::AddIndexSegment(segment) => {
                    Some((segment.parts().name.as_str(), Vec::new()))
                }
                _ => None,
            })
            .collect(),
        _ => return Ok(()),
    };
    if segments_by_name.is_empty() {
        return Ok(());
    }
    // Actions can introduce fields and base paths in the same commit, so
    // resolve their final segments through the manifest being published.
    let proposed_dataset = matches!(operation, Operation::CompositeOperation(_))
        .then(|| dataset.with_manifest_view(Arc::new(proposed_manifest.clone())));
    let dataset = proposed_dataset.as_ref().unwrap_or(dataset);
    let operation = operation.name();
    for segment in proposed_indices {
        if let Some(segments) = segments_by_name.get_mut(segment.name.as_str()) {
            segments.push(segment);
        }
    }

    for (name, segments) in segments_by_name {
        // A search picks a name by a segment keyed on the queried vector
        // column, then merges the other segments of that name with it.
        let keyed_on_a_vector_column = segments.iter().any(|segment| {
            segment
                .fields
                .first()
                .and_then(|&field_id| dataset.schema().field_by_id(field_id))
                .is_some_and(|field| infer_vector_dim(&field.data_type()).is_ok())
        });
        if segments.len() < 2 || !keyed_on_a_vector_column {
            continue;
        }
        let first = segments[0];
        if let Some(other) = segments
            .iter()
            .find(|segment| segment.keyed_fields() != first.keyed_fields())
        {
            let columns = |segment: &TableIndexMetadata| {
                segment
                    .keyed_fields()
                    .iter()
                    .map(|&field_id| {
                        dataset
                            .schema()
                            .field_path(field_id)
                            .unwrap_or_else(|_| format!("field {field_id}"))
                    })
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            return Err(Error::invalid_input(format!(
                "{operation}: segments {} (on {}) and {} (on {}) would both remain in index \
                 '{name}'; a search reads every segment of an index as keyed on the queried \
                 column, so all of them must be keyed on the same columns",
                first.uuid,
                columns(first),
                other.uuid,
                columns(other),
            )));
        }
        // Boxed and collected first: reading a segment is a large future, and
        // mapping these references inside the stream makes rustc report the
        // commit future's `Send` as "not general enough".
        //
        // Phase 1 runs lightweight metadata probes concurrently. Phase 2 opens
        // any legacy/extension fallback strictly sequentially (`max_live <= 1`,
        // non-admitting, resident-columns disabled) so neither `decide_segment_commit`
        // nor this commit hook can ever open multiple full vector models at once.
        let contracts = segments
            .into_iter()
            .map(|segment| {
                let cached_contract = is_create_index
                    .then_some(prevalidated)
                    .flatten()
                    .and_then(|cache| cache.get(segment));
                async move {
                    if let Some(contract) = cached_contract {
                        return Ok::<_, Error>((segment, ContractProbe::Resolved(contract)));
                    }
                    let probe = probe_vector_segment_contract(dataset, segment)
                        .await
                        .map_err(|error| {
                            Error::io(format!(
                                "{operation}: cannot read vector segment {} to check that \
                                 index '{}' keeps one metric and index type: {error}",
                                segment.uuid, segment.name
                            ))
                        })?;
                    Ok::<_, Error>((segment, probe))
                }
                .boxed()
            })
            .collect::<Vec<_>>();
        let mut contracts =
            stream::iter(contracts).buffered(dataset.table_state.storage.io_parallelism());
        let mut reference: Option<(&TableIndexMetadata, VectorQueryContract)> = None;
        let mut without_index_file = None;
        while let Some((segment, probe)) = contracts.try_next().await? {
            let contract = match probe {
                ContractProbe::Missing => None,
                ContractProbe::Resolved(contract) => Some(contract),
                ContractProbe::NeedsFullOpen => Some(
                    open_vector_segment_contract_fallback(dataset, segment)
                        .await
                        .map_err(|error| {
                            Error::io(format!(
                                "{operation}: cannot read vector segment {} to check that \
                                 index '{}' keeps one metric and index type: {error}",
                                segment.uuid, segment.name
                            ))
                        })?,
                ),
            };
            match contract {
                None => {
                    without_index_file.get_or_insert(segment);
                }
                Some(contract) => match &reference {
                    None => reference = Some((segment, contract)),
                    Some((first, expected)) if *expected != contract => {
                        return Err(Error::invalid_input(format!(
                            "{operation}: vector segments {} ({expected}) and {} ({contract}) \
                             would both remain in index '{name}'; a search ranks every segment \
                             of an index by one metric and index type, so replace all of its \
                             segments in one commit",
                            first.uuid, segment.uuid,
                        )));
                    }
                    Some(_) => {}
                },
            }
            if let (Some((first, expected)), Some(other)) = (&reference, without_index_file) {
                return Err(Error::invalid_input(format!(
                    "{operation}: vector segment {} ({expected}) and segment {}, which has no \
                     vector index file, would both remain in index '{name}'; a search opens \
                     every segment of an index as a vector segment",
                    first.uuid, other.uuid,
                )));
            }
        }
    }
    Ok(())
}

// The enclosing cache namespace identifies the physical index file. A legacy
// marker routes the lookup through the active session's extension registry and
// snapshot-specific remapping plan.
struct VectorFileTypeKey;

impl CacheKey for VectorFileTypeKey {
    type ValueType = Option<IndexType>;

    fn key(&self) -> Cow<'_, str> {
        "type".into()
    }

    fn type_name() -> &'static str {
        "VectorIndexFileType"
    }
}

impl Dataset {
    pub(crate) async fn vector_index_types_for_segments(
        &self,
        column: &str,
        segments: &[TableIndexMetadata],
    ) -> Result<Vec<IndexType>> {
        Ok(self
            .vector_index_capabilities_for_segments(column, segments)
            .await?
            .into_iter()
            .map(|(index_type, _)| index_type)
            .collect())
    }

    /// Physical index type and shared batch support for the selected segments.
    pub(crate) async fn vector_index_capabilities_for_segments(
        &self,
        column: &str,
        segments: &[TableIndexMetadata],
    ) -> Result<Vec<(IndexType, bool)>> {
        let uuids = segments
            .iter()
            .filter(|segment| !is_definition_only_segment(segment))
            .map(|segment| segment.uuid)
            .collect::<Vec<_>>();
        self.vector_index_capabilities(column, &uuids).await
    }

    /// Returns the physical index types of the query-visible segments on `column`,
    /// in the order of the supplied UUIDs. A UUID outside this snapshot's query
    /// listing or belonging to another column is an error.
    ///
    /// For current formats the type is read from the index file schema and cached
    /// without loading IVF centroids, partitions, or quantizers. Older formats and
    /// index extensions report their type through the ordinary query opener.
    pub async fn vector_index_types(&self, column: &str, uuids: &[Uuid]) -> Result<Vec<IndexType>> {
        Ok(self
            .vector_index_capabilities(column, uuids)
            .await?
            .into_iter()
            .map(|(index_type, _)| index_type)
            .collect())
    }

    async fn vector_index_capabilities(
        &self,
        column: &str,
        uuids: &[Uuid],
    ) -> Result<Vec<(IndexType, bool)>> {
        if uuids.is_empty() {
            return Ok(Vec::new());
        }
        let field_id = self.schema().field_id(column)?;
        get_vector_type(self.schema(), column)?;
        // The listing enforces version and fragment reuse visibility before any
        // physical type cache hit. Row address translation cannot change a type.
        let indices = self.load_indices().await?;
        let mut by_uuid = HashMap::with_capacity(indices.len());
        for index in indices.iter() {
            by_uuid.entry(index.uuid).or_insert(index);
        }
        let read = |uuid: Uuid| {
            let segment = by_uuid.get(&uuid).copied();
            async move {
                let segment =
                    segment.ok_or_else(|| Error::index_not_found(format!("uuid={uuid}")))?;
                if segment.fields.first() != Some(&field_id) {
                    return Err(Error::invalid_input(format!(
                        "Vector index segment {uuid} does not belong to column '{column}'"
                    )));
                }
                self.query_vector_segment_capabilities(column, segment)
                    .await
            }
        };
        // A legacy segment can require a full open. Limit the number of these a
        // single query can construct concurrently even on a high-parallelism store.
        stream::iter(uuids.iter().copied())
            .map(read)
            .buffered(self.table_state.storage.io_parallelism().min(8))
            .try_collect()
            .await
    }

    async fn query_vector_segment_capabilities(
        &self,
        column: &str,
        segment: &TableIndexMetadata,
    ) -> Result<(IndexType, bool)> {
        let store = self.storage_for_index(segment).await?;
        let path = self
            .indice_files_dir(segment)?
            .join(segment.uuid.to_string())
            .join(INDEX_FILE_NAME);
        let cache = self
            .table_state
            .metadata_cache
            .file_metadata_cache(&path)
            .with_key_prefix(&store.store_prefix);
        let file_type = cache
            .get_or_insert_with_key(VectorFileTypeKey, || async {
                let scheduler =
                    ScanScheduler::new(store.clone(), SchedulerConfig::max_bandwidth(&store));
                let size = segment
                    .files
                    .iter()
                    .flatten()
                    .find(|file| file.path == INDEX_FILE_NAME)
                    .map(|file| CachedFileSize::new(file.size_bytes))
                    .unwrap_or_else(CachedFileSize::unknown);
                let file = scheduler.open_file(&path, &size).await?;
                let schema = match lance_file::reader::FileReader::read_schema(&file).await {
                    Ok(schema) => schema,
                    Err(Error::VersionConflict {
                        major_version: 0,
                        minor_version: 0..=2,
                        ..
                    }) => return Ok(None),
                    Err(err) => return Err(err),
                };
                let raw = schema
                    .metadata
                    .get(INDEX_METADATA_SCHEMA_KEY)
                    .ok_or_else(|| Error::index("Index Metadata not found".to_owned()))?;
                let metadata = serde_json::from_str(raw)?;
                Ok(Some(
                    VectorQueryContract::from_file_metadata(&metadata)?.index_type,
                ))
            })
            .await?;
        match *file_type {
            Some(index_type) => Ok((
                index_type,
                matches!(
                    index_type,
                    IndexType::IvfFlat | IndexType::IvfPq | IndexType::IvfSq | IndexType::IvfRq
                ),
            )),
            None => {
                let index = self
                    .open_vector_index_from_metadata_with_plan(
                        column,
                        segment,
                        None,
                        OpenPurpose::Query,
                        &NoOpMetricsCollector,
                    )
                    .await?;
                Ok((index.index_type(), index.supports_batch_partition_search()))
            }
        }
    }
}

enum ContractProbe {
    Missing,
    Resolved(VectorQueryContract),
    NeedsFullOpen,
}

async fn probe_vector_segment_contract(
    dataset: &Dataset,
    segment: &TableIndexMetadata,
) -> Result<ContractProbe> {
    // Not asked of the store: a missing key costs a request and its retries
    // per segment, and a store may answer it with a denial instead.
    if segment
        .files
        .as_ref()
        .is_some_and(|files| !files.iter().any(|file| file.path == INDEX_FILE_NAME))
    {
        return Ok(ContractProbe::Missing);
    }
    let storage = dataset.storage_for_index(segment).await?;
    let index_file = dataset
        .indice_files_dir(segment)?
        .join(segment.uuid.to_string())
        .join(INDEX_FILE_NAME);
    let file_sizes = segment.file_size_map();
    let file_metadata_sizes = segment.file_metadata_size_map();
    let known_size = file_sizes.get(INDEX_FILE_NAME).copied();
    let meta_hint = file_metadata_sizes.get(INDEX_FILE_NAME).copied();
    let scheduler = ScanScheduler::new(storage.clone(), SchedulerConfig::max_bandwidth(&storage));
    let (file_scheduler, tail) =
        match open_bounded_compat_file(&storage, &scheduler, &index_file, known_size, meta_hint)
            .await
        {
            Ok(BoundedFileProbe::Ready {
                scheduler, tail, ..
            }) => (scheduler, tail),
            Ok(BoundedFileProbe::NeedsFullOpen) => return Ok(ContractProbe::NeedsFullOpen),
            Err(error) if error.is_not_found() => return Ok(ContractProbe::Missing),
            Err(error) => return Err(error),
        };
    let no_cache = LanceCache::no_cache();
    let mut reader = match FileReader::try_open_for_dispatch(
        file_scheduler,
        None,
        Default::default(),
        &no_cache,
        FileReaderOptions::default(),
    )
    .await
    {
        Ok(OpenedFileReader::Current(reader)) => reader,
        Ok(OpenedFileReader::V1 { .. }) => return Ok(ContractProbe::NeedsFullOpen),
        Err(Error::VersionConflict {
            major_version: 0,
            minor_version: 0..=2,
            ..
        }) => return Ok(ContractProbe::NeedsFullOpen),
        Err(err @ Error::CorruptFile { .. }) => {
            if let Ok((major, minor)) = read_version(&tail)
                && matches!((major, minor), (0, 0) | (0, 1) | (0, 2))
            {
                return Ok(ContractProbe::NeedsFullOpen);
            }
            return Err(err);
        }
        Err(error) if error.is_not_found() => return Ok(ContractProbe::Missing),
        Err(error) => return Err(error),
    };
    reader.clear_retained_global_buffers();
    let raw = reader
        .schema()
        .metadata
        .get(INDEX_METADATA_SCHEMA_KEY)
        .ok_or_else(|| Error::index("Index Metadata not found".to_owned()))?;
    let metadata: IndexMetadata = serde_json::from_str(raw)?;
    VectorQueryContract::from_file_metadata(&metadata).map(ContractProbe::Resolved)
}

async fn open_vector_segment_contract_fallback(
    dataset: &Dataset,
    segment: &TableIndexMetadata,
) -> Result<VectorQueryContract> {
    let field_id = segment
        .fields
        .first()
        .ok_or_else(|| Error::invalid_input("the segment names no indexed column".to_string()))?;
    let column = dataset.schema().field_path(*field_id)?;
    open_compatibility_index_bounded(
        dataset,
        &column,
        segment,
        Some(&SegmentRemappingPlan::Identity),
        None,
        VectorQueryContract::of_index,
    )
    .await
}

/// A vector segment's contract, read from its own index file. A file of the
/// current format records it in its schema, read the way the opener reads it
/// before loading any centroid; a file of an older format, or an index
/// extension's, is opened on the identity plan, since a staged segment is in
/// no listing a query plan covers, and a plan translates row addresses, never
/// a metric or a type.
///
/// `None` when the segment has no index file: the files it records name
/// none, or it records no files and the store has none.
#[cfg(test)]
pub(super) async fn vector_segment_contract(
    dataset: &Dataset,
    segment: &TableIndexMetadata,
) -> Result<Option<VectorQueryContract>> {
    match probe_vector_segment_contract(dataset, segment).await? {
        ContractProbe::Missing => Ok(None),
        ContractProbe::Resolved(contract) => Ok(Some(contract)),
        ContractProbe::NeedsFullOpen => open_vector_segment_contract_fallback(dataset, segment)
            .await
            .map(Some),
    }
}

#[cfg(test)]
mod batch_tests {
    use super::*;
    use std::sync::Mutex;

    #[derive(Debug, Default)]
    struct ProbeCalls {
        batches: Vec<Vec<Range<u64>>>,
        after_sync_batches: Vec<Vec<Range<u64>>>,
        stats_batches: Vec<Vec<Range<u64>>>,
        stats_after_sync_batches: Vec<Vec<Range<u64>>>,
        singles: Vec<Range<u64>>,
        stats_singles: Vec<Range<u64>>,
    }

    #[derive(Debug)]
    struct ProbeBatchReader {
        path: Path,
        data: Bytes,
        max_ranges: usize,
        max_bytes: u64,
        calls: Mutex<ProbeCalls>,
    }

    impl ProbeBatchReader {
        fn slice_all(&self, ranges: &[Range<u64>]) -> lance_io::storage::Result<Vec<Bytes>> {
            Ok(ranges
                .iter()
                .map(|range| self.data.slice(range.start as usize..range.end as usize))
                .collect())
        }
    }

    impl DeepSizeOf for ProbeBatchReader {
        fn deep_size_of_children(&self, _context: &mut lance_core::deepsize::Context) -> usize {
            self.data.len()
        }
    }

    #[allow(deprecated)]
    impl Reader for ProbeBatchReader {
        fn path(&self) -> &Path {
            &self.path
        }
        fn block_size(&self) -> usize {
            4
        }
        fn io_parallelism(&self) -> usize {
            1
        }
        fn max_batched_ranges(&self) -> usize {
            self.max_ranges
        }
        fn max_batched_read_bytes(&self) -> u64 {
            self.max_bytes
        }
        fn size(&self) -> BoxFuture<'_, lance_io::storage::Result<usize>> {
            Box::pin(async move { Ok(self.data.len()) })
        }
        fn size_u64(&self) -> BoxFuture<'_, lance_io::storage::Result<u64>> {
            Box::pin(async move { Ok(self.data.len() as u64) })
        }
        fn get_range(
            &self,
            range: Range<usize>,
        ) -> BoxFuture<'static, lance_io::storage::Result<Bytes>> {
            self.get_range_u64(range.start as u64..range.end as u64)
        }
        fn get_range_u64(
            &self,
            range: Range<u64>,
        ) -> BoxFuture<'static, lance_io::storage::Result<Bytes>> {
            self.calls.lock().unwrap().singles.push(range.clone());
            let bytes = self.data.slice(range.start as usize..range.end as usize);
            Box::pin(async move { Ok(bytes) })
        }
        fn get_ranges_u64(
            &self,
            ranges: Vec<Range<u64>>,
        ) -> BoxFuture<'static, lance_io::storage::Result<Vec<Bytes>>> {
            self.calls.lock().unwrap().batches.push(ranges.clone());
            let result = self.slice_all(&ranges);
            Box::pin(async move { result })
        }
        fn get_ranges_after_sync_miss_u64(
            &self,
            ranges: Vec<Range<u64>>,
        ) -> BoxFuture<'static, lance_io::storage::Result<Vec<Bytes>>> {
            self.calls
                .lock()
                .unwrap()
                .after_sync_batches
                .push(ranges.clone());
            let result = self.slice_all(&ranges);
            Box::pin(async move { result })
        }
        fn get_range_with_stats_u64(
            &self,
            range: Range<u64>,
            _stats: Arc<dyn IoStatsRecorder>,
        ) -> BoxFuture<'static, lance_io::storage::Result<Bytes>> {
            self.calls.lock().unwrap().stats_singles.push(range.clone());
            let bytes = self.data.slice(range.start as usize..range.end as usize);
            Box::pin(async move { Ok(bytes) })
        }
        fn get_ranges_with_stats_u64(
            &self,
            ranges: Vec<Range<u64>>,
            _stats: Arc<dyn IoStatsRecorder>,
        ) -> BoxFuture<'static, lance_io::storage::Result<Vec<Bytes>>> {
            self.calls
                .lock()
                .unwrap()
                .stats_batches
                .push(ranges.clone());
            let result = self.slice_all(&ranges);
            Box::pin(async move { result })
        }
        fn get_ranges_with_stats_after_sync_miss_u64(
            &self,
            ranges: Vec<Range<u64>>,
            _stats: Arc<dyn IoStatsRecorder>,
        ) -> BoxFuture<'static, lance_io::storage::Result<Vec<Bytes>>> {
            self.calls
                .lock()
                .unwrap()
                .stats_after_sync_batches
                .push(ranges.clone());
            let result = self.slice_all(&ranges);
            Box::pin(async move { result })
        }
        fn get_all(&self) -> BoxFuture<'_, lance_io::storage::Result<Bytes>> {
            Box::pin(async move { Ok(self.data.clone()) })
        }
    }

    #[derive(Debug)]
    struct NoopStats;

    impl IoStatsRecorder for NoopStats {
        fn record_request(&self, _ranges: &[Range<u64>]) {}
    }

    #[tokio::test]
    async fn tail_cached_reader_batches_remote_ranges_and_uses_its_tail() {
        let data: Bytes = (0u8..100).collect::<Vec<_>>().into();
        let inner = Arc::new(ProbeBatchReader {
            path: Path::from("tail-cached-batch"),
            data: data.clone(),
            max_ranges: 4,
            max_bytes: 1024,
            calls: Mutex::default(),
        });
        let reader = TailCachedRangeReader {
            inner: inner.clone(),
            file_len: 100,
            tail_start: 80,
            tail: data.slice(80..100),
        };
        assert_eq!(reader.max_batched_ranges(), 4);
        assert_eq!(reader.max_batched_read_bytes(), 1024);

        let ranges: Vec<Range<u64>> = vec![0..4, 5..5, 10..14, 80..84, 78..82, 90..95];
        let out = reader.get_ranges_u64(ranges.clone()).await.unwrap();
        assert_eq!(out.len(), ranges.len());
        for (range, bytes) in ranges.iter().zip(&out) {
            assert_eq!(
                bytes.as_ref(),
                &data[range.start as usize..range.end as usize]
            );
        }
        assert_eq!(
            inner.calls.lock().unwrap().batches,
            vec![vec![0..4, 10..14, 78..80]]
        );
        assert!(inner.calls.lock().unwrap().singles.is_empty());

        // A batch served entirely from the cached tail never reaches the inner reader.
        let out = reader.get_ranges_u64(vec![85..90]).await.unwrap();
        assert_eq!(out, vec![data.slice(85..90)]);
        assert_eq!(inner.calls.lock().unwrap().batches.len(), 1);

        let stats: Arc<dyn IoStatsRecorder> = Arc::new(NoopStats);
        let out = reader
            .get_ranges_with_stats_u64(vec![0..4, 90..95], stats)
            .await
            .unwrap();
        assert_eq!(out, vec![data.slice(0..4), data.slice(90..95)]);
        assert_eq!(inner.calls.lock().unwrap().stats_singles, vec![0..4]);
        assert!(inner.calls.lock().unwrap().stats_batches.is_empty());

        // The tail reader's sync probe only serves the cached tail, so the
        // async fallback keeps using the inner reader's normal single method.
        let out = reader
            .get_ranges_after_sync_miss_u64(vec![1..3])
            .await
            .unwrap();
        assert_eq!(out, vec![data.slice(1..3)]);
        assert_eq!(inner.calls.lock().unwrap().singles, vec![1..3]);
        assert!(inner.calls.lock().unwrap().after_sync_batches.is_empty());
    }

    #[tokio::test]
    async fn tail_cached_reader_splits_remote_ranges_to_inner_batch_limits() {
        let data: Bytes = (0u8..100).collect::<Vec<_>>().into();
        let inner = Arc::new(ProbeBatchReader {
            path: Path::from("tail-cached-split"),
            data: data.clone(),
            max_ranges: 2,
            max_bytes: 1024,
            calls: Mutex::default(),
        });
        let reader = TailCachedRangeReader {
            inner: inner.clone(),
            file_len: 100,
            tail_start: 80,
            tail: data.slice(80..100),
        };
        let ranges: Vec<Range<u64>> = vec![0..4, 10..14, 20..24, 30..34, 40..44];
        let out = reader.get_ranges_u64(ranges.clone()).await.unwrap();
        assert_eq!(out.len(), ranges.len());
        for (range, bytes) in ranges.iter().zip(&out) {
            assert_eq!(
                bytes.as_ref(),
                &data[range.start as usize..range.end as usize]
            );
        }
        let calls = inner.calls.lock().unwrap();
        assert!(
            calls.batches.iter().all(|batch| batch.len() <= 2),
            "inner batches must respect max_batched_ranges: {:?}",
            calls.batches
        );
        assert_eq!(
            calls.batches,
            vec![vec![0..4, 10..14], vec![20..24, 30..34]]
        );
        assert_eq!(calls.singles, vec![40..44]);
    }
}
