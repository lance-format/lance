// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Single-pass streaming remap for modern compressed inverted posting lists.
//!
//! Avoids materializing whole-partition `PostingListBuilder`s, skips obsolete
//! `MAX_SCORE_COL` / `IMPACT_COL` reads, streams positional deltas with a
//! constant 512-byte stack cursor (`PositionDeltaCore`), copies aligned
//! zero-delete posting and position blocks verbatim, and enforces deadlock-free
//! byte-budgeted oversized serialization (`oversized_gate`).

use crate::scalar::inverted::remap_budget;
use std::io::Write;
use std::ops::Range;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::UInt32Type;
use arrow_array::{
    Array, ArrayRef, Float32Array, LargeBinaryArray, ListArray, RecordBatch, UInt32Array,
};
use arrow_schema::SchemaRef;
#[cfg(test)]
use futures::future::BoxFuture;
use lance_bitpacking::{BitPacker, BitPacker4x};
use lance_core::utils::tokio::spawn_cpu;
use lance_core::{Error, Result};
use tokio::sync::{Mutex, mpsc, oneshot};

use super::super::builder::{BLOCK_SIZE, inverted_list_schema_for_version_with_block_size};
use super::super::encoding::{
    PositionBlockBuilder, decode_full_posting_block, decode_varint_u32,
    decompress_posting_remainder, posting_block_score_prefix_len,
};
use super::super::impact::{ImpactSkipData, ImpactSkipDataBuilder};
use super::super::scorer::{K1, bm25_length_norm};
use super::{
    COMPRESSED_POSITION_COL, DocSet, EncodedBlocks, EncodedPositionBlocks, IMPACT_COL,
    InvertedListFormatVersion, LENGTH_COL, POSITION_BLOCK_OFFSET_COL, POSTING_COL,
    POSTING_READ_MAX_LIST_CHILDREN, PositionStreamCodec, PositionsLayout, PostingListBatchBuilder,
    PostingListReader, PostingTailCodec, posting_idf,
};
use crate::scalar::{IndexBinaryReader, IndexFile, IndexReader, IndexStore};

/// Sliding window size (2 MiB) for streaming oversized position payloads via
/// `IndexBinaryReader::read_slices` without materializing the full value.
const WINDOW_READ_BYTES: usize = 2 * 1024 * 1024;

/// Streaming window for reading `LENGTH_COL` during Stage 1 planning (256 KiB).
const LENGTH_SCAN_WINDOW_ROWS: usize = 65_536;

/// Configuration for streaming a single modern partition's posting file.
#[derive(Clone)]
pub(in crate::scalar::inverted) struct StreamRemapConfig {
    pub(in crate::scalar::inverted) format_version: InvertedListFormatVersion,
    pub(in crate::scalar::inverted) posting_batch_bytes: usize,
    pub(in crate::scalar::inverted) posting_batch_rows: usize,
    pub(in crate::scalar::inverted) write_queue_size: usize,
    pub(in crate::scalar::inverted) target_chunk_bytes: usize,
    pub(in crate::scalar::inverted) max_chunk_tokens: usize,
    /// Shared lock strictly below `budget_semaphore` in the lock hierarchy;
    /// serializes all oversized single-token allocations across partitions.
    pub(in crate::scalar::inverted) oversized_gate: Arc<Mutex<()>>,
    /// Dedicated headroom reserved outside `budget_semaphore` for one active
    /// `oversized_gate` holder during concurrent multi-partition execution.
    pub(in crate::scalar::inverted) oversized_headroom_bytes: usize,
    /// Bytes already reserved by this partition's output pipeline, freed when
    /// it drains its own writer before allocating an oversized singleton.
    pub(in crate::scalar::inverted) own_pipeline_bytes: usize,
    /// Total segment byte budget available when running exclusively (after
    /// subtracting resident `DocSet`, `removed`, and token allocations).
    pub(in crate::scalar::inverted) available_budget_bytes: usize,
    /// True when this partition is running exclusively (zero peer partitions).
    pub(in crate::scalar::inverted) exclusive_mode: bool,
    /// True when an explicit memory limit (cgroup or `memory_limit_mb`) is set,
    /// turning unaccommodatable oversized singletons into `Error::Backpressure`
    /// before allocation instead of risking an OOM kill.
    pub(in crate::scalar::inverted) strict_memory_limit: bool,
    /// Optional test hook invoked right after acquiring `oversized_gate` and
    /// draining the partition's writer.
    #[cfg(test)]
    pub(in crate::scalar::inverted) on_oversized_entered:
        Option<Arc<dyn Fn(u32) -> BoxFuture<'static, ()> + Send + Sync>>,
    /// Optional test hook invoked right before enqueueing a finished
    /// `RecordBatch` to the bounded writer channel, passing its Arrow memory size.
    #[cfg(test)]
    pub(in crate::scalar::inverted) on_batch_emitted: Option<Arc<dyn Fn(usize) + Send + Sync>>,
}

/// Statistics returned from a completed streaming posting remap.
#[derive(Debug, Default)]
pub(in crate::scalar::inverted) struct StreamRemapStats {
    pub(in crate::scalar::inverted) posting_file: Option<IndexFile>,
    pub(in crate::scalar::inverted) removed_token_ids: Vec<u32>,
    pub(in crate::scalar::inverted) oversized_tokens: usize,
    pub(in crate::scalar::inverted) aligned_blocks_reused: usize,
    pub(in crate::scalar::inverted) total_blocks_processed: usize,
}

/// Outcome of streaming a partition's posting file.
pub(in crate::scalar::inverted) enum StreamRemapOutcome {
    Completed(StreamRemapStats),
    /// A single oversized token's workspace exceeded
    /// `oversized_headroom_bytes + own_pipeline_bytes` while running
    /// concurrently with peer partitions, but fits within
    /// `available_budget_bytes` when executed exclusively.
    NeedsExclusiveRetry,
    /// An oversized token's workspace fits within `available_budget_bytes` on
    /// its own, but combined with the currently resident Stage 1 chunk it
    /// exceeded `available_budget_bytes` under a strict memory limit. Retry
    /// with a smaller Stage 1 read chunk before rejecting with `Backpressure`.
    NeedsSmallerReadChunk,
}

enum WriterCommand {
    Batch(RecordBatch),
    Drain(oneshot::Sender<()>),
    Finish,
}

/// Galloping binary search returning the count of elements in sorted `removed`
/// strictly less than `doc_id`.
#[inline]
fn removed_before(removed: &[u32], doc_id: u32) -> usize {
    if removed.first().is_none_or(|&r| r >= doc_id) {
        return 0;
    }
    let mut start = 1;
    let mut end = 1;
    while end < removed.len() && removed[end] < doc_id {
        start = end + 1;
        end = end.saturating_mul(2);
    }
    start + removed[start..end.min(removed.len())].partition_point(|&r| r < doc_id)
}

/// Advance to the first removal at or after the posting. Dense postings usually
/// skip at most one removal; sparse postings can skip a long run.
#[inline]
fn advance_removed_cursor(removed: &[u32], mut cursor: usize, doc_id: u32) -> usize {
    const MAX_LINEAR_ADVANCE: usize = 8;

    if removed.get(cursor).is_none_or(|&id| id >= doc_id) {
        return cursor;
    }

    let probe = cursor + MAX_LINEAR_ADVANCE;
    if removed.get(probe).is_some_and(|&id| id < doc_id) {
        return probe + removed_before(&removed[probe..], doc_id);
    }

    cursor += 1;
    while cursor < removed.len() && removed[cursor] < doc_id {
        cursor += 1;
    }
    cursor
}

/// Progress returned by [`PositionDeltaCore`] synchronous step methods.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CursorStep {
    Done,
    NeedBytes(usize),
    SkipBytes(usize),
}

/// Borrowed slice window into either a complete block (`COMPLETE = true`) or
/// the resident portion of a [`WindowedBinaryReader`] (`COMPLETE = false`).
struct ByteWindow<'a> {
    bytes: &'a [u8],
    off: usize,
    block_rem: u64,
}

impl<'a> ByteWindow<'a> {
    #[inline]
    fn from_slice(bytes: &'a [u8]) -> Self {
        Self {
            bytes,
            off: 0,
            block_rem: bytes.len() as u64,
        }
    }

    #[inline]
    fn from_reader(reader: &'a WindowedBinaryReader, block_end: u64) -> Self {
        Self {
            bytes: reader.available_slice(block_end),
            off: 0,
            block_rem: block_end.saturating_sub(reader.pos),
        }
    }

    #[inline]
    fn rem_in_block(&self) -> u64 {
        self.block_rem.saturating_sub(self.off as u64)
    }

    #[inline]
    fn rem_in_slice(&self) -> usize {
        self.bytes.len() - self.off
    }

    #[inline]
    fn next_varint_need<const COMPLETE: bool>(&self) -> Result<Option<usize>> {
        if COMPLETE {
            return Ok(None);
        }
        let need = self.rem_in_block().min(5) as usize;
        if need == 0 {
            return Err(Error::index(
                "unexpected EOF while decoding varint in position stream".to_owned(),
            ));
        }
        Ok((self.rem_in_slice() < need).then_some(need))
    }

    #[inline(always)]
    fn read_packed_header<const COMPLETE: bool>(
        &self,
    ) -> Result<std::result::Result<(u8, usize), CursorStep>> {
        if self.rem_in_block() == 0 {
            return Err(Error::index(
                "unexpected EOF reading packed position group header".to_owned(),
            ));
        }
        if !COMPLETE && self.rem_in_slice() == 0 {
            return Ok(Err(CursorStep::NeedBytes(1)));
        }
        let num_bits = self.bytes[self.off];
        if num_bits > u32::BITS as u8 {
            return Err(Error::index(format!(
                "invalid packed position group bit width {num_bits}"
            )));
        }
        let needed = 1 + usize::from(num_bits) * BLOCK_SIZE / 8;
        if self.rem_in_block() < needed as u64 {
            return Err(Error::index(format!(
                "unexpected EOF reading packed position group payload: need {needed} bytes, remaining {}",
                self.rem_in_block()
            )));
        }
        Ok(Ok((num_bits, needed)))
    }
}

/// Shared Sans-IO state machine for both sync slice and async windowed
/// position-delta streaming. Monomorphizing on `const COMPLETE: bool`
/// dead-code-eliminates every refill branch on the synchronous fast path.
struct PositionDeltaCore {
    codec: PositionStreamCodec,
    remaining_full_groups: usize,
    remaining_tail: usize,
    group_buf: [u32; BLOCK_SIZE],
    group_pos: usize,
}

impl PositionDeltaCore {
    fn new(block_len: usize, total_positions: usize, codec: PositionStreamCodec) -> Result<Self> {
        let (remaining_full_groups, remaining_tail) = match codec {
            PositionStreamCodec::VarintDocDelta => (0, total_positions),
            PositionStreamCodec::PackedDelta => {
                let full = total_positions / BLOCK_SIZE;
                let tail = total_positions % BLOCK_SIZE;
                if full + tail > block_len {
                    return Err(Error::index(format!(
                        "position stream truncated: need at least {} bytes for {total_positions} positions, got {block_len}",
                        full + tail
                    )));
                }
                (full, tail)
            }
        };
        Ok(Self {
            codec,
            remaining_full_groups,
            remaining_tail,
            group_buf: [0u32; BLOCK_SIZE],
            group_pos: BLOCK_SIZE,
        })
    }

    #[inline]
    fn load_next_group<const COMPLETE: bool>(
        &mut self,
        win: &mut ByteWindow<'_>,
    ) -> Result<CursorStep> {
        let (num_bits, needed) = match win.read_packed_header::<COMPLETE>()? {
            Ok(hdr) => hdr,
            Err(step) => {
                if COMPLETE {
                    unreachable!("COMPLETE=true never returns CursorStep from read_packed_header");
                }
                return Ok(step);
            }
        };
        if !COMPLETE && win.rem_in_slice() < needed {
            return Ok(CursorStep::NeedBytes(needed));
        }
        let payload = &win.bytes[win.off + 1..win.off + needed];
        let consumed = BitPacker4x::new().decompress(payload, &mut self.group_buf, num_bits);
        debug_assert_eq!(consumed, payload.len());
        win.off += needed;
        self.remaining_full_groups -= 1;
        self.group_pos = 0;
        Ok(CursorStep::Done)
    }

    #[inline]
    fn skip_varints<const COMPLETE: bool>(
        &mut self,
        win: &mut ByteWindow<'_>,
        count: &mut usize,
    ) -> Result<CursorStep> {
        if *count > self.remaining_tail {
            return Err(Error::index(format!(
                "position cursor skip ({}) exceeds remaining tail ({})",
                *count, self.remaining_tail
            )));
        }
        while *count > 0 {
            if let Some(need) = win.next_varint_need::<COMPLETE>()? {
                return Ok(CursorStep::NeedBytes(need));
            }
            let _ = decode_varint_u32(win.bytes, &mut win.off)?;
            self.remaining_tail -= 1;
            *count -= 1;
        }
        Ok(CursorStep::Done)
    }

    #[inline]
    fn copy_varints<const COMPLETE: bool>(
        &mut self,
        win: &mut ByteWindow<'_>,
        count: &mut usize,
        dst: &mut PositionBlockBuilder,
    ) -> Result<CursorStep> {
        if *count > self.remaining_tail {
            return Err(Error::index(format!(
                "position cursor copy ({}) exceeds remaining tail ({})",
                *count, self.remaining_tail
            )));
        }
        let mut tmp = [0u32; BLOCK_SIZE];
        while *count > 0 {
            let batch = (*count).min(BLOCK_SIZE);
            let mut decoded = 0usize;
            while decoded < batch {
                if let Some(need) = win.next_varint_need::<COMPLETE>()? {
                    if decoded > 0 {
                        dst.append_deltas(&tmp[..decoded])?;
                        self.remaining_tail -= decoded;
                        *count -= decoded;
                    }
                    return Ok(CursorStep::NeedBytes(need));
                }
                tmp[decoded] = decode_varint_u32(win.bytes, &mut win.off)?;
                decoded += 1;
            }
            dst.append_deltas(&tmp[..batch])?;
            self.remaining_tail -= batch;
            *count -= batch;
        }
        Ok(CursorStep::Done)
    }

    #[inline]
    fn skip_available<const COMPLETE: bool>(
        &mut self,
        win: &mut ByteWindow<'_>,
        count: &mut usize,
    ) -> Result<CursorStep> {
        if *count == 0 {
            return Ok(CursorStep::Done);
        }
        if self.codec == PositionStreamCodec::VarintDocDelta {
            return self.skip_varints::<COMPLETE>(win, count);
        }
        if self.group_pos < BLOCK_SIZE {
            let take = (*count).min(BLOCK_SIZE - self.group_pos);
            self.group_pos += take;
            *count -= take;
        }
        while *count >= BLOCK_SIZE && self.remaining_full_groups > 0 {
            let (_, needed) = match win.read_packed_header::<COMPLETE>()? {
                Ok(hdr) => hdr,
                Err(step) => {
                    if COMPLETE {
                        unreachable!(
                            "COMPLETE=true never returns CursorStep from read_packed_header"
                        );
                    }
                    return Ok(step);
                }
            };
            self.remaining_full_groups -= 1;
            *count -= BLOCK_SIZE;
            if COMPLETE || win.rem_in_slice() >= needed {
                win.off += needed;
            } else {
                return Ok(CursorStep::SkipBytes(needed));
            }
        }
        if *count > 0 && self.remaining_full_groups > 0 {
            let step = self.load_next_group::<COMPLETE>(win)?;
            if !COMPLETE && step != CursorStep::Done {
                return Ok(step);
            }
            debug_assert_eq!(step, CursorStep::Done);
            self.group_pos = *count;
            *count = 0;
            return Ok(CursorStep::Done);
        }
        if *count > 0 {
            return self.skip_varints::<COMPLETE>(win, count);
        }
        Ok(CursorStep::Done)
    }

    #[inline]
    fn copy_available<const COMPLETE: bool>(
        &mut self,
        win: &mut ByteWindow<'_>,
        count: &mut usize,
        dst: &mut PositionBlockBuilder,
    ) -> Result<CursorStep> {
        if *count == 0 {
            return Ok(CursorStep::Done);
        }
        if self.codec == PositionStreamCodec::VarintDocDelta {
            return self.copy_varints::<COMPLETE>(win, count, dst);
        }
        while *count > 0 {
            if self.group_pos < BLOCK_SIZE {
                let take = (*count).min(BLOCK_SIZE - self.group_pos);
                dst.append_deltas(&self.group_buf[self.group_pos..self.group_pos + take])?;
                self.group_pos += take;
                *count -= take;
            } else if self.remaining_full_groups > 0 {
                let step = self.load_next_group::<COMPLETE>(win)?;
                if !COMPLETE && step != CursorStep::Done {
                    return Ok(step);
                }
                debug_assert_eq!(step, CursorStep::Done);
            } else {
                return self.copy_varints::<COMPLETE>(win, count, dst);
            }
        }
        Ok(CursorStep::Done)
    }

    fn finish(self, trailing_bytes: u64) -> Result<()> {
        if self.group_pos != BLOCK_SIZE
            || self.remaining_full_groups != 0
            || self.remaining_tail != 0
        {
            return Err(Error::index(format!(
                "position cursor finished with unconsumed deltas (group_pos={}, full={}, tail={})",
                self.group_pos, self.remaining_full_groups, self.remaining_tail
            )));
        }
        if trailing_bytes != 0 {
            return Err(Error::index(format!(
                "position stream has {trailing_bytes} trailing bytes after decoding block"
            )));
        }
        Ok(())
    }
}

/// Constant-memory (512 B stack buffer) streaming cursor over an in-memory
/// encoded position block.
pub(super) struct SlicePositionDeltaCursor<'a> {
    win: ByteWindow<'a>,
    core: PositionDeltaCore,
}

impl<'a> SlicePositionDeltaCursor<'a> {
    pub(super) fn new(
        src: &'a [u8],
        total_positions: usize,
        codec: PositionStreamCodec,
    ) -> Result<Self> {
        Ok(Self {
            win: ByteWindow::from_slice(src),
            core: PositionDeltaCore::new(src.len(), total_positions, codec)?,
        })
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn skip(&mut self, mut count: usize) -> Result<()> {
        let step = self
            .core
            .skip_available::<true>(&mut self.win, &mut count)?;
        debug_assert_eq!(step, CursorStep::Done);
        Ok(())
    }

    #[inline]
    pub(super) fn copy_to(
        &mut self,
        mut count: usize,
        dst: &mut PositionBlockBuilder,
    ) -> Result<()> {
        let step = self
            .core
            .copy_available::<true>(&mut self.win, &mut count, dst)?;
        debug_assert_eq!(step, CursorStep::Done);
        Ok(())
    }

    pub(super) fn finish(self) -> Result<()> {
        self.core.finish(self.win.rem_in_block())
    }
}

/// 2 MiB sliding-window reader over an `IndexBinaryReader` for streaming
/// oversized position values without materializing the entire value.
pub(super) struct WindowedBinaryReader {
    reader: Arc<dyn IndexBinaryReader>,
    total_len: u64,
    window_bytes: usize,
    buf: bytes::Bytes,
    window_start: u64,
    pos: u64,
}

impl WindowedBinaryReader {
    pub(super) fn new(reader: Arc<dyn IndexBinaryReader>, window_bytes: usize) -> Self {
        let total_len = reader.len();
        Self {
            reader,
            total_len,
            window_bytes: window_bytes.max(1024),
            buf: bytes::Bytes::new(),
            window_start: 0,
            pos: 0,
        }
    }

    fn window_end(&self) -> u64 {
        self.window_start + self.buf.len() as u64
    }

    #[inline]
    fn available_slice(&self, limit: u64) -> &[u8] {
        if self.pos < self.window_start || self.pos >= self.window_end() {
            return &[];
        }
        let rel = (self.pos - self.window_start) as usize;
        let avail_limit = (limit
            .min(self.window_end())
            .saturating_sub(self.window_start)) as usize;
        if rel >= avail_limit {
            &[]
        } else {
            &self.buf[rel..avail_limit]
        }
    }

    async fn drive_step<F>(&mut self, block_end: u64, mut step_fn: F) -> Result<()>
    where
        F: FnMut(&mut ByteWindow<'_>) -> Result<CursorStep>,
    {
        loop {
            let mut win = ByteWindow::from_reader(self, block_end);
            let step = step_fn(&mut win)?;
            let consumed = win.off as u64;
            self.pos += consumed;
            match step {
                CursorStep::Done => return Ok(()),
                CursorStep::NeedBytes(n) => {
                    self.ensure_at_least(n, block_end).await?;
                }
                CursorStep::SkipBytes(n) => self.pos += n as u64,
            }
        }
    }

    async fn refill_at(&mut self, offset: u64) -> Result<()> {
        if offset >= self.total_len {
            self.buf = bytes::Bytes::new();
            self.window_start = offset;
            return Ok(());
        }
        let end = offset
            .saturating_add(self.window_bytes as u64)
            .min(self.total_len);
        let range = offset..end;
        let expected = (end - offset) as usize;
        let mut buffers = self
            .reader
            .read_slices(std::slice::from_ref(&range))
            .await?;
        let buffer = match buffers.len() {
            1 => buffers.remove(0),
            count => {
                return Err(Error::index(format!(
                    "windowed binary read returned {count} buffers, expected 1"
                )));
            }
        };
        if buffer.len() != expected {
            return Err(Error::index(format!(
                "windowed binary read returned {} bytes, expected {expected}",
                buffer.len()
            )));
        }
        self.buf = buffer;
        self.window_start = offset;
        Ok(())
    }

    async fn ensure_at_least(&mut self, min_bytes: usize, limit: u64) -> Result<()> {
        if self.pos < self.window_start || self.pos + (min_bytes as u64) > self.window_end() {
            self.refill_at(self.pos).await?;
        }
        if self.available_slice(limit).len() < min_bytes {
            return Err(Error::index(format!(
                "unexpected EOF in windowed position stream at offset {}: need {min_bytes} bytes, limit {limit}",
                self.pos
            )));
        }
        Ok(())
    }

    /// Stream `range` verbatim into `out` in `<= window_bytes` slices without
    /// finalizing the `LargeBinaryBuilder` value (caller emits the single
    /// logical block offset once before calling this method).
    pub(super) async fn copy_range_to<W: std::io::Write>(
        &mut self,
        range: Range<u64>,
        out: &mut W,
    ) -> Result<()> {
        let mut cursor = range.start;
        while cursor < range.end {
            if cursor < self.window_start || cursor >= self.window_end() {
                self.refill_at(cursor).await?;
            }
            let rel = (cursor - self.window_start) as usize;
            let take = ((range.end - cursor) as usize).min(self.buf.len() - rel);
            if take == 0 {
                return Err(Error::index(format!(
                    "unexpected EOF copying windowed position range {:?} at {cursor}",
                    range
                )));
            }
            out.write_all(&self.buf[rel..rel + take])?;
            cursor += take as u64;
        }
        self.pos = range.end;
        Ok(())
    }
}

/// Reusable scratch buffers carried across tokens inside `spawn_cpu`.
pub(super) struct PostingRemapScratch {
    // Per-block scratch (cleared at the start of every source block)
    block_doc_ids: Vec<u32>,
    block_freqs: Vec<u32>,
    impact_block: Vec<(u32, u32, u32)>,
    // Per-token accumulators (cleared ONLY at the start of each token; preserved across source blocks)
    pending_doc_ids: Vec<u32>,
    pending_freqs: Vec<u32>,
    raw_block_scores: Vec<f32>,
    encoded_blocks: EncodedBlocks,
    encoded_positions: EncodedPositionBlocks,
}

impl PostingRemapScratch {
    pub(super) fn new(block_size: usize) -> Self {
        Self {
            block_doc_ids: Vec::with_capacity(block_size),
            block_freqs: Vec::with_capacity(block_size),
            impact_block: Vec::with_capacity(block_size),
            pending_doc_ids: Vec::with_capacity(block_size),
            pending_freqs: Vec::with_capacity(block_size),
            raw_block_scores: Vec::new(),
            encoded_blocks: EncodedBlocks::default(),
            encoded_positions: EncodedPositionBlocks::default(),
        }
    }

    fn reset_token(&mut self) {
        self.pending_doc_ids.clear();
        self.pending_freqs.clear();
        self.raw_block_scores.clear();
        self.encoded_blocks.clear();
        self.encoded_positions.clear();
    }
}

#[inline]
fn compute_raw_block_score_and_impacts(
    docs: &DocSet,
    avgdl: f32,
    doc_ids: &[u32],
    freqs: &[u32],
    impact_builder: Option<&mut ImpactSkipDataBuilder>,
    impact_block: &mut Vec<(u32, u32, u32)>,
) -> Result<f32> {
    let mut raw_max = f32::MIN;
    if let Some(impact_builder) = impact_builder {
        impact_block.clear();
        for (&doc_id, &freq) in doc_ids.iter().zip(freqs.iter()) {
            let doc_len = docs.num_tokens(doc_id);
            let doc_norm = bm25_length_norm(doc_len as f32, avgdl);
            let freq_f32 = freq as f32;
            let score = freq_f32 / (freq_f32 + doc_norm);
            raw_max = raw_max.max(score);
            impact_block.push((doc_id, freq, doc_len));
        }
        impact_builder.append_block(impact_block.as_slice())?;
    } else {
        for (&doc_id, &freq) in doc_ids.iter().zip(freqs.iter()) {
            let doc_len = docs.num_tokens(doc_id);
            let doc_norm = bm25_length_norm(doc_len as f32, avgdl);
            let freq_f32 = freq as f32;
            let score = freq_f32 / (freq_f32 + doc_norm);
            raw_max = raw_max.max(score);
        }
    }
    Ok(raw_max)
}

#[inline]
fn decode_source_block(
    raw_block: &[u8],
    block_len: usize,
    block_size: usize,
    tail_codec: PostingTailCodec,
    orig_num_docs: u32,
    doc_ids: &mut Vec<u32>,
    freqs: &mut Vec<u32>,
) -> Result<()> {
    doc_ids.clear();
    freqs.clear();
    if block_len == block_size {
        decode_full_posting_block(raw_block, doc_ids, freqs, block_size);
    } else {
        decompress_posting_remainder(raw_block, block_len, tail_codec, block_size, doc_ids, freqs);
    }
    if doc_ids.len() != block_len || freqs.len() != block_len {
        return Err(Error::index(format!(
            "posting block decoded {} doc_ids and {} freqs, expected {block_len}",
            doc_ids.len(),
            freqs.len()
        )));
    }
    for &doc_id in doc_ids.iter() {
        if doc_id >= orig_num_docs {
            return Err(Error::index(format!(
                "corrupt posting list: doc_id {doc_id} out of bounds for partition with {orig_num_docs} original docs"
            )));
        }
    }
    Ok(())
}

#[inline]
fn sum_block_positions(freqs: &[u32]) -> Result<usize> {
    freqs.iter().try_fold(0usize, |acc, &f| {
        acc.checked_add(f as usize)
            .ok_or_else(|| Error::index("position count overflow in posting block".to_owned()))
    })
}

#[inline]
fn validate_block_offsets(offsets: &[u32], num_blocks: usize, payload_len: u64) -> Result<()> {
    if offsets.len() != num_blocks {
        return Err(Error::index(format!(
            "position block offsets length {} does not match posting block count {num_blocks}",
            offsets.len()
        )));
    }
    if offsets.first().is_some_and(|&o| o != 0) {
        return Err(Error::index(format!(
            "first position block offset must be 0, got {}",
            offsets[0]
        )));
    }
    for pair in offsets.windows(2) {
        if pair[0] > pair[1] {
            return Err(Error::index(format!(
                "position block offsets not monotonic: {} > {}",
                pair[0], pair[1]
            )));
        }
    }
    if let Some(&last) = offsets.last()
        && u64::from(last) > payload_len
    {
        return Err(Error::index(format!(
            "last position block offset {last} exceeds payload length {payload_len}"
        )));
    }
    Ok(())
}

/// Output sink for encoded compressed position blocks during token remap.
trait PosBlockSink {
    fn push_encoded_block(&mut self, block: Vec<u8>) -> Result<()>;
    fn push_raw_slice(&mut self, slice: &[u8]) -> Result<()>;
}

impl PosBlockSink for EncodedPositionBlocks {
    #[inline]
    fn push_encoded_block(&mut self, block: Vec<u8>) -> Result<()> {
        Self::push_encoded_block(self, block).map(|_| ())
    }

    #[inline]
    fn push_raw_slice(&mut self, slice: &[u8]) -> Result<()> {
        Self::push_encoded_block_slice(self, slice).map(|_| ())
    }
}

/// Direct singleton position sink writing into a pre-sized `Vec<u8>` +
/// `ListBuilder<UInt32Builder>` (1 offset per logical block, zero intermediate
/// `EncodedPositionBlocks` copy).
struct SingletonPosSink {
    pos_buf: Vec<u8>,
    offsets_builder: arrow::array::ListBuilder<arrow::array::UInt32Builder>,
}

impl SingletonPosSink {
    fn new(pre_size_pos_bytes: usize, num_src_blocks: usize) -> Self {
        Self {
            pos_buf: Vec::with_capacity(pre_size_pos_bytes),
            offsets_builder: arrow::array::ListBuilder::with_capacity(
                arrow::array::UInt32Builder::with_capacity(num_src_blocks),
                1,
            ),
        }
    }

    #[inline]
    fn begin_block_offset(&mut self) -> Result<&mut Vec<u8>> {
        let pos_start = u32::try_from(self.pos_buf.len()).map_err(|_| {
            Error::index(format!(
                "position block offset {} exceeds u32 format limit",
                self.pos_buf.len()
            ))
        })?;
        self.offsets_builder.values().append_value(pos_start);
        Ok(&mut self.pos_buf)
    }

    fn finish(mut self) -> Result<(LargeBinaryArray, ListArray)> {
        // Compact geometric Vec growth slack (e.g., 5 MiB -> 8 MiB when
        // `pre_size_pos_bytes == 0` under partial deletes) before zero-copy
        // transfer into `LargeBinaryArray`.
        if self.pos_buf.capacity() > self.pos_buf.len().saturating_add(self.pos_buf.len() / 4) {
            self.pos_buf.shrink_to_fit();
        }
        let offsets = arrow::buffer::OffsetBuffer::<i64>::from_lengths([self.pos_buf.len()]);
        let values = arrow::buffer::Buffer::from_vec(self.pos_buf);
        let pos_arr = LargeBinaryArray::try_new(offsets, values, None)?;
        self.offsets_builder.append(true);
        Ok((pos_arr, self.offsets_builder.finish()))
    }
}

impl PosBlockSink for SingletonPosSink {
    #[inline]
    fn push_encoded_block(&mut self, block: Vec<u8>) -> Result<()> {
        self.push_raw_slice(&block)
    }

    #[inline]
    fn push_raw_slice(&mut self, slice: &[u8]) -> Result<()> {
        self.begin_block_offset()?.write_all(slice)?;
        Ok(())
    }
}

/// Shared immutable inputs for remapping one token's posting list.
struct TokenRemapParams<'a> {
    posting_blocks: &'a LargeBinaryArray,
    orig_len: usize,
    pos_offsets: Option<&'a [u32]>,
    source_pos_codec: Option<PositionStreamCodec>,
    target_pos_codec: Option<PositionStreamCodec>,
    tail_codec: PostingTailCodec,
    block_size: usize,
    has_impacts: bool,
    docs: &'a DocSet,
    orig_num_docs: u32,
    removed: &'a [u32],
}

/// Resume state across a windowed refill boundary (`is_removed, remapped_doc_id, freq, remaining`).
type PendingDocState = Option<(bool, u32, u32, usize)>;

/// Per-token remap summary produced by [`TokenRemapDriver::finish`].
struct RemappedTokenSummary {
    max_score: f32,
    surviving_len: usize,
    impacts: Option<ImpactSkipData>,
}

/// Output of [`remap_token_sync`] / [`remap_token_windowed`].
struct TokenRemapResult {
    summary: Option<RemappedTokenSummary>,
    aligned_reused: usize,
    total_blocks: usize,
}

/// Unified per-token block-remap state machine shared by `remap_token_into_builder`
/// (batched sync) and `remap_oversized_token_singleton` (in-memory sync & windowed async).
struct TokenRemapDriver<'a> {
    params: &'a TokenRemapParams<'a>,
    scratch: &'a mut PostingRemapScratch,
    avgdl: f32,
    has_score_prefix: bool,
    impact_builder: Option<ImpactSkipDataBuilder>,
    pending_pos_builder: Option<PositionBlockBuilder>,
    surviving_len: usize,
    cursor: usize,
    aligned_reused: usize,
}

impl<'a> TokenRemapDriver<'a> {
    fn new(
        params: &'a TokenRemapParams<'a>,
        scratch: &'a mut PostingRemapScratch,
        num_src_blocks: usize,
    ) -> Self {
        Self {
            params,
            scratch,
            avgdl: params.docs.average_length(),
            has_score_prefix: posting_block_score_prefix_len(params.block_size) > 0,
            impact_builder: params
                .has_impacts
                .then(|| ImpactSkipDataBuilder::with_capacity(num_src_blocks, params.block_size)),
            pending_pos_builder: params.target_pos_codec.map(PositionBlockBuilder::new),
            surviving_len: 0,
            cursor: 0,
            aligned_reused: 0,
        }
    }

    #[inline]
    fn prepare_block(
        &mut self,
        block_idx: usize,
        num_src_blocks: usize,
    ) -> Result<(&'a [u8], usize, bool)> {
        let p = self.params;
        let block_len = if block_idx + 1 < num_src_blocks {
            p.block_size
        } else {
            let rem = p.orig_len % p.block_size;
            if rem == 0 { p.block_size } else { rem }
        };
        let raw_block = p.posting_blocks.value(block_idx);
        decode_source_block(
            raw_block,
            block_len,
            p.block_size,
            p.tail_codec,
            p.orig_num_docs,
            &mut self.scratch.block_doc_ids,
            &mut self.scratch.block_freqs,
        )?;
        let first_doc = self.scratch.block_doc_ids[0];
        let last_doc = *self.scratch.block_doc_ids.last().unwrap();
        self.cursor += removed_before(&p.removed[self.cursor..], first_doc);
        let no_deletes = self.cursor == p.removed.len() || p.removed[self.cursor] > last_doc;
        Ok((
            raw_block,
            block_len,
            self.scratch.pending_doc_ids.is_empty() && no_deletes,
        ))
    }

    #[inline]
    fn finish_aligned_posting_block(&mut self, raw_block: &[u8], block_len: usize) -> Result<()> {
        let p = self.params;
        self.aligned_reused += 1;
        let shift = self.cursor as u32;
        if shift > 0 {
            for id in &mut self.scratch.block_doc_ids {
                *id -= shift;
            }
        }
        if block_len == p.block_size {
            self.scratch.encoded_blocks.push_shifted_full_block_sub(
                raw_block,
                shift,
                p.block_size,
            )?;
        } else if shift == 0 {
            self.scratch.encoded_blocks.push_raw_block(raw_block);
        } else {
            self.scratch
                .encoded_blocks
                .append_remainder_block_with_codec(
                    &self.scratch.block_doc_ids,
                    &self.scratch.block_freqs,
                    p.tail_codec,
                    p.block_size,
                )?;
        }
        let raw_score = compute_raw_block_score_and_impacts(
            p.docs,
            self.avgdl,
            &self.scratch.block_doc_ids,
            &self.scratch.block_freqs,
            self.impact_builder.as_mut(),
            &mut self.scratch.impact_block,
        )?;
        self.scratch.raw_block_scores.push(raw_score);
        self.surviving_len += block_len;
        Ok(())
    }

    #[inline]
    fn flush_pending_block<S: PosBlockSink>(
        &mut self,
        full: bool,
        sink: Option<&mut S>,
    ) -> Result<()> {
        let p = self.params;
        if full {
            self.scratch
                .encoded_blocks
                .push_full_block(&self.scratch.pending_doc_ids, &self.scratch.pending_freqs)?;
            if let (Some(dst_codec), Some(pb), Some(pos_sink)) =
                (p.target_pos_codec, self.pending_pos_builder.as_mut(), sink)
            {
                let finished = std::mem::replace(pb, PositionBlockBuilder::new(dst_codec)).finish();
                pos_sink.push_encoded_block(finished)?;
            }
        } else {
            self.scratch
                .encoded_blocks
                .append_remainder_block_with_codec(
                    &self.scratch.pending_doc_ids,
                    &self.scratch.pending_freqs,
                    p.tail_codec,
                    p.block_size,
                )?;
            if let (Some(pb), Some(pos_sink)) = (self.pending_pos_builder.take(), sink) {
                pos_sink.push_encoded_block(pb.finish())?;
            }
        }
        let raw_score = compute_raw_block_score_and_impacts(
            p.docs,
            self.avgdl,
            &self.scratch.pending_doc_ids,
            &self.scratch.pending_freqs,
            self.impact_builder.as_mut(),
            &mut self.scratch.impact_block,
        )?;
        self.scratch.raw_block_scores.push(raw_score);
        self.scratch.pending_doc_ids.clear();
        self.scratch.pending_freqs.clear();
        Ok(())
    }

    #[inline]
    fn process_general_block_step<const COMPLETE: bool, S: PosBlockSink>(
        &mut self,
        block_len: usize,
        doc_idx: &mut usize,
        active_doc: &mut PendingDocState,
        mut pos_core: Option<&mut PositionDeltaCore>,
        win: &mut ByteWindow<'_>,
        mut sink: Option<&mut S>,
    ) -> Result<CursorStep> {
        let removed = self.params.removed;
        while *doc_idx < block_len {
            let (is_removed, remapped_doc_id, freq, mut rem) = if !COMPLETE && active_doc.is_some()
            {
                active_doc.take().unwrap()
            } else {
                let doc_id = self.scratch.block_doc_ids[*doc_idx];
                let freq = self.scratch.block_freqs[*doc_idx];
                self.cursor = advance_removed_cursor(removed, self.cursor, doc_id);
                if self.cursor < removed.len() && removed[self.cursor] == doc_id {
                    self.cursor += 1;
                    (true, 0, freq, freq as usize)
                } else {
                    (false, doc_id - self.cursor as u32, freq, freq as usize)
                }
            };

            if is_removed {
                if let Some(core) = pos_core.as_deref_mut() {
                    let step = core.skip_available::<COMPLETE>(win, &mut rem)?;
                    if !COMPLETE && step != CursorStep::Done {
                        *active_doc = Some((true, 0, freq, rem));
                        return Ok(step);
                    }
                    debug_assert_eq!(step, CursorStep::Done);
                }
            } else {
                if let (Some(core), Some(pb)) =
                    (pos_core.as_deref_mut(), self.pending_pos_builder.as_mut())
                {
                    let step = core.copy_available::<COMPLETE>(win, &mut rem, pb)?;
                    if !COMPLETE && step != CursorStep::Done {
                        *active_doc = Some((false, remapped_doc_id, freq, rem));
                        return Ok(step);
                    }
                    debug_assert_eq!(step, CursorStep::Done);
                }
                self.scratch.pending_doc_ids.push(remapped_doc_id);
                self.scratch.pending_freqs.push(freq);
                self.surviving_len += 1;
                if self.scratch.pending_doc_ids.len() == self.params.block_size {
                    self.flush_pending_block(true, sink.as_deref_mut())?;
                }
            }
            *doc_idx += 1;
        }
        Ok(CursorStep::Done)
    }

    fn finish<S: PosBlockSink>(
        mut self,
        sink: Option<&mut S>,
    ) -> Result<(Option<RemappedTokenSummary>, usize)> {
        // UNCONDITIONAL post-loop remainder flush.
        if !self.scratch.pending_doc_ids.is_empty() {
            self.flush_pending_block(false, sink)?;
        }
        if self.surviving_len == 0 {
            return Ok((None, self.aligned_reused));
        }
        debug_assert_eq!(
            self.scratch.encoded_blocks.len(),
            self.scratch.raw_block_scores.len()
        );
        let idf_scale = posting_idf(self.surviving_len, self.params.docs.len()) * (K1 + 1.0);
        let mut max_score = f32::MIN;
        for (idx, &raw_score) in self.scratch.raw_block_scores.iter().enumerate() {
            let block_score = raw_score * idf_scale;
            max_score = max_score.max(block_score);
            if self.has_score_prefix {
                self.scratch
                    .encoded_blocks
                    .set_block_score(idx, block_score);
            }
        }
        let impacts = self.impact_builder.map(|b| b.finish()).transpose()?;
        Ok((
            Some(RemappedTokenSummary {
                max_score,
                surviving_len: self.surviving_len,
                impacts,
            }),
            self.aligned_reused,
        ))
    }
}

/// Synchronous in-memory token remap driver shared by batched normal tokens
/// and non-windowed oversized tokens.
fn remap_token_sync<S: PosBlockSink>(
    params: &TokenRemapParams<'_>,
    pos_bytes: Option<&[u8]>,
    scratch: &mut PostingRemapScratch,
    mut pos_sink: Option<&mut S>,
) -> Result<TokenRemapResult> {
    if params.orig_len == 0 {
        return Ok(TokenRemapResult {
            summary: None,
            aligned_reused: 0,
            total_blocks: 0,
        });
    }
    let num_src_blocks = params.orig_len.div_ceil(params.block_size);
    if params.posting_blocks.len() != num_src_blocks {
        return Err(Error::index(format!(
            "posting list has {} blocks for length {} (block_size={})",
            params.posting_blocks.len(),
            params.orig_len,
            params.block_size
        )));
    }
    let pos_inputs = if let Some(dst_codec) = params.target_pos_codec {
        let src_codec = params.source_pos_codec.ok_or_else(|| {
            Error::index("positional posting remap missing source position codec".to_owned())
        })?;
        let offsets = params.pos_offsets.ok_or_else(|| {
            Error::index("positional posting remap missing block offsets".to_owned())
        })?;
        let bytes = pos_bytes.ok_or_else(|| {
            Error::index("positional posting remap missing position bytes".to_owned())
        })?;
        validate_block_offsets(offsets, num_src_blocks, bytes.len() as u64)?;
        Some((bytes, offsets, src_codec, dst_codec))
    } else {
        None
    };

    let mut driver = TokenRemapDriver::new(params, scratch, num_src_blocks);
    for block_idx in 0..num_src_blocks {
        let (raw_block, block_len, is_aligned) = driver.prepare_block(block_idx, num_src_blocks)?;
        if is_aligned {
            if let (Some((bytes, offsets, src_codec, dst_codec)), Some(sink)) =
                (pos_inputs, pos_sink.as_deref_mut())
            {
                let start = offsets[block_idx] as usize;
                let end = offsets
                    .get(block_idx + 1)
                    .map_or(bytes.len(), |&n| n as usize);
                let slice = &bytes[start..end];
                if src_codec == dst_codec {
                    sink.push_raw_slice(slice)?;
                } else {
                    let total_pos = sum_block_positions(&driver.scratch.block_freqs)?;
                    let mut pc = SlicePositionDeltaCursor::new(slice, total_pos, src_codec)?;
                    let mut conv = PositionBlockBuilder::new(dst_codec);
                    pc.copy_to(total_pos, &mut conv)?;
                    pc.finish()?;
                    sink.push_encoded_block(conv.finish())?;
                }
            }
            driver.finish_aligned_posting_block(raw_block, block_len)?;
        } else {
            let (mut win, mut pos_core) = if let Some((bytes, offsets, src_codec, _)) = pos_inputs {
                let start = offsets[block_idx] as usize;
                let end = offsets
                    .get(block_idx + 1)
                    .map_or(bytes.len(), |&n| n as usize);
                let slice = &bytes[start..end];
                let total_pos = sum_block_positions(&driver.scratch.block_freqs)?;
                (
                    ByteWindow::from_slice(slice),
                    Some(PositionDeltaCore::new(slice.len(), total_pos, src_codec)?),
                )
            } else {
                (ByteWindow::from_slice(&[]), None)
            };
            let (mut doc_idx, mut active_doc) = (0usize, None);
            let step = driver.process_general_block_step::<true, S>(
                block_len,
                &mut doc_idx,
                &mut active_doc,
                pos_core.as_mut(),
                &mut win,
                pos_sink.as_deref_mut(),
            )?;
            debug_assert_eq!(step, CursorStep::Done);
            if let Some(core) = pos_core {
                core.finish(win.rem_in_block())?;
            }
        }
    }
    let (summary, aligned_reused) = driver.finish(pos_sink)?;
    Ok(TokenRemapResult {
        summary,
        aligned_reused,
        total_blocks: num_src_blocks,
    })
}

/// Async windowed token remap driver for oversized positional tokens streamed
/// via [`WindowedBinaryReader`] into [`SingletonPosSink`].
async fn remap_token_windowed(
    params: &TokenRemapParams<'_>,
    window: &mut WindowedBinaryReader,
    pos_offsets: &[u32],
    src_codec: PositionStreamCodec,
    dst_codec: PositionStreamCodec,
    scratch: &mut PostingRemapScratch,
    pos_sink: &mut SingletonPosSink,
) -> Result<TokenRemapResult> {
    let num_src_blocks = params.orig_len.div_ceil(params.block_size);
    let mut driver = TokenRemapDriver::new(params, scratch, num_src_blocks);

    for block_idx in 0..num_src_blocks {
        let (raw_block, block_len, is_aligned) = driver.prepare_block(block_idx, num_src_blocks)?;
        let start = u64::from(pos_offsets[block_idx]);
        let end = pos_offsets
            .get(block_idx + 1)
            .map_or(window.total_len, |&n| u64::from(n));

        if is_aligned {
            if src_codec == dst_codec {
                let pos_buf = pos_sink.begin_block_offset()?;
                window.copy_range_to(start..end, pos_buf).await?;
            } else {
                let total_pos = sum_block_positions(&driver.scratch.block_freqs)?;
                let block_len_bytes = usize::try_from(end.saturating_sub(start))
                    .map_err(|_| Error::index("windowed position block length overflows usize"))?;
                let mut core = PositionDeltaCore::new(block_len_bytes, total_pos, src_codec)?;
                let mut conv = PositionBlockBuilder::new(dst_codec);
                let mut remaining = total_pos;
                window.pos = start;
                window
                    .drive_step(end, |win| {
                        core.copy_available::<false>(win, &mut remaining, &mut conv)
                    })
                    .await?;
                core.finish(end.saturating_sub(window.pos))?;
                pos_sink.push_encoded_block(conv.finish())?;
            }
            driver.finish_aligned_posting_block(raw_block, block_len)?;
        } else {
            let total_pos = sum_block_positions(&driver.scratch.block_freqs)?;
            let block_len_bytes = usize::try_from(end.saturating_sub(start))
                .map_err(|_| Error::index("windowed position block length overflows usize"))?;
            let mut pos_core = PositionDeltaCore::new(block_len_bytes, total_pos, src_codec)?;
            let (mut doc_idx, mut active_doc) = (0usize, None);
            window.pos = start;
            window
                .drive_step(end, |win| {
                    driver.process_general_block_step::<false, SingletonPosSink>(
                        block_len,
                        &mut doc_idx,
                        &mut active_doc,
                        Some(&mut pos_core),
                        win,
                        Some(pos_sink),
                    )
                })
                .await?;
            pos_core.finish(end.saturating_sub(window.pos))?;
        }
    }
    let (summary, aligned_reused) = driver.finish(Some(pos_sink))?;
    Ok(TokenRemapResult {
        summary,
        aligned_reused,
        total_blocks: num_src_blocks,
    })
}

/// Remap one normal token from in-memory slices directly into
/// `PostingListBatchBuilder`. Returns `(survived, aligned_blocks_reused, total_blocks)`.
#[allow(clippy::too_many_arguments)]
pub(super) fn remap_token_into_builder(
    posting_blocks: &LargeBinaryArray,
    orig_len: usize,
    pos_bytes: Option<&[u8]>,
    pos_offsets: Option<&[u32]>,
    source_pos_codec: Option<PositionStreamCodec>,
    target_pos_codec: Option<PositionStreamCodec>,
    tail_codec: PostingTailCodec,
    block_size: usize,
    docs: &DocSet,
    orig_num_docs: u32,
    removed: &[u32],
    batch_builder: &mut PostingListBatchBuilder,
    scratch: &mut PostingRemapScratch,
) -> Result<(bool, usize, usize)> {
    scratch.reset_token();
    let with_positions = target_pos_codec.is_some();
    let params = TokenRemapParams {
        posting_blocks,
        orig_len,
        pos_offsets,
        source_pos_codec,
        target_pos_codec,
        tail_codec,
        block_size,
        has_impacts: batch_builder.has_impacts(),
        docs,
        orig_num_docs,
        removed,
    };
    let mut encoded_positions = std::mem::take(&mut scratch.encoded_positions);
    let res = remap_token_sync(
        &params,
        pos_bytes,
        scratch,
        with_positions.then_some(&mut encoded_positions),
    );
    scratch.encoded_positions = encoded_positions;
    let TokenRemapResult {
        summary,
        aligned_reused,
        total_blocks,
    } = res?;
    let Some(RemappedTokenSummary {
        max_score,
        surviving_len,
        impacts,
    }) = summary
    else {
        return Ok((false, aligned_reused, total_blocks));
    };
    batch_builder.append_encoded_shared(
        &scratch.encoded_blocks,
        impacts.as_ref(),
        max_score,
        surviving_len as u32,
        with_positions.then_some(&mut scratch.encoded_positions),
    )?;
    Ok((true, aligned_reused, total_blocks))
}

/// Build a 1-row `RecordBatch` from direct singleton outputs (zero intermediate
/// `EncodedPositionBlocks` copy and exact-capacity builders to avoid 2x Vec
/// doubling on top of live `encoded_blocks` / `impacts`).
fn assemble_singleton_batch(
    schema: SchemaRef,
    encoded_blocks: EncodedBlocks,
    impacts: Option<ImpactSkipData>,
    max_score: f32,
    length: u32,
    positions: Option<(LargeBinaryArray, ListArray)>,
) -> Result<RecordBatch> {
    let total_posting_bytes: usize = (0..encoded_blocks.len())
        .map(|idx| encoded_blocks.block(idx).len())
        .sum();
    let mut postings_builder = arrow::array::ListBuilder::with_capacity(
        arrow::array::LargeBinaryBuilder::with_capacity(encoded_blocks.len(), total_posting_bytes),
        1,
    );
    for idx in 0..encoded_blocks.len() {
        postings_builder
            .values()
            .append_value(encoded_blocks.block(idx));
    }
    postings_builder.append(true);
    let postings_arr = postings_builder.finish();
    drop(encoded_blocks);

    let max_scores_arr = Float32Array::from(vec![max_score]);
    let lengths_arr = UInt32Array::from(vec![length]);

    let mut columns: Vec<ArrayRef> = vec![
        Arc::new(postings_arr),
        Arc::new(max_scores_arr),
        Arc::new(lengths_arr),
    ];

    if schema.field_with_name(IMPACT_COL).is_ok() {
        let impacts = impacts.ok_or_else(|| {
            Error::index("singleton oversized batch missing impact data".to_owned())
        })?;
        let total_impact_bytes: usize = (0..impacts.entries().len())
            .map(|idx| impacts.entries().value(idx).len())
            .sum();
        let mut impacts_builder = arrow::array::ListBuilder::with_capacity(
            arrow::array::LargeBinaryBuilder::with_capacity(
                impacts.entries().len(),
                total_impact_bytes,
            ),
            1,
        );
        for idx in 0..impacts.entries().len() {
            impacts_builder
                .values()
                .append_value(impacts.entries().value(idx));
        }
        impacts_builder.append(true);
        columns.push(Arc::new(impacts_builder.finish()));
        drop(impacts);
    }

    if let Some((pos_bytes, pos_offsets)) = positions {
        columns.push(Arc::new(pos_bytes));
        columns.push(Arc::new(pos_offsets));
    }

    RecordBatch::try_new(schema, columns).map_err(Error::from)
}

/// Source of position bytes for an oversized singleton token.
enum OversizedPosSource {
    None,
    Windowed(Arc<dyn IndexBinaryReader>, usize),
    InMemory(bytes::Bytes),
}

/// Stream a single oversized token directly into a singleton `RecordBatch`,
/// writing compressed position blocks directly into a singleton
/// `Vec<u8>` + `ListBuilder<UInt32Builder>` (emitting exactly 1 offset per
/// logical position block even across multi-2 MiB windowed slices).
#[allow(clippy::too_many_arguments)]
async fn remap_oversized_token_singleton(
    schema: SchemaRef,
    posting_blocks: &LargeBinaryArray,
    orig_len: usize,
    pos_source: OversizedPosSource,
    pos_offsets: Option<&[u32]>,
    source_pos_codec: Option<PositionStreamCodec>,
    target_pos_codec: Option<PositionStreamCodec>,
    tail_codec: PostingTailCodec,
    block_size: usize,
    docs: &DocSet,
    orig_num_docs: u32,
    removed: &[u32],
    pre_size_pos_bytes: usize,
) -> Result<(Option<RecordBatch>, usize, usize)> {
    if orig_len == 0 {
        return Ok((None, 0, 0));
    }
    let num_src_blocks = orig_len.div_ceil(block_size);
    if posting_blocks.len() != num_src_blocks {
        return Err(Error::index(format!(
            "oversized posting list has {} blocks for length {orig_len}",
            posting_blocks.len()
        )));
    }
    let with_positions = target_pos_codec.is_some();
    let params = TokenRemapParams {
        posting_blocks,
        orig_len,
        pos_offsets,
        source_pos_codec,
        target_pos_codec,
        tail_codec,
        block_size,
        has_impacts: schema.field_with_name(IMPACT_COL).is_ok(),
        docs,
        orig_num_docs,
        removed,
    };
    let mut scratch = PostingRemapScratch::new(block_size);
    scratch.raw_block_scores.reserve(num_src_blocks);
    let mut pos_sink =
        with_positions.then(|| SingletonPosSink::new(pre_size_pos_bytes, num_src_blocks));

    let TokenRemapResult {
        summary,
        aligned_reused,
        total_blocks,
    } = match &pos_source {
        OversizedPosSource::Windowed(reader, window_bytes) if with_positions => {
            let offsets = pos_offsets.ok_or_else(|| {
                Error::index("windowed oversized remap missing position offsets".to_owned())
            })?;
            let src_codec = source_pos_codec.ok_or_else(|| {
                Error::index("windowed oversized remap missing source position codec".to_owned())
            })?;
            let dst_codec = target_pos_codec.expect("with_positions is true");
            validate_block_offsets(offsets, num_src_blocks, reader.len())?;
            let mut window = WindowedBinaryReader::new(reader.clone(), *window_bytes);
            remap_token_windowed(
                &params,
                &mut window,
                offsets,
                src_codec,
                dst_codec,
                &mut scratch,
                pos_sink.as_mut().expect("with_positions is true"),
            )
            .await?
        }
        _ => {
            let slice = match &pos_source {
                OversizedPosSource::InMemory(bytes) if with_positions => Some(bytes.as_ref()),
                _ => None,
            };
            remap_token_sync(&params, slice, &mut scratch, pos_sink.as_mut())?
        }
    };

    let Some(RemappedTokenSummary {
        max_score,
        surviving_len,
        impacts,
    }) = summary
    else {
        return Ok((None, aligned_reused, total_blocks));
    };
    let positions = pos_sink.map(SingletonPosSink::finish).transpose()?;
    let batch = assemble_singleton_batch(
        schema,
        scratch.encoded_blocks,
        impacts,
        max_score,
        surviving_len as u32,
        positions,
    )?;
    Ok((Some(batch), aligned_reused, total_blocks))
}

/// Classification of one row inside a Stage 1 chunk.
enum RowPlan {
    /// Normal row: `est_row_output_bytes <= posting_batch_bytes / 2` and (if
    /// positional) `est_pos_bytes <= target_chunk_bytes / 4`.
    NormalBatched {
        local_idx: usize,
        est_pos_bytes: usize,
        est_row_output_bytes: usize,
    },
    /// Probed positional outlier whose exact compressed length turned out
    /// small enough for the normal batch builder.
    NormalProbed {
        local_idx: usize,
        reader: Arc<dyn IndexBinaryReader>,
        est_row_output_bytes: usize,
    },
    /// Oversized row routed through `oversized_gate` with explicit workspace
    /// budget verification (`singleton_workspace_bytes`).
    Oversized {
        local_idx: usize,
        token_id: u32,
        source: OversizedPlanSource,
        projected_row_output_bytes: usize,
        largest_block_bytes: usize,
        src_bytes_for_workspace: usize,
    },
}

/// Per-token in-memory structural overhead simultaneously live during one
/// Stage 1 / Stage 2 streaming chunk:
/// - `Vec<RowPlan>` (`size_of::<RowPlan>()`)
/// - `sub_row_ests: Vec<(usize, usize)>` (2x worst-case `Vec` growth)
/// - Stage 1 & Stage 2 Arrow offset/length buffers (outer list `i32` offsets,
///   inner `LargeBinaryArray` `i64` offsets, `LENGTH_COL` `u32`, optional
///   positional block offset arrays and `COMPRESSED_POSITION_COL` `i64`
///   offsets, plus buffer alignment/null slack = 48 B/token).
pub(in crate::scalar::inverted) const STREAM_CHUNK_PER_TOKEN_OVERHEAD_BYTES: usize =
    std::mem::size_of::<RowPlan>() + 2 * std::mem::size_of::<(usize, usize)>() + 48;

enum OversizedPlanSource {
    NonPositional,
    Windowed(Arc<dyn IndexBinaryReader>),
    ArrowFallback,
}

/// Compute exact upper bound on a positional row's compressed bytes without
/// decoding blocks `0..B-1`: `offsets[B-1]` is the exact byte length of blocks
/// `0..B-1`, and only the final block `B-1` is decoded for `sum(freqs) * 5`.
/// Returns `(prefix_bytes, last_block_upper_bytes, largest_known_block_bytes)`.
#[allow(clippy::too_many_arguments)]
fn estimate_row_position_upper_bound(
    posting_blocks: &LargeBinaryArray,
    orig_len: usize,
    pos_offsets: &[u32],
    block_size: usize,
    tail_codec: PostingTailCodec,
    orig_num_docs: u32,
    tmp_doc_ids: &mut Vec<u32>,
    tmp_freqs: &mut Vec<u32>,
) -> Result<(usize, usize, usize)> {
    if orig_len == 0 || pos_offsets.is_empty() {
        return Ok((0, 0, 0));
    }
    let num_blocks = posting_blocks.len();
    if pos_offsets.len() != num_blocks {
        return Err(Error::index(format!(
            "position block offsets len {} != posting block len {num_blocks}",
            pos_offsets.len()
        )));
    }
    let prefix_bytes = *pos_offsets.last().unwrap() as usize;
    let last_block_len = {
        let rem = orig_len % block_size;
        if rem == 0 { block_size } else { rem }
    };
    decode_source_block(
        posting_blocks.value(num_blocks - 1),
        last_block_len,
        block_size,
        tail_codec,
        orig_num_docs,
        tmp_doc_ids,
        tmp_freqs,
    )?;
    let last_block_positions = sum_block_positions(tmp_freqs)?;
    // Each delta takes at most 5 bytes in VarintDocDelta and <= 4 bytes + 1 B/128
    // in PackedDelta; `last_block_positions * 5` is a strict upper bound.
    let last_block_upper = last_block_positions.saturating_mul(5);
    let mut largest_known_block = last_block_upper;
    for pair in pos_offsets.windows(2) {
        let len = pair[1].saturating_sub(pair[0]) as usize;
        largest_known_block = largest_known_block.max(len);
    }
    Ok((prefix_bytes, last_block_upper, largest_known_block))
}

/// Exact largest block byte length given `pos_offsets` and exact `payload_len`.
fn exact_largest_block_bytes(pos_offsets: &[u32], payload_len: usize) -> usize {
    if pos_offsets.is_empty() {
        return 0;
    }
    let mut max_len = 0usize;
    for pair in pos_offsets.windows(2) {
        max_len = max_len.max(pair[1].saturating_sub(pair[0]) as usize);
    }
    let last = payload_len.saturating_sub(*pos_offsets.last().unwrap() as usize);
    max_len.max(last)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PostingChunkPlan {
    tok_start: usize,
    tok_end: usize,
    est_stage1_bytes: usize,
    is_oversized_stage1: bool,
}

/// Conservative upper bound on the live `LENGTH_COL` Arrow batch retained by
/// [`PostingChunkPlanner`] during streaming remap (`4 B/row` UInt32 length
/// values plus Arrow buffer metadata).
pub(in crate::scalar::inverted) fn chunk_planner_window_bytes(
    total_tokens: usize,
    max_chunk_tokens: usize,
) -> usize {
    if total_tokens == 0 {
        return 0;
    }
    let window_rows = total_tokens
        .min(LENGTH_SCAN_WINDOW_ROWS)
        .min(max_chunk_tokens.max(256));
    window_rows
        .saturating_mul(std::mem::size_of::<u32>())
        .saturating_add(4096)
}

/// Incrementally stream `(tok_start, tok_end)` chunk plans by reading
/// `LENGTH_COL` in bounded row windows (`<= 256 KiB` RAM, shrinking with
/// `max_chunk_tokens`) without calling `ensure_metadata_loaded` or collecting
/// a partition-wide `Vec<PostingChunkPlan>`.
struct PostingChunkPlanner<'a> {
    reader: &'a dyn IndexReader,
    total_tokens: usize,
    block_size: usize,
    max_chunk_tokens: usize,
    window_rows: usize,
    max_children: u64,
    target_entries: u64,
    target_chunk_bytes: usize,
    block_overhead: usize,
    token_overhead: usize,
    next_tok: usize,
    win_start: usize,
    win_end: usize,
    win_batch: Option<RecordBatch>,
}

impl<'a> PostingChunkPlanner<'a> {
    fn new(
        reader: &'a dyn IndexReader,
        block_size: usize,
        with_position: bool,
        max_chunk_tokens: usize,
        target_chunk_bytes: usize,
    ) -> Self {
        let max_chunk_tokens = max_chunk_tokens.max(1);
        Self {
            reader,
            total_tokens: reader.num_rows(),
            block_size,
            max_chunk_tokens,
            window_rows: LENGTH_SCAN_WINDOW_ROWS.min(max_chunk_tokens.max(256)),
            max_children: POSTING_READ_MAX_LIST_CHILDREN.max(1),
            // Posting columns average <= ~8 B per posting entry; preserve the exact
            // normal multi-token chunk boundaries while flagging single-token chunks
            // whose Stage 1 payload exceeds `target_chunk_bytes`.
            target_entries: (target_chunk_bytes / 8).max(block_size) as u64,
            target_chunk_bytes,
            block_overhead: if with_position { 36usize } else { 32usize },
            token_overhead: if with_position { 20usize } else { 12usize },
            next_tok: 0,
            win_start: 0,
            win_end: 0,
            win_batch: None,
        }
    }

    fn resident_bytes(&self) -> usize {
        self.win_batch
            .as_ref()
            .map_or(0, |b| b.get_array_memory_size())
    }

    async fn next_chunk(&mut self) -> Result<Option<PostingChunkPlan>> {
        if self.next_tok >= self.total_tokens {
            self.win_batch = None;
            return Ok(None);
        }
        let cur_start = self.next_tok;
        let mut cur_tokens = 0usize;
        let mut cur_children = 0u64;
        let mut cur_entries = 0u64;
        let mut cur_stage1_bytes = 0usize;

        while self.next_tok < self.total_tokens {
            if self.win_batch.is_none() || self.next_tok >= self.win_end {
                // Drop the previous length window before loading the next.
                self.win_batch = None;
                let win_start = (self.next_tok / self.window_rows) * self.window_rows;
                let win_end = (win_start + self.window_rows).min(self.total_tokens);
                let batch = self
                    .reader
                    .read_range(win_start..win_end, Some(&[LENGTH_COL]))
                    .await?;
                self.win_start = win_start;
                self.win_end = win_end;
                self.win_batch = Some(batch);
            }
            let lengths = self
                .win_batch
                .as_ref()
                .expect("window batch loaded above")
                .column_by_name(LENGTH_COL)
                .and_then(|c| c.as_primitive_opt::<UInt32Type>())
                .ok_or_else(|| Error::index("FTS posting file missing UInt32 length column"))?;

            for tok in self.next_tok..self.win_end {
                let len = lengths.value(tok - self.win_start) as u64;
                let blocks = len.div_ceil(self.block_size as u64).max(1);
                // Conservative upper bound on materialized Stage 1 bytes:
                // posting blocks (<= 8 B/posting for doc_id + freq) plus list/binary
                // offsets, length column, and (when positional) block-offset column.
                let tok_stage1_bytes = usize::try_from(len)
                    .unwrap_or(usize::MAX)
                    .saturating_mul(8)
                    .saturating_add(
                        usize::try_from(blocks)
                            .unwrap_or(usize::MAX)
                            .saturating_mul(self.block_overhead),
                    )
                    .saturating_add(self.token_overhead);
                if cur_tokens > 0
                    && (cur_tokens >= self.max_chunk_tokens
                        || cur_children.saturating_add(blocks) > self.max_children
                        || cur_entries.saturating_add(len) > self.target_entries)
                {
                    self.next_tok = tok;
                    return Ok(Some(PostingChunkPlan {
                        tok_start: cur_start,
                        tok_end: tok,
                        est_stage1_bytes: cur_stage1_bytes,
                        is_oversized_stage1: cur_tokens == 1
                            && cur_stage1_bytes > self.target_chunk_bytes,
                    }));
                }
                cur_tokens += 1;
                cur_children = cur_children.saturating_add(blocks);
                cur_entries = cur_entries.saturating_add(len);
                cur_stage1_bytes = cur_stage1_bytes.saturating_add(tok_stage1_bytes);
                self.next_tok = tok + 1;
            }
            if self.next_tok >= self.win_end {
                self.win_batch = None;
            }
        }
        self.win_batch = None;
        Ok(Some(PostingChunkPlan {
            tok_start: cur_start,
            tok_end: self.total_tokens,
            est_stage1_bytes: cur_stage1_bytes,
            is_oversized_stage1: cur_tokens == 1 && cur_stage1_bytes > self.target_chunk_bytes,
        }))
    }
}

async fn send_batch_to_writer(
    batch: RecordBatch,
    tx: &mpsc::Sender<WriterCommand>,
    #[cfg(test)] on_batch_emitted: Option<&Arc<dyn Fn(usize) + Send + Sync>>,
) -> Result<()> {
    #[cfg(test)]
    if let Some(hook) = on_batch_emitted {
        hook(batch.get_array_memory_size());
    }
    tx.send(WriterCommand::Batch(batch))
        .await
        .map_err(|_| Error::internal("FTS remap posting writer task terminated early"))?;
    Ok(())
}

async fn flush_builder_to_writer(
    batch_builder: &mut PostingListBatchBuilder,
    tx: &mpsc::Sender<WriterCommand>,
    #[cfg(test)] on_batch_emitted: Option<&Arc<dyn Fn(usize) + Send + Sync>>,
) -> Result<()> {
    if batch_builder.is_empty() {
        return Ok(());
    }
    let batch = batch_builder.finish()?;
    send_batch_to_writer(
        batch,
        tx,
        #[cfg(test)]
        on_batch_emitted,
    )
    .await
}

async fn drain_writer(tx: &mpsc::Sender<WriterCommand>) -> Result<()> {
    let (ack_tx, ack_rx) = oneshot::channel();
    tx.send(WriterCommand::Drain(ack_tx))
        .await
        .map_err(|_| Error::internal("FTS remap posting writer task terminated early"))?;
    ack_rx
        .await
        .map_err(|_| Error::internal("FTS remap posting writer failed before drain ack"))?;
    Ok(())
}

/// Stream-remap a modern compressed partition's posting file directly to
/// `dest_store` without materializing all `PostingListBuilder`s.
#[allow(clippy::too_many_arguments)]
pub(in crate::scalar::inverted) async fn stream_remap_posting_file(
    posting_reader: &PostingListReader,
    dest_store: &dyn IndexStore,
    posting_path: &str,
    docs: Arc<DocSet>,
    orig_num_docs: u32,
    removed: Arc<Vec<u32>>,
    config: StreamRemapConfig,
) -> Result<StreamRemapOutcome> {
    let block_size = posting_reader.block_size();
    let source_tail_codec = posting_reader.posting_tail_codec();
    let target_tail_codec = config.format_version.posting_tail_codec();
    if source_tail_codec != target_tail_codec {
        return Err(Error::index(format!(
            "stream_remap_posting_file requires matching posting tail codec: source {source_tail_codec:?} vs target {target_tail_codec:?}"
        )));
    }
    let with_position = posting_reader.has_positions();
    let source_pos_codec = match posting_reader.positions_layout {
        PositionsLayout::None => None,
        PositionsLayout::SharedStream(codec) => Some(codec),
        PositionsLayout::LegacyPerDoc => {
            return Err(Error::index(
                "stream_remap_posting_file does not handle legacy per-doc positions".to_owned(),
            ));
        }
    };
    let target_pos_codec = if with_position {
        Some(config.format_version.position_codec().ok_or_else(|| {
            Error::index("target format missing shared position stream codec".to_owned())
        })?)
    } else {
        None
    };

    let schema = inverted_list_schema_for_version_with_block_size(
        with_position,
        config.format_version,
        block_size,
    );
    let has_impacts = schema.field_with_name(IMPACT_COL).is_ok();
    let raw_reader = posting_reader.reader.get().await?.clone();
    let mut chunk_planner = PostingChunkPlanner::new(
        raw_reader.as_ref(),
        block_size,
        with_position,
        config.max_chunk_tokens,
        config.target_chunk_bytes,
    );

    let mut writer = dest_store
        .new_index_file(posting_path, schema.clone())
        .await?;
    let (tx, mut rx) = mpsc::channel::<WriterCommand>(config.write_queue_size.max(1));

    struct AbortOnDrop<T>(Option<lance_core::utils::tokio::JoinHandle<T>>);
    impl<T> Drop for AbortOnDrop<T> {
        fn drop(&mut self) {
            if let Some(handle) = self.0.take() {
                handle.abort();
            }
        }
    }

    // Async writer task: runs concurrently with producer; immediately drops `rx`
    // on write error so producer stops promptly and the primary write error
    // surfaces cleanly. Only finalizes (`writer.finish()`) upon receiving an
    // explicit `WriterCommand::Finish` — aborting without finalizing on errors
    // or `NeedsExclusiveRetry` so incomplete outputs are never published.
    let mut writer_handle = AbortOnDrop(Some(lance_core::utils::tokio::spawn(async move {
        let mut should_finish = false;
        while let Some(cmd) = rx.recv().await {
            match cmd {
                WriterCommand::Batch(batch) => {
                    if let Err(err) = writer.write_record_batch(batch).await {
                        drop(rx);
                        return Err(err);
                    }
                }
                WriterCommand::Drain(ack) => {
                    let _ = ack.send(());
                }
                WriterCommand::Finish => {
                    should_finish = true;
                    break;
                }
            }
        }
        if should_finish {
            writer.finish().await.map(Some)
        } else {
            drop(writer);
            Ok(None)
        }
    })));

    // Worst-case compressed re-encoding expansion under deletions:
    // Every 128-delta PackedDelta source group can straddle at most 2 output
    // groups after deleting positions, so output bytes <= 2 * source_bytes + 640.
    // Codec conversions (e.g. VarintDocDelta -> PackedDelta) can expand up to 4x.
    let pos_expansion_multiplier = match (source_pos_codec, target_pos_codec) {
        (Some(PositionStreamCodec::PackedDelta), Some(PositionStreamCodec::PackedDelta))
            if !removed.is_empty() =>
        {
            2usize
        }
        (Some(src), Some(dst)) if src != dst => 4usize,
        _ => 1usize,
    };
    let pos_tail_slack = if with_position && !removed.is_empty() {
        640usize
    } else {
        0usize
    };

    let produce_res: Result<StreamRemapOutcome> = async {
        let mut batch_builder = Some(PostingListBatchBuilder::new(
            schema.clone(),
            with_position,
            config.format_version,
            config.posting_batch_rows.max(1),
        ));
        let mut scratch = Some(PostingRemapScratch::new(block_size));
        let total_tokens = raw_reader.num_rows();
        let mut removed_token_ids = Vec::new();
        // Grow `removed_token_ids` in amortized O(1) steps while clamping
        // capacity to `<= total_tokens` so it never geometrically overshoots
        // the `total_tokens * 4` byte budget (and allocates 0 bytes when no
        // tokens are removed).
        let push_removed_token = |vec: &mut Vec<u32>, token_id: u32| {
            if vec.len() == vec.capacity() {
                let remaining = total_tokens.saturating_sub(vec.len()).max(1);
                let grow = vec.capacity().max(1024).min(remaining);
                vec.reserve_exact(grow);
            }
            vec.push(token_id);
        };
        let mut oversized_tokens = 0usize;
        let mut aligned_blocks_reused = 0usize;
        let mut total_blocks_processed = 0usize;

        let half_batch_bytes = (config.posting_batch_bytes / 2).max(1);
        let quarter_chunk_bytes = (config.target_chunk_bytes / 4).max(1);
        let mut tmp_doc_ids = Vec::with_capacity(block_size);
        let mut tmp_freqs = Vec::with_capacity(block_size);

        while let Some(chunk) = chunk_planner.next_chunk().await? {
            let tok_start = chunk.tok_start;
            let tok_end = chunk.tok_end;

            // If a single high-frequency term exceeds the reserved Stage 1
            // `target_chunk_bytes` window, enforce budget/headroom and
            // serialize behind `oversized_gate` BEFORE `read_range` allocates
            // its posting blocks and position offsets. Declared before
            // `stage1_batch` so the guard is only released after `stage1_batch`
            // drops.
            let _stage1_oversized_guard = if chunk.is_oversized_stage1 {
                if chunk.est_stage1_bytes > config.available_budget_bytes {
                    if config.strict_memory_limit {
                        return Err(remap_budget::refusal(format!(
                            "FTS remap oversized Stage 1 token {tok_start} requires ~{} bytes, \
                             exceeding available memory budget {} bytes",
                            chunk.est_stage1_bytes, config.available_budget_bytes
                        )));
                    }
                    if !config.exclusive_mode {
                        return Ok(StreamRemapOutcome::NeedsExclusiveRetry);
                    }
                    tracing::warn!(
                        token_id = tok_start,
                        est_stage1_bytes = chunk.est_stage1_bytes,
                        available_budget_bytes = config.available_budget_bytes,
                        "FTS remap oversized Stage 1 token exceeds estimated budget on unconstrained host; proceeding exclusively"
                    );
                }
                let stage1_est_overshoot = chunk
                    .est_stage1_bytes
                    .saturating_sub(config.target_chunk_bytes);
                if !config.exclusive_mode
                    && stage1_est_overshoot
                        > config
                            .oversized_headroom_bytes
                            .saturating_add(config.own_pipeline_bytes)
                {
                    return Ok(StreamRemapOutcome::NeedsExclusiveRetry);
                }
                flush_builder_to_writer(
                    batch_builder.as_mut().unwrap(),
                    &tx,
                    #[cfg(test)]
                    config.on_batch_emitted.as_ref(),
                )
                .await?;
                drain_writer(&tx).await?;
                let guard = config.oversized_gate.lock().await;
                #[cfg(test)]
                if let Some(hook) = &config.on_oversized_entered {
                    hook(tok_start as u32).await;
                }
                Some(guard)
            } else {
                None
            };

            // Stage 1: read ONLY posting blocks, lengths, and (if positional)
            // block offsets — never MAX_SCORE_COL, IMPACT_COL, or unbounded
            // COMPRESSED_POSITION_COL.
            let stage1_cols: &[&str] = if with_position {
                &[POSTING_COL, LENGTH_COL, POSITION_BLOCK_OFFSET_COL]
            } else {
                &[POSTING_COL, LENGTH_COL]
            };
            let stage1_batch = Arc::new(
                raw_reader
                    .read_range(tok_start..tok_end, Some(stage1_cols))
                    .await?,
            );
            let postings_col = stage1_batch
                .column_by_name(POSTING_COL)
                .ok_or_else(|| Error::index("FTS posting file missing posting column"))?
                .as_list::<i32>();
            let lengths_col = stage1_batch
                .column_by_name(LENGTH_COL)
                .and_then(|c| c.as_primitive_opt::<UInt32Type>())
                .ok_or_else(|| Error::index("FTS posting file missing length column"))?;
            let offsets_col = if with_position {
                Some(
                    stage1_batch
                        .column_by_name(POSITION_BLOCK_OFFSET_COL)
                        .ok_or_else(|| {
                            Error::index("FTS positional posting file missing block offsets column")
                        })?
                        .as_list::<i32>(),
                )
            } else {
                None
            };

            // Classify every row in the Stage 1 chunk using complete projected
            // output bytes (R5 Refinement 1: covers BOTH non-positional high-DF
            // terms AND 10-bit packed long-position terms).
            let chunk_rows = stage1_batch.num_rows();
            let mut plans = Vec::with_capacity(chunk_rows);
            for local_idx in 0..chunk_rows {
                let token_id = (tok_start + local_idx) as u32;
                let orig_len = lengths_col.value(local_idx) as usize;
                let posting_val = postings_col.value(local_idx);
                let posting_blocks = posting_val.as_binary::<i64>();
                let num_blocks = posting_blocks.len();
                let mut src_posting_bytes = 0usize;
                for b in 0..num_blocks {
                    src_posting_bytes = src_posting_bytes.saturating_add(posting_blocks.value(b).len());
                }
                let est_posting_output_bytes = if removed.is_empty() {
                    src_posting_bytes
                } else {
                    src_posting_bytes
                        .saturating_mul(2)
                        .min(orig_len.saturating_mul(8).saturating_add(num_blocks.saturating_mul(32)))
                        .max(src_posting_bytes)
                };
                let est_impact_bytes = if has_impacts {
                    orig_len
                        .saturating_mul(8)
                        .saturating_add(num_blocks.saturating_mul(16))
                } else {
                    0
                };
                let row_offset_overhead = num_blocks.saturating_mul(16).saturating_add(128);

                if !with_position {
                    let projected = est_posting_output_bytes
                        .saturating_add(est_impact_bytes)
                        .saturating_add(row_offset_overhead);
                    if projected > half_batch_bytes {
                        plans.push(RowPlan::Oversized {
                            local_idx,
                            token_id,
                            source: OversizedPlanSource::NonPositional,
                            projected_row_output_bytes: projected,
                            largest_block_bytes: 0,
                            src_bytes_for_workspace: src_posting_bytes,
                        });
                    } else {
                        plans.push(RowPlan::NormalBatched {
                            local_idx,
                            est_pos_bytes: 0,
                            est_row_output_bytes: projected,
                        });
                    }
                    continue;
                }

                let pos_off_arr = offsets_col.unwrap().value(local_idx);
                let pos_offsets = pos_off_arr.as_primitive::<UInt32Type>().values();
                let (prefix_pos_bytes, last_block_pos_upper, est_largest_block) =
                    estimate_row_position_upper_bound(
                        posting_blocks,
                        orig_len,
                        pos_offsets,
                        block_size,
                        source_tail_codec,
                        orig_num_docs,
                        &mut tmp_doc_ids,
                        &mut tmp_freqs,
                    )?;
                let est_pos_read_upper = prefix_pos_bytes.saturating_add(last_block_pos_upper);
                let est_pos_output_upper = prefix_pos_bytes
                    .saturating_mul(pos_expansion_multiplier)
                    .saturating_add(last_block_pos_upper)
                    .saturating_add(pos_tail_slack);
                let upper_projected = est_posting_output_bytes
                    .saturating_add(est_impact_bytes)
                    .saturating_add(est_pos_output_upper)
                    .saturating_add(row_offset_overhead);

                if upper_projected <= half_batch_bytes && est_pos_read_upper <= quarter_chunk_bytes {
                    plans.push(RowPlan::NormalBatched {
                        local_idx,
                        est_pos_bytes: est_pos_read_upper,
                        est_row_output_bytes: upper_projected,
                    });
                } else {
                    // Probe ONLY outlier tokens via `try_prepare_binary_value`.
                    match raw_reader
                        .try_prepare_binary_value(COMPRESSED_POSITION_COL, u64::from(token_id))
                        .await?
                    {
                        Some(binary_reader) => {
                            let actual_pos_bytes =
                                usize::try_from(binary_reader.len()).map_err(|_| {
                                    Error::index(format!(
                                        "position payload {} bytes overflows usize",
                                        binary_reader.len()
                                    ))
                                })?;
                            let projected_pos_output = actual_pos_bytes
                                .saturating_mul(pos_expansion_multiplier)
                                .saturating_add(pos_tail_slack);
                            let projected = est_posting_output_bytes
                                .saturating_add(est_impact_bytes)
                                .saturating_add(projected_pos_output)
                                .saturating_add(row_offset_overhead);
                            if projected > half_batch_bytes
                                || actual_pos_bytes > config.target_chunk_bytes
                            {
                                let largest_block =
                                    exact_largest_block_bytes(pos_offsets, actual_pos_bytes)
                                        .saturating_mul(pos_expansion_multiplier);
                                plans.push(RowPlan::Oversized {
                                    local_idx,
                                    token_id,
                                    source: OversizedPlanSource::Windowed(binary_reader),
                                    projected_row_output_bytes: projected,
                                    largest_block_bytes: largest_block,
                                    src_bytes_for_workspace: WINDOW_READ_BYTES
                                        .min(actual_pos_bytes),
                                });
                            } else {
                                plans.push(RowPlan::NormalProbed {
                                    local_idx,
                                    reader: binary_reader,
                                    est_row_output_bytes: projected,
                                });
                            }
                        }
                        None => {
                            // Unsupported/constant encoding fallback: serialize
                            // under `oversized_gate` and verify workspace budget.
                            plans.push(RowPlan::Oversized {
                                local_idx,
                                token_id,
                                source: OversizedPlanSource::ArrowFallback,
                                projected_row_output_bytes: upper_projected,
                                largest_block_bytes: est_largest_block
                                    .saturating_mul(pos_expansion_multiplier),
                                src_bytes_for_workspace: est_pos_read_upper,
                            });
                        }
                    }
                }
            }

            // Execute plans in exact token_id order!
            let mut plan_idx = 0usize;
            while plan_idx < plans.len() {
                match &plans[plan_idx] {
                    RowPlan::NormalBatched { .. } => {
                        // Group contiguous NormalBatched rows into a Stage 2
                        // position sub-range bounded by `target_chunk_bytes`.
                        let sub_start = plan_idx;
                        let mut acc_pos_bytes = 0usize;
                        let mut sub_row_ests = Vec::new();
                        while plan_idx < plans.len() {
                            if let RowPlan::NormalBatched {
                                local_idx,
                                est_pos_bytes,
                                est_row_output_bytes,
                            } = plans[plan_idx]
                            {
                                if !sub_row_ests.is_empty()
                                    && acc_pos_bytes.saturating_add(est_pos_bytes)
                                        > config.target_chunk_bytes
                                {
                                    break;
                                }
                                acc_pos_bytes = acc_pos_bytes.saturating_add(est_pos_bytes);
                                sub_row_ests.push((local_idx, est_row_output_bytes));
                                plan_idx += 1;
                            } else {
                                break;
                            }
                        }
                        let first_local = sub_row_ests[0].0;
                        let last_local = sub_row_ests.last().unwrap().0;
                        let pos_batch = if with_position {
                            Some(Arc::new(
                                raw_reader
                                    .read_range(
                                        (tok_start + first_local)..(tok_start + last_local + 1),
                                        Some(&[COMPRESSED_POSITION_COL]),
                                    )
                                    .await?,
                            ))
                        } else {
                            None
                        };

                        // Process sub-range inside `spawn_cpu`, yielding as
                        // soon as 1 output `RecordBatch` is ready (preflight
                        // flush before overshoot -> 1-CPU deadlock-free!).
                        let mut cursor_in_sub = 0usize;
                        let sub_row_ests = Arc::new(sub_row_ests);
                        while cursor_in_sub < sub_row_ests.len() {
                            let builder_in = batch_builder.take().unwrap();
                            let scratch_in = scratch.take().unwrap();
                            let stage1_ref = stage1_batch.clone();
                            let pos_ref = pos_batch.clone();
                            let docs_ref = docs.clone();
                            let removed_ref = removed.clone();
                            let ests_ref = sub_row_ests.clone();
                            let posting_batch_bytes = config.posting_batch_bytes;
                            let posting_batch_rows = config.posting_batch_rows.max(1);

                            let (
                                builder_out,
                                scratch_out,
                                next_cursor,
                                ready_batch,
                                sub_removed,
                                sub_aligned,
                                sub_blocks,
                            ) = spawn_cpu(move || {
                                let mut builder = builder_in;
                                let mut scratch = scratch_in;
                                let postings_col = stage1_ref
                                    .column_by_name(POSTING_COL)
                                    .unwrap()
                                    .as_list::<i32>();
                                let lengths_col = stage1_ref
                                    .column_by_name(LENGTH_COL)
                                    .unwrap()
                                    .as_primitive::<UInt32Type>();
                                let offsets_col = with_position.then(|| {
                                    stage1_ref
                                        .column_by_name(POSITION_BLOCK_OFFSET_COL)
                                        .unwrap()
                                        .as_list::<i32>()
                                });
                                let pos_bytes_col = pos_ref.as_ref().map(|b| {
                                    b.column_by_name(COMPRESSED_POSITION_COL)
                                        .unwrap()
                                        .as_binary::<i64>()
                                });

                                let mut local_removed = Vec::new();
                                let mut local_aligned = 0usize;
                                let mut local_blocks = 0usize;
                                let mut ready = None;
                                let mut idx = cursor_in_sub;

                                while idx < ests_ref.len() {
                                    let (local_idx, row_est) = ests_ref[idx];
                                    // Preflight flush BEFORE appending if the
                                    // next row would push allocated capacity
                                    // past `posting_batch_bytes`.
                                    if !builder.is_empty()
                                        && (builder.len() >= posting_batch_rows
                                            || builder
                                                .allocated_bytes()
                                                .saturating_add(row_est)
                                                > posting_batch_bytes)
                                    {
                                        ready = Some(builder.finish()?);
                                        break;
                                    }

                                    let token_id = (tok_start + local_idx) as u32;
                                    let orig_len = lengths_col.value(local_idx) as usize;
                                    let posting_val = postings_col.value(local_idx);
                                    let posting_blocks = posting_val.as_binary::<i64>();
                                    let pos_off_arr =
                                        offsets_col.as_ref().map(|c| c.value(local_idx));
                                    let pos_offsets = pos_off_arr
                                        .as_ref()
                                        .map(|a| a.as_primitive::<UInt32Type>().values().as_ref());
                                    let pos_bytes = pos_bytes_col
                                        .as_ref()
                                        .map(|c| c.value(local_idx - first_local));

                                    let (survived, reused, blocks) = remap_token_into_builder(
                                        posting_blocks,
                                        orig_len,
                                        pos_bytes,
                                        pos_offsets,
                                        source_pos_codec,
                                        target_pos_codec,
                                        source_tail_codec,
                                        block_size,
                                        docs_ref.as_ref(),
                                        orig_num_docs,
                                        removed_ref.as_slice(),
                                        &mut builder,
                                        &mut scratch,
                                    )?;
                                    local_aligned += reused;
                                    local_blocks += blocks;
                                    if !survived {
                                        local_removed.push(token_id);
                                    }
                                    idx += 1;

                                    if builder.len() >= posting_batch_rows
                                        || builder.allocated_bytes() >= posting_batch_bytes
                                    {
                                        ready = Some(builder.finish()?);
                                        break;
                                    }
                                }

                                Result::Ok((
                                    builder,
                                    scratch,
                                    idx,
                                    ready,
                                    local_removed,
                                    local_aligned,
                                    local_blocks,
                                ))
                            })
                            .await?;

                            batch_builder = Some(builder_out);
                            scratch = Some(scratch_out);
                            cursor_in_sub = next_cursor;
                            for tok in sub_removed {
                                push_removed_token(&mut removed_token_ids, tok);
                            }
                            aligned_blocks_reused += sub_aligned;
                            total_blocks_processed += sub_blocks;

                            if let Some(batch) = ready_batch {
                                send_batch_to_writer(
                                    batch,
                                    &tx,
                                    #[cfg(test)]
                                    config.on_batch_emitted.as_ref(),
                                )
                                .await?;
                            }
                        }
                        let _ = sub_start;
                    }
                    RowPlan::NormalProbed {
                        local_idx,
                        reader,
                        est_row_output_bytes,
                    } => {
                        let local_idx = *local_idx;
                        let est_row_output_bytes = *est_row_output_bytes;
                        let payload_len = reader.len();
                        let pos_bytes_buf = if payload_len == 0 {
                            bytes::Bytes::new()
                        } else {
                            let range = 0..payload_len;
                            let mut bufs = reader
                                .read_slices(std::slice::from_ref(&range))
                                .await?;
                            if bufs.len() != 1 || bufs[0].len() as u64 != payload_len {
                                return Err(Error::index(
                                    "probed normal position read returned invalid byte count"
                                        .to_owned(),
                                ));
                            }
                            bufs.remove(0)
                        };
                        {
                            let bb = batch_builder.as_mut().unwrap();
                            if !bb.is_empty()
                                && (bb.len() >= config.posting_batch_rows.max(1)
                                    || bb.allocated_bytes().saturating_add(est_row_output_bytes)
                                        > config.posting_batch_bytes)
                            {
                                flush_builder_to_writer(
                                    bb,
                                    &tx,
                                    #[cfg(test)]
                                    config.on_batch_emitted.as_ref(),
                                )
                                .await?;
                            }
                        }
                        let token_id = (tok_start + local_idx) as u32;
                        let builder_in = batch_builder.take().unwrap();
                        let scratch_in = scratch.take().unwrap();
                        let stage1_ref = stage1_batch.clone();
                        let docs_ref = docs.clone();
                        let removed_ref = removed.clone();
                        let posting_batch_bytes = config.posting_batch_bytes;
                        let posting_batch_rows = config.posting_batch_rows.max(1);

                        let (builder_out, scratch_out, ready_batch, survived, reused, blocks) =
                            spawn_cpu(move || {
                                let mut builder = builder_in;
                                let mut scratch = scratch_in;
                                let postings_col = stage1_ref
                                    .column_by_name(POSTING_COL)
                                    .unwrap()
                                    .as_list::<i32>();
                                let lengths_col = stage1_ref
                                    .column_by_name(LENGTH_COL)
                                    .unwrap()
                                    .as_primitive::<UInt32Type>();
                                let offsets_col = stage1_ref
                                    .column_by_name(POSITION_BLOCK_OFFSET_COL)
                                    .unwrap()
                                    .as_list::<i32>();
                                let orig_len = lengths_col.value(local_idx) as usize;
                                let posting_val = postings_col.value(local_idx);
                                let posting_blocks = posting_val.as_binary::<i64>();
                                let pos_off_arr = offsets_col.value(local_idx);
                                let pos_offsets =
                                    pos_off_arr.as_primitive::<UInt32Type>().values().as_ref();

                                let (survived, reused, blocks) = remap_token_into_builder(
                                    posting_blocks,
                                    orig_len,
                                    Some(pos_bytes_buf.as_ref()),
                                    Some(pos_offsets),
                                    source_pos_codec,
                                    target_pos_codec,
                                    source_tail_codec,
                                    block_size,
                                    docs_ref.as_ref(),
                                    orig_num_docs,
                                    removed_ref.as_slice(),
                                    &mut builder,
                                    &mut scratch,
                                )?;
                                let ready = if !builder.is_empty()
                                    && (builder.len() >= posting_batch_rows
                                        || builder.allocated_bytes() >= posting_batch_bytes)
                                {
                                    Some(builder.finish()?)
                                } else {
                                    None
                                };
                                Result::Ok((builder, scratch, ready, survived, reused, blocks))
                            })
                            .await?;

                        batch_builder = Some(builder_out);
                        scratch = Some(scratch_out);
                        aligned_blocks_reused += reused;
                        total_blocks_processed += blocks;
                        if !survived {
                            push_removed_token(&mut removed_token_ids, token_id);
                        }
                        if let Some(batch) = ready_batch {
                            send_batch_to_writer(
                                batch,
                                &tx,
                                #[cfg(test)]
                                config.on_batch_emitted.as_ref(),
                            )
                            .await?;
                        }
                        plan_idx += 1;
                    }
                    RowPlan::Oversized {
                        local_idx,
                        token_id,
                        source,
                        projected_row_output_bytes,
                        largest_block_bytes,
                        src_bytes_for_workspace,
                    } => {
                        let local_idx = *local_idx;
                        let token_id = *token_id;
                        let projected = *projected_row_output_bytes;
                        let largest_block = *largest_block_bytes;
                        let src_ws = *src_bytes_for_workspace;

                        // Flush normal builder BEFORE acquiring oversized_gate
                        // and drain own writer so 0 other output batches are live.
                        // Skip re-draining/re-locking when `_stage1_oversized_guard`
                        // already drained and acquired `oversized_gate` before Stage 1.
                        let _gate = if _stage1_oversized_guard.is_none() {
                            flush_builder_to_writer(
                                batch_builder.as_mut().unwrap(),
                                &tx,
                                #[cfg(test)]
                                config.on_batch_emitted.as_ref(),
                            )
                            .await?;
                            drain_writer(&tx).await?;

                            // Strict lock hierarchy: `oversized_gate` is strictly
                            // below `budget_semaphore` and never awaits any
                            // semaphore permits.
                            let guard = config.oversized_gate.lock().await;
                            #[cfg(test)]
                            if let Some(hook) = &config.on_oversized_entered {
                                hook(token_id).await;
                            }
                            Some(guard)
                        } else {
                            None
                        };

                        // R5 Refinement 3: Check absolute strict limit FIRST
                        // (including actual live Stage 1 chunk + RowPlan
                        // memory) so an irreducible partition whose
                        // `own_pipeline_bytes` exceeds `available_budget_bytes`
                        // can never bypass the strict memory ceiling via
                        // `headroom + own_pipeline`. If the oversized token
                        // itself fits within `available_budget_bytes` and the
                        // Stage 1 read chunk contains > 1 token and can still
                        // shrink, retry with a smaller read chunk before
                        // returning `Backpressure` so increasing the strict
                        // budget never rejects a token that passes at a smaller
                        // budget (while never looping futilely on 1-token chunks).
                        let stage1_resident_bytes = stage1_batch
                            .get_array_memory_size()
                            .saturating_add(
                                plans
                                    .capacity()
                                    .saturating_mul(std::mem::size_of::<RowPlan>()),
                            )
                            .saturating_add(chunk_planner.resident_bytes());
                        let singleton_workspace_bytes = src_ws
                            .saturating_add(largest_block)
                            .saturating_add(projected.saturating_mul(2));
                        let total_oversized_bytes =
                            singleton_workspace_bytes.saturating_add(stage1_resident_bytes);
                        if total_oversized_bytes > config.available_budget_bytes {
                            if config.strict_memory_limit {
                                drop(_gate);
                                if chunk_rows > 1
                                    && singleton_workspace_bytes < config.available_budget_bytes
                                    && (config.target_chunk_bytes > (32 << 10)
                                        || config.max_chunk_tokens > 256)
                                {
                                    return Ok(StreamRemapOutcome::NeedsSmallerReadChunk);
                                }
                                return Err(remap_budget::refusal(format!(
                                    "FTS remap oversized token {token_id} requires {total_oversized_bytes} bytes \
                                     (workspace={singleton_workspace_bytes}, stage1_resident={stage1_resident_bytes}), \
                                     exceeding available memory budget {} bytes",
                                    config.available_budget_bytes
                                )));
                            }
                            if config.exclusive_mode {
                                tracing::warn!(
                                    token_id,
                                    singleton_workspace_bytes,
                                    stage1_resident_bytes,
                                    available_budget_bytes = config.available_budget_bytes,
                                    "FTS remap oversized token exceeds estimated budget on unconstrained host; proceeding exclusively"
                                );
                            }
                        }
                        let stage1_overshoot =
                            stage1_resident_bytes.saturating_sub(config.target_chunk_bytes);
                        let effective_oversized_budget = if config.exclusive_mode {
                            config.available_budget_bytes
                        } else {
                            config
                                .oversized_headroom_bytes
                                .saturating_add(config.own_pipeline_bytes)
                                .saturating_sub(stage1_overshoot)
                                .min(
                                    config
                                        .available_budget_bytes
                                        .saturating_sub(stage1_resident_bytes),
                                )
                        };
                        if !config.exclusive_mode
                            && singleton_workspace_bytes > effective_oversized_budget
                        {
                            drop(_gate);
                            return Ok(StreamRemapOutcome::NeedsExclusiveRetry);
                        }

                        oversized_tokens += 1;
                        let orig_len = lengths_col.value(local_idx) as usize;
                        let posting_val = postings_col.value(local_idx);
                        let posting_blocks = posting_val.as_binary::<i64>();
                        let pos_off_arr = offsets_col.as_ref().map(|c| c.value(local_idx));
                        let pos_offsets = pos_off_arr
                            .as_ref()
                            .map(|a| a.as_primitive::<UInt32Type>().values().as_ref());

                        let (pos_source, pre_size_pos) = match source {
                            OversizedPlanSource::NonPositional => (OversizedPosSource::None, 0),
                            OversizedPlanSource::Windowed(reader) => {
                                let pre_size = if removed.is_empty() {
                                    usize::try_from(reader.len()).unwrap_or(0)
                                } else {
                                    0
                                };
                                (
                                    OversizedPosSource::Windowed(reader.clone(), WINDOW_READ_BYTES),
                                    pre_size,
                                )
                            }
                            OversizedPlanSource::ArrowFallback => {
                                let row = token_id as usize;
                                let fallback_batch = raw_reader
                                    .read_range(row..row + 1, Some(&[COMPRESSED_POSITION_COL]))
                                    .await?;
                                let raw_slice = fallback_batch
                                    .column_by_name(COMPRESSED_POSITION_COL)
                                    .ok_or_else(|| {
                                        Error::index(
                                            "fallback oversized read missing position column"
                                                .to_owned(),
                                        )
                                    })?
                                    .as_binary::<i64>()
                                    .value(0);
                                let owned = bytes::Bytes::copy_from_slice(raw_slice);
                                let pre_size = if removed.is_empty() { owned.len() } else { 0 };
                                drop(fallback_batch);
                                (OversizedPosSource::InMemory(owned), pre_size)
                            }
                        };

                        let (singleton_batch, reused, blocks) = remap_oversized_token_singleton(
                            schema.clone(),
                            posting_blocks,
                            orig_len,
                            pos_source,
                            pos_offsets,
                            source_pos_codec,
                            target_pos_codec,
                            source_tail_codec,
                            block_size,
                            docs.as_ref(),
                            orig_num_docs,
                            removed.as_slice(),
                            pre_size_pos,
                        )
                        .await?;
                        aligned_blocks_reused += reused;
                        total_blocks_processed += blocks;

                        match singleton_batch {
                            Some(batch) => {
                                send_batch_to_writer(
                                    batch,
                                    &tx,
                                    #[cfg(test)]
                                    config.on_batch_emitted.as_ref(),
                                )
                                .await?;
                                // Wait for writer to write AND drop the
                                // singleton batch BEFORE releasing oversized_gate.
                                drain_writer(&tx).await?;
                            }
                            None => {
                                push_removed_token(&mut removed_token_ids, token_id);
                            }
                        }

                        drop(_gate);
                        plan_idx += 1;
                    }
                }
            }
        }

        flush_builder_to_writer(
            batch_builder.as_mut().unwrap(),
            &tx,
            #[cfg(test)]
            config.on_batch_emitted.as_ref(),
        )
        .await?;
        tx.send(WriterCommand::Finish)
            .await
            .map_err(|_| Error::internal("FTS remap posting writer task terminated early"))?;
        Ok(StreamRemapOutcome::Completed(StreamRemapStats {
            posting_file: None,
            removed_token_ids,
            oversized_tokens,
            aligned_blocks_reused,
            total_blocks_processed,
        }))
    }
    .await;

    // Close channel and join writer; primary writer error always takes
    // precedence over `NeedsExclusiveRetry` or producer send failures.
    // Await by mutable reference while `AbortOnDrop` retains ownership so
    // cancellation during `writer.finish()` still aborts the writer task.
    drop(tx);
    let writer_res = writer_handle
        .0
        .as_mut()
        .expect("writer handle must be joined once")
        .await
        .map_err(|err| Error::internal(format!("FTS remap posting writer task panicked: {err}")))?;
    writer_handle.0 = None;

    match (produce_res, writer_res) {
        (_, Err(writer_err)) => Err(writer_err),
        (Ok(StreamRemapOutcome::Completed(mut stats)), Ok(Some(file))) => {
            stats.posting_file = Some(file);
            Ok(StreamRemapOutcome::Completed(stats))
        }
        (Ok(StreamRemapOutcome::Completed(_)), Ok(None)) => Err(Error::internal(
            "FTS remap posting writer finished without returning an index file",
        )),
        (Ok(StreamRemapOutcome::NeedsExclusiveRetry), Ok(_)) => {
            Ok(StreamRemapOutcome::NeedsExclusiveRetry)
        }
        (Ok(StreamRemapOutcome::NeedsSmallerReadChunk), Ok(_)) => {
            Ok(StreamRemapOutcome::NeedsSmallerReadChunk)
        }
        (Err(prod_err), Ok(_)) => Err(prod_err),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scalar::inverted::builder::{
        InnerBuilder, PositionRecorder, inverted_list_schema_for_version_with_block_size,
    };
    use crate::scalar::inverted::encoding::{
        decode_position_stream_block, decompress_posting_list_with_tail_codec_and_block_size,
    };
    use crate::scalar::inverted::index::{
        MAX_SCORE_COL, PostingListBuilder, TokenSet, TokenSetFormat, posting_file_path,
    };
    use crate::scalar::lance_format::LanceIndexStore;
    use lance_core::cache::LanceCache;
    use lance_core::utils::row_addr_remap::RowAddrRemap;
    use lance_index_core::remapping::{BatchRowIdRemapper, RowAddrTranslator};
    use lance_io::storage::Storage;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn make_mem_store() -> Arc<LanceIndexStore> {
        Arc::new(LanceIndexStore::with_format_version(
            Arc::new(Storage::memory()),
            lance_io::storage::Path::from("index"),
            Arc::new(LanceCache::no_cache()),
            lance_file::version::ConcreteFileVersion::V2_2,
        ))
    }

    fn make_doc_set(num_docs: usize) -> DocSet {
        let mut docs = DocSet::default();
        for i in 0..num_docs {
            docs.append(i as u64 * 2 + 10, (i % 17 + 3) as u32);
        }
        docs
    }

    async fn build_single_partition_posting_store(
        docs: &DocSet,
        postings: Vec<PostingListBuilder>,
        format_version: InvertedListFormatVersion,
        block_size: usize,
        with_position: bool,
    ) -> (Arc<LanceIndexStore>, PostingListReader) {
        let store = make_mem_store();
        let mut inner = InnerBuilder::new_with_format_version_and_block_size(
            0,
            with_position,
            TokenSetFormat::Fst,
            format_version,
            block_size,
        );
        inner.docs = docs.clone();
        for i in 0..postings.len() {
            inner.tokens.get_or_add(&format!("tok_{i:05}"));
        }
        inner.posting_lists = postings;
        inner.write(store.as_ref()).await.unwrap();
        let reader = store.open_index_file(&posting_file_path(0)).await.unwrap();
        let posting_reader = PostingListReader::try_new(reader, &LanceCache::no_cache())
            .await
            .unwrap();
        (store, posting_reader)
    }

    /// Build a V2.2 posting store whose `COMPRESSED_POSITION_COL` explicitly
    /// uses `STRUCTURAL_ENCODING_MINIBLOCK` so rows > 256 bytes stay in
    /// MiniBlockLayout (rather than FullZip) and exercise the real `Windowed`
    /// `try_prepare_binary_value` -> `Some(...)` reader path.
    async fn build_single_partition_miniblock_posting_store(
        docs: &DocSet,
        postings: Vec<PostingListBuilder>,
        format_version: InvertedListFormatVersion,
        block_size: usize,
    ) -> (Arc<LanceIndexStore>, PostingListReader) {
        use lance_encoding::constants::{
            STRUCTURAL_ENCODING_META_KEY, STRUCTURAL_ENCODING_MINIBLOCK,
        };

        let (tmp_store, _) =
            build_single_partition_posting_store(docs, postings, format_version, block_size, true)
                .await;
        let tmp_reader = tmp_store
            .open_index_file(&posting_file_path(0))
            .await
            .unwrap();
        let num_rows = tmp_reader.num_rows();
        let batch = tmp_reader.read_range(0..num_rows, None).await.unwrap();
        let orig_schema = batch.schema();
        let fields: Vec<Arc<arrow_schema::Field>> = orig_schema
            .fields()
            .iter()
            .map(|field| {
                if field.name() == COMPRESSED_POSITION_COL {
                    let mut meta = field.metadata().clone();
                    meta.insert(
                        STRUCTURAL_ENCODING_META_KEY.to_owned(),
                        STRUCTURAL_ENCODING_MINIBLOCK.to_owned(),
                    );
                    Arc::new((**field).clone().with_metadata(meta))
                } else {
                    field.clone()
                }
            })
            .collect();
        let mb_schema = Arc::new(arrow_schema::Schema::new_with_metadata(
            fields,
            tmp_reader.schema().metadata.clone(),
        ));
        let mb_batch = RecordBatch::try_new(mb_schema.clone(), batch.columns().to_vec()).unwrap();
        let store = make_mem_store();
        let mut writer = store
            .new_index_file(&posting_file_path(0), mb_schema)
            .await
            .unwrap();
        writer.write_record_batch(mb_batch).await.unwrap();
        writer.finish().await.unwrap();
        let reader = store.open_index_file(&posting_file_path(0)).await.unwrap();
        let posting_reader = PostingListReader::try_new(reader, &LanceCache::no_cache())
            .await
            .unwrap();
        (store, posting_reader)
    }

    fn build_boundary_postings(
        format_version: InvertedListFormatVersion,
        block_size: usize,
        doc_stride: usize,
    ) -> Vec<PostingListBuilder> {
        let lengths = [
            block_size - 1,
            block_size,
            block_size + 1,
            block_size * 2,
            block_size * 2 + 1,
            13,
        ];
        let mut postings = Vec::with_capacity(lengths.len());
        for (t_idx, &len) in lengths.iter().enumerate() {
            let mut pb = PostingListBuilder::new_with_posting_tail_codec_and_block_size(
                true,
                format_version.posting_tail_codec(),
                block_size,
            );
            let start_doc = if t_idx == 5 { block_size + 5 } else { 0 };
            for i in 0..len {
                let doc_id = ((start_doc + i) * doc_stride) as u32;
                // Vary frequencies across 1..200 so PackedDelta exercises
                // aligned 128-delta group skips AND partial tail varints.
                let freq = if i % 7 == 0 { 135 } else { (i % 5 + 1) as u32 };
                let positions: Vec<u32> = (0..freq).map(|p| p * 3 + (i as u32 % 4)).collect();
                pb.add(doc_id, PositionRecorder::Position(positions.into()));
            }
            postings.push(pb);
        }
        postings
    }

    /// Wrapper `IndexReader` that disables `try_prepare_binary_value` (forces
    /// `OversizedPlanSource::ArrowFallback`) while delegating all other reads.
    struct NoBinaryProbeReader {
        inner: Arc<dyn IndexReader>,
    }

    #[lance_derive::async_trait]
    impl IndexReader for NoBinaryProbeReader {
        async fn read_record_batch(&self, n: u64, batch_size: u64) -> Result<RecordBatch> {
            self.inner.read_record_batch(n, batch_size).await
        }
        async fn read_global_buffer(&self, index: u32) -> Result<bytes::Bytes> {
            self.inner.read_global_buffer(index).await
        }
        async fn read_range(
            &self,
            range: Range<usize>,
            projection: Option<&[&str]>,
        ) -> Result<RecordBatch> {
            self.inner.read_range(range, projection).await
        }
        async fn num_batches(&self, batch_size: u64) -> u32 {
            self.inner.num_batches(batch_size).await
        }
        fn num_rows(&self) -> usize {
            self.inner.num_rows()
        }
        fn schema(&self) -> &lance_core::datatypes::Schema {
            self.inner.schema()
        }
        async fn try_prepare_binary_value(
            &self,
            _column: &str,
            _row_index: u64,
        ) -> Result<Option<Arc<dyn IndexBinaryReader>>> {
            Ok(None)
        }
    }

    #[derive(Debug, Default)]
    struct WriterObserver {
        batches_written: AtomicUsize,
        total_rows_written: AtomicUsize,
        max_batch_rows: AtomicUsize,
        peak_batch_memory_bytes: AtomicUsize,
        emitted_batches: AtomicUsize,
        live_batches: AtomicUsize,
        peak_live_batches: AtomicUsize,
        live_bytes: AtomicUsize,
        peak_live_bytes: AtomicUsize,
        track_live: bool,
        finish_called: AtomicUsize,
        fail_write_at_batch: Option<usize>,
        fail_on_finish: bool,
        stall_first_batch: Option<(Arc<tokio::sync::Notify>, Arc<tokio::sync::Notify>)>,
    }

    struct ObservableWriter {
        inner: Box<dyn crate::scalar::IndexWriter>,
        observer: Arc<WriterObserver>,
    }

    #[lance_derive::async_trait]
    impl crate::scalar::IndexWriter for ObservableWriter {
        async fn write_record_batch(&mut self, batch: RecordBatch) -> Result<u64> {
            let idx = self.observer.batches_written.fetch_add(1, Ordering::SeqCst);
            let batch_bytes = batch.get_array_memory_size();
            self.observer
                .total_rows_written
                .fetch_add(batch.num_rows(), Ordering::SeqCst);
            self.observer
                .max_batch_rows
                .fetch_max(batch.num_rows(), Ordering::SeqCst);
            self.observer
                .peak_batch_memory_bytes
                .fetch_max(batch_bytes, Ordering::SeqCst);
            if idx == 0
                && let Some((entered, release)) = &self.observer.stall_first_batch
            {
                entered.notify_one();
                release.notified().await;
            }
            if self.observer.fail_write_at_batch == Some(idx) {
                return Err(Error::io(format!(
                    "injected primary write_record_batch failure at batch {idx}"
                )));
            }
            let res = self.inner.write_record_batch(batch).await;
            if self.observer.track_live {
                self.observer.live_batches.fetch_sub(1, Ordering::SeqCst);
                self.observer
                    .live_bytes
                    .fetch_sub(batch_bytes, Ordering::SeqCst);
            }
            res
        }

        async fn finish(&mut self) -> Result<IndexFile> {
            self.observer.finish_called.fetch_add(1, Ordering::SeqCst);
            if self.observer.fail_on_finish {
                return Err(Error::io("injected primary finish failure".to_owned()));
            }
            self.inner.finish().await
        }

        async fn finish_with_metadata(
            &mut self,
            metadata: std::collections::HashMap<String, String>,
        ) -> Result<IndexFile> {
            self.observer.finish_called.fetch_add(1, Ordering::SeqCst);
            if self.observer.fail_on_finish {
                return Err(Error::io("injected primary finish failure".to_owned()));
            }
            self.inner.finish_with_metadata(metadata).await
        }
    }

    #[derive(Debug)]
    struct ObservableWriterStore {
        inner: Arc<dyn IndexStore>,
        observer: Arc<WriterObserver>,
    }

    impl lance_core::deepsize::DeepSizeOf for ObservableWriterStore {
        fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
            self.inner.deep_size_of_children(context)
        }
    }

    #[lance_derive::async_trait]
    impl IndexStore for ObservableWriterStore {
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
        fn clone_arc(&self) -> Arc<dyn IndexStore> {
            Arc::new(Self {
                inner: self.inner.clone(),
                observer: self.observer.clone(),
            })
        }
        fn io_parallelism(&self) -> usize {
            self.inner.io_parallelism()
        }
        fn with_io_priority(&self, io_priority: u64) -> Arc<dyn IndexStore> {
            Arc::new(Self {
                inner: self.inner.with_io_priority(io_priority),
                observer: self.observer.clone(),
            })
        }
        fn with_io_buffer_size(&self, bytes: u64) -> Arc<dyn IndexStore> {
            Arc::new(Self {
                inner: self.inner.with_io_buffer_size(bytes),
                observer: self.observer.clone(),
            })
        }
        async fn new_index_file(
            &self,
            name: &str,
            schema: SchemaRef,
        ) -> Result<Box<dyn crate::scalar::IndexWriter>> {
            let inner = self.inner.new_index_file(name, schema).await?;
            Ok(Box::new(ObservableWriter {
                inner,
                observer: self.observer.clone(),
            }))
        }
        async fn open_index_file(&self, name: &str) -> Result<Arc<dyn IndexReader>> {
            self.inner.open_index_file(name).await
        }
        async fn copy_index_file(
            &self,
            name: &str,
            dest_store: &dyn IndexStore,
        ) -> Result<IndexFile> {
            self.inner.copy_index_file(name, dest_store).await
        }
        async fn copy_index_file_to(
            &self,
            name: &str,
            new_name: &str,
            dest_store: &dyn IndexStore,
        ) -> Result<IndexFile> {
            self.inner
                .copy_index_file_to(name, new_name, dest_store)
                .await
        }
        async fn rename_index_file(&self, name: &str, new_name: &str) -> Result<IndexFile> {
            self.inner.rename_index_file(name, new_name).await
        }
        async fn delete_index_file(&self, name: &str) -> Result<()> {
            self.inner.delete_index_file(name).await
        }
        async fn list_files_with_sizes(&self) -> Result<Vec<IndexFile>> {
            self.inner.list_files_with_sizes().await
        }
    }

    #[test]
    fn test_adaptive_removed_cursor_matches_linear_search() {
        let mut removed = (10..=18).chain(1_000..=4_000).collect::<Vec<u32>>();
        removed.extend([8_000, 8_002, 8_004]);
        for values in [&[][..], removed.as_slice()] {
            for cursor in 0..=values.len() {
                for doc_id in [0, 11, 18, 19, 1_000, 3_000, 4_000, 4_001, 8_001, u32::MAX] {
                    let expected = cursor
                        + values[cursor..]
                            .iter()
                            .take_while(|&&id| id < doc_id)
                            .count();
                    assert_eq!(advance_removed_cursor(values, cursor, doc_id), expected);
                }
            }
        }
    }

    #[rstest::rstest]
    #[case::dense(false, false)]
    #[case::wide_gaps_normal(true, false)]
    #[case::wide_gaps_oversized(true, true)]
    #[tokio::test]
    async fn test_posting_remap_block_boundaries_v2_and_v3(
        #[case] wide_gaps: bool,
        #[case] oversized: bool,
    ) {
        for (format_version, block_size) in [
            (InvertedListFormatVersion::V2, 128usize),
            (InvertedListFormatVersion::V3, 256usize),
        ] {
            let doc_stride = if wide_gaps { 32 } else { 1 };
            let num_docs = (block_size * 3 + 37) * doc_stride;
            let orig_docs = make_doc_set(num_docs);

            let (_src_store, posting_reader) = build_single_partition_posting_store(
                &orig_docs,
                build_boundary_postings(format_version, block_size, doc_stride),
                format_version,
                block_size,
                true,
            )
            .await;

            let delete_cases: Vec<Vec<u32>> = if wide_gaps {
                let before_boundary = ((block_size - 2) * doc_stride) as u32;
                let boundary = ((block_size - 1) * doc_stride) as u32;
                // Eight skipped removals before posting 32 and nine before 64.
                // The next long gap hits posting 96 exactly. Another hits the
                // final posting of the block, leaving a different-frequency
                // successor in the next block after the removals are exhausted.
                vec![
                    (1..=8)
                        .chain(33..=41)
                        .chain(65..=96)
                        .chain(before_boundary + 1..=boundary)
                        .collect(),
                ]
            } else {
                vec![
                    vec![0],
                    vec![(block_size - 1) as u32],
                    vec![block_size as u32],
                    vec![
                        0,
                        5,
                        (block_size - 1) as u32,
                        block_size as u32,
                        (block_size * 2) as u32,
                    ],
                    (0..num_docs as u32).step_by(3).collect(),
                ]
            };

            for removed in delete_cases {
                let mut remapped_docs = orig_docs.clone();
                let mut map = std::collections::HashMap::new();
                for &d in &removed {
                    map.insert(orig_docs.row_ids()[d as usize], None);
                }
                let actual_removed = remapped_docs.remap(&RowAddrRemap::direct(map));
                assert_eq!(actual_removed, removed);

                let dst_store = make_mem_store();

                let config = StreamRemapConfig {
                    format_version,
                    posting_batch_bytes: if oversized { 2 } else { 8 * 1024 * 1024 },
                    posting_batch_rows: 1024,
                    write_queue_size: 2,
                    target_chunk_bytes: 16 * 1024 * 1024,
                    max_chunk_tokens: 1024,
                    oversized_gate: Arc::new(Mutex::new(())),
                    oversized_headroom_bytes: 0,
                    own_pipeline_bytes: 0,
                    available_budget_bytes: 512 << 20,
                    exclusive_mode: true,
                    strict_memory_limit: false,
                    on_oversized_entered: None,
                    on_batch_emitted: None,
                };
                let outcome = stream_remap_posting_file(
                    &posting_reader,
                    dst_store.as_ref(),
                    &posting_file_path(0),
                    Arc::new(remapped_docs.clone()),
                    num_docs as u32,
                    Arc::new(removed.clone()),
                    config,
                )
                .await
                .unwrap();
                let StreamRemapOutcome::Completed(stats) = outcome else {
                    panic!("expected Completed");
                };

                if oversized {
                    assert_eq!(
                        stats.oversized_tokens, 6,
                        "every token must take the singleton path"
                    );
                } else {
                    assert_eq!(stats.oversized_tokens, 0);
                }
                // Build reference via PostingListBuilder::remap and compare exact
                // decoded (doc_id, freq, positions), max_score, and lengths.
                let out_reader = dst_store
                    .open_index_file(&posting_file_path(0))
                    .await
                    .unwrap();
                let out_batch = out_reader
                    .read_range(0..out_reader.num_rows(), None)
                    .await
                    .unwrap();
                let out_postings = out_batch[POSTING_COL].as_list::<i32>();
                let out_lengths = out_batch[LENGTH_COL].as_primitive::<UInt32Type>();
                let out_max_scores =
                    out_batch[MAX_SCORE_COL].as_primitive::<arrow_array::types::Float32Type>();
                let out_pos_bytes = out_batch[COMPRESSED_POSITION_COL].as_binary::<i64>();
                let out_pos_offsets = out_batch[POSITION_BLOCK_OFFSET_COL].as_list::<i32>();

                let mut out_row = 0usize;
                for (tok_id, mut ref_pb) in
                    build_boundary_postings(format_version, block_size, doc_stride)
                        .into_iter()
                        .enumerate()
                {
                    ref_pb.remap(&removed);
                    if ref_pb.is_empty() {
                        assert!(stats.removed_token_ids.contains(&(tok_id as u32)));
                        continue;
                    }
                    assert!(!stats.removed_token_ids.contains(&(tok_id as u32)));
                    let ref_schema = inverted_list_schema_for_version_with_block_size(
                        true,
                        format_version,
                        block_size,
                    );
                    let ref_batch = ref_pb
                        .to_batch_with_docs(&remapped_docs, ref_schema)
                        .unwrap();

                    let expected_len = ref_batch[LENGTH_COL].as_primitive::<UInt32Type>().value(0);
                    let got_len = out_lengths.value(out_row);
                    assert_eq!(got_len, expected_len, "length mismatch for tok {tok_id}");

                    let expected_score = ref_batch[MAX_SCORE_COL]
                        .as_primitive::<arrow_array::types::Float32Type>()
                        .value(0);
                    let got_score = out_max_scores.value(out_row);
                    assert!(
                        (got_score - expected_score).abs() < 1e-6,
                        "max_score mismatch for tok {tok_id}: got {got_score} vs expected {expected_score}"
                    );

                    let got_blocks_val = out_postings.value(out_row);
                    let got_blocks = got_blocks_val.as_binary::<i64>();
                    let (got_docs, got_freqs) =
                        decompress_posting_list_with_tail_codec_and_block_size(
                            got_len,
                            got_blocks,
                            format_version.posting_tail_codec(),
                            block_size,
                        )
                        .unwrap();
                    let ref_blocks_val = ref_batch[POSTING_COL].as_list::<i32>().value(0);
                    let ref_blocks = ref_blocks_val.as_binary::<i64>();
                    let (ref_docs, ref_freqs) =
                        decompress_posting_list_with_tail_codec_and_block_size(
                            expected_len,
                            ref_blocks,
                            format_version.posting_tail_codec(),
                            block_size,
                        )
                        .unwrap();
                    assert_eq!(got_docs, ref_docs, "doc_ids mismatch for tok {tok_id}");
                    assert_eq!(got_freqs, ref_freqs, "freqs mismatch for tok {tok_id}");

                    // Decode every block's positions and compare against reference.
                    let codec = format_version.position_codec().unwrap();
                    let got_pbytes = out_pos_bytes.value(out_row);
                    let got_poffs_arr = out_pos_offsets.value(out_row);
                    let got_poffs = got_poffs_arr.as_primitive::<UInt32Type>().values();
                    let ref_pbytes = ref_batch[COMPRESSED_POSITION_COL]
                        .as_binary::<i64>()
                        .value(0);
                    let ref_poffs_arr = ref_batch[POSITION_BLOCK_OFFSET_COL]
                        .as_list::<i32>()
                        .value(0);
                    let ref_poffs = ref_poffs_arr.as_primitive::<UInt32Type>().values();
                    assert_eq!(got_poffs.len(), ref_poffs.len());

                    let mut got_all_pos = Vec::new();
                    let mut ref_all_pos = Vec::new();
                    for b in 0..got_poffs.len() {
                        let b_start = b * block_size;
                        let b_end = (b_start + block_size).min(got_freqs.len());
                        let g_lo = got_poffs[b] as usize;
                        let g_hi = got_poffs
                            .get(b + 1)
                            .map_or(got_pbytes.len(), |&x| x as usize);
                        decode_position_stream_block(
                            &got_pbytes[g_lo..g_hi],
                            &got_freqs[b_start..b_end],
                            codec,
                            &mut got_all_pos,
                        )
                        .unwrap();

                        let r_lo = ref_poffs[b] as usize;
                        let r_hi = ref_poffs
                            .get(b + 1)
                            .map_or(ref_pbytes.len(), |&x| x as usize);
                        decode_position_stream_block(
                            &ref_pbytes[r_lo..r_hi],
                            &ref_freqs[b_start..b_end],
                            codec,
                            &mut ref_all_pos,
                        )
                        .unwrap();
                    }
                    assert_eq!(
                        got_all_pos, ref_all_pos,
                        "positions mismatch for tok {tok_id}"
                    );
                    out_row += 1;
                }
                assert_eq!(out_row, out_reader.num_rows());
            }
        }
    }

    #[tokio::test]
    async fn test_posting_remap_corrupt_out_of_range_doc_id_returns_index_error() {
        let orig_docs = make_doc_set(20);
        let mut pb = PostingListBuilder::new_with_posting_tail_codec_and_block_size(
            false,
            InvertedListFormatVersion::V2.posting_tail_codec(),
            128,
        );
        pb.add(15, PositionRecorder::Count(1));
        let (_store, posting_reader) = build_single_partition_posting_store(
            &orig_docs,
            vec![pb],
            InvertedListFormatVersion::V2,
            128,
            false,
        )
        .await;

        let dst_store = make_mem_store();
        // Claim orig_num_docs = 10 while posting contains doc_id = 15.
        let config = StreamRemapConfig {
            format_version: InvertedListFormatVersion::V2,
            posting_batch_bytes: 1024 * 1024,
            posting_batch_rows: 128,
            write_queue_size: 1,
            target_chunk_bytes: 1024 * 1024,
            max_chunk_tokens: 128,
            oversized_gate: Arc::new(Mutex::new(())),
            oversized_headroom_bytes: 0,
            own_pipeline_bytes: 0,
            available_budget_bytes: 64 << 20,
            exclusive_mode: true,
            strict_memory_limit: false,
            on_oversized_entered: None,
            on_batch_emitted: None,
        };
        let err = stream_remap_posting_file(
            &posting_reader,
            dst_store.as_ref(),
            &posting_file_path(0),
            Arc::new(make_doc_set(10)),
            10,
            Arc::new(Vec::new()),
            config,
        )
        .await
        .err()
        .expect("out-of-range doc_id must return Error::Index");
        assert!(matches!(err, Error::Index { .. }), "got {err:?}");
    }

    #[tokio::test]
    async fn test_r5_1_non_positional_and_packed_long_position_route_through_oversized_gate() {
        // Part A: Non-positional high-DF term > posting_batch_bytes / 2 routes
        // through oversized_gate (never bypassed by empty-builder exception).
        let num_docs = 4096usize;
        let docs = make_doc_set(num_docs);
        let mut pb = PostingListBuilder::new_with_posting_tail_codec_and_block_size(
            false,
            InvertedListFormatVersion::V2.posting_tail_codec(),
            128,
        );
        for d in 0..num_docs as u32 {
            pb.add(d, PositionRecorder::Count((d % 5) + 1));
        }
        let (_store, posting_reader) = build_single_partition_posting_store(
            &docs,
            vec![pb],
            InvertedListFormatVersion::V2,
            128,
            false,
        )
        .await;
        let dst_store = make_mem_store();
        let entered = Arc::new(AtomicUsize::new(0));
        let entered_hook = entered.clone();
        // Set posting_batch_bytes = 8 KiB while target_chunk_bytes = 128 MiB;
        // the 4096-doc non-positional term exceeds 4 KiB (posting_batch_bytes / 2).
        let config = StreamRemapConfig {
            format_version: InvertedListFormatVersion::V2,
            posting_batch_bytes: 8 * 1024,
            posting_batch_rows: 128,
            write_queue_size: 1,
            target_chunk_bytes: 128 * 1024 * 1024,
            max_chunk_tokens: 1024,
            oversized_gate: Arc::new(Mutex::new(())),
            oversized_headroom_bytes: 0,
            own_pipeline_bytes: 0,
            available_budget_bytes: 64 << 20,
            exclusive_mode: true,
            strict_memory_limit: false,
            on_oversized_entered: Some(Arc::new(move |_| {
                let c = entered_hook.clone();
                Box::pin(async move {
                    c.fetch_add(1, Ordering::SeqCst);
                })
            })),
            on_batch_emitted: None,
        };
        let StreamRemapOutcome::Completed(stats) = stream_remap_posting_file(
            &posting_reader,
            dst_store.as_ref(),
            &posting_file_path(0),
            Arc::new(docs.clone()),
            num_docs as u32,
            Arc::new(Vec::new()),
            config,
        )
        .await
        .unwrap() else {
            panic!("expected Completed");
        };
        assert_eq!(stats.oversized_tokens, 1);
        assert_eq!(entered.load(Ordering::SeqCst), 1);

        // Part B: Low-DF positional-skew term (length=1, 20K strictly monotonic
        // positions with true 10-bit deltas) whose packed payload > half_batch
        // while < target_chunk_bytes / 4.
        let small_docs = make_doc_set(4);
        let mut pos_pb = PostingListBuilder::new_with_posting_tail_codec_and_block_size(
            true,
            InvertedListFormatVersion::V2.posting_tail_codec(),
            128,
        );
        let mut positions = Vec::with_capacity(20_000);
        let mut acc = 0u32;
        for i in 0..20_000u32 {
            acc += 513 + (i % 500); // strictly monotonic 10-bit deltas (513..1012)
            positions.push(acc);
        }
        pos_pb.add(0, PositionRecorder::Position(positions.into()));
        let (_pstore, pos_reader) = build_single_partition_posting_store(
            &small_docs,
            vec![pos_pb],
            InvertedListFormatVersion::V2,
            128,
            true,
        )
        .await;
        let pdst_store = make_mem_store();
        let p_entered = Arc::new(AtomicUsize::new(0));
        let p_hook = p_entered.clone();
        let pos_config = StreamRemapConfig {
            format_version: InvertedListFormatVersion::V2,
            posting_batch_bytes: 8 * 1024,
            posting_batch_rows: 128,
            write_queue_size: 1,
            target_chunk_bytes: 128 * 1024 * 1024,
            max_chunk_tokens: 1024,
            oversized_gate: Arc::new(Mutex::new(())),
            oversized_headroom_bytes: 0,
            own_pipeline_bytes: 0,
            available_budget_bytes: 64 << 20,
            exclusive_mode: true,
            strict_memory_limit: false,
            on_oversized_entered: Some(Arc::new(move |_| {
                let c = p_hook.clone();
                Box::pin(async move {
                    c.fetch_add(1, Ordering::SeqCst);
                })
            })),
            on_batch_emitted: None,
        };
        let StreamRemapOutcome::Completed(pstats) = stream_remap_posting_file(
            &pos_reader,
            pdst_store.as_ref(),
            &posting_file_path(0),
            Arc::new(small_docs),
            4,
            Arc::new(Vec::new()),
            pos_config,
        )
        .await
        .unwrap() else {
            panic!("expected Completed");
        };
        assert_eq!(pstats.oversized_tokens, 1);
        assert_eq!(p_entered.load(Ordering::SeqCst), 1);

        // Part C: Alternating 1-bit and 10-bit PackedDelta groups where
        // deleting a 64-position doc shifts all subsequent 128-delta groups so
        // compressed output expands past half_batch_bytes despite compressed
        // source < half_batch_bytes. Must route through oversized_gate.
        let exp_docs = make_doc_set(4);
        let mut exp_pb = PostingListBuilder::new_with_posting_tail_codec_and_block_size(
            true,
            InvertedListFormatVersion::V2.posting_tail_codec(),
            128,
        );
        // Doc 0 (64 x delta=1, to be deleted) + Doc 1 prefix (64 x delta=1) form
        // aligned 1-bit Group 0 (17 B), followed by 63 aligned groups alternating
        // 10-bit (delta=600, 161 B) and 1-bit (delta=1, 17 B):
        //   source = 32 * 17 + 32 * 161 = 5,696 B
        // Deleting Doc 0 shifts every group by 64 positions so all 63 full groups
        // contain 64 deltas of 600 and expand to 10-bit (~10,207 B, ~1.79x).
        let doc0_pos: Vec<u32> = (0..64u32).collect();
        exp_pb.add(0, PositionRecorder::Position(doc0_pos.into()));
        let mut doc1_pos = Vec::with_capacity(64 + 63 * 128);
        for i in 0..64u32 {
            doc1_pos.push(i);
        }
        let mut cur = 63u32;
        for g in 0..63u32 {
            let step = if g % 2 == 0 { 600 } else { 1 };
            for _ in 0..128 {
                cur += step;
                doc1_pos.push(cur);
            }
        }
        exp_pb.add(1, PositionRecorder::Position(doc1_pos.into()));
        // Add a second distinct surviving token so V2.2 encodes COMPRESSED_POSITION_COL
        // with non-constant MiniBlockLayout rather than ConstantLayout (single-row
        // pages trigger ConstantLayout and return None from try_prepare_binary_value).
        let mut exp_filler = PostingListBuilder::new_with_posting_tail_codec_and_block_size(
            true,
            InvertedListFormatVersion::V2.posting_tail_codec(),
            128,
        );
        exp_filler.add(1, PositionRecorder::Position(vec![7, 19, 31].into()));
        let (_estore, exp_reader) = build_single_partition_miniblock_posting_store(
            &exp_docs,
            vec![exp_pb, exp_filler],
            InvertedListFormatVersion::V2,
            128,
        )
        .await;
        let raw_exp = exp_reader.reader.get().await.unwrap();
        let src_probe = raw_exp
            .try_prepare_binary_value(COMPRESSED_POSITION_COL, 0)
            .await
            .unwrap()
            .expect(
                "V2.2 miniblock store must expose IndexBinaryReader for COMPRESSED_POSITION_COL",
            );
        let src_pos_len = src_probe.len() as usize;
        // Choose posting_batch_bytes so `src_pos_len < half_batch < dst_pos_len`.
        let half_batch = src_pos_len + src_pos_len / 4;
        let batch_bytes = half_batch * 2;
        assert!(src_pos_len < half_batch && src_pos_len * 2 > half_batch);

        let mut exp_remapped_docs = exp_docs.clone();
        let mut del_map = std::collections::HashMap::new();
        del_map.insert(exp_docs.row_ids()[0], None);
        let exp_removed = exp_remapped_docs.remap(&RowAddrRemap::direct(del_map));
        assert_eq!(exp_removed, vec![0]);

        let edst_store = make_mem_store();
        let e_entered = Arc::new(AtomicUsize::new(0));
        let e_hook = e_entered.clone();
        let exp_config = StreamRemapConfig {
            format_version: InvertedListFormatVersion::V2,
            posting_batch_bytes: batch_bytes,
            posting_batch_rows: 128,
            write_queue_size: 1,
            target_chunk_bytes: 128 * 1024 * 1024,
            max_chunk_tokens: 1024,
            oversized_gate: Arc::new(Mutex::new(())),
            oversized_headroom_bytes: 0,
            own_pipeline_bytes: 0,
            available_budget_bytes: 64 << 20,
            exclusive_mode: true,
            strict_memory_limit: false,
            on_oversized_entered: Some(Arc::new(move |_| {
                let c = e_hook.clone();
                Box::pin(async move {
                    c.fetch_add(1, Ordering::SeqCst);
                })
            })),
            on_batch_emitted: None,
        };
        let StreamRemapOutcome::Completed(estats) = stream_remap_posting_file(
            &exp_reader,
            edst_store.as_ref(),
            &posting_file_path(0),
            Arc::new(exp_remapped_docs),
            4,
            Arc::new(exp_removed),
            exp_config,
        )
        .await
        .unwrap() else {
            panic!("expected Completed");
        };
        let dst_reader = edst_store
            .open_index_file(&posting_file_path(0))
            .await
            .unwrap();
        let dst_batch = dst_reader
            .read_range(0..1, Some(&[COMPRESSED_POSITION_COL]))
            .await
            .unwrap();
        let dst_pos_len = dst_batch
            .column_by_name(COMPRESSED_POSITION_COL)
            .unwrap()
            .as_binary::<i64>()
            .value(0)
            .len();
        assert!(
            dst_pos_len > half_batch && dst_pos_len > src_pos_len,
            "deleting doc 0 must expand PackedDelta output past half_batch: src={src_pos_len}, half={half_batch}, dst={dst_pos_len}"
        );
        assert_eq!(
            estats.oversized_tokens, 1,
            "regrouping-expanded PackedDelta row must route through oversized_gate"
        );
        assert_eq!(e_entered.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn test_r5_3_oversized_workspace_budget_defers_and_rejects_safely() {
        let docs = make_doc_set(2048);
        let mut pb = PostingListBuilder::new_with_posting_tail_codec_and_block_size(
            false,
            InvertedListFormatVersion::V2.posting_tail_codec(),
            128,
        );
        for d in 0..2048u32 {
            pb.add(d, PositionRecorder::Count(3));
        }
        let (_store, posting_reader) = build_single_partition_posting_store(
            &docs,
            vec![pb],
            InvertedListFormatVersion::V2,
            128,
            false,
        )
        .await;

        // Case A: concurrent mode where singleton_workspace > headroom + own_pipeline
        // but <= available_budget_bytes -> NeedsExclusiveRetry and writer MUST NOT
        // call `finish()` (abort safety).
        let retry_obs = Arc::new(WriterObserver::default());
        let retry_store = ObservableWriterStore {
            inner: make_mem_store(),
            observer: retry_obs.clone(),
        };
        let concurrent_cfg = StreamRemapConfig {
            format_version: InvertedListFormatVersion::V2,
            posting_batch_bytes: 1024,
            posting_batch_rows: 16,
            write_queue_size: 1,
            target_chunk_bytes: 128 * 1024,
            max_chunk_tokens: 128,
            oversized_gate: Arc::new(Mutex::new(())),
            oversized_headroom_bytes: 512,
            own_pipeline_bytes: 512,
            available_budget_bytes: 64 << 20,
            exclusive_mode: false,
            strict_memory_limit: true,
            on_oversized_entered: None,
            on_batch_emitted: None,
        };
        let outcome = stream_remap_posting_file(
            &posting_reader,
            &retry_store,
            &posting_file_path(0),
            Arc::new(docs.clone()),
            2048,
            Arc::new(Vec::new()),
            concurrent_cfg,
        )
        .await
        .unwrap();
        assert!(matches!(outcome, StreamRemapOutcome::NeedsExclusiveRetry));
        assert_eq!(
            retry_obs.finish_called.load(Ordering::SeqCst),
            0,
            "NeedsExclusiveRetry must abort writer without calling finish()"
        );

        // Case B: exclusive mode with strict_memory_limit where singleton_workspace
        // exceeds available_budget_bytes -> safe Error::Backpressure before allocation.
        let dst_store2 = make_mem_store();
        let tight_cfg = StreamRemapConfig {
            format_version: InvertedListFormatVersion::V2,
            posting_batch_bytes: 1024,
            posting_batch_rows: 16,
            write_queue_size: 1,
            target_chunk_bytes: 128 * 1024,
            max_chunk_tokens: 128,
            oversized_gate: Arc::new(Mutex::new(())),
            oversized_headroom_bytes: 0,
            own_pipeline_bytes: 0,
            available_budget_bytes: 1024,
            exclusive_mode: true,
            strict_memory_limit: true,
            on_oversized_entered: None,
            on_batch_emitted: None,
        };
        let err = stream_remap_posting_file(
            &posting_reader,
            dst_store2.as_ref(),
            &posting_file_path(0),
            Arc::new(docs.clone()),
            2048,
            Arc::new(Vec::new()),
            tight_cfg,
        )
        .await
        .err()
        .expect("oversized singleton exceeding strict budget must return Error::Backpressure");
        assert!(matches!(err, Error::Backpressure { .. }), "got {err:?}");

        // Case C: irreducible partition where `available_budget < workspace <= headroom + own_pipeline`
        // under strict_memory_limit -> absolute strict limit checked FIRST, must still
        // return Error::Backpressure (never bypassed by `headroom + own_pipeline`).
        let dst_store3 = make_mem_store();
        let irreducible_cfg = StreamRemapConfig {
            format_version: InvertedListFormatVersion::V2,
            posting_batch_bytes: 1024,
            posting_batch_rows: 16,
            write_queue_size: 1,
            target_chunk_bytes: 128 * 1024,
            max_chunk_tokens: 128,
            oversized_gate: Arc::new(Mutex::new(())),
            oversized_headroom_bytes: 32 << 20,
            own_pipeline_bytes: 32 << 20,
            available_budget_bytes: 1024,
            exclusive_mode: false,
            strict_memory_limit: true,
            on_oversized_entered: None,
            on_batch_emitted: None,
        };
        let err3 = stream_remap_posting_file(
            &posting_reader,
            dst_store3.as_ref(),
            &posting_file_path(0),
            Arc::new(docs),
            2048,
            Arc::new(Vec::new()),
            irreducible_cfg,
        )
        .await
        .err()
        .expect("irreducible partition exceeding absolute strict budget must reject");
        assert!(matches!(err3, Error::Backpressure { .. }), "got {err3:?}");
    }

    #[tokio::test]
    async fn test_two_partitions_simultaneous_oversized_deadlock_freedom() {
        let make_pos_postings = || {
            let mut pb = PostingListBuilder::new_with_posting_tail_codec_and_block_size(
                true,
                InvertedListFormatVersion::V2.posting_tail_codec(),
                128,
            );
            for d in 0..512u32 {
                let base = d * 20;
                pb.add(
                    d,
                    PositionRecorder::Position(vec![base, base + 3, base + 9, base + 17].into()),
                );
            }
            // Second distinct surviving token ensures non-constant V2.2 MiniBlockLayout
            // so `reader1` exercises the real `Windowed` binary reader path.
            let mut filler = PostingListBuilder::new_with_posting_tail_codec_and_block_size(
                true,
                InvertedListFormatVersion::V2.posting_tail_codec(),
                128,
            );
            filler.add(1, PositionRecorder::Position(vec![5, 11, 29].into()));
            vec![pb, filler]
        };
        let docs = make_doc_set(512);
        // Partition 0 uses Windowed binary reader (`try_prepare_binary_value` -> Some);
        // Partition 1 uses `NoBinaryProbeReader` (`ArrowFallback` path).
        let (_s1, reader1) = build_single_partition_miniblock_posting_store(
            &docs,
            make_pos_postings(),
            InvertedListFormatVersion::V2,
            128,
        )
        .await;
        let (s2, _raw_reader2) = build_single_partition_miniblock_posting_store(
            &docs,
            make_pos_postings(),
            InvertedListFormatVersion::V2,
            128,
        )
        .await;
        let raw_file2 = s2.open_index_file(&posting_file_path(0)).await.unwrap();
        let fallback_reader2 = PostingListReader::try_new(
            Arc::new(NoBinaryProbeReader { inner: raw_file2 }),
            &LanceCache::no_cache(),
        )
        .await
        .unwrap();

        assert!(
            reader1
                .reader
                .get()
                .await
                .unwrap()
                .try_prepare_binary_value(COMPRESSED_POSITION_COL, 0)
                .await
                .unwrap()
                .is_some(),
            "reader1 must exercise Windowed binary reader path"
        );
        assert!(
            fallback_reader2
                .reader
                .get()
                .await
                .unwrap()
                .try_prepare_binary_value(COMPRESSED_POSITION_COL, 0)
                .await
                .unwrap()
                .is_none(),
            "fallback_reader2 must exercise ArrowFallback path"
        );

        let removed = vec![0u32, 10, 128, 300];
        let mut remapped_docs = docs.clone();
        let mut del_map = std::collections::HashMap::new();
        for &d in &removed {
            del_map.insert(docs.row_ids()[d as usize], None);
        }
        assert_eq!(remapped_docs.remap(&RowAddrRemap::direct(del_map)), removed);

        // Both partitions hold 400 / 800 static budget permits simultaneously and
        // serialize cleanly through oversized_gate with zero deadlock across BOTH
        // positional Windowed and ArrowFallback reader branches.
        let sem = Arc::new(tokio::sync::Semaphore::new(800));
        let gate = Arc::new(Mutex::new(()));
        let barrier = Arc::new(tokio::sync::Barrier::new(2));

        let run_one = |reader: PostingListReader, part: u64| {
            let sem = sem.clone();
            let gate = gate.clone();
            let barrier = barrier.clone();
            let docs = Arc::new(remapped_docs.clone());
            let removed = Arc::new(removed.clone());
            async move {
                let _permit = sem.acquire_many(400).await.unwrap();
                barrier.wait().await;
                let dst_store = make_mem_store();
                let cfg = StreamRemapConfig {
                    format_version: InvertedListFormatVersion::V2,
                    posting_batch_bytes: 2 * 1024,
                    posting_batch_rows: 16,
                    write_queue_size: 1,
                    target_chunk_bytes: 128 * 1024,
                    max_chunk_tokens: 128,
                    oversized_gate: gate,
                    oversized_headroom_bytes: 64 << 20,
                    own_pipeline_bytes: 1 << 20,
                    available_budget_bytes: 256 << 20,
                    exclusive_mode: false,
                    strict_memory_limit: true,
                    on_oversized_entered: None,
                    on_batch_emitted: None,
                };
                let outcome = stream_remap_posting_file(
                    &reader,
                    dst_store.as_ref(),
                    &posting_file_path(part),
                    docs,
                    512,
                    removed,
                    cfg,
                )
                .await
                .unwrap();
                assert!(
                    matches!(outcome, StreamRemapOutcome::Completed(s) if s.oversized_tokens == 1)
                );
                let out_reader = dst_store
                    .open_index_file(&posting_file_path(part))
                    .await
                    .unwrap();
                assert_eq!(out_reader.num_rows(), 2);
                let batch = out_reader.read_range(0..2, None).await.unwrap();
                assert_eq!(
                    batch[LENGTH_COL].as_primitive::<UInt32Type>().value(0),
                    512 - 4
                );
                assert_eq!(batch[LENGTH_COL].as_primitive::<UInt32Type>().value(1), 1);
            }
        };

        tokio::time::timeout(
            std::time::Duration::from_secs(10),
            futures::future::join(run_one(reader1, 0), run_one(fallback_reader2, 1)),
        )
        .await
        .expect("two concurrent positional partitions hitting oversized_gate must never deadlock");
    }

    #[tokio::test]
    async fn test_windowed_multi_chunk_copy_emits_one_offset_per_logical_block() {
        #[derive(Debug)]
        struct SliceReader(bytes::Bytes);

        #[lance_derive::async_trait]
        impl IndexBinaryReader for SliceReader {
            fn len(&self) -> u64 {
                self.0.len() as u64
            }

            async fn read_slices(&self, slices: &[Range<u64>]) -> Result<Vec<bytes::Bytes>> {
                Ok(slices
                    .iter()
                    .map(|r| self.0.slice(r.start as usize..r.end as usize))
                    .collect())
            }
        }

        // Build a 10 KiB payload split into 2 logical blocks (0..6000, 6000..10000),
        // read through a tiny 1024-byte WindowedBinaryReader (multiple slices per block!).
        let payload = bytes::Bytes::from(
            (0..10_000usize)
                .map(|i| (i % 251) as u8)
                .collect::<Vec<_>>(),
        );
        let reader: Arc<dyn IndexBinaryReader> = Arc::new(SliceReader(payload.clone()));
        let mut window = WindowedBinaryReader::new(reader, 1024);

        let mut bytes_builder = arrow::array::LargeBinaryBuilder::with_capacity(1, payload.len());
        let mut offsets_builder =
            arrow::array::ListBuilder::with_capacity(arrow::array::UInt32Builder::new(), 1);

        for range in [0u64..6000, 6000u64..10_000] {
            let start = bytes_builder.values_slice().len() as u32;
            offsets_builder.values().append_value(start);
            window
                .copy_range_to(range, &mut bytes_builder)
                .await
                .unwrap();
        }
        bytes_builder.append_value([]);
        offsets_builder.append(true);

        let out_bytes = bytes_builder.finish();
        let out_offsets = offsets_builder.finish();
        assert_eq!(out_bytes.value(0), payload.as_ref());
        let offs_arr = out_offsets.value(0);
        let offs = offs_arr.as_primitive::<UInt32Type>().values();
        // Exactly 1 offset per logical block (NOT 1 per 1024-byte windowed slice!).
        assert_eq!(offs.as_ref(), &[0u32, 6000u32]);
    }

    #[tokio::test]
    async fn test_r5_2_preflight_flush_stalled_writer_queue_bound_and_error_propagation() {
        let docs = make_doc_set(256);
        let mut postings = Vec::new();
        for _ in 0..32 {
            let mut pb = PostingListBuilder::new_with_posting_tail_codec_and_block_size(
                true,
                InvertedListFormatVersion::V2.posting_tail_codec(),
                128,
            );
            for d in 0..64u32 {
                pb.add(d, PositionRecorder::Position(vec![d, d + 2, d + 5].into()));
            }
            postings.push(pb);
        }
        let (_store, posting_reader) = build_single_partition_posting_store(
            &docs,
            postings,
            InvertedListFormatVersion::V2,
            128,
            true,
        )
        .await;
        let posting_reader = Arc::new(posting_reader);

        // Part A: Preflight flush splits 32 tokens into >= 6 bounded batches
        // AND stalling batch 0 backpressures the producer behind the bounded
        // channel (`write_queue_size = 1`), keeping simultaneously live
        // producer + queued + writer-held batches <= write_queue_size + 2 (3)
        // and aggregate live Arrow memory within the R5-2 envelope.
        let entered = Arc::new(tokio::sync::Notify::new());
        let release = Arc::new(tokio::sync::Notify::new());
        let obs = Arc::new(WriterObserver {
            track_live: true,
            stall_first_batch: Some((entered.clone(), release.clone())),
            ..Default::default()
        });
        let store = Arc::new(ObservableWriterStore {
            inner: make_mem_store(),
            observer: obs.clone(),
        });
        let reader_clone = posting_reader.clone();
        let docs_arc = Arc::new(docs.clone());
        let store_clone = store.clone();
        let obs_emit = obs.clone();
        let posting_batch_bytes = 4 * 1024;
        let posting_batch_rows = 32;
        let write_queue_size = 1;
        let handle = tokio::spawn(async move {
            let cfg = StreamRemapConfig {
                format_version: InvertedListFormatVersion::V2,
                posting_batch_bytes,
                posting_batch_rows,
                write_queue_size,
                target_chunk_bytes: 16 * 1024 * 1024,
                max_chunk_tokens: 1024,
                oversized_gate: Arc::new(Mutex::new(())),
                oversized_headroom_bytes: 0,
                own_pipeline_bytes: 0,
                available_budget_bytes: 64 << 20,
                exclusive_mode: true,
                strict_memory_limit: false,
                on_oversized_entered: None,
                on_batch_emitted: Some(Arc::new(move |batch_bytes| {
                    obs_emit.emitted_batches.fetch_add(1, Ordering::SeqCst);
                    let live_n = obs_emit.live_batches.fetch_add(1, Ordering::SeqCst) + 1;
                    obs_emit
                        .peak_live_batches
                        .fetch_max(live_n, Ordering::SeqCst);
                    let live_b =
                        obs_emit.live_bytes.fetch_add(batch_bytes, Ordering::SeqCst) + batch_bytes;
                    obs_emit.peak_live_bytes.fetch_max(live_b, Ordering::SeqCst);
                })),
            };
            stream_remap_posting_file(
                reader_clone.as_ref(),
                store_clone.as_ref(),
                &posting_file_path(0),
                docs_arc,
                256,
                Arc::new(Vec::new()),
                cfg,
            )
            .await
        });

        // Wait until writer stalls on batch 0; producer can fill at most
        // `write_queue_size` (1) queued batch + 1 blocked send = 3 live batches
        // (an unbounded queue would emit all >= 6 batches during this stall).
        entered.notified().await;
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        let max_live_batches = write_queue_size + 2;
        let max_expected_batch_bytes = (posting_batch_bytes + posting_batch_rows * 64) * 2;
        let max_aggregate_live_bytes = max_expected_batch_bytes * max_live_batches;
        assert_eq!(obs.batches_written.load(Ordering::SeqCst), 1);
        assert!(
            obs.emitted_batches.load(Ordering::SeqCst) <= max_live_batches,
            "stalled writer must bound emitted batches to <= write_queue_size + 2 ({max_live_batches}), got {}",
            obs.emitted_batches.load(Ordering::SeqCst)
        );
        assert!(
            obs.peak_live_batches.load(Ordering::SeqCst) <= max_live_batches,
            "simultaneously live batches exceeded bound: {}",
            obs.peak_live_batches.load(Ordering::SeqCst)
        );
        assert!(
            obs.peak_live_bytes.load(Ordering::SeqCst) <= max_aggregate_live_bytes,
            "simultaneous live bytes exceeded R5-2 envelope: {} > {max_aggregate_live_bytes}",
            obs.peak_live_bytes.load(Ordering::SeqCst)
        );
        assert!(
            !handle.is_finished(),
            "stalled writer must backpressure producer"
        );
        release.notify_one();

        let outcome = handle.await.unwrap().unwrap();
        assert!(matches!(outcome, StreamRemapOutcome::Completed(_)));
        assert_eq!(obs.total_rows_written.load(Ordering::SeqCst), 32);
        let total_batches = obs.batches_written.load(Ordering::SeqCst);
        assert!(
            total_batches >= 6,
            "preflight flush must split 32 tokens into >= 6 batches so <= {max_live_batches} during stall proves real backpressure, got {total_batches}"
        );
        assert_eq!(obs.live_batches.load(Ordering::SeqCst), 0);
        assert_eq!(obs.live_bytes.load(Ordering::SeqCst), 0);
        assert!(obs.max_batch_rows.load(Ordering::SeqCst) <= posting_batch_rows);
        assert!(
            obs.peak_live_batches.load(Ordering::SeqCst) <= max_live_batches,
            "aggregate live batches across full run exceeded {max_live_batches}: {}",
            obs.peak_live_batches.load(Ordering::SeqCst)
        );
        let peak_batch_bytes = obs.peak_batch_memory_bytes.load(Ordering::SeqCst);
        assert!(
            peak_batch_bytes > 0 && peak_batch_bytes <= max_expected_batch_bytes,
            "each emitted batch must stay within R5-2 retained-capacity envelope: peak={peak_batch_bytes}, bound={max_expected_batch_bytes}"
        );
        let peak_live_bytes = obs.peak_live_bytes.load(Ordering::SeqCst);
        assert!(
            peak_live_bytes >= peak_batch_bytes && peak_live_bytes <= max_aggregate_live_bytes,
            "aggregate live bytes across producer + queue + writer must stay within R5-2 envelope: peak={peak_live_bytes}, bound={max_aggregate_live_bytes}"
        );
        assert_eq!(obs.finish_called.load(Ordering::SeqCst), 1);

        // Part B: Writer error during `write_record_batch` surfaces as the
        // primary IO error (never masked by channel-closed internal error).
        let fail_write_obs = Arc::new(WriterObserver {
            fail_write_at_batch: Some(0),
            ..Default::default()
        });
        let fail_write_store = ObservableWriterStore {
            inner: make_mem_store(),
            observer: fail_write_obs.clone(),
        };
        let err = stream_remap_posting_file(
            &posting_reader,
            &fail_write_store,
            &posting_file_path(0),
            Arc::new(docs.clone()),
            256,
            Arc::new(Vec::new()),
            StreamRemapConfig {
                format_version: InvertedListFormatVersion::V2,
                posting_batch_bytes: 6 * 1024,
                posting_batch_rows: 1024,
                write_queue_size: 1,
                target_chunk_bytes: 16 * 1024 * 1024,
                max_chunk_tokens: 1024,
                oversized_gate: Arc::new(Mutex::new(())),
                oversized_headroom_bytes: 0,
                own_pipeline_bytes: 0,
                available_budget_bytes: 64 << 20,
                exclusive_mode: true,
                strict_memory_limit: false,
                on_oversized_entered: None,
                on_batch_emitted: None,
            },
        )
        .await
        .err()
        .expect("injected write_record_batch error must propagate");
        assert!(
            err.to_string()
                .contains("injected primary write_record_batch failure"),
            "expected primary writer error, got {err}"
        );
        assert_eq!(fail_write_obs.finish_called.load(Ordering::SeqCst), 0);

        // Part C: Writer error during `finish()` surfaces as the primary IO error.
        let fail_finish_obs = Arc::new(WriterObserver {
            fail_on_finish: true,
            ..Default::default()
        });
        let fail_finish_store = ObservableWriterStore {
            inner: make_mem_store(),
            observer: fail_finish_obs,
        };
        let err_finish = stream_remap_posting_file(
            &posting_reader,
            &fail_finish_store,
            &posting_file_path(0),
            Arc::new(docs),
            256,
            Arc::new(Vec::new()),
            StreamRemapConfig {
                format_version: InvertedListFormatVersion::V2,
                posting_batch_bytes: 64 * 1024,
                posting_batch_rows: 1024,
                write_queue_size: 1,
                target_chunk_bytes: 16 * 1024 * 1024,
                max_chunk_tokens: 1024,
                oversized_gate: Arc::new(Mutex::new(())),
                oversized_headroom_bytes: 0,
                own_pipeline_bytes: 0,
                available_budget_bytes: 64 << 20,
                exclusive_mode: true,
                strict_memory_limit: false,
                on_oversized_entered: None,
                on_batch_emitted: None,
            },
        )
        .await
        .err()
        .expect("injected finish error must propagate");
        assert!(
            err_finish
                .to_string()
                .contains("injected primary finish failure"),
            "expected primary finish error, got {err_finish}"
        );
    }

    #[tokio::test]
    async fn test_token_set_to_remapped_batch_lexical_and_bitrank() {
        // Assign token IDs intentionally out of lexical order (reverse order)
        // and test 0, 1, >64 (BitRank), and 100% removals on both Fst & Arrow.
        let store = make_mem_store();
        let mut dict = crate::scalar::inverted::index::TokenDictionary::default();
        for i in 0..200u32 {
            let key = format!("tok_{:03}", 199 - i);
            assert_eq!(dict.get_or_add(&key), i);
        }
        let batch = dict.to_batch(TokenSetFormat::Fst).unwrap();
        let mut writer = store
            .new_index_file("tokens.lance", batch.schema())
            .await
            .unwrap();
        writer.write_record_batch(batch).await.unwrap();
        writer.finish().await.unwrap();
        let reader = store.open_index_file("tokens.lance").await.unwrap();
        let token_set = TokenSet::load(reader, TokenSetFormat::Fst).await.unwrap();

        for removed in [
            vec![],
            vec![42],
            (0..200u32).step_by(2).collect::<Vec<_>>(), // 100 removed -> BitRank path
            (0..200u32).collect::<Vec<_>>(),            // 100% removed
        ] {
            let mut ref_set = token_set.clone();
            ref_set.remap(&removed);
            for format in [TokenSetFormat::Fst, TokenSetFormat::Arrow] {
                let got = token_set.to_remapped_batch(&removed, format).unwrap();
                let expected = ref_set.clone().to_batch(format).unwrap();
                assert_eq!(
                    got,
                    expected,
                    "mismatch for removed len={} format={format:?}",
                    removed.len()
                );
            }
        }
    }

    #[tokio::test]
    async fn test_doc_set_in_place_batch_translation_over_64k_rows() {
        #[derive(Debug)]
        struct ModBatchRemapper;

        #[lance_derive::async_trait]
        impl BatchRowIdRemapper for ModBatchRemapper {
            async fn remap_row_ids(&self, row_ids: &[u64]) -> Result<Vec<Option<u64>>> {
                Ok(row_ids
                    .iter()
                    .map(|&id| if id % 5 == 0 { None } else { Some(id + 1000) })
                    .collect())
            }
        }

        let n = 70_000usize;
        let mut docs = DocSet::default();
        for i in 0..n {
            docs.append_with_doc_index(i as u64, (i % 9 + 1) as u32, &[i as u32 % 3])
                .unwrap();
        }
        let translator = RowAddrTranslator::batch(Arc::new(ModBatchRemapper));
        let (removed, changed) = docs
            .remap_streaming_with_changed(translator.as_ref())
            .await
            .unwrap();
        assert!(changed);
        assert_eq!(removed.len(), n / 5);
        assert_eq!(docs.len(), n - n / 5);
        for (new_doc_id, &row_id) in docs.row_ids().iter().enumerate() {
            assert!(row_id >= 1000);
            assert_ne!((row_id - 1000) % 5, 0);
            assert_eq!(
                docs.num_tokens(new_doc_id as u32),
                (((row_id - 1000) as usize) % 9 + 1) as u32
            );
        }
    }

    #[test]
    fn test_doc_set_retain_in_place_bounds_capacity_and_matches_remap() {
        let n = 10_000usize;
        let mut docs_in_place = DocSet::with_coordinate_rank(1);
        let mut docs_ref = DocSet::with_coordinate_rank(1);
        let mut mapping = std::collections::HashMap::new();
        for i in 0..n {
            let row_id = (i as u64) * 3;
            let nt = (i % 13 + 1) as u32;
            let coord = (i % 7) as u32;
            docs_in_place
                .append_with_doc_index(row_id, nt, &[coord])
                .unwrap();
            docs_ref
                .append_with_doc_index(row_id, nt, &[coord])
                .unwrap();
            if i % 4 == 0 {
                mapping.insert(row_id, None);
            }
        }
        let removed_in_place = docs_in_place.retain_in_place(|row_id| (row_id / 3) % 4 != 0);
        let removed_ref = docs_ref.remap(&lance_core::utils::row_addr_remap::RowAddrRemap::direct(
            mapping,
        ));

        assert_eq!(removed_in_place, removed_ref);
        assert!(
            removed_in_place.capacity() <= n,
            "removed vec capacity {} exceeded original doc count {n}",
            removed_in_place.capacity()
        );
        assert_eq!(docs_in_place.len(), docs_ref.len());
        assert_eq!(
            docs_in_place.total_tokens_num(),
            docs_ref.total_tokens_num()
        );
        assert_eq!(docs_in_place.row_ids(), docs_ref.row_ids());
        for doc_id in 0..docs_in_place.len() as u32 {
            assert_eq!(
                docs_in_place.num_tokens(doc_id),
                docs_ref.num_tokens(doc_id)
            );
        }
    }

    #[tokio::test]
    async fn test_remap_oversized_token_singleton_compacts_position_buffer_capacity() {
        let block_size = BLOCK_SIZE;
        let num_docs = block_size * 5 + 17;
        let mut docs = DocSet::default();
        for i in 0..num_docs {
            docs.append(i as u64, 500);
        }
        let mut builder = PostingListBuilder::new(true);
        for doc_id in 0..num_docs as u32 {
            // ~120 positions/doc yields a large non-power-of-two compressed
            // position payload across 6 blocks where geometric Vec growth
            // without `shrink_to_fit()` retains >25% slack.
            let positions: Vec<u32> = (0..180u32)
                .map(|p| p * 1024 + ((p * 131 + doc_id * 17) % 1023))
                .collect();
            builder.add(doc_id, PositionRecorder::Position(positions.into()));
        }
        let format_version = InvertedListFormatVersion::V2;
        let schema =
            inverted_list_schema_for_version_with_block_size(true, format_version, block_size);
        let mut batch_builder =
            PostingListBatchBuilder::new(schema.clone(), true, format_version, 1);
        builder
            .append_to_batch_with_docs(&docs, &mut batch_builder, format_version)
            .unwrap();
        let src_batch = batch_builder.finish().unwrap();

        let posting_col = src_batch[POSTING_COL].as_list::<i32>();
        let posting_blocks = posting_col.value(0);
        let posting_blocks = posting_blocks.as_binary::<i64>();
        let pos_bytes_arr = src_batch[COMPRESSED_POSITION_COL].as_binary::<i64>();
        let pos_offsets_col = src_batch[POSITION_BLOCK_OFFSET_COL].as_list::<i32>();
        let pos_offsets_arr = pos_offsets_col.value(0);
        let pos_offsets = pos_offsets_arr
            .as_primitive::<arrow_array::types::UInt32Type>()
            .values();
        let src_pos_bytes = bytes::Bytes::copy_from_slice(pos_bytes_arr.value(0));

        // Delete doc 0 so `pre_size_pos_bytes == 0` exercises dynamic Vec growth
        // and verify post-compaction Arrow buffer slack is <= 25%.
        let removed = vec![0u32];
        let mut surviving_docs = docs.clone();
        let remapped_removed = surviving_docs.retain_in_place(|row_id| row_id != 0);
        assert_eq!(remapped_removed, removed);

        let (batch_opt, _aligned_reused, _num_blocks) = remap_oversized_token_singleton(
            schema,
            posting_blocks,
            num_docs,
            OversizedPosSource::InMemory(src_pos_bytes),
            Some(pos_offsets),
            format_version.position_codec(),
            format_version.position_codec(),
            format_version.posting_tail_codec(),
            block_size,
            &surviving_docs,
            num_docs as u32,
            &removed,
            0, // pre_size_pos_bytes = 0 (partial delete)
        )
        .await
        .unwrap();

        let out_batch = batch_opt.expect("surviving postings must emit a batch");
        let out_len = out_batch[LENGTH_COL]
            .as_primitive::<arrow_array::types::UInt32Type>()
            .value(0);
        assert_eq!(out_len as usize, num_docs - 1);

        let out_pos = out_batch[COMPRESSED_POSITION_COL].as_binary::<i64>();
        let payload_len = out_pos.value(0).len();
        let buffer_cap = out_pos.values().capacity();
        assert!(
            payload_len > 64 * 1024,
            "expected >64 KiB position payload, got {payload_len}"
        );
        assert!(
            buffer_cap <= payload_len.saturating_add(payload_len / 4),
            "singleton position buffer retained excessive slack: len={payload_len}, cap={buffer_cap}"
        );
    }

    #[tokio::test]
    async fn test_oversized_stage1_single_term_enforces_backpressure_and_serializes_before_read() {
        struct Stage1PostingReadObserver {
            inner: Arc<dyn IndexReader>,
            posting_reads: Arc<AtomicUsize>,
            active_posting_reads: Arc<AtomicUsize>,
            max_concurrent_posting_reads: Arc<AtomicUsize>,
            yield_on_posting_read: bool,
        }

        #[lance_derive::async_trait]
        impl IndexReader for Stage1PostingReadObserver {
            async fn read_record_batch(&self, n: u64, batch_size: u64) -> Result<RecordBatch> {
                self.inner.read_record_batch(n, batch_size).await
            }
            async fn read_global_buffer(&self, index: u32) -> Result<bytes::Bytes> {
                self.inner.read_global_buffer(index).await
            }
            async fn read_range(
                &self,
                range: Range<usize>,
                projection: Option<&[&str]>,
            ) -> Result<RecordBatch> {
                let reads_postings = projection.is_none_or(|cols| cols.contains(&POSTING_COL));
                if reads_postings {
                    self.posting_reads.fetch_add(1, Ordering::SeqCst);
                    let active = self.active_posting_reads.fetch_add(1, Ordering::SeqCst) + 1;
                    self.max_concurrent_posting_reads
                        .fetch_max(active, Ordering::SeqCst);
                    if self.yield_on_posting_read {
                        tokio::time::sleep(std::time::Duration::from_millis(25)).await;
                    }
                    let res = self.inner.read_range(range, projection).await;
                    self.active_posting_reads.fetch_sub(1, Ordering::SeqCst);
                    return res;
                }
                self.inner.read_range(range, projection).await
            }
            async fn num_batches(&self, batch_size: u64) -> u32 {
                self.inner.num_batches(batch_size).await
            }
            fn num_rows(&self) -> usize {
                self.inner.num_rows()
            }
            fn schema(&self) -> &lance_core::datatypes::Schema {
                self.inner.schema()
            }
        }

        let num_docs = 4_096usize;
        let docs = make_doc_set(num_docs);
        let mut pb = PostingListBuilder::new_with_posting_tail_codec_and_block_size(
            false,
            InvertedListFormatVersion::V2.posting_tail_codec(),
            128,
        );
        for d in 0..num_docs as u32 {
            pb.add(d, PositionRecorder::Count((d % 5) + 1));
        }
        let (src_store, _) = build_single_partition_posting_store(
            &docs,
            vec![pb],
            InvertedListFormatVersion::V2,
            128,
            false,
        )
        .await;
        let raw_reader = src_store
            .open_index_file(&posting_file_path(0))
            .await
            .unwrap();

        let make_observed_reader = |yield_on_posting_read: bool| {
            let inner = raw_reader.clone();
            async move {
                let posting_reads = Arc::new(AtomicUsize::new(0));
                let active = Arc::new(AtomicUsize::new(0));
                let max_concurrent = Arc::new(AtomicUsize::new(0));
                let wrapped: Arc<dyn IndexReader> = Arc::new(Stage1PostingReadObserver {
                    inner,
                    posting_reads: posting_reads.clone(),
                    active_posting_reads: active.clone(),
                    max_concurrent_posting_reads: max_concurrent.clone(),
                    yield_on_posting_read,
                });
                let reader = PostingListReader::try_new(wrapped, &LanceCache::no_cache())
                    .await
                    .unwrap();
                (reader, posting_reads, active, max_concurrent)
            }
        };

        let posting_path = posting_file_path(0);

        // Subcase A: single term est_stage1_bytes (~33.8 KiB) exceeds strict
        // 16 KiB available_budget_bytes -> must return Backpressure BEFORE any
        // Stage 1 POSTING_COL read (never allocating or looping on chunk-halving).
        let (reader_a, reads_a, _, _) = make_observed_reader(false).await;
        let dst_a = make_mem_store();
        let err_a = stream_remap_posting_file(
            &reader_a,
            dst_a.as_ref(),
            &posting_path,
            Arc::new(docs.clone()),
            num_docs as u32,
            Arc::new(Vec::new()),
            StreamRemapConfig {
                format_version: InvertedListFormatVersion::V2,
                posting_batch_bytes: 16 * 1024,
                posting_batch_rows: 128,
                write_queue_size: 1,
                target_chunk_bytes: 16 * 1024,
                max_chunk_tokens: 128,
                oversized_gate: Arc::new(Mutex::new(())),
                oversized_headroom_bytes: 0,
                own_pipeline_bytes: 0,
                available_budget_bytes: 16 * 1024,
                exclusive_mode: true,
                strict_memory_limit: true,
                on_oversized_entered: None,
                on_batch_emitted: None,
            },
        )
        .await
        .err()
        .expect("oversized Stage 1 single term must reject with Backpressure");
        assert!(matches!(err_a, Error::Backpressure { .. }), "got {err_a:?}");
        assert_eq!(
            reads_a.load(Ordering::SeqCst),
            0,
            "strict pre-Stage-1 check must reject before reading POSTING_COL"
        );

        // Subcase B: concurrent mode with insufficient oversized headroom for
        // Stage 1 overshoot -> must return NeedsExclusiveRetry BEFORE reading.
        let (reader_b, reads_b, _, _) = make_observed_reader(false).await;
        let dst_b = make_mem_store();
        let outcome_b = stream_remap_posting_file(
            &reader_b,
            dst_b.as_ref(),
            &posting_path,
            Arc::new(docs.clone()),
            num_docs as u32,
            Arc::new(Vec::new()),
            StreamRemapConfig {
                format_version: InvertedListFormatVersion::V2,
                posting_batch_bytes: 16 * 1024,
                posting_batch_rows: 128,
                write_queue_size: 1,
                target_chunk_bytes: 16 * 1024,
                max_chunk_tokens: 128,
                oversized_gate: Arc::new(Mutex::new(())),
                oversized_headroom_bytes: 512,
                own_pipeline_bytes: 512,
                available_budget_bytes: 64 << 20,
                exclusive_mode: false,
                strict_memory_limit: true,
                on_oversized_entered: None,
                on_batch_emitted: None,
            },
        )
        .await
        .unwrap();
        assert!(matches!(outcome_b, StreamRemapOutcome::NeedsExclusiveRetry));
        assert_eq!(
            reads_b.load(Ordering::SeqCst),
            0,
            "concurrent headroom check must defer before reading POSTING_COL"
        );

        // Subcase C: two concurrent partitions reading an oversized Stage 1
        // term must serialize behind `oversized_gate` BEFORE reading POSTING_COL.
        let shared_reads = Arc::new(AtomicUsize::new(0));
        let shared_active = Arc::new(AtomicUsize::new(0));
        let shared_max_concurrent = Arc::new(AtomicUsize::new(0));
        let shared_gate = Arc::new(Mutex::new(()));
        let make_shared_reader = || {
            let inner = raw_reader.clone();
            let posting_reads = shared_reads.clone();
            let active_posting_reads = shared_active.clone();
            let max_concurrent_posting_reads = shared_max_concurrent.clone();
            async move {
                let wrapped: Arc<dyn IndexReader> = Arc::new(Stage1PostingReadObserver {
                    inner,
                    posting_reads,
                    active_posting_reads,
                    max_concurrent_posting_reads,
                    yield_on_posting_read: true,
                });
                PostingListReader::try_new(wrapped, &LanceCache::no_cache())
                    .await
                    .unwrap()
            }
        };
        let (r1, r2) = tokio::join!(make_shared_reader(), make_shared_reader());
        let dst_c1 = make_mem_store();
        let dst_c2 = make_mem_store();
        let cfg_c = || StreamRemapConfig {
            format_version: InvertedListFormatVersion::V2,
            posting_batch_bytes: 64 * 1024,
            posting_batch_rows: 128,
            write_queue_size: 1,
            target_chunk_bytes: 16 * 1024,
            max_chunk_tokens: 128,
            oversized_gate: shared_gate.clone(),
            oversized_headroom_bytes: 128 * 1024,
            own_pipeline_bytes: 128 * 1024,
            available_budget_bytes: 64 << 20,
            exclusive_mode: false,
            strict_memory_limit: true,
            on_oversized_entered: None,
            on_batch_emitted: None,
        };
        let docs_arc = Arc::new(docs);
        let removed_arc = Arc::new(Vec::new());
        let (res1, res2) = tokio::join!(
            stream_remap_posting_file(
                &r1,
                dst_c1.as_ref(),
                &posting_path,
                docs_arc.clone(),
                num_docs as u32,
                removed_arc.clone(),
                cfg_c(),
            ),
            stream_remap_posting_file(
                &r2,
                dst_c2.as_ref(),
                &posting_path,
                docs_arc,
                num_docs as u32,
                removed_arc,
                cfg_c(),
            ),
        );
        assert!(matches!(res1.unwrap(), StreamRemapOutcome::Completed(_)));
        assert!(matches!(res2.unwrap(), StreamRemapOutcome::Completed(_)));
        assert_eq!(shared_reads.load(Ordering::SeqCst), 2);
        assert_eq!(
            shared_max_concurrent.load(Ordering::SeqCst),
            1,
            "oversized Stage 1 reads must be serialized behind oversized_gate"
        );
    }

    #[derive(Debug)]
    struct TestSliceBinaryReader(bytes::Bytes);

    #[lance_derive::async_trait]
    impl IndexBinaryReader for TestSliceBinaryReader {
        fn len(&self) -> u64 {
            self.0.len() as u64
        }

        async fn read_slices(&self, slices: &[Range<u64>]) -> Result<Vec<bytes::Bytes>> {
            Ok(slices
                .iter()
                .map(|r| self.0.slice(r.start as usize..r.end as usize))
                .collect())
        }
    }

    #[tokio::test]
    async fn test_position_delta_core_slice_and_windowed_parity_across_1024b_boundary() {
        // Subcase A (PackedDelta): keep 1 delta, skip 1,023 deltas across a
        // 1,024-byte window boundary (8 x 8-bit packed groups = 1,032 bytes,
        // forcing `CursorStep::SkipBytes(129)` on group 7 at offset 903..1032),
        // then resume copying across a refill + tail varints to exact EOF.
        let mut deltas = Vec::with_capacity(1200);
        for i in 0..1024u32 {
            deltas.push(128 + (i % 128));
        }
        for i in 0..128u32 {
            deltas.push(512 + (i % 512));
        }
        for i in 0..48u32 {
            deltas.push(16_384 + i * 37);
        }
        let mut enc = PositionBlockBuilder::new(PositionStreamCodec::PackedDelta);
        enc.append_deltas(&deltas).unwrap();
        let packed_bytes = enc.finish();
        assert!(
            packed_bytes.len() > 1032,
            "expected packed block > 1032 bytes, got {}",
            packed_bytes.len()
        );

        let ops = [
            (true, 1usize),     // keep 1 delta (loads group 0)
            (false, 1023usize), // skip 1,023 deltas (skips group 7 across byte 1,024 -> 1,032)
            (true, 0usize),     // 0-length copy no-op
            (false, 0usize),    // 0-length skip no-op
            (true, 128usize),   // copy group 8 after refill at byte 1,032
            (false, 17usize),   // skip 17 tail varints
            (true, 31usize),    // copy final 31 tail varints to exact EOF
        ];

        let mut expected_deltas = Vec::new();
        let mut off = 0usize;
        for &(is_copy, count) in &ops {
            if is_copy {
                expected_deltas.extend_from_slice(&deltas[off..off + count]);
            }
            off += count;
        }
        assert_eq!(off, deltas.len());

        // Sync slice path (`COMPLETE = true`).
        let mut slice_cursor = SlicePositionDeltaCursor::new(
            &packed_bytes,
            deltas.len(),
            PositionStreamCodec::PackedDelta,
        )
        .unwrap();
        let mut slice_out = PositionBlockBuilder::new(PositionStreamCodec::PackedDelta);
        for &(is_copy, count) in &ops {
            if is_copy {
                slice_cursor.copy_to(count, &mut slice_out).unwrap();
            } else {
                slice_cursor.skip(count).unwrap();
            }
        }
        slice_cursor.finish().unwrap();
        let slice_encoded = slice_out.finish();

        // Windowed path (`COMPLETE = false`, forced 1,024-byte window).
        let reader: Arc<dyn IndexBinaryReader> = Arc::new(TestSliceBinaryReader(
            bytes::Bytes::from(packed_bytes.clone()),
        ));
        let mut window = WindowedBinaryReader::new(reader, 1024);
        let block_end = packed_bytes.len() as u64;
        let mut win_core = PositionDeltaCore::new(
            packed_bytes.len(),
            deltas.len(),
            PositionStreamCodec::PackedDelta,
        )
        .unwrap();
        let mut win_out = PositionBlockBuilder::new(PositionStreamCodec::PackedDelta);
        for &(is_copy, count) in &ops {
            let mut rem = count;
            if is_copy {
                window
                    .drive_step(block_end, |w| {
                        win_core.copy_available::<false>(w, &mut rem, &mut win_out)
                    })
                    .await
                    .unwrap();
            } else {
                window
                    .drive_step(block_end, |w| win_core.skip_available::<false>(w, &mut rem))
                    .await
                    .unwrap();
            }
            assert_eq!(rem, 0);
        }
        win_core
            .finish(block_end.saturating_sub(window.pos))
            .unwrap();
        let win_encoded = win_out.finish();
        assert_eq!(win_encoded, slice_encoded);

        // Decode and verify exact deltas against independent ground truth.
        let mut decoded_pos = Vec::new();
        decode_position_stream_block(
            &win_encoded,
            &[expected_deltas.len() as u32],
            PositionStreamCodec::PackedDelta,
            &mut decoded_pos,
        )
        .unwrap();
        let mut decoded_deltas = Vec::with_capacity(decoded_pos.len());
        let mut prev = 0u32;
        for (idx, &p) in decoded_pos.iter().enumerate() {
            decoded_deltas.push(if idx == 0 { p } else { p - prev });
            prev = p;
        }
        assert_eq!(decoded_deltas, expected_deltas);

        // Subcase B (VarintDocDelta across multiple 1,024-byte windows).
        let varint_deltas: Vec<u32> = (0..900u32)
            .map(|i| if i % 3 == 0 { 20_000 + i } else { 300 + i })
            .collect();
        let mut venc = PositionBlockBuilder::new(PositionStreamCodec::VarintDocDelta);
        venc.append_deltas(&varint_deltas).unwrap();
        let varint_bytes = venc.finish();
        assert!(varint_bytes.len() > 2048);

        let vops = [
            (true, 150usize),
            (false, 320usize),
            (true, 280usize),
            (false, 50usize),
            (true, 100usize),
        ];
        let mut v_slice = SlicePositionDeltaCursor::new(
            &varint_bytes,
            varint_deltas.len(),
            PositionStreamCodec::VarintDocDelta,
        )
        .unwrap();
        let mut v_slice_out = PositionBlockBuilder::new(PositionStreamCodec::VarintDocDelta);
        for &(is_copy, count) in &vops {
            if is_copy {
                v_slice.copy_to(count, &mut v_slice_out).unwrap();
            } else {
                v_slice.skip(count).unwrap();
            }
        }
        v_slice.finish().unwrap();

        let v_reader: Arc<dyn IndexBinaryReader> = Arc::new(TestSliceBinaryReader(
            bytes::Bytes::from(varint_bytes.clone()),
        ));
        let mut v_window = WindowedBinaryReader::new(v_reader, 1024);
        let v_end = varint_bytes.len() as u64;
        let mut v_core = PositionDeltaCore::new(
            varint_bytes.len(),
            varint_deltas.len(),
            PositionStreamCodec::VarintDocDelta,
        )
        .unwrap();
        let mut v_win_out = PositionBlockBuilder::new(PositionStreamCodec::VarintDocDelta);
        for &(is_copy, count) in &vops {
            let mut rem = count;
            if is_copy {
                v_window
                    .drive_step(v_end, |w| {
                        v_core.copy_available::<false>(w, &mut rem, &mut v_win_out)
                    })
                    .await
                    .unwrap();
            } else {
                v_window
                    .drive_step(v_end, |w| v_core.skip_available::<false>(w, &mut rem))
                    .await
                    .unwrap();
            }
        }
        v_core.finish(v_end.saturating_sub(v_window.pos)).unwrap();
        assert_eq!(v_win_out.finish(), v_slice_out.finish());

        // Subcase C: Corrupt / truncated / trailing-byte error parity.
        // 1) Invalid packed bit width (> 32).
        let mut bad_width = packed_bytes.clone();
        bad_width[0] = 33;
        let mut c_sync = SlicePositionDeltaCursor::new(
            &bad_width,
            deltas.len(),
            PositionStreamCodec::PackedDelta,
        )
        .unwrap();
        assert!(c_sync.skip(1).is_err());

        let bw_reader: Arc<dyn IndexBinaryReader> =
            Arc::new(TestSliceBinaryReader(bytes::Bytes::from(bad_width.clone())));
        let mut bw_win = WindowedBinaryReader::new(bw_reader, 1024);
        let mut bw_core = PositionDeltaCore::new(
            bad_width.len(),
            deltas.len(),
            PositionStreamCodec::PackedDelta,
        )
        .unwrap();
        let mut rem = 1usize;
        assert!(
            bw_win
                .drive_step(bad_width.len() as u64, |w| {
                    bw_core.skip_available::<false>(w, &mut rem)
                })
                .await
                .is_err()
        );

        // 2) Trailing byte after decoding full block.
        let mut trailing = packed_bytes.clone();
        trailing.push(0xAB);
        let mut t_sync = SlicePositionDeltaCursor::new(
            &trailing,
            deltas.len(),
            PositionStreamCodec::PackedDelta,
        )
        .unwrap();
        t_sync.skip(deltas.len()).unwrap();
        assert!(t_sync.finish().is_err());

        let tr_reader: Arc<dyn IndexBinaryReader> =
            Arc::new(TestSliceBinaryReader(bytes::Bytes::from(trailing.clone())));
        let mut tr_win = WindowedBinaryReader::new(tr_reader, 1024);
        let mut tr_core = PositionDeltaCore::new(
            trailing.len(),
            deltas.len(),
            PositionStreamCodec::PackedDelta,
        )
        .unwrap();
        let mut rem = deltas.len();
        tr_win
            .drive_step(trailing.len() as u64, |w| {
                tr_core.skip_available::<false>(w, &mut rem)
            })
            .await
            .unwrap();
        assert!(
            tr_core
                .finish((trailing.len() as u64).saturating_sub(tr_win.pos))
                .is_err()
        );
    }

    #[tokio::test]
    async fn test_remap_oversized_token_singleton_windowed_parity_with_batched_and_reference() {
        // Exercise production `remap_oversized_token_singleton` + `SingletonPosSink`
        // with a forced 1,024-byte `WindowedBinaryReader` across both V2 (block_size=128)
        // and V3 (block_size=256 + IMPACT_COL), plus codec conversion.
        fn make_positions_from_deltas(deltas: &[u32]) -> Vec<u32> {
            let mut out = Vec::with_capacity(deltas.len());
            let mut acc = 0u32;
            for &d in deltas {
                acc += d;
                out.push(acc);
            }
            out
        }

        struct DecodedParityBatch {
            len: u32,
            max_score: f32,
            doc_ids: Vec<u32>,
            freqs: Vec<u32>,
            pos_offs: Vec<u32>,
            positions: Vec<u32>,
            impacts: Option<Vec<Vec<u8>>>,
        }

        fn decode_batch_for_parity(
            batch: &RecordBatch,
            block_size: usize,
            tail_codec: PostingTailCodec,
            pos_codec: PositionStreamCodec,
        ) -> DecodedParityBatch {
            let len = batch[LENGTH_COL].as_primitive::<UInt32Type>().value(0);
            let max_score = batch[MAX_SCORE_COL]
                .as_primitive::<arrow_array::types::Float32Type>()
                .value(0);
            let blocks_val = batch[POSTING_COL].as_list::<i32>().value(0);
            let blocks = blocks_val.as_binary::<i64>();
            let (doc_ids, freqs) = decompress_posting_list_with_tail_codec_and_block_size(
                len, blocks, tail_codec, block_size,
            )
            .unwrap();
            let pos_bytes = batch[COMPRESSED_POSITION_COL].as_binary::<i64>().value(0);
            let pos_offs_val = batch[POSITION_BLOCK_OFFSET_COL].as_list::<i32>().value(0);
            let pos_offs = pos_offs_val.as_primitive::<UInt32Type>().values().to_vec();
            let expected_blocks = (len as usize).div_ceil(block_size);
            assert_eq!(
                pos_offs.len(),
                expected_blocks,
                "must emit exactly 1 offset per logical output block"
            );
            let mut positions = Vec::new();
            for b in 0..pos_offs.len() {
                let b_start = b * block_size;
                let b_end = (b_start + block_size).min(freqs.len());
                let lo = pos_offs[b] as usize;
                let hi = pos_offs.get(b + 1).map_or(pos_bytes.len(), |&x| x as usize);
                decode_position_stream_block(
                    &pos_bytes[lo..hi],
                    &freqs[b_start..b_end],
                    pos_codec,
                    &mut positions,
                )
                .unwrap();
            }
            let impacts = batch.column_by_name(IMPACT_COL).map(|col| {
                let list = col.as_list::<i32>().value(0);
                let bin = list.as_binary::<i64>();
                (0..bin.len()).map(|i| bin.value(i).to_vec()).collect()
            });
            DecodedParityBatch {
                len,
                max_score,
                doc_ids,
                freqs,
                pos_offs,
                positions,
                impacts,
            }
        }

        // Subcase A: V2 (block_size=128) and V3 (block_size=256 + impacts) with
        // Reviewer's exact adversarial case in block 0: keep 1 delta on doc 0,
        // delete 1,023 deltas across docs 1..=16 (8 x 8-bit packed groups ending
        // at byte 1,032 across the 1,024-byte window), then resume copying
        // surviving docs across output-block flushes + final remainder.
        for (format_version, block_size) in [
            (InvertedListFormatVersion::V2, 128usize),
            (InvertedListFormatVersion::V3, 256usize),
        ] {
            let num_docs = block_size * 3 + 29;
            let mut docs = DocSet::default();
            for i in 0..num_docs {
                docs.append(i as u64, 1500 + (i as u32 % 97));
            }
            let make_src_builder = || {
                let mut b = PostingListBuilder::new_with_posting_tail_codec_and_block_size(
                    true,
                    format_version.posting_tail_codec(),
                    block_size,
                );
                for doc_id in 0..num_docs as u32 {
                    let positions = if doc_id == 0 {
                        // 1 delta in 128..=255
                        vec![200u32]
                    } else if doc_id == 1 {
                        // Single deleted doc with 1,023 deltas in 128..=255 so
                        // groups 0..7 are 8 x 8-bit packed groups (1,032 bytes total),
                        // forcing `CursorStep::SkipBytes(129)` + `PendingDocState`
                        // resume inside `TokenRemapDriver::process_general_block_step`.
                        let deltas: Vec<u32> = (0..1023u32).map(|k| 128 + (k % 128)).collect();
                        make_positions_from_deltas(&deltas)
                    } else {
                        // Surviving docs in block 0, block 1 (aligned), block 2 (partial),
                        // and remainder block, with enough positions to cross multiple
                        // 1,024-byte windows.
                        let n = 12 + (doc_id % 7);
                        let deltas: Vec<u32> = (0..n)
                            .map(|k| 150 + ((doc_id * 13 + k * 29) % 400))
                            .collect();
                        make_positions_from_deltas(&deltas)
                    };
                    b.add(doc_id, PositionRecorder::Position(positions.into()));
                }
                b
            };

            let schema =
                inverted_list_schema_for_version_with_block_size(true, format_version, block_size);
            let mut src_batch_builder =
                PostingListBatchBuilder::new(schema.clone(), true, format_version, 1);
            make_src_builder()
                .append_to_batch_with_docs(&docs, &mut src_batch_builder, format_version)
                .unwrap();
            let src_batch = src_batch_builder.finish().unwrap();

            // Delete doc 1 (single 1,023-position doc triggering `SkipBytes` across
            // byte 1,024 in block 0) plus docs 5, 11 in block 0 and several docs in
            // block 2, leaving block 1 intact to exercise non-aligned cross-block
            // carry, output-block flush, and unconditional final remainder flush.
            let b2 = (block_size * 2) as u32;
            let removed = vec![1u32, 5, 11, b2 + 3, b2 + 19, b2 + 77];
            let mut surviving_docs = docs.clone();
            let actual_removed =
                surviving_docs.retain_in_place(|row_id| !removed.contains(&(row_id as u32)));
            assert_eq!(actual_removed, removed);

            // Reference output via PostingListBuilder::remap.
            let mut ref_builder = make_src_builder();
            ref_builder.remap(&removed);
            let ref_batch = ref_builder
                .to_batch_with_docs(&surviving_docs, schema.clone())
                .unwrap();

            let posting_blocks_val = src_batch[POSTING_COL].as_list::<i32>().value(0);
            let posting_blocks = posting_blocks_val.as_binary::<i64>();
            let pos_bytes = src_batch[COMPRESSED_POSITION_COL]
                .as_binary::<i64>()
                .value(0);
            let pos_offs_val = src_batch[POSITION_BLOCK_OFFSET_COL]
                .as_list::<i32>()
                .value(0);
            let pos_offs = pos_offs_val.as_primitive::<UInt32Type>().values();
            let pos_codec = format_version.position_codec().unwrap();
            assert!(
                pos_offs[1] as usize > 1032,
                "block 0 must exceed 1,032 bytes to cross the 1,024-byte window"
            );

            // Path 1: Production `remap_oversized_token_singleton` with forced 1,024-byte window.
            let reader: Arc<dyn IndexBinaryReader> = Arc::new(TestSliceBinaryReader(
                bytes::Bytes::copy_from_slice(pos_bytes),
            ));
            let (win_batch, win_reused, win_blocks) = remap_oversized_token_singleton(
                schema.clone(),
                posting_blocks,
                num_docs,
                OversizedPosSource::Windowed(reader, 1024),
                Some(pos_offs),
                Some(pos_codec),
                Some(pos_codec),
                format_version.posting_tail_codec(),
                block_size,
                &surviving_docs,
                num_docs as u32,
                &removed,
                0,
            )
            .await
            .unwrap();
            let win_batch = win_batch.unwrap();

            // Path 2: Production `remap_oversized_token_singleton` with `InMemory`.
            let (mem_batch, mem_reused, mem_blocks) = remap_oversized_token_singleton(
                schema.clone(),
                posting_blocks,
                num_docs,
                OversizedPosSource::InMemory(bytes::Bytes::copy_from_slice(pos_bytes)),
                Some(pos_offs),
                Some(pos_codec),
                Some(pos_codec),
                format_version.posting_tail_codec(),
                block_size,
                &surviving_docs,
                num_docs as u32,
                &removed,
                0,
            )
            .await
            .unwrap();
            let mem_batch = mem_batch.unwrap();

            // Path 3: Production `remap_token_into_builder` (batched sync).
            let mut batched_builder =
                PostingListBatchBuilder::new(schema.clone(), true, format_version, 1);
            let mut scratch = PostingRemapScratch::new(block_size);
            let (survived, batch_reused, batch_blocks) = remap_token_into_builder(
                posting_blocks,
                num_docs,
                Some(pos_bytes),
                Some(pos_offs),
                Some(pos_codec),
                Some(pos_codec),
                format_version.posting_tail_codec(),
                block_size,
                &surviving_docs,
                num_docs as u32,
                &removed,
                &mut batched_builder,
                &mut scratch,
            )
            .unwrap();
            assert!(survived);
            let batched_batch = batched_builder.finish().unwrap();

            assert_eq!(win_reused, mem_reused);
            assert_eq!(win_reused, batch_reused);
            assert_eq!(win_blocks, mem_blocks);
            assert_eq!(win_blocks, batch_blocks);

            let ref_dec = decode_batch_for_parity(
                &ref_batch,
                block_size,
                format_version.posting_tail_codec(),
                pos_codec,
            );
            for (label, batch) in [
                ("windowed_singleton", &win_batch),
                ("in_memory_singleton", &mem_batch),
                ("batched_sync", &batched_batch),
            ] {
                let got = decode_batch_for_parity(
                    batch,
                    block_size,
                    format_version.posting_tail_codec(),
                    pos_codec,
                );
                assert_eq!(
                    got.len, ref_dec.len,
                    "{label}: length mismatch ({format_version:?})"
                );
                assert!(
                    (got.max_score - ref_dec.max_score).abs() < 1e-6,
                    "{label}: max_score mismatch ({format_version:?}): {} vs {}",
                    got.max_score,
                    ref_dec.max_score
                );
                assert_eq!(
                    got.doc_ids, ref_dec.doc_ids,
                    "{label}: doc_ids mismatch ({format_version:?})"
                );
                assert_eq!(
                    got.freqs, ref_dec.freqs,
                    "{label}: freqs mismatch ({format_version:?})"
                );
                assert_eq!(
                    got.pos_offs, ref_dec.pos_offs,
                    "{label}: pos offsets mismatch ({format_version:?})"
                );
                assert_eq!(
                    got.positions, ref_dec.positions,
                    "{label}: positions mismatch ({format_version:?})"
                );
                assert_eq!(
                    got.impacts, ref_dec.impacts,
                    "{label}: impacts mismatch ({format_version:?})"
                );
            }
        }

        // Subcase B: Codec conversion (PackedDelta -> VarintDocDelta AND legacy
        // VarintDocDelta -> PackedDelta) with partial deletes across forced
        // 1,024-byte windows, verified across all 3 remap entrypoints against
        // independent `PostingListBuilder::remap` ground truth.
        let block_size = BLOCK_SIZE;
        let num_docs = block_size * 2 + 23;
        let mut docs = DocSet::default();
        for i in 0..num_docs {
            docs.append(i as u64, 500 + (i as u32 % 41));
        }
        let make_codec_src_builder = || {
            let mut b = PostingListBuilder::new(true);
            for doc_id in 0..num_docs as u32 {
                // Large 2-3 byte deltas ensure both packed and varint blocks
                // exceed multiple 1,024-byte windows.
                let deltas: Vec<u32> = (0..18u32)
                    .map(|k| 130 + ((doc_id * 11 + k * 23) % 300))
                    .collect();
                b.add(
                    doc_id,
                    PositionRecorder::Position(make_positions_from_deltas(&deltas).into()),
                );
            }
            b
        };
        let format_version = InvertedListFormatVersion::V2;
        let schema =
            inverted_list_schema_for_version_with_block_size(true, format_version, block_size);
        let mut src_bb = PostingListBatchBuilder::new(schema.clone(), true, format_version, 1);
        make_codec_src_builder()
            .append_to_batch_with_docs(&docs, &mut src_bb, format_version)
            .unwrap();
        let src_batch = src_bb.finish().unwrap();
        let posting_blocks_val = src_batch[POSTING_COL].as_list::<i32>().value(0);
        let posting_blocks = posting_blocks_val.as_binary::<i64>();
        let packed_pos_bytes = src_batch[COMPRESSED_POSITION_COL]
            .as_binary::<i64>()
            .value(0);
        let packed_pos_offs_val = src_batch[POSITION_BLOCK_OFFSET_COL]
            .as_list::<i32>()
            .value(0);
        let packed_pos_offs = packed_pos_offs_val.as_primitive::<UInt32Type>().values();
        assert!(packed_pos_offs[1] as usize > 2048);

        // Keep block 0 aligned (0 deletes), delete inside block 1 and block 2
        // so both aligned codec-conversion and partial-delete multi-window
        // recovery + cross-block carry + remainder flush execute.
        let removed_p2v = vec![
            block_size as u32 + 5,
            block_size as u32 + 40,
            (block_size * 2) as u32 + 3,
        ];
        let mut surviving_docs_p2v = docs.clone();
        assert_eq!(
            surviving_docs_p2v.retain_in_place(|row_id| !removed_p2v.contains(&(row_id as u32))),
            removed_p2v
        );
        let mut ref_p2v_builder = make_codec_src_builder();
        ref_p2v_builder.remap(&removed_p2v);
        let ref_p2v_batch = ref_p2v_builder
            .to_batch_with_docs(&surviving_docs_p2v, schema.clone())
            .unwrap();
        let ref_p2v = decode_batch_for_parity(
            &ref_p2v_batch,
            block_size,
            format_version.posting_tail_codec(),
            PositionStreamCodec::PackedDelta,
        );

        // Step 1: PackedDelta -> VarintDocDelta across all 3 entrypoints vs independent ref.
        let packed_reader: Arc<dyn IndexBinaryReader> = Arc::new(TestSliceBinaryReader(
            bytes::Bytes::copy_from_slice(packed_pos_bytes),
        ));
        let (win_to_varint, win_reused, _) = remap_oversized_token_singleton(
            schema.clone(),
            posting_blocks,
            num_docs,
            OversizedPosSource::Windowed(packed_reader, 1024),
            Some(packed_pos_offs),
            Some(PositionStreamCodec::PackedDelta),
            Some(PositionStreamCodec::VarintDocDelta),
            format_version.posting_tail_codec(),
            block_size,
            &surviving_docs_p2v,
            num_docs as u32,
            &removed_p2v,
            0,
        )
        .await
        .unwrap();
        let win_to_varint = win_to_varint.unwrap();
        assert_eq!(
            win_reused, 1,
            "block 0 must take aligned codec-conversion path"
        );

        let (mem_to_varint, mem_reused, _) = remap_oversized_token_singleton(
            schema.clone(),
            posting_blocks,
            num_docs,
            OversizedPosSource::InMemory(bytes::Bytes::copy_from_slice(packed_pos_bytes)),
            Some(packed_pos_offs),
            Some(PositionStreamCodec::PackedDelta),
            Some(PositionStreamCodec::VarintDocDelta),
            format_version.posting_tail_codec(),
            block_size,
            &surviving_docs_p2v,
            num_docs as u32,
            &removed_p2v,
            0,
        )
        .await
        .unwrap();
        let mem_to_varint = mem_to_varint.unwrap();
        assert_eq!(mem_reused, 1);

        let mut sync_varint_bb =
            PostingListBatchBuilder::new(schema.clone(), true, format_version, 1);
        let mut scratch = PostingRemapScratch::new(block_size);
        let (_, sync_reused, _) = remap_token_into_builder(
            posting_blocks,
            num_docs,
            Some(packed_pos_bytes),
            Some(packed_pos_offs),
            Some(PositionStreamCodec::PackedDelta),
            Some(PositionStreamCodec::VarintDocDelta),
            format_version.posting_tail_codec(),
            block_size,
            &surviving_docs_p2v,
            num_docs as u32,
            &removed_p2v,
            &mut sync_varint_bb,
            &mut scratch,
        )
        .unwrap();
        assert_eq!(sync_reused, 1);
        let sync_to_varint = sync_varint_bb.finish().unwrap();

        let dec_win_v = decode_batch_for_parity(
            &win_to_varint,
            block_size,
            format_version.posting_tail_codec(),
            PositionStreamCodec::VarintDocDelta,
        );
        for (label, batch) in [
            ("p2v_windowed", &win_to_varint),
            ("p2v_in_memory", &mem_to_varint),
            ("p2v_batched", &sync_to_varint),
        ] {
            let got = decode_batch_for_parity(
                batch,
                block_size,
                format_version.posting_tail_codec(),
                PositionStreamCodec::VarintDocDelta,
            );
            assert_eq!(got.len, ref_p2v.len, "{label}: len mismatch");
            assert!(
                (got.max_score - ref_p2v.max_score).abs() < 1e-6,
                "{label}: max_score mismatch"
            );
            assert_eq!(got.doc_ids, ref_p2v.doc_ids, "{label}: doc_ids mismatch");
            assert_eq!(got.freqs, ref_p2v.freqs, "{label}: freqs mismatch");
            assert_eq!(
                got.positions, ref_p2v.positions,
                "{label}: positions mismatch"
            );
            assert_eq!(
                got.pos_offs, dec_win_v.pos_offs,
                "{label}: pos_offs mismatch across entrypoints"
            );
        }

        // Step 2: Legacy VarintDocDelta -> PackedDelta WITH partial deletes across
        // forced 1,024-byte windows (block 0 aligned, block 1 + remainder partial
        // delete), verified across all 3 entrypoints against independent
        // `PostingListBuilder::remap` ground truth.
        let v_blocks_val = win_to_varint[POSTING_COL].as_list::<i32>().value(0);
        let v_blocks = v_blocks_val.as_binary::<i64>();
        let v_pos_bytes = win_to_varint[COMPRESSED_POSITION_COL]
            .as_binary::<i64>()
            .value(0);
        let v_pos_offs_val = win_to_varint[POSITION_BLOCK_OFFSET_COL]
            .as_list::<i32>()
            .value(0);
        let v_pos_offs = v_pos_offs_val.as_primitive::<UInt32Type>().values();
        let v_len = dec_win_v.len as usize;
        assert!(v_pos_offs[1] as usize > 2048);

        // Delete inside block 1 and the final block of the varint-encoded token
        // (leaving block 0 aligned so both aligned and partial-delete varint->packed
        // branches + multi-window varint refill recovery execute).
        let removed_v2p = vec![
            block_size as u32 + 2,
            block_size as u32 + 57,
            (v_len - 2) as u32,
        ];
        let mut surviving_docs_v2p = surviving_docs_p2v.clone();
        let v2p_removed_row_ids: Vec<u64> = removed_v2p
            .iter()
            .map(|&doc_id| surviving_docs_p2v.row_ids()[doc_id as usize])
            .collect();
        assert_eq!(
            surviving_docs_v2p.retain_in_place(|row_id| !v2p_removed_row_ids.contains(&row_id)),
            removed_v2p
        );
        let mut ref_v2p_builder = make_codec_src_builder();
        ref_v2p_builder.remap(&removed_p2v);
        ref_v2p_builder.remap(&removed_v2p);
        let ref_v2p_batch = ref_v2p_builder
            .to_batch_with_docs(&surviving_docs_v2p, schema.clone())
            .unwrap();
        let ref_v2p = decode_batch_for_parity(
            &ref_v2p_batch,
            block_size,
            format_version.posting_tail_codec(),
            PositionStreamCodec::PackedDelta,
        );

        let varint_reader: Arc<dyn IndexBinaryReader> = Arc::new(TestSliceBinaryReader(
            bytes::Bytes::copy_from_slice(v_pos_bytes),
        ));
        let (win_to_packed, win_v2p_reused, _) = remap_oversized_token_singleton(
            schema.clone(),
            v_blocks,
            v_len,
            OversizedPosSource::Windowed(varint_reader, 1024),
            Some(v_pos_offs),
            Some(PositionStreamCodec::VarintDocDelta),
            Some(PositionStreamCodec::PackedDelta),
            format_version.posting_tail_codec(),
            block_size,
            &surviving_docs_v2p,
            surviving_docs_p2v.len() as u32,
            &removed_v2p,
            0,
        )
        .await
        .unwrap();
        let win_to_packed = win_to_packed.unwrap();
        assert_eq!(
            win_v2p_reused, 1,
            "block 0 must take aligned varint->packed conversion path"
        );

        let (mem_to_packed, mem_v2p_reused, _) = remap_oversized_token_singleton(
            schema.clone(),
            v_blocks,
            v_len,
            OversizedPosSource::InMemory(bytes::Bytes::copy_from_slice(v_pos_bytes)),
            Some(v_pos_offs),
            Some(PositionStreamCodec::VarintDocDelta),
            Some(PositionStreamCodec::PackedDelta),
            format_version.posting_tail_codec(),
            block_size,
            &surviving_docs_v2p,
            surviving_docs_p2v.len() as u32,
            &removed_v2p,
            0,
        )
        .await
        .unwrap();
        let mem_to_packed = mem_to_packed.unwrap();
        assert_eq!(mem_v2p_reused, 1);

        let mut sync_packed_bb = PostingListBatchBuilder::new(schema, true, format_version, 1);
        let mut scratch_v2p = PostingRemapScratch::new(block_size);
        let (_, sync_v2p_reused, _) = remap_token_into_builder(
            v_blocks,
            v_len,
            Some(v_pos_bytes),
            Some(v_pos_offs),
            Some(PositionStreamCodec::VarintDocDelta),
            Some(PositionStreamCodec::PackedDelta),
            format_version.posting_tail_codec(),
            block_size,
            &surviving_docs_v2p,
            surviving_docs_p2v.len() as u32,
            &removed_v2p,
            &mut sync_packed_bb,
            &mut scratch_v2p,
        )
        .unwrap();
        assert_eq!(sync_v2p_reused, 1);
        let sync_to_packed = sync_packed_bb.finish().unwrap();

        for (label, batch) in [
            ("v2p_windowed", &win_to_packed),
            ("v2p_in_memory", &mem_to_packed),
            ("v2p_batched", &sync_to_packed),
        ] {
            let got = decode_batch_for_parity(
                batch,
                block_size,
                format_version.posting_tail_codec(),
                PositionStreamCodec::PackedDelta,
            );
            assert_eq!(got.len, ref_v2p.len, "{label}: len mismatch");
            assert!(
                (got.max_score - ref_v2p.max_score).abs() < 1e-6,
                "{label}: max_score mismatch"
            );
            assert_eq!(got.doc_ids, ref_v2p.doc_ids, "{label}: doc_ids mismatch");
            assert_eq!(got.freqs, ref_v2p.freqs, "{label}: freqs mismatch");
            assert_eq!(got.pos_offs, ref_v2p.pos_offs, "{label}: pos_offs mismatch");
            assert_eq!(
                got.positions, ref_v2p.positions,
                "{label}: positions mismatch"
            );
        }
    }
}
