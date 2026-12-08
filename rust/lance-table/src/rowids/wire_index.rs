// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Compact zero-pin directory for large pure-`Range` inline [`RowIdSequence`]
//! protobuf buffers.
//!
//! Instead of decoding millions of single-row `Range` protobuf segments into
//! `HoleRuns` and materializing a sorted `(row_id, row_addr)` reverse table,
//! [`InlineRangeWireIndex`] indexes the already-in-RAM protobuf bytes into
//! fixed-size monotonic blocks and an implicit max-end interval tree.
//!
//! The directory holds **no** `Bytes` or manifest reference: callers pass the
//! fragment's immutable [`crate::format::InlineRowIds`] slice at lookup time,
//! so cache accounting matches the directory's true heap footprint and cached
//! entries never pin manifest buffers.

use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::ops::RangeInclusive;

use lance_core::deepsize::{Context, DeepSizeOf};
use lance_core::utils::address::RowAddress;
use lance_core::{Error, Result};

use super::serde::{WireRange, next_wire_range};

/// Maximum `Range` segments grouped into one wire block.
///
/// 256 segments is ~3.5 KiB of protobuf wire bytes (~1 µs worst-case scan) and
/// ~175 KiB total directory size for a 12.3 MiB / 878K-segment inline sequence.
const WIRE_BLOCK_SEGMENTS: usize = 256;

/// Split a wire block when consecutive `Range` segments sit further apart than
/// this gap so blocks do not bridge huge empty intervals (mirrors `PROBE_GAP`).
const WIRE_BLOCK_GAP: u64 = 1 << 16;

/// One sorted, non-overlapping slice of `pb::U64Segment::Range` entries inside
/// an inline protobuf buffer.
///
/// Every non-empty `Range` inside `[byte_start..byte_end]` is strictly
/// non-overlapping and increasing (`prev.end <= next.start`).
#[derive(Debug, Clone, Copy, DeepSizeOf)]
struct WireBlock {
    start_id: u64,
    end_id: u64,
    byte_start: u32,
    byte_end: u32,
    row_offset: u32,
}

/// Compact block directory + max-end interval tree over a pure-`Range` inline
/// row-ID protobuf buffer.
#[derive(Debug)]
pub struct InlineRangeWireIndex {
    byte_len: u32,
    total_rows: u32,
    span: Option<RangeInclusive<u64>>,
    blocks: Vec<WireBlock>,
    end_tree: Vec<u64>,
}

impl DeepSizeOf for InlineRangeWireIndex {
    fn deep_size_of_children(&self, _context: &mut Context) -> usize {
        self.blocks.capacity() * std::mem::size_of::<WireBlock>()
            + self.end_tree.capacity() * std::mem::size_of::<u64>()
    }
}

/// Active block cursor for the build-time exact sweep-line duplicate detector.
#[derive(Debug, Eq, PartialEq)]
struct SweepCursor {
    seg_start: u64,
    seg_end: u64,
    byte_pos: usize,
    byte_end: usize,
}

impl Ord for SweepCursor {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reverse order for min-heap by (seg_start, seg_end).
        other
            .seg_start
            .cmp(&self.seg_start)
            .then_with(|| other.seg_end.cmp(&self.seg_end))
    }
}

impl PartialOrd for SweepCursor {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl InlineRangeWireIndex {
    /// Attempt to index a raw protobuf `RowIdSequence` buffer consisting solely
    /// of `Range` segments.
    ///
    /// Returns:
    /// - `Ok(Some(index))` when the entire buffer is valid pure-`Range`
    ///   protobuf, fits within `u32` byte/row offsets and the compact block
    ///   budget, and has zero intra-fragment duplicate physical row IDs.
    /// - `Ok(None)` when the buffer contains any non-`Range` segment, exceeds
    ///   `u32` bounds, exceeds the compact block cap (e.g., scrambled /
    ///   descending single-row ranges), or contains an intra-fragment physical
    ///   duplicate (delegating to stock `RowIdIndex` so deletion-pruning vs
    ///   unpruned error semantics match identically).
    /// - `Err(Error::CorruptFile)` on malformed outer protobuf framing,
    ///   reversed `Range` (`start > end`), or `u64` total length overflow.
    pub fn try_build(bytes: &[u8]) -> Result<Option<Self>> {
        let Ok(byte_len) = u32::try_from(bytes.len()) else {
            return Ok(None);
        };
        // Bound directory size to a small fraction of the wire buffer so
        // scrambled / descending single-row inputs fall back to `RowIdIndex`.
        let max_blocks = (bytes.len() / 256).max(64);
        let mut blocks: Vec<WireBlock> = Vec::new();

        let mut pos = 0usize;
        let mut total_rows = 0u64;
        let mut min_id = u64::MAX;
        let mut max_id = 0u64;
        let mut has_any = false;

        let mut b_byte_start = 0u32;
        let mut b_byte_end = 0u32;
        let mut b_row_start = 0u32;
        let mut b_start_id = 0u64;
        let mut b_end_id = 0u64;
        let mut b_prev_end = 0u64;
        let mut b_segs = 0usize;

        // Track whether every non-empty segment is a unit range (`end == start + 1`)
        // fitting in `u32`, and collect them lazily on the first monotonic break so
        // overlapping multi-run unit sequences verify duplicate-freedom in one
        // L2-resident radix-bitset pass without re-parsing wire bytes.
        let mut all_unit_u32 = true;
        let mut collected_unit_ids: Option<Vec<u32>> = None;
        let mut prev_seg_end = 0u64;

        while pos < bytes.len() {
            let seg_byte_start = pos;
            let range = match next_wire_range(bytes, &mut pos)? {
                WireRange::Range(range) => range,
                WireRange::NonRange => return Ok(None),
            };
            let seg_byte_end = pos;
            let seg_len = range.end - range.start;
            if usize::try_from(seg_len).is_err() {
                return Err(super::serde::corrupt_row_id_metadata(format!(
                    "Range range length {seg_len} for start {} and end {} exceeds usize::MAX",
                    range.start, range.end
                )));
            }
            let Some(next_total_rows) = total_rows.checked_add(seg_len) else {
                return Err(super::serde::corrupt_row_id_metadata(
                    "row ID sequence has a total length exceeding u64::MAX".to_owned(),
                ));
            };
            if seg_len == 0 {
                continue;
            }
            // Keep physical offsets and total row count within `u32`.
            let Ok(row_offset_u32) = u32::try_from(total_rows) else {
                return Ok(None);
            };
            if u32::try_from(next_total_rows).is_err() {
                return Ok(None);
            }

            if all_unit_u32 && (seg_len != 1 || range.start > u64::from(u32::MAX)) {
                all_unit_u32 = false;
                collected_unit_ids = None;
            }

            let is_global_break = has_any && range.start < prev_seg_end;
            if is_global_break && all_unit_u32 && collected_unit_ids.is_none() {
                let mut ids = Vec::with_capacity((bytes.len() / 12).max(total_rows as usize + 1));
                backfill_unit_ids(&bytes[..seg_byte_start], &mut ids)?;
                collected_unit_ids = Some(ids);
            }
            if let Some(ids) = collected_unit_ids.as_mut() {
                ids.push(range.start as u32);
            }
            prev_seg_end = range.end;

            if b_segs > 0
                && (b_segs >= WIRE_BLOCK_SEGMENTS
                    || range.start < b_prev_end
                    || range.start - b_prev_end > WIRE_BLOCK_GAP)
            {
                blocks.push(WireBlock {
                    start_id: b_start_id,
                    end_id: b_end_id,
                    byte_start: b_byte_start,
                    byte_end: b_byte_end,
                    row_offset: b_row_start,
                });
                if blocks.len() > max_blocks {
                    return Ok(None);
                }
                b_segs = 0;
            }
            if b_segs == 0 {
                b_byte_start = seg_byte_start as u32;
                b_row_start = row_offset_u32;
                b_start_id = range.start;
            }
            b_byte_end = seg_byte_end as u32;
            b_end_id = range.end - 1;
            b_prev_end = range.end;
            b_segs += 1;

            min_id = min_id.min(range.start);
            max_id = max_id.max(range.end - 1);
            has_any = true;
            total_rows = next_total_rows;
        }

        if b_segs > 0 {
            blocks.push(WireBlock {
                start_id: b_start_id,
                end_id: b_end_id,
                byte_start: b_byte_start,
                byte_end: b_byte_end,
                row_offset: b_row_start,
            });
            if blocks.len() > max_blocks {
                return Ok(None);
            }
        }

        blocks.sort_unstable_by_key(|block| block.start_id);

        let has_dup = if blocks.len() <= 1 || blocks.windows(2).all(|w| w[0].end_id < w[1].start_id)
        {
            false
        } else if let Some(ids) = collected_unit_ids.as_deref()
            && max_id.saturating_sub(min_id) < (1u64 << 30)
        {
            has_duplicate_u32_bucketed(ids, min_id as u32, max_id as u32)
        } else {
            has_overlapping_duplicate(&blocks, bytes)?
        };
        if has_dup {
            // Delegate duplicate-bearing fragments to stock `RowIdIndex::new`
            // so both `< 50%` (error) and `>= 50%` (pruned) deletion semantics
            // remain identical to stock.
            return Ok(None);
        }

        blocks.shrink_to_fit();
        let end_tree = build_end_tree(&blocks);
        Ok(Some(Self {
            byte_len,
            total_rows: total_rows as u32,
            span: has_any.then_some(min_id..=max_id),
            blocks,
            end_tree,
        }))
    }

    /// Inclusive `[min, max]` row-ID span of this fragment, or `None` if empty.
    pub fn span(&self) -> Option<RangeInclusive<u64>> {
        self.span.clone()
    }

    /// Total number of physical rows in this fragment's row-ID sequence.
    pub fn total_rows(&self) -> u64 {
        u64::from(self.total_rows)
    }

    /// Number of indexed wire blocks (exposed for diagnostics and unit tests).
    #[cfg(test)]
    pub(crate) fn num_blocks(&self) -> usize {
        self.blocks.len()
    }

    /// Resolve a sorted, deduplicated slice of row IDs against `bytes`,
    /// applying `is_visible` to each candidate address.
    ///
    /// Returns one `Option<RowAddress>` per entry in `sorted_unique_ids`.
    /// Callers must pass the exact inline protobuf bytes from which this index
    /// was built (guaranteed by BLAKE3 source cache identity).
    pub fn lookup_sorted_unique_with_filter(
        &self,
        bytes: &[u8],
        fragment_id: u32,
        sorted_unique_ids: &[u64],
        is_visible: impl Fn(RowAddress) -> bool,
    ) -> Result<Vec<Option<RowAddress>>> {
        if bytes.len() != self.byte_len as usize {
            return Err(Error::internal(format!(
                "inline wire index byte length mismatch for fragment {fragment_id}: expected {}, got {}",
                self.byte_len,
                bytes.len()
            )));
        }
        let n = sorted_unique_ids.len();
        let mut out = vec![None; n];
        if n == 0 || self.blocks.is_empty() {
            return Ok(out);
        }

        let first_id = sorted_unique_ids[0];
        let last_id = sorted_unique_ids[n - 1];
        let upper = self
            .blocks
            .partition_point(|block| block.start_id <= last_id);
        if upper == 0 {
            return Ok(out);
        }

        // Stackless DFS over the implicit max-end tree, visiting every block
        // whose [start_id, end_id] can overlap [first_id, last_id].
        let (mut node, mut lo, mut width) = (1usize, 0usize, self.end_tree.len() / 2);
        loop {
            if lo >= upper {
                break;
            }
            if self.end_tree[node] >= first_id {
                if width > 1 {
                    node *= 2;
                    width /= 2;
                    continue;
                }
                if let Some(block) = self.blocks.get(lo) {
                    let (q_start, q_end) = if n == 1 {
                        if block.start_id <= first_id && first_id <= block.end_id {
                            (0, 1)
                        } else {
                            (0, 0)
                        }
                    } else {
                        let q_start = sorted_unique_ids.partition_point(|&id| id < block.start_id);
                        let q_end = sorted_unique_ids.partition_point(|&id| id <= block.end_id);
                        (q_start, q_end)
                    };
                    if q_start < q_end {
                        scan_block(
                            bytes,
                            block,
                            fragment_id,
                            &sorted_unique_ids[q_start..q_end],
                            &mut out[q_start..q_end],
                            &is_visible,
                        )?;
                    }
                }
            }
            while node & 1 == 1 {
                if node == 1 {
                    return Ok(out);
                }
                node /= 2;
                lo -= width;
                width *= 2;
            }
            node += 1;
            lo += width;
        }
        Ok(out)
    }
}

fn build_end_tree(blocks: &[WireBlock]) -> Vec<u64> {
    if blocks.is_empty() {
        return Vec::new();
    }
    let leaves = blocks.len().next_power_of_two();
    let mut tree = vec![0_u64; 2 * leaves];
    for (slot, block) in blocks.iter().enumerate() {
        tree[leaves + slot] = block.end_id;
    }
    for node in (1..leaves).rev() {
        tree[node] = tree[2 * node].max(tree[2 * node + 1]);
    }
    tree
}

fn next_non_empty_in_block(
    bytes: &[u8],
    pos: &mut usize,
    byte_end: usize,
) -> Result<Option<(u64, u64)>> {
    while *pos < byte_end {
        match next_wire_range(&bytes[..byte_end], pos)? {
            WireRange::Range(range) if range.start < range.end => {
                return Ok(Some((range.start, range.end)));
            }
            WireRange::Range(_) => continue,
            WireRange::NonRange => {
                return Err(Error::internal(
                    "validated wire block encountered a non-Range segment",
                ));
            }
        }
    }
    Ok(None)
}

fn backfill_unit_ids(prefix: &[u8], out: &mut Vec<u32>) -> Result<()> {
    let mut pos = 0usize;
    while pos < prefix.len() {
        match next_wire_range(prefix, &mut pos)? {
            WireRange::Range(range) if range.start < range.end => {
                out.push(range.start as u32);
            }
            WireRange::Range(_) => {}
            WireRange::NonRange => {
                return Err(Error::internal(
                    "validated wire prefix encountered a non-Range segment",
                ));
            }
        }
    }
    Ok(())
}

/// Exact O(N) duplicate detector for unit-length `u32` IDs spanning
/// `max_id - min_id < (1 << 30)` using an L1-resident 32 KiB bitset per
/// 262,144-ID radix bucket (zero false positives, zero false negatives).
fn has_duplicate_u32_bucketed(ids: &[u32], min_id: u32, max_id: u32) -> bool {
    const BUCKET_SHIFT: u32 = 18; // 262,144 IDs per bucket -> 32 KiB L1-hot bitset
    const BUCKET_WORDS: usize = (1usize << BUCKET_SHIFT) / 64;
    const BUCKET_MASK: u32 = (1u32 << BUCKET_SHIFT) - 1;

    let span = max_id - min_id;
    let num_buckets = ((span >> BUCKET_SHIFT) as usize) + 1;

    if num_buckets == 1 {
        let words = ((span as usize) >> 6) + 1;
        let mut bits = vec![0u64; words];
        for &id in ids {
            let off = (id - min_id) as usize;
            let word = &mut bits[off >> 6];
            let mask = 1u64 << (off & 63);
            if (*word & mask) != 0 {
                return true;
            }
            *word |= mask;
        }
        return false;
    }

    let mut counts = vec![0u32; num_buckets];
    for &id in ids {
        counts[((id - min_id) >> BUCKET_SHIFT) as usize] += 1;
    }

    let mut offsets = vec![0u32; num_buckets];
    let mut sum = 0u32;
    for (off, &cnt) in offsets.iter_mut().zip(&counts) {
        *off = sum;
        sum += cnt;
    }

    let mut partitioned = vec![0u32; ids.len()];
    let mut cursors = offsets.clone();
    for &id in ids {
        let rel = id - min_id;
        let b = (rel >> BUCKET_SHIFT) as usize;
        let dst = cursors[b] as usize;
        partitioned[dst] = rel & BUCKET_MASK;
        cursors[b] = (dst + 1) as u32;
    }

    let mut bits = vec![0u64; BUCKET_WORDS];
    for b in 0..num_buckets {
        let start = offsets[b] as usize;
        let len = counts[b] as usize;
        if len <= 1 {
            continue;
        }
        let slice = &partitioned[start..start + len];
        for &local in slice {
            let idx = (local as usize) >> 6;
            let mask = 1u64 << (local & 63);
            let word = &mut bits[idx];
            if (*word & mask) != 0 {
                return true;
            }
            *word |= mask;
        }
        if len * 4 < BUCKET_WORDS {
            for &local in slice {
                bits[(local as usize) >> 6] = 0;
            }
        } else {
            bits.fill(0);
        }
    }
    false
}

/// Exact build-time check for any intra-fragment overlapping / duplicate row
/// IDs across `blocks` (which are sorted by `start_id` and internally strictly
/// sorted & non-overlapping).
///
/// Disjoint blocks are skipped in O(1) without touching `bytes`.
fn has_overlapping_duplicate(blocks: &[WireBlock], bytes: &[u8]) -> Result<bool> {
    if blocks.len() <= 1 || blocks.windows(2).all(|w| w[0].end_id < w[1].start_id) {
        return Ok(false);
    }

    let mut heap: BinaryHeap<SweepCursor> = BinaryHeap::new();
    let mut next_block = 0usize;
    let mut prev_end: Option<u64> = None;

    while !heap.is_empty() || next_block < blocks.len() {
        if heap.is_empty() {
            let block = &blocks[next_block];
            if prev_end.is_some_and(|pe| block.start_id < pe) {
                return Ok(true);
            }
            if next_block + 1 == blocks.len() || blocks[next_block + 1].start_id > block.end_id {
                prev_end = Some(block.end_id + 1);
                next_block += 1;
                continue;
            }
            let mut pos = block.byte_start as usize;
            let end = block.byte_end as usize;
            if let Some((seg_start, seg_end)) = next_non_empty_in_block(bytes, &mut pos, end)? {
                heap.push(SweepCursor {
                    seg_start,
                    seg_end,
                    byte_pos: pos,
                    byte_end: end,
                });
            }
            next_block += 1;
        }

        while next_block < blocks.len()
            && let Some(top) = heap.peek()
            && blocks[next_block].start_id <= top.seg_end
        {
            let block = &blocks[next_block];
            let mut pos = block.byte_start as usize;
            let end = block.byte_end as usize;
            if let Some((seg_start, seg_end)) = next_non_empty_in_block(bytes, &mut pos, end)? {
                heap.push(SweepCursor {
                    seg_start,
                    seg_end,
                    byte_pos: pos,
                    byte_end: end,
                });
            }
            next_block += 1;
        }

        let Some(mut top) = heap.peek_mut() else {
            continue;
        };
        if prev_end.is_some_and(|pe| top.seg_start < pe) {
            return Ok(true);
        }
        prev_end = Some(top.seg_end);
        let mut pos = top.byte_pos;
        let end = top.byte_end;
        if let Some((seg_start, seg_end)) = next_non_empty_in_block(bytes, &mut pos, end)? {
            top.seg_start = seg_start;
            top.seg_end = seg_end;
            top.byte_pos = pos;
        } else {
            std::collections::binary_heap::PeekMut::pop(top);
        }
    }

    Ok(false)
}

/// Two-pointer sorted merge over one validated, strictly-sorted `WireBlock`.
fn scan_block(
    bytes: &[u8],
    block: &WireBlock,
    fragment_id: u32,
    ids: &[u64],
    out: &mut [Option<RowAddress>],
    is_visible: &impl Fn(RowAddress) -> bool,
) -> Result<()> {
    let mut pos = block.byte_start as usize;
    let byte_end = block.byte_end as usize;
    let slice = &bytes[..byte_end];
    let mut row_offset = block.row_offset;
    let mut q_idx = 0usize;
    let q_len = ids.len();
    let q_max = ids[q_len - 1];

    while pos < byte_end && q_idx < q_len {
        let range = match next_wire_range(slice, &mut pos)? {
            WireRange::Range(range) => range,
            WireRange::NonRange => {
                return Err(Error::internal(
                    "validated wire block encountered a non-Range segment",
                ));
            }
        };
        let seg_len = range.end - range.start;
        if seg_len == 0 {
            continue;
        }
        if range.start > q_max {
            break;
        }
        while q_idx < q_len && ids[q_idx] < range.start {
            q_idx += 1;
        }
        while q_idx < q_len && ids[q_idx] < range.end {
            let offset = row_offset + (ids[q_idx] - range.start) as u32;
            let addr = RowAddress::new_from_parts(fragment_id, offset);
            if is_visible(addr) && out[q_idx].replace(addr).is_some() {
                return Err(Error::internal(format!(
                    "row id index corrupt: stable row id {} is live in multiple fragments",
                    ids[q_idx]
                )));
            }
            q_idx += 1;
        }
        row_offset += seg_len as u32;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use std::ops::Range;
    use std::sync::Arc;

    use lance_core::utils::deletion::DeletionVector;
    use proptest::prelude::*;
    use prost::Message;
    use roaring::RoaringBitmap;

    use super::*;
    use crate::format::pb;
    use crate::rowids::{FragmentRowIdIndex, RowIdIndex, RowIdSequence, U64Segment, read_row_ids};

    fn encode_ranges(ranges: &[Range<u64>]) -> Vec<u8> {
        pb::RowIdSequence {
            segments: ranges
                .iter()
                .map(|r| pb::U64Segment {
                    segment: Some(pb::u64_segment::Segment::Range(pb::u64_segment::Range {
                        start: r.start,
                        end: r.end,
                    })),
                })
                .collect(),
        }
        .encode_to_vec()
    }

    #[test]
    fn multi_run_overlapping_matches_row_id_index_oracle() {
        let mut ranges = Vec::with_capacity(16 * 600);
        for run in 0..16u64 {
            for step in 0..600u64 {
                let id = step * 288 + run * 7;
                ranges.push(id..id + 1);
            }
        }
        let bytes = encode_ranges(&ranges);
        let wire = InlineRangeWireIndex::try_build(&bytes)
            .unwrap()
            .expect("multi-run pure Range should build wire index");
        assert!(wire.num_blocks() >= 16);
        assert_eq!(wire.total_rows(), (16 * 600) as u64);

        let mut ctx = Context::default();
        let expected_children = wire.blocks.capacity() * std::mem::size_of::<WireBlock>()
            + wire.end_tree.capacity() * std::mem::size_of::<u64>();
        assert_eq!(wire.deep_size_of_children(&mut ctx), expected_children);

        let seq = Arc::new(read_row_ids(&bytes).unwrap());
        let oracle = RowIdIndex::new(&[FragmentRowIdIndex {
            fragment_id: 19,
            row_id_sequence: seq,
            deletion_vector: Arc::new(DeletionVector::default()),
        }])
        .unwrap();

        let deleted: RoaringBitmap = (0..(16 * 600) as u32).filter(|o| o % 5 == 0).collect();

        for q in [0, 1, 7, 288, 288 + 7, 50_000, 172_512 + 15 * 7, 999_999] {
            let actual = wire
                .lookup_sorted_unique_with_filter(&bytes, 19, &[q], |a| {
                    !deleted.contains(a.row_offset())
                })
                .unwrap();
            let expected = oracle
                .get_many_with_filter(&[q], |a| !deleted.contains(a.row_offset()))
                .unwrap();
            assert_eq!(actual, expected, "point query {q}");
        }

        let mut batch: Vec<u64> = (0..5000).map(|i| i * 37).collect();
        batch.sort_unstable();
        batch.dedup();
        let actual = wire
            .lookup_sorted_unique_with_filter(&bytes, 19, &batch, |a| {
                !deleted.contains(a.row_offset())
            })
            .unwrap();
        let expected = oracle
            .get_many_with_filter(&batch, |a| !deleted.contains(a.row_offset()))
            .unwrap();
        assert_eq!(actual, expected);
    }

    #[test]
    fn duplicate_physical_ids_delegate_to_stock_fallback() {
        let mut ranges: Vec<Range<u64>> = (0..4096u64).map(|i| (i * 2)..(i * 2 + 1)).collect();
        ranges.push(42..43);
        let bytes = encode_ranges(&ranges);
        assert!(
            InlineRangeWireIndex::try_build(&bytes).unwrap().is_none(),
            "duplicate physical ID must return Ok(None) to delegate to stock"
        );

        let overlap = encode_ranges(&[10..20, 15..25]);
        assert!(InlineRangeWireIndex::try_build(&overlap).unwrap().is_none());
    }

    #[test]
    fn scrambled_descending_and_non_range_fall_back_cleanly() {
        let descending: Vec<Range<u64>> = (0..5000u64).rev().map(|i| i..i + 1).collect();
        let bytes = encode_ranges(&descending);
        assert!(InlineRangeWireIndex::try_build(&bytes).unwrap().is_none());

        let mixed = crate::rowids::write_row_ids(&RowIdSequence(vec![
            U64Segment::Range(0..100),
            U64Segment::SortedArray(vec![200, 300].into()),
        ]));
        assert!(InlineRangeWireIndex::try_build(&mixed).unwrap().is_none());
    }

    #[test]
    fn corrupt_wire_bytes_return_corrupt_file_error() {
        let reversed = encode_ranges(&[0..10, Range { start: 20, end: 15 }]);
        let err = InlineRangeWireIndex::try_build(&reversed).unwrap_err();
        assert!(matches!(err, Error::CorruptFile { .. }), "{err:?}");

        let err = InlineRangeWireIndex::try_build(&[0x0a, 0x20, 0x0a]).unwrap_err();
        assert!(matches!(err, Error::CorruptFile { .. }), "{err:?}");

        // Unexpected outer field -> CorruptFile
        let err = InlineRangeWireIndex::try_build(&[0x10, 0x01]).unwrap_err();
        assert!(matches!(err, Error::CorruptFile { .. }), "{err:?}");

        // Ranges exceeding u32 physical offset domain delegate cleanly to `read_row_ids`,
        // which rejects u64 total length overflow with CorruptFile.
        let overflow = encode_ranges(&[0..u64::MAX, 0..u64::MAX]);
        assert!(
            InlineRangeWireIndex::try_build(&overflow)
                .unwrap()
                .is_none()
        );
        let err = read_row_ids(&overflow).unwrap_err();
        assert!(matches!(err, Error::CorruptFile { .. }), "{err:?}");
    }

    #[test]
    fn bucketed_and_sweep_duplicate_detectors_agree_across_spans() {
        // Multi-bucket unit-range fixture spanning > 4M IDs across 8 overlapping runs.
        let mut ranges = Vec::new();
        for run in 0..8u64 {
            for i in 0..1024u64 {
                let id = i * 4096 + run * 17;
                ranges.push(id..id + 1);
            }
        }
        let clean = encode_ranges(&ranges);
        assert!(InlineRangeWireIndex::try_build(&clean).unwrap().is_some());

        // Inject one duplicate in a higher bucket (bucket >= 2).
        let dup_id = 700 * 4096 + 3 * 17;
        ranges.push(dup_id..dup_id + 1);
        let with_dup = encode_ranges(&ranges);
        assert!(
            InlineRangeWireIndex::try_build(&with_dup)
                .unwrap()
                .is_none()
        );

        // High u64 (> u32::MAX) multi-run fixture exercises peek_mut sweep-line fallback.
        let base = u64::from(u32::MAX) + 100;
        let mut high = Vec::new();
        for run in 0..4u64 {
            for i in 0..256u64 {
                let id = base + i * 16 + run * 3;
                high.push(id..id + 1);
            }
        }
        let high_clean = encode_ranges(&high);
        assert!(
            InlineRangeWireIndex::try_build(&high_clean)
                .unwrap()
                .is_some()
        );
        high.push((base + 128 * 16 + 6)..(base + 128 * 16 + 7));
        let high_dup = encode_ranges(&high);
        assert!(
            InlineRangeWireIndex::try_build(&high_dup)
                .unwrap()
                .is_none()
        );

        // Multi-row overlapping ranges also exercise peek_mut sweep-line fallback.
        let multi_clean = encode_ranges(&[100..110, 200..210, 120..130, 220..230]);
        assert!(
            InlineRangeWireIndex::try_build(&multi_clean)
                .unwrap()
                .is_some()
        );
        let multi_dup = encode_ranges(&[100..110, 200..210, 105..115, 220..230]);
        assert!(
            InlineRangeWireIndex::try_build(&multi_dup)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn test_wire_index_accepts_non_minimal_field_key_matches_stock() {
        let ranges: Vec<Range<u64>> = (0..4_096u64).map(|i| (i * 2)..(i * 2 + 1)).collect();
        let canonical = encode_ranges(&ranges);
        assert_eq!(canonical[0], 0x0a);
        let mut padded = Vec::with_capacity(canonical.len() + 1);
        padded.extend_from_slice(&[0x8a, 0x00]);
        padded.extend_from_slice(&canonical[1..]);

        let seq = Arc::new(read_row_ids(&padded).expect("stock read_row_ids accepts 8a 00"));
        assert_eq!(seq.len(), 4_096);
        let wire = InlineRangeWireIndex::try_build(&padded)
            .expect("InlineRangeWireIndex must accept non-minimal field key 8a 00")
            .expect("range-only sequence should build wire index");
        let oracle = RowIdIndex::new(&[FragmentRowIdIndex {
            fragment_id: 7,
            row_id_sequence: seq,
            deletion_vector: Arc::new(DeletionVector::default()),
        }])
        .unwrap();
        let queries: Vec<u64> = (0..8_200u64).step_by(17).collect();
        assert_eq!(
            wire.lookup_sorted_unique_with_filter(&padded, 7, &queries, |_| true)
                .unwrap(),
            oracle.get_many_with_filter(&queries, |_| true).unwrap()
        );
    }

    proptest! {
        #[test]
        fn proptest_wire_index_matches_row_id_index(
            runs in prop::collection::vec(
                prop::collection::vec((1u64..8, 1u64..16), 1..40),
                1..6
            ),
            query_ids in prop::collection::btree_set(0u64..4000, 0..80),
            deleted_mod in 2u32..11,
        ) {
            let num_runs = runs.len() as u64;
            let mut ranges = Vec::new();
            for (run_idx, steps) in runs.iter().enumerate() {
                let mut cur = run_idx as u64;
                for &(gap, _len) in steps {
                    cur += gap * num_runs;
                    ranges.push(cur..cur + 1);
                }
            }
            let bytes = encode_ranges(&ranges);
            let Some(wire) = InlineRangeWireIndex::try_build(&bytes).unwrap() else {
                return Ok(());
            };
            let seq = Arc::new(read_row_ids(&bytes).unwrap());
            let oracle = RowIdIndex::new(&[FragmentRowIdIndex {
                fragment_id: 5,
                row_id_sequence: seq,
                deletion_vector: Arc::new(DeletionVector::default()),
            }]).unwrap();
            let queries: Vec<u64> = query_ids.into_iter().collect();
            let filter = |addr: RowAddress| !addr.row_offset().is_multiple_of(deleted_mod);
            let actual = wire
                .lookup_sorted_unique_with_filter(&bytes, 5, &queries, filter)
                .unwrap();
            let expected = oracle.get_many_with_filter(&queries, filter).unwrap();
            prop_assert_eq!(actual, expected);
        }
    }
}
