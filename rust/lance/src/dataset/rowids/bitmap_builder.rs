// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Container-level bulk Roaring bitmap translation and accumulation for
//! stable-row-ID masks and dense lookup bitsets.
//!
//! Uses only the public portable Roaring serialization format of `roaring`
//! with 100% safe Rust.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::ops::Range;

use lance_core::utils::deletion::DeletionVector;
use lance_select::RowAddrTreeMap;
use lance_table::rowids::RowIdSequence;
use lance_table::rowids::segment::U64Segment;
use roaring::RoaringBitmap;

const SERIAL_COOKIE_NO_RUNCONTAINER: u32 = 12346;
const SERIAL_COOKIE: u16 = 12347;
const NO_OFFSET_THRESHOLD: usize = 4;
const ARRAY_LIMIT: u32 = 4096;
const BITMAP_WORDS: usize = 1024;
const BITMAP_BYTES: usize = BITMAP_WORDS * 8;
const CONTAINER_SPAN: u64 = 1 << 16;

#[inline]
fn read_u16_le(bytes: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes([bytes[offset], bytes[offset + 1]])
}

#[inline]
fn read_u32_le(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}

#[inline]
fn read_u64_le(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
        bytes[offset + 4],
        bytes[offset + 5],
        bytes[offset + 6],
        bytes[offset + 7],
    ])
}

/// Set bits in `[bit_start, bit_end)` inside `words` (64-bit LSB-first).
#[inline]
fn set_bit_range_words(words: &mut [u64], bit_start: usize, bit_end: usize) {
    if bit_start >= bit_end {
        return;
    }
    let first_word = bit_start >> 6;
    let last_word = (bit_end - 1) >> 6;
    let first_mask = !0u64 << (bit_start & 63);
    let last_rem = bit_end & 63;
    let last_mask = if last_rem == 0 {
        !0u64
    } else {
        (1u64 << last_rem) - 1
    };
    if first_word == last_word {
        words[first_word] |= first_mask & last_mask;
        return;
    }
    words[first_word] |= first_mask;
    if first_word + 1 < last_word {
        words[first_word + 1..last_word].fill(!0u64);
    }
    words[last_word] |= last_mask;
}

#[derive(Clone, Copy, Debug)]
struct ContainerEntry {
    key: u16,
    /// Actual cardinality (`1..=65536`). Stored as `u32` so `65536` never wraps.
    card: u32,
    is_run: bool,
    /// Byte offset of this container's payload inside `PortableRoaring::bytes`.
    data_offset: usize,
}

/// Zero-copy directory view over a serialized portable Roaring bitmap.
///
/// Serializes a `&RoaringBitmap` into a reusable `scratch` buffer at most once,
/// letting callers binary-search container keys and slice/shift container words
/// without per-bit decoding.
pub struct PortableRoaring<'a> {
    containers: Vec<ContainerEntry>,
    bytes: &'a [u8],
}

impl<'a> PortableRoaring<'a> {
    /// Serialize `bitmap` into `scratch` (reusing its allocation) and parse its
    /// container directory header.
    pub fn parse(bitmap: &RoaringBitmap, scratch: &'a mut Vec<u8>) -> Self {
        scratch.clear();
        if bitmap.is_empty() {
            return Self {
                containers: Vec::new(),
                bytes: &scratch[..],
            };
        }
        bitmap
            .serialize_into(&mut *scratch)
            .expect("writing RoaringBitmap to Vec<u8> cannot fail");
        let bytes = scratch.as_slice();
        let cookie = read_u32_le(bytes, 0);
        let (size, has_run, has_offsets, run_bitmap_start, desc_start) =
            if cookie == SERIAL_COOKIE_NO_RUNCONTAINER {
                let size = read_u32_le(bytes, 4) as usize;
                (size, false, true, 0usize, 8usize)
            } else {
                debug_assert_eq!(cookie as u16, SERIAL_COOKIE);
                let size = ((cookie >> 16) + 1) as usize;
                let run_bitmap_bytes = size.div_ceil(8);
                (
                    size,
                    true,
                    size >= NO_OFFSET_THRESHOLD,
                    4usize,
                    4 + run_bitmap_bytes,
                )
            };

        let mut data_pos = desc_start + size * 4;
        if has_offsets {
            data_pos += size * 4;
        }

        let mut containers = Vec::with_capacity(size);
        for i in 0..size {
            let desc_off = desc_start + i * 4;
            let key = read_u16_le(bytes, desc_off);
            let card = u32::from(read_u16_le(bytes, desc_off + 2)) + 1;
            let is_run = has_run && ((bytes[run_bitmap_start + (i >> 3)] >> (i & 7)) & 1 != 0);
            let data_offset = data_pos;
            let payload_len = if is_run {
                let num_runs = usize::from(read_u16_le(bytes, data_pos));
                2 + num_runs * 4
            } else if card <= ARRAY_LIMIT {
                // Note: at `card == 4096`, both Store::Array (4096 * 2 B) and a
                // non-canonical Store::Bitmap from `from_lsb0_bytes` (1024 * 8 B)
                // occupy exactly 8,192 bytes, so advancing by `card * 2` keeps
                // every subsequent container offset exact.
                card as usize * 2
            } else {
                BITMAP_BYTES
            };
            data_pos += payload_len;
            containers.push(ContainerEntry {
                key,
                card,
                is_run,
                data_offset,
            });
        }

        Self { containers, bytes }
    }

    /// Copy all bits of `orig_bitmap` falling in `[base, base + words.len() * 64)`
    /// into a pre-zeroed 64-bit word slice `words`.
    ///
    /// `base` MUST be 64-aligned (`base % 64 == 0`).
    pub fn copy_into_dense_words(&self, orig_bitmap: &RoaringBitmap, base: u32, words: &mut [u64]) {
        debug_assert_eq!(base % 64, 0);
        if words.is_empty() || self.containers.is_empty() {
            return;
        }
        let base_u64 = u64::from(base);
        let max_end_u64 = base_u64.saturating_add((words.len() as u64).saturating_mul(64));
        let first_key = (base >> 16) as u16;
        let last_key = ((max_end_u64.saturating_sub(1).min(u64::from(u32::MAX))) >> 16) as u16;

        let start_idx = self.containers.partition_point(|c| c.key < first_key);
        for c in &self.containers[start_idx..] {
            if c.key > last_key {
                break;
            }
            let c_start = u64::from(c.key) << 16;
            let c_end = c_start + CONTAINER_SPAN;
            if c_end <= base_u64 || c_start >= max_end_u64 {
                continue;
            }
            if c.is_run {
                let num_runs = usize::from(read_u16_le(self.bytes, c.data_offset));
                let mut pos = c.data_offset + 2;
                for _ in 0..num_runs {
                    let r_start = c_start + u64::from(read_u16_le(self.bytes, pos));
                    let r_len = u64::from(read_u16_le(self.bytes, pos + 2)) + 1;
                    pos += 4;
                    let r_end = r_start + r_len;
                    let lo = r_start.max(base_u64);
                    let hi = r_end.min(max_end_u64);
                    if lo < hi {
                        set_bit_range_words(
                            words,
                            (lo - base_u64) as usize,
                            (hi - base_u64) as usize,
                        );
                    }
                }
            } else if c.card == ARRAY_LIMIT {
                // roaring-0.11.5 `Store::from_lsb0_bytes` produces a non-canonical
                // 8 KiB Store::Bitmap at `bits_set == 4096`. Fall back to the
                // public range iterator so both Array and Bitmap encodings decode
                // identically.
                let lo = c_start.max(base_u64) as u32;
                let hi = (c_end.min(max_end_u64) - 1) as u32;
                for row in orig_bitmap.range(lo..=hi) {
                    let off = (row - base) as usize;
                    words[off >> 6] |= 1u64 << (off & 63);
                }
            } else if c.card < ARRAY_LIMIT {
                let mut pos = c.data_offset;
                for _ in 0..c.card {
                    let val = read_u16_le(self.bytes, pos);
                    pos += 2;
                    let row = c_start + u64::from(val);
                    if row >= base_u64 && row < max_end_u64 {
                        let off = (row - base_u64) as usize;
                        words[off >> 6] |= 1u64 << (off & 63);
                    }
                }
            } else {
                // Dense Bitmap container (1024 u64 words). Both `c_start` and
                // `base_u64` are 64-aligned, so words copy directly without bit shifts.
                let w_start = (base_u64.saturating_sub(c_start) >> 6) as usize;
                let dst_start = (c_start.saturating_sub(base_u64) >> 6) as usize;
                let count = (BITMAP_WORDS - w_start).min(words.len().saturating_sub(dst_start));
                let src_base = c.data_offset + w_start * 8;
                for i in 0..count {
                    words[dst_start + i] = read_u64_le(self.bytes, src_base + i * 8);
                }
            }
        }
    }
}

/// Maximum number of runs kept in [`ContainerAcc::Runs`] before an out-of-order
/// middle insertion promotes to [`ContainerAcc::Dense`] to avoid quadratic shifts.
const MAX_OUT_OF_ORDER_ACC_RUNS: usize = 256;

/// Insert inclusive `[lo, hi]` into a strictly sorted, non-overlapping,
/// non-adjacent list of inclusive runs `[(start, end)]`.
///
/// Returns `false` (without modifying `runs`) if an out-of-order middle insertion
/// would exceed `MAX_OUT_OF_ORDER_ACC_RUNS`, signaling the caller to promote to
/// [`ContainerAcc::Dense`].
fn merge_run_into_sorted(runs: &mut Vec<(u16, u16)>, lo: u16, hi: u16) -> bool {
    debug_assert!(lo <= hi);
    if let Some(last) = runs.last_mut() {
        // Fast O(1) strictly-after tail append (`last.1 + 1 < lo`).
        if last.1 < lo.saturating_sub(1) {
            runs.push((lo, hi));
            return true;
        }
        // Fast O(1) tail extension (`lo >= last.0` and `lo <= last.1 + 1`).
        if lo >= last.0 {
            if hi > last.1 {
                last.1 = hi;
            }
            return true;
        }
    } else {
        runs.push((lo, hi));
        return true;
    }

    if runs.len() > MAX_OUT_OF_ORDER_ACC_RUNS {
        return false;
    }

    let idx = if lo == 0 {
        0
    } else {
        runs.partition_point(|&(_, end)| end < lo - 1)
    };

    let mut new_lo = lo;
    let mut new_hi = hi;
    let mut end_idx = idx;
    while end_idx < runs.len() {
        let (r_lo, r_hi) = runs[end_idx];
        if new_hi < u16::MAX && r_lo > new_hi + 1 {
            break;
        }
        if r_lo < new_lo {
            new_lo = r_lo;
        }
        if r_hi > new_hi {
            new_hi = r_hi;
        }
        end_idx += 1;
    }

    if end_idx == idx {
        runs.insert(idx, (new_lo, new_hi));
    } else {
        runs[idx] = (new_lo, new_hi);
        if end_idx > idx + 1 {
            runs.drain(idx + 1..end_idx);
        }
    }
    true
}

enum ContainerAcc {
    /// Sparse low-16 values. `sorted` is true iff values are strictly ascending.
    Sparse { values: Vec<u16>, sorted: bool },
    /// Compact sorted, non-overlapping, non-adjacent inclusive runs `(start, end)`.
    /// Avoids allocating 8 KiB [`Self::Dense`] bitsets for range-heavy workloads
    /// (e.g. cold visibility mask builds with sparse deletions).
    Runs(Vec<(u16, u16)>),
    /// Full 65,536-bit dense bitset (8 KiB).
    Dense(Box<[u64; BITMAP_WORDS]>),
    /// All 65,536 bits set (O(1) memory and O(1) time).
    Full,
}

impl ContainerAcc {
    fn new_sparse() -> Self {
        Self::Sparse {
            values: Vec::new(),
            sorted: true,
        }
    }

    #[inline]
    fn push_value(&mut self, v: u16) {
        match self {
            Self::Full => {}
            Self::Dense(bits) => {
                bits[(v >> 6) as usize] |= 1u64 << (v & 63);
            }
            Self::Runs(_) => {
                self.fill_range_inclusive(v, v);
            }
            Self::Sparse { values, sorted } => {
                if let Some(&last) = values.last() {
                    if v == last {
                        return;
                    }
                    if v < last {
                        *sorted = false;
                    }
                }
                if values.len() >= ARRAY_LIMIT as usize {
                    if !*sorted {
                        values.sort_unstable();
                        values.dedup();
                        *sorted = true;
                    }
                    if values.len() < ARRAY_LIMIT as usize {
                        // Deduplication freed space; re-insert `v`.
                        if values.binary_search(&v).is_err() {
                            values.push(v);
                            *sorted = false;
                        }
                        return;
                    }
                    if let Some(mut runs) =
                        extract_sparse_inclusive_runs_capped(values, MAX_OUT_OF_ORDER_ACC_RUNS)
                        && merge_run_into_sorted(&mut runs, v, v)
                    {
                        if runs.len() == 1 && runs[0] == (0, u16::MAX) {
                            *self = Self::Full;
                        } else if runs.len() <= MAX_BITMAP_BENEFICIAL_RUNS as usize {
                            *self = Self::Runs(runs);
                        } else {
                            let mut bits = Box::new([0u64; BITMAP_WORDS]);
                            for &(r_lo, r_hi) in &runs {
                                set_bit_range_words(
                                    &mut bits[..],
                                    usize::from(r_lo),
                                    usize::from(r_hi) + 1,
                                );
                            }
                            *self = Self::Dense(bits);
                        }
                        return;
                    }
                    let mut bits = Box::new([0u64; BITMAP_WORDS]);
                    for &old in values.iter() {
                        bits[(old >> 6) as usize] |= 1u64 << (old & 63);
                    }
                    bits[(v >> 6) as usize] |= 1u64 << (v & 63);
                    *self = Self::Dense(bits);
                } else {
                    values.push(v);
                }
            }
        }
    }

    fn as_dense_mut(&mut self) -> Option<&mut [u64; BITMAP_WORDS]> {
        match self {
            Self::Full => None,
            Self::Dense(bits) => Some(bits),
            Self::Runs(runs) => {
                let mut bits = Box::new([0u64; BITMAP_WORDS]);
                for &(lo, hi) in runs.iter() {
                    set_bit_range_words(&mut bits[..], usize::from(lo), usize::from(hi) + 1);
                }
                *self = Self::Dense(bits);
                match self {
                    Self::Dense(bits) => Some(bits),
                    _ => unreachable!(),
                }
            }
            Self::Sparse { values, .. } => {
                let mut bits = Box::new([0u64; BITMAP_WORDS]);
                for &old in values.iter() {
                    bits[(old >> 6) as usize] |= 1u64 << (old & 63);
                }
                *self = Self::Dense(bits);
                match self {
                    Self::Dense(bits) => Some(bits),
                    _ => unreachable!(),
                }
            }
        }
    }

    /// Set all bits in inclusive range `lo..=hi`.
    fn fill_range_inclusive(&mut self, lo: u16, hi: u16) {
        if lo == 0 && hi == u16::MAX {
            *self = Self::Full;
            return;
        }
        match self {
            Self::Full => {}
            Self::Dense(bits) => {
                set_bit_range_words(&mut bits[..], usize::from(lo), usize::from(hi) + 1);
            }
            Self::Runs(runs) => {
                let merged = merge_run_into_sorted(runs, lo, hi);
                if merged {
                    if runs.len() == 1 && runs[0] == (0, u16::MAX) {
                        *self = Self::Full;
                        return;
                    }
                    if runs.len() <= MAX_BITMAP_BENEFICIAL_RUNS as usize {
                        return;
                    }
                }
                if let Some(bits) = self.as_dense_mut() {
                    set_bit_range_words(&mut bits[..], usize::from(lo), usize::from(hi) + 1);
                }
            }
            Self::Sparse { values, sorted } => {
                if values.is_empty() {
                    let len = u32::from(hi) - u32::from(lo) + 1;
                    if len >= 4 {
                        *self = Self::Runs(vec![(lo, hi)]);
                    } else {
                        for v in lo..=hi {
                            values.push(v);
                        }
                    }
                    return;
                }
                let len = u32::from(hi) - u32::from(lo) + 1;
                if len <= 64 && values.len() + len as usize <= ARRAY_LIMIT as usize {
                    for v in lo..=hi {
                        self.push_value(v);
                    }
                    return;
                }
                if !*sorted {
                    values.sort_unstable();
                    values.dedup();
                    *sorted = true;
                }
                if let Some(mut runs) =
                    extract_sparse_inclusive_runs_capped(values, MAX_OUT_OF_ORDER_ACC_RUNS)
                    && merge_run_into_sorted(&mut runs, lo, hi)
                {
                    if runs.len() == 1 && runs[0] == (0, u16::MAX) {
                        *self = Self::Full;
                    } else if runs.len() <= MAX_BITMAP_BENEFICIAL_RUNS as usize {
                        *self = Self::Runs(runs);
                    } else {
                        let mut bits = Box::new([0u64; BITMAP_WORDS]);
                        for &(r_lo, r_hi) in &runs {
                            set_bit_range_words(
                                &mut bits[..],
                                usize::from(r_lo),
                                usize::from(r_hi) + 1,
                            );
                        }
                        *self = Self::Dense(bits);
                    }
                    return;
                }
                if let Some(bits) = self.as_dense_mut() {
                    set_bit_range_words(&mut bits[..], usize::from(lo), usize::from(hi) + 1);
                }
            }
        }
    }
}

/// Convert a strictly ascending deduplicated `u16` slice into inclusive `(start, end)`
/// runs, returning `None` if it has more than `max_runs` runs.
fn extract_sparse_inclusive_runs_capped(
    values: &[u16],
    max_runs: usize,
) -> Option<Vec<(u16, u16)>> {
    if values.is_empty() || max_runs == 0 {
        return None;
    }
    let mut runs = Vec::new();
    let mut start = values[0];
    let mut prev = values[0];
    for &v in &values[1..] {
        if v == prev + 1 {
            prev = v;
        } else {
            runs.push((start, prev));
            if runs.len() >= max_runs {
                return None;
            }
            start = v;
            prev = v;
        }
    }
    runs.push((start, prev));
    Some(runs)
}

enum FinalContainer {
    Array(u16, Vec<u16>),
    Bitmap(u16, u32, Box<[u64; BITMAP_WORDS]>),
    /// Canonical Run container (`1 <= runs.len() <= 2047`, strictly non-overlapping
    /// and non-adjacent). Stores `(key, card, runs)` where each run is
    /// `(start, len_minus_1)`.
    Run(u16, u32, Vec<(u16, u16)>),
    FullRun(u16),
}

/// Maximum number of runs for which a Roaring `Run` container (`2 + 4 * runs` bytes)
/// is strictly smaller than an 8 KiB `Bitmap` container (`8192` bytes).
const MAX_BITMAP_BENEFICIAL_RUNS: u32 = 2047;

/// Count contiguous 1-bit runs in a 65,536-bit container, returning `None` as soon
/// as the count exceeds `max_runs`.
///
/// For scattered bitmaps (e.g. 60% random hits), this exits early after a small
/// prefix of words.
#[inline]
fn count_dense_runs_capped(bits: &[u64; BITMAP_WORDS], max_runs: u32) -> Option<usize> {
    if max_runs == 0 {
        return None;
    }
    let mut runs = 0u32;
    let mut prev_msb = 0u64;
    for &w in bits.iter() {
        let starts = w & !((w << 1) | prev_msb);
        runs += starts.count_ones();
        if runs > max_runs {
            return None;
        }
        prev_msb = w >> 63;
    }
    Some(runs as usize)
}

/// Extract all maximal contiguous 1-bit runs from a 65,536-bit container as
/// `(start, len_minus_1)` pairs suitable for portable Roaring `Run` encoding.
fn extract_dense_runs(bits: &[u64; BITMAP_WORDS], expected_runs: usize) -> Vec<(u16, u16)> {
    let mut runs = Vec::with_capacity(expected_runs);
    let mut in_run = false;
    let mut run_start = 0u32;

    for (w_idx, &word) in bits.iter().enumerate() {
        let base = (w_idx as u32) << 6;
        if word == 0 {
            if in_run {
                let end = base - 1;
                runs.push((run_start as u16, (end - run_start) as u16));
                in_run = false;
            }
            continue;
        }
        if word == u64::MAX {
            if !in_run {
                run_start = base;
                in_run = true;
            }
            continue;
        }
        let mut pos = 0u32;
        let mut rem = word;
        while pos < 64 {
            if in_run {
                let ones = rem.trailing_ones().min(64 - pos);
                pos += ones;
                if pos == 64 {
                    break;
                }
                let end = base + pos - 1;
                runs.push((run_start as u16, (end - run_start) as u16));
                in_run = false;
                rem >>= ones;
            } else {
                let zeros = rem.trailing_zeros().min(64 - pos);
                pos += zeros;
                if pos == 64 {
                    break;
                }
                run_start = base + pos;
                in_run = true;
                rem >>= zeros;
            }
        }
    }
    if in_run {
        let end = (CONTAINER_SPAN - 1) as u32;
        runs.push((run_start as u16, (end - run_start) as u16));
    }
    debug_assert_eq!(runs.len(), expected_runs);
    runs
}

/// Convert a strictly ascending deduplicated sparse `u16` slice into a canonical
/// `Run` representation if `2 + 4 * runs < 2 * values.len()`.
fn extract_sparse_runs_if_smaller(values: &[u16], max_runs: u32) -> Option<Vec<(u16, u16)>> {
    if values.is_empty() || max_runs == 0 {
        return None;
    }
    let mut runs = 1u32;
    for w in values.windows(2) {
        if w[1] != w[0] + 1 {
            runs += 1;
            if runs > max_runs {
                return None;
            }
        }
    }
    let mut out = Vec::with_capacity(runs as usize);
    let mut start = values[0];
    let mut prev = values[0];
    for &v in &values[1..] {
        if v == prev + 1 {
            prev = v;
        } else {
            out.push((start, prev - start));
            start = v;
            prev = v;
        }
    }
    out.push((start, prev - start));
    debug_assert_eq!(out.len(), runs as usize);
    Some(out)
}

/// Strictly monotonic (union-only) container-level builder for 64-bit
/// [`RowAddrTreeMap`] outputs.
///
/// By disallowing cross-fragment deletion/removal on the shared accumulator,
/// a stable row ID that is deleted in Fragment A and live in Fragment B
/// (e.g., after `merge_insert` / `update`) can never be accidentally cleared.
#[derive(Default)]
pub struct RowIdMapBuilder {
    /// Keyed by 48-bit `container_id = row_id >> 16`, so iteration order is
    /// strictly ascending by `(high_32, key_16)`.
    containers: BTreeMap<u64, ContainerAcc>,
}

impl RowIdMapBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    #[cfg(test)]
    pub fn dense_container_count(&self) -> usize {
        self.containers
            .values()
            .filter(|c| matches!(c, ContainerAcc::Dense(_)))
            .count()
    }

    #[inline]
    pub fn push_id(&mut self, id: u64) {
        let cid = id >> 16;
        let lo = (id & 0xFFFF) as u16;
        self.containers
            .entry(cid)
            .or_insert_with(ContainerAcc::new_sparse)
            .push_value(lo);
    }

    /// Insert all row IDs in `range` (`start..end`).
    pub fn add_range(&mut self, range: Range<u64>) {
        if range.is_empty() {
            return;
        }
        self.add_range_inclusive(range.start, range.end - 1);
    }

    /// Insert all row IDs in inclusive `start..=end` (supports `end == u64::MAX`).
    pub fn add_range_inclusive(&mut self, start: u64, end: u64) {
        if start > end {
            return;
        }
        let first_cid = start >> 16;
        let last_cid = end >> 16;
        let first_lo = (start & 0xFFFF) as u16;
        let last_lo = (end & 0xFFFF) as u16;
        if first_cid == last_cid {
            self.containers
                .entry(first_cid)
                .or_insert_with(ContainerAcc::new_sparse)
                .fill_range_inclusive(first_lo, last_lo);
            return;
        }
        self.containers
            .entry(first_cid)
            .or_insert_with(ContainerAcc::new_sparse)
            .fill_range_inclusive(first_lo, u16::MAX);
        for cid in (first_cid + 1)..last_cid {
            self.containers.insert(cid, ContainerAcc::Full);
        }
        self.containers
            .entry(last_cid)
            .or_insert_with(ContainerAcc::new_sparse)
            .fill_range_inclusive(0, last_lo);
    }

    #[inline]
    fn or_word_at(&mut self, dst_pos: u64, word: u64) {
        if word == 0 {
            return;
        }
        let cid = dst_pos >> 16;
        let bit_in_c = (dst_pos & 0xFFFF) as usize;
        let w_idx = bit_in_c >> 6;
        let bit_shift = (bit_in_c & 63) as u32;
        let lo_part = word << bit_shift;
        let hi_part = if bit_shift == 0 {
            0
        } else {
            word >> (64 - bit_shift)
        };
        if lo_part != 0
            && let Some(bits) = self
                .containers
                .entry(cid)
                .or_insert_with(ContainerAcc::new_sparse)
                .as_dense_mut()
        {
            bits[w_idx] |= lo_part;
        }
        if hi_part != 0 {
            if w_idx + 1 < BITMAP_WORDS {
                if let Some(bits) = self
                    .containers
                    .entry(cid)
                    .or_insert_with(ContainerAcc::new_sparse)
                    .as_dense_mut()
                {
                    bits[w_idx + 1] |= hi_part;
                }
            } else if let Some(bits) = self
                .containers
                .entry(cid + 1)
                .or_insert_with(ContainerAcc::new_sparse)
                .as_dense_mut()
            {
                bits[0] |= hi_part;
            }
        }
    }

    /// Translate every offset `p` in `portable` falling inside `[seg_start, seg_end)`
    /// to `base_id + (p - seg_start)` and union into `self`.
    ///
    /// Anchors strictly at `clipped_start >= seg_start` so `base_id < seg_start`
    /// can never underflow `u64`.
    pub fn add_shifted_portable(
        &mut self,
        portable: &PortableRoaring<'_>,
        orig_bitmap: &RoaringBitmap,
        seg_start: u64,
        seg_end: u64,
        base_id: u64,
    ) {
        let mut cursor = 0usize;
        self.add_shifted_portable_from(
            portable,
            orig_bitmap,
            seg_start,
            seg_end,
            base_id,
            &mut cursor,
        );
    }

    /// Monotonic-cursor variant of [`Self::add_shifted_portable`].
    ///
    /// Callers traversing ascending `[seg_start, seg_end)` intervals (e.g.
    /// fragmented `Range` segments or `HoleRuns::present_ranges()` inside
    /// `U64Segment::Ranges`) pass a shared `container_cursor` to avoid repeated
    /// binary searches on `portable.containers` — including when many small
    /// segments fall inside the same 65,536-row Roaring container.
    pub fn add_shifted_portable_from(
        &mut self,
        portable: &PortableRoaring<'_>,
        orig_bitmap: &RoaringBitmap,
        seg_start: u64,
        seg_end: u64,
        base_id: u64,
        container_cursor: &mut usize,
    ) {
        if seg_start >= seg_end || portable.containers.is_empty() {
            return;
        }
        let first_key = (seg_start >> 16) as u16;
        let last_key = ((seg_end - 1) >> 16) as u16;

        let containers = &portable.containers;
        let mut start_idx = (*container_cursor).min(containers.len());
        if start_idx > 0 && containers.get(start_idx).is_none_or(|c| c.key > first_key) {
            start_idx = containers.partition_point(|c| c.key < first_key);
        } else if start_idx < containers.len() && containers[start_idx].key < first_key {
            start_idx += 1;
            if start_idx < containers.len() && containers[start_idx].key < first_key {
                start_idx += containers[start_idx..].partition_point(|c| c.key < first_key);
            }
        }
        *container_cursor = start_idx;

        for (offset, c) in containers[start_idx..].iter().enumerate() {
            if c.key > last_key {
                break;
            }
            if c.key < last_key {
                *container_cursor = start_idx + offset + 1;
            }
            let c_start = u64::from(c.key) << 16;
            let c_end = c_start + CONTAINER_SPAN;
            let clipped_start = c_start.max(seg_start);
            let clipped_end = c_end.min(seg_end);
            if clipped_start >= clipped_end {
                continue;
            }
            let lo = clipped_start - c_start; // 0..65536
            let hi = clipped_end - c_start; // 1..=65536

            if c.is_run {
                let num_runs = usize::from(read_u16_le(portable.bytes, c.data_offset));
                let mut pos = c.data_offset + 2;
                for _ in 0..num_runs {
                    let r_start = u64::from(read_u16_le(portable.bytes, pos));
                    let r_len = u64::from(read_u16_le(portable.bytes, pos + 2)) + 1;
                    pos += 4;
                    let r_end = r_start + r_len;
                    let s = r_start.max(lo);
                    let e = r_end.min(hi);
                    if s < e {
                        let dst_start = base_id + (c_start + s - seg_start);
                        let dst_end_inc = base_id + (c_start + (e - 1) - seg_start);
                        self.add_range_inclusive(dst_start, dst_end_inc);
                    }
                }
            } else if c.card == ARRAY_LIMIT {
                // Exact-4096 guard against non-canonical Store::Bitmap from `from_lsb0_bytes`.
                let range_lo = clipped_start as u32;
                let range_hi = (clipped_end - 1) as u32;
                for p in orig_bitmap.range(range_lo..=range_hi) {
                    let id = base_id + (u64::from(p) - seg_start);
                    self.push_id(id);
                }
            } else if c.card < ARRAY_LIMIT {
                // Sorted u16 array container. Binary-search `[lo, hi)` using u64 comparison
                // (never cast `hi == 65536` to u16).
                let count = c.card as usize;
                let base_off = c.data_offset;
                let mut a_lo = 0usize;
                let mut a_hi = count;
                if lo > 0 {
                    let lo_u16 = lo as u16;
                    while a_lo < a_hi {
                        let mid = a_lo + (a_hi - a_lo) / 2;
                        if read_u16_le(portable.bytes, base_off + mid * 2) < lo_u16 {
                            a_lo = mid + 1;
                        } else {
                            a_hi = mid;
                        }
                    }
                }
                let mut idx = a_lo;
                // Cache destination container across consecutive shifted values
                // (at most 2 destination containers per source container).
                while idx < count {
                    let val = read_u16_le(portable.bytes, base_off + idx * 2);
                    if u64::from(val) >= hi {
                        break;
                    }
                    let id = base_id + (c_start + u64::from(val) - seg_start);
                    let cid = id >> 16;
                    let acc = self
                        .containers
                        .entry(cid)
                        .or_insert_with(ContainerAcc::new_sparse);
                    acc.push_value((id & 0xFFFF) as u16);
                    idx += 1;
                    while idx < count {
                        let next_val = read_u16_le(portable.bytes, base_off + idx * 2);
                        if u64::from(next_val) >= hi {
                            break;
                        }
                        let next_id = base_id + (c_start + u64::from(next_val) - seg_start);
                        if (next_id >> 16) != cid {
                            break;
                        }
                        acc.push_value((next_id & 0xFFFF) as u16);
                        idx += 1;
                    }
                }
            } else {
                // Dense Bitmap container (1024 u64 words).
                let w_first = (lo >> 6) as usize;
                let w_last = ((hi - 1) >> 6) as usize;
                let hi_rem = (hi & 63) as u32;
                let tail_mask = if hi_rem == 0 {
                    !0u64
                } else {
                    (1u64 << hi_rem) - 1
                };
                let src_base = c.data_offset;

                // Handle unaligned leading partial word so all remaining words satisfy
                // `c_start + 64 * w >= seg_start` unconditionally (zero u64 underflow).
                let w_start = if (lo & 63) != 0 {
                    let lo_rem = (lo & 63) as u32;
                    let mut w =
                        read_u64_le(portable.bytes, src_base + w_first * 8) & (!0u64 << lo_rem);
                    if w_first == w_last {
                        w &= tail_mask;
                    }
                    let shifted = w >> lo_rem;
                    let dst_pos = base_id + (clipped_start - seg_start);
                    self.or_word_at(dst_pos, shifted);
                    if w_first == w_last {
                        continue;
                    }
                    w_first + 1
                } else {
                    w_first
                };

                let num_words = w_last - w_start + 1;
                let first_dst_pos = base_id + (c_start + (w_start as u64) * 64 - seg_start);
                let cid0 = first_dst_pos >> 16;
                let dst_w0 = ((first_dst_pos & 0xFFFF) >> 6) as usize;
                let bit_shift = (first_dst_pos & 63) as u32;
                let first_part = (BITMAP_WORDS - dst_w0).min(num_words);

                let mut carry = 0u64;
                if bit_shift == 0 {
                    if let Some(bits0) = self
                        .containers
                        .entry(cid0)
                        .or_insert_with(ContainerAcc::new_sparse)
                        .as_dense_mut()
                    {
                        for i in 0..first_part {
                            let w_idx = w_start + i;
                            let mut raw = read_u64_le(portable.bytes, src_base + w_idx * 8);
                            if w_idx == w_last {
                                raw &= tail_mask;
                            }
                            bits0[dst_w0 + i] |= raw;
                        }
                    }
                    if first_part < num_words
                        && let Some(bits1) = self
                            .containers
                            .entry(cid0 + 1)
                            .or_insert_with(ContainerAcc::new_sparse)
                            .as_dense_mut()
                    {
                        for i in first_part..num_words {
                            let w_idx = w_start + i;
                            let mut raw = read_u64_le(portable.bytes, src_base + w_idx * 8);
                            if w_idx == w_last {
                                raw &= tail_mask;
                            }
                            bits1[i - first_part] |= raw;
                        }
                    }
                } else {
                    let inv_shift = 64 - bit_shift;
                    {
                        let acc0 = self
                            .containers
                            .entry(cid0)
                            .or_insert_with(ContainerAcc::new_sparse);
                        if let Some(bits0) = acc0.as_dense_mut() {
                            for i in 0..first_part {
                                let w_idx = w_start + i;
                                let mut raw = read_u64_le(portable.bytes, src_base + w_idx * 8);
                                if w_idx == w_last {
                                    raw &= tail_mask;
                                }
                                bits0[dst_w0 + i] |= (raw << bit_shift) | carry;
                                carry = raw >> inv_shift;
                            }
                        } else {
                            // Container 0 is already Full; still compute carry out of the last
                            // word of the first part so container 1 gets its spilled high bits.
                            let last_first = w_start + first_part - 1;
                            let mut raw = read_u64_le(portable.bytes, src_base + last_first * 8);
                            if last_first == w_last {
                                raw &= tail_mask;
                            }
                            carry = raw >> inv_shift;
                        }
                    }
                    if first_part < num_words {
                        if let Some(bits1) = self
                            .containers
                            .entry(cid0 + 1)
                            .or_insert_with(ContainerAcc::new_sparse)
                            .as_dense_mut()
                        {
                            for i in first_part..num_words {
                                let w_idx = w_start + i;
                                let mut raw = read_u64_le(portable.bytes, src_base + w_idx * 8);
                                if w_idx == w_last {
                                    raw &= tail_mask;
                                }
                                bits1[i - first_part] |= (raw << bit_shift) | carry;
                                carry = raw >> inv_shift;
                            }
                            if carry != 0 {
                                // Since num_words <= 1024 and dst_w0 + first_part == 1024,
                                // `num_words - first_part <= dst_w0 < 1024`, so this index
                                // is always strictly within `bits1[0..1024]`.
                                bits1[num_words - first_part] |= carry;
                            }
                        }
                    } else if carry != 0 {
                        // All words fit in `cid0`, but the last word's shifted bits
                        // carried into `dst_w0 + first_part` (either in `cid0` or `cid0 + 1`).
                        let next_w = dst_w0 + first_part;
                        if next_w < BITMAP_WORDS {
                            if let Some(bits0) = self
                                .containers
                                .entry(cid0)
                                .or_insert_with(ContainerAcc::new_sparse)
                                .as_dense_mut()
                            {
                                bits0[next_w] |= carry;
                            }
                        } else if let Some(bits1) = self
                            .containers
                            .entry(cid0 + 1)
                            .or_insert_with(ContainerAcc::new_sparse)
                            .as_dense_mut()
                        {
                            bits1[0] |= carry;
                        }
                    }
                }
            }
        }
    }

    /// Add all live row IDs from a `RowIdSequence`, excluding any offset listed
    /// in `deletion_vector`. Out-of-bounds deletion offsets are ignored.
    ///
    /// Strictly union-only: deletions are filtered per-fragment before emitting
    /// any IDs into `self`.
    pub fn add_full_sequence_excluding_deletions(
        &mut self,
        sequence: &RowIdSequence,
        deletion_vector: Option<&DeletionVector>,
        scratch: &mut Vec<u8>,
    ) {
        let dv = deletion_vector.filter(|dv| !dv.is_empty());
        // Prepare sorted deletions once if the deletion vector is a small Set
        // (for Bitmap we query ranges directly in O(log containers)).
        let sorted_set_deletes: Option<Vec<u32>> = match dv {
            Some(DeletionVector::Set(set)) => {
                let mut v: Vec<u32> = set.iter().copied().collect();
                v.sort_unstable();
                Some(v)
            }
            _ => None,
        };

        let mut seg_start: u64 = 0;
        for segment in sequence.segments() {
            let seg_len = segment.len() as u64;
            if seg_len == 0 {
                continue;
            }
            let seg_end = seg_start + seg_len;
            match segment {
                U64Segment::Range(range) => {
                    self.add_range_excluding_deletions(
                        range.clone(),
                        seg_start,
                        seg_end,
                        dv,
                        sorted_set_deletes.as_deref(),
                        scratch,
                    );
                }
                U64Segment::Ranges { range, runs } => {
                    let mut run_pos = seg_start;
                    for present in runs.present_ranges() {
                        let run_len = u64::from(present.end - present.start);
                        let run_end = run_pos + run_len;
                        let id_start = range.start + u64::from(present.start);
                        let id_end = range.start + u64::from(present.end);
                        self.add_range_excluding_deletions(
                            id_start..id_end,
                            run_pos,
                            run_end,
                            dv,
                            sorted_set_deletes.as_deref(),
                            scratch,
                        );
                        run_pos = run_end;
                    }
                    debug_assert_eq!(run_pos, seg_end);
                }
                other => {
                    self.add_non_range_segment_excluding_deletions(
                        other,
                        seg_start,
                        seg_end,
                        dv,
                        sorted_set_deletes.as_deref(),
                    );
                }
            }
            seg_start = seg_end;
        }
    }

    fn add_range_excluding_deletions(
        &mut self,
        range: Range<u64>,
        seg_start: u64,
        seg_end: u64,
        dv: Option<&DeletionVector>,
        sorted_set_deletes: Option<&[u32]>,
        scratch: &mut Vec<u8>,
    ) {
        let Some(dv) = dv else {
            self.add_range(range);
            return;
        };
        match dv {
            DeletionVector::NoDeletions => self.add_range(range),
            DeletionVector::Set(_) => {
                let dels = sorted_set_deletes.expect("sorted set prepared above");
                let start_idx = dels.partition_point(|&d| u64::from(d) < seg_start);
                let mut cursor = seg_start;
                for &d in &dels[start_idx..] {
                    let d_u64 = u64::from(d);
                    if d_u64 >= seg_end {
                        break;
                    }
                    if d_u64 > cursor {
                        self.add_range(
                            (range.start + (cursor - seg_start))
                                ..(range.start + (d_u64 - seg_start)),
                        );
                    }
                    cursor = d_u64 + 1;
                }
                if cursor < seg_end {
                    self.add_range(
                        (range.start + (cursor - seg_start))..(range.start + (seg_end - seg_start)),
                    );
                }
            }
            DeletionVector::Bitmap(dv_bm) => {
                let lo_u32 = seg_start as u32;
                let hi_u32 = (seg_end - 1) as u32;
                let del_count = dv_bm.range_cardinality(lo_u32..=hi_u32);
                if del_count == 0 {
                    self.add_range(range);
                } else if del_count == seg_end - seg_start {
                    // Entire segment deleted.
                } else if del_count <= u64::from(ARRAY_LIMIT) {
                    let mut cursor = seg_start;
                    for d in dv_bm.range(lo_u32..=hi_u32) {
                        let d_u64 = u64::from(d);
                        if d_u64 > cursor {
                            self.add_range(
                                (range.start + (cursor - seg_start))
                                    ..(range.start + (d_u64 - seg_start)),
                            );
                        }
                        cursor = d_u64 + 1;
                    }
                    if cursor < seg_end {
                        self.add_range(
                            (range.start + (cursor - seg_start))
                                ..(range.start + (seg_end - seg_start)),
                        );
                    }
                } else {
                    // Dense deletions: subtract via Roaring container SIMD and shift.
                    let mut live = RoaringBitmap::new();
                    live.insert_range(lo_u32..=hi_u32);
                    live -= dv_bm;
                    if !live.is_empty() {
                        let portable = PortableRoaring::parse(&live, scratch);
                        self.add_shifted_portable(
                            &portable,
                            &live,
                            seg_start,
                            seg_end,
                            range.start,
                        );
                    }
                }
            }
        }
    }

    fn add_non_range_segment_excluding_deletions(
        &mut self,
        segment: &U64Segment,
        seg_start: u64,
        seg_end: u64,
        dv: Option<&DeletionVector>,
        sorted_set_deletes: Option<&[u32]>,
    ) {
        let Some(dv) = dv else {
            // Fast zero-deletion path matching public `U64Segment` variants directly
            // (preserving `u64::MAX` in `SortedArray`/`Array`).
            match segment {
                U64Segment::Range(range) => self.add_range(range.clone()),
                U64Segment::Ranges { range, runs } => {
                    for present in runs.present_ranges() {
                        self.add_range(
                            (range.start + u64::from(present.start))
                                ..(range.start + u64::from(present.end)),
                        );
                    }
                }
                U64Segment::RangeWithHoles { range, holes } => {
                    let mut cur = range.start;
                    for hole in holes.iter() {
                        if hole > cur {
                            self.add_range(cur..hole);
                        }
                        cur = hole.saturating_add(1);
                    }
                    if cur < range.end {
                        self.add_range(cur..range.end);
                    }
                }
                U64Segment::RangeWithBitmap { range, bitmap } => {
                    // Walk set-bit runs word-by-word directly from `bitmap.data`.
                    let len = bitmap.len();
                    let bytes = bitmap.data.as_slice();
                    let mut bit = 0usize;
                    while bit < len {
                        // Find next set bit.
                        while bit < len {
                            let w_off = (bit >> 6) * 8;
                            let word = read_tail_word_le(bytes, w_off);
                            let rest = word >> (bit & 63);
                            if rest == 0 {
                                bit = ((bit >> 6) + 1) << 6;
                            } else {
                                bit = (bit + rest.trailing_zeros() as usize).min(len);
                                break;
                            }
                        }
                        if bit >= len {
                            break;
                        }
                        let run_start = bit;
                        // Find next cleared bit.
                        while bit < len {
                            let w_off = (bit >> 6) * 8;
                            let word = read_tail_word_le(bytes, w_off);
                            let rest = (!word) >> (bit & 63);
                            if rest == 0 {
                                bit = ((bit >> 6) + 1) << 6;
                            } else {
                                bit = (bit + rest.trailing_zeros() as usize).min(len);
                                break;
                            }
                        }
                        self.add_range(
                            (range.start + run_start as u64)..(range.start + bit as u64),
                        );
                    }
                }
                U64Segment::SortedArray(array) | U64Segment::Array(array) => {
                    self.extend_coalesced(array.iter());
                }
            }
            return;
        };

        // Deletions present on a non-Range segment: walk `segment.iter()` in
        // lockstep with sorted deleted offsets in `[seg_start, seg_end)`,
        // coalescing contiguous surviving IDs into ranges so compact
        // `ContainerAcc::Runs` representation is preserved.
        match dv {
            DeletionVector::NoDeletions => {
                self.add_non_range_segment_excluding_deletions(
                    segment, seg_start, seg_end, None, None,
                );
            }
            DeletionVector::Set(_) => {
                let dels = sorted_set_deletes.expect("sorted set prepared above");
                let mut del_idx = dels.partition_point(|&d| u64::from(d) < seg_start);
                let mut pending: Option<(u64, u64)> = None;
                for (local_off, id) in segment.iter().enumerate() {
                    let phys = seg_start + local_off as u64;
                    while del_idx < dels.len() && u64::from(dels[del_idx]) < phys {
                        del_idx += 1;
                    }
                    if del_idx < dels.len() && u64::from(dels[del_idx]) == phys {
                        del_idx += 1;
                        continue;
                    }
                    self.push_coalesced(&mut pending, id);
                }
                if let Some((start, end)) = pending {
                    self.add_range_inclusive(start, end);
                }
            }
            DeletionVector::Bitmap(dv_bm) => {
                let lo_u32 = seg_start as u32;
                let hi_u32 = (seg_end - 1) as u32;
                if dv_bm.range_cardinality(lo_u32..=hi_u32) == 0 {
                    self.add_non_range_segment_excluding_deletions(
                        segment, seg_start, seg_end, None, None,
                    );
                    return;
                }
                let mut del_iter = dv_bm.range(lo_u32..=hi_u32).peekable();
                let mut pending: Option<(u64, u64)> = None;
                for (local_off, id) in segment.iter().enumerate() {
                    let phys = (seg_start + local_off as u64) as u32;
                    if del_iter.peek() == Some(&phys) {
                        del_iter.next();
                        continue;
                    }
                    self.push_coalesced(&mut pending, id);
                }
                if let Some((start, end)) = pending {
                    self.add_range_inclusive(start, end);
                }
            }
        }
    }

    #[inline]
    fn push_coalesced(&mut self, pending: &mut Option<(u64, u64)>, id: u64) {
        match *pending {
            Some((start, end)) if end < u64::MAX && id == end + 1 => {
                *pending = Some((start, id));
            }
            Some((_, end)) if id == end => {}
            Some((start, end)) => {
                self.add_range_inclusive(start, end);
                *pending = Some((id, id));
            }
            None => {
                *pending = Some((id, id));
            }
        }
    }

    fn extend_coalesced<I: IntoIterator<Item = u64>>(&mut self, ids: I) {
        let mut pending: Option<(u64, u64)> = None;
        for id in ids {
            self.push_coalesced(&mut pending, id);
        }
        if let Some((start, end)) = pending {
            self.add_range_inclusive(start, end);
        }
    }

    /// Finalize accumulated containers into a canonical [`RowAddrTreeMap`].
    ///
    /// Never emits empty bitmaps or `RowAddrSelection::Full` markers.
    pub fn finish(self, scratch: &mut Vec<u8>) -> RowAddrTreeMap {
        let mut out = RowAddrTreeMap::new();
        let mut iter = self.containers.into_iter().peekable();
        let mut group: Vec<FinalContainer> = Vec::new();

        while let Some(&(first_cid, _)) = iter.peek() {
            let high = (first_cid >> 16) as u32;
            group.clear();

            while let Some(&(cid, _)) = iter.peek() {
                if (cid >> 16) as u32 != high {
                    break;
                }
                let (cid, acc) = iter.next().unwrap();
                let key = (cid & 0xFFFF) as u16;
                match acc {
                    ContainerAcc::Full => group.push(FinalContainer::FullRun(key)),
                    ContainerAcc::Runs(runs) => {
                        if runs.is_empty() {
                            continue;
                        }
                        if runs.len() == 1 && runs[0] == (0, u16::MAX) {
                            group.push(FinalContainer::FullRun(key));
                            continue;
                        }
                        let card: u32 = runs
                            .iter()
                            .map(|&(s, e)| u32::from(e) - u32::from(s) + 1)
                            .sum();
                        let run_bytes = 2 + runs.len() * 4;
                        if card <= ARRAY_LIMIT && run_bytes >= (card as usize) * 2 {
                            let mut values = Vec::with_capacity(card as usize);
                            for (s, e) in runs {
                                values.extend(s..=e);
                            }
                            group.push(FinalContainer::Array(key, values));
                        } else {
                            let encoded_runs: Vec<(u16, u16)> =
                                runs.into_iter().map(|(s, e)| (s, e - s)).collect();
                            group.push(FinalContainer::Run(key, card, encoded_runs));
                        }
                    }
                    ContainerAcc::Sparse { mut values, sorted } => {
                        if !sorted {
                            values.sort_unstable();
                            values.dedup();
                        }
                        if values.is_empty() {
                            continue;
                        }
                        let card = values.len() as u32;
                        debug_assert!(card <= ARRAY_LIMIT);
                        let max_runs = card.saturating_sub(2) / 2;
                        if let Some(runs) = extract_sparse_runs_if_smaller(&values, max_runs) {
                            group.push(FinalContainer::Run(key, card, runs));
                        } else {
                            group.push(FinalContainer::Array(key, values));
                        }
                    }
                    ContainerAcc::Dense(bits) => {
                        let card: u32 = bits.iter().map(|w| w.count_ones()).sum();
                        if card == 0 {
                            continue;
                        } else if card == CONTAINER_SPAN as u32 {
                            group.push(FinalContainer::FullRun(key));
                        } else {
                            let max_runs = if card > ARRAY_LIMIT {
                                MAX_BITMAP_BENEFICIAL_RUNS
                            } else {
                                card.saturating_sub(2) / 2
                            };
                            if let Some(num_runs) = count_dense_runs_capped(&bits, max_runs) {
                                let runs = extract_dense_runs(&bits, num_runs);
                                group.push(FinalContainer::Run(key, card, runs));
                            } else if card <= ARRAY_LIMIT {
                                let mut values = Vec::with_capacity(card as usize);
                                for (w_idx, &word) in bits.iter().enumerate() {
                                    let mut w = word;
                                    let word_base = (w_idx as u16) << 6;
                                    while w != 0 {
                                        let bit = w.trailing_zeros() as u16;
                                        values.push(word_base | bit);
                                        w &= w - 1;
                                    }
                                }
                                group.push(FinalContainer::Array(key, values));
                            } else {
                                group.push(FinalContainer::Bitmap(key, card, bits));
                            }
                        }
                    }
                }
            }

            if group.is_empty() {
                continue;
            }
            let bitmap = build_roaring_from_final(&group, scratch);
            #[cfg(debug_assertions)]
            debug_assert!(bitmap.internal_validate().is_ok());
            out.insert_bitmap(high, bitmap);
        }

        out
    }
}

#[inline]
fn read_tail_word_le(bytes: &[u8], offset: usize) -> u64 {
    if offset + 8 <= bytes.len() {
        read_u64_le(bytes, offset)
    } else {
        let mut buf = [0u8; 8];
        let rem = &bytes[offset..];
        buf[..rem.len()].copy_from_slice(rem);
        u64::from_le_bytes(buf)
    }
}

fn build_roaring_from_final(containers: &[FinalContainer], scratch: &mut Vec<u8>) -> RoaringBitmap {
    debug_assert!(!containers.is_empty());
    let size = containers.len();
    let has_run = containers
        .iter()
        .any(|c| matches!(c, FinalContainer::FullRun(_) | FinalContainer::Run(_, _, _)));
    let has_offsets = !has_run || size >= NO_OFFSET_THRESHOLD;

    let run_bitmap_bytes = if has_run { size.div_ceil(8) } else { 0 };
    let header_len = if has_run {
        4 + run_bitmap_bytes + size * 4 + if has_offsets { size * 4 } else { 0 }
    } else {
        8 + size * 8
    };
    let payload_len: usize = containers
        .iter()
        .map(|c| match c {
            FinalContainer::Array(_, vals) => vals.len() * 2,
            FinalContainer::Bitmap(_, _, _) => BITMAP_BYTES,
            FinalContainer::Run(_, _, runs) => 2 + runs.len() * 4,
            FinalContainer::FullRun(_) => 6, // num_runs(u16) + start(u16) + len_minus_1(u16)
        })
        .sum();

    scratch.clear();
    scratch.reserve(header_len + payload_len);

    if has_run {
        let cookie = u32::from(SERIAL_COOKIE) | (((size as u32) - 1) << 16);
        scratch.extend_from_slice(&cookie.to_le_bytes());
        let run_start = scratch.len();
        scratch.resize(run_start + run_bitmap_bytes, 0);
        for (i, c) in containers.iter().enumerate() {
            if matches!(c, FinalContainer::FullRun(_) | FinalContainer::Run(_, _, _)) {
                scratch[run_start + (i >> 3)] |= 1u8 << (i & 7);
            }
        }
    } else {
        scratch.extend_from_slice(&SERIAL_COOKIE_NO_RUNCONTAINER.to_le_bytes());
        scratch.extend_from_slice(&(size as u32).to_le_bytes());
    }

    // Container descriptions: (key: u16, cardinality - 1: u16).
    for c in containers {
        let (key, card_minus_1) = match c {
            FinalContainer::Array(k, vals) => (*k, (vals.len() - 1) as u16),
            FinalContainer::Bitmap(k, card, _) => (*k, (*card - 1) as u16),
            FinalContainer::Run(k, card, _) => (*k, (*card - 1) as u16),
            FinalContainer::FullRun(k) => (*k, u16::MAX),
        };
        scratch.extend_from_slice(&key.to_le_bytes());
        scratch.extend_from_slice(&card_minus_1.to_le_bytes());
    }

    // Offsets table (always present for no-run format; present iff size >= 4 for run format).
    if has_offsets {
        let mut offset = header_len as u32;
        for c in containers {
            scratch.extend_from_slice(&offset.to_le_bytes());
            offset += match c {
                FinalContainer::Array(_, vals) => (vals.len() * 2) as u32,
                FinalContainer::Bitmap(_, _, _) => BITMAP_BYTES as u32,
                FinalContainer::Run(_, _, runs) => (2 + runs.len() * 4) as u32,
                FinalContainer::FullRun(_) => 6,
            };
        }
    }

    // Container payloads.
    for c in containers {
        match c {
            FinalContainer::Array(_, vals) => {
                let start = scratch.len();
                scratch.resize(start + vals.len() * 2, 0);
                for (dst, &v) in scratch[start..]
                    .as_chunks_mut::<2>()
                    .0
                    .iter_mut()
                    .zip(vals.iter())
                {
                    *dst = v.to_le_bytes();
                }
            }
            FinalContainer::Bitmap(_, _, bits) => {
                let start = scratch.len();
                scratch.resize(start + BITMAP_BYTES, 0);
                for (dst, &w) in scratch[start..]
                    .as_chunks_mut::<8>()
                    .0
                    .iter_mut()
                    .zip(bits.iter())
                {
                    *dst = w.to_le_bytes();
                }
            }
            FinalContainer::Run(_, _, runs) => {
                scratch.extend_from_slice(&(runs.len() as u16).to_le_bytes());
                let start = scratch.len();
                scratch.resize(start + runs.len() * 4, 0);
                for (dst, &(r_start, r_len_m1)) in scratch[start..]
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .zip(runs.iter())
                {
                    dst[0..2].copy_from_slice(&r_start.to_le_bytes());
                    dst[2..4].copy_from_slice(&r_len_m1.to_le_bytes());
                }
            }
            FinalContainer::FullRun(_) => {
                scratch.extend_from_slice(&1u16.to_le_bytes());
                scratch.extend_from_slice(&0u16.to_le_bytes());
                scratch.extend_from_slice(&u16::MAX.to_le_bytes());
            }
        }
    }

    RoaringBitmap::deserialize_unchecked_from(&scratch[..])
        .expect("internally constructed portable Roaring bytes must be valid")
}

/// Remove deleted physical offsets from a fragment's selected offset bitmap.
///
/// Chooses the asymptotically faster direction between `offsets` and `dv`:
/// - `NoDeletions` / empty → borrowed untouched (`Cow::Borrowed`).
/// - `Bitmap` → container-level SIMD set difference (`offsets - dv_bm`).
/// - `Set` → if `offsets.len() <= dv_set.len()`, probes the small `offsets`
///   against `dv_set`; otherwise clones `offsets` and removes each of the
///   `dv_set.len()` deleted offsets (eliminating SipHash probes over `offsets`).
pub fn remove_deletions_from_offsets<'a>(
    offsets: &'a RoaringBitmap,
    dv: Option<&DeletionVector>,
) -> Cow<'a, RoaringBitmap> {
    let Some(dv) = dv else {
        return Cow::Borrowed(offsets);
    };
    if offsets.is_empty() || dv.is_empty() {
        return Cow::Borrowed(offsets);
    }
    match dv {
        DeletionVector::NoDeletions => Cow::Borrowed(offsets),
        DeletionVector::Bitmap(dv_bm) => Cow::Owned(offsets - dv_bm),
        DeletionVector::Set(dv_set) => {
            if offsets.len() <= dv_set.len() as u64 {
                let filtered = RoaringBitmap::from_sorted_iter(
                    offsets.iter().filter(|off| !dv_set.contains(off)),
                )
                .expect("RoaringBitmap::iter yields strictly ascending offsets");
                Cow::Owned(filtered)
            } else {
                let mut live = offsets.clone();
                for &deleted in dv_set {
                    live.remove(deleted);
                }
                Cow::Owned(live)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use lance_core::utils::deletion::DeletionVector;
    use lance_select::{RowAddrSelection, RowAddrTreeMap, RowSetOps};
    use lance_table::rowids::{RowIdSequence, segment::U64Segment};
    use roaring::RoaringBitmap;

    use super::{PortableRoaring, RowIdMapBuilder, remove_deletions_from_offsets};

    fn scalar_reference_partial(
        offsets: &RoaringBitmap,
        sequence: &RowIdSequence,
        dv: Option<&DeletionVector>,
    ) -> RowAddrTreeMap {
        let mut out = RowAddrTreeMap::new();
        for p in offsets.iter() {
            if dv.is_some_and(|d| d.contains(p)) {
                continue;
            }
            if let Some(id) = sequence.get(p as usize) {
                out.insert(id);
            }
        }
        out
    }

    fn scalar_reference_full(
        sequence: &RowIdSequence,
        dv: Option<&DeletionVector>,
    ) -> RowAddrTreeMap {
        let mut out = RowAddrTreeMap::new();
        for (p, id) in sequence.iter().enumerate() {
            if dv.is_some_and(|d| d.contains(p as u32)) {
                continue;
            }
            out.insert(id);
        }
        out
    }

    fn assert_valid_treemap(map: &RowAddrTreeMap) {
        for (_, selection) in map.iter() {
            match selection {
                RowAddrSelection::Full => panic!("row-id map must never contain Full"),
                RowAddrSelection::Partial(bm) => {
                    assert!(!bm.is_empty(), "row-id map must never contain empty bitmap");
                    bm.internal_validate().expect("RoaringBitmap must be valid");
                }
            }
        }
    }

    #[test]
    fn test_shifted_bitmap_all_bit_shifts_and_container_types() {
        // Construct a bitmap containing Array (<4096), Bitmap (>4096), and Run containers.
        let mut offsets = RoaringBitmap::new();
        // Container 0: Array (500 scattered values)
        for i in (0..50_000u32).step_by(100) {
            offsets.insert(i);
        }
        // Container 1: Bitmap (40,000 scattered values)
        for i in (0..65_536u32).filter(|x| x % 5 < 3) {
            offsets.insert(65_536 + i);
        }
        // Container 2: Run (contiguous runs, optimized)
        offsets.insert_range(131_072 + 100..131_072 + 60_000);
        // Container 3: Full container (all 65,536 bits)
        offsets.insert_range(196_608..262_144);
        offsets.optimize();

        let seq_len = 262_144u64;
        for shift in [
            0u64,
            1,
            7,
            31,
            63,
            64,
            65,
            100_000,
            65_535,
            65_536,
            (u32::MAX as u64) - 100_000, // crosses 2^32 boundary!
            u64::MAX - seq_len,          // reaches u64::MAX - 1!
        ] {
            let seq = RowIdSequence::from(shift..shift + seq_len);
            let mut scratch = Vec::new();
            let portable = PortableRoaring::parse(&offsets, &mut scratch);
            let mut builder = RowIdMapBuilder::new();
            builder.add_shifted_portable(&portable, &offsets, 0, seq_len, shift);
            let actual = builder.finish(&mut scratch);
            assert_valid_treemap(&actual);
            let expected = scalar_reference_partial(&offsets, &seq, None);
            assert_eq!(actual, expected, "mismatch for shift={shift}");
        }
    }

    #[test]
    fn test_unaligned_out_of_order_multi_range_no_underflow() {
        // Segment 0: 100_000..150_000 at physical 0..50_000
        // Segment 1: 0..20_000 at physical 50_000..70_000 (r.start < seg_start, mid-word 50_000 % 64 == 16!)
        // Segment 2: 200_000..200_017 at physical 70_000..70_017 (tiny single-word slice!)
        let mut seq = RowIdSequence::from(100_000..150_000);
        seq.extend(RowIdSequence::from(0..20_000));
        seq.extend(RowIdSequence::from(200_000..200_017));

        let mut offsets = RoaringBitmap::new();
        for i in (0..70_017u32).filter(|x| x % 3 != 1) {
            offsets.insert(i);
        }

        let mut scratch = Vec::new();
        let portable = PortableRoaring::parse(&offsets, &mut scratch);
        let mut builder = RowIdMapBuilder::new();
        let mut seg_start = 0u64;
        for seg in seq.segments() {
            let seg_len = seg.len() as u64;
            let U64Segment::Range(r) = seg else {
                unreachable!()
            };
            builder.add_shifted_portable(
                &portable,
                &offsets,
                seg_start,
                seg_start + seg_len,
                r.start,
            );
            seg_start += seg_len;
        }
        let actual = builder.finish(&mut scratch);
        assert_valid_treemap(&actual);
        let expected = scalar_reference_partial(&offsets, &seq, None);
        assert_eq!(actual, expected);
    }

    #[test]
    fn test_non_canonical_from_lsb0_bytes_4096_boundary() {
        // roaring-0.11.5 `from_lsb0_bytes` creates a non-canonical 8 KiB Store::Bitmap
        // when exactly 4,096 bits are set in a container.
        let mut raw_bytes = vec![0u8; 8192];
        for i in 0..4096usize {
            let bit = i * 16; // 4,096 evenly spaced bits in container 0
            raw_bytes[bit / 8] |= 1u8 << (bit % 8);
        }
        let bm = RoaringBitmap::from_lsb0_bytes(0, &raw_bytes);
        assert_eq!(bm.len(), 4096);

        // Verify RowIdMapBuilder handles non-canonical 4096 input and emits canonical output.
        let shift = 12_345u64;
        let seq = RowIdSequence::from(shift..shift + 65_536);
        let mut scratch = Vec::new();
        let portable = PortableRoaring::parse(&bm, &mut scratch);

        // Verify PortableRoaring::copy_into_dense_words also decodes it identically.
        let base = bm.min().unwrap() / 64 * 64;
        let num_words = (u64::from(bm.max().unwrap()) - u64::from(base)) / 64 + 1;
        let mut words = vec![0u64; num_words as usize];
        portable.copy_into_dense_words(&bm, base, &mut words);
        for row in 0..65_536u32 {
            let expected = bm.contains(row);
            let actual_bit = row
                .checked_sub(base)
                .and_then(|off| words.get((off / 64) as usize))
                .is_some_and(|w| w & (1u64 << (row % 64)) != 0);
            assert_eq!(actual_bit, expected, "mismatch at row={row}");
        }

        let mut builder = RowIdMapBuilder::new();
        builder.add_shifted_portable(&portable, &bm, 0, 65_536, shift);
        let actual = builder.finish(&mut scratch);
        assert_valid_treemap(&actual);
        assert_eq!(actual, scalar_reference_partial(&bm, &seq, None));
    }

    #[test]
    fn test_cross_fragment_duplicate_deleted_and_live_row_id() {
        // Fragment 0 has IDs 0..100 with offset 42 deleted (row ID 42 deleted).
        // Fragment 1 has IDs 42..43 live (updated copy of row ID 42).
        let seq0 = RowIdSequence::from(0..100);
        let seq1 = RowIdSequence::from(42..43);
        let dv0 = DeletionVector::Set(HashSet::from([42u32, 999u32])); // includes OOB delete

        // Test both fragment orders (frag0 then frag1, and frag1 then frag0).
        for reverse in [false, true] {
            let mut builder = RowIdMapBuilder::new();
            let mut scratch = Vec::new();
            if reverse {
                builder.add_full_sequence_excluding_deletions(&seq1, None, &mut scratch);
                builder.add_full_sequence_excluding_deletions(&seq0, Some(&dv0), &mut scratch);
            } else {
                builder.add_full_sequence_excluding_deletions(&seq0, Some(&dv0), &mut scratch);
                builder.add_full_sequence_excluding_deletions(&seq1, None, &mut scratch);
            }
            let actual = builder.finish(&mut scratch);
            assert_valid_treemap(&actual);
            assert!(
                actual.contains(42),
                "live ID 42 from fragment 1 must survive fragment 0 deletion (reverse={reverse})"
            );
            assert_eq!(actual.len(), Some(100));
        }
    }

    #[test]
    fn test_all_u64_segment_variants_full_and_deletions() {
        // Build a sequence exercising Range, RangeWithHoles, RangeWithBitmap, Ranges,
        // SortedArray (including u64::MAX), and unsorted Array.
        let range_seg = U64Segment::Range(0..200);
        let holes_vals: Vec<u64> = (1000..1200).filter(|x| x % 50 != 7).collect();
        let holes_seg = U64Segment::from_slice(&holes_vals);
        assert!(matches!(holes_seg, U64Segment::RangeWithHoles { .. }));

        let bmp_vals: Vec<u64> = (2000..2500).filter(|x| x % 3 != 1).collect();
        let bmp_seg = U64Segment::from_slice(&bmp_vals);
        assert!(matches!(bmp_seg, U64Segment::RangeWithBitmap { .. }));

        let ranges_seg = U64Segment::from_sorted_ranges(&[5000..5100, 5200..5300]).unwrap();
        assert!(matches!(ranges_seg, U64Segment::Ranges { .. }));

        let sorted_arr_vals = vec![10_000, 200_000, 900_000, u64::MAX];
        let sorted_arr_seg = U64Segment::from_slice(&sorted_arr_vals);
        assert!(matches!(sorted_arr_seg, U64Segment::SortedArray(_)));

        let unsorted_vals = vec![70_005, 70_001, 70_009, 70_003];
        let unsorted_seg = U64Segment::from_slice(&unsorted_vals);
        assert!(matches!(unsorted_seg, U64Segment::Array(_)));

        let segments = [
            range_seg,
            holes_seg,
            bmp_seg,
            ranges_seg,
            sorted_arr_seg,
            unsorted_seg,
        ];
        // Test each segment in its own RowIdSequence via from/extend.
        let mut all_vals = Vec::new();
        for seg in &segments {
            let seq = RowIdSequence::try_from_iter(seg.iter()).unwrap();
            all_vals.extend(seq.iter());
        }

        // Dense deletions (> 5000 deletes) on a big Range segment
        let big_seq = RowIdSequence::from(500..20_500);
        let dv_bitmap = DeletionVector::Bitmap((0..20_000u32).filter(|x| x % 2 == 0).collect());
        let mut builder = RowIdMapBuilder::new();
        let mut scratch = Vec::new();
        builder.add_full_sequence_excluding_deletions(&big_seq, Some(&dv_bitmap), &mut scratch);
        let actual = builder.finish(&mut scratch);
        assert_valid_treemap(&actual);
        assert_eq!(actual, scalar_reference_full(&big_seq, Some(&dv_bitmap)));

        // Non-Range segments with Set and Bitmap deletions
        let dv_set = DeletionVector::Set(HashSet::from([0u32, 3, 17, 99, 9999]));
        let dv_bm_small = DeletionVector::Bitmap(RoaringBitmap::from_iter([1u32, 4, 18, 100]));
        for seg in &segments {
            let seq = RowIdSequence::try_from_iter(seg.iter()).unwrap();
            for dv in [None, Some(&dv_set), Some(&dv_bm_small)] {
                let mut b = RowIdMapBuilder::new();
                b.add_full_sequence_excluding_deletions(&seq, dv, &mut scratch);
                let act = b.finish(&mut scratch);
                assert_valid_treemap(&act);
                assert_eq!(act, scalar_reference_full(&seq, dv));
            }
        }
    }

    #[test]
    fn test_run_container_no_offset_threshold_and_cardinality_transitions() {
        // Test < 4 containers with FullRun (no offsets in header) and >= 4 containers with FullRun.
        for num_full in [1u64, 3, 4, 6] {
            let mut builder = RowIdMapBuilder::new();
            let mut scratch = Vec::new();
            // Full containers + exact 4096 + exact 4097 containers
            for k in 0..num_full {
                let start = k * 65_536;
                builder.add_range(start..start + 65_536);
            }
            let base_4096 = (num_full + 1) * 65_536;
            for i in 0..4096u64 {
                builder.push_id(base_4096 + i * 2);
            }
            let base_4097 = (num_full + 2) * 65_536;
            for i in 0..4097u64 {
                builder.push_id(base_4097 + i * 2);
            }
            let actual = builder.finish(&mut scratch);
            assert_valid_treemap(&actual);
            assert_eq!(actual.len(), Some(num_full * 65_536 + 4096 + 4097));
            assert!(actual.contains(base_4096));
            assert!(actual.contains(base_4097 + 4096 * 2));
            assert!(!actual.contains(base_4096 + 1));
        }
    }

    #[test]
    fn test_remove_deletions_set_both_directions() {
        let offsets = RoaringBitmap::from_iter(0..1000u32);
        let small_set = DeletionVector::Set((0..10u32).map(|x| x * 100).collect());
        let live1 = remove_deletions_from_offsets(&offsets, Some(&small_set));
        assert_eq!(live1.len(), 990);

        let tiny_offsets = RoaringBitmap::from_iter([0u32, 5, 10]);
        let larger_set = DeletionVector::Set((0..100u32).filter(|x| x % 2 == 0).collect());
        let live2 = remove_deletions_from_offsets(&tiny_offsets, Some(&larger_set));
        assert_eq!(live2.iter().collect::<Vec<_>>(), vec![5]);
    }

    #[test]
    fn test_compacted_2000_range_segments_differential() {
        // Issue #10699 shape: 2,000 non-adjacent Range segments with gaps.
        let mut seq = RowIdSequence::new();
        for s in 0..2_000u64 {
            let base = s * 500 + (s % 7) * 3;
            seq.extend(RowIdSequence::from(base..base + 100));
        }
        assert_eq!(seq.segments().len(), 2_000);
        let total = seq.len() as u32;
        let offsets: RoaringBitmap = (0..total).filter(|x| x % 5 < 3).collect();
        let dv = DeletionVector::Set((0..total).step_by(997).collect());
        let live = remove_deletions_from_offsets(&offsets, Some(&dv));

        let mut scratch = Vec::new();
        let portable = PortableRoaring::parse(&live, &mut scratch);
        let mut builder = RowIdMapBuilder::new();
        let mut seg_start = 0u64;
        for seg in seq.segments() {
            let seg_len = seg.len() as u64;
            let U64Segment::Range(r) = seg else {
                unreachable!()
            };
            builder.add_shifted_portable(&portable, &live, seg_start, seg_start + seg_len, r.start);
            seg_start += seg_len;
        }
        let actual = builder.finish(&mut scratch);
        assert_valid_treemap(&actual);
        let expected = scalar_reference_partial(&offsets, &seq, Some(&dv));
        assert_eq!(actual, expected);
    }

    #[test]
    fn test_sparse_deletions_preserve_compact_run_containers_and_membership() {
        // 128 contiguous 65,536-row containers with one middle row deleted per container.
        // Without non-full Run preservation, each container would inflate from 10 B (2 runs)
        // to an 8,192 B Bitmap (~1 MiB vs ~2.5 KiB total).
        let num_containers = 128u64;
        let total_rows = num_containers * 65_536;
        let seq = RowIdSequence::from(0..total_rows);
        let deleted_offsets: Vec<u32> = (0..num_containers)
            .map(|c| (c * 65_536 + 32_768) as u32)
            .collect();
        let dv = DeletionVector::Set(deleted_offsets.iter().copied().collect());

        let mut scratch = Vec::new();
        let mut builder = RowIdMapBuilder::new();
        builder.add_full_sequence_excluding_deletions(&seq, Some(&dv), &mut scratch);
        // Verify ZERO 8 KiB dense bitsets were allocated during accumulation
        // before `finish()` (preventing 1 GiB transient spikes on billion-row tables).
        assert_eq!(
            builder.dense_container_count(),
            0,
            "sparse-deleted ranges should accumulate in compact Runs without allocating 8 KiB Dense bitsets"
        );
        let actual = builder.finish(&mut scratch);
        assert_valid_treemap(&actual);

        // Reference via RowIdSequence::mask + RoaringBitmap::insert_range (run-optimized).
        let mut expected_bm = RoaringBitmap::new();
        for c in 0..num_containers {
            let base = (c * 65_536) as u32;
            expected_bm.insert_range(base..base + 32_768);
            expected_bm.insert_range(base + 32_769..base + 65_536);
        }
        let mut expected = RowAddrTreeMap::new();
        expected.insert_bitmap(0, expected_bm.clone());
        assert_eq!(actual, expected);
        assert_eq!(actual.len(), Some(total_rows - num_containers));
        for &del in &deleted_offsets {
            assert!(!actual.contains(u64::from(del)));
            assert!(actual.contains(u64::from(del - 1)));
            assert!(actual.contains(u64::from(del + 1)));
        }

        // Verify output serialized size matches run-encoded size (10 B/container payload),
        // nowhere near Bitmap size (8,192 B/container = 1,048,576 B).
        let actual_bm = actual
            .get_fragment_bitmap(0)
            .expect("expected partial bitmap at high=0");
        let actual_bytes = actual_bm.serialized_size();
        let expected_bytes = expected_bm.serialized_size();
        assert_eq!(
            actual_bytes, expected_bytes,
            "sparse-deleted containers should emit compact Run payloads ({expected_bytes} B), got {actual_bytes} B"
        );
        assert!(
            actual_bytes < (num_containers as usize) * 32,
            "serialized size {actual_bytes} B is inflated (bitmap would be {} B)",
            (num_containers as usize) * super::BITMAP_BYTES
        );
    }

    #[test]
    fn test_run_container_edge_cases_word_boundaries_and_thresholds() {
        let mut scratch = Vec::new();
        let mut builder = RowIdMapBuilder::new();

        // Container 0: sparse contiguous run of 1,000 values (Run = 6 B < Array = 2,000 B).
        builder.add_range(100..1100);
        // Container 1: exact word-boundary & endpoint runs (bit 0, bits 63..=64, bit 65535, plus long runs).
        builder.push_id(65_536);
        builder.add_range(65_536 + 63..65_536 + 65);
        builder.add_range(65_536 + 128..65_536 + 40_000);
        builder.push_id(65_536 + 65_535);
        // Container 2: exact 2,047 runs of length 2 (card = 4,094 <= 4096, 2+4*2047=8190 > 2*4094=8188 -> Array).
        for i in 0..2047u64 {
            builder.add_range(2 * 65_536 + i * 4..2 * 65_536 + i * 4 + 2);
        }
        // Container 3: exact 2,047 runs of length 3 (card = 6,141 > 4096, 2+4*2047=8190 < 8192 -> Run).
        for i in 0..2047u64 {
            builder.add_range(3 * 65_536 + i * 4..3 * 65_536 + i * 4 + 3);
        }
        // Container 4: 2,048 runs of length 3 (card = 6,144 > 4096, 2+4*2048=8194 > 8192 -> Bitmap).
        for i in 0..2048u64 {
            builder.add_range(4 * 65_536 + i * 4..4 * 65_536 + i * 4 + 3);
        }
        // Container 5: tiny 3-element run (card = 3, Run=6 B == Array=6 B -> Array).
        builder.add_range(5 * 65_536 + 10..5 * 65_536 + 13);

        let actual = builder.finish(&mut scratch);
        assert_valid_treemap(&actual);

        // Verify strict checked Roaring deserialization and exact membership.
        let actual_bm = actual
            .get_fragment_bitmap(0)
            .expect("expected partial bitmap at high=0");
        let mut wire = Vec::new();
        actual_bm.serialize_into(&mut wire).unwrap();
        let roundtrip = RoaringBitmap::deserialize_from(&wire[..]).unwrap();
        assert_eq!(*actual_bm, roundtrip);

        // Verify Container 0 + 1 + 3 are Run-compressed (well below Array/Bitmap).
        let expected_len = 1000 + (1 + 2 + (40_000 - 128) + 1) + 2047 * 2 + 2047 * 3 + 2048 * 3 + 3;
        assert_eq!(actual.len(), Some(expected_len));
        assert!(actual.contains(65_536));
        assert!(actual.contains(65_536 + 63));
        assert!(actual.contains(65_536 + 64));
        assert!(!actual.contains(65_536 + 65));
        assert!(actual.contains(65_536 + 65_535));
    }

    #[test]
    fn test_runs_accumulator_out_of_order_and_full_promotion() {
        let mut scratch = Vec::new();
        let mut builder = RowIdMapBuilder::new();

        // Out-of-order ranges filling a full container with a gap that is later closed
        // (mirrors cross-fragment merge_insert/update where a row deleted in frag A
        // is live in frag B).
        builder.add_range(32_769..65_536);
        builder.add_range(0..32_768);
        assert_eq!(builder.dense_container_count(), 0);
        builder.push_id(32_768);
        assert_eq!(builder.dense_container_count(), 0);

        // Container 1: multiple sparse deletions (~0.1%, 65 holes/container) stay
        // completely run-encoded with zero 8 KiB Dense allocations.
        let mut expected_c1 = RoaringBitmap::new();
        let mut cursor = 65_536u64;
        for hole in (65_536u64..131_072u64).step_by(1000) {
            if cursor < hole {
                builder.add_range(cursor..hole);
                expected_c1.insert_range(cursor as u32..hole as u32);
            }
            cursor = hole + 1;
        }
        if cursor < 131_072 {
            builder.add_range(cursor..131_072);
            expected_c1.insert_range(cursor as u32..131_072);
        }
        assert_eq!(builder.dense_container_count(), 0);

        // Container 2: out-of-order range merging across existing Sparse entries.
        builder.push_id(2 * 65_536 + 5);
        builder.push_id(2 * 65_536 + 500);
        builder.add_range(2 * 65_536 + 10..2 * 65_536 + 200);
        builder.add_range(2 * 65_536..2 * 65_536 + 12);
        assert_eq!(builder.dense_container_count(), 0);

        let actual = builder.finish(&mut scratch);
        assert_valid_treemap(&actual);
        assert_eq!(actual.len(), Some(65_536 + expected_c1.len() + 200 + 1));
        assert!(actual.contains(32_768));
        assert!(actual.contains(2 * 65_536));
        assert!(actual.contains(2 * 65_536 + 5));
        assert!(actual.contains(2 * 65_536 + 199));
        assert!(!actual.contains(2 * 65_536 + 200));
        assert!(actual.contains(2 * 65_536 + 500));
    }

    #[test]
    fn test_non_range_segments_with_deletions_preserve_zero_dense_containers() {
        use lance_table::rowids::{read_row_ids, write_row_ids};

        // Construct a 128-container sequence with an existing hole (id=100), so it
        // encodes as `RangeWithHoles` in memory and folds into `RangeWithBitmap` /
        // `Ranges` after Lance `write_row_ids` + `read_row_ids` roundtrip.
        let num_containers = 128u64;
        let total_span = num_containers * 65_536;
        let mut seq_holes = RowIdSequence::from(0..total_span);
        seq_holes.mask([100u32]).unwrap();
        assert!(
            seq_holes
                .segments()
                .iter()
                .any(|s| matches!(s, U64Segment::RangeWithHoles { .. })),
            "expected RangeWithHoles segment, got {:?}",
            seq_holes.segments().len()
        );

        let encoded = write_row_ids(&seq_holes);
        let seq_roundtrip = read_row_ids(&encoded).unwrap();
        let seq_len = seq_holes.len();
        assert_eq!(seq_roundtrip.len(), seq_len);

        // Delete one middle physical offset per container; test both Set and Bitmap DVs.
        let deleted_offsets: Vec<u32> = (0..num_containers)
            .map(|c| (c * 65_536 + 32_768) as u32)
            .collect();
        let dv_set = DeletionVector::Set(deleted_offsets.iter().copied().collect());
        let dv_bitmap = DeletionVector::Bitmap(deleted_offsets.iter().copied().collect());

        // Reference masked sequence -> exact expected membership and run-encoded size.
        let mut expected_seq = seq_holes.clone();
        expected_seq.mask(deleted_offsets.iter().copied()).unwrap();
        let expected_bm: RoaringBitmap = {
            let mut bm = RoaringBitmap::new();
            // Build run-optimized reference directly from surviving ranges.
            let mut all_holes: Vec<u32> = Vec::with_capacity(deleted_offsets.len() + 1);
            all_holes.push(100);
            for &phys in &deleted_offsets {
                let id = seq_holes.get(phys as usize).unwrap() as u32;
                all_holes.push(id);
            }
            all_holes.sort_unstable();
            all_holes.dedup();
            let mut start = 0u32;
            for hole in all_holes {
                if start < hole {
                    bm.insert_range(start..hole);
                }
                start = hole + 1;
            }
            if u64::from(start) < total_span {
                bm.insert_range(start..total_span as u32);
            }
            bm
        };
        let mut expected = RowAddrTreeMap::new();
        expected.insert_bitmap(0, expected_bm.clone());
        assert_eq!(expected.len(), Some(expected_seq.len()));

        for (seq_name, seq) in [
            ("range_with_holes", &seq_holes),
            ("serde_roundtrip", &seq_roundtrip),
        ] {
            for (dv_name, dv) in [("set_dv", &dv_set), ("bitmap_dv", &dv_bitmap)] {
                let mut scratch = Vec::new();
                let mut builder = RowIdMapBuilder::new();
                builder.add_full_sequence_excluding_deletions(seq, Some(dv), &mut scratch);
                assert_eq!(
                    builder.dense_container_count(),
                    0,
                    "seq={seq_name} dv={dv_name}: expected 0 Dense containers before finish()"
                );
                let actual = builder.finish(&mut scratch);
                assert_valid_treemap(&actual);
                assert_eq!(actual, expected, "seq={seq_name} dv={dv_name}");

                let actual_bm = actual
                    .get_fragment_bitmap(0)
                    .expect("expected partial bitmap at high=0");
                assert_eq!(
                    actual_bm.serialized_size(),
                    expected_bm.serialized_size(),
                    "seq={seq_name} dv={dv_name}: serialized size should match compact Run encoding"
                );
            }
        }
    }
}
