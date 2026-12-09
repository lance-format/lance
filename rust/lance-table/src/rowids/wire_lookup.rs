// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Low-allocation wire-level span inspection and direct lookup for bounded
//! disjoint inline [`RowIdSequence`](super::RowIdSequence) buffers
//! (zero-allocation span inspection for monotonic sequences; bounded sweep
//! vectors for non-monotonic sequences; result `Vec` only for lookup).
//!
//! Covers `Range`, `RangeWithHoles`, `RangeWithBitmap`, and `SortedArray`
//! segments directly on the manifest's `InlineRowIds` bytes without decoding
//! into heap-allocated `Bitmap`/`Vec` structures or building a `RowIdIndex`.
//! Any unsupported (`Array`), non-canonical, overlapping, corrupt, or oversized
//! sequence returns `None` so callers fall back to the general path and
//! preserve exact validation errors and warm index structures.

use prost::encoding::{WireType, decode_key, decode_varint};

use super::bitmap::count_ones;
use super::serde::{WireRange, next_wire_range};

/// Maximum encoded inline byte length eligible for direct wire lookup.
///
/// Fragments larger than this (e.g. multi-MB bitmaps or huge `Range` lists)
/// fall back to `RowIdIndex` / `InlineRangeWireIndex` so warm queries get
/// indexed rank/block lookups instead of repeated linear scans.
pub const INLINE_WIRE_LOOKUP_MAX_BYTES: usize = 512 * 1024;

/// Maximum segment count eligible for direct wire lookup.
///
/// Keeps per-query wire walks strictly bounded so fragments with tens or
/// hundreds of thousands of `Range` segments continue using
/// `InlineRangeWireIndex`'s 256-segment block directory while covering
/// compacted fragments that retain ~1k `SortedArray` update segments.
pub const INLINE_WIRE_LOOKUP_MAX_SEGMENTS: usize = 2_048;

/// Summary of a validated inline `RowIdSequence` buffer's declared ID bounds.
///
/// Bounds match [`U64Segment::range`](super::segment::U64Segment::range) and
/// [`RowIdSequence::row_id_range`](super::RowIdSequence::row_id_range):
/// `Range`, `RangeWithHoles`, and `RangeWithBitmap` report their declared
/// `start..=(end - 1)` bounds so cross-fragment overlap and `ignore_deletions`
/// tombstone filtering match the general index path identically.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InlineRowIdSpan {
    /// The sequence contains no non-empty segments.
    Empty,
    /// Validated disjoint segments spanning `min..=max` (inclusive).
    NonEmpty {
        min: u64,
        max: u64,
        /// `Some(start)` when the entire sequence is a single non-empty
        /// `U64Segment::Range(start..end)`, enabling O(1) subtraction lookup.
        single_range_start: Option<u64>,
        /// `true` when non-empty segments appear in strictly increasing
        /// non-overlapping order, enabling two-pointer early-exit wire lookup.
        is_monotonic: bool,
    },
}

#[derive(Clone, Copy)]
enum WireEncodedArray<'a> {
    U16 { base: u64, bytes: &'a [u8] },
    U32 { base: u64, bytes: &'a [u8] },
    U64 { bytes: &'a [u8] },
}

impl<'a> WireEncodedArray<'a> {
    #[inline]
    fn len(self) -> usize {
        match self {
            Self::U16 { bytes, .. } => bytes.len() / 2,
            Self::U32 { bytes, .. } => bytes.len() / 4,
            Self::U64 { bytes } => bytes.len() / 8,
        }
    }

    #[inline]
    fn is_empty(self) -> bool {
        self.len() == 0
    }

    #[inline]
    fn get_unchecked_bounds(self, idx: usize) -> u64 {
        match self {
            Self::U16 { base, bytes } => {
                let off = idx * 2;
                base + u64::from(u16::from_le_bytes([bytes[off], bytes[off + 1]]))
            }
            Self::U32 { base, bytes } => {
                let off = idx * 4;
                base + u64::from(u32::from_le_bytes([
                    bytes[off],
                    bytes[off + 1],
                    bytes[off + 2],
                    bytes[off + 3],
                ]))
            }
            Self::U64 { bytes } => {
                let off = idx * 8;
                u64::from_le_bytes([
                    bytes[off],
                    bytes[off + 1],
                    bytes[off + 2],
                    bytes[off + 3],
                    bytes[off + 4],
                    bytes[off + 5],
                    bytes[off + 6],
                    bytes[off + 7],
                ])
            }
        }
    }

    #[inline]
    fn first(self) -> Option<u64> {
        (!self.is_empty()).then(|| self.get_unchecked_bounds(0))
    }

    #[inline]
    fn last(self) -> Option<u64> {
        let len = self.len();
        (len > 0).then(|| self.get_unchecked_bounds(len - 1))
    }

    /// Validate that elements are strictly increasing and no `base + offset`
    /// overflows `u64`.
    fn validate_strictly_increasing(self) -> bool {
        match self {
            Self::U16 { base, bytes } => {
                let (chunks, rem) = bytes.as_chunks::<2>();
                if !rem.is_empty() {
                    return false;
                }
                if chunks.is_empty() {
                    return true;
                }
                let mut prev = u16::from_le_bytes(chunks[0]);
                for &chunk in &chunks[1..] {
                    let cur = u16::from_le_bytes(chunk);
                    if cur <= prev {
                        return false;
                    }
                    prev = cur;
                }
                base.checked_add(u64::from(prev)).is_some()
            }
            Self::U32 { base, bytes } => {
                let (chunks, rem) = bytes.as_chunks::<4>();
                if !rem.is_empty() {
                    return false;
                }
                if chunks.is_empty() {
                    return true;
                }
                let mut prev = u32::from_le_bytes(chunks[0]);
                for &chunk in &chunks[1..] {
                    let cur = u32::from_le_bytes(chunk);
                    if cur <= prev {
                        return false;
                    }
                    prev = cur;
                }
                base.checked_add(u64::from(prev)).is_some()
            }
            Self::U64 { bytes } => {
                let (chunks, rem) = bytes.as_chunks::<8>();
                if !rem.is_empty() {
                    return false;
                }
                if chunks.is_empty() {
                    return true;
                }
                let mut prev = u64::from_le_bytes(chunks[0]);
                for &chunk in &chunks[1..] {
                    let cur = u64::from_le_bytes(chunk);
                    if cur <= prev {
                        return false;
                    }
                    prev = cur;
                }
                true
            }
        }
    }

    /// Binary search on a validated strictly increasing wire array.
    fn binary_search(self, target: u64) -> std::result::Result<usize, usize> {
        let mut lo = 0usize;
        let mut hi = self.len();
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let val = self.get_unchecked_bounds(mid);
            match val.cmp(&target) {
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
                std::cmp::Ordering::Equal => return Ok(mid),
            }
        }
        Err(lo)
    }
}

#[derive(Clone, Copy)]
enum WireSegment<'a> {
    Range {
        start: u64,
        end: u64,
    },
    RangeWithHoles {
        start: u64,
        end: u64,
        holes: WireEncodedArray<'a>,
    },
    RangeWithBitmap {
        start: u64,
        end: u64,
        bitmap: &'a [u8],
    },
    SortedArray(WireEncodedArray<'a>),
}

impl<'a> WireSegment<'a> {
    #[inline]
    fn declared_bounds(&self) -> Option<(u64, u64)> {
        match *self {
            Self::Range { start, end }
            | Self::RangeWithHoles { start, end, .. }
            | Self::RangeWithBitmap { start, end, .. } => (start < end).then(|| (start, end - 1)),
            Self::SortedArray(arr) => Some((arr.first()?, arr.last()?)),
        }
    }

    #[inline]
    fn max_rows_upper_bound(&self) -> u64 {
        match *self {
            Self::Range { start, end } | Self::RangeWithBitmap { start, end, .. } => end - start,
            Self::RangeWithHoles { start, end, holes } => (end - start) - holes.len() as u64,
            Self::SortedArray(arr) => arr.len() as u64,
        }
    }

    #[inline]
    fn exact_len(&self) -> u64 {
        match *self {
            Self::Range { start, end } => end - start,
            Self::RangeWithHoles { start, end, holes } => (end - start) - holes.len() as u64,
            Self::RangeWithBitmap { bitmap, .. } => count_ones(bitmap) as u64,
            Self::SortedArray(arr) => arr.len() as u64,
        }
    }
}

fn read_length_delimited<'a>(buf: &mut &'a [u8]) -> Option<&'a [u8]> {
    let len = usize::try_from(decode_varint(buf).ok()?).ok()?;
    if len > buf.len() {
        return None;
    }
    let (slice, rest) = buf.split_at(len);
    *buf = rest;
    Some(slice)
}

fn parse_u16_array(mut buf: &[u8]) -> Option<WireEncodedArray<'_>> {
    let mut base = 0u64;
    let mut seen_base = false;
    let mut offsets: &[u8] = &[];
    let mut seen_offsets = false;
    while !buf.is_empty() {
        let (field, wt) = decode_key(&mut buf).ok()?;
        match (field, wt) {
            (1, WireType::Varint) if !seen_base => {
                base = decode_varint(&mut buf).ok()?;
                seen_base = true;
            }
            (2, WireType::LengthDelimited) if !seen_offsets => {
                offsets = read_length_delimited(&mut buf)?;
                seen_offsets = true;
            }
            _ => return None,
        }
    }
    if !offsets.len().is_multiple_of(2) {
        return None;
    }
    Some(WireEncodedArray::U16 {
        base,
        bytes: offsets,
    })
}

fn parse_u32_array(mut buf: &[u8]) -> Option<WireEncodedArray<'_>> {
    let mut base = 0u64;
    let mut seen_base = false;
    let mut offsets: &[u8] = &[];
    let mut seen_offsets = false;
    while !buf.is_empty() {
        let (field, wt) = decode_key(&mut buf).ok()?;
        match (field, wt) {
            (1, WireType::Varint) if !seen_base => {
                base = decode_varint(&mut buf).ok()?;
                seen_base = true;
            }
            (2, WireType::LengthDelimited) if !seen_offsets => {
                offsets = read_length_delimited(&mut buf)?;
                seen_offsets = true;
            }
            _ => return None,
        }
    }
    if !offsets.len().is_multiple_of(4) {
        return None;
    }
    Some(WireEncodedArray::U32 {
        base,
        bytes: offsets,
    })
}

fn parse_u64_array(mut buf: &[u8]) -> Option<WireEncodedArray<'_>> {
    let mut values: &[u8] = &[];
    let mut seen_values = false;
    while !buf.is_empty() {
        let (field, wt) = decode_key(&mut buf).ok()?;
        match (field, wt) {
            (2, WireType::LengthDelimited) if !seen_values => {
                values = read_length_delimited(&mut buf)?;
                seen_values = true;
            }
            _ => return None,
        }
    }
    if !values.len().is_multiple_of(8) {
        return None;
    }
    Some(WireEncodedArray::U64 { bytes: values })
}

fn parse_encoded_array(mut buf: &[u8]) -> Option<WireEncodedArray<'_>> {
    let mut array = None;
    while !buf.is_empty() {
        let (field, wt) = decode_key(&mut buf).ok()?;
        if wt != WireType::LengthDelimited || array.is_some() {
            return None;
        }
        let inner = read_length_delimited(&mut buf)?;
        array = Some(match field {
            1 => parse_u16_array(inner)?,
            2 => parse_u32_array(inner)?,
            3 => parse_u64_array(inner)?,
            _ => return None,
        });
    }
    array
}

fn parse_range_msg(mut buf: &[u8]) -> Option<(u64, u64)> {
    let mut start = 0u64;
    let mut end = 0u64;
    let mut seen_start = false;
    let mut seen_end = false;
    while !buf.is_empty() {
        let (field, wt) = decode_key(&mut buf).ok()?;
        match (field, wt) {
            (1, WireType::Varint) if !seen_start => {
                start = decode_varint(&mut buf).ok()?;
                seen_start = true;
            }
            (2, WireType::Varint) if !seen_end => {
                end = decode_varint(&mut buf).ok()?;
                seen_end = true;
            }
            _ => return None,
        }
    }
    let len = end.checked_sub(start)?;
    usize::try_from(len).ok()?;
    Some((start, end))
}

fn parse_range_with_holes_msg(mut buf: &[u8], validate: bool) -> Option<WireSegment<'_>> {
    let mut start = 0u64;
    let mut end = 0u64;
    let mut seen_start = false;
    let mut seen_end = false;
    let mut holes = None;
    while !buf.is_empty() {
        let (field, wt) = decode_key(&mut buf).ok()?;
        match (field, wt) {
            (1, WireType::Varint) if !seen_start => {
                start = decode_varint(&mut buf).ok()?;
                seen_start = true;
            }
            (2, WireType::Varint) if !seen_end => {
                end = decode_varint(&mut buf).ok()?;
                seen_end = true;
            }
            (3, WireType::LengthDelimited) if holes.is_none() => {
                let inner = read_length_delimited(&mut buf)?;
                holes = Some(parse_encoded_array(inner)?);
            }
            _ => return None,
        }
    }
    let holes = holes?;
    let range_len = usize::try_from(end.checked_sub(start)?).ok()?;
    if validate {
        if !holes.validate_strictly_increasing() {
            return None;
        }
        if !holes.is_empty() && (holes.first()? < start || holes.last()? >= end) {
            return None;
        }
    }
    if holes.len() > range_len {
        return None;
    }
    Some(WireSegment::RangeWithHoles { start, end, holes })
}

fn parse_range_with_bitmap_msg(mut buf: &[u8], validate: bool) -> Option<WireSegment<'_>> {
    let mut start = 0u64;
    let mut end = 0u64;
    let mut seen_start = false;
    let mut seen_end = false;
    let mut bitmap: &[u8] = &[];
    let mut seen_bitmap = false;
    while !buf.is_empty() {
        let (field, wt) = decode_key(&mut buf).ok()?;
        match (field, wt) {
            (1, WireType::Varint) if !seen_start => {
                start = decode_varint(&mut buf).ok()?;
                seen_start = true;
            }
            (2, WireType::Varint) if !seen_end => {
                end = decode_varint(&mut buf).ok()?;
                seen_end = true;
            }
            (3, WireType::LengthDelimited) if !seen_bitmap => {
                bitmap = read_length_delimited(&mut buf)?;
                seen_bitmap = true;
            }
            _ => return None,
        }
    }
    let range_len = usize::try_from(end.checked_sub(start)?).ok()?;
    let expected_len = range_len.div_ceil(8);
    if bitmap.len() != expected_len {
        return None;
    }
    if validate {
        let rem = range_len % 8;
        if rem != 0 {
            let padding_mask = !((1u8 << rem) - 1);
            if bitmap[expected_len - 1] & padding_mask != 0 {
                return None;
            }
        }
    }
    Some(WireSegment::RangeWithBitmap { start, end, bitmap })
}

fn next_wire_segment<'a>(buf: &mut &'a [u8], validate: bool) -> Option<Option<WireSegment<'a>>> {
    if buf.is_empty() {
        return Some(None);
    }
    let (field, wt) = decode_key(buf).ok()?;
    if field != 1 || wt != WireType::LengthDelimited {
        return None;
    }
    let mut seg = read_length_delimited(buf)?;
    let mut parsed = None;
    while !seg.is_empty() {
        let (oneof_field, oneof_wt) = decode_key(&mut seg).ok()?;
        if oneof_wt != WireType::LengthDelimited || parsed.is_some() {
            return None;
        }
        let inner = read_length_delimited(&mut seg)?;
        parsed = Some(match oneof_field {
            1 => {
                let (start, end) = parse_range_msg(inner)?;
                WireSegment::Range { start, end }
            }
            2 => parse_range_with_holes_msg(inner, validate)?,
            3 => parse_range_with_bitmap_msg(inner, validate)?,
            4 => {
                let arr = parse_encoded_array(inner)?;
                if validate && !arr.validate_strictly_increasing() {
                    return None;
                }
                WireSegment::SortedArray(arr)
            }
            // Field 5 is unsorted `Array`, unsupported for direct wire lookup.
            _ => return None,
        });
    }
    Some(Some(parsed?))
}

fn sorted_array_disjoint_from_bitmap(
    arr: WireEncodedArray<'_>,
    start: u64,
    end: u64,
    bitmap: &[u8],
) -> bool {
    let lo = match arr.binary_search(start) {
        Ok(i) | Err(i) => i,
    };
    let hi = match arr.binary_search(end) {
        Ok(i) | Err(i) => i,
    };
    for idx in lo..hi {
        let id = arr.get_unchecked_bounds(idx);
        let bit_idx = (id - start) as usize;
        if (bitmap[bit_idx / 8] & (1u8 << (bit_idx % 8))) != 0 {
            return false;
        }
    }
    true
}

fn sorted_array_disjoint_from_holes(
    arr: WireEncodedArray<'_>,
    start: u64,
    end: u64,
    holes: WireEncodedArray<'_>,
) -> bool {
    let lo = match arr.binary_search(start) {
        Ok(i) | Err(i) => i,
    };
    let hi = match arr.binary_search(end) {
        Ok(i) | Err(i) => i,
    };
    for idx in lo..hi {
        let id = arr.get_unchecked_bounds(idx);
        if holes.binary_search(id).is_err() {
            return false;
        }
    }
    true
}

/// Prove that a non-monotonic sequence contains zero intra-fragment duplicate IDs.
///
/// Any overlapping pair of segments must be a `SortedArray` whose overlapping
/// elements all sit on zero bits of a `RangeWithBitmap` or holes of a
/// `RangeWithHoles` (the exact pattern produced when compacting updated rows
/// alongside the fragments they were deleted from). Any other overlap or live
/// collision returns `None` so callers fall back to `RowIdIndex`.
fn verify_non_monotonic_disjoint(bytes: &[u8], expected_non_empty: usize) -> Option<()> {
    let mut segs: Vec<(u64, u64, WireSegment<'_>)> = Vec::with_capacity(expected_non_empty);
    let mut cursor = bytes;
    while let Some(segment) = next_wire_segment(&mut cursor, false)? {
        if let Some((seg_min, seg_max)) = segment.declared_bounds() {
            segs.push((seg_min, seg_max, segment));
        }
    }
    segs.sort_unstable_by_key(|&(min, max, _)| (min, max));
    let mut active: Vec<(u64, WireSegment<'_>)> = Vec::new();
    for (seg_min, seg_max, seg) in segs {
        active.retain(|&(act_max, _)| act_max >= seg_min);
        for &(_, act_seg) in &active {
            let disjoint = match (act_seg, seg) {
                (
                    WireSegment::RangeWithBitmap { start, end, bitmap },
                    WireSegment::SortedArray(arr),
                )
                | (
                    WireSegment::SortedArray(arr),
                    WireSegment::RangeWithBitmap { start, end, bitmap },
                ) => sorted_array_disjoint_from_bitmap(arr, start, end, bitmap),
                (
                    WireSegment::RangeWithHoles { start, end, holes },
                    WireSegment::SortedArray(arr),
                )
                | (
                    WireSegment::SortedArray(arr),
                    WireSegment::RangeWithHoles { start, end, holes },
                ) => sorted_array_disjoint_from_holes(arr, start, end, holes),
                _ => false,
            };
            if !disjoint {
                return None;
            }
        }
        active.push((seg_max, seg));
    }
    Some(())
}

/// Inspect and validate an inline `RowIdSequence` buffer for bounded direct
/// wire lookup, returning its declared bounds when eligible.
///
/// Workspace-internal helper shared by `lance-table-runtime` and `lance`.
/// Returns `None` when the buffer exceeds [`INLINE_WIRE_LOOKUP_MAX_BYTES`] or
/// [`INLINE_WIRE_LOOKUP_MAX_SEGMENTS`], contains an unsorted `Array` segment,
/// has unproven overlapping segments or duplicate live IDs, exceeds `u32`
/// physical offset bounds, or contains non-canonical/corrupt protobuf data.
#[doc(hidden)]
pub fn inspect_inline_row_id_span(bytes: &[u8]) -> Option<InlineRowIdSpan> {
    if bytes.len() > INLINE_WIRE_LOOKUP_MAX_BYTES {
        return None;
    }
    let mut cursor = bytes;
    let mut seg_count = 0usize;
    let mut non_empty_count = 0usize;
    let mut global_min: Option<u64> = None;
    let mut global_max: Option<u64> = None;
    let mut prev_max: Option<u64> = None;
    let mut is_monotonic = true;
    let mut single_range_start: Option<u64> = None;
    let mut max_rows = 0u64;

    while let Some(segment) = next_wire_segment(&mut cursor, true)? {
        seg_count += 1;
        if seg_count > INLINE_WIRE_LOOKUP_MAX_SEGMENTS {
            return None;
        }
        max_rows = max_rows.checked_add(segment.max_rows_upper_bound())?;
        if max_rows > u64::from(u32::MAX) + 1 {
            return None;
        }
        if let Some((seg_min, seg_max)) = segment.declared_bounds() {
            let prior_max = prev_max;
            if let Some(prev) = prior_max
                && seg_min <= prev
            {
                is_monotonic = false;
            }
            global_min = Some(global_min.map_or(seg_min, |m| m.min(seg_min)));
            global_max = Some(global_max.map_or(seg_max, |m| m.max(seg_max)));
            prev_max = Some(seg_max);
            non_empty_count += 1;
            // Fold contiguous adjacent `Range` segments (`0..2`, `2..4`) into one
            // `single_range_start`, matching `read_row_ids`'s `push_range` folding.
            single_range_start = match (single_range_start, non_empty_count, segment) {
                (_, 1, WireSegment::Range { start, .. }) => Some(start),
                (Some(first), _, WireSegment::Range { start, .. })
                    if prior_max.is_some_and(|prev| prev.checked_add(1) == Some(start)) =>
                {
                    Some(first)
                }
                _ => None,
            };
        }
    }

    match (global_min, global_max) {
        (Some(min), Some(max)) => {
            if !is_monotonic {
                verify_non_monotonic_disjoint(bytes, non_empty_count)?;
            }
            Some(InlineRowIdSpan::NonEmpty {
                min,
                max,
                single_range_start,
                is_monotonic,
            })
        }
        _ => Some(InlineRowIdSpan::Empty),
    }
}

#[inline]
fn resolve_segment_queries(
    segment: WireSegment<'_>,
    sorted_unique_ids: &[u64],
    q_start: usize,
    q_end: usize,
    row_offset: u64,
    need_next_offset: bool,
    out: &mut [Option<u32>],
) -> Option<u64> {
    match segment {
        WireSegment::Range { start, end } => {
            for i in q_start..q_end {
                let off = (row_offset + (sorted_unique_ids[i] - start)) as u32;
                if out[i].replace(off).is_some() {
                    return None;
                }
            }
            Some(if need_next_offset {
                row_offset + (end - start)
            } else {
                row_offset
            })
        }
        WireSegment::SortedArray(arr) => {
            for i in q_start..q_end {
                if let Ok(pos) = arr.binary_search(sorted_unique_ids[i]) {
                    let off = (row_offset + pos as u64) as u32;
                    if out[i].replace(off).is_some() {
                        return None;
                    }
                }
            }
            Some(if need_next_offset {
                row_offset + arr.len() as u64
            } else {
                row_offset
            })
        }
        WireSegment::RangeWithHoles { start, end, holes } => {
            for i in q_start..q_end {
                let id = sorted_unique_ids[i];
                if let Err(holes_before) = holes.binary_search(id) {
                    let off = (row_offset + (id - start) - holes_before as u64) as u32;
                    if out[i].replace(off).is_some() {
                        return None;
                    }
                }
            }
            Some(if need_next_offset {
                row_offset + (end - start) - holes.len() as u64
            } else {
                row_offset
            })
        }
        WireSegment::RangeWithBitmap { start, bitmap, .. } => {
            let mut byte_pos = 0usize;
            let mut ones_before_byte = 0usize;
            for i in q_start..q_end {
                let bit_idx = (sorted_unique_ids[i] - start) as usize;
                let target_byte = bit_idx / 8;
                let bit_in_byte = bit_idx % 8;
                if (bitmap[target_byte] & (1u8 << bit_in_byte)) != 0 {
                    if target_byte > byte_pos {
                        ones_before_byte += count_ones(&bitmap[byte_pos..target_byte]);
                        byte_pos = target_byte;
                    }
                    let mask = (1u8 << bit_in_byte) - 1;
                    let prior_in_byte = (bitmap[target_byte] & mask).count_ones() as usize;
                    let off = (row_offset + (ones_before_byte + prior_in_byte) as u64) as u32;
                    if out[i].replace(off).is_some() {
                        return None;
                    }
                }
            }
            Some(if need_next_offset {
                ones_before_byte += count_ones(&bitmap[byte_pos..]);
                row_offset + ones_before_byte as u64
            } else {
                row_offset
            })
        }
    }
}

/// Resolve strictly sorted, deduplicated `sorted_unique_ids` directly against
/// an inline `RowIdSequence` wire buffer that previously passed
/// [`inspect_inline_row_id_span`].
///
/// Returns one physical row offset per input ID in `sorted_unique_ids` order,
/// or `None` if `bytes` fails wire parsing or encounters an unexpected duplicate
/// (caller falls back to the general path).
///
/// Workspace-internal helper shared by `lance-table-runtime` and `lance`.
#[doc(hidden)]
pub fn lookup_inline_row_ids(
    bytes: &[u8],
    sorted_unique_ids: &[u64],
    is_monotonic: bool,
) -> Option<Vec<Option<u32>>> {
    let mut out = vec![None; sorted_unique_ids.len()];
    if sorted_unique_ids.is_empty() {
        return Some(out);
    }

    let mut cursor = bytes;
    let mut row_offset = 0u64;

    if is_monotonic {
        let mut q = 0usize;
        while q < sorted_unique_ids.len() {
            let Some(segment) = next_wire_segment(&mut cursor, false)? else {
                break;
            };
            let Some((seg_min, seg_max)) = segment.declared_bounds() else {
                continue;
            };
            while q < sorted_unique_ids.len() && sorted_unique_ids[q] < seg_min {
                q += 1;
            }
            if q >= sorted_unique_ids.len() {
                break;
            }
            if sorted_unique_ids[q] > seg_max {
                row_offset += segment.exact_len();
                continue;
            }
            let q_start = q;
            while q < sorted_unique_ids.len() && sorted_unique_ids[q] <= seg_max {
                q += 1;
            }
            let q_end = q;
            let has_more_queries = q_end < sorted_unique_ids.len();
            row_offset = resolve_segment_queries(
                segment,
                sorted_unique_ids,
                q_start,
                q_end,
                row_offset,
                has_more_queries,
                &mut out,
            )?;
        }
    } else {
        let first_q = sorted_unique_ids[0];
        let last_q = sorted_unique_ids[sorted_unique_ids.len() - 1];
        while let Some(segment) = next_wire_segment(&mut cursor, false)? {
            let Some((seg_min, seg_max)) = segment.declared_bounds() else {
                continue;
            };
            if last_q < seg_min || first_q > seg_max {
                row_offset += segment.exact_len();
                continue;
            }
            let q_start = sorted_unique_ids.partition_point(|&id| id < seg_min);
            let q_end = q_start + sorted_unique_ids[q_start..].partition_point(|&id| id <= seg_max);
            if q_start == q_end {
                row_offset += segment.exact_len();
                continue;
            }
            row_offset = resolve_segment_queries(
                segment,
                sorted_unique_ids,
                q_start,
                q_end,
                row_offset,
                !cursor.is_empty(),
                &mut out,
            )?;
        }
    }

    Some(out)
}

/// Fast O(1) wire check for whether the first segment of an inline
/// `RowIdSequence` buffer is a `U64Segment::Range`.
///
/// Used to avoid dispatching `InlineRangeWireIndex::try_build` to the CPU pool
/// for `RangeWithBitmap` / `SortedArray` / `RangeWithHoles` / `Array` buffers.
#[doc(hidden)]
pub fn is_first_segment_wire_range(bytes: &[u8]) -> bool {
    if bytes.is_empty() {
        return false;
    }
    let mut pos = 0usize;
    matches!(next_wire_range(bytes, &mut pos), Ok(WireRange::Range(_)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rowids::bitmap::Bitmap;
    use crate::rowids::encoded_array::EncodedU64Array;
    use crate::rowids::{FragmentRowIdIndex, RowIdIndex, RowIdSequence, U64Segment, write_row_ids};
    use lance_core::utils::deletion::DeletionVector;
    use std::sync::Arc;

    fn index_oracle(seq: &RowIdSequence, ids: &[u64]) -> Vec<Option<u32>> {
        let index = RowIdIndex::new(&[FragmentRowIdIndex {
            fragment_id: 0,
            row_id_sequence: Arc::new(seq.clone()),
            deletion_vector: Arc::new(DeletionVector::default()),
        }])
        .unwrap();
        index
            .get_many(ids)
            .unwrap()
            .into_iter()
            .map(|addr| addr.map(|a| a.row_offset()))
            .collect()
    }

    #[test]
    fn wire_lookup_matches_row_id_index_across_all_sorted_encodings() {
        let mut bm = Bitmap::new_empty(16);
        bm.set(2);
        bm.set(5);
        bm.set(13);
        let seq = RowIdSequence(vec![
            U64Segment::Range(0..5),
            U64Segment::RangeWithHoles {
                range: 10..20,
                holes: EncodedU64Array::from(vec![11, 14, 19]),
            },
            U64Segment::RangeWithBitmap {
                range: 30..46,
                bitmap: bm,
            },
            U64Segment::SortedArray(EncodedU64Array::from(vec![100, 150, 200])),
            U64Segment::SortedArray(EncodedU64Array::from(vec![100_000, 200_000])),
            U64Segment::SortedArray(EncodedU64Array::U64(vec![1 << 40, u64::MAX])),
        ]);
        let bytes = write_row_ids(&seq);
        assert_eq!(
            inspect_inline_row_id_span(&bytes),
            Some(InlineRowIdSpan::NonEmpty {
                min: 0,
                max: u64::MAX,
                single_range_start: None,
                is_monotonic: true,
            })
        );

        let queries = vec![
            0,
            4,
            5,
            10,
            11,
            12,
            14,
            18,
            19,
            30,
            32,
            35,
            43,
            45,
            99,
            100,
            150,
            200,
            100_000,
            200_000,
            1 << 40,
            u64::MAX,
        ];
        assert_eq!(
            lookup_inline_row_ids(&bytes, &queries, true).unwrap(),
            index_oracle(&seq, &queries)
        );
    }

    #[test]
    fn declared_bounds_preserved_when_bitmap_endpoints_are_holes() {
        let mut bm = Bitmap::new_empty(3);
        bm.set(1);
        bm.set(2);
        let seq = RowIdSequence(vec![U64Segment::RangeWithBitmap {
            range: 10..13,
            bitmap: bm,
        }]);
        let bytes = write_row_ids(&seq);
        assert_eq!(
            inspect_inline_row_id_span(&bytes),
            Some(InlineRowIdSpan::NonEmpty {
                min: 10,
                max: 12,
                single_range_start: None,
                is_monotonic: true,
            })
        );
        assert_eq!(
            lookup_inline_row_ids(&bytes, &[10, 11, 12], true).unwrap(),
            vec![None, Some(0), Some(1)]
        );
    }

    #[test]
    fn non_monotonic_disjoint_bitmap_and_sorted_arrays_match_oracle_and_reject_collisions() {
        // Exact compaction-after-update shape: RangeWithBitmap over 100..120
        // with bits 105, 115 cleared, followed by out-of-order SortedArrays
        // spanning 10..20 and overlapping 105, 115, 120.
        let mut bm = Bitmap::new_full(20);
        bm.clear(5); // id 105 moved to updated SortedArray
        bm.clear(15); // id 115 moved to updated SortedArray
        let seq = RowIdSequence(vec![
            U64Segment::RangeWithBitmap {
                range: 100..120,
                bitmap: bm.clone(),
            },
            U64Segment::SortedArray(EncodedU64Array::from(vec![10, 15, 20])),
            U64Segment::SortedArray(EncodedU64Array::from(vec![105, 115, 120])),
        ]);
        let bytes = write_row_ids(&seq);
        assert_eq!(
            inspect_inline_row_id_span(&bytes),
            Some(InlineRowIdSpan::NonEmpty {
                min: 10,
                max: 120,
                single_range_start: None,
                is_monotonic: false,
            })
        );
        let queries = vec![0, 10, 15, 20, 99, 100, 104, 105, 106, 115, 119, 120, 121];
        assert_eq!(
            lookup_inline_row_ids(&bytes, &queries, false).unwrap(),
            index_oracle(&seq, &queries)
        );

        // Collision: id 106 is live in both RangeWithBitmap and SortedArray -> rejected.
        let colliding = RowIdSequence(vec![
            U64Segment::RangeWithBitmap {
                range: 100..120,
                bitmap: bm,
            },
            U64Segment::SortedArray(EncodedU64Array::from(vec![105, 106, 120])),
        ]);
        assert!(inspect_inline_row_id_span(&write_row_ids(&colliding)).is_none());
    }

    #[test]
    fn adjacent_wire_ranges_fold_into_single_range_start() {
        use crate::format::pb;
        use prost::Message;

        let make_ranges = |ranges: &[(u64, u64)]| {
            pb::RowIdSequence {
                segments: ranges
                    .iter()
                    .map(|&(start, end)| pb::U64Segment {
                        segment: Some(pb::u64_segment::Segment::Range(pb::u64_segment::Range {
                            start,
                            end,
                        })),
                    })
                    .collect(),
            }
            .encode_to_vec()
        };

        // Contiguous `0..2` + `2..4` folds to `single_range_start: Some(0)`.
        assert_eq!(
            inspect_inline_row_id_span(&make_ranges(&[(0, 2), (2, 4)])),
            Some(InlineRowIdSpan::NonEmpty {
                min: 0,
                max: 3,
                single_range_start: Some(0),
                is_monotonic: true,
            })
        );
        // Non-contiguous `0..2` + `3..5` does not fold.
        assert_eq!(
            inspect_inline_row_id_span(&make_ranges(&[(0, 2), (3, 5)])),
            Some(InlineRowIdSpan::NonEmpty {
                min: 0,
                max: 4,
                single_range_start: None,
                is_monotonic: true,
            })
        );
    }

    #[test]
    fn rejects_unsupported_overlapping_oversized_and_corrupt_sequences() {
        // Unsorted Array rejected.
        let unsorted = RowIdSequence(vec![U64Segment::Array(EncodedU64Array::U64(vec![3, 1, 2]))]);
        assert!(inspect_inline_row_id_span(&write_row_ids(&unsorted)).is_none());

        // Overlapping segments rejected.
        let overlapping = RowIdSequence(vec![U64Segment::Range(0..10), U64Segment::Range(9..20)]);
        assert!(inspect_inline_row_id_span(&write_row_ids(&overlapping)).is_none());

        // > INLINE_WIRE_LOOKUP_MAX_SEGMENTS rejected so InlineRangeWireIndex handles it.
        let many_ranges = RowIdSequence(
            (0..=(INLINE_WIRE_LOOKUP_MAX_SEGMENTS as u64))
                .map(|i| U64Segment::Range((i * 2)..(i * 2 + 1)))
                .collect(),
        );
        assert!(inspect_inline_row_id_span(&write_row_ids(&many_ranges)).is_none());

        // > INLINE_WIRE_LOOKUP_MAX_BYTES rejected.
        let huge_bm = RowIdSequence(vec![U64Segment::RangeWithBitmap {
            range: 0..((INLINE_WIRE_LOOKUP_MAX_BYTES as u64 + 64) * 8),
            bitmap: Bitmap::new_full((INLINE_WIRE_LOOKUP_MAX_BYTES + 64) * 8),
        }]);
        assert!(inspect_inline_row_id_span(&write_row_ids(&huge_bm)).is_none());

        // Corrupt padding bits rejected.
        let mut raw = write_row_ids(&RowIdSequence(vec![U64Segment::RangeWithBitmap {
            range: 0..3,
            bitmap: Bitmap::new_full(3),
        }]));
        *raw.last_mut().unwrap() |= 0b1000_0000;
        assert!(inspect_inline_row_id_span(&raw).is_none());
    }

    #[test]
    fn first_segment_wire_range_check_handles_canonical_non_minimal_and_non_range() {
        let range_bytes = write_row_ids(&RowIdSequence(vec![U64Segment::Range(0..10)]));
        assert!(is_first_segment_wire_range(&range_bytes));

        let mut non_minimal = Vec::with_capacity(range_bytes.len() + 1);
        non_minimal.extend_from_slice(&[0x8a, 0x00]);
        non_minimal.extend_from_slice(&range_bytes[1..]);
        assert!(is_first_segment_wire_range(&non_minimal));

        let bm_bytes = write_row_ids(&RowIdSequence(vec![U64Segment::RangeWithBitmap {
            range: 0..16,
            bitmap: Bitmap::new_full(16),
        }]));
        assert!(!is_first_segment_wire_range(&bm_bytes));
        assert!(!is_first_segment_wire_range(&[]));
        assert!(!is_first_segment_wire_range(&[0xff, 0xff]));
    }
}
