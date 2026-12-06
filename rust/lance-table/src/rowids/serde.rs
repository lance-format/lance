// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use crate::{format::pb, rowids::bitmap::Bitmap};
use lance_core::{Error, Result};

use super::{RowIdSequence, U64Segment, encoded_array::EncodedU64Array};
use num_traits::ops::bytes::ToBytes;
use std::ops::Range;

use prost::Message;
use prost::encoding::{DecodeContext, WireType, decode_key, decode_varint, skip_field};

const ROW_ID_METADATA: &str = "row ID metadata";

pub(super) fn corrupt_row_id_metadata(message: impl Into<String>) -> Error {
    Error::corrupt_file_named(ROW_ID_METADATA, message)
}

fn validate_range(segment_type: &str, start: u64, end: u64) -> Result<usize> {
    let len = end.checked_sub(start).ok_or_else(|| {
        corrupt_row_id_metadata(format!(
            "{segment_type} range start {start} exceeds end {end}"
        ))
    })?;
    usize::try_from(len).map_err(|_| {
        corrupt_row_id_metadata(format!(
            "{segment_type} range length {len} for start {start} and end {end} exceeds usize::MAX"
        ))
    })
}

fn validate_packed_array_length(array_type: &str, byte_len: usize, width: usize) -> Result<()> {
    if !byte_len.is_multiple_of(width) {
        return Err(corrupt_row_id_metadata(format!(
            "encoded {array_type} array byte length {byte_len} is not a multiple of element width {width}"
        )));
    }
    Ok(())
}

/// Find the first pair of neighbours that is not strictly increasing.
///
/// Both `RangeWithHoles` holes and `SortedArray` values are documented as
/// strictly increasing, so equal neighbours are as corrupt as descending ones:
/// `SegmentStats::n_holes` derives the hole count by subtracting the value
/// count from the slot span, which underflows once a value is repeated.
fn first_non_increasing_pair(array: &EncodedU64Array) -> Option<(usize, u64, u64)> {
    // Offsets share one base, so their order is the values' order. One pass
    // over the packed slice in blocks: a branch-free reduction per block
    // vectorizes, and the first block that fails is scanned for the index,
    // so a bad pair is found after at most one extra block.
    fn find<T: Ord>(values: &[T]) -> Option<usize> {
        const BLOCK: usize = 64;
        let mut at = 0;
        while at + 1 < values.len() {
            let end = (at + BLOCK).min(values.len() - 1);
            let pairs = || values[at..end].iter().zip(&values[at + 1..=end]);
            if !pairs().fold(true, |sorted, (previous, next)| sorted & (previous < next)) {
                return pairs()
                    .position(|(previous, next)| previous >= next)
                    .map(|offset| at + offset);
            }
            at = end;
        }
        None
    }
    let index = match array {
        EncodedU64Array::U16 { offsets, .. } => find(offsets),
        EncodedU64Array::U32 { offsets, .. } => find(offsets),
        EncodedU64Array::U64(values) => find(values),
    }?;
    Some((index, array.get(index)?, array.get(index + 1)?))
}

/// Consecutive `Range` segments this far apart are not folded into one
/// [`U64Segment::Ranges`]: a compacted fragment holds pieces of far-apart
/// source fragments, and a `Ranges` spanning the gap between them is one
/// interval covering every other piece in between, which makes the row id
/// index merge or probe them all (278 GB of merged map on one table).
const FOLD_GAP: u64 = 1 << 16;

/// Add a non-empty range to the run of consecutive, sorted, disjoint `Range`
/// segments being folded into one [`U64Segment::Ranges`], merging an adjacent
/// one and flushing the run first when `range` does not continue it or sits
/// more than [`FOLD_GAP`] past it.
///
/// A table whose deletions cluster is written as many small `Range` segments
/// (see `RowIdSequence::reencode`). Kept as separate segments they
/// would cost a heap-allocated enum each and linear scans in every lookup;
/// folded, they are two `u32` per range and a binary search.
fn push_range(pending: &mut Vec<Range<u64>>, out: &mut Vec<U64Segment>, range: Range<u64>) {
    match pending.last_mut() {
        Some(last) if last.end == range.start => last.end = range.end,
        Some(last) if last.end > range.start || range.start - last.end > FOLD_GAP => {
            flush_ranges(pending, out);
            pending.push(range);
        }
        _ => pending.push(range),
    }
}

fn flush_ranges(pending: &mut Vec<Range<u64>>, out: &mut Vec<U64Segment>) {
    match U64Segment::from_sorted_ranges(pending.as_slice()) {
        Some(segment) => out.push(segment),
        // A single range, or a run wider than the compact form can index.
        None => out.extend(pending.iter().cloned().map(U64Segment::Range)),
    }
    pending.clear();
}

impl TryFrom<pb::RowIdSequence> for RowIdSequence {
    type Error = Error;

    /// Goes through [`read_row_ids`] so the proto and wire paths fold `Range`
    /// runs the same way.
    fn try_from(pb: pb::RowIdSequence) -> Result<Self> {
        read_row_ids(&pb.encode_to_vec())
    }
}

impl TryFrom<pb::U64Segment> for U64Segment {
    type Error = Error;

    fn try_from(pb: pb::U64Segment) -> Result<Self> {
        use pb::u64_segment as pb_seg;
        use pb::u64_segment::Segment::*;
        match pb.segment {
            Some(Range(pb_seg::Range { start, end })) => {
                validate_range("Range", start, end)?;
                Ok(Self::Range(start..end))
            }
            Some(RangeWithHoles(pb_seg::RangeWithHoles { start, end, holes })) => {
                validate_range("RangeWithHoles", start, end)?;
                let holes = holes
                    .ok_or_else(|| {
                        corrupt_row_id_metadata("RangeWithHoles is missing its holes array")
                    })?
                    .try_into()?;
                if let Some((index, previous, next)) = first_non_increasing_pair(&holes) {
                    return Err(corrupt_row_id_metadata(format!(
                        "RangeWithHoles values are not strictly increasing at indices {index} and {}: {previous} is not less than {next}",
                        index + 1
                    )));
                }
                if let Some(hole) = holes.iter().find(|hole| *hole < start || *hole >= end) {
                    return Err(corrupt_row_id_metadata(format!(
                        "RangeWithHoles hole {hole} is outside the range {start}..{end}"
                    )));
                }
                Ok(Self::RangeWithHoles {
                    range: start..end,
                    holes,
                })
            }
            Some(RangeWithBitmap(pb_seg::RangeWithBitmap { start, end, bitmap })) => {
                let range_len = validate_range("RangeWithBitmap", start, end)?;
                let expected_bitmap_len = range_len.div_ceil(8);
                if bitmap.len() != expected_bitmap_len {
                    return Err(corrupt_row_id_metadata(format!(
                        "RangeWithBitmap byte length {} does not match expected {expected_bitmap_len} for range start {start}, end {end}, and length {range_len}",
                        bitmap.len()
                    )));
                }
                let remainder = range_len % 8;
                if remainder != 0 {
                    let padding_mask = !((1_u8 << remainder) - 1);
                    let last_byte = bitmap[expected_bitmap_len - 1];
                    if last_byte & padding_mask != 0 {
                        return Err(corrupt_row_id_metadata(format!(
                            "RangeWithBitmap padding bits must be zero for range start {start}, end {end}, and length {range_len}: last byte {last_byte:#04x} has padding mask {padding_mask:#04x} set"
                        )));
                    }
                }
                Ok(Self::RangeWithBitmap {
                    range: start..end,
                    bitmap: Bitmap::from_parts(bitmap, range_len),
                })
            }
            Some(SortedArray(array)) => {
                let array = EncodedU64Array::try_from(array)?;
                if let Some((index, previous, next)) = first_non_increasing_pair(&array) {
                    return Err(corrupt_row_id_metadata(format!(
                        "SortedArray values are not strictly increasing at indices {index} and {}: {previous} is not less than {next}",
                        index + 1
                    )));
                }
                Ok(Self::SortedArray(array))
            }
            Some(Array(array)) => Ok(Self::Array(EncodedU64Array::try_from(array)?)),
            // TODO: why non-exhaustive?
            // Some(_) => Err(Error::invalid_input("unknown segment type")),
            None => Err(corrupt_row_id_metadata("missing row ID segment type")),
        }
    }
}

impl TryFrom<pb::EncodedU64Array> for EncodedU64Array {
    type Error = Error;

    fn try_from(pb: pb::EncodedU64Array) -> Result<Self> {
        use pb::encoded_u64_array as pb_arr;
        use pb::encoded_u64_array::Array::*;
        match pb.array {
            Some(U16Array(pb_arr::U16Array { base, offsets })) => {
                validate_packed_array_length("u16", offsets.len(), 2)?;
                let offsets = offsets
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|chunk| u16::from_le_bytes(*chunk))
                    .collect::<Vec<_>>();
                if let Some(max_offset) = offsets.iter().copied().max()
                    && base.checked_add(u64::from(max_offset)).is_none()
                {
                    return Err(corrupt_row_id_metadata(format!(
                        "U16Array base {base} plus maximum offset {max_offset} overflows u64"
                    )));
                }
                Ok(Self::U16 { base, offsets })
            }
            Some(U32Array(pb_arr::U32Array { base, offsets })) => {
                validate_packed_array_length("u32", offsets.len(), 4)?;
                let offsets = offsets
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|chunk| u32::from_le_bytes(*chunk))
                    .collect::<Vec<_>>();
                if let Some(max_offset) = offsets.iter().copied().max()
                    && base.checked_add(u64::from(max_offset)).is_none()
                {
                    return Err(corrupt_row_id_metadata(format!(
                        "U32Array base {base} plus maximum offset {max_offset} overflows u64"
                    )));
                }
                Ok(Self::U32 { base, offsets })
            }
            Some(U64Array(pb_arr::U64Array { values })) => {
                validate_packed_array_length("u64", values.len(), 8)?;
                let values = values
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|chunk| u64::from_le_bytes(*chunk))
                    .collect();
                Ok(Self::U64(values))
            }
            // TODO: shouldn't this enum be non-exhaustive?
            // Some(_) => Err(Error::invalid_input("unknown array type")),
            None => Err(corrupt_row_id_metadata("missing encoded row ID array type")),
        }
    }
}

impl From<RowIdSequence> for pb::RowIdSequence {
    fn from(sequence: RowIdSequence) -> Self {
        let segments = sequence
            .0
            .into_iter()
            .flat_map(|segment| match segment {
                // On the wire a run of ranges is just its `Range` segments, which
                // every reader understands; `read_row_ids` folds them back
                // together.
                U64Segment::Ranges { range, runs } => runs
                    .present_ranges()
                    .map(|present| {
                        U64Segment::Range(
                            range.start + present.start as u64..range.start + present.end as u64,
                        )
                    })
                    .map(pb::U64Segment::from)
                    .collect::<Vec<_>>(),
                other => vec![pb::U64Segment::from(other)],
            })
            .collect();
        Self { segments }
    }
}

impl From<U64Segment> for pb::U64Segment {
    fn from(segment: U64Segment) -> Self {
        match segment {
            U64Segment::Range(range) => Self {
                segment: Some(pb::u64_segment::Segment::Range(pb::u64_segment::Range {
                    start: range.start,
                    end: range.end,
                })),
            },
            U64Segment::RangeWithHoles { range, holes } => Self {
                segment: Some(pb::u64_segment::Segment::RangeWithHoles(
                    pb::u64_segment::RangeWithHoles {
                        start: range.start,
                        end: range.end,
                        holes: Some(holes.into()),
                    },
                )),
            },
            U64Segment::RangeWithBitmap { range, bitmap } => Self {
                segment: Some(pb::u64_segment::Segment::RangeWithBitmap(
                    pb::u64_segment::RangeWithBitmap {
                        start: range.start,
                        end: range.end,
                        bitmap: bitmap.into_bytes(),
                    },
                )),
            },
            // A run of ranges has no message of its own: `pb::RowIdSequence`
            // writes it as its `Range` segments. Nothing else produces this
            // variant (`from_slice`, `mask` and `slice` never pick it), so a
            // standalone conversion is a caller bug rather than an encoding.
            U64Segment::Ranges { .. } => {
                unreachable!("U64Segment::Ranges is only serialized as part of a RowIdSequence")
            }
            U64Segment::SortedArray(array) => Self {
                segment: Some(pb::u64_segment::Segment::SortedArray(array.into())),
            },
            U64Segment::Array(array) => Self {
                segment: Some(pb::u64_segment::Segment::Array(array.into())),
            },
        }
    }
}

/// Little-endian bytes of packed `values`, written in one pass into a buffer
/// of the final size.
fn le_bytes<T: ToBytes>(values: &[T]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(std::mem::size_of_val(values));
    for value in values {
        bytes.extend_from_slice(value.to_le_bytes().as_ref());
    }
    bytes
}

impl From<EncodedU64Array> for pb::EncodedU64Array {
    fn from(array: EncodedU64Array) -> Self {
        match array {
            EncodedU64Array::U16 { base, offsets } => Self {
                array: Some(pb::encoded_u64_array::Array::U16Array(
                    pb::encoded_u64_array::U16Array {
                        base,
                        offsets: le_bytes(&offsets),
                    },
                )),
            },
            EncodedU64Array::U32 { base, offsets } => Self {
                array: Some(pb::encoded_u64_array::Array::U32Array(
                    pb::encoded_u64_array::U32Array {
                        base,
                        offsets: le_bytes(&offsets),
                    },
                )),
            },
            EncodedU64Array::U64(values) => Self {
                array: Some(pb::encoded_u64_array::Array::U64Array(
                    pb::encoded_u64_array::U64Array {
                        values: le_bytes(&values),
                    },
                )),
            },
        }
    }
}

/// Serialize a rowid sequence to a buffer.
pub fn write_row_ids(sequence: &RowIdSequence) -> Vec<u8> {
    let pb_sequence = pb::RowIdSequence::from(sequence.clone());
    pb_sequence.encode_to_vec()
}

/// Deserialize a rowid sequence from some bytes.
///
/// Walks the `RowIdSequence` wire format directly: a sequence written as
/// `Range` segments can hold tens of millions of them, and decoding through
/// `pb::RowIdSequence` would materialize a proto message per segment before
/// folding. Plain `Range` segments are read straight into the fold, everything
/// else goes through prost.
pub fn read_row_ids(mut buf: &[u8]) -> Result<RowIdSequence> {
    let corrupt = |error: prost::DecodeError| {
        corrupt_row_id_metadata(format!("failed to decode row ID sequence: {error}"))
    };
    let mut segments = Vec::new();
    let mut pending: Vec<Range<u64>> = Vec::new();
    while !buf.is_empty() {
        let (field, wire_type) = decode_key(&mut buf).map_err(corrupt)?;
        if field != 1 || wire_type != WireType::LengthDelimited {
            return Err(corrupt_row_id_metadata(format!(
                "unexpected field {field} with wire type {wire_type:?} in row ID sequence"
            )));
        }
        let len = decode_varint(&mut buf).map_err(corrupt)? as usize;
        if len > buf.len() {
            return Err(corrupt_row_id_metadata(format!(
                "row ID segment of {len} bytes exceeds the {} remaining",
                buf.len()
            )));
        }
        let (segment, rest) = buf.split_at(len);
        buf = rest;
        match plain_range(segment) {
            Some(range) => push_range(&mut pending, &mut segments, range),
            None => {
                flush_ranges(&mut pending, &mut segments);
                let segment = pb::U64Segment::decode(segment).map_err(corrupt)?;
                segments.push(U64Segment::try_from(segment)?);
            }
        }
    }
    flush_ranges(&mut pending, &mut segments);
    // Each segment length fits a usize on its own, but the total need not fit a u64.
    // Reject that here so `RowIdSequence::len()` stays total for anything decoded.
    segments
        .iter()
        .try_fold(0_u64, |total, segment| {
            total.checked_add(segment.len() as u64)
        })
        .ok_or_else(|| {
            corrupt_row_id_metadata(format!(
                "row ID sequence of {} segments has a total length exceeding u64::MAX",
                segments.len()
            ))
        })?;
    Ok(RowIdSequence(segments))
}

/// The non-empty range of a serialized `U64Segment` that holds nothing but a
/// `Range`; `None` for any other shape, which prost decodes instead.
fn plain_range(mut bytes: &[u8]) -> Option<Range<u64>> {
    let (field, wire_type) = decode_key(&mut bytes).ok()?;
    if field != 1 || wire_type != WireType::LengthDelimited {
        return None;
    }
    let len = decode_varint(&mut bytes).ok()? as usize;
    if len != bytes.len() {
        return None;
    }
    let (mut start, mut end) = (0_u64, 0_u64);
    while !bytes.is_empty() {
        let (field, wire_type) = decode_key(&mut bytes).ok()?;
        if wire_type != WireType::Varint {
            return None;
        }
        let value = decode_varint(&mut bytes).ok()?;
        match field {
            1 => start = value,
            2 => end = value,
            _ => return None,
        }
    }
    (start < end).then_some(start..end)
}

/// Fast protobuf u64 varint decoder operating directly on `(buf, pos)`.
///
/// Mirrors `prost::encoding::decode_varint` (rejecting truncated varints and
/// 10th-byte overflows `> 1`).
#[inline]
fn decode_varint_at(buf: &[u8], pos: &mut usize) -> Option<u64> {
    let b0 = *buf.get(*pos)?;
    if b0 < 0x80 {
        *pos += 1;
        return Some(u64::from(b0));
    }
    let mut value = u64::from(b0 & 0x7f);
    let mut i = *pos + 1;
    let mut shift = 7u32;
    while i < buf.len() {
        let b = buf[i];
        i += 1;
        if shift == 63 && b > 1 {
            return None;
        }
        value |= u64::from(b & 0x7f) << shift;
        if b < 0x80 {
            *pos = i;
            return Some(value);
        }
        shift += 7;
        if shift > 63 {
            return None;
        }
    }
    None
}

/// Fast unrolled varint decoder for values up to 5 bytes (up to `2^35 - 1`),
/// falling back to [`decode_varint_at`] for wider values.
#[inline(always)]
fn decode_varint_fast(buf: &[u8], pos: &mut usize) -> Option<u64> {
    let p = *pos;
    if let Some(chunk) = buf.get(p..p + 5) {
        let b0 = chunk[0];
        if b0 < 0x80 {
            *pos = p + 1;
            return Some(u64::from(b0));
        }
        let b1 = chunk[1];
        let mut v = u64::from(b0 & 0x7f) | (u64::from(b1 & 0x7f) << 7);
        if b1 < 0x80 {
            *pos = p + 2;
            return Some(v);
        }
        let b2 = chunk[2];
        v |= u64::from(b2 & 0x7f) << 14;
        if b2 < 0x80 {
            *pos = p + 3;
            return Some(v);
        }
        let b3 = chunk[3];
        v |= u64::from(b3 & 0x7f) << 21;
        if b3 < 0x80 {
            *pos = p + 4;
            return Some(v);
        }
        let b4 = chunk[4];
        v |= u64::from(b4 & 0x7f) << 28;
        if b4 < 0x80 {
            *pos = p + 5;
            return Some(v);
        }
    }
    decode_varint_at(buf, pos)
}

/// Result of reading one serialized `U64Segment` entry from a `RowIdSequence`
/// wire buffer.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum WireRange {
    Range(Range<u64>),
    NonRange,
}

/// Decode the next `U64Segment` from a raw `RowIdSequence` protobuf buffer,
/// advancing `*pos`.
///
/// Uses a zero-allocation fast path for canonical `Range { start, end }`
/// entries and falls back to `prost` for unusual `Range` wire layouts (e.g.,
/// empty `Range`, reordered fields, or unknown fields), returning
/// `WireRange::NonRange` for any other `U64Segment` variant.
#[inline]
pub(super) fn next_wire_range(buf: &[u8], pos: &mut usize) -> Result<WireRange> {
    let start_pos = *pos;
    // Ultra-fast canonical path: `0x0a <outer_len> 0x0a <inner_len> 0x08 <start> 0x10 <end>`
    // with `start <= end`. Any malformed, reversed, empty-field, or non-Range
    // layout falls through to full validation below.
    if start_pos + 26 <= buf.len() {
        let s = &buf[start_pos..start_pos + 26];
        let outer_len = s[1] as usize;
        if s[0] == 0x0a
            && (6..=24).contains(&outer_len)
            && s[2] == 0x0a
            && s[3] as usize == outer_len - 2
            && s[4] == 0x08
        {
            let mut p = 5usize;
            if let Some(start) = decode_varint_fast(s, &mut p)
                && p < 2 + outer_len
                && s[p] == 0x10
            {
                p += 1;
                if let Some(end) = decode_varint_fast(s, &mut p)
                    && p == 2 + outer_len
                    && start <= end
                {
                    *pos = start_pos + 2 + outer_len;
                    return Ok(WireRange::Range(start..end));
                }
            }
        }
    }

    let first = *buf.get(start_pos).ok_or_else(|| {
        corrupt_row_id_metadata("unexpected end of row ID sequence buffer".to_owned())
    })?;
    // Outer field 1, wire type LengthDelimited = (1 << 3) | 2 = 0x0a.
    let seg_end = if first == 0x0a {
        *pos = start_pos + 1;
        let len = decode_varint_at(buf, pos).ok_or_else(|| {
            corrupt_row_id_metadata("failed to decode row ID segment length varint".to_owned())
        })?;
        let len = usize::try_from(len).map_err(|_| {
            corrupt_row_id_metadata(format!("row ID segment length {len} exceeds usize::MAX"))
        })?;
        pos.checked_add(len)
            .filter(|&end| end <= buf.len())
            .ok_or_else(|| {
                corrupt_row_id_metadata(format!(
                    "row ID segment of {len} bytes exceeds the {} remaining",
                    buf.len() - *pos
                ))
            })?
    } else {
        let mut slice = &buf[start_pos..];
        let (field, wire_type) = decode_key(&mut slice).map_err(|error| {
            corrupt_row_id_metadata(format!("failed to decode row ID sequence: {error}"))
        })?;
        if field != 1 || wire_type != WireType::LengthDelimited {
            return Err(corrupt_row_id_metadata(format!(
                "unexpected field {field} with wire type {wire_type:?} in row ID sequence"
            )));
        }
        let len = decode_varint(&mut slice).map_err(|error| {
            corrupt_row_id_metadata(format!("failed to decode row ID sequence: {error}"))
        })?;
        let len = usize::try_from(len).map_err(|_| {
            corrupt_row_id_metadata(format!("row ID segment length {len} exceeds usize::MAX"))
        })?;
        let seg_start = buf.len() - slice.len();
        *pos = seg_start;
        seg_start
            .checked_add(len)
            .filter(|&end| end <= buf.len())
            .ok_or_else(|| {
                corrupt_row_id_metadata(format!(
                    "row ID segment of {len} bytes exceeds the {} remaining",
                    buf.len() - seg_start
                ))
            })?
    };

    let seg_start = *pos;
    *pos = seg_end;
    let seg = &buf[seg_start..seg_end];

    // Fast path: canonical `U64Segment::Range` -> 0x0a <inner_len> [0x08 <start>] [0x10 <end>].
    if let Some(&0x0a) = seg.first() {
        let mut inner_pos = 1usize;
        if let Some(inner_len) = decode_varint_at(seg, &mut inner_pos)
            && usize::try_from(inner_len).ok() == Some(seg.len() - inner_pos)
        {
            let mut start = 0u64;
            let mut end = 0u64;
            let mut clean = true;
            // Ultra-common ordered pair: field 1 (`0x08`) followed by field 2 (`0x10`).
            if seg.get(inner_pos) == Some(&0x08) {
                inner_pos += 1;
                if let Some(v) = decode_varint_at(seg, &mut inner_pos) {
                    start = v;
                    if inner_pos == seg.len() {
                        // end == 0
                    } else if seg.get(inner_pos) == Some(&0x10) {
                        inner_pos += 1;
                        if let Some(v2) = decode_varint_at(seg, &mut inner_pos)
                            && inner_pos == seg.len()
                        {
                            end = v2;
                        } else {
                            clean = false;
                        }
                    } else {
                        clean = false;
                    }
                } else {
                    clean = false;
                }
            } else {
                while inner_pos < seg.len() {
                    let Some(tag) = decode_varint_at(seg, &mut inner_pos) else {
                        clean = false;
                        break;
                    };
                    let field = tag >> 3;
                    let wt = tag & 7;
                    if wt != 0 {
                        clean = false;
                        break;
                    }
                    let Some(val) = decode_varint_at(seg, &mut inner_pos) else {
                        clean = false;
                        break;
                    };
                    match field {
                        1 => start = val,
                        2 => end = val,
                        _ => {
                            clean = false;
                            break;
                        }
                    }
                }
            }
            if clean {
                validate_range("Range", start, end)?;
                return Ok(WireRange::Range(start..end));
            }
        }
    }

    // Zero-allocation oneof inspection: avoid materializing large `Array` /
    // `SortedArray` / `RangeWithBitmap` / `RangeWithHoles` payloads via prost
    // just to return `NonRange` and let the caller fall back to `read_row_ids`.
    if let Some(2..=5) = inspect_segment_oneof(seg)? {
        return Ok(WireRange::NonRange);
    }

    // General path for non-canonical `Range` (or empty/missing oneof): decode
    // with prost to match `read_row_ids` validation and unknown-field handling.
    let pb_seg = pb::U64Segment::decode(seg).map_err(|error| {
        corrupt_row_id_metadata(format!("failed to decode row ID sequence: {error}"))
    })?;
    match U64Segment::try_from(pb_seg)? {
        U64Segment::Range(range) => Ok(WireRange::Range(range)),
        _ => Ok(WireRange::NonRange),
    }
}

/// Inspect a wire-encoded `pb::U64Segment` in O(1) memory without allocating,
/// returning the winning protobuf `oneof segment` field number (`1..=5`), or
/// `None` if no known oneof field is present.
fn inspect_segment_oneof(mut bytes: &[u8]) -> Result<Option<u32>> {
    let mut last_oneof = None;
    while !bytes.is_empty() {
        let (field, wire_type) = decode_key(&mut bytes).map_err(|error| {
            corrupt_row_id_metadata(format!("failed to decode row ID sequence: {error}"))
        })?;
        if (1..=5).contains(&field) {
            if wire_type != WireType::LengthDelimited {
                return Err(corrupt_row_id_metadata(format!(
                    "unexpected wire type {wire_type:?} for row ID segment field {field}"
                )));
            }
            last_oneof = Some(field);
        }
        skip_field(wire_type, field, &mut bytes, DecodeContext::default()).map_err(|error| {
            corrupt_row_id_metadata(format!("failed to decode row ID sequence: {error}"))
        })?;
    }
    Ok(last_oneof)
}

/// Returns `true` iff `read_row_ids(buf)` would succeed and every decoded
/// segment would be [`U64Segment::Range`] (i.e. no non-`Range` segment and no
/// `Range` run that folds into [`U64Segment::Ranges`]).
///
/// Mirrors [`read_row_ids`], [`push_range`], and [`U64Segment::from_sorted_ranges`]
/// in O(1) memory without heap allocation, exiting immediately on the first
/// non-`Range` segment, wire error, or folded `Ranges` flush.
pub fn is_range_only_inline(mut buf: &[u8]) -> bool {
    let mut total_len = 0u64;
    // Pending `push_range` run: (first_start, last_end, disjoint_range_count).
    let mut pending: Option<(u64, u64, usize)> = None;
    let flush_folds_to_ranges = |pending: &mut Option<(u64, u64, usize)>| -> bool {
        if let Some((first_start, last_end, count)) = pending.take() {
            count >= 2 && u32::try_from(last_end - first_start).is_ok()
        } else {
            false
        }
    };

    while !buf.is_empty() {
        let Ok((field, wire_type)) = decode_key(&mut buf) else {
            return false;
        };
        if field != 1 || wire_type != WireType::LengthDelimited {
            return false;
        }
        let Ok(len) = decode_varint(&mut buf) else {
            return false;
        };
        let Ok(len) = usize::try_from(len) else {
            return false;
        };
        if len > buf.len() {
            return false;
        }
        let (segment, rest) = buf.split_at(len);
        buf = rest;

        if let Some(range) = plain_range(segment) {
            let Ok(seg_len) = validate_range("Range", range.start, range.end) else {
                return false;
            };
            let Some(next_total) = total_len.checked_add(seg_len as u64) else {
                return false;
            };
            total_len = next_total;

            match &mut pending {
                Some((_, last_end, _)) if *last_end == range.start => {
                    *last_end = range.end;
                }
                Some((_, last_end, _))
                    if *last_end > range.start || range.start - *last_end > FOLD_GAP =>
                {
                    if flush_folds_to_ranges(&mut pending) {
                        return false;
                    }
                    pending = Some((range.start, range.end, 1));
                }
                Some((_, last_end, count)) => {
                    *last_end = range.end;
                    *count += 1;
                }
                None => {
                    pending = Some((range.start, range.end, 1));
                }
            }
        } else {
            if flush_folds_to_ranges(&mut pending) {
                return false;
            }
            // Reject non-Range oneof variants (fields 2..=5), empty segments,
            // and wire errors without allocating via `pb::U64Segment::decode`.
            if !matches!(inspect_segment_oneof(segment), Ok(Some(1))) {
                return false;
            }
            let Ok(pb_seg) = pb::U64Segment::decode(segment) else {
                return false;
            };
            let Ok(seg) = U64Segment::try_from(pb_seg) else {
                return false;
            };
            let U64Segment::Range(range) = seg else {
                return false;
            };
            let Some(next_total) = total_len.checked_add(range.end - range.start) else {
                return false;
            };
            total_len = next_total;
        }
    }

    !flush_folds_to_ranges(&mut pending)
}

/// Parse an inline protobuf buffer that encodes a single compact `Range`
/// segment (fitting within 32 wire bytes and `u32` physical offsets).
///
/// Returns `None` for multi-segment sequences, non-`Range` segments, invalid
/// protobuf bytes, or ranges wider than `u32::MAX + 1`, so callers fall back
/// to the general path for full handling/error reporting.
pub fn parse_single_inline_range(mut buf: &[u8]) -> Option<Range<u64>> {
    if buf.is_empty() || buf.len() > 32 {
        return None;
    }
    let (field, wire_type) = decode_key(&mut buf).ok()?;
    if field != 1 || wire_type != WireType::LengthDelimited {
        return None;
    }
    let len = usize::try_from(decode_varint(&mut buf).ok()?).ok()?;
    if len != buf.len() {
        return None;
    }
    let range = if let Some(range) = plain_range(buf) {
        range
    } else {
        let pb_seg = pb::U64Segment::decode(buf).ok()?;
        match U64Segment::try_from(pb_seg).ok()? {
            U64Segment::Range(range) => range,
            _ => return None,
        }
    };
    let seg_len = range.end.checked_sub(range.start)?;
    if seg_len > u64::from(u32::MAX) + 1 {
        return None;
    }
    Some(range)
}

#[cfg(test)]
mod test {
    use pretty_assertions::assert_eq;
    use proptest::prelude::*;
    use rstest::rstest;

    use super::*;

    #[test]
    fn test_bitmap_serialization_is_byte_exact() {
        let mut bitmap = Bitmap::new_full(10);
        bitmap.clear(2);
        let segment = U64Segment::RangeWithBitmap {
            range: 100..110,
            bitmap,
        };
        assert_eq!(segment.len(), 9);

        let serialized = pb::U64Segment::from(segment.clone());
        let Some(pb::u64_segment::Segment::RangeWithBitmap(encoded)) = &serialized.segment else {
            panic!("expected bitmap segment");
        };
        assert_eq!(encoded.bitmap, vec![0xfb, 0x03]);
        assert_eq!(U64Segment::try_from(serialized).unwrap(), segment);
    }
    fn read_segment(segment: pb::u64_segment::Segment) -> Result<RowIdSequence> {
        let sequence = pb::RowIdSequence {
            segments: vec![pb::U64Segment {
                segment: Some(segment),
            }],
        };
        read_row_ids(&sequence.encode_to_vec())
    }

    fn assert_corrupt_segment(segment: pb::u64_segment::Segment, expected_message: &str) {
        let error = read_segment(segment).unwrap_err();
        assert!(matches!(&error, Error::CorruptFile { .. }));
        assert!(
            error.to_string().contains(expected_message),
            "expected error containing {expected_message:?}, got {error}"
        );
    }

    /// Each segment length fits a usize, but the aggregate does not fit a u64. Accepting
    /// this would leave `RowIdSequence::len()` overflowing for callers such as
    /// `Dataset::validate()`.
    #[test]
    fn test_reject_sequence_length_overflow() {
        let segment = || pb::U64Segment {
            segment: Some(pb::u64_segment::Segment::Range(pb::u64_segment::Range {
                start: 0,
                end: u64::MAX,
            })),
        };
        let sequence = pb::RowIdSequence {
            segments: vec![segment(), segment()],
        };

        let error = read_row_ids(&sequence.encode_to_vec()).unwrap_err();
        assert!(matches!(&error, Error::CorruptFile { .. }));
        assert!(
            error
                .to_string()
                .contains("total length exceeding u64::MAX"),
            "got {error}"
        );
    }

    #[test]
    fn test_write_read_row_ids() {
        let mut sequence = RowIdSequence::from(0..20);
        sequence.0.push(U64Segment::Range(30..100));
        sequence.0.push(U64Segment::RangeWithHoles {
            range: 100..200,
            holes: EncodedU64Array::U64(vec![104, 108, 150]),
        });
        let mut bitmap = Bitmap::new_empty(100);
        bitmap.set(99);
        sequence.0.push(U64Segment::RangeWithBitmap {
            range: 200..300,
            bitmap,
        });
        sequence
            .0
            .push(U64Segment::SortedArray(EncodedU64Array::U16 {
                base: 200,
                offsets: vec![1, 2, 3],
            }));
        sequence
            .0
            .push(U64Segment::Array(EncodedU64Array::U64(vec![3, 1, 2])));

        let serialized = write_row_ids(&sequence);

        let sequence2 = read_row_ids(&serialized).unwrap();

        // Decoding folds the two leading `Range` segments into one `Ranges`
        // segment; everything else round-trips unchanged.
        assert!(matches!(sequence2.0[0], U64Segment::Ranges { .. }));
        assert_eq!(&sequence2.0[1..], &sequence.0[2..]);
        assert_eq!(
            sequence2.iter().collect::<Vec<_>>(),
            sequence.iter().collect::<Vec<_>>()
        );
    }

    proptest! {
        #[test]
        fn test_row_id_sequence_len_round_trips(
            values in proptest::collection::btree_set(any::<u64>(), 0..128)
        ) {
            let values = values.into_iter().collect::<Vec<_>>();
            let sequence = RowIdSequence::from(values.as_slice());
            let deserialized = read_row_ids(&write_row_ids(&sequence)).unwrap();

            prop_assert_eq!(deserialized.len(), sequence.len());
            prop_assert_eq!(deserialized.iter().collect::<Vec<_>>(), values);
        }

        #[test]
        fn test_rejects_wrong_range_with_bitmap_length(
            range_len in 1usize..512,
        ) {
            let expected_len = range_len.div_ceil(8);
            for actual_len in [expected_len - 1, expected_len + 1] {
                let segment = pb::u64_segment::Segment::RangeWithBitmap(
                    pb::u64_segment::RangeWithBitmap {
                        start: 0,
                        end: range_len as u64,
                        bitmap: vec![0; actual_len],
                    },
                );

                let error = read_segment(segment).unwrap_err();
                let is_corrupt_file = matches!(&error, Error::CorruptFile { .. });
                prop_assert!(is_corrupt_file);
                prop_assert!(error.to_string().contains("byte length"));
            }
        }

        #[test]
        fn test_rejects_range_with_bitmap_padding_bits(
            full_bytes in 0usize..64,
            valid_bits in 1usize..8,
        ) {
            let range_len = full_bytes * 8 + valid_bits;
            let mut bitmap = vec![0; full_bytes + 1];
            bitmap[full_bytes] = 1 << valid_bits;
            let segment = pb::u64_segment::Segment::RangeWithBitmap(
                pb::u64_segment::RangeWithBitmap {
                    start: 0,
                    end: range_len as u64,
                    bitmap,
                },
            );

            let error = read_segment(segment).unwrap_err();
            let is_corrupt_file = matches!(&error, Error::CorruptFile { .. });
            prop_assert!(is_corrupt_file);
            prop_assert!(error.to_string().contains("padding bits must be zero"));
        }

        #[test]
        fn test_rejects_reversed_range_with_bitmap(
            start in 1u64..u64::MAX,
        ) {
            let segment = pb::u64_segment::Segment::RangeWithBitmap(
                pb::u64_segment::RangeWithBitmap {
                    start,
                    end: start - 1,
                    bitmap: Vec::new(),
                },
            );

            let error = read_segment(segment).unwrap_err();
            let is_corrupt_file = matches!(&error, Error::CorruptFile { .. });
            prop_assert!(is_corrupt_file);
            prop_assert!(error.to_string().contains("range start"));
        }

        #[test]
        fn test_rejects_misaligned_encoded_array_bytes(
            encoding in 0u8..3,
            element_count in 0usize..16,
        ) {
            let width = match encoding {
                0 => 2,
                1 => 4,
                _ => 8,
            };
            let bytes = vec![0; element_count * width + 1];
            let array = match encoding {
                0 => pb::encoded_u64_array::Array::U16Array(
                    pb::encoded_u64_array::U16Array { base: 0, offsets: bytes },
                ),
                1 => pb::encoded_u64_array::Array::U32Array(
                    pb::encoded_u64_array::U32Array { base: 0, offsets: bytes },
                ),
                _ => pb::encoded_u64_array::Array::U64Array(
                    pb::encoded_u64_array::U64Array { values: bytes },
                ),
            };
            let segment = pb::u64_segment::Segment::Array(pb::EncodedU64Array {
                array: Some(array),
            });

            let error = read_segment(segment).unwrap_err();
            let is_corrupt_file = matches!(&error, Error::CorruptFile { .. });
            prop_assert!(is_corrupt_file);
            prop_assert!(error.to_string().contains("byte length"));
        }
    }

    #[test]
    fn test_rejects_encoded_offset_overflow() {
        use pb::encoded_u64_array as pb_array;

        let arrays = [
            pb_array::Array::U16Array(pb_array::U16Array {
                base: u64::MAX,
                offsets: 1u16.to_le_bytes().to_vec(),
            }),
            pb_array::Array::U32Array(pb_array::U32Array {
                base: u64::MAX,
                offsets: 1u32.to_le_bytes().to_vec(),
            }),
        ];
        for array in arrays {
            assert_corrupt_segment(
                pb::u64_segment::Segment::Array(pb::EncodedU64Array { array: Some(array) }),
                "overflows u64",
            );
        }
    }

    #[rstest]
    #[case::descending(vec![6, 5], "not strictly increasing")]
    #[case::duplicate(vec![5, 5], "not strictly increasing")]
    #[case::below_range(vec![4], "outside the range")]
    #[case::at_end(vec![7], "outside the range")]
    fn test_rejects_invalid_range_with_holes(#[case] values: Vec<u64>, #[case] message: &str) {
        let values = values.into_iter().flat_map(u64::to_le_bytes).collect();
        assert_corrupt_segment(
            pb::u64_segment::Segment::RangeWithHoles(pb::u64_segment::RangeWithHoles {
                start: 5,
                end: 7,
                holes: Some(pb::EncodedU64Array {
                    array: Some(pb::encoded_u64_array::Array::U64Array(
                        pb::encoded_u64_array::U64Array { values },
                    )),
                }),
            }),
            message,
        );
    }

    /// The sorted check walks the packed slice in blocks of 64 pairs; the bad
    /// pair must be found at every block boundary and in the last pair.
    #[rstest]
    #[case(63)]
    #[case(64)]
    #[case(65)]
    #[case(127)]
    #[case(128)]
    fn test_first_non_increasing_pair_across_blocks(#[case] at: usize) {
        let mut values: Vec<u64> = (0..130).collect();
        values[at + 1] = values[at];
        let array = EncodedU64Array::U64(values);
        assert_eq!(
            first_non_increasing_pair(&array),
            Some((at, at as u64, at as u64))
        );
        let sorted = EncodedU64Array::U64((0..130).collect());
        assert_eq!(first_non_increasing_pair(&sorted), None);
    }

    #[test]
    fn test_rejects_missing_range_with_holes_array() {
        assert_corrupt_segment(
            pb::u64_segment::Segment::RangeWithHoles(pb::u64_segment::RangeWithHoles {
                start: 5,
                end: 7,
                holes: None,
            }),
            "missing its holes array",
        );
    }

    #[rstest]
    #[case::u16(
        pb::encoded_u64_array::Array::U16Array(pb::encoded_u64_array::U16Array {
            base: 0,
            offsets: vec![1],
        }),
        "encoded u16 array byte length 1 is not a multiple of element width 2"
    )]
    #[case::u32(
        pb::encoded_u64_array::Array::U32Array(pb::encoded_u64_array::U32Array {
            base: 0,
            offsets: vec![1, 2, 3],
        }),
        "encoded u32 array byte length 3 is not a multiple of element width 4"
    )]
    #[case::u64(
        pb::encoded_u64_array::Array::U64Array(pb::encoded_u64_array::U64Array {
            values: vec![1, 2, 3, 4, 5, 6, 7],
        }),
        "encoded u64 array byte length 7 is not a multiple of element width 8"
    )]
    fn test_rejects_misaligned_encoded_array(
        #[case] array: pb::encoded_u64_array::Array,
        #[case] message: &str,
    ) {
        assert_corrupt_segment(
            pb::u64_segment::Segment::Array(pb::EncodedU64Array { array: Some(array) }),
            message,
        );
    }

    #[rstest]
    #[case::range(pb::u64_segment::Segment::Range(pb::u64_segment::Range {
        start: 10,
        end: 9,
    }))]
    #[case::range_with_holes(pb::u64_segment::Segment::RangeWithHoles(
        pb::u64_segment::RangeWithHoles {
            start: 10,
            end: 9,
            holes: Some(pb::EncodedU64Array {
                array: Some(pb::encoded_u64_array::Array::U64Array(
                    pb::encoded_u64_array::U64Array { values: Vec::new() },
                )),
            }),
        }
    ))]
    #[case::range_with_bitmap(pb::u64_segment::Segment::RangeWithBitmap(
        pb::u64_segment::RangeWithBitmap {
            start: 10,
            end: 9,
            bitmap: Vec::new(),
        }
    ))]
    fn test_rejects_reversed_range(#[case] segment: pb::u64_segment::Segment) {
        assert_corrupt_segment(segment, "range start 10 exceeds end 9");
    }

    #[rstest]
    #[case::short(vec![0])]
    #[case::long(vec![0, 0, 0])]
    fn test_rejects_incorrect_bitmap_length(#[case] bitmap: Vec<u8>) {
        assert_corrupt_segment(
            pb::u64_segment::Segment::RangeWithBitmap(pb::u64_segment::RangeWithBitmap {
                start: 5,
                end: 14,
                bitmap,
            }),
            "does not match expected 2 for range start 5, end 14, and length 9",
        );
    }

    #[test]
    fn test_rejects_set_bitmap_padding_bits() {
        assert_corrupt_segment(
            pb::u64_segment::Segment::RangeWithBitmap(pb::u64_segment::RangeWithBitmap {
                start: 5,
                end: 14,
                bitmap: vec![0xff, 0x03],
            }),
            "padding bits must be zero",
        );
    }

    #[rstest]
    #[case::u16_descending(pb::encoded_u64_array::Array::U16Array(
        pb::encoded_u64_array::U16Array {
            base: 100,
            offsets: vec![2, 0, 1, 0],
        }
    ))]
    #[case::u32_descending(pb::encoded_u64_array::Array::U32Array(
        pb::encoded_u64_array::U32Array {
            base: 100,
            offsets: vec![2, 0, 0, 0, 1, 0, 0, 0],
        }
    ))]
    #[case::u64_descending(pb::encoded_u64_array::Array::U64Array(
        pb::encoded_u64_array::U64Array {
            values: vec![2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0],
        }
    ))]
    #[case::u16_duplicate(pb::encoded_u64_array::Array::U16Array(
        pb::encoded_u64_array::U16Array {
            base: 100,
            offsets: vec![5, 0, 5, 0],
        }
    ))]
    #[case::u32_duplicate(pb::encoded_u64_array::Array::U32Array(
        pb::encoded_u64_array::U32Array {
            base: 100,
            offsets: vec![5, 0, 0, 0, 5, 0, 0, 0],
        }
    ))]
    #[case::u64_duplicate(pb::encoded_u64_array::Array::U64Array(
        pb::encoded_u64_array::U64Array {
            values: vec![5, 0, 0, 0, 0, 0, 0, 0, 5, 0, 0, 0, 0, 0, 0, 0],
        }
    ))]
    fn test_rejects_unsorted_sorted_array(#[case] array: pb::encoded_u64_array::Array) {
        assert_corrupt_segment(
            pb::u64_segment::Segment::SortedArray(pb::EncodedU64Array { array: Some(array) }),
            "SortedArray values are not strictly increasing at indices 0 and 1",
        );
    }

    #[test]
    fn test_range_segments_are_not_folded_across_a_wide_gap() {
        // 1000..1100 and 1300..1500 fold; 1_000_000..1_000_100 is a piece of
        // its own and stays a separate segment.
        let sequence = RowIdSequence(vec![
            U64Segment::Range(1000..1100),
            U64Segment::Range(1300..1500),
            U64Segment::Range(1_000_000..1_000_100),
        ]);
        let decoded = read_row_ids(&write_row_ids(&sequence)).unwrap();
        assert!(
            matches!(
                decoded.segments(),
                [U64Segment::Ranges { .. }, U64Segment::Range(_)]
            ),
            "{:?}",
            decoded.segments()
        );
        assert_eq!(
            decoded.iter().collect::<Vec<_>>(),
            sequence.iter().collect::<Vec<_>>()
        );
    }

    #[test]
    fn test_ranges_are_written_as_range_segments_and_folded_back() {
        // 1000..1100, 1300..1500, 1650..2000 as one compact segment.
        let ranges = vec![1000..1100, 1300..1500, 1650..2000];
        let sequence = RowIdSequence(vec![U64Segment::from_sorted_ranges(&ranges).unwrap()]);
        let encoded = write_row_ids(&sequence);

        // On the wire: three plain `Range` segments, readable by any version.
        let wire = pb::RowIdSequence::decode(encoded.as_slice()).unwrap();
        let wire_ranges: Vec<Range<u64>> = wire
            .segments
            .iter()
            .map(|segment| match &segment.segment {
                Some(pb::u64_segment::Segment::Range(range)) => range.start..range.end,
                other => panic!("expected a Range segment, got {other:?}"),
            })
            .collect();
        assert_eq!(wire_ranges, ranges);

        // Decoding folds them back into the compact segment.
        let decoded = read_row_ids(encoded.as_slice()).unwrap();
        assert_eq!(decoded, sequence);
        assert_eq!(
            decoded.iter().collect::<Vec<_>>(),
            sequence.iter().collect::<Vec<_>>()
        );

        // A lone range, adjacent ranges and non-range neighbours: adjacent
        // ranges merge, a single range stays a `Range`, others are untouched.
        let mixed = pb::RowIdSequence {
            segments: vec![
                U64Segment::Range(0..10),
                U64Segment::Range(10..20),
                U64Segment::SortedArray(vec![100, 200].into()),
                U64Segment::Range(300..310),
                U64Segment::Range(320..330),
                U64Segment::Range(340..350),
            ]
            .into_iter()
            .map(pb::U64Segment::from)
            .collect(),
        };
        let folded = RowIdSequence::try_from(mixed).unwrap();
        assert!(matches!(
            folded.0.as_slice(),
            [
                U64Segment::Range(_),
                U64Segment::SortedArray(_),
                U64Segment::Ranges { .. }
            ]
        ));
        assert_eq!(folded.0[0], U64Segment::Range(0..20));
        assert_eq!(
            folded.iter().collect::<Vec<_>>(),
            (0..20)
                .chain([100, 200])
                .chain(300..310)
                .chain(320..330)
                .chain(340..350)
                .collect::<Vec<_>>()
        );
    }

    fn encode_pb_ranges(ranges: &[Range<u64>]) -> Vec<u8> {
        let pb_seq = pb::RowIdSequence {
            segments: ranges
                .iter()
                .map(|r| pb::U64Segment {
                    segment: Some(pb::u64_segment::Segment::Range(pb::u64_segment::Range {
                        start: r.start,
                        end: r.end,
                    })),
                })
                .collect(),
        };
        pb_seq.encode_to_vec()
    }

    #[test]
    fn test_is_range_only_inline_matches_read_row_ids() {
        let check = |bytes: &[u8], label: &str| {
            let expected = read_row_ids(bytes).is_ok_and(|seq| {
                seq.segments()
                    .iter()
                    .all(|seg| matches!(seg, U64Segment::Range(_)))
            });
            assert_eq!(is_range_only_inline(bytes), expected, "case {label}");
        };

        check(&[], "empty");
        check(&encode_pb_ranges(&[10..50]), "single_range");
        check(&encode_pb_ranges(&[0..0]), "empty_range");
        check(&encode_pb_ranges(&[0..10, 10..20]), "adjacent_ranges");
        check(&encode_pb_ranges(&[100..110, 200..210]), "folded_ranges");
        let wide_disjoint: Vec<Range<u64>> = (0..17)
            .map(|i| {
                let start = i * 262_144;
                start..start + 4096
            })
            .collect();
        let wide_bytes = encode_pb_ranges(&wide_disjoint);
        assert!(is_range_only_inline(&wide_bytes));
        check(&wide_bytes, "17_disjoint_wide_ranges");
        check(
            &encode_pb_ranges(&[0..10, 100..(u64::from(u32::MAX) + 500)]),
            "span_exceeds_u32",
        );
        check(&encode_pb_ranges(&[100..110, 10..20]), "descending_ranges");
        check(
            &encode_pb_ranges(&[Range { start: 20, end: 10 }]),
            "reversed_range",
        );
        check(
            &encode_pb_ranges(&[0..u64::MAX, 0..u64::MAX]),
            "length_overflow",
        );
        let non_ranges = [
            U64Segment::SortedArray(vec![1, 5, 9].into()),
            U64Segment::Array(vec![9, 1, 5].into()),
            U64Segment::RangeWithHoles {
                range: 0..10,
                holes: vec![3, 7].into(),
            },
            U64Segment::RangeWithBitmap {
                range: 0..8,
                bitmap: Bitmap::new_full(8),
            },
        ];
        for (idx, seg) in non_ranges.into_iter().enumerate() {
            let bytes = write_row_ids(&RowIdSequence(vec![seg]));
            assert!(!is_range_only_inline(&bytes));
            check(&bytes, &format!("non_range_{idx}"));
        }
        check(&[0x0a, 0x10, 0x01], "truncated");
    }

    #[test]
    fn test_parse_single_inline_range() {
        assert_eq!(parse_single_inline_range(&[]), None);
        assert_eq!(
            parse_single_inline_range(&encode_pb_ranges(&[10..50])),
            Some(10..50)
        );
        assert_eq!(
            parse_single_inline_range(&encode_pb_ranges(&[0..0])),
            Some(0..0)
        );
        assert_eq!(
            parse_single_inline_range(&encode_pb_ranges(&[0..10, 20..30])),
            None
        );
        assert_eq!(
            parse_single_inline_range(&encode_pb_ranges(&[0..(u64::from(u32::MAX) + 2)])),
            None
        );
        assert_eq!(
            parse_single_inline_range(&encode_pb_ranges(&[Range { start: 10, end: 5 }])),
            None
        );
        let arr = write_row_ids(&RowIdSequence(vec![U64Segment::SortedArray(
            vec![1, 5].into(),
        )]));
        assert_eq!(parse_single_inline_range(&arr), None);
    }

    #[test]
    fn test_next_wire_range_accepts_non_minimal_field_key_and_matches_read_row_ids() {
        let ranges: Vec<Range<u64>> = (0..4_096u64).map(|i| (i * 2)..(i * 2 + 1)).collect();
        let canonical = encode_pb_ranges(&ranges);
        assert_eq!(canonical[0], 0x0a);
        // Replace leading field 1 LengthDelimited tag `0x0a` with valid non-minimal varint `8a 00`.
        let mut padded = Vec::with_capacity(canonical.len() + 1);
        padded.extend_from_slice(&[0x8a, 0x00]);
        padded.extend_from_slice(&canonical[1..]);

        let expected = read_row_ids(&padded).expect("stock read_row_ids accepts 8a 00");
        assert_eq!(expected.len(), 4_096);
        assert!(!is_range_only_inline(&padded));

        let mut pos = 0usize;
        let mut decoded = Vec::with_capacity(4_096);
        while pos < padded.len() {
            match next_wire_range(&padded, &mut pos).expect("next_wire_range accepts 8a 00") {
                WireRange::Range(r) => decoded.extend(r),
                WireRange::NonRange => panic!("unexpected NonRange"),
            }
        }
        assert_eq!(decoded, expected.iter().collect::<Vec<_>>());
    }

    #[test]
    fn test_inspect_segment_oneof_handles_non_range_and_bad_wire_types() {
        let arr = write_row_ids(&RowIdSequence(vec![U64Segment::Array(
            (0..256u64).rev().collect::<Vec<_>>().into(),
        )]));
        assert!(!is_range_only_inline(&arr));
        let mut pos = 0usize;
        assert_eq!(
            next_wire_range(&arr, &mut pos).unwrap(),
            WireRange::NonRange
        );
        assert_eq!(pos, arr.len());

        // Known oneof field 5 with wrong wire type (Varint = 0 -> tag (5 << 3) | 0 = 0x28).
        let bad_wt = [0x0a, 0x02, 0x28, 0x01];
        assert!(read_row_ids(&bad_wt).is_err());
        assert!(!is_range_only_inline(&bad_wt));
        let mut pos = 0usize;
        assert!(next_wire_range(&bad_wt, &mut pos).is_err());

        // Outer unexpected field 2 (`0x12`) still rejected.
        let bad_outer = [0x12, 0x00];
        assert!(read_row_ids(&bad_outer).is_err());
        let mut pos = 0usize;
        assert!(next_wire_range(&bad_outer, &mut pos).is_err());
    }
}
