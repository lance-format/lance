// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use lance_core::deepsize::DeepSizeOf;

#[derive(PartialEq, Eq, Clone, DeepSizeOf)]
pub struct Bitmap {
    pub data: Vec<u8>,
    pub len: usize,
}

/// Set bits in `data`, counted a word at a time.
pub(super) fn count_ones(data: &[u8]) -> usize {
    let (words, tail) = data.as_chunks::<8>();
    let full: usize = words
        .iter()
        .map(|word| u64::from_le_bytes(*word).count_ones() as usize)
        .sum();
    let tail: usize = tail.iter().map(|byte| byte.count_ones() as usize).sum();
    full + tail
}

/// Set bits in bit range `[start..end)` of LSB-first `data`.
#[inline]
pub(super) fn count_ones_range(data: &[u8], start: usize, end: usize) -> usize {
    debug_assert!(start <= end);
    if start == end {
        return 0;
    }
    if end == start + 1 {
        return usize::from((data[start >> 3] >> (start & 7)) & 1);
    }
    let first_byte = start >> 3;
    let last_byte = (end - 1) >> 3;
    let head_mask = 0xFFu8 << (start & 7);
    let tail_mask = 0xFFu8 >> (7 - ((end - 1) & 7));
    if first_byte == last_byte {
        return (data[first_byte] & head_mask & tail_mask).count_ones() as usize;
    }
    let mut count = (data[first_byte] & head_mask).count_ones() as usize
        + (data[last_byte] & tail_mask).count_ones() as usize;
    if first_byte + 1 < last_byte {
        count += count_ones(&data[first_byte + 1..last_byte]);
    }
    count
}

/// Bit index of the first set bit in LSB-first `data` at or after `from_bit`
/// (below `len`), or `len` if none exists.
#[inline]
pub(super) fn next_set_bit(data: &[u8], len: usize, from_bit: usize) -> usize {
    if from_bit >= len {
        return len;
    }
    let byte_idx = from_bit >> 3;
    let first_masked = data[byte_idx] & (0xFFu8 << (from_bit & 7));
    if first_masked != 0 {
        return ((byte_idx << 3) + first_masked.trailing_zeros() as usize).min(len);
    }
    let mut b = byte_idx + 1;
    let end_byte = len.div_ceil(8).min(data.len());
    let (words, tail) = data[b..end_byte].as_chunks::<8>();
    for chunk in words {
        let word = u64::from_le_bytes(*chunk);
        if word != 0 {
            return ((b << 3) + word.trailing_zeros() as usize).min(len);
        }
        b += 8;
    }
    for &byte in tail {
        if byte != 0 {
            return ((b << 3) + byte.trailing_zeros() as usize).min(len);
        }
        b += 1;
    }
    len
}

/// Bit index of the first cleared bit in LSB-first `data` at or after
/// `from_bit` (below `len`), or `len` if none exists.
#[inline]
pub(super) fn next_zero_bit(data: &[u8], len: usize, from_bit: usize) -> usize {
    if from_bit >= len {
        return len;
    }
    let byte_idx = from_bit >> 3;
    let first_masked = (!data[byte_idx]) & (0xFFu8 << (from_bit & 7));
    if first_masked != 0 {
        return ((byte_idx << 3) + first_masked.trailing_zeros() as usize).min(len);
    }
    let mut b = byte_idx + 1;
    let end_byte = len.div_ceil(8).min(data.len());
    let (words, tail) = data[b..end_byte].as_chunks::<8>();
    for chunk in words {
        let word = !u64::from_le_bytes(*chunk);
        if word != 0 {
            return ((b << 3) + word.trailing_zeros() as usize).min(len);
        }
        b += 8;
    }
    for &byte in tail {
        let inverted = !byte;
        if inverted != 0 {
            return ((b << 3) + inverted.trailing_zeros() as usize).min(len);
        }
        b += 1;
    }
    len
}

impl std::fmt::Debug for Bitmap {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "Bitmap {{ data: ")?;
        for i in 0..self.len {
            write!(f, "{}", if self.get(i) { "1" } else { "0" })?;
        }
        write!(f, ", len: {} }}", self.len)
    }
}

impl Bitmap {
    pub fn new_empty(len: usize) -> Self {
        let data = vec![0; len.div_ceil(8)];
        Self::from_parts(data, len)
    }

    pub fn new_full(len: usize) -> Self {
        let mut data = vec![0xff; len.div_ceil(8)];
        // Zero past the end of len
        let remainder = len % 8;
        if remainder != 0 {
            let last_byte = data.last_mut().unwrap();
            let bits_to_clear = 8 - remainder;
            for offset_from_end in 0..bits_to_clear {
                let i = 7 - offset_from_end;
                *last_byte &= !(1 << i);
            }
        }
        Self::from_parts(data, len)
    }

    pub(crate) fn from_parts(data: Vec<u8>, len: usize) -> Self {
        Self { data, len }
    }

    #[inline]
    pub(crate) fn bytes(&self) -> &[u8] {
        &self.data
    }

    pub(crate) fn into_bytes(self) -> Vec<u8> {
        self.data
    }

    pub fn set(&mut self, i: usize) {
        self.data[i / 8] |= 1 << (i % 8);
    }

    pub fn clear(&mut self, i: usize) {
        self.data[i / 8] &= !(1 << (i % 8));
    }

    /// Clear the bits in `range`, whole bytes at a time where it spans them.
    pub fn clear_range(&mut self, range: std::ops::Range<usize>) {
        if range.is_empty() {
            return;
        }
        let (first, last) = (range.start / 8, (range.end - 1) / 8);
        // Bits at or above the range start within its first byte, and bits at
        // or below the range end within its last byte.
        let head = (0xFFu16 << (range.start % 8)) as u8;
        let tail = (0xFFu16 >> (7 - (range.end - 1) % 8)) as u8;
        if first == last {
            self.data[first] &= !(head & tail);
            return;
        }
        self.data[first] &= !head;
        self.data[first + 1..last].fill(0);
        self.data[last] &= !tail;
    }

    /// Returns whether `data` has the exact byte length for `len` and zero
    /// padding bits past `len`.
    pub(super) fn has_valid_padding(&self) -> bool {
        let expected_len = self.len.div_ceil(8);
        if self.data.len() != expected_len {
            return false;
        }
        let remainder = self.len % 8;
        if remainder != 0 {
            let padding_mask = !((1_u8 << remainder) - 1);
            if self.data[expected_len - 1] & padding_mask != 0 {
                return false;
            }
        }
        true
    }

    /// Copy bits `[start, start + len)` into a new LSB-first bitmap with zero
    /// padding past `len`.
    pub(super) fn copy_window(&self, start: usize, len: usize) -> Self {
        let end = start
            .checked_add(len)
            .expect("bitmap window end overflows usize");
        assert!(end <= self.len, "bitmap window exceeds source bitmap len");
        let out_bytes = len.div_ceil(8);
        if out_bytes == 0 {
            return Self::from_parts(Vec::new(), 0);
        }
        let first_byte = start / 8;
        let shift = start % 8;
        let mut out = if shift == 0 {
            self.data[first_byte..first_byte + out_bytes].to_vec()
        } else {
            let inv_shift = 8 - shift;
            let inv_word_shift = 64 - shift;
            let src = &self.data[first_byte..];
            let mut out = Vec::with_capacity(out_bytes);
            let mut j = 0;
            let full_words = (out_bytes / 8).min(src.len().saturating_sub(1) / 8);
            if full_words > 0 {
                let mut cur = u64::from_le_bytes(src[..8].try_into().unwrap());
                let pair_words = full_words.min(src.len().saturating_sub(8) / 8);
                let (next_words, _) = src[8..8 + pair_words * 8].as_chunks::<8>();
                for chunk in next_words {
                    let next = u64::from_le_bytes(*chunk);
                    out.extend_from_slice(
                        &((cur >> shift) | (next << inv_word_shift)).to_le_bytes(),
                    );
                    cur = next;
                }
                j = pair_words * 8;
                if pair_words < full_words {
                    let hi = u64::from(src[j + 8]);
                    out.extend_from_slice(&((cur >> shift) | (hi << inv_word_shift)).to_le_bytes());
                    j += 8;
                }
            }
            while j < out_bytes {
                let lo = src[j];
                let hi = src.get(j + 1).copied().unwrap_or(0);
                out.push((lo >> shift) | (hi << inv_shift));
                j += 1;
            }
            out
        };
        let remainder = len % 8;
        if remainder != 0 {
            let tail_mask = (1_u8 << remainder) - 1;
            if let Some(last) = out.last_mut() {
                *last &= tail_mask;
            }
        }
        Self::from_parts(out, len)
    }

    pub fn get(&self, i: usize) -> bool {
        #[cfg(test)]
        work_counter::record_get();
        self.data[i / 8] & (1 << (i % 8)) != 0
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn slice(&self, start: usize, len: usize) -> BitmapSlice<'_> {
        BitmapSlice {
            bitmap: self,
            start,
            len,
        }
    }

    pub fn count_ones(&self) -> usize {
        count_ones(&self.data)
    }

    pub fn count_zeros(&self) -> usize {
        #[cfg(test)]
        work_counter::record_count_zeros();
        self.len - self.count_ones()
    }

    pub fn iter(&self) -> impl Iterator<Item = bool> + '_ {
        self.data
            .iter()
            .flat_map(|&x| (0..8).map(move |i| x & (1 << i) != 0))
            .take(self.len)
    }
}

impl From<&[bool]> for Bitmap {
    fn from(slice: &[bool]) -> Self {
        let mut bitmap = Self::new_empty(slice.len());
        for (i, &b) in slice.iter().enumerate() {
            if b {
                bitmap.set(i);
            }
        }
        bitmap
    }
}

// Make a slice of bitmap
pub struct BitmapSlice<'a> {
    bitmap: &'a Bitmap,
    start: usize,
    len: usize,
}

impl BitmapSlice<'_> {
    pub fn count_ones(&self) -> usize {
        count_ones_range(&self.bitmap.data, self.start, self.start + self.len)
    }

    pub fn count_zeros(&self) -> usize {
        #[cfg(test)]
        work_counter::record_count_zeros();
        self.len - self.count_ones()
    }
}

impl From<BitmapSlice<'_>> for Bitmap {
    fn from(slice: BitmapSlice) -> Self {
        let mut bitmap = Self::new_empty(slice.len);
        for i in 0..slice.len {
            if slice.bitmap.get(slice.start + i) {
                bitmap.set(i);
            }
        }
        bitmap
    }
}

#[cfg(test)]
pub(in crate::rowids) mod work_counter {
    use std::cell::Cell;

    #[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
    pub(in crate::rowids) struct BitmapWorkCounts {
        pub count_zeros_calls: usize,
        pub get_calls: usize,
        pub select_byte_visits: usize,
    }

    thread_local! {
        static ENABLED: Cell<bool> = const { Cell::new(false) };
        static COUNTS: Cell<BitmapWorkCounts> = const {
            Cell::new(BitmapWorkCounts {
                count_zeros_calls: 0,
                get_calls: 0,
                select_byte_visits: 0,
            })
        };
    }

    pub(in crate::rowids) struct Guard {
        prev_enabled: bool,
        prev_counts: BitmapWorkCounts,
    }

    impl Guard {
        pub(in crate::rowids) fn counts(&self) -> BitmapWorkCounts {
            COUNTS.with(Cell::get)
        }
    }

    impl Drop for Guard {
        fn drop(&mut self) {
            ENABLED.with(|e| e.set(self.prev_enabled));
            COUNTS.with(|c| c.set(self.prev_counts));
        }
    }

    pub(in crate::rowids) fn scope() -> Guard {
        let prev_enabled = ENABLED.with(|e| e.replace(true));
        let prev_counts = COUNTS.with(|c| c.replace(BitmapWorkCounts::default()));
        Guard {
            prev_enabled,
            prev_counts,
        }
    }

    #[inline]
    pub(in crate::rowids) fn record_count_zeros() {
        if ENABLED.with(Cell::get) {
            COUNTS.with(|c| {
                let mut counts = c.get();
                counts.count_zeros_calls += 1;
                c.set(counts);
            });
        }
    }

    #[inline]
    pub(in crate::rowids) fn record_get() {
        if ENABLED.with(Cell::get) {
            COUNTS.with(|c| {
                let mut counts = c.get();
                counts.get_calls += 1;
                c.set(counts);
            });
        }
    }

    #[inline]
    pub(in crate::rowids) fn record_select_byte_visit() {
        if ENABLED.with(Cell::get) {
            COUNTS.with(|c| {
                let mut counts = c.get();
                counts.select_byte_visits += 1;
                c.set(counts);
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prop_assert_eq;

    #[test]
    fn test_bitmap() {
        let mut bitmap = Bitmap::new_empty(10);
        assert_eq!(bitmap.len(), 10);
        assert_eq!(bitmap.count_ones(), 0);

        bitmap.set(0);
        bitmap.set(1);
        bitmap.set(4);
        bitmap.set(5);
        bitmap.set(9);
        assert_eq!(bitmap.count_ones(), 5);
        assert_eq!(
            format!("{:?}", bitmap),
            "Bitmap { data: 1100110001, len: 10 }"
        );

        bitmap.clear(1);
        bitmap.clear(4);
        assert_eq!(bitmap.count_ones(), 3);
        assert_eq!(
            format!("{:?}", bitmap),
            "Bitmap { data: 1000010001, len: 10 }"
        );

        let bitmap_slice = bitmap.slice(5, 5);
        assert_eq!(bitmap_slice.count_ones(), 2);
    }

    #[test]
    fn test_count_ones_spans_words_and_tail() {
        for len in [1_usize, 7, 8, 63, 64, 65, 130] {
            let mut bitmap = Bitmap::new_empty(len);
            for i in (0..len).step_by(3) {
                bitmap.set(i);
            }
            assert_eq!(bitmap.count_ones(), len.div_ceil(3), "len {len}");
        }
    }

    #[test]
    fn test_count_ones_tracks_direct_data_mutation() {
        let mut bitmap = Bitmap::new_empty(16);
        assert_eq!(bitmap.count_ones(), 0);

        bitmap.data[0] = 0b1010_0101;
        assert_eq!(bitmap.count_ones(), 4);

        bitmap.data[1] = 0xff;
        assert_eq!(bitmap.count_ones(), 12);
    }

    #[test]
    fn test_equality() {
        for len in 48..56 {
            let mut bitmap1 = Bitmap::new_empty(len);
            for i in 0..len {
                if i % 2 == 0 {
                    bitmap1.set(i);
                }
            }

            let mut bitmap2 = Bitmap::new_full(len);
            for i in 0..len {
                if i % 2 == 1 {
                    bitmap2.clear(i);
                }
            }

            assert_eq!(bitmap1, bitmap2);
        }
    }

    proptest::proptest! {
        #[test]
        fn test_bitmap_slice(
            values in proptest::collection::vec(proptest::bool::ANY, 0..100),
            mut start in 0..100usize,
            mut len in 0..100usize,
        ) {
            if start > values.len() {
                start = values.len();
            }
            if len > values.len() - start {
                len = values.len() - start;
            }

            let bitmap = Bitmap::from(values.as_slice());
            let slice = bitmap.slice(start, len);
            let values_slice = values[start..(start + len)].to_vec();

            prop_assert_eq!(slice.count_ones(), values_slice.iter().filter(|&&x| x).count());
        }
    }

    #[test]
    fn test_bitmap_iter_empty() {
        let bitmap = Bitmap::new_empty(10);
        let values: Vec<bool> = bitmap.iter().collect();
        assert_eq!(values, vec![false; 10]);
    }

    #[test]
    fn test_bitmap_iter_full() {
        let bitmap = Bitmap::new_full(10);
        let values: Vec<bool> = bitmap.iter().collect();
        assert_eq!(values, vec![true; 10]);
    }

    #[test]
    fn test_bitmap_iter_partial() {
        let mut bitmap = Bitmap::new_empty(10);
        bitmap.set(0);
        bitmap.set(3);
        bitmap.set(7);
        bitmap.set(9);

        let values: Vec<bool> = bitmap.iter().collect();
        let expected = vec![
            true,  // 0
            false, // 1
            false, // 2
            true,  // 3
            false, // 4
            false, // 5
            false, // 6
            true,  // 7
            false, // 8
            true,  // 9
        ];
        assert_eq!(values, expected);
    }

    #[test]
    fn test_bitmap_iter_edge_cases() {
        // Test with length that's not a multiple of 8
        let mut bitmap = Bitmap::new_empty(15);
        bitmap.set(0);
        bitmap.set(7);
        bitmap.set(14);

        let values: Vec<bool> = bitmap.iter().collect();
        let expected = vec![
            true,  // 0
            false, // 1
            false, // 2
            false, // 3
            false, // 4
            false, // 5
            false, // 6
            true,  // 7
            false, // 8
            false, // 9
            false, // 10
            false, // 11
            false, // 12
            false, // 13
            true,  // 14
        ];
        assert_eq!(values, expected);
    }

    proptest::proptest! {
        #[test]
        fn test_bitmap_iter_property(
            values in proptest::collection::vec(proptest::bool::ANY, 0..100)
        ) {
            let bitmap = Bitmap::from(values.as_slice());
            let iter_values: Vec<bool> = bitmap.iter().collect();
            assert_eq!(iter_values, values);
        }
    }

    #[test]
    fn test_next_set_bit() {
        assert_eq!(next_set_bit(&[], 0, 0), 0);

        let empty = Bitmap::new_empty(140);
        for from in [0, 1, 7, 8, 63, 64, 65, 139, 140, 200] {
            assert_eq!(next_set_bit(empty.bytes(), empty.len(), from), 140);
        }

        // Single set bits spanning first byte, 8-byte word boundary, and tail.
        let mut bm = Bitmap::new_empty(141);
        let bits = [0usize, 7, 8, 63, 64, 65, 127, 128, 140];
        for &b in &bits {
            bm.set(b);
        }
        for from in 0..=145 {
            let expected = bits.iter().copied().find(|&b| b >= from).unwrap_or(141);
            assert_eq!(
                next_set_bit(bm.bytes(), bm.len(), from),
                expected,
                "from={from}"
            );
        }

        // Trailing padding bits beyond `len` must be clamped to `len`.
        let mut padded = Bitmap::new_empty(13);
        padded.data[1] = 0b1110_0000; // only padding bits 13..16 set
        assert_eq!(next_set_bit(padded.bytes(), padded.len(), 0), 13);
        assert_eq!(next_set_bit(padded.bytes(), padded.len(), 12), 13);
    }

    #[test]
    fn test_rechunk_bitmap_work_bounds() {
        use crate::rowids::segment::U64Segment;
        use crate::rowids::{RowIdSequence, rechunk_sequences};

        let mut seq = RowIdSequence::from(0..4_096);
        let masked: Vec<u32> = (0..4_096_u32).step_by(4).collect();
        seq.mask(masked).unwrap();
        assert!(matches!(
            seq.segments(),
            [U64Segment::RangeWithBitmap { range, bitmap }]
                if *range == (1..4_096) && bitmap.len() == 4_095
        ));

        let chunk_sizes = vec![48_u64; 64];
        let guard = work_counter::scope();
        let chunks = rechunk_sequences([seq.clone()], chunk_sizes.clone(), false).unwrap();
        let counts = guard.counts();
        drop(guard);

        assert_eq!(
            counts.count_zeros_calls, 1,
            "expected one length count, got {counts:?}"
        );
        assert!(
            counts.get_calls <= 4_095,
            "expected at most one span of bit probes, got {counts:?}"
        );
        assert!(
            counts.select_byte_visits < 512 + 128,
            "expected bounded bitmap select byte visits, got {counts:?}"
        );

        assert_eq!(
            chunks.iter().map(RowIdSequence::len).collect::<Vec<_>>(),
            chunk_sizes
        );
        let flat: Vec<u64> = chunks.iter().flat_map(|c| c.iter()).collect();
        assert_eq!(flat.len(), 3_072);
        assert_eq!(flat, seq.iter().collect::<Vec<_>>());
    }

    fn copy_window_byte_oracle(bitmap: &Bitmap, start: usize, len: usize) -> Bitmap {
        let out_bytes = len.div_ceil(8);
        if out_bytes == 0 {
            return Bitmap::from_parts(Vec::new(), 0);
        }
        let first_byte = start / 8;
        let shift = start % 8;
        let mut out = if shift == 0 {
            bitmap.data[first_byte..first_byte + out_bytes].to_vec()
        } else {
            let mut out = Vec::with_capacity(out_bytes);
            for j in 0..out_bytes {
                let i = first_byte + j;
                let lo = u16::from(bitmap.data[i]);
                let hi = bitmap.data.get(i + 1).copied().unwrap_or(0);
                let combined = lo | (u16::from(hi) << 8);
                out.push((combined >> shift) as u8);
            }
            out
        };
        let remainder = len % 8;
        if remainder != 0 {
            let tail_mask = (1_u8 << remainder) - 1;
            if let Some(last) = out.last_mut() {
                *last &= tail_mask;
            }
        }
        Bitmap::from_parts(out, len)
    }

    #[test]
    fn test_copy_window_matches_byte_oracle() {
        // Non-multiple-of-8 total length so trailing source padding bits exist.
        let total_len: usize = 70_005;
        let data: Vec<u8> = (0..total_len.div_ceil(8))
            .map(|i| (i as u8).wrapping_mul(131).wrapping_add(17))
            .collect();
        let mut bm = Bitmap::from_parts(data, total_len);
        // Zero trailing padding bits in the source bitmap so it is valid.
        let rem = total_len % 8;
        if rem != 0 {
            *bm.data.last_mut().unwrap() &= (1_u8 << rem) - 1;
        }
        assert!(bm.has_valid_padding());

        for shift in 0..8 {
            let start = 16 + shift;
            for len in 0..=260 {
                let actual = bm.copy_window(start, len);
                let expected = copy_window_byte_oracle(&bm, start, len);
                assert!(
                    actual.has_valid_padding(),
                    "invalid padding for shift={shift} len={len}"
                );
                assert_eq!(actual.data, expected.data, "shift={shift} len={len}");
                assert_eq!(actual.len, expected.len, "shift={shift} len={len}");
            }
            for len in [4096, 65537] {
                let actual = bm.copy_window(start, len);
                let expected = copy_window_byte_oracle(&bm, start, len);
                assert!(
                    actual.has_valid_padding(),
                    "invalid padding for shift={shift} len={len}"
                );
                assert_eq!(actual.data, expected.data, "shift={shift} len={len}");
                assert_eq!(actual.len, expected.len, "shift={shift} len={len}");
            }
        }

        // Exact end-of-bitmap boundary across all shifts and tail lengths.
        for tail_len in [0, 1, 7, 8, 63, 64, 65, 127, 128, 129, 255, 256, 4096] {
            for shift in 0..8 {
                let start = total_len - tail_len;
                let adjusted_start = start.saturating_sub((start % 8 + 8 - shift) % 8);
                let len = total_len - adjusted_start;
                let actual = bm.copy_window(adjusted_start, len);
                let expected = copy_window_byte_oracle(&bm, adjusted_start, len);
                assert!(
                    actual.has_valid_padding(),
                    "invalid padding at end for start={adjusted_start} len={len}"
                );
                assert_eq!(
                    actual.data, expected.data,
                    "end boundary start={adjusted_start} len={len}"
                );
            }
        }
    }

    #[test]
    fn test_copy_window_exact_source_tail_cases() {
        // Exercise pair_words < full_words (src.len() == out_bytes + 1) and
        // exact-end src.len() == out_bytes.
        for out_bytes in [1usize, 7, 8, 9, 15, 16, 17, 24] {
            let len = out_bytes * 8;
            for extra in [0usize, 1, 7, 8] {
                let src_len = len + extra;
                let data: Vec<u8> = (0..src_len.div_ceil(8))
                    .map(|i| (i as u8).wrapping_mul(73).wrapping_add(29))
                    .collect();
                let mut bm = Bitmap::from_parts(data, src_len);
                let rem = src_len % 8;
                if rem != 0 {
                    *bm.data.last_mut().unwrap() &= (1_u8 << rem) - 1;
                }
                for shift in 1..=extra.min(7) {
                    let window_len = src_len - shift;
                    let actual = bm.copy_window(shift, window_len);
                    let expected = copy_window_byte_oracle(&bm, shift, window_len);
                    assert!(
                        actual.has_valid_padding(),
                        "out_bytes={out_bytes} extra={extra} shift={shift}"
                    );
                    assert_eq!(
                        actual.data, expected.data,
                        "out_bytes={out_bytes} extra={extra} shift={shift}"
                    );
                }
            }
        }
    }
}
