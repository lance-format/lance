// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Modern ALP (Adaptive Lossless floating-Point) miniblock encoding.
//!
//! ALP maps finite-decimal floating-point values onto integers with a base-10
//! exponent transform, then bit-packs the Frame-of-Reference (FOR) or Delta
//! stream. Values that cannot be reconstructed bitwise are stored verbatim as
//! exceptions, which preserves NaN payloads, signed zeros, and subnormals.
//!
//! # Transform
//!
//! Two reconstruction paths are supported per chunk:
//!
//! - **Multiply** (classic `(e, f)` pair): `enc = round_ties_even(v * 10^e *
//!   10^-f)` and `v = enc * 10^f * 10^-e`. The two-step multiplication chain
//!   can diverge by 1 ULP for `f32`, so this path is only selected when it
//!   bitwise round-trips every non-exception value.
//! - **Divide** (`use_div`): `enc = round_ties_even(v * 10^e)` and `v = enc /
//!   10^e`. The reconstruction is a single correctly-rounded division, which
//!   repairs the `f32` truncation failures of the multiply chain.
//!
//! Every value is validated with a bitwise round-trip check (`to_bits()`
//! equality) before it is admitted to the integer stream.
//!
//! # Buffer layout
//!
//! Each mini-block chunk uses four value buffers (see
//! [`MiniBlockChunk::buffer_sizes`](crate::encodings::logical::primitive::miniblock::MiniBlockChunk::buffer_sizes)).
//!
//! - **Buffer 0 (payload):** bitpacked offsets, `enc - min` for FOR mode or
//!   `delta - min_delta` for Delta mode, using the same layout as
//!   `bitpack_out_of_line_vec`.
//! - **Buffer 1 (header):** per-chunk header:
//!   - `mode`: bit 0 = Delta, bit 1 = `use_div`
//!   - `e` / `f`: base-10 exponents (f is ignored when `use_div`)
//!   - `bit_width`: bits per packed offset
//!   - FOR: `min`; Delta: `first` then `min_delta` (little-endian i32/i64)
//! - **Buffer 2 (exception positions):** `u16` positions relative to the chunk
//! - **Buffer 3 (exception values):** original IEEE-754 bit patterns
//!
//! # Fallback
//!
//! A page that cannot be encoded with ALP (no encodable values, packed size at
//! or above the raw size, or any chunk exceeding `MAX_MINIBLOCK_BYTES`) falls
//! back to the flat [`ValueEncoder`], guaranteeing ALP never enlarges data.

mod restore;

#[cfg(all(
    feature = "bitpacking",
    target_arch = "aarch64",
    target_endian = "little"
))]
use std::arch::aarch64::*;
use std::fmt::Debug;
#[cfg(feature = "bitpacking")]
use std::mem::MaybeUninit;
use std::ops::Range;

use crate::buffer::LanceBuffer;
use crate::compression::MiniBlockDecompressor;
use crate::compression_config::AlpMode;
use crate::data::{BlockInfo, DataBlock, FixedWidthDataBlock};
#[cfg(feature = "bitpacking")]
use crate::encodings::logical::primitive::miniblock::{MAX_MINIBLOCK_BYTES, MiniBlockChunk};
use crate::encodings::logical::primitive::miniblock::{
    MiniBlockCompressed, MiniBlockCompressionContext, MiniBlockCompressor,
};
#[cfg(all(test, feature = "bitpacking"))]
use crate::encodings::physical::bitpacking::bitpack_out_of_line_vec;
#[cfg(feature = "bitpacking")]
use crate::encodings::physical::bitpacking::{
    ELEMS_PER_CHUNK, InlineBitpacking, bitpack_out_of_line_slice_into,
    out_of_line_payload_byte_lengths, unpack_out_of_line,
};
use crate::encodings::physical::try_vec_with_capacity;
use crate::encodings::physical::value::ValueEncoder;
use crate::format::EncodingUtils;
use crate::format::metadata;
use crate::format::metadata::CompressiveEncoding;
use crate::statistics::{GetStat, Stat};
use arrow_array::cast::AsArray;
#[cfg(feature = "bitpacking")]
use bytemuck::Pod;
#[cfg(feature = "bitpacking")]
use lance_bitpacking::{BitPackingUninit, FL_ORDER};

#[cfg(all(feature = "bitpacking", target_arch = "x86_64"))]
use lance_core::utils::cpu::CpuFeatures;
use lance_core::{Error, Result};

const MODE_DELTA: u8 = 0b0000_0001;
const MODE_DIV: u8 = 0b0000_0010;
/// ALP-RD splits values into a dictionary-coded left part (high bits) and a
/// bit-packed right part (low bits). See [`encode_chunk_f64_rd`].
const MODE_RD: u8 = 0b0000_0100;

/// Candidate right-part widths for the ALP-RD split.
const RD_SWEEP: [u8; 7] = [8, 16, 24, 32, 40, 48, 56];

const MAX_EXP_F32: u8 = 10;
const MAX_EXP_F64: u8 = 18;

const F10_F32: [f32; MAX_EXP_F32 as usize + 1] = [
    1.0,
    10.0,
    100.0,
    1000.0,
    10000.0,
    100000.0,
    1000000.0,
    10000000.0,
    100000000.0,
    1000000000.0,
    10000000000.0,
];
const IF10_F32: [f32; MAX_EXP_F32 as usize + 1] = [
    1.0,
    0.1,
    0.01,
    0.001,
    0.0001,
    0.00001,
    0.000001,
    0.0000001,
    0.00000001,
    0.000000001,
    0.0000000001,
];

const F10_F64: [f64; MAX_EXP_F64 as usize + 1] = [
    1.0,
    10.0,
    100.0,
    1000.0,
    10000.0,
    100000.0,
    1000000.0,
    10000000.0,
    100000000.0,
    1000000000.0,
    10000000000.0,
    100000000000.0,
    1000000000000.0,
    10000000000000.0,
    100000000000000.0,
    1000000000000000.0,
    10000000000000000.0,
    100000000000000000.0,
    1000000000000000000.0,
];
const IF10_F64: [f64; MAX_EXP_F64 as usize + 1] = [
    1.0,
    0.1,
    0.01,
    0.001,
    0.0001,
    0.00001,
    0.000001,
    0.0000001,
    0.00000001,
    0.000000001,
    0.0000000001,
    0.00000000001,
    0.000000000001,
    0.0000000000001,
    0.00000000000001,
    0.000000000000001,
    0.0000000000000001,
    0.00000000000000001,
    0.000000000000000001,
];

/// Chunk-level ALP transform parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct AlpParams {
    e: u8,
    f: u8,
    use_div: bool,
}

#[inline]
fn bits_required_u128(v: u128) -> u8 {
    if v == 0 {
        0
    } else {
        (128 - v.leading_zeros()) as u8
    }
}

/// Multiply `(e, f)` pairs plus the `use_div` pure-exponent candidates.
fn candidate_params(max_exp: u8) -> impl Iterator<Item = AlpParams> {
    let multiply = (1..=max_exp).flat_map(move |e| {
        (0..e).map(move |f| AlpParams {
            e,
            f,
            use_div: false,
        })
    });
    let divide = (1..=max_exp).map(move |e| AlpParams {
        e,
        f: 0,
        use_div: true,
    });
    multiply.chain(divide)
}

const SAMPLE_SIZE: usize = 32;

/// Copy a strided sample of `words` into `out`, returning the sample length.
///
/// Pages smaller than the sample size are copied in full so the estimator
/// sees every value; larger pages are sampled at a fixed stride.
#[inline]
fn fill_sample<T: Copy>(words: &[T], out: &mut [T; SAMPLE_SIZE]) -> usize {
    let n = words.len();
    if n <= SAMPLE_SIZE {
        out[..n].copy_from_slice(words);
        n
    } else {
        let step = n / SAMPLE_SIZE;
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = words[i * step];
        }
        SAMPLE_SIZE
    }
}

/// Copy a sample across both rows and intra-row components of a flattened
/// fixed-size list so periodic per-component anomalies (such as NaNs in column
/// 0) do not alias with a fixed stride.
#[inline]
fn fill_fsl_sample<T: Copy>(words: &[T], dimension: usize, out: &mut [T; SAMPLE_SIZE]) -> usize {
    let n = words.len();
    if n <= SAMPLE_SIZE {
        out[..n].copy_from_slice(words);
        return n;
    }
    if dimension <= 1 || !n.is_multiple_of(dimension) {
        return fill_sample(words, out);
    }
    let rows = n / dimension;
    let col_step = (dimension / SAMPLE_SIZE) | 1;
    for (i, slot) in out.iter_mut().enumerate() {
        let row = ((i as u128 * rows as u128) / SAMPLE_SIZE as u128) as usize;
        let col = if dimension >= SAMPLE_SIZE {
            (i * col_step) % dimension
        } else {
            i % dimension
        };
        *slot = words[row * dimension + col];
    }
    SAMPLE_SIZE
}

#[inline]
fn try_encode_f32(v: f32, params: AlpParams) -> Option<i32> {
    let bits = v.to_bits();
    if !v.is_finite() || bits == 0x8000_0000 {
        return None;
    }
    let e = params.e as usize;
    if params.use_div {
        let scaled = v * F10_F32[e];
        if !scaled.is_finite() {
            return None;
        }
        let enc = scaled.round_ties_even() as i32;
        let decoded = (enc as f32) / F10_F32[e];
        (decoded.to_bits() == bits).then_some(enc)
    } else {
        let f = params.f as usize;
        let scaled = v * F10_F32[e] * IF10_F32[f];
        if !scaled.is_finite() {
            return None;
        }
        let enc = scaled.round_ties_even() as i32;
        let decoded = (enc as f32) * F10_F32[f] * IF10_F32[e];
        (decoded.to_bits() == bits).then_some(enc)
    }
}

#[inline]
fn try_encode_f64(v: f64, params: AlpParams) -> Option<i64> {
    let bits = v.to_bits();
    if !v.is_finite() || bits == 0x8000_0000_0000_0000 {
        return None;
    }
    let e = params.e as usize;
    if params.use_div {
        let scaled = v * F10_F64[e];
        if !scaled.is_finite() {
            return None;
        }
        let enc = scaled.round_ties_even() as i64;
        let decoded = (enc as f64) / F10_F64[e];
        (decoded.to_bits() == bits).then_some(enc)
    } else {
        let f = params.f as usize;
        let scaled = v * F10_F64[e] * IF10_F64[f];
        if !scaled.is_finite() {
            return None;
        }
        let enc = scaled.round_ties_even() as i64;
        let decoded = (enc as f64) * F10_F64[f] * IF10_F64[e];
        (decoded.to_bits() == bits).then_some(enc)
    }
}

/// Pick the cheapest `(e, f)`/`use_div` candidate on a small sample.
///
/// Candidates run in the same order as the original exhaustive scan so that
/// equal-cost ties resolve identically. A candidate is pruned as soon as its
/// exception cost alone reaches the current best: the full-page estimate is a
/// superset of the partial one, so the pruned candidate cannot win.
fn select_params_f32(words: &[u32]) -> Option<AlpParams> {
    select_params_with_cost_f32(words).map(|(params, _)| params)
}

/// [`select_params_f32`] plus the estimated sample cost of the selected candidate.
fn select_params_with_cost_f32(words: &[u32]) -> Option<(AlpParams, usize)> {
    let mut sample_buf = [0u32; SAMPLE_SIZE];
    let sample_len = fill_sample(words, &mut sample_buf);
    select_params_with_cost_f32_sample(&sample_buf[..sample_len])
}

fn select_params_with_cost_f32_sample(sample: &[u32]) -> Option<(AlpParams, usize)> {
    let mut best = None;
    let mut best_cost = usize::MAX;
    for params in candidate_params(MAX_EXP_F32) {
        let Some(cost) = sample_cost_f32(sample, params, best_cost) else {
            continue;
        };
        if cost < best_cost {
            best_cost = cost;
            best = Some(params);
        }
    }
    best.map(|params| (params, best_cost))
}

fn select_params_f64(words: &[u64]) -> Option<AlpParams> {
    let mut sample_buf = [0u64; SAMPLE_SIZE];
    let sample_len = fill_sample(words, &mut sample_buf);
    let sample = &sample_buf[..sample_len];
    let mut best = None;
    let mut best_cost = usize::MAX;
    for params in candidate_params(MAX_EXP_F64) {
        let Some(cost) = sample_cost_f64(sample, params, best_cost) else {
            continue;
        };
        if cost < best_cost {
            best_cost = cost;
            best = Some(params);
        }
    }
    best
}

/// Estimated candidate cost on a small sample, or `None` when the candidate
/// cannot beat `cutoff` (already provably worse than the current best).
fn sample_cost_f32(words: &[u32], params: AlpParams, cutoff: usize) -> Option<usize> {
    const EXCEPTION_COST: usize = 2 + 4;
    let mut exceptions = 0usize;
    let mut min = i32::MAX;
    let mut max = i32::MIN;
    let mut any = false;
    for &w in words {
        match try_encode_f32(f32::from_bits(w), params) {
            Some(enc) => {
                any = true;
                min = min.min(enc);
                max = max.max(enc);
                // min/max only grow, so the byte estimate is a lower bound on
                // the final cost: a candidate that already cannot beat the
                // current best is pruned exactly as if it finished scanning.
                let data_bytes = (bits_required_u128((max as i128 - min as i128) as u128).max(1)
                    as usize
                    * words.len())
                .div_ceil(8);
                if data_bytes + exceptions * EXCEPTION_COST >= cutoff {
                    return None;
                }
            }
            None => {
                exceptions += 1;
                if exceptions * EXCEPTION_COST >= cutoff {
                    return None;
                }
            }
        }
    }
    if !any {
        return None;
    }
    let range = (max as i128 - min as i128) as u128;
    let bit_width = bits_required_u128(range).max(1);
    let data_bytes = (bit_width as usize * words.len()).div_ceil(8);
    Some(data_bytes + exceptions * EXCEPTION_COST)
}

/// Estimated candidate cost on a small sample, or `None` when the candidate
/// cannot beat `cutoff` (already provably worse than the current best).
fn sample_cost_f64(words: &[u64], params: AlpParams, cutoff: usize) -> Option<usize> {
    const EXCEPTION_COST: usize = 2 + 8;
    let mut exceptions = 0usize;
    let mut min = i64::MAX;
    let mut max = i64::MIN;
    let mut any = false;
    for &w in words {
        match try_encode_f64(f64::from_bits(w), params) {
            Some(enc) => {
                any = true;
                min = min.min(enc);
                max = max.max(enc);
                let data_bytes = (bits_required_u128((max as i128 - min as i128) as u128).max(1)
                    as usize
                    * words.len())
                .div_ceil(8);
                if data_bytes + exceptions * EXCEPTION_COST >= cutoff {
                    return None;
                }
            }
            None => {
                exceptions += 1;
                if exceptions * EXCEPTION_COST >= cutoff {
                    return None;
                }
            }
        }
    }
    if !any {
        return None;
    }
    let range = (max as i128 - min as i128) as u128;
    let bit_width = bits_required_u128(range).max(1);
    let data_bytes = (bit_width as usize * words.len()).div_ceil(8);
    Some(data_bytes + exceptions * EXCEPTION_COST)
}

/// Opt-in ALP encoder, selected via compression metadata/config.
///
/// The encoder is version-gated by the caller (Lance file version >= 2.2). It
/// falls back to [`ValueEncoder`] when ALP is ineffective for the page.
#[derive(Debug, Clone)]
pub struct AlpMiniBlockEncoder {
    bits_per_value: u64,
}

impl AlpMiniBlockEncoder {
    // The out-of-line bitpack layout pads chunks to 1024-value blocks.
    pub(crate) const VALUES_PER_CHUNK: u64 = 1024;
    // A larger list chunk may span multiple packing blocks. Exception positions
    // in a packet use u16 indices regardless of the number of packing blocks.
    pub(super) const MAX_LIST_CHUNK_ITEMS: u64 = u16::MAX as u64;

    pub fn new(bits_per_value: u64) -> Self {
        assert!(bits_per_value == 32 || bits_per_value == 64);
        Self { bits_per_value }
    }

    /// Try a uniform row partition. Returning `None` rejects ALP for the whole page.
    #[cfg(feature = "bitpacking")]
    pub(crate) fn try_compress_rows(
        &self,
        data: &FixedWidthDataBlock,
        rows_per_chunk: usize,
        items_per_row: usize,
    ) -> Result<Option<(MiniBlockCompressed, CompressiveEncoding)>> {
        let chunking = AlpChunking {
            items_per_chunk: rows_per_chunk * items_per_row,
            items_per_row,
            full_chunk_log: MiniBlockChunk::log_for_fixed_width_chunk(rows_per_chunk as u64),
        };
        debug_assert!(
            (1..=Self::MAX_LIST_CHUNK_ITEMS as usize).contains(&chunking.items_per_chunk)
        );
        debug_assert_eq!(data.bits_per_value, self.bits_per_value);
        match self.bits_per_value {
            32 => encode_page_f32(data, chunking),
            64 => encode_page_f64(data, chunking),
            _ => unreachable!(),
        }
    }

    #[cfg(not(feature = "bitpacking"))]
    pub(crate) fn try_compress_rows(
        &self,
        _data: &FixedWidthDataBlock,
        _rows_per_chunk: usize,
        _items_per_row: usize,
    ) -> Result<Option<(MiniBlockCompressed, CompressiveEncoding)>> {
        Ok(None)
    }
}

#[cfg(feature = "bitpacking")]
#[derive(Clone, Copy)]
struct AlpChunking {
    items_per_chunk: usize,
    items_per_row: usize,
    full_chunk_log: u8,
}

#[cfg(feature = "bitpacking")]
impl AlpChunking {
    fn chunk(self, items: usize, sizes: [u32; 4]) -> MiniBlockChunk {
        MiniBlockChunk {
            buffer_sizes: sizes.iter().copied().collect(),
            log_num_values: if items == self.items_per_chunk {
                self.full_chunk_log
            } else {
                0
            },
        }
    }
}

/// Whether the ALP transform is expected to save at least 1/8 of raw storage,
/// judged on a 32-value sample drawn across rows and intra-row components of a
/// fixed-size list of flattened `dimension`.
///
/// The entropy gate in [`should_use_alp`] also admits low-precision floats such
/// as `f16`/`bf16` values widened to `f32`. Their best sample candidate costs
/// about as much as the raw sample, sometimes slightly less, and the page
/// encoder then rejects ALP. `f64` pages always pass because ALP-RD, the `f64`
/// fallback, has no sample estimate.
pub(crate) fn alp_sample_applicable(data: &FixedWidthDataBlock, dimension: usize) -> bool {
    match data.bits_per_value {
        32 => {
            let words = data.data.borrow_to_typed_view::<u32>();
            let mut sample_buf = [0u32; SAMPLE_SIZE];
            let sample_len = fill_fsl_sample(&words, dimension, &mut sample_buf);
            let sample_bytes = sample_len * size_of::<u32>();
            select_params_with_cost_f32_sample(&sample_buf[..sample_len])
                .is_some_and(|(_, cost)| cost * 8 <= sample_bytes * 7)
        }
        64 => true,
        _ => false,
    }
}

/// Decide whether ALP should be attempted for a block, based on the mode and
/// (in `Auto`) the precomputed byte-position entropy.
///
/// The `Auto` threshold is deliberately higher than the one used by BSS: a
/// false positive only wastes one candidate scan that falls back, while a
/// false negative silently gives up a lossless win.
pub fn should_use_alp(data: &FixedWidthDataBlock, mode: AlpMode) -> bool {
    match mode {
        AlpMode::Off => false,
        AlpMode::On => true,
        AlpMode::Auto => low_byte_position_entropy(data),
    }
}

fn low_byte_position_entropy(data: &FixedWidthDataBlock) -> bool {
    // The byte-position statistic samples 64 values, so its upper bound is
    // 6.0 bits. On the 4M-value evaluation corpus (2026-10-23, EC2 i4i.4xlarge),
    // the best ALP-suitable datasets (prices/sensor/drift, f32+f64) peak at
    // 4.504 average bits per byte position, while incompressible random data
    // (gaussian/uniform, f32+f64) bottoms out at 4.72. 4.6 separates the two:
    // suitable data keeps every page, random data never enters the candidate
    // scan (a false positive only wastes one scan that falls back). A higher
    // threshold like 5.0 lets gaussian32/uniform32 through the gate on most
    // pages and costs 4.5-4.8x encode throughput on those columns.
    const AUTO_ENTROPY_THRESHOLD: f64 = 4.6;
    let Some(entropy_stat) = data.get_stat(Stat::BytePositionEntropy) else {
        return false;
    };
    let entropies = entropy_stat.as_primitive::<arrow_array::types::UInt64Type>();
    if entropies.is_empty() {
        return false;
    }
    let sum: u64 = entropies.values().iter().sum();
    let avg_entropy = sum as f64 / entropies.len() as f64 / 1000.0;
    avg_entropy < AUTO_ENTROPY_THRESHOLD
}

impl MiniBlockCompressor for AlpMiniBlockEncoder {
    fn compress(
        &self,
        context: MiniBlockCompressionContext,
        page: DataBlock,
    ) -> Result<(MiniBlockCompressed, CompressiveEncoding)> {
        let DataBlock::FixedWidth(data) = page else {
            return Err(Error::invalid_input(
                "ALP encoding only supports FixedWidth data blocks",
            ));
        };

        if data.bits_per_value != self.bits_per_value {
            return Err(Error::invalid_input("ALP bits_per_value mismatch"));
        }

        if data.num_values == 0 {
            return Ok((
                MiniBlockCompressed {
                    data: vec![
                        LanceBuffer::empty(),
                        LanceBuffer::empty(),
                        LanceBuffer::empty(),
                        LanceBuffer::empty(),
                    ],
                    chunks: vec![],
                    num_values: 0,
                },
                EncodingUtils::alp(self.bits_per_value as u32),
            ));
        }

        let Some(encoded) = self.try_compress_rows(&data, Self::VALUES_PER_CHUNK as usize, 1)?
        else {
            return ValueEncoder::default().compress(context, DataBlock::FixedWidth(data));
        };
        Ok(encoded)
    }
}

#[cfg(feature = "bitpacking")]
struct EncodeScratch<T, U> {
    encoded: Vec<T>,
    offsets: Vec<U>,
    exception_positions: Vec<u16>,
    exception_bits: Vec<u8>,
}

#[cfg(feature = "bitpacking")]
impl<T: Copy + Default, U: Copy + Default> EncodeScratch<T, U> {
    fn with_chunk_capacity(max_chunk: usize) -> Self {
        Self {
            encoded: vec![T::default(); max_chunk],
            offsets: vec![U::default(); max_chunk],
            exception_positions: Vec::new(),
            exception_bits: Vec::new(),
        }
    }

    fn prepare(&mut self, n: usize) {
        if self.encoded.len() < n {
            self.encoded.resize(n, T::default());
        }
        if self.offsets.len() < n {
            self.offsets.resize(n, U::default());
        }
        self.exception_positions.clear();
        self.exception_bits.clear();
    }
}

#[cfg(feature = "bitpacking")]
fn encode_page_f32(
    data: &FixedWidthDataBlock,
    chunking: AlpChunking,
) -> Result<Option<(MiniBlockCompressed, CompressiveEncoding)>> {
    let max_chunk = chunking.items_per_chunk;
    let words = data.data.borrow_to_typed_view::<u32>();
    let Some(params) = select_params_f32(&words) else {
        return Ok(None);
    };

    let num_chunks = words.len().div_ceil(max_chunk);
    let mut buf0: Vec<u32> = Vec::with_capacity(words.len() / 2);
    let mut buf1: Vec<u8> = Vec::with_capacity(num_chunks * 12);
    let mut buf2: Vec<u8> = Vec::new();
    let mut buf3: Vec<u8> = Vec::new();
    let mut chunks = Vec::with_capacity(num_chunks);
    let mut compressed_size = 0usize;
    let mut scratch = EncodeScratch::<i32, u32>::with_chunk_capacity(max_chunk);

    for chunk in words.chunks(max_chunk) {
        let Some(sizes) = encode_chunk_f32_into(
            chunk,
            params,
            &mut scratch,
            &mut buf0,
            &mut buf1,
            &mut buf2,
            &mut buf3,
        )?
        else {
            return Ok(None);
        };
        compressed_size +=
            sizes[0] as usize + sizes[1] as usize + sizes[2] as usize + sizes[3] as usize;

        chunks.push(chunking.chunk(chunk.len(), sizes));
    }

    if compressed_size >= data.data.len() {
        return Ok(None);
    }
    Ok(Some((
        MiniBlockCompressed {
            data: vec![
                LanceBuffer::reinterpret_vec(buf0),
                LanceBuffer::from(buf1),
                LanceBuffer::from(buf2),
                LanceBuffer::from(buf3),
            ],
            chunks,
            num_values: data.num_values / chunking.items_per_row as u64,
        },
        EncodingUtils::alp(32),
    )))
}

#[cfg(feature = "bitpacking")]
fn encode_page_f64(
    data: &FixedWidthDataBlock,
    chunking: AlpChunking,
) -> Result<Option<(MiniBlockCompressed, CompressiveEncoding)>> {
    let max_chunk = chunking.items_per_chunk;
    let words = data.data.borrow_to_typed_view::<u64>();
    let Some(params) = select_params_f64(&words) else {
        return encode_page_f64_rd(&words, chunking);
    };

    let num_chunks = words.len().div_ceil(max_chunk);
    let mut buf0: Vec<u64> = Vec::with_capacity(words.len() / 2);
    let mut buf1: Vec<u8> = Vec::with_capacity(num_chunks * 20);
    let mut buf2: Vec<u8> = Vec::new();
    let mut buf3: Vec<u8> = Vec::new();
    let mut chunks = Vec::with_capacity(num_chunks);
    let mut compressed_size = 0usize;
    let mut scratch = EncodeScratch::<i64, u64>::with_chunk_capacity(max_chunk);

    for chunk in words.chunks(max_chunk) {
        let Some(sizes) = encode_chunk_f64_into(
            chunk,
            params,
            &mut scratch,
            &mut buf0,
            &mut buf1,
            &mut buf2,
            &mut buf3,
        )?
        else {
            return encode_page_f64_rd(&words, chunking);
        };
        compressed_size +=
            sizes[0] as usize + sizes[1] as usize + sizes[2] as usize + sizes[3] as usize;

        chunks.push(chunking.chunk(chunk.len(), sizes));
    }

    if compressed_size >= data.data.len() {
        return encode_page_f64_rd(&words, chunking);
    }
    Ok(Some((
        MiniBlockCompressed {
            data: vec![
                LanceBuffer::reinterpret_vec(buf0),
                LanceBuffer::from(buf1),
                LanceBuffer::from(buf2),
                LanceBuffer::from(buf3),
            ],
            chunks,
            num_values: data.num_values / chunking.items_per_row as u64,
        },
        EncodingUtils::alp(64),
    )))
}

#[cfg(feature = "bitpacking")]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn record_slot_32(
    i: usize,
    w: u32,
    enc: i32,
    ok: bool,
    encoded: &mut [i32],
    first_encodable: &mut Option<i32>,
    prev: &mut i32,
    exception_positions: &mut Vec<u16>,
    exception_bits: &mut Vec<u8>,
) {
    if ok {
        if first_encodable.is_none() {
            *first_encodable = Some(enc);
        }
        *prev = enc;
        encoded[i] = enc;
    } else {
        encoded[i] = *prev;
        exception_positions.push(i as u16);
        exception_bits.extend_from_slice(&w.to_le_bytes());
    }
}

#[cfg(feature = "bitpacking")]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn record_slot_64(
    i: usize,
    w: u64,
    enc: i64,
    ok: bool,
    encoded: &mut [i64],
    first_encodable: &mut Option<i64>,
    prev: &mut i64,
    exception_positions: &mut Vec<u16>,
    exception_bits: &mut Vec<u8>,
) {
    if ok {
        if first_encodable.is_none() {
            *first_encodable = Some(enc);
        }
        *prev = enc;
        encoded[i] = enc;
    } else {
        encoded[i] = *prev;
        exception_positions.push(i as u16);
        exception_bits.extend_from_slice(&w.to_le_bytes());
    }
}

#[cfg(all(
    feature = "bitpacking",
    any(test, not(all(target_arch = "aarch64", target_endian = "little")))
))]
fn transform_chunk_f32_scalar(
    words: &[u32],
    params: AlpParams,
    encoded: &mut [i32],
    exception_positions: &mut Vec<u16>,
    exception_bits: &mut Vec<u8>,
) -> Option<i32> {
    let mut first_encodable = None;
    let mut prev = 0i32;
    let e = params.e as usize;

    if params.use_div {
        let scale = F10_F32[e];
        for (i, &w) in words.iter().enumerate() {
            let v = f32::from_bits(w);
            let scaled = v * scale;
            let enc = scaled.round_ties_even() as i32;
            let ok = scaled.is_finite() && ((enc as f32) / scale).to_bits() == w;
            record_slot_32(
                i,
                w,
                enc,
                ok,
                encoded,
                &mut first_encodable,
                &mut prev,
                exception_positions,
                exception_bits,
            );
        }
    } else {
        let f = params.f as usize;
        let scale_e = F10_F32[e];
        let inv_f = IF10_F32[f];
        let reconstruct_scale = F10_F32[f];
        let reconstruct_inv = IF10_F32[e];
        for (i, &w) in words.iter().enumerate() {
            let v = f32::from_bits(w);
            let scaled = (v * scale_e) * inv_f;
            let enc = scaled.round_ties_even() as i32;
            let ok = scaled.is_finite()
                && (((enc as f32) * reconstruct_scale) * reconstruct_inv).to_bits() == w;
            record_slot_32(
                i,
                w,
                enc,
                ok,
                encoded,
                &mut first_encodable,
                &mut prev,
                exception_positions,
                exception_bits,
            );
        }
    }

    first_encodable
}

/// 8-lane AVX2 fast path for `f32` ALP transformation.
///
/// Processes 8 lanes via `_mm256_round_ps::<0x08>` (explicit round-ties-to-even)
/// when all 8 scaled magnitudes are strictly below `2^30` (guaranteeing exact
/// `i32` conversion) and all 8 lanes bitwise round-trip. Any 8-lane group with
/// an out-of-range value, `NaN`/`±inf`, `-0.0`, or exception falls back to the
/// scalar loop for bit-for-bit identical exception bookkeeping.
#[cfg(all(feature = "bitpacking", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn transform_chunk_f32_avx2(
    words: &[u32],
    params: AlpParams,
    encoded: &mut [i32],
    exception_positions: &mut Vec<u16>,
    exception_bits: &mut Vec<u8>,
) -> Option<i32> {
    use std::arch::x86_64::*;

    let n = words.len();
    let mut i = 0usize;
    let mut first_encodable = None;
    let mut prev = 0i32;
    let e = params.e as usize;

    let sign_mask = _mm256_set1_ps(-0.0);
    let limit_2p30 = _mm256_set1_ps(1_073_741_824.0); // 2^30

    if params.use_div {
        let scale = F10_F32[e];
        let scale_v = _mm256_set1_ps(scale);
        while i + 8 <= n {
            // SAFETY: `i + 8 <= n == words.len() <= encoded.len()`.
            let raw_w = unsafe { _mm256_loadu_si256(words.as_ptr().add(i).cast()) };
            let v = _mm256_castsi256_ps(raw_w);
            let scaled = _mm256_mul_ps(v, scale_v);
            let abs_scaled = _mm256_andnot_ps(sign_mask, scaled);
            let in_range = _mm256_cmp_ps::<_CMP_LT_OQ>(abs_scaled, limit_2p30);
            if _mm256_movemask_ps(in_range) == 0xFF {
                let rounded = _mm256_round_ps::<0x08>(scaled);
                let enc_v = _mm256_cvttps_epi32(rounded);
                let enc_f32 = _mm256_cvtepi32_ps(enc_v);
                let recon = _mm256_div_ps(enc_f32, scale_v);
                let eq = _mm256_cmpeq_epi32(_mm256_castps_si256(recon), raw_w);
                if _mm256_movemask_ps(_mm256_castsi256_ps(eq)) == 0xFF {
                    // SAFETY: `encoded` has at least `n` initialized elements.
                    unsafe { _mm256_storeu_si256(encoded.as_mut_ptr().add(i).cast(), enc_v) };
                    if first_encodable.is_none() {
                        first_encodable = Some(encoded[i]);
                    }
                    prev = encoded[i + 7];
                    i += 8;
                    continue;
                }
            }
            for (off, &w) in words[i..i + 8].iter().enumerate() {
                let j = i + off;
                let vf = f32::from_bits(w);
                let sc = vf * scale;
                let enc = sc.round_ties_even() as i32;
                let ok = sc.is_finite() && ((enc as f32) / scale).to_bits() == w;
                record_slot_32(
                    j,
                    w,
                    enc,
                    ok,
                    encoded,
                    &mut first_encodable,
                    &mut prev,
                    exception_positions,
                    exception_bits,
                );
            }
            i += 8;
        }
        for (j, &w) in words[i..n].iter().enumerate() {
            let idx = i + j;
            let vf = f32::from_bits(w);
            let sc = vf * scale;
            let enc = sc.round_ties_even() as i32;
            let ok = sc.is_finite() && ((enc as f32) / scale).to_bits() == w;
            record_slot_32(
                idx,
                w,
                enc,
                ok,
                encoded,
                &mut first_encodable,
                &mut prev,
                exception_positions,
                exception_bits,
            );
        }
    } else {
        let f = params.f as usize;
        let scale_e = F10_F32[e];
        let inv_f = IF10_F32[f];
        let reconstruct_scale = F10_F32[f];
        let reconstruct_inv = IF10_F32[e];
        let scale_e_v = _mm256_set1_ps(scale_e);
        let inv_f_v = _mm256_set1_ps(inv_f);
        let recon_scale_v = _mm256_set1_ps(reconstruct_scale);
        let recon_inv_v = _mm256_set1_ps(reconstruct_inv);

        while i + 8 <= n {
            // SAFETY: `i + 8 <= n == words.len() <= encoded.len()`.
            let raw_w = unsafe { _mm256_loadu_si256(words.as_ptr().add(i).cast()) };
            let v = _mm256_castsi256_ps(raw_w);
            let scaled = _mm256_mul_ps(_mm256_mul_ps(v, scale_e_v), inv_f_v);
            let abs_scaled = _mm256_andnot_ps(sign_mask, scaled);
            let in_range = _mm256_cmp_ps::<_CMP_LT_OQ>(abs_scaled, limit_2p30);
            if _mm256_movemask_ps(in_range) == 0xFF {
                let rounded = _mm256_round_ps::<0x08>(scaled);
                let enc_v = _mm256_cvttps_epi32(rounded);
                let enc_f32 = _mm256_cvtepi32_ps(enc_v);
                let recon = _mm256_mul_ps(_mm256_mul_ps(enc_f32, recon_scale_v), recon_inv_v);
                let eq = _mm256_cmpeq_epi32(_mm256_castps_si256(recon), raw_w);
                if _mm256_movemask_ps(_mm256_castsi256_ps(eq)) == 0xFF {
                    // SAFETY: `encoded` has at least `n` initialized elements.
                    unsafe { _mm256_storeu_si256(encoded.as_mut_ptr().add(i).cast(), enc_v) };
                    if first_encodable.is_none() {
                        first_encodable = Some(encoded[i]);
                    }
                    prev = encoded[i + 7];
                    i += 8;
                    continue;
                }
            }
            for (off, &w) in words[i..i + 8].iter().enumerate() {
                let j = i + off;
                let vf = f32::from_bits(w);
                let sc = (vf * scale_e) * inv_f;
                let enc = sc.round_ties_even() as i32;
                let ok = sc.is_finite()
                    && (((enc as f32) * reconstruct_scale) * reconstruct_inv).to_bits() == w;
                record_slot_32(
                    j,
                    w,
                    enc,
                    ok,
                    encoded,
                    &mut first_encodable,
                    &mut prev,
                    exception_positions,
                    exception_bits,
                );
            }
            i += 8;
        }
        for (j, &w) in words[i..n].iter().enumerate() {
            let idx = i + j;
            let vf = f32::from_bits(w);
            let sc = (vf * scale_e) * inv_f;
            let enc = sc.round_ties_even() as i32;
            let ok = sc.is_finite()
                && (((enc as f32) * reconstruct_scale) * reconstruct_inv).to_bits() == w;
            record_slot_32(
                idx,
                w,
                enc,
                ok,
                encoded,
                &mut first_encodable,
                &mut prev,
                exception_positions,
                exception_bits,
            );
        }
    }

    first_encodable
}

/// 4-lane NEON fast path for `f32` ALP transformation.
///
/// Processes 4 lanes via `vcvtnq_s32_f32` (static round-ties-to-even
/// conversion, independent of FPCR) when all 4 scaled magnitudes are strictly
/// below `2^31` (guaranteeing exact `i32` conversion since the largest
/// `f32 < 2^31` is `2^31 - 128 <= i32::MAX`) and all 4 lanes bitwise
/// round-trip. Any 4-lane group with an out-of-range value, `NaN`/`±inf`,
/// `-0.0`, or exception falls back to the scalar loop for bit-for-bit identical
/// exception bookkeeping.
#[cfg(all(
    feature = "bitpacking",
    target_arch = "aarch64",
    target_endian = "little"
))]
fn transform_chunk_f32_neon(
    words: &[u32],
    params: AlpParams,
    encoded: &mut [i32],
    exception_positions: &mut Vec<u16>,
    exception_bits: &mut Vec<u8>,
) -> Option<i32> {
    let n = words.len();
    assert!(
        encoded.len() >= n,
        "encoded buffer too short: {} < {}",
        encoded.len(),
        n
    );
    let mut i = 0usize;
    let mut first_encodable = None;
    let mut prev = 0i32;
    let e = params.e as usize;

    // SAFETY: `aarch64` guarantees baseline NEON support.
    unsafe {
        let limit_2p31 = vdupq_n_f32(2_147_483_648.0); // 2^31

        if params.use_div {
            let scale = F10_F32[e];
            let scale_v = vdupq_n_f32(scale);
            while i + 4 <= n {
                // SAFETY: `i + 4 <= n == words.len() <= encoded.len()`.
                let raw_w = vld1q_u32(words.as_ptr().add(i));
                let v = vreinterpretq_f32_u32(raw_w);
                let scaled = vmulq_f32(v, scale_v);
                let in_range = vcltq_f32(vabsq_f32(scaled), limit_2p31);
                if vminvq_u32(in_range) != 0 {
                    let enc_v = vcvtnq_s32_f32(scaled);
                    let enc_f32 = vcvtq_f32_s32(enc_v);
                    let recon = vdivq_f32(enc_f32, scale_v);
                    let eq = vceqq_u32(vreinterpretq_u32_f32(recon), raw_w);
                    if vminvq_u32(eq) != 0 {
                        // SAFETY: `encoded` has at least `n` initialized elements.
                        vst1q_s32(encoded.as_mut_ptr().add(i), enc_v);
                        if first_encodable.is_none() {
                            first_encodable = Some(vgetq_lane_s32::<0>(enc_v));
                        }
                        prev = vgetq_lane_s32::<3>(enc_v);
                        i += 4;
                        continue;
                    }
                }
                for (off, &w) in words[i..i + 4].iter().enumerate() {
                    let j = i + off;
                    let vf = f32::from_bits(w);
                    let sc = vf * scale;
                    let enc = sc.round_ties_even() as i32;
                    let ok = sc.is_finite() && ((enc as f32) / scale).to_bits() == w;
                    record_slot_32(
                        j,
                        w,
                        enc,
                        ok,
                        encoded,
                        &mut first_encodable,
                        &mut prev,
                        exception_positions,
                        exception_bits,
                    );
                }
                i += 4;
            }
            for (j, &w) in words[i..n].iter().enumerate() {
                let idx = i + j;
                let vf = f32::from_bits(w);
                let sc = vf * scale;
                let enc = sc.round_ties_even() as i32;
                let ok = sc.is_finite() && ((enc as f32) / scale).to_bits() == w;
                record_slot_32(
                    idx,
                    w,
                    enc,
                    ok,
                    encoded,
                    &mut first_encodable,
                    &mut prev,
                    exception_positions,
                    exception_bits,
                );
            }
        } else {
            let f = params.f as usize;
            let scale_e = F10_F32[e];
            let inv_f = IF10_F32[f];
            let reconstruct_scale = F10_F32[f];
            let reconstruct_inv = IF10_F32[e];
            let scale_e_v = vdupq_n_f32(scale_e);
            let inv_f_v = vdupq_n_f32(inv_f);
            let recon_scale_v = vdupq_n_f32(reconstruct_scale);
            let recon_inv_v = vdupq_n_f32(reconstruct_inv);

            while i + 4 <= n {
                // SAFETY: `i + 4 <= n == words.len() <= encoded.len()`.
                let raw_w = vld1q_u32(words.as_ptr().add(i));
                let v = vreinterpretq_f32_u32(raw_w);
                let scaled = vmulq_f32(vmulq_f32(v, scale_e_v), inv_f_v);
                let in_range = vcltq_f32(vabsq_f32(scaled), limit_2p31);
                if vminvq_u32(in_range) != 0 {
                    let enc_v = vcvtnq_s32_f32(scaled);
                    let enc_f32 = vcvtq_f32_s32(enc_v);
                    let recon = vmulq_f32(vmulq_f32(enc_f32, recon_scale_v), recon_inv_v);
                    let eq = vceqq_u32(vreinterpretq_u32_f32(recon), raw_w);
                    if vminvq_u32(eq) != 0 {
                        // SAFETY: `encoded` has at least `n` initialized elements.
                        vst1q_s32(encoded.as_mut_ptr().add(i), enc_v);
                        if first_encodable.is_none() {
                            first_encodable = Some(vgetq_lane_s32::<0>(enc_v));
                        }
                        prev = vgetq_lane_s32::<3>(enc_v);
                        i += 4;
                        continue;
                    }
                }
                for (off, &w) in words[i..i + 4].iter().enumerate() {
                    let j = i + off;
                    let vf = f32::from_bits(w);
                    let sc = (vf * scale_e) * inv_f;
                    let enc = sc.round_ties_even() as i32;
                    let ok = sc.is_finite()
                        && (((enc as f32) * reconstruct_scale) * reconstruct_inv).to_bits() == w;
                    record_slot_32(
                        j,
                        w,
                        enc,
                        ok,
                        encoded,
                        &mut first_encodable,
                        &mut prev,
                        exception_positions,
                        exception_bits,
                    );
                }
                i += 4;
            }
            for (j, &w) in words[i..n].iter().enumerate() {
                let idx = i + j;
                let vf = f32::from_bits(w);
                let sc = (vf * scale_e) * inv_f;
                let enc = sc.round_ties_even() as i32;
                let ok = sc.is_finite()
                    && (((enc as f32) * reconstruct_scale) * reconstruct_inv).to_bits() == w;
                record_slot_32(
                    idx,
                    w,
                    enc,
                    ok,
                    encoded,
                    &mut first_encodable,
                    &mut prev,
                    exception_positions,
                    exception_bits,
                );
            }
        }
    }

    first_encodable
}

#[cfg(all(
    feature = "bitpacking",
    any(test, not(all(target_arch = "aarch64", target_endian = "little")))
))]
fn transform_chunk_f64_scalar(
    words: &[u64],
    params: AlpParams,
    encoded: &mut [i64],
    exception_positions: &mut Vec<u16>,
    exception_bits: &mut Vec<u8>,
) -> Option<i64> {
    let mut first_encodable = None;
    let mut prev = 0i64;
    let e = params.e as usize;

    if params.use_div {
        let scale = F10_F64[e];
        for (i, &w) in words.iter().enumerate() {
            let v = f64::from_bits(w);
            let scaled = v * scale;
            let enc = scaled.round_ties_even() as i64;
            let ok = scaled.is_finite() && ((enc as f64) / scale).to_bits() == w;
            record_slot_64(
                i,
                w,
                enc,
                ok,
                encoded,
                &mut first_encodable,
                &mut prev,
                exception_positions,
                exception_bits,
            );
        }
    } else {
        let f = params.f as usize;
        let scale_e = F10_F64[e];
        let inv_f = IF10_F64[f];
        let reconstruct_scale = F10_F64[f];
        let reconstruct_inv = IF10_F64[e];
        for (i, &w) in words.iter().enumerate() {
            let v = f64::from_bits(w);
            let scaled = (v * scale_e) * inv_f;
            let enc = scaled.round_ties_even() as i64;
            let ok = scaled.is_finite()
                && (((enc as f64) * reconstruct_scale) * reconstruct_inv).to_bits() == w;
            record_slot_64(
                i,
                w,
                enc,
                ok,
                encoded,
                &mut first_encodable,
                &mut prev,
                exception_positions,
                exception_bits,
            );
        }
    }

    first_encodable
}

/// 4-lane AVX2 magic-double fast path for `f64` ALP transformation.
///
/// AVX2 lacks 64-bit float<->int conversions (`vcvttpd2qq`/`vcvtqq2pd` require
/// AVX-512DQ). For finite `|scaled| < 2^51`, adding `MAGIC = 3 * 2^51`
/// (`0x4338_0000_0000_0000`) places `m = scaled + MAGIC` inside `(2^52, 2^53)`,
/// where IEEE-754 addition rounds to the nearest integer with ties-to-even,
/// `m - MAGIC` recovers `enc as f64`, and `bits(m) - bits(MAGIC)` yields the
/// exact two's-complement `i64`. Any 4-lane group outside `(-2^51, 2^51)` or
/// failing bitwise round-trip falls back to the scalar loop.
#[cfg(all(feature = "bitpacking", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn transform_chunk_f64_avx2(
    words: &[u64],
    params: AlpParams,
    encoded: &mut [i64],
    exception_positions: &mut Vec<u16>,
    exception_bits: &mut Vec<u8>,
) -> Option<i64> {
    use std::arch::x86_64::*;

    const MAGIC_F64: f64 = 6_755_399_441_055_744.0; // 3 * 2^51 = 0x4338_0000_0000_0000
    const MAGIC_BITS: i64 = 0x4338_0000_0000_0000_u64 as i64;
    const LIMIT_2P51: f64 = 2_251_799_813_685_248.0; // 2^51

    let n = words.len();
    let mut i = 0usize;
    let mut first_encodable = None;
    let mut prev = 0i64;
    let e = params.e as usize;

    let sign_mask = _mm256_set1_pd(-0.0);
    let limit_v = _mm256_set1_pd(LIMIT_2P51);
    let magic_pd = _mm256_set1_pd(MAGIC_F64);
    let magic_i64 = _mm256_set1_epi64x(MAGIC_BITS);

    if params.use_div {
        let scale = F10_F64[e];
        let scale_v = _mm256_set1_pd(scale);
        while i + 4 <= n {
            // SAFETY: `i + 4 <= n == words.len() <= encoded.len()`.
            let raw_w = unsafe { _mm256_loadu_si256(words.as_ptr().add(i).cast()) };
            let v = _mm256_castsi256_pd(raw_w);
            let scaled = _mm256_mul_pd(v, scale_v);
            let abs_scaled = _mm256_andnot_pd(sign_mask, scaled);
            let in_range = _mm256_cmp_pd::<_CMP_LT_OQ>(abs_scaled, limit_v);
            if _mm256_movemask_pd(in_range) == 0xF {
                let m = _mm256_add_pd(scaled, magic_pd);
                let rounded = _mm256_sub_pd(m, magic_pd);
                let recon = _mm256_div_pd(rounded, scale_v);
                let eq = _mm256_cmpeq_epi64(_mm256_castpd_si256(recon), raw_w);
                if _mm256_movemask_pd(_mm256_castsi256_pd(eq)) == 0xF {
                    let enc_v = _mm256_sub_epi64(_mm256_castpd_si256(m), magic_i64);
                    // SAFETY: `encoded` has at least `n` initialized elements.
                    unsafe { _mm256_storeu_si256(encoded.as_mut_ptr().add(i).cast(), enc_v) };
                    if first_encodable.is_none() {
                        first_encodable = Some(encoded[i]);
                    }
                    prev = encoded[i + 3];
                    i += 4;
                    continue;
                }
            }
            for (off, &w) in words[i..i + 4].iter().enumerate() {
                let j = i + off;
                let vf = f64::from_bits(w);
                let sc = vf * scale;
                let enc = sc.round_ties_even() as i64;
                let ok = sc.is_finite() && ((enc as f64) / scale).to_bits() == w;
                record_slot_64(
                    j,
                    w,
                    enc,
                    ok,
                    encoded,
                    &mut first_encodable,
                    &mut prev,
                    exception_positions,
                    exception_bits,
                );
            }
            i += 4;
        }
        for (j, &w) in words[i..n].iter().enumerate() {
            let idx = i + j;
            let vf = f64::from_bits(w);
            let sc = vf * scale;
            let enc = sc.round_ties_even() as i64;
            let ok = sc.is_finite() && ((enc as f64) / scale).to_bits() == w;
            record_slot_64(
                idx,
                w,
                enc,
                ok,
                encoded,
                &mut first_encodable,
                &mut prev,
                exception_positions,
                exception_bits,
            );
        }
    } else {
        let f = params.f as usize;
        let scale_e = F10_F64[e];
        let inv_f = IF10_F64[f];
        let reconstruct_scale = F10_F64[f];
        let reconstruct_inv = IF10_F64[e];
        let scale_e_v = _mm256_set1_pd(scale_e);
        let inv_f_v = _mm256_set1_pd(inv_f);
        let recon_scale_v = _mm256_set1_pd(reconstruct_scale);
        let recon_inv_v = _mm256_set1_pd(reconstruct_inv);

        while i + 4 <= n {
            // SAFETY: `i + 4 <= n == words.len() <= encoded.len()`.
            let raw_w = unsafe { _mm256_loadu_si256(words.as_ptr().add(i).cast()) };
            let v = _mm256_castsi256_pd(raw_w);
            let scaled = _mm256_mul_pd(_mm256_mul_pd(v, scale_e_v), inv_f_v);
            let abs_scaled = _mm256_andnot_pd(sign_mask, scaled);
            let in_range = _mm256_cmp_pd::<_CMP_LT_OQ>(abs_scaled, limit_v);
            if _mm256_movemask_pd(in_range) == 0xF {
                let m = _mm256_add_pd(scaled, magic_pd);
                let rounded = _mm256_sub_pd(m, magic_pd);
                let recon = _mm256_mul_pd(_mm256_mul_pd(rounded, recon_scale_v), recon_inv_v);
                let eq = _mm256_cmpeq_epi64(_mm256_castpd_si256(recon), raw_w);
                if _mm256_movemask_pd(_mm256_castsi256_pd(eq)) == 0xF {
                    let enc_v = _mm256_sub_epi64(_mm256_castpd_si256(m), magic_i64);
                    // SAFETY: `encoded` has at least `n` initialized elements.
                    unsafe { _mm256_storeu_si256(encoded.as_mut_ptr().add(i).cast(), enc_v) };
                    if first_encodable.is_none() {
                        first_encodable = Some(encoded[i]);
                    }
                    prev = encoded[i + 3];
                    i += 4;
                    continue;
                }
            }
            for (off, &w) in words[i..i + 4].iter().enumerate() {
                let j = i + off;
                let vf = f64::from_bits(w);
                let sc = (vf * scale_e) * inv_f;
                let enc = sc.round_ties_even() as i64;
                let ok = sc.is_finite()
                    && (((enc as f64) * reconstruct_scale) * reconstruct_inv).to_bits() == w;
                record_slot_64(
                    j,
                    w,
                    enc,
                    ok,
                    encoded,
                    &mut first_encodable,
                    &mut prev,
                    exception_positions,
                    exception_bits,
                );
            }
            i += 4;
        }
        for (j, &w) in words[i..n].iter().enumerate() {
            let idx = i + j;
            let vf = f64::from_bits(w);
            let sc = (vf * scale_e) * inv_f;
            let enc = sc.round_ties_even() as i64;
            let ok = sc.is_finite()
                && (((enc as f64) * reconstruct_scale) * reconstruct_inv).to_bits() == w;
            record_slot_64(
                idx,
                w,
                enc,
                ok,
                encoded,
                &mut first_encodable,
                &mut prev,
                exception_positions,
                exception_bits,
            );
        }
    }

    first_encodable
}

/// 2-lane NEON fast path for `f64` ALP transformation.
///
/// AArch64 NEON provides native 64-bit float<->int conversions via
/// `vcvtnq_s64_f64` (static round-ties-to-even, independent of FPCR). When both
/// scaled magnitudes are strictly below `2^63` (guaranteeing exact `i64`
/// conversion since the largest `f64 < 2^63` is `2^63 - 1024 <= i64::MAX`) and
/// both lanes bitwise round-trip, stores both encoded integers directly. Any
/// 2-lane group with an out-of-range value, `NaN`/`±inf`, `-0.0`, or exception
/// falls back to the scalar loop for bit-for-bit identical exception
/// bookkeeping.
#[cfg(all(
    feature = "bitpacking",
    target_arch = "aarch64",
    target_endian = "little"
))]
fn transform_chunk_f64_neon(
    words: &[u64],
    params: AlpParams,
    encoded: &mut [i64],
    exception_positions: &mut Vec<u16>,
    exception_bits: &mut Vec<u8>,
) -> Option<i64> {
    const LIMIT_2P63: f64 = 9_223_372_036_854_775_808.0; // 2^63

    let n = words.len();
    assert!(
        encoded.len() >= n,
        "encoded buffer too short: {} < {}",
        encoded.len(),
        n
    );
    let mut i = 0usize;
    let mut first_encodable = None;
    let mut prev = 0i64;
    let e = params.e as usize;

    // SAFETY: `aarch64` guarantees baseline NEON support.
    unsafe {
        let limit_v = vdupq_n_f64(LIMIT_2P63);

        if params.use_div {
            let scale = F10_F64[e];
            let scale_v = vdupq_n_f64(scale);
            while i + 2 <= n {
                // SAFETY: `i + 2 <= n == words.len() <= encoded.len()`.
                let raw_w = vld1q_u64(words.as_ptr().add(i));
                let v = vreinterpretq_f64_u64(raw_w);
                let scaled = vmulq_f64(v, scale_v);
                let in_range = vcltq_f64(vabsq_f64(scaled), limit_v);
                if vminvq_u32(vreinterpretq_u32_u64(in_range)) != 0 {
                    let enc_v = vcvtnq_s64_f64(scaled);
                    let enc_f64 = vcvtq_f64_s64(enc_v);
                    let recon = vdivq_f64(enc_f64, scale_v);
                    let eq = vceqq_u64(vreinterpretq_u64_f64(recon), raw_w);
                    if vminvq_u32(vreinterpretq_u32_u64(eq)) != 0 {
                        // SAFETY: `encoded` has at least `n` initialized elements.
                        vst1q_s64(encoded.as_mut_ptr().add(i), enc_v);
                        if first_encodable.is_none() {
                            first_encodable = Some(vgetq_lane_s64::<0>(enc_v));
                        }
                        prev = vgetq_lane_s64::<1>(enc_v);
                        i += 2;
                        continue;
                    }
                }
                for (off, &w) in words[i..i + 2].iter().enumerate() {
                    let j = i + off;
                    let vf = f64::from_bits(w);
                    let sc = vf * scale;
                    let enc = sc.round_ties_even() as i64;
                    let ok = sc.is_finite() && ((enc as f64) / scale).to_bits() == w;
                    record_slot_64(
                        j,
                        w,
                        enc,
                        ok,
                        encoded,
                        &mut first_encodable,
                        &mut prev,
                        exception_positions,
                        exception_bits,
                    );
                }
                i += 2;
            }
            for (j, &w) in words[i..n].iter().enumerate() {
                let idx = i + j;
                let vf = f64::from_bits(w);
                let sc = vf * scale;
                let enc = sc.round_ties_even() as i64;
                let ok = sc.is_finite() && ((enc as f64) / scale).to_bits() == w;
                record_slot_64(
                    idx,
                    w,
                    enc,
                    ok,
                    encoded,
                    &mut first_encodable,
                    &mut prev,
                    exception_positions,
                    exception_bits,
                );
            }
        } else {
            let f = params.f as usize;
            let scale_e = F10_F64[e];
            let inv_f = IF10_F64[f];
            let reconstruct_scale = F10_F64[f];
            let reconstruct_inv = IF10_F64[e];
            let scale_e_v = vdupq_n_f64(scale_e);
            let inv_f_v = vdupq_n_f64(inv_f);
            let recon_scale_v = vdupq_n_f64(reconstruct_scale);
            let recon_inv_v = vdupq_n_f64(reconstruct_inv);

            while i + 2 <= n {
                // SAFETY: `i + 2 <= n == words.len() <= encoded.len()`.
                let raw_w = vld1q_u64(words.as_ptr().add(i));
                let v = vreinterpretq_f64_u64(raw_w);
                let scaled = vmulq_f64(vmulq_f64(v, scale_e_v), inv_f_v);
                let in_range = vcltq_f64(vabsq_f64(scaled), limit_v);
                if vminvq_u32(vreinterpretq_u32_u64(in_range)) != 0 {
                    let enc_v = vcvtnq_s64_f64(scaled);
                    let enc_f64 = vcvtq_f64_s64(enc_v);
                    let recon = vmulq_f64(vmulq_f64(enc_f64, recon_scale_v), recon_inv_v);
                    let eq = vceqq_u64(vreinterpretq_u64_f64(recon), raw_w);
                    if vminvq_u32(vreinterpretq_u32_u64(eq)) != 0 {
                        // SAFETY: `encoded` has at least `n` initialized elements.
                        vst1q_s64(encoded.as_mut_ptr().add(i), enc_v);
                        if first_encodable.is_none() {
                            first_encodable = Some(vgetq_lane_s64::<0>(enc_v));
                        }
                        prev = vgetq_lane_s64::<1>(enc_v);
                        i += 2;
                        continue;
                    }
                }
                for (off, &w) in words[i..i + 2].iter().enumerate() {
                    let j = i + off;
                    let vf = f64::from_bits(w);
                    let sc = (vf * scale_e) * inv_f;
                    let enc = sc.round_ties_even() as i64;
                    let ok = sc.is_finite()
                        && (((enc as f64) * reconstruct_scale) * reconstruct_inv).to_bits() == w;
                    record_slot_64(
                        j,
                        w,
                        enc,
                        ok,
                        encoded,
                        &mut first_encodable,
                        &mut prev,
                        exception_positions,
                        exception_bits,
                    );
                }
                i += 2;
            }
            for (j, &w) in words[i..n].iter().enumerate() {
                let idx = i + j;
                let vf = f64::from_bits(w);
                let sc = (vf * scale_e) * inv_f;
                let enc = sc.round_ties_even() as i64;
                let ok = sc.is_finite()
                    && (((enc as f64) * reconstruct_scale) * reconstruct_inv).to_bits() == w;
                record_slot_64(
                    idx,
                    w,
                    enc,
                    ok,
                    encoded,
                    &mut first_encodable,
                    &mut prev,
                    exception_positions,
                    exception_bits,
                );
            }
        }
    }

    first_encodable
}

#[cfg(feature = "bitpacking")]
fn encode_chunk_f32_into(
    words: &[u32],
    params: AlpParams,
    scratch: &mut EncodeScratch<i32, u32>,
    buf0: &mut Vec<u32>,
    buf1: &mut Vec<u8>,
    buf2: &mut Vec<u8>,
    buf3: &mut Vec<u8>,
) -> Result<Option<[u32; 4]>> {
    let n = words.len();
    scratch.prepare(n);

    #[cfg(target_arch = "x86_64")]
    let first_opt = if CpuFeatures::host().contains(CpuFeatures::AVX2) {
        // SAFETY: `CpuFeatures::host().contains(CpuFeatures::AVX2)` verified AVX2 support.
        unsafe {
            transform_chunk_f32_avx2(
                words,
                params,
                &mut scratch.encoded[..n],
                &mut scratch.exception_positions,
                &mut scratch.exception_bits,
            )
        }
    } else {
        transform_chunk_f32_scalar(
            words,
            params,
            &mut scratch.encoded[..n],
            &mut scratch.exception_positions,
            &mut scratch.exception_bits,
        )
    };
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    let first_opt = transform_chunk_f32_neon(
        words,
        params,
        &mut scratch.encoded[..n],
        &mut scratch.exception_positions,
        &mut scratch.exception_bits,
    );
    #[cfg(not(any(
        target_arch = "x86_64",
        all(target_arch = "aarch64", target_endian = "little")
    )))]
    let first_opt = transform_chunk_f32_scalar(
        words,
        params,
        &mut scratch.encoded[..n],
        &mut scratch.exception_positions,
        &mut scratch.exception_bits,
    );

    let Some(first) = first_opt else {
        return Ok(None);
    };
    if !scratch.exception_positions.is_empty() {
        backfill_exceptions(&mut scratch.encoded[..n], &scratch.exception_positions);
        if scratch.exception_positions.first() == Some(&0) {
            scratch.encoded[0] = first;
        }
    }
    pack_chunk_f32_into(n, params, scratch, buf0, buf1, buf2, buf3)
}

#[cfg(feature = "bitpacking")]
fn encode_chunk_f64_into(
    words: &[u64],
    params: AlpParams,
    scratch: &mut EncodeScratch<i64, u64>,
    buf0: &mut Vec<u64>,
    buf1: &mut Vec<u8>,
    buf2: &mut Vec<u8>,
    buf3: &mut Vec<u8>,
) -> Result<Option<[u32; 4]>> {
    let n = words.len();
    scratch.prepare(n);

    #[cfg(target_arch = "x86_64")]
    let first_opt = if CpuFeatures::host().contains(CpuFeatures::AVX2) {
        // SAFETY: `CpuFeatures::host().contains(CpuFeatures::AVX2)` verified AVX2 support.
        unsafe {
            transform_chunk_f64_avx2(
                words,
                params,
                &mut scratch.encoded[..n],
                &mut scratch.exception_positions,
                &mut scratch.exception_bits,
            )
        }
    } else {
        transform_chunk_f64_scalar(
            words,
            params,
            &mut scratch.encoded[..n],
            &mut scratch.exception_positions,
            &mut scratch.exception_bits,
        )
    };
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    let first_opt = transform_chunk_f64_neon(
        words,
        params,
        &mut scratch.encoded[..n],
        &mut scratch.exception_positions,
        &mut scratch.exception_bits,
    );
    #[cfg(not(any(
        target_arch = "x86_64",
        all(target_arch = "aarch64", target_endian = "little")
    )))]
    let first_opt = transform_chunk_f64_scalar(
        words,
        params,
        &mut scratch.encoded[..n],
        &mut scratch.exception_positions,
        &mut scratch.exception_bits,
    );

    let Some(first) = first_opt else {
        return Ok(None);
    };
    if !scratch.exception_positions.is_empty() {
        backfill_exceptions(&mut scratch.encoded[..n], &scratch.exception_positions);
        if scratch.exception_positions.first() == Some(&0) {
            scratch.encoded[0] = first;
        }
    }
    pack_chunk_f64_into(n, params, scratch, buf0, buf1, buf2, buf3)
}

/// Backfill exception slots with the preceding encodable integer so Delta
/// streams do not see artificial spikes.
#[cfg(feature = "bitpacking")]
fn backfill_exceptions<T: Copy>(encoded: &mut [T], exception_positions: &[u16]) {
    let mut running = encoded[0];
    let mut exc = 0usize;
    for (i, e) in encoded.iter_mut().enumerate() {
        if exception_positions.get(exc) == Some(&(i as u16)) {
            *e = running;
            exc += 1;
        } else {
            running = *e;
        }
    }
    debug_assert_eq!(exc, exception_positions.len());
}

/// Pack the cheaper of the FOR and Delta offset streams directly into the page
/// output buffers. Only the winning stream is bit-packed.
#[cfg(feature = "bitpacking")]
fn pack_chunk_f32_into(
    n: usize,
    params: AlpParams,
    scratch: &mut EncodeScratch<i32, u32>,
    buf0: &mut Vec<u32>,
    buf1: &mut Vec<u8>,
    buf2: &mut Vec<u8>,
    buf3: &mut Vec<u8>,
) -> Result<Option<[u32; 4]>> {
    if n == 0 {
        return Ok(None);
    }
    let encoded = &scratch.encoded[..n];
    let mut min = i32::MAX;
    let mut max = i32::MIN;
    for &v in encoded {
        min = min.min(v);
        max = max.max(v);
    }
    let for_range = (max as i64 - min as i64) as u64;
    let for_bit_width = (64 - for_range.leading_zeros()) as u8;
    if for_bit_width >= 32 {
        return Ok(None);
    }
    let for_width = for_bit_width.max(1);

    let mut delta_min = 0i32;
    let mut delta_bit_width = 0u8;
    let mut delta_usable = false;
    if n > 1 {
        let mut lo = i32::MAX;
        let mut hi = i32::MIN;
        for pair in encoded.windows(2) {
            // Cannot overflow i32 because `max - min < 2^31`.
            let delta = pair[1] - pair[0];
            lo = lo.min(delta);
            hi = hi.max(delta);
        }
        let delta_range = (hi as i64 - lo as i64) as u64;
        let width = (64 - delta_range.leading_zeros()) as u8;
        if width < 32 {
            delta_min = lo;
            delta_bit_width = width.max(1);
            delta_usable = true;
        }
    }

    let for_len = out_of_line_bytes(n, for_width as usize, 32) + 8;
    let delta_len = if delta_usable {
        out_of_line_bytes(n - 1, delta_bit_width as usize, 32) + 12
    } else {
        usize::MAX
    };

    let pos_bytes = scratch.exception_positions.len() * 2;
    let exc_bytes = scratch.exception_bits.len();
    let winning_len = for_len.min(delta_len);
    if winning_len + pos_bytes + exc_bytes > MAX_MINIBLOCK_BYTES as usize {
        return Ok(None);
    }

    let buf0_before = buf0.len();
    let header_bytes = if for_len <= delta_len {
        let min_u32 = min as u32;
        for (&v, dst) in encoded.iter().zip(&mut scratch.offsets[..n]) {
            *dst = (v as u32).wrapping_sub(min_u32);
        }
        bitpack_out_of_line_slice_into::<u32>(&scratch.offsets[..n], for_width as usize, buf0);
        let mut header = [0u8; 8];
        header[0] = if params.use_div { MODE_DIV } else { 0 };
        header[1] = params.e;
        header[2] = params.f;
        header[3] = for_width;
        header[4..8].copy_from_slice(&min.to_le_bytes());
        buf1.extend_from_slice(&header);
        8usize
    } else {
        let first = encoded[0];
        let delta_min_u32 = delta_min as u32;
        for ((&curr, &next), dst) in encoded[..n - 1]
            .iter()
            .zip(&encoded[1..n])
            .zip(&mut scratch.offsets[..n - 1])
        {
            *dst = (next as u32)
                .wrapping_sub(curr as u32)
                .wrapping_sub(delta_min_u32);
        }
        bitpack_out_of_line_slice_into::<u32>(
            &scratch.offsets[..n - 1],
            delta_bit_width as usize,
            buf0,
        );
        let mut header = [0u8; 12];
        header[0] = MODE_DELTA | if params.use_div { MODE_DIV } else { 0 };
        header[1] = params.e;
        header[2] = params.f;
        header[3] = delta_bit_width;
        header[4..8].copy_from_slice(&first.to_le_bytes());
        header[8..12].copy_from_slice(&delta_min.to_le_bytes());
        buf1.extend_from_slice(&header);
        12usize
    };

    let delta_bytes = (buf0.len() - buf0_before) * 4;
    debug_assert_eq!(delta_bytes + header_bytes, winning_len);
    #[cfg(target_endian = "little")]
    buf2.extend_from_slice(bytemuck::cast_slice(&scratch.exception_positions));
    #[cfg(not(target_endian = "little"))]
    for &pos in &scratch.exception_positions {
        buf2.extend_from_slice(&pos.to_le_bytes());
    }
    buf3.extend_from_slice(&scratch.exception_bits);

    Ok(Some([
        delta_bytes as u32,
        header_bytes as u32,
        pos_bytes as u32,
        exc_bytes as u32,
    ]))
}

/// Pack the cheaper of the FOR and Delta offset streams directly into the page
/// output buffers.
#[cfg(feature = "bitpacking")]
fn pack_chunk_f64_into(
    n: usize,
    params: AlpParams,
    scratch: &mut EncodeScratch<i64, u64>,
    buf0: &mut Vec<u64>,
    buf1: &mut Vec<u8>,
    buf2: &mut Vec<u8>,
    buf3: &mut Vec<u8>,
) -> Result<Option<[u32; 4]>> {
    if n == 0 {
        return Ok(None);
    }
    let encoded = &scratch.encoded[..n];
    let mut min = i64::MAX;
    let mut max = i64::MIN;
    for &v in encoded {
        min = min.min(v);
        max = max.max(v);
    }
    let for_bit_width = bits_required_u128((max as i128 - min as i128) as u128);
    if for_bit_width >= 63 {
        return Ok(None);
    }
    let for_width = for_bit_width.max(1);

    let mut delta_min = 0i64;
    let mut delta_bit_width = 0u8;
    let mut delta_usable = false;
    if n > 1 {
        let mut lo = i64::MAX;
        let mut hi = i64::MIN;
        for pair in encoded.windows(2) {
            // Cannot overflow i64 because `max - min < 2^62`.
            let delta = pair[1] - pair[0];
            lo = lo.min(delta);
            hi = hi.max(delta);
        }
        let delta_range = (hi as u64).wrapping_sub(lo as u64);
        let width = (64 - delta_range.leading_zeros()) as u8;
        if width < 64 {
            delta_min = lo;
            delta_bit_width = width.max(1);
            delta_usable = true;
        }
    }

    let for_len = out_of_line_bytes(n, for_width as usize, 64) + 12;
    let delta_len = if delta_usable {
        out_of_line_bytes(n - 1, delta_bit_width as usize, 64) + 20
    } else {
        usize::MAX
    };

    let pos_bytes = scratch.exception_positions.len() * 2;
    let exc_bytes = scratch.exception_bits.len();
    let winning_len = for_len.min(delta_len);
    if winning_len + pos_bytes + exc_bytes > MAX_MINIBLOCK_BYTES as usize {
        return Ok(None);
    }

    let buf0_before = buf0.len();
    let header_bytes = if for_len <= delta_len {
        let min_u64 = min as u64;
        for (&v, dst) in encoded.iter().zip(&mut scratch.offsets[..n]) {
            *dst = (v as u64).wrapping_sub(min_u64);
        }
        bitpack_out_of_line_slice_into::<u64>(&scratch.offsets[..n], for_width as usize, buf0);
        let mut header = [0u8; 12];
        header[0] = if params.use_div { MODE_DIV } else { 0 };
        header[1] = params.e;
        header[2] = params.f;
        header[3] = for_width;
        header[4..12].copy_from_slice(&min.to_le_bytes());
        buf1.extend_from_slice(&header);
        12usize
    } else {
        let first = encoded[0];
        let delta_min_u64 = delta_min as u64;
        for ((&curr, &next), dst) in encoded[..n - 1]
            .iter()
            .zip(&encoded[1..n])
            .zip(&mut scratch.offsets[..n - 1])
        {
            *dst = (next as u64)
                .wrapping_sub(curr as u64)
                .wrapping_sub(delta_min_u64);
        }
        bitpack_out_of_line_slice_into::<u64>(
            &scratch.offsets[..n - 1],
            delta_bit_width as usize,
            buf0,
        );
        let mut header = [0u8; 20];
        header[0] = MODE_DELTA | if params.use_div { MODE_DIV } else { 0 };
        header[1] = params.e;
        header[2] = params.f;
        header[3] = delta_bit_width;
        header[4..12].copy_from_slice(&first.to_le_bytes());
        header[12..20].copy_from_slice(&delta_min.to_le_bytes());
        buf1.extend_from_slice(&header);
        20usize
    };

    let delta_bytes = (buf0.len() - buf0_before) * 8;
    debug_assert_eq!(delta_bytes + header_bytes, winning_len);
    #[cfg(target_endian = "little")]
    buf2.extend_from_slice(bytemuck::cast_slice(&scratch.exception_positions));
    #[cfg(not(target_endian = "little"))]
    for &pos in &scratch.exception_positions {
        buf2.extend_from_slice(&pos.to_le_bytes());
    }
    buf3.extend_from_slice(&scratch.exception_bits);

    Ok(Some([
        delta_bytes as u32,
        header_bytes as u32,
        pos_bytes as u32,
        exc_bytes as u32,
    ]))
}

/// ALP-RD page fallback for `f64` pages where the scalar transform does not
/// pay off (typically random-looking mantissas).
///
/// Each chunk splits every value into a high dictionary part (`bits >> d`)
/// and a low random part (`bits & mask`). The dictionary is stored verbatim
/// and the per-value indices plus right parts are bit-packed. The split is
/// lossless by construction and each chunk picks the `d` with the smallest
/// packed size, always staying below the raw size and chunk budget.
#[cfg(feature = "bitpacking")]
fn encode_page_f64_rd(
    words: &[u64],
    chunking: AlpChunking,
) -> Result<Option<(MiniBlockCompressed, CompressiveEncoding)>> {
    let max_chunk = chunking.items_per_chunk;
    let num_chunks = words.len().div_ceil(max_chunk);
    let mut buf0: Vec<u64> = Vec::with_capacity(words.len() / 2);
    let mut buf1: Vec<u8> = Vec::with_capacity(num_chunks * 8);
    let mut buf2: Vec<u8> = Vec::with_capacity(num_chunks * 128);
    let mut buf3: Vec<u64> = Vec::with_capacity(words.len() / 8);
    let mut chunks = Vec::with_capacity(num_chunks);
    let mut compressed_size = 0usize;
    let mut scratch = vec![0u64; max_chunk];

    for chunk in words.chunks(max_chunk) {
        let Some(sizes) = encode_chunk_f64_rd(
            chunk,
            &mut scratch,
            &mut buf0,
            &mut buf1,
            &mut buf2,
            &mut buf3,
        ) else {
            return Ok(None);
        };
        compressed_size +=
            sizes[0] as usize + sizes[1] as usize + sizes[2] as usize + sizes[3] as usize;

        chunks.push(chunking.chunk(chunk.len(), sizes));
    }

    if compressed_size >= std::mem::size_of_val(words) {
        return Ok(None);
    }
    Ok(Some((
        MiniBlockCompressed {
            data: vec![
                LanceBuffer::reinterpret_vec(buf0),
                LanceBuffer::from(buf1),
                LanceBuffer::from(buf2),
                LanceBuffer::reinterpret_vec(buf3),
            ],
            chunks,
            num_values: (words.len() / chunking.items_per_row) as u64,
        },
        EncodingUtils::alp(64),
    )))
}

/// Encode one chunk with the best ALP-RD split directly into the page buffers,
/// or `None` when no split beats the raw representation within the chunk budget.
#[cfg(feature = "bitpacking")]
fn encode_chunk_f64_rd(
    words: &[u64],
    scratch: &mut Vec<u64>,
    buf0: &mut Vec<u64>,
    buf1: &mut Vec<u8>,
    buf2: &mut Vec<u8>,
    buf3: &mut Vec<u64>,
) -> Option<[u32; 4]> {
    let n = words.len();
    let raw_bytes = n * 8;
    if n == 0 {
        return None;
    }

    // Sort `words` once: for unsigned u64, `a <= b => (a >> d) <= (b >> d)` for every
    // shift `d`, so each `RD_SWEEP` width can count distinct prefixes in a linear pass
    // with zero heap allocations instead of sorting and deduplicating 17 times.
    let mut stack_sorted = [0u64; 1024];
    let mut heap_sorted: Vec<u64>;
    let sorted: &mut [u64] = if n <= stack_sorted.len() {
        stack_sorted[..n].copy_from_slice(words);
        &mut stack_sorted[..n]
    } else {
        heap_sorted = words.to_vec();
        heap_sorted.as_mut_slice()
    };
    sorted.sort_unstable();

    let mut best: Option<(u8, u8, usize)> = None; // (d, index_bits, dict_len)
    let mut best_cost = usize::MAX;
    for &d in &RD_SWEEP {
        let mut dict_len = 1usize;
        let mut prev = sorted[0] >> d;
        for &w in &sorted[1..] {
            let cur = w >> d;
            dict_len += usize::from(cur != prev);
            prev = cur;
        }
        let index_bits = bits_required_u128(dict_len as u128 - 1);
        let right_bytes = out_of_line_bytes(n, d as usize, 64);
        let index_bytes = if index_bits == 0 {
            0
        } else {
            out_of_line_bytes(n, index_bits as usize, 64)
        };
        let cost = right_bytes + index_bytes + dict_len * 8 + 8;
        if cost < raw_bytes && cost <= MAX_MINIBLOCK_BYTES as usize && cost < best_cost {
            best_cost = cost;
            best = Some((d, index_bits, dict_len));
        }
    }

    let (d, index_bits, dict_len) = best?;
    if d >= 64 || index_bits >= 64 {
        return None;
    }
    let mask = (1u64 << d) - 1;
    let high_mask = !mask;

    // Build the sorted dictionary (`(w >> d) << d == w & high_mask`) in one pass over `sorted`.
    let mut stack_dict = [0u64; 1024];
    let mut heap_dict: Vec<u64>;
    let dict: &[u64] = if dict_len <= stack_dict.len() {
        let mut count = 1usize;
        let mut prev_high = sorted[0] & high_mask;
        stack_dict[0] = prev_high;
        for &w in &sorted[1..] {
            let cur_high = w & high_mask;
            if cur_high != prev_high {
                stack_dict[count] = cur_high;
                count += 1;
                prev_high = cur_high;
            }
        }
        debug_assert_eq!(count, dict_len);
        &stack_dict[..dict_len]
    } else {
        heap_dict = Vec::with_capacity(dict_len);
        let mut prev_high = sorted[0] & high_mask;
        heap_dict.push(prev_high);
        for &w in &sorted[1..] {
            let cur_high = w & high_mask;
            if cur_high != prev_high {
                heap_dict.push(cur_high);
                prev_high = cur_high;
            }
        }
        debug_assert_eq!(heap_dict.len(), dict_len);
        heap_dict.as_slice()
    };

    if scratch.len() < n {
        scratch.resize(n, 0);
    }
    for (&w, dst) in words.iter().zip(&mut scratch[..n]) {
        *dst = w & mask;
    }
    let buf0_before = buf0.len();
    bitpack_out_of_line_slice_into::<u64>(&scratch[..n], d as usize, buf0);
    let right_len = (buf0.len() - buf0_before) * 8;

    let buf3_before = buf3.len();
    if index_bits > 0 {
        if dict_len <= 1024 {
            // Open-addressed stack hash table (load factor <= 0.5 since `dict_len <= 1024`
            // for 8 KiB chunks), avoiding `HashMap` heap allocation and SipHash per value.
            const EMPTY: u16 = u16::MAX;
            const HASH_MUL: u64 = 0x9E37_79B9_7F4A_7C15;
            let mut slots = [EMPTY; 2048];
            for (i, &high) in dict.iter().enumerate() {
                let mut slot = (((high >> d).wrapping_mul(HASH_MUL)) >> 53) as usize;
                while slots[slot] != EMPTY {
                    slot = (slot + 1) & 2047;
                }
                slots[slot] = i as u16;
            }
            for (&w, dst) in words.iter().zip(&mut scratch[..n]) {
                let high = w & high_mask;
                let mut slot = (((w >> d).wrapping_mul(HASH_MUL)) >> 53) as usize;
                *dst = loop {
                    let candidate = slots[slot] as usize;
                    if dict[candidate] == high {
                        break candidate as u64;
                    }
                    slot = (slot + 1) & 2047;
                };
            }
        } else {
            for (&w, dst) in words.iter().zip(&mut scratch[..n]) {
                *dst = dict.binary_search(&(w & high_mask)).unwrap() as u64;
            }
        }
        bitpack_out_of_line_slice_into::<u64>(&scratch[..n], index_bits as usize, buf3);
    }
    let index_len = (buf3.len() - buf3_before) * 8;

    #[cfg(target_endian = "little")]
    buf2.extend_from_slice(bytemuck::cast_slice::<u64, u8>(dict));
    #[cfg(not(target_endian = "little"))]
    for &high in dict {
        buf2.extend_from_slice(&high.to_le_bytes());
    }
    let dict_bytes_len = dict.len() * 8;

    let mut header = [0u8; 8];
    header[0] = MODE_RD;
    header[1] = d;
    header[2] = index_bits;
    header[3] = 0;
    header[4..8].copy_from_slice(&(dict.len() as u32).to_le_bytes());
    buf1.extend_from_slice(&header);

    debug_assert_eq!(right_len + 8 + dict_bytes_len + index_len, best_cost);
    Some([right_len as u32, 8, dict_bytes_len as u32, index_len as u32])
}

/// Number of payload bytes `bitpack_out_of_line_slice_into` produces for `num_items`
/// values at `bit_width`. Mirrors its tail padding decisions exactly.
#[cfg(feature = "bitpacking")]
fn out_of_line_bytes(num_items: usize, bit_width: usize, bits_per_value: usize) -> usize {
    const ELEMS_PER_CHUNK: usize = 1024;
    let words_per_chunk = (ELEMS_PER_CHUNK * bit_width).div_ceil(bits_per_value);
    let num_chunks = num_items.div_ceil(ELEMS_PER_CHUNK);
    let last_chunk_is_runt = !num_items.is_multiple_of(ELEMS_PER_CHUNK);
    let mut words = (num_chunks - usize::from(last_chunk_is_runt)) * words_per_chunk;
    if last_chunk_is_runt {
        let remaining = num_items - (num_chunks - 1) * ELEMS_PER_CHUNK;
        let padding_cost = bit_width * (ELEMS_PER_CHUNK - remaining);
        let tail_pack_savings = bits_per_value.saturating_sub(bit_width) * remaining;
        if padding_cost < tail_pack_savings {
            words += words_per_chunk;
        } else {
            words += remaining;
        }
    }
    words * bits_per_value / 8
}

/// Decodes values encoded by [`AlpMiniBlockEncoder`].
#[derive(Debug)]
pub struct AlpMiniBlockDecompressor {
    bits_per_value: u64,
}

impl AlpMiniBlockDecompressor {
    pub fn from_description(desc: &metadata::Alp) -> Result<Self> {
        let bits_per_value = desc.bits_per_value as u64;
        if bits_per_value != 32 && bits_per_value != 64 {
            return Err(Error::invalid_input("ALP bits_per_value must be 32 or 64"));
        }
        Ok(Self { bits_per_value })
    }
}

/// Header parsed from buffer 1. The two base values are interpreted by mode.
struct ChunkHeader {
    mode: u8,
    e: u8,
    f: u8,
    bit_width: u8,
    base: i64,
    delta_base: i64,
}

fn parse_header(header: &[u8], bits_per_value: u64) -> Result<ChunkHeader> {
    let value_bytes = (bits_per_value / 8) as usize;
    let (fixed_parts, var_parts) = match bits_per_value {
        32 => (4usize, 8usize),
        64 => (8usize, 12usize),
        _ => unreachable!(),
    };
    if header.len() < 4 {
        return Err(Error::invalid_input("ALP header is too short"));
    }
    let mode = header[0];
    let delta = mode & MODE_DELTA != 0;
    let expected = if delta {
        fixed_parts + var_parts
    } else {
        var_parts
    };
    if header.len() != expected {
        return Err(Error::invalid_input(format!(
            "ALP header buffer size {} does not match expected {expected}",
            header.len()
        )));
    }

    let e = header[1];
    let f = header[2];
    let bit_width = header[3];
    let max_exp = match bits_per_value {
        32 => MAX_EXP_F32,
        64 => MAX_EXP_F64,
        _ => unreachable!(),
    };
    if e as usize > max_exp as usize || f as usize > max_exp as usize {
        return Err(Error::invalid_input("ALP exponents out of range"));
    }
    if mode & MODE_DIV == 0 && f >= e {
        return Err(Error::invalid_input(
            "ALP multiply mode requires exponent_f < exponent_e",
        ));
    }
    let max_bit_width = if bits_per_value == 32 { 31 } else { 63 };
    if bit_width as usize > max_bit_width {
        return Err(Error::invalid_input("ALP bit width out of range"));
    }

    let mut offset = 4usize;
    let read_base = |offset: &mut usize| -> i64 {
        let mut bytes = [0u8; 8];
        bytes[..value_bytes].copy_from_slice(&header[*offset..*offset + value_bytes]);
        *offset += value_bytes;
        if value_bytes == 4 {
            i32::from_le_bytes(bytes[..4].try_into().unwrap()) as i64
        } else {
            i64::from_le_bytes(bytes)
        }
    };
    let base = read_base(&mut offset);
    let delta_base = if delta { read_base(&mut offset) } else { 0 };

    Ok(ChunkHeader {
        mode,
        e,
        f,
        bit_width,
        base,
        delta_base,
    })
}

#[cfg(feature = "bitpacking")]
fn validate_packed_buffer(
    name: &str,
    buffer: &LanceBuffer,
    num_values: u64,
    word_bits: u64,
    bit_width: u8,
) -> Result<()> {
    let [raw_tail_bytes, padded_tail_bytes] =
        out_of_line_payload_byte_lengths(num_values, word_bits, bit_width as u64)?;
    if buffer.len() as u64 != raw_tail_bytes && buffer.len() as u64 != padded_tail_bytes {
        return Err(Error::corrupt_file_named(
            name,
            format!(
                "packed payload has {} bytes, expected {raw_tail_bytes} bytes (raw tail) or \
                 {padded_tail_bytes} bytes (padded tail) for {num_values} values at \
                 {bit_width} bits per value in {word_bits}-bit words",
                buffer.len()
            ),
        ));
    }
    Ok(())
}

#[cfg(feature = "bitpacking")]
const FASTLANES_BLOCK_LEN: usize = ELEMS_PER_CHUNK as usize;

#[cfg(feature = "bitpacking")]
#[repr(align(64))]
struct AlignedBlock<T>([MaybeUninit<T>; FASTLANES_BLOCK_LEN]);

#[cfg(feature = "bitpacking")]
impl<T> AlignedBlock<T> {
    #[inline]
    fn uninit() -> Self {
        Self([const { MaybeUninit::uninit() }; FASTLANES_BLOCK_LEN])
    }
}

#[cfg(feature = "bitpacking")]
trait OutOfLineWord: BitPackingUninit + Pod + Default {
    const WORD_BITS: usize;
    const WORD_BYTES: usize;
    const LANES: usize = FASTLANES_BLOCK_LEN / Self::WORD_BITS;

    fn read_le(bytes: &[u8]) -> Self;
    fn wrapping_add(self, rhs: Self) -> Self;
    fn unpack_single_unaligned(width: usize, block_bytes: &[u8], index: usize) -> Self;
}

#[cfg(feature = "bitpacking")]
trait AlpWord: OutOfLineWord {
    const BITS_PER_VALUE: u64 = Self::WORD_BITS as u64;

    fn add_offset(base: i64, offset: Self) -> i64;
    fn delta_at(base: i64, delta_base: i64, steps: usize, offset_sum: Self) -> i64;
    fn restore_single(enc: i64, div: bool, e: usize, f: usize, out: &mut [u8]);
    fn fill_constant(enc: i64, div: bool, e: usize, f: usize, out: &mut [u8]);
    fn fill_linear_delta(
        start: i64,
        delta_base: i64,
        div: bool,
        e: usize,
        f: usize,
        out: &mut [u8],
    ) -> i64;
    fn restore_chunk(offsets: &[Self], base: i64, div: bool, e: usize, f: usize, out: &mut [u8]);
    fn restore_delta_chunk(
        offsets: &[Self],
        base: i64,
        delta_base: i64,
        div: bool,
        e: usize,
        f: usize,
        out: &mut [u8],
    );
}

#[cfg(feature = "bitpacking")]
impl OutOfLineWord for u32 {
    const WORD_BITS: usize = 32;
    const WORD_BYTES: usize = 4;

    #[inline]
    fn read_le(bytes: &[u8]) -> Self {
        Self::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
    }

    #[inline]
    fn wrapping_add(self, rhs: Self) -> Self {
        Self::wrapping_add(self, rhs)
    }

    #[inline]
    fn unpack_single_unaligned(width: usize, block_bytes: &[u8], index: usize) -> Self {
        debug_assert!(index < FASTLANES_BLOCK_LEN);
        debug_assert!(width < Self::WORD_BITS);
        if width == 0 {
            return 0;
        }
        let lane = index & (Self::LANES - 1);
        let fl_o = (index & 127 & !(Self::LANES - 1)) >> 4;
        let o = FL_ORDER[fl_o];
        let row = (o << 3) | (index >> 7);
        let mask: Self = (1u32 << width) - 1;
        let bit_pos = row * width;
        let curr_word = bit_pos / Self::WORD_BITS;
        let shift = bit_pos % Self::WORD_BITS;
        let off0 = (Self::LANES * curr_word + lane) * Self::WORD_BYTES;
        let src0 = Self::read_le(&block_bytes[off0..off0 + Self::WORD_BYTES]);
        if shift + width <= Self::WORD_BITS {
            (src0 >> shift) & mask
        } else {
            let off1 = (Self::LANES * (curr_word + 1) + lane) * Self::WORD_BYTES;
            let src1 = Self::read_le(&block_bytes[off1..off1 + Self::WORD_BYTES]);
            ((src0 >> shift) | (src1 << (Self::WORD_BITS - shift))) & mask
        }
    }
}

#[cfg(feature = "bitpacking")]
impl OutOfLineWord for u64 {
    const WORD_BITS: usize = 64;
    const WORD_BYTES: usize = 8;

    #[inline]
    fn read_le(bytes: &[u8]) -> Self {
        Self::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ])
    }

    #[inline]
    fn wrapping_add(self, rhs: Self) -> Self {
        Self::wrapping_add(self, rhs)
    }

    #[inline]
    fn unpack_single_unaligned(width: usize, block_bytes: &[u8], index: usize) -> Self {
        debug_assert!(index < FASTLANES_BLOCK_LEN);
        debug_assert!(width < Self::WORD_BITS);
        if width == 0 {
            return 0;
        }
        let lane = index & (Self::LANES - 1);
        let fl_o = (index & 127 & !(Self::LANES - 1)) >> 4;
        let o = FL_ORDER[fl_o];
        let row = (o << 3) | (index >> 7);
        let mask: Self = (1u64 << width) - 1;
        let bit_pos = row * width;
        let curr_word = bit_pos / Self::WORD_BITS;
        let shift = bit_pos % Self::WORD_BITS;
        let off0 = (Self::LANES * curr_word + lane) * Self::WORD_BYTES;
        let src0 = Self::read_le(&block_bytes[off0..off0 + Self::WORD_BYTES]);
        if shift + width <= Self::WORD_BITS {
            (src0 >> shift) & mask
        } else {
            let off1 = (Self::LANES * (curr_word + 1) + lane) * Self::WORD_BYTES;
            let src1 = Self::read_le(&block_bytes[off1..off1 + Self::WORD_BYTES]);
            ((src0 >> shift) | (src1 << (Self::WORD_BITS - shift))) & mask
        }
    }
}

#[cfg(feature = "bitpacking")]
#[inline]
fn restore_value32_bytes(enc: i32, div: bool, e: usize, f: usize) -> [u8; 4] {
    let value = if div {
        (enc as f32) / F10_F32[e]
    } else {
        (enc as f32) * F10_F32[f] * IF10_F32[e]
    };
    value.to_bits().to_le_bytes()
}

#[cfg(feature = "bitpacking")]
#[inline]
fn restore_value64_bytes(enc: i64, div: bool, e: usize, f: usize) -> [u8; 8] {
    let value = if div {
        (enc as f64) / F10_F64[e]
    } else {
        (enc as f64) * F10_F64[f] * IF10_F64[e]
    };
    value.to_bits().to_le_bytes()
}

#[cfg(feature = "bitpacking")]
impl AlpWord for u32 {
    #[inline]
    fn add_offset(base: i64, offset: Self) -> i64 {
        (base as i32).wrapping_add(offset as i32) as i64
    }

    #[inline]
    fn delta_at(base: i64, delta_base: i64, steps: usize, offset_sum: Self) -> i64 {
        (base as i32)
            .wrapping_add((delta_base as i32).wrapping_mul(steps as i32))
            .wrapping_add(offset_sum as i32) as i64
    }

    #[inline]
    fn restore_single(enc: i64, div: bool, e: usize, f: usize, out: &mut [u8]) {
        out.copy_from_slice(&restore_value32_bytes(enc as i32, div, e, f));
    }

    #[inline]
    fn fill_constant(enc: i64, div: bool, e: usize, f: usize, out: &mut [u8]) {
        let pattern = restore_value32_bytes(enc as i32, div, e, f);
        debug_assert_eq!(out.len() % 4, 0);
        for slot in out.as_chunks_mut::<4>().0 {
            *slot = pattern;
        }
    }

    #[inline]
    fn fill_linear_delta(
        start: i64,
        delta_base: i64,
        div: bool,
        e: usize,
        f: usize,
        out: &mut [u8],
    ) -> i64 {
        debug_assert_eq!(out.len() % 4, 0);
        let step = delta_base as i32;
        let mut cursor = start as i32;
        for slot in out.as_chunks_mut::<4>().0 {
            *slot = restore_value32_bytes(cursor, div, e, f);
            cursor = cursor.wrapping_add(step);
        }
        cursor as i64
    }

    #[inline]
    fn restore_chunk(offsets: &[Self], base: i64, div: bool, e: usize, f: usize, out: &mut [u8]) {
        restore::restore_chunk32(offsets, base, div, e, f, out);
    }

    #[inline]
    fn restore_delta_chunk(
        offsets: &[Self],
        base: i64,
        delta_base: i64,
        div: bool,
        e: usize,
        f: usize,
        out: &mut [u8],
    ) {
        restore::restore_delta_chunk32(offsets, base, delta_base, div, e, f, out);
    }
}

#[cfg(feature = "bitpacking")]
impl AlpWord for u64 {
    #[inline]
    fn add_offset(base: i64, offset: Self) -> i64 {
        base.wrapping_add(offset as i64)
    }

    #[inline]
    fn delta_at(base: i64, delta_base: i64, steps: usize, offset_sum: Self) -> i64 {
        base.wrapping_add(delta_base.wrapping_mul(steps as i64))
            .wrapping_add(offset_sum as i64)
    }

    #[inline]
    fn restore_single(enc: i64, div: bool, e: usize, f: usize, out: &mut [u8]) {
        out.copy_from_slice(&restore_value64_bytes(enc, div, e, f));
    }

    #[inline]
    fn fill_constant(enc: i64, div: bool, e: usize, f: usize, out: &mut [u8]) {
        let pattern = restore_value64_bytes(enc, div, e, f);
        debug_assert_eq!(out.len() % 8, 0);
        for slot in out.as_chunks_mut::<8>().0 {
            *slot = pattern;
        }
    }

    #[inline]
    fn fill_linear_delta(
        start: i64,
        delta_base: i64,
        div: bool,
        e: usize,
        f: usize,
        out: &mut [u8],
    ) -> i64 {
        debug_assert_eq!(out.len() % 8, 0);
        let mut cursor = start;
        for slot in out.as_chunks_mut::<8>().0 {
            *slot = restore_value64_bytes(cursor, div, e, f);
            cursor = cursor.wrapping_add(delta_base);
        }
        cursor
    }

    #[inline]
    fn restore_chunk(offsets: &[Self], base: i64, div: bool, e: usize, f: usize, out: &mut [u8]) {
        restore::restore_chunk64(offsets, base, div, e, f, out);
    }

    #[inline]
    fn restore_delta_chunk(
        offsets: &[Self],
        base: i64,
        delta_base: i64,
        div: bool,
        e: usize,
        f: usize,
        out: &mut [u8],
    ) {
        restore::restore_delta_chunk64(offsets, base, delta_base, div, e, f, out);
    }
}

/// Validated view over an out-of-line FastLanes bitpacked stream of `u32` or `u64` words.
///
/// Supports O(1) single-value extraction, per-block SIMD unpacking, and partial-range
/// slicing without unpacking unselected 1,024-value FastLanes blocks or heap allocation.
#[cfg(feature = "bitpacking")]
struct OutOfLineStream<'a, T: OutOfLineWord> {
    bytes: &'a [u8],
    words_aligned: Option<&'a [T]>,
    total_items: usize,
    bit_width: usize,
    words_per_block: usize,
    bytes_per_block: usize,
    num_whole_blocks: usize,
    tail_is_raw: bool,
}

#[cfg(feature = "bitpacking")]
impl<'a, T: OutOfLineWord> OutOfLineStream<'a, T> {
    fn try_new(name: &str, bytes: &'a [u8], total_items: u64, bit_width: u8) -> Result<Self> {
        let [raw_tail_bytes, padded_tail_bytes] =
            out_of_line_payload_byte_lengths(total_items, T::WORD_BITS as u64, bit_width as u64)?;
        if bytes.len() as u64 != raw_tail_bytes && bytes.len() as u64 != padded_tail_bytes {
            return Err(Error::corrupt_file_named(
                name,
                format!(
                    "packed payload has {} bytes, expected {raw_tail_bytes} bytes (raw tail) or \
                     {padded_tail_bytes} bytes (padded tail) for {total_items} values at \
                     {bit_width} bits per value in {}-bit words",
                    bytes.len(),
                    T::WORD_BITS
                ),
            ));
        }
        let total_items = usize::try_from(total_items)
            .map_err(|_| Error::invalid_input("ALP chunk too large for usize"))?;
        let bit_width = bit_width as usize;
        let words_per_block = (FASTLANES_BLOCK_LEN * bit_width) / T::WORD_BITS;
        let bytes_per_block = words_per_block * T::WORD_BYTES;
        let num_whole_blocks = total_items / FASTLANES_BLOCK_LEN;
        let tail_items = total_items % FASTLANES_BLOCK_LEN;
        let full_block_bytes = num_whole_blocks * bytes_per_block;
        // At equal lengths the writer stores the tail raw, so check raw length first.
        let tail_is_raw =
            tail_items > 0 && bytes.len() == full_block_bytes + tail_items * T::WORD_BYTES;
        let words_aligned = bytemuck::try_cast_slice::<u8, T>(bytes).ok();

        Ok(Self {
            bytes,
            words_aligned,
            total_items,
            bit_width,
            words_per_block,
            bytes_per_block,
            num_whole_blocks,
            tail_is_raw,
        })
    }

    #[inline]
    fn is_raw_tail_block(&self, block_idx: usize) -> bool {
        self.tail_is_raw && block_idx == self.num_whole_blocks
    }

    #[inline]
    fn raw_tail_word(&self, in_block: usize) -> T {
        if let Some(words) = self.words_aligned {
            words[self.num_whole_blocks * self.words_per_block + in_block]
        } else {
            let off = self.num_whole_blocks * self.bytes_per_block + in_block * T::WORD_BYTES;
            T::read_le(&self.bytes[off..off + T::WORD_BYTES])
        }
    }

    #[inline]
    fn unpack_single(&self, index: usize) -> T {
        debug_assert!(index < self.total_items);
        let block_idx = index / FASTLANES_BLOCK_LEN;
        let in_block = index % FASTLANES_BLOCK_LEN;
        if self.is_raw_tail_block(block_idx) {
            return self.raw_tail_word(in_block);
        }
        if self.bit_width == 0 {
            return T::default();
        }
        if let Some(words) = self.words_aligned {
            let start = block_idx * self.words_per_block;
            // SAFETY: `try_new` verified exact payload byte length for `total_items`,
            // `bit_width < T::WORD_BITS`, and `in_block < FASTLANES_BLOCK_LEN` (1024).
            unsafe {
                T::unchecked_unpack_single(
                    self.bit_width,
                    &words[start..start + self.words_per_block],
                    in_block,
                )
            }
        } else {
            let start = block_idx * self.bytes_per_block;
            T::unpack_single_unaligned(
                self.bit_width,
                &self.bytes[start..start + self.bytes_per_block],
                in_block,
            )
        }
    }

    #[cold]
    #[inline(never)]
    fn unpack_packed_block_uninit_unaligned(&self, block_idx: usize, dst: &mut [MaybeUninit<T>]) {
        let mut aligned = [T::default(); FASTLANES_BLOCK_LEN];
        let byte_start = block_idx * self.bytes_per_block;
        for (i, slot) in aligned[..self.words_per_block].iter_mut().enumerate() {
            let off = byte_start + i * T::WORD_BYTES;
            *slot = T::read_le(&self.bytes[off..off + T::WORD_BYTES]);
        }
        // SAFETY: `aligned[..self.words_per_block]` holds exact packed input for `bit_width`,
        // `bit_width < T::WORD_BITS`, and `dst` has length 1024.
        unsafe {
            T::unchecked_unpack_uninit(self.bit_width, &aligned[..self.words_per_block], dst);
        }
    }

    #[inline(never)]
    fn unpack_packed_block_uninit(&self, block_idx: usize, dst: &mut [MaybeUninit<T>]) {
        debug_assert_eq!(dst.len(), FASTLANES_BLOCK_LEN);
        debug_assert!(self.bit_width > 0);
        if let Some(words) = self.words_aligned {
            let start = block_idx * self.words_per_block;
            // SAFETY: `try_new` verified exact payload byte length for `total_items`,
            // `bit_width < T::WORD_BITS`, and `dst` has length 1024.
            unsafe {
                T::unchecked_unpack_uninit(
                    self.bit_width,
                    &words[start..start + self.words_per_block],
                    dst,
                );
            }
        } else {
            self.unpack_packed_block_uninit_unaligned(block_idx, dst);
        }
    }

    /// Returns a slice covering `local_start..local_end` within `block_idx`, initializing
    /// only the portion of `scratch` needed (or borrowing aligned raw tail words directly).
    #[inline]
    fn block_slice<'b>(
        &'b self,
        block_idx: usize,
        local_start: usize,
        local_end: usize,
        scratch: &'b mut [MaybeUninit<T>; FASTLANES_BLOCK_LEN],
    ) -> &'b [T] {
        debug_assert!(local_start <= local_end && local_end <= FASTLANES_BLOCK_LEN);
        let local_len = local_end - local_start;
        if local_len == 0 {
            return &[];
        }
        if self.is_raw_tail_block(block_idx) {
            if let Some(words) = self.words_aligned {
                let raw_base = self.num_whole_blocks * self.words_per_block;
                return &words[raw_base + local_start..raw_base + local_end];
            }
            for (dst, j) in scratch[..local_len].iter_mut().zip(local_start..local_end) {
                dst.write(self.raw_tail_word(j));
            }
            // SAFETY: The loop above initialized `scratch[..local_len]`, and `MaybeUninit<T>`
            // has the same layout as `T`.
            return unsafe { std::slice::from_raw_parts(scratch.as_ptr().cast::<T>(), local_len) };
        }
        debug_assert!(self.bit_width > 0);
        if local_len as u64 <= InlineBitpacking::SPARSE_UNPACK_THRESHOLD {
            let block_base = block_idx * FASTLANES_BLOCK_LEN;
            for (dst, j) in scratch[..local_len].iter_mut().zip(local_start..local_end) {
                dst.write(self.unpack_single(block_base + j));
            }
            // SAFETY: The loop above initialized `scratch[..local_len]`, and `MaybeUninit<T>`
            // has the same layout as `T`.
            unsafe { std::slice::from_raw_parts(scratch.as_ptr().cast::<T>(), local_len) }
        } else {
            self.unpack_packed_block_uninit(block_idx, scratch);
            // SAFETY: `unpack_packed_block_uninit` initialized all 1024 elements of `scratch`,
            // `local_start <= local_end <= 1024`, and `MaybeUninit<T>` has the same layout as `T`.
            unsafe {
                std::slice::from_raw_parts(scratch.as_ptr().add(local_start).cast::<T>(), local_len)
            }
        }
    }

    /// Wrapping sum of the first `count` items (`0..count`) in the stream.
    fn sum_prefix(&self, count: usize) -> T {
        debug_assert!(count <= self.total_items);
        if count == 0 {
            return T::default();
        }
        // Whole zero-width blocks contribute 0; skip them in O(1) so huge zero-width
        // counts never spin.
        if self.bit_width == 0 {
            let mut sum = T::default();
            if self.tail_is_raw {
                let tail_start = self.num_whole_blocks * FASTLANES_BLOCK_LEN;
                if count > tail_start {
                    let take = count - tail_start;
                    if let Some(words) = self.words_aligned {
                        let raw_base = self.num_whole_blocks * self.words_per_block;
                        for &w in &words[raw_base..raw_base + take] {
                            sum = sum.wrapping_add(w);
                        }
                    } else {
                        for j in 0..take {
                            sum = sum.wrapping_add(self.raw_tail_word(j));
                        }
                    }
                }
            }
            return sum;
        }
        // Keep the small-prefix path off the 4-8 KiB scratch stack frame.
        if count as u64 <= InlineBitpacking::SPARSE_UNPACK_THRESHOLD {
            let mut sum = T::default();
            for i in 0..count {
                sum = sum.wrapping_add(self.unpack_single(i));
            }
            return sum;
        }
        self.sum_prefix_blocks(count)
    }

    #[inline(never)]
    fn sum_prefix_blocks(&self, count: usize) -> T {
        let mut sum = T::default();
        let last_block = (count - 1) / FASTLANES_BLOCK_LEN;
        let mut scratch = AlignedBlock::<T>::uninit();
        for block_idx in 0..=last_block {
            let block_base = block_idx * FASTLANES_BLOCK_LEN;
            let take = (count - block_base).min(FASTLANES_BLOCK_LEN);
            let slice = self.block_slice(block_idx, 0, take, &mut scratch.0);
            for &w in slice {
                sum = sum.wrapping_add(w);
            }
        }
        sum
    }
}

impl MiniBlockDecompressor for AlpMiniBlockDecompressor {
    fn num_buffers(&self) -> usize {
        4
    }

    fn allocates_output(&self) -> bool {
        true
    }

    fn decoded_size_bytes(&self, num_values: u64) -> Option<u64> {
        num_values.checked_mul(self.bits_per_value / 8)
    }

    fn decompress(&self, data: Vec<LanceBuffer>, num_values: u64) -> Result<DataBlock> {
        if num_values == 0 {
            return Ok(DataBlock::FixedWidth(FixedWidthDataBlock {
                data: LanceBuffer::empty(),
                bits_per_value: self.bits_per_value,
                num_values: 0,
                block_info: BlockInfo::new(),
            }));
        }

        if data.len() != 4 {
            return Err(Error::invalid_input(format!(
                "ALP decompression expects 4 buffers, got {}",
                data.len()
            )));
        }

        let n = usize::try_from(num_values)
            .map_err(|_| Error::invalid_input("ALP chunk too large for usize"))?;
        let mut iter = data.into_iter();
        let packed = iter.next().unwrap();
        let header = iter.next().unwrap();
        let buffer2 = iter.next().unwrap();
        let buffer3 = iter.next().unwrap();

        if header.as_ref().first() == Some(&MODE_RD) {
            if self.bits_per_value != 64 {
                return Err(Error::invalid_input(
                    "ALP-RD is only defined for 64-bit values",
                ));
            }
            let rd = parse_rd_header(header.as_ref())?;
            #[cfg(feature = "bitpacking")]
            {
                validate_packed_buffer("ALP-RD right parts", &packed, num_values, 64, rd.d)?;
                if rd.index_bits > 0 {
                    validate_packed_buffer(
                        "ALP-RD indices",
                        &buffer3,
                        num_values,
                        64,
                        rd.index_bits,
                    )?;
                }
                return self.decode_rd64(&rd, packed, buffer2, buffer3, n);
            }
            #[cfg(not(feature = "bitpacking"))]
            {
                let _ = (packed, buffer2, buffer3);
                return Err(Error::not_supported("ALP requires bitpacking support"));
            }
        }

        let header = parse_header(header.as_ref(), self.bits_per_value)?;

        #[cfg(feature = "bitpacking")]
        {
            // Delta stores the first value in the header, leaving n - 1 offsets.
            let offset_count = if header.mode & MODE_DELTA != 0 {
                num_values - 1
            } else {
                num_values
            };
            validate_packed_buffer(
                "ALP offsets",
                &packed,
                offset_count,
                self.bits_per_value,
                header.bit_width,
            )?;
        }

        // A zero-width payload does not bound `n`, so the output size may come only from the file.
        let output_bytes = num_values
            .checked_mul(self.bits_per_value / 8)
            .ok_or_else(|| Error::invalid_input("ALP output byte length overflows u64"))?;
        let mut out: Vec<u8> = try_vec_with_capacity(output_bytes, "ALP output")?;
        out.resize(output_bytes as usize, 0);
        #[cfg(feature = "bitpacking")]
        match self.bits_per_value {
            32 => self.decode_chunk32(&header, packed, n, &mut out)?,
            64 => self.decode_chunk64(&header, packed, n, &mut out)?,
            _ => unreachable!(),
        }
        #[cfg(not(feature = "bitpacking"))]
        {
            let _ = (&header, packed);
            return Err(Error::not_supported("ALP requires bitpacking support"));
        }

        apply_exceptions(self.bits_per_value, &buffer2, &buffer3, n, &mut out)?;

        Ok(DataBlock::FixedWidth(FixedWidthDataBlock {
            data: LanceBuffer::from(out),
            bits_per_value: self.bits_per_value,
            num_values,
            block_info: BlockInfo::new(),
        }))
    }

    fn decompress_range(
        &self,
        data: Vec<LanceBuffer>,
        num_values: u64,
        range: Range<u64>,
    ) -> Result<DataBlock> {
        if range.start > range.end || range.end > num_values {
            return Err(Error::corrupt_file_named(
                "alp",
                format!(
                    "mini-block selection {:?} exceeds {} values in chunk",
                    range, num_values
                ),
            ));
        }
        // Full-chunk selections (including `num_values == 0` with `0..0`) delegate directly
        // to `decompress` so full scans pay zero range-slicing overhead.
        if range.start == 0 && range.end == num_values {
            return self.decompress(data, num_values);
        }

        if data.len() != 4 {
            return Err(Error::invalid_input(format!(
                "ALP decompression expects 4 buffers, got {}",
                data.len()
            )));
        }

        let n = validate_chunk_cardinality(num_values, self.bits_per_value)?;
        let range_start = range.start as usize;
        let range_end = range.end as usize;

        let mut iter = data.into_iter();
        let packed = iter.next().unwrap();
        let header = iter.next().unwrap();
        let buffer2 = iter.next().unwrap();
        let buffer3 = iter.next().unwrap();

        if header.as_ref().first() == Some(&MODE_RD) {
            if self.bits_per_value != 64 {
                return Err(Error::invalid_input(
                    "ALP-RD is only defined for 64-bit values",
                ));
            }
            let rd = parse_rd_header(header.as_ref())?;
            #[cfg(feature = "bitpacking")]
            {
                let rights = OutOfLineStream::<u64>::try_new(
                    "ALP-RD right parts",
                    packed.as_ref(),
                    num_values,
                    rd.d,
                )?;
                let indices = if rd.index_bits > 0 {
                    Some(OutOfLineStream::<u64>::try_new(
                        "ALP-RD indices",
                        buffer3.as_ref(),
                        num_values,
                        rd.index_bits,
                    )?)
                } else {
                    None
                };
                return decode_rd64_range(
                    &rd,
                    &rights,
                    indices.as_ref(),
                    buffer2.as_ref(),
                    range_start,
                    range_end,
                );
            }
            #[cfg(not(feature = "bitpacking"))]
            {
                let _ = (rd, packed, buffer2, buffer3, n, range_start, range_end);
                return Err(Error::not_supported("ALP requires bitpacking support"));
            }
        }

        let header = parse_header(header.as_ref(), self.bits_per_value)?;

        #[cfg(not(feature = "bitpacking"))]
        {
            let _ = (&header, packed, buffer2, buffer3, n, range_start, range_end);
            Err(Error::not_supported("ALP requires bitpacking support"))
        }

        #[cfg(feature = "bitpacking")]
        match self.bits_per_value {
            32 => decode_alp_range_block::<u32>(
                &header,
                packed.as_ref(),
                buffer2.as_ref(),
                buffer3.as_ref(),
                n,
                range_start,
                range_end,
            ),
            64 => decode_alp_range_block::<u64>(
                &header,
                packed.as_ref(),
                buffer2.as_ref(),
                buffer3.as_ref(),
                n,
                range_start,
                range_end,
            ),
            _ => unreachable!(),
        }
    }

    #[cfg(feature = "bitpacking")]
    fn single_fixed_value_bytes(&self) -> Option<usize> {
        matches!(self.bits_per_value, 32 | 64).then_some((self.bits_per_value / 8) as usize)
    }

    #[cfg(feature = "bitpacking")]
    fn single_fixed_is_random_access(&self, buffers: &[&[u8]]) -> bool {
        // ALP-DELTA chunks with packed residuals (non-zero bit width or a raw tail) sum
        // the prefix from index 0 on each single-row call, so multi-row takes should use
        // `decompress_range` instead of repeating prefix accumulation per row.
        !(buffers.len() == 4
            && buffers[1].len() >= 4
            && (buffers[1][0] & MODE_DELTA) != 0
            && (buffers[1][3] != 0 || !buffers[0].is_empty()))
    }

    #[cfg(feature = "bitpacking")]
    fn decompress_single_fixed(
        &self,
        buffers: &[&[u8]],
        num_values: u64,
        row_idx: u64,
        out: &mut [u8],
    ) -> Option<Result<()>> {
        Some((|| {
            if row_idx >= num_values {
                return Err(Error::corrupt_file_named(
                    "alp",
                    format!(
                        "row index {} exceeds {} values in chunk",
                        row_idx, num_values
                    ),
                ));
            }
            let value_bytes = (self.bits_per_value / 8) as usize;
            if out.len() != value_bytes {
                return Err(Error::invalid_input(format!(
                    "ALP single-value output expects {value_bytes} bytes, got {}",
                    out.len()
                )));
            }
            if buffers.len() != 4 {
                return Err(Error::invalid_input(format!(
                    "ALP decompression expects 4 buffers, got {}",
                    buffers.len()
                )));
            }
            let n = validate_chunk_cardinality(num_values, self.bits_per_value)?;
            let row = row_idx as usize;
            let packed = buffers[0];
            let header_bytes = buffers[1];
            let buffer2 = buffers[2];
            let buffer3 = buffers[3];

            if header_bytes.first() == Some(&MODE_RD) {
                if self.bits_per_value != 64 {
                    return Err(Error::invalid_input(
                        "ALP-RD is only defined for 64-bit values",
                    ));
                }
                let rd = parse_rd_header(header_bytes)?;
                let rights = OutOfLineStream::<u64>::try_new(
                    "ALP-RD right parts",
                    packed,
                    num_values,
                    rd.d,
                )?;
                let indices = if rd.index_bits > 0 {
                    Some(OutOfLineStream::<u64>::try_new(
                        "ALP-RD indices",
                        buffer3,
                        num_values,
                        rd.index_bits,
                    )?)
                } else {
                    None
                };
                let expected_dict_bytes = rd.dict_len.checked_mul(8).ok_or_else(|| {
                    Error::invalid_input("ALP-RD dictionary size overflows usize")
                })?;
                if buffer2.len() != expected_dict_bytes {
                    return Err(Error::invalid_input(format!(
                        "ALP-RD dictionary buffer size {} does not match dict_len {}",
                        buffer2.len(),
                        rd.dict_len
                    )));
                }
                // Only the selected row's dictionary index is validated to preserve O(1) lookup.
                let dict_words = bytemuck::try_cast_slice::<u8, u64>(buffer2).ok();
                let right = rights.unpack_single(row);
                let idx = indices.as_ref().map_or(0, |s| s.unpack_single(row));
                let high = read_rd_dict_word(buffer2, dict_words, rd.dict_len, idx)?;
                out.copy_from_slice(&(high | right).to_le_bytes());
                return Ok(());
            }

            let header = parse_header(header_bytes, self.bits_per_value)?;

            match self.bits_per_value {
                32 => decode_alp_single::<u32>(&header, packed, buffer2, buffer3, n, row, out),
                64 => decode_alp_single::<u64>(&header, packed, buffer2, buffer3, n, row, out),
                _ => unreachable!(),
            }
        })())
    }
}

fn validate_chunk_cardinality(num_values: u64, bits_per_value: u64) -> Result<usize> {
    let n = usize::try_from(num_values)
        .map_err(|_| Error::invalid_input("ALP chunk too large for usize"))?;
    let total_bytes = num_values
        .checked_mul(bits_per_value / 8)
        .ok_or_else(|| Error::invalid_input("ALP output byte length overflows u64"))?;
    if total_bytes > isize::MAX as u64 {
        return Err(Error::invalid_input(format!(
            "ALP output byte length {total_bytes} exceeds isize::MAX"
        )));
    }
    Ok(n)
}

/// ALP-RD chunk header: `[mode][d][index_bits][0][dict_len u32]`.
struct RdHeader {
    d: u8,
    index_bits: u8,
    dict_len: usize,
}

fn parse_rd_header(header: &[u8]) -> Result<RdHeader> {
    if header.len() != 8 {
        return Err(Error::invalid_input(format!(
            "ALP-RD header buffer size {} does not match expected 8",
            header.len()
        )));
    }
    if header[0] != MODE_RD {
        return Err(Error::invalid_input("ALP-RD header mode mismatch"));
    }
    let d = header[1];
    let index_bits = header[2];
    if d == 0 || d > 63 {
        return Err(Error::invalid_input("ALP-RD right width out of range"));
    }
    if index_bits > 31 {
        return Err(Error::invalid_input("ALP-RD index width out of range"));
    }
    let dict_len = u32::from_le_bytes(header[4..8].try_into().unwrap()) as usize;
    if dict_len == 0 {
        return Err(Error::invalid_input("ALP-RD dictionary is empty"));
    }
    if index_bits > 0 && bits_required_u128(dict_len as u128 - 1) > index_bits {
        return Err(Error::invalid_input("ALP-RD index width too small"));
    }
    Ok(RdHeader {
        d,
        index_bits,
        dict_len,
    })
}

#[cfg(feature = "bitpacking")]
impl AlpMiniBlockDecompressor {
    fn decode_chunk32(
        &self,
        header: &ChunkHeader,
        packed: LanceBuffer,
        n: usize,
        out: &mut [u8],
    ) -> Result<()> {
        let delta = header.mode & MODE_DELTA != 0;
        let offset_count = if delta { n.saturating_sub(1) } else { n };
        let offsets_block = if offset_count == 0 {
            None
        } else {
            let block = FixedWidthDataBlock {
                data: packed,
                bits_per_value: 32,
                num_values: n as u64,
                block_info: BlockInfo::new(),
            };
            Some(unpack_out_of_line::<u32>(
                block,
                offset_count,
                header.bit_width as usize,
            )?)
        };
        let offsets_buf = offsets_block
            .as_ref()
            .map(|b| b.data.borrow_to_typed_view::<u32>());
        let offsets: &[u32] = offsets_buf.as_deref().unwrap_or(&[]);

        if delta {
            restore::restore_delta_chunk32(
                offsets,
                header.base,
                header.delta_base,
                header.mode & MODE_DIV != 0,
                header.e as usize,
                header.f as usize,
                out,
            );
        } else {
            restore::restore_chunk32(
                offsets,
                header.base,
                header.mode & MODE_DIV != 0,
                header.e as usize,
                header.f as usize,
                out,
            );
        }
        Ok(())
    }

    fn decode_chunk64(
        &self,
        header: &ChunkHeader,
        packed: LanceBuffer,
        n: usize,
        out: &mut [u8],
    ) -> Result<()> {
        let delta = header.mode & MODE_DELTA != 0;
        let offset_count = if delta { n.saturating_sub(1) } else { n };
        let offsets_block = if offset_count == 0 {
            None
        } else {
            let block = FixedWidthDataBlock {
                data: packed,
                bits_per_value: 64,
                num_values: n as u64,
                block_info: BlockInfo::new(),
            };
            Some(unpack_out_of_line::<u64>(
                block,
                offset_count,
                header.bit_width as usize,
            )?)
        };
        let offsets_buf = offsets_block
            .as_ref()
            .map(|b| b.data.borrow_to_typed_view::<u64>());
        let offsets: &[u64] = offsets_buf.as_deref().unwrap_or(&[]);

        if delta {
            restore::restore_delta_chunk64(
                offsets,
                header.base,
                header.delta_base,
                header.mode & MODE_DIV != 0,
                header.e as usize,
                header.f as usize,
                out,
            );
        } else {
            restore::restore_chunk64(
                offsets,
                header.base,
                header.mode & MODE_DIV != 0,
                header.e as usize,
                header.f as usize,
                out,
            );
        }
        Ok(())
    }

    fn decode_rd64(
        &self,
        header: &RdHeader,
        packed: LanceBuffer,
        dict_buffer: LanceBuffer,
        index_buffer: LanceBuffer,
        n: usize,
    ) -> Result<DataBlock> {
        let expected_dict_bytes = header
            .dict_len
            .checked_mul(8)
            .ok_or_else(|| Error::invalid_input("ALP-RD dictionary size overflows usize"))?;
        if dict_buffer.len() != expected_dict_bytes {
            return Err(Error::invalid_input(format!(
                "ALP-RD dictionary buffer size {} does not match dict_len {}",
                dict_buffer.len(),
                header.dict_len
            )));
        }

        let mut out: Vec<u64> = if n == 0 {
            Vec::new()
        } else {
            let rights_block = unpack_out_of_line::<u64>(
                FixedWidthDataBlock {
                    data: packed,
                    bits_per_value: 64,
                    num_values: n as u64,
                    block_info: BlockInfo::new(),
                },
                n,
                header.d as usize,
            )?;
            rights_block
                .data
                .into_buffer()
                .into_vec::<u64>()
                .unwrap_or_else(|buf| {
                    LanceBuffer::from(buf)
                        .borrow_to_typed_view::<u64>()
                        .to_vec()
                })
        };

        let dict_view = dict_buffer.borrow_to_typed_view::<u64>();
        let dict_words = &dict_view[..header.dict_len];
        if header.index_bits == 0 {
            #[cfg(target_endian = "little")]
            let single = dict_words[0];
            #[cfg(not(target_endian = "little"))]
            let single = u64::from_le(dict_words[0]);
            for right in &mut out {
                *right |= single;
            }
        } else if n > 0 {
            let indices_block = unpack_out_of_line::<u64>(
                FixedWidthDataBlock {
                    data: index_buffer,
                    bits_per_value: 64,
                    num_values: n as u64,
                    block_info: BlockInfo::new(),
                },
                n,
                header.index_bits as usize,
            )?;
            let indices = indices_block.data.borrow_to_typed_view::<u64>();
            for (right, &idx) in out.iter_mut().zip(indices.iter()) {
                let Some(&raw_dict) = usize::try_from(idx).ok().and_then(|i| dict_words.get(i))
                else {
                    return Err(Error::invalid_input("ALP-RD index out of bounds"));
                };
                #[cfg(target_endian = "little")]
                let dict = raw_dict;
                #[cfg(not(target_endian = "little"))]
                let dict = u64::from_le(raw_dict);
                *right |= dict;
            }
        }

        #[cfg(not(target_endian = "little"))]
        for w in &mut out {
            *w = w.to_le();
        }

        // Preserve `allocates_output()` exact-capacity invariant even for small padded-tail chunks.
        if out.capacity() > out.len() {
            out.shrink_to_fit();
        }

        Ok(DataBlock::FixedWidth(FixedWidthDataBlock {
            data: LanceBuffer::reinterpret_vec(out),
            bits_per_value: 64,
            num_values: n as u64,
            block_info: BlockInfo::new(),
        }))
    }
}

#[cfg(feature = "bitpacking")]
fn decode_alp_single<T: AlpWord>(
    header: &ChunkHeader,
    packed: &[u8],
    exception_positions: &[u8],
    exception_bits: &[u8],
    n: usize,
    row: usize,
    out: &mut [u8],
) -> Result<()> {
    let is_delta = header.mode & MODE_DELTA != 0;
    let offset_count = if is_delta { (n - 1) as u64 } else { n as u64 };
    let stream =
        OutOfLineStream::<T>::try_new("ALP offsets", packed, offset_count, header.bit_width)?;
    if let Some(exc) = find_exception(
        T::BITS_PER_VALUE,
        exception_positions,
        exception_bits,
        n,
        row,
    )? {
        out.copy_from_slice(exc);
        return Ok(());
    }
    let div = header.mode & MODE_DIV != 0;
    let e = header.e as usize;
    let f = header.f as usize;
    let enc = if is_delta {
        let prefix_sum = stream.sum_prefix(row);
        T::delta_at(header.base, header.delta_base, row, prefix_sum)
    } else {
        let offset = stream.unpack_single(row);
        T::add_offset(header.base, offset)
    };
    T::restore_single(enc, div, e, f, out);
    Ok(())
}

#[cfg(feature = "bitpacking")]
fn decode_alp_range_block<T: AlpWord>(
    header: &ChunkHeader,
    packed: &[u8],
    exception_positions: &[u8],
    exception_bits: &[u8],
    n: usize,
    range_start: usize,
    range_end: usize,
) -> Result<DataBlock> {
    let is_delta = header.mode & MODE_DELTA != 0;
    let offset_count = if is_delta { (n - 1) as u64 } else { n as u64 };
    let stream =
        OutOfLineStream::<T>::try_new("ALP offsets", packed, offset_count, header.bit_width)?;
    let selected = range_end - range_start;
    if selected == 0 {
        apply_exceptions_range(
            T::BITS_PER_VALUE,
            exception_positions,
            exception_bits,
            n,
            0,
            0,
            &mut [],
        )?;
        return Ok(DataBlock::FixedWidth(FixedWidthDataBlock {
            data: LanceBuffer::empty(),
            bits_per_value: T::BITS_PER_VALUE,
            num_values: 0,
            block_info: BlockInfo::new(),
        }));
    }

    let selected_u64 = selected as u64;
    let output_bytes = selected_u64
        .checked_mul(T::WORD_BYTES as u64)
        .ok_or_else(|| Error::invalid_input("ALP output byte length overflows u64"))?;
    let mut out: Vec<u8> = try_vec_with_capacity(output_bytes, "ALP output")?;
    out.resize(output_bytes as usize, 0);

    decode_alp_range(header, &stream, range_start, range_end, &mut out);
    apply_exceptions_range(
        T::BITS_PER_VALUE,
        exception_positions,
        exception_bits,
        n,
        range_start,
        range_end,
        &mut out,
    )?;
    Ok(DataBlock::FixedWidth(FixedWidthDataBlock {
        data: LanceBuffer::from(out),
        bits_per_value: T::BITS_PER_VALUE,
        num_values: selected_u64,
        block_info: BlockInfo::new(),
    }))
}

#[cfg(feature = "bitpacking")]
fn decode_alp_range<T: AlpWord>(
    header: &ChunkHeader,
    stream: &OutOfLineStream<'_, T>,
    range_start: usize,
    range_end: usize,
    out: &mut [u8],
) {
    let selected = range_end - range_start;
    debug_assert!(selected > 0);
    debug_assert_eq!(out.len(), selected * T::WORD_BYTES);

    let div = header.mode & MODE_DIV != 0;
    let e = header.e as usize;
    let f = header.f as usize;
    let is_delta = header.mode & MODE_DELTA != 0;

    if !is_delta {
        if selected == 1 {
            let offset = stream.unpack_single(range_start);
            let enc = T::add_offset(header.base, offset);
            T::restore_single(enc, div, e, f, out);
            return;
        }
        if stream.bit_width == 0 {
            decode_for_zero_width(header, stream, range_start, range_end, out);
            return;
        }
        if (selected as u64) <= InlineBitpacking::SPARSE_UNPACK_THRESHOLD {
            let mut small = [T::default(); InlineBitpacking::SPARSE_UNPACK_THRESHOLD as usize];
            for (dst, idx) in small[..selected].iter_mut().zip(range_start..range_end) {
                *dst = stream.unpack_single(idx);
            }
            T::restore_chunk(&small[..selected], header.base, div, e, f, out);
            return;
        }
        decode_for_blocks(header, stream, range_start, range_end, out);
        return;
    }

    if selected == 1 {
        let prefix_sum = stream.sum_prefix(range_start);
        let enc = T::delta_at(header.base, header.delta_base, range_start, prefix_sum);
        T::restore_single(enc, div, e, f, out);
        return;
    }

    if stream.bit_width == 0 {
        decode_delta_zero_width(header, stream, range_start, range_end, out);
        return;
    }

    decode_delta_blocks(header, stream, range_start, range_end, out);
}

#[cfg(feature = "bitpacking")]
fn decode_for_zero_width<T: AlpWord>(
    header: &ChunkHeader,
    stream: &OutOfLineStream<'_, T>,
    range_start: usize,
    range_end: usize,
    out: &mut [u8],
) {
    let div = header.mode & MODE_DIV != 0;
    let e = header.e as usize;
    let f = header.f as usize;
    let tail_start = stream.num_whole_blocks * FASTLANES_BLOCK_LEN;
    let zero_end = if stream.tail_is_raw {
        range_end.min(tail_start)
    } else {
        range_end
    };
    let zero_count = zero_end.saturating_sub(range_start);
    if zero_count > 0 {
        T::fill_constant(
            header.base,
            div,
            e,
            f,
            &mut out[..zero_count * T::WORD_BYTES],
        );
    }
    let tail_range_start = range_start.max(tail_start);
    if stream.tail_is_raw && tail_range_start < range_end {
        let local_start = tail_range_start - tail_start;
        let local_end = range_end - tail_start;
        let mut scratch = AlignedBlock::<T>::uninit();
        let offsets = stream.block_slice(
            stream.num_whole_blocks,
            local_start,
            local_end,
            &mut scratch.0,
        );
        T::restore_chunk(
            offsets,
            header.base,
            div,
            e,
            f,
            &mut out[zero_count * T::WORD_BYTES..],
        );
    }
}

#[cfg(feature = "bitpacking")]
fn decode_delta_zero_width<T: AlpWord>(
    header: &ChunkHeader,
    stream: &OutOfLineStream<'_, T>,
    range_start: usize,
    range_end: usize,
    out: &mut [u8],
) {
    let div = header.mode & MODE_DIV != 0;
    let e = header.e as usize;
    let f = header.f as usize;
    let tail_start = stream.num_whole_blocks * FASTLANES_BLOCK_LEN;

    // Whole blocks at bit_width == 0 have zero offsets; only offsets inside the raw tail
    // (indices >= tail_start) can be non-zero.
    if !stream.tail_is_raw || range_end - 1 <= tail_start {
        let start = T::delta_at(header.base, header.delta_base, range_start, T::default());
        T::fill_linear_delta(start, header.delta_base, div, e, f, out);
        return;
    }

    let mut out_off = 0usize;
    let mut carry = T::delta_at(header.base, header.delta_base, range_start, T::default());
    if range_start < tail_start {
        let prefix_vals = tail_start - range_start;
        carry = T::fill_linear_delta(
            carry,
            header.delta_base,
            div,
            e,
            f,
            &mut out[..prefix_vals * T::WORD_BYTES],
        );
        out_off = prefix_vals;
    } else if range_start > tail_start {
        let prefix_sum = stream.sum_prefix(range_start);
        carry = T::add_offset(carry, prefix_sum);
    }

    let local_start = range_start.saturating_sub(tail_start);
    let local_end = (range_end - 1) - tail_start;
    let mut scratch = AlignedBlock::<T>::uninit();
    let active = stream.block_slice(
        stream.num_whole_blocks,
        local_start,
        local_end,
        &mut scratch.0,
    );
    T::restore_delta_chunk(
        active,
        carry,
        header.delta_base,
        div,
        e,
        f,
        &mut out[out_off * T::WORD_BYTES..],
    );
}

#[cfg(feature = "bitpacking")]
#[inline(never)]
fn decode_for_blocks<T: AlpWord>(
    header: &ChunkHeader,
    stream: &OutOfLineStream<'_, T>,
    range_start: usize,
    range_end: usize,
    out: &mut [u8],
) {
    let div = header.mode & MODE_DIV != 0;
    let e = header.e as usize;
    let f = header.f as usize;
    let first_block = range_start / FASTLANES_BLOCK_LEN;
    let last_block = (range_end - 1) / FASTLANES_BLOCK_LEN;
    let mut scratch = AlignedBlock::<T>::uninit();
    let mut out_off = 0usize;
    for block_idx in first_block..=last_block {
        let block_base = block_idx * FASTLANES_BLOCK_LEN;
        let local_start = range_start.saturating_sub(block_base);
        let local_end = (range_end - block_base).min(FASTLANES_BLOCK_LEN);
        let local_len = local_end - local_start;
        let dst = &mut out[out_off * T::WORD_BYTES..(out_off + local_len) * T::WORD_BYTES];
        let offsets = stream.block_slice(block_idx, local_start, local_end, &mut scratch.0);
        T::restore_chunk(offsets, header.base, div, e, f, dst);
        out_off += local_len;
    }
}

#[cfg(feature = "bitpacking")]
#[inline(never)]
fn decode_delta_blocks<T: AlpWord>(
    header: &ChunkHeader,
    stream: &OutOfLineStream<'_, T>,
    range_start: usize,
    range_end: usize,
    out: &mut [u8],
) {
    let div = header.mode & MODE_DIV != 0;
    let e = header.e as usize;
    let f = header.f as usize;
    let offsets_end = range_end - 1;
    let start_block = range_start / FASTLANES_BLOCK_LEN;
    let last_off_block = (offsets_end - 1) / FASTLANES_BLOCK_LEN;

    let mut prefix_sum = if start_block == 0 {
        T::default()
    } else {
        stream.sum_prefix(start_block * FASTLANES_BLOCK_LEN)
    };

    let mut scratch = AlignedBlock::<T>::uninit();
    let mut carry = 0i64;
    let mut out_off = 0usize;

    for block_idx in start_block..=last_off_block {
        let block_base = block_idx * FASTLANES_BLOCK_LEN;
        let prefix_in_block = range_start.saturating_sub(block_base);
        let off_hi = (offsets_end - block_base).min(FASTLANES_BLOCK_LEN);
        debug_assert!(off_hi > prefix_in_block);

        let block_offsets = stream.block_slice(block_idx, 0, off_hi, &mut scratch.0);
        if block_idx == start_block {
            for &w in &block_offsets[..prefix_in_block] {
                prefix_sum = prefix_sum.wrapping_add(w);
            }
            carry = T::delta_at(header.base, header.delta_base, range_start, prefix_sum);
        }

        let active = &block_offsets[prefix_in_block..off_hi];
        let m = active.len();
        T::restore_delta_chunk(
            active,
            carry,
            header.delta_base,
            div,
            e,
            f,
            &mut out[out_off * T::WORD_BYTES..(out_off + m + 1) * T::WORD_BYTES],
        );
        if block_idx < last_off_block {
            let mut active_sum = T::default();
            for &w in active {
                active_sum = active_sum.wrapping_add(w);
            }
            carry = T::delta_at(carry, header.delta_base, m, active_sum);
        }
        out_off += m;
    }
}

#[cfg(feature = "bitpacking")]
#[inline]
fn read_rd_dict_word(
    dict_bytes: &[u8],
    dict_words: Option<&[u64]>,
    dict_len: usize,
    idx: u64,
) -> Result<u64> {
    let idx = usize::try_from(idx)
        .ok()
        .filter(|&i| i < dict_len)
        .ok_or_else(|| Error::invalid_input("ALP-RD index out of bounds"))?;
    if let Some(words) = dict_words {
        Ok(words[idx])
    } else {
        let off = idx * 8;
        Ok(u64::read_le(&dict_bytes[off..off + 8]))
    }
}

#[cfg(feature = "bitpacking")]
fn decode_rd64_range(
    header: &RdHeader,
    rights: &OutOfLineStream<'_, u64>,
    indices: Option<&OutOfLineStream<'_, u64>>,
    dict_bytes: &[u8],
    range_start: usize,
    range_end: usize,
) -> Result<DataBlock> {
    let expected_dict_bytes = header
        .dict_len
        .checked_mul(8)
        .ok_or_else(|| Error::invalid_input("ALP-RD dictionary size overflows usize"))?;
    if dict_bytes.len() != expected_dict_bytes {
        return Err(Error::invalid_input(format!(
            "ALP-RD dictionary buffer size {} does not match dict_len {}",
            dict_bytes.len(),
            header.dict_len
        )));
    }

    let selected = range_end - range_start;
    if selected == 0 {
        return Ok(DataBlock::FixedWidth(FixedWidthDataBlock {
            data: LanceBuffer::empty(),
            bits_per_value: 64,
            num_values: 0,
            block_info: BlockInfo::new(),
        }));
    }

    // Only dictionary indices within `range_start..range_end` are unpacked and validated,
    // keeping random-access sub-range extraction O(selected) rather than O(num_values).
    let dict_words = bytemuck::try_cast_slice::<u8, u64>(dict_bytes).ok();
    let mut out: Vec<u64> = try_vec_with_capacity(selected as u64, "ALP-RD output")?;

    if (selected as u64) <= InlineBitpacking::SPARSE_UNPACK_THRESHOLD {
        if let Some(indices) = indices {
            for idx in range_start..range_end {
                let right = rights.unpack_single(idx);
                let dict_idx = indices.unpack_single(idx);
                let high = read_rd_dict_word(dict_bytes, dict_words, header.dict_len, dict_idx)?;
                out.push(high | right);
            }
        } else {
            let single = read_rd_dict_word(dict_bytes, dict_words, header.dict_len, 0)?;
            for idx in range_start..range_end {
                out.push(single | rights.unpack_single(idx));
            }
        }
    } else {
        let first_block = range_start / FASTLANES_BLOCK_LEN;
        let last_block = (range_end - 1) / FASTLANES_BLOCK_LEN;
        let mut right_buf = AlignedBlock::<u64>::uninit();
        if let Some(indices) = indices {
            let mut idx_buf = AlignedBlock::<u64>::uninit();
            for block_idx in first_block..=last_block {
                let block_base = block_idx * FASTLANES_BLOCK_LEN;
                let local_start = range_start.saturating_sub(block_base);
                let local_end = (range_end - block_base).min(FASTLANES_BLOCK_LEN);
                let right_slice =
                    rights.block_slice(block_idx, local_start, local_end, &mut right_buf.0);
                let idx_slice =
                    indices.block_slice(block_idx, local_start, local_end, &mut idx_buf.0);
                for (&right, &dict_idx) in right_slice.iter().zip(idx_slice.iter()) {
                    let high =
                        read_rd_dict_word(dict_bytes, dict_words, header.dict_len, dict_idx)?;
                    out.push(high | right);
                }
            }
        } else {
            let single = read_rd_dict_word(dict_bytes, dict_words, header.dict_len, 0)?;
            for block_idx in first_block..=last_block {
                let block_base = block_idx * FASTLANES_BLOCK_LEN;
                let local_start = range_start.saturating_sub(block_base);
                let local_end = (range_end - block_base).min(FASTLANES_BLOCK_LEN);
                let right_slice =
                    rights.block_slice(block_idx, local_start, local_end, &mut right_buf.0);
                out.extend(right_slice.iter().map(|&right| single | right));
            }
        }
    }

    debug_assert_eq!(out.len(), selected);
    debug_assert_eq!(out.capacity(), selected);

    Ok(DataBlock::FixedWidth(FixedWidthDataBlock {
        data: LanceBuffer::reinterpret_vec(out),
        bits_per_value: 64,
        num_values: selected as u64,
        block_info: BlockInfo::new(),
    }))
}

fn validate_exception_buffers(
    bits_per_value: u64,
    exception_positions: &[u8],
    exception_bits: &[u8],
) -> Result<(usize, usize)> {
    let value_bytes = (bits_per_value / 8) as usize;
    if !exception_positions.len().is_multiple_of(2) {
        return Err(Error::invalid_input(
            "ALP exception positions not u16-aligned",
        ));
    }
    let count = exception_positions.len() / 2;
    let expected_exc_bytes = count
        .checked_mul(value_bytes)
        .ok_or_else(|| Error::invalid_input("ALP exception values length mismatch"))?;
    if exception_bits.len() != expected_exc_bytes {
        return Err(Error::invalid_input("ALP exception values length mismatch"));
    }
    Ok((count, value_bytes))
}

fn apply_exceptions(
    bits_per_value: u64,
    exception_positions: &LanceBuffer,
    exception_bits: &LanceBuffer,
    n: usize,
    out: &mut [u8],
) -> Result<()> {
    let pos_bytes = exception_positions.as_ref();
    let exc_bytes = exception_bits.as_ref();
    let (count, value_bytes) = validate_exception_buffers(bits_per_value, pos_bytes, exc_bytes)?;
    for i in 0..count {
        let pos = u16::from_le_bytes([pos_bytes[i * 2], pos_bytes[i * 2 + 1]]) as usize;
        if pos >= n {
            return Err(Error::invalid_input("ALP exception position out of range"));
        }
        let start = i * value_bytes;
        let end = start + value_bytes;
        out[pos * value_bytes..(pos + 1) * value_bytes].copy_from_slice(&exc_bytes[start..end]);
    }
    Ok(())
}

/// Validates exception buffers (including every stored position `< n`) and returns the
/// raw IEEE-754 bytes for `row_idx` if present.
///
/// Entries are applied in stored order so on repeated positions the last entry takes
/// effect, and malformed buffers may contain unsorted or out-of-bounds positions. Scanning
/// all `u16` positions in one pass preserves exact parity with full-chunk decoding while
/// remaining L1-bound (real 8 KiB mini-blocks hold at most ~1,364 exceptions).
#[cfg(feature = "bitpacking")]
fn find_exception<'a>(
    bits_per_value: u64,
    exception_positions: &[u8],
    exception_bits: &'a [u8],
    n: usize,
    row_idx: usize,
) -> Result<Option<&'a [u8]>> {
    let (count, value_bytes) =
        validate_exception_buffers(bits_per_value, exception_positions, exception_bits)?;
    if count == 0 {
        return Ok(None);
    }

    let aligned_positions = bytemuck::try_cast_slice::<u8, u16>(exception_positions).ok();

    if n > u16::MAX as usize {
        if row_idx > u16::MAX as usize {
            return Ok(None);
        }
        let target = row_idx as u16;
        let found = if let Some(positions) = aligned_positions {
            positions.iter().rposition(|&p| p == target)
        } else {
            exception_positions
                .as_chunks::<2>()
                .0
                .iter()
                .rposition(|&c| u16::from_le_bytes(c) == target)
        };
        return Ok(found.map(|i| {
            let start = i * value_bytes;
            &exception_bits[start..start + value_bytes]
        }));
    }

    let limit = n as u16;
    let target = row_idx as u16;
    let mut max_pos = 0u16;
    let mut found: Option<usize> = None;
    if let Some(positions) = aligned_positions {
        for (i, &pos) in positions.iter().enumerate() {
            max_pos = max_pos.max(pos);
            if pos == target {
                found = Some(i);
            }
        }
    } else {
        for (i, &chunk) in exception_positions.as_chunks::<2>().0.iter().enumerate() {
            let pos = u16::from_le_bytes(chunk);
            max_pos = max_pos.max(pos);
            if pos == target {
                found = Some(i);
            }
        }
    }
    if max_pos >= limit {
        return Err(Error::invalid_input("ALP exception position out of range"));
    }
    Ok(found.map(|i| {
        let start = i * value_bytes;
        &exception_bits[start..start + value_bytes]
    }))
}

#[cfg(feature = "bitpacking")]
fn apply_exceptions_range(
    bits_per_value: u64,
    exception_positions: &[u8],
    exception_bits: &[u8],
    n: usize,
    range_start: usize,
    range_end: usize,
    out: &mut [u8],
) -> Result<()> {
    let (count, value_bytes) =
        validate_exception_buffers(bits_per_value, exception_positions, exception_bits)?;
    if count == 0 {
        return Ok(());
    }
    if n > u16::MAX as usize && (range_start == range_end || range_start > u16::MAX as usize) {
        return Ok(());
    }

    let aligned_positions = bytemuck::try_cast_slice::<u8, u16>(exception_positions).ok();

    if let Some(positions) = aligned_positions {
        for (i, &pos) in positions.iter().enumerate() {
            let pos = pos as usize;
            if pos >= n {
                return Err(Error::invalid_input("ALP exception position out of range"));
            }
            if pos >= range_start && pos < range_end {
                let dst = (pos - range_start) * value_bytes;
                let src = i * value_bytes;
                out[dst..dst + value_bytes]
                    .copy_from_slice(&exception_bits[src..src + value_bytes]);
            }
        }
    } else {
        for (i, &chunk) in exception_positions.as_chunks::<2>().0.iter().enumerate() {
            let pos = u16::from_le_bytes(chunk) as usize;
            if pos >= n {
                return Err(Error::invalid_input("ALP exception position out of range"));
            }
            if pos >= range_start && pos < range_end {
                let dst = (pos - range_start) * value_bytes;
                let src = i * value_bytes;
                out[dst..dst + value_bytes]
                    .copy_from_slice(&exception_bits[src..src + value_bytes]);
            }
        }
    }
    Ok(())
}

#[cfg(all(test, feature = "bitpacking"))]
mod tests {
    use super::*;
    use crate::statistics::ComputeStat;
    use rand::Rng;
    use rand::SeedableRng;
    use rand::rngs::StdRng;
    use rstest::rstest;

    #[rstest]
    #[case::float32(32)]
    #[case::float64(64)]
    fn decoded_size_handles_empty_and_overflow(#[case] bits_per_value: u32) {
        let decoder =
            AlpMiniBlockDecompressor::from_description(&metadata::Alp { bits_per_value }).unwrap();
        let width = u64::from(bits_per_value / 8);
        let max_values = u64::MAX / width;
        assert_eq!(decoder.decoded_size_bytes(0), Some(0));
        assert_eq!(
            decoder.decoded_size_bytes(max_values),
            Some(max_values * width)
        );
        assert_eq!(decoder.decoded_size_bytes(max_values + 1), None);
    }

    #[cfg_attr(coverage, coverage(off))]
    fn packed_zeros(count: usize, bits: u64, width: usize, is_padded: bool) -> LanceBuffer {
        // Pack full blocks, then either pack a padded tail or append a raw tail.
        let packed_count = if is_padded {
            count.div_ceil(1024) * 1024
        } else {
            count / 1024 * 1024
        };
        let block = FixedWidthDataBlock {
            data: LanceBuffer::from(vec![0u8; packed_count * (bits as usize / 8)]),
            bits_per_value: bits,
            num_values: packed_count as u64,
            block_info: BlockInfo::new(),
        };
        let packed = match bits {
            32 => LanceBuffer::reinterpret_vec(bitpack_out_of_line_vec::<u32>(block, width)),
            64 => LanceBuffer::reinterpret_vec(bitpack_out_of_line_vec::<u64>(block, width)),
            _ => unreachable!(),
        };
        let mut bytes = packed.as_ref().to_vec();
        if !is_padded {
            bytes.resize(bytes.len() + (count % 1024) * (bits as usize / 8), 0);
        }
        LanceBuffer::from(bytes)
    }

    #[rstest]
    #[case::for32(32, false)]
    #[case::delta32(32, true)]
    #[case::for64(64, false)]
    #[case::delta64(64, true)]
    fn test_packed_offsets_buffer_validation(
        #[case] bits: u64,
        #[case] is_delta: bool,
        #[values(1, 17, 1024, 1025)] n: usize,
        #[values(false, true)] is_padded: bool,
    ) {
        let offset_count = n - usize::from(is_delta);
        let packed = packed_zeros(offset_count, bits, 3, is_padded);
        let mut header = vec![MODE_DIV | if is_delta { MODE_DELTA } else { 0 }, 1, 0, 3];
        let word_bytes = bits as usize / 8;
        header.extend_from_slice(&10i64.to_le_bytes()[..word_bytes]);
        if is_delta {
            header.extend_from_slice(&1i64.to_le_bytes()[..word_bytes]);
        }
        let buffers = vec![
            packed,
            LanceBuffer::from(header),
            LanceBuffer::empty(),
            LanceBuffer::empty(),
        ];
        let decompressor = AlpMiniBlockDecompressor {
            bits_per_value: bits,
        };
        let decoded = decompressor.decompress(buffers.clone(), n as u64).unwrap();
        let DataBlock::FixedWidth(decoded) = decoded else {
            panic!("expected fixed width");
        };
        let expected: Vec<u8> = (0..n)
            .flat_map(|i| {
                let value = 10 + if is_delta { i } else { 0 };
                if bits == 32 {
                    ((value as f32) / 10.0).to_le_bytes().to_vec()
                } else {
                    ((value as f64) / 10.0).to_le_bytes().to_vec()
                }
            })
            .collect();
        assert_eq!(decoded.data.as_ref(), expected);

        let len = buffers[0].len();
        let invalid_lengths = if len == 0 {
            vec![word_bytes]
        } else {
            vec![0, len / 2, len - 1, len - word_bytes, len + word_bytes]
        };
        for len in invalid_lengths {
            let mut damaged = buffers.clone();
            damaged[0] = LanceBuffer::from(vec![0u8; len]);
            let error = decompressor.decompress(damaged, n as u64).unwrap_err();
            assert!(matches!(error, Error::CorruptFile { .. }));
            assert!(error.to_string().contains("ALP offsets"), "{error}");
            assert!(error.to_string().contains("expected"), "{error}");
        }
    }

    /// Zero-width offsets need no payload, so a chunk count too large to allocate must be an
    /// error rather than a panic or an abort.
    #[rstest]
    fn test_zero_width_offsets_reject_unallocatable_count(#[values(32, 64)] bits: u64) {
        let word_bytes = bits / 8;
        let mut header = vec![MODE_DIV, 1, 0, 0];
        header.extend_from_slice(&10i64.to_le_bytes()[..word_bytes as usize]);
        let buffers = vec![
            LanceBuffer::empty(),
            LanceBuffer::from(header),
            LanceBuffer::empty(),
            LanceBuffer::empty(),
        ];
        let decompressor = AlpMiniBlockDecompressor {
            bits_per_value: bits,
        };
        // Overflows u64 bytes, exceeds isize::MAX bytes, and fits isize but not any address
        // space (1 EiB).
        for num_values in [
            u64::MAX - 2048,
            isize::MAX as u64 / word_bytes + 1,
            (1_u64 << 60) / word_bytes,
        ] {
            let error = decompressor
                .decompress(buffers.clone(), num_values)
                .unwrap_err();
            assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
            assert!(error.to_string().contains("ALP output"), "{error}");
        }
    }

    #[rstest]
    fn test_rd_packed_buffer_validation(
        #[values(19, 1024, 1025)] n: usize,
        #[values(false, true)] is_padded: bool,
        #[values(0, 3)] buffer_index: usize,
    ) {
        let buffers = vec![
            packed_zeros(n, 64, 3, is_padded),
            LanceBuffer::from(vec![MODE_RD, 3, 1, 0, 2, 0, 0, 0]),
            LanceBuffer::reinterpret_vec(vec![1.0f64.to_bits(), (-1.0f64).to_bits()]),
            packed_zeros(n, 64, 1, is_padded),
        ];
        let decompressor = AlpMiniBlockDecompressor { bits_per_value: 64 };
        let decoded = decompressor.decompress(buffers.clone(), n as u64).unwrap();
        let DataBlock::FixedWidth(decoded) = decoded else {
            panic!("expected fixed width");
        };
        assert_eq!(
            decoded.data.borrow_to_typed_slice::<f64>().as_ref(),
            vec![1.0; n]
        );

        let len = buffers[buffer_index].len();
        for len in [0, len / 2, len - 1, len - 8, len + 8] {
            let mut damaged = buffers.clone();
            damaged[buffer_index] = LanceBuffer::from(vec![0u8; len]);
            let error = decompressor.decompress(damaged, n as u64).unwrap_err();
            assert!(matches!(error, Error::CorruptFile { .. }));
            let stream = if buffer_index == 0 {
                "ALP-RD right parts"
            } else {
                "ALP-RD indices"
            };
            assert!(error.to_string().contains(stream), "{error}");
            assert!(error.to_string().contains("expected"), "{error}");
        }
    }

    fn stat_block(values: &[f64]) -> FixedWidthDataBlock {
        let bytes = values
            .iter()
            .flat_map(|v| v.to_bits().to_le_bytes())
            .collect::<Vec<_>>();
        let mut block = FixedWidthDataBlock {
            data: LanceBuffer::from(bytes),
            bits_per_value: 64,
            num_values: values.len() as u64,
            block_info: BlockInfo::new(),
        };
        block.compute_stat();
        block
    }

    /// Widened f16 values pass the entropy gate, but their sample estimate shows
    /// that ALP cannot shrink them, unlike two-decimal values.
    #[test]
    fn test_alp_sample_applicable_rejects_widened_f16() {
        let mut rng = StdRng::seed_from_u64(5);
        let block = |values: Vec<f32>| {
            let mut block = FixedWidthDataBlock {
                data: LanceBuffer::reinterpret_vec(values),
                bits_per_value: 32,
                num_values: 4096,
                block_info: BlockInfo::new(),
            };
            block.compute_stat();
            block
        };
        let widened_f16 = block(
            (0..4096)
                .map(|_| {
                    <arrow_array::types::Float16Type as arrow_array::ArrowPrimitiveType>::Native::from_f32(
                        rng.random::<f32>() - 0.5,
                    )
                    .to_f32()
                })
                .collect(),
        );
        let decimals = block(
            (0..4096)
                .map(|_| rng.random_range(0..100_000) as f32 / 100.0)
                .collect(),
        );
        assert!(should_use_alp(&widened_f16, AlpMode::Auto));
        assert!(!alp_sample_applicable(&widened_f16, 64));
        assert!(alp_sample_applicable(&decimals, 64));

        // Periodic NaNs in component 0 of a 64-wide FSL must not alias with the
        // 32-value sample and evict ALP.
        let mut x = 57u64;
        let aliased_values: Vec<f32> = (0..1024 * 64)
            .map(|i| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                if i % 64 == 0 && (i / 2048) % 4 != 0 {
                    f32::NAN
                } else {
                    (x % 256) as f32 / 10.0
                }
            })
            .collect();
        let mut aliased_block = FixedWidthDataBlock {
            data: LanceBuffer::reinterpret_vec(aliased_values),
            bits_per_value: 32,
            num_values: 1024 * 64,
            block_info: BlockInfo::new(),
        };
        aliased_block.compute_stat();
        assert!(alp_sample_applicable(&aliased_block, 64));
    }

    #[test]
    fn test_auto_mode_gates_on_entropy() {
        // Decimal look-alike are low-entropy and pass the Auto gate; random
        // doubles are not.
        let mut rng = StdRng::seed_from_u64(3);
        let decimals: Vec<f64> = (0..1024)
            .map(|_| rng.random_range(0..1_000_000i64) as f64 / 100.0)
            .collect();
        // Wide-magnitude random values have near-uniform byte positions, well
        // above the Auto threshold even on the 64-value entropy sample.
        let random: Vec<f64> = (0..1024)
            .map(|_| (rng.random::<f64>() - 0.5) * 1e12)
            .collect();

        assert!(should_use_alp(&stat_block(&decimals), AlpMode::Auto));
        assert!(!should_use_alp(&stat_block(&random), AlpMode::Auto));
        assert!(should_use_alp(&stat_block(&random), AlpMode::On));
        assert!(!should_use_alp(&stat_block(&decimals), AlpMode::Off));
    }

    fn round_trip_f32(values: &[f32]) -> CompressiveEncoding {
        let bytes = values
            .iter()
            .flat_map(|v| v.to_bits().to_le_bytes())
            .collect::<Vec<_>>();
        let data = FixedWidthDataBlock {
            data: LanceBuffer::from(bytes),
            bits_per_value: 32,
            num_values: values.len() as u64,
            block_info: BlockInfo::new(),
        };
        let encoder = AlpMiniBlockEncoder::new(32);
        let (compressed, encoding) = encoder
            .compress(
                MiniBlockCompressionContext::new(0, true, true),
                DataBlock::FixedWidth(data),
            )
            .unwrap();
        check_round_trip(compressed, &encoding, values, |v| v.to_bits() as u64);
        encoding
    }

    fn round_trip_f64(values: &[f64]) -> CompressiveEncoding {
        let bytes = values
            .iter()
            .flat_map(|v| v.to_bits().to_le_bytes())
            .collect::<Vec<_>>();
        let data = FixedWidthDataBlock {
            data: LanceBuffer::from(bytes),
            bits_per_value: 64,
            num_values: values.len() as u64,
            block_info: BlockInfo::new(),
        };
        let encoder = AlpMiniBlockEncoder::new(64);
        let (compressed, encoding) = encoder
            .compress(
                MiniBlockCompressionContext::new(0, true, true),
                DataBlock::FixedWidth(data),
            )
            .unwrap();
        check_round_trip(compressed, &encoding, values, |v| v.to_bits());
        encoding
    }

    fn check_round_trip<T: Copy>(
        compressed: MiniBlockCompressed,
        encoding: &CompressiveEncoding,
        expected: &[T],
        to_bits: impl Fn(T) -> u64,
    ) {
        let metadata::compressive_encoding::Compression::Alp(desc) =
            encoding.compression.as_ref().unwrap()
        else {
            // Flat fallback: no payload to decode here; the page-level
            // pipeline round-trips via the flat codec instead.
            assert_eq!(compressed.data.len(), 1);
            return;
        };
        assert!(matches!(desc.bits_per_value, 32 | 64));
        let decompressor = AlpMiniBlockDecompressor::from_description(desc).unwrap();
        assert_eq!(decompressor.num_buffers(), 4);

        let bits = desc.bits_per_value as u64;
        let mut vals_in_prev = 0u64;
        let mut buffer_offsets = vec![0usize; compressed.data.len()];
        let mut out_bits = Vec::with_capacity(expected.len());
        for chunk in &compressed.chunks {
            let chunk_vals = chunk.num_values(vals_in_prev, compressed.num_values);
            vals_in_prev += chunk_vals;
            let buffers = chunk
                .buffer_sizes
                .iter()
                .zip(compressed.data.iter().zip(buffer_offsets.iter_mut()))
                .map(|(sz, (buf, off))| {
                    let start = *off;
                    let end = start + *sz as usize;
                    *off = end;
                    buf.slice_with_length(start, *sz as usize)
                })
                .collect::<Vec<_>>();
            let decoded = decompressor.decompress(buffers, chunk_vals).unwrap();
            let DataBlock::FixedWidth(decoded) = decoded else {
                panic!("expected fixed width")
            };
            if bits == 32 {
                let words = decoded.data.borrow_to_typed_slice::<u32>();
                out_bits.extend(words.as_ref().iter().map(|b| *b as u64));
            } else {
                let words = decoded.data.borrow_to_typed_slice::<u64>();
                out_bits.extend(words.as_ref().iter().copied());
            }
        }
        assert_eq!(out_bits.len(), expected.len());
        for (i, (got, want)) in out_bits.iter().zip(expected.iter()).enumerate() {
            assert_eq!(*got, to_bits(*want), "value mismatch at index {i}");
        }
    }

    #[rstest]
    #[case::full_chunks(4096)]
    #[case::short_chunk(1000)]
    #[case::raw_tail(1025)]
    fn test_round_trip_decimal_f32_uses_alp(#[case] num_values: usize) {
        let mut values = Vec::with_capacity(num_values);
        for i in 0..num_values {
            values.push(((i * 73) % 10000) as f32 / 100.0);
        }
        let encoding = round_trip_f32(&values);
        assert!(matches!(
            encoding.compression.as_ref().unwrap(),
            metadata::compressive_encoding::Compression::Alp(_)
        ));
    }

    #[rstest]
    #[case::full_chunks(4096)]
    #[case::short_chunk(1000)]
    #[case::raw_tail(1025)]
    fn test_round_trip_sensor_f64(#[case] num_values: usize) {
        let mut values = Vec::with_capacity(num_values);
        for i in 0..num_values {
            let v = 20.0 + (i as f64 / 10.0).sin();
            values.push((v * 10.0).round() / 10.0);
        }
        let encoding = round_trip_f64(&values);
        assert!(matches!(
            encoding.compression.as_ref().unwrap(),
            metadata::compressive_encoding::Compression::Alp(_)
        ));
    }

    #[test]
    fn test_round_trip_random_f64_uses_rd() {
        // Random-looking doubles do not survive the base-10 transform; the
        // ALP-RD split must compress them losslessly instead of falling back.
        let mut rng = StdRng::seed_from_u64(0xdead_beef);
        let values: Vec<f64> = (0..2048)
            .map(|_| (rng.random::<f64>() - 0.5) * 2.0)
            .collect();
        let bytes = values
            .iter()
            .flat_map(|v| v.to_bits().to_le_bytes())
            .collect::<Vec<_>>();
        let data = FixedWidthDataBlock {
            data: LanceBuffer::from(bytes),
            bits_per_value: 64,
            num_values: values.len() as u64,
            block_info: BlockInfo::new(),
        };
        let encoder = AlpMiniBlockEncoder::new(64);
        let (compressed, encoding) = encoder
            .compress(
                MiniBlockCompressionContext::new(0, true, true),
                DataBlock::FixedWidth(data),
            )
            .unwrap();
        // Both chunks must carry the RD mode in their headers.
        let mut header_offset = 0usize;
        for chunk in &compressed.chunks {
            let header =
                &compressed.data[1][header_offset..header_offset + chunk.buffer_sizes[1] as usize];
            assert_eq!(header[0], MODE_RD);
            header_offset += chunk.buffer_sizes[1] as usize;
        }
        let stored: usize = compressed.data.iter().map(|b| b.len()).sum();
        assert!(stored < values.len() * 8, "RD should shrink random doubles");
        check_round_trip(compressed, &encoding, &values, |v| v.to_bits());
    }

    #[test]
    fn test_rd_shared_high_bits() {
        // Values sharing an exponent contract to a small dictionary; the right
        // parts are the only varying bits.
        let mut rng = StdRng::seed_from_u64(7);
        let values: Vec<f64> = (0..1024)
            .map(|_| {
                let sign = if rng.random::<bool>() { 1.0 } else { -1.0 };
                sign * rng.random_range(1000.0..1001.0)
            })
            .collect();
        let bytes = values
            .iter()
            .flat_map(|v| v.to_bits().to_le_bytes())
            .collect::<Vec<_>>();
        let data = FixedWidthDataBlock {
            data: LanceBuffer::from(bytes),
            bits_per_value: 64,
            num_values: values.len() as u64,
            block_info: BlockInfo::new(),
        };
        let encoder = AlpMiniBlockEncoder::new(64);
        let (compressed, encoding) = encoder
            .compress(
                MiniBlockCompressionContext::new(0, true, true),
                DataBlock::FixedWidth(data),
            )
            .unwrap();
        check_round_trip(compressed, &encoding, &values, |v| v.to_bits());
    }

    #[test]
    fn test_rd_single_dictionary_entry_round_trip() {
        // A wide drift page that plain ALP cannot transform collapses to a
        // one-entry RD dictionary (all values share their high bits), so every
        // chunk's index stream is empty (index_bits == 0). The decoder must
        // accept that instead of demanding one packed index per value.
        let mut rng = rand::rngs::SmallRng::seed_from_u64(0x05ee_da1b_2026_1023);
        let gauss = |rng: &mut rand::rngs::SmallRng| {
            let u1: f64 = rng.random_range(1e-12..1.0);
            let u2: f64 = rng.random();
            (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
        };
        let values: Vec<f64> = (0..65536)
            .map(|i| 1_000_000.0 + i as f64 * 0.1 + gauss(&mut rng) * 0.01)
            .collect();
        let bytes = values
            .iter()
            .flat_map(|v| v.to_bits().to_le_bytes())
            .collect::<Vec<_>>();
        let data = FixedWidthDataBlock {
            data: LanceBuffer::from(bytes),
            bits_per_value: 64,
            num_values: values.len() as u64,
            block_info: BlockInfo::new(),
        };
        let encoder = AlpMiniBlockEncoder::new(64);
        let (compressed, encoding) = encoder
            .compress(
                MiniBlockCompressionContext::new(0, true, true),
                DataBlock::FixedWidth(data),
            )
            .unwrap();
        // The page must stay RD (not fall back) and carry an empty index stream.
        let mut header_offset = 0usize;
        let mut saw_single_dict = false;
        for chunk in &compressed.chunks {
            let header =
                &compressed.data[1][header_offset..header_offset + chunk.buffer_sizes[1] as usize];
            assert_eq!(header[0], MODE_RD);
            saw_single_dict |= header[2] == 0; // index_bits == 0
            header_offset += chunk.buffer_sizes[1] as usize;
        }
        assert!(saw_single_dict, "expected an index_bits == 0 RD chunk");
        check_round_trip(compressed, &encoding, &values, |v| v.to_bits());
    }

    #[test]
    fn test_rd_header_validation() {
        assert!(parse_rd_header(&[]).is_err());
        assert!(parse_rd_header(&[MODE_RD, 0, 0, 0, 1, 0, 0, 0]).is_err());
        assert!(parse_rd_header(&[MODE_RD, 64, 0, 0, 1, 0, 0, 0]).is_err());
        assert!(parse_rd_header(&[MODE_RD, 8, 0, 0, 0, 0, 0, 0]).is_err());
        let ok = parse_rd_header(&[MODE_RD, 40, 7, 0, 100, 0, 0, 0]).unwrap();
        assert_eq!(ok.d, 40);
        assert_eq!(ok.index_bits, 7);
        assert_eq!(ok.dict_len, 100);
    }

    #[test]
    fn test_round_trip_with_exceptions_f32() {
        let mut values = (0..2048).map(|v| v as f32 / 10.0).collect::<Vec<_>>();
        values[3] = -0.0;
        values[7] = f32::from_bits(0x7FC0_0001);
        values[11] = f32::INFINITY;
        values[13] = f32::NEG_INFINITY;
        values[17] = 1e30;
        round_trip_f32(&values);
    }

    #[test]
    fn test_round_trip_with_exceptions_f64() {
        let mut values = (0..1024).map(|v| v as f64 / 100.0).collect::<Vec<_>>();
        values[2] = -0.0;
        values[5] = f64::from_bits(0x7FF8_0000_0000_0001);
        values[9] = f64::NEG_INFINITY;
        values[13] = 1e308;
        values[17] = f64::MAX;
        round_trip_f64(&values);
    }

    #[test]
    fn test_round_trip_subnormals_and_payloads() {
        let mut state = 0x1234_5678_9abc_def0u64;
        let f64s = (0..1024)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                f64::from_bits(state)
            })
            .collect::<Vec<_>>();
        round_trip_f64(&f64s);

        let state = state as u32;
        let f32s = (0..1024)
            .map(|i| f32::from_bits(state.wrapping_mul(31).wrapping_add(i as u32)))
            .collect::<Vec<_>>();
        round_trip_f32(&f32s);
    }

    #[test]
    fn test_fallback_when_not_beneficial() {
        let mut state = 0xdead_beef_u32;
        let values = (0..4096)
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                f32::from_bits(state)
            })
            .collect::<Vec<_>>();
        let encoding = round_trip_f32(&values);
        assert!(matches!(
            encoding.compression.as_ref().unwrap(),
            metadata::compressive_encoding::Compression::Flat(_)
        ));
    }

    #[test]
    fn test_empty_page() {
        let data = FixedWidthDataBlock {
            data: LanceBuffer::empty(),
            bits_per_value: 32,
            num_values: 0,
            block_info: BlockInfo::new(),
        };
        let encoder = AlpMiniBlockEncoder::new(32);
        let (compressed, encoding) = encoder
            .compress(
                MiniBlockCompressionContext::new(0, true, true),
                DataBlock::FixedWidth(data),
            )
            .unwrap();
        assert_eq!(compressed.data.len(), 4);
        assert!(matches!(
            encoding.compression.as_ref().unwrap(),
            metadata::compressive_encoding::Compression::Alp(_)
        ));
    }

    #[test]
    fn test_alp_rd_single_and_multi_prefix_round_trip() {
        // 1) Single shared high prefix (`index_bits == 0`).
        let mut state = 0x517c_c1b7_2722_0a95_u64;
        let single_prefix: Vec<f64> = (0..2048)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let bits = (0x3FF0_u64 << 48) | (state & ((1u64 << 48) - 1));
                f64::from_bits(bits)
            })
            .collect();
        let enc1 = round_trip_f64(&single_prefix);
        assert!(matches!(
            enc1.compression.as_ref().unwrap(),
            metadata::compressive_encoding::Compression::Alp(_)
        ));

        // 2) 128 distinct 20-bit prefixes with random 44-bit suffixes to stress
        //    the single-sort RD_SWEEP + stack open-addressed dictionary table.
        let multi_prefix: Vec<f64> = (0..2048)
            .map(|i| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let prefix = 0x0003_FE00_u64.wrapping_add((i % 128) as u64);
                let bits = (prefix << 44) | (state & ((1u64 << 44) - 1));
                f64::from_bits(bits)
            })
            .collect();
        let enc2 = round_trip_f64(&multi_prefix);
        assert!(matches!(
            enc2.compression.as_ref().unwrap(),
            metadata::compressive_encoding::Compression::Alp(_)
        ));
    }

    #[cfg(all(feature = "bitpacking", target_arch = "x86_64"))]
    #[test]
    fn test_avx2_transform_matches_scalar_edge_cases() {
        if !CpuFeatures::host().contains(CpuFeatures::AVX2) {
            return;
        }

        // Stress leading exceptions, NaN payloads, signed zeros, subnormals,
        // boundary powers near 2^51 / 2^60, negative ties, and non-4/8 tails.
        let mut f64_vals = vec![
            -0.0_f64,
            f64::NAN,
            f64::from_bits(0x7FF8_1234_5678_9ABC),
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::MIN_POSITIVE,
            -f64::from_bits(1),
            0.0,
            -0.01,
            -0.02,
            0.05,
            12345.67,
            -9876543.21,
            22_517_998_136_852.47, // near 2^51 / 100
            22_517_998_136_852.49, // crosses 2^51 when scaled by 100
            -22_517_998_136_852.49,
            1.0e18,
            std::f64::consts::PI,
        ];
        for i in 0..77 {
            f64_vals.push(((i as i64 - 38) as f64) * 0.01);
        }
        let words64: Vec<u64> = f64_vals.iter().map(|v| v.to_bits()).collect();

        for params in [
            AlpParams {
                e: 2,
                f: 0,
                use_div: false,
            },
            AlpParams {
                e: 2,
                f: 0,
                use_div: true,
            },
            AlpParams {
                e: 4,
                f: 2,
                use_div: false,
            },
        ] {
            let mut enc_scalar = vec![0i64; words64.len()];
            let mut pos_scalar = Vec::new();
            let mut bits_scalar = Vec::new();
            let first_scalar = transform_chunk_f64_scalar(
                &words64,
                params,
                &mut enc_scalar,
                &mut pos_scalar,
                &mut bits_scalar,
            );

            let mut enc_avx2 = vec![0i64; words64.len()];
            let mut pos_avx2 = Vec::new();
            let mut bits_avx2 = Vec::new();
            // SAFETY: checked `CpuFeatures::host().contains(CpuFeatures::AVX2)` above.
            let first_avx2 = unsafe {
                transform_chunk_f64_avx2(
                    &words64,
                    params,
                    &mut enc_avx2,
                    &mut pos_avx2,
                    &mut bits_avx2,
                )
            };

            assert_eq!(first_avx2, first_scalar);
            assert_eq!(pos_avx2, pos_scalar);
            assert_eq!(bits_avx2, bits_scalar);
            assert_eq!(enc_avx2, enc_scalar);
        }

        let mut f32_vals = vec![
            -0.0_f32,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::MIN_POSITIVE,
            0.0,
            -0.25,
            12.34,
            -56.78,
            10_737_418.0, // near 2^30 / 100
            20_000_000.0, // crosses 2^30 when scaled by 100
            std::f32::consts::E,
        ];
        for i in 0..69 {
            f32_vals.push(((i - 34) as f32) * 0.01);
        }
        let words32: Vec<u32> = f32_vals.iter().map(|v| v.to_bits()).collect();

        for params in [
            AlpParams {
                e: 2,
                f: 0,
                use_div: false,
            },
            AlpParams {
                e: 2,
                f: 0,
                use_div: true,
            },
        ] {
            let mut enc_scalar = vec![0i32; words32.len()];
            let mut pos_scalar = Vec::new();
            let mut bits_scalar = Vec::new();
            let first_scalar = transform_chunk_f32_scalar(
                &words32,
                params,
                &mut enc_scalar,
                &mut pos_scalar,
                &mut bits_scalar,
            );

            let mut enc_avx2 = vec![0i32; words32.len()];
            let mut pos_avx2 = Vec::new();
            let mut bits_avx2 = Vec::new();
            // SAFETY: checked `CpuFeatures::host().contains(CpuFeatures::AVX2)` above.
            let first_avx2 = unsafe {
                transform_chunk_f32_avx2(
                    &words32,
                    params,
                    &mut enc_avx2,
                    &mut pos_avx2,
                    &mut bits_avx2,
                )
            };

            assert_eq!(first_avx2, first_scalar);
            assert_eq!(pos_avx2, pos_scalar);
            assert_eq!(bits_avx2, bits_scalar);
            assert_eq!(enc_avx2, enc_scalar);
        }
    }

    #[cfg(all(
        feature = "bitpacking",
        target_arch = "aarch64",
        target_endian = "little"
    ))]
    #[test]
    fn test_neon_transform_matches_scalar_edge_cases() {
        let mut f64_vals = vec![
            -0.0_f64,
            f64::NAN,
            -f64::NAN,
            f64::from_bits(0x7FF8_1234_5678_9ABC),
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::MIN_POSITIVE,
            f64::from_bits(1),
            -f64::from_bits(1),
            0.0,
            -2.5,
            -1.5,
            -0.5,
            0.5,
            1.5,
            2.5,
            -0.01,
            -0.02,
            0.05,
            12345.67,
            -9876543.21,
            (1i64 << 52) as f64,
            (1i64 << 53) as f64,
            (1i64 << 62) as f64,
            -(1i64 << 62) as f64,
            9_223_372_036_854_774_784.0,  // largest f64 < 2^63
            -9_223_372_036_854_774_784.0, // smallest f64 > -2^63
            9_223_372_036_854_775_808.0,  // exactly 2^63 (out of range)
            -9_223_372_036_854_775_808.0, // exactly -2^63 (i64::MIN, out of range for strict < 2^63)
            1.0e18,
            1.0e-10,
            f64::MAX,
            f64::MIN,
            std::f64::consts::PI,
        ];
        for i in 0..77 {
            f64_vals.push(((i as i64 - 38) as f64) * 0.01);
        }
        let all_words64: Vec<u64> = f64_vals.iter().map(|v| v.to_bits()).collect();
        let all_exc64: Vec<u64> = vec![
            f64::NAN.to_bits(),
            f64::INFINITY.to_bits(),
            (-0.0_f64).to_bits(),
            std::f64::consts::PI.to_bits(),
            f64::NEG_INFINITY.to_bits(),
        ];
        let clean64: Vec<u64> = (0..19).map(|i| ((i - 9) as f64 * 0.01).to_bits()).collect();
        let empty64: Vec<u64> = Vec::new();
        let tail1_64 = &clean64[..1];
        let tail3_64 = &clean64[..3];

        for words64 in [
            empty64.as_slice(),
            tail1_64,
            tail3_64,
            clean64.as_slice(),
            all_exc64.as_slice(),
            all_words64.as_slice(),
        ] {
            for params in [
                AlpParams {
                    e: 0,
                    f: 0,
                    use_div: false,
                },
                AlpParams {
                    e: 2,
                    f: 0,
                    use_div: false,
                },
                AlpParams {
                    e: 2,
                    f: 0,
                    use_div: true,
                },
                AlpParams {
                    e: 4,
                    f: 2,
                    use_div: false,
                },
            ] {
                let mut enc_scalar = vec![0i64; words64.len()];
                let mut pos_scalar = Vec::new();
                let mut bits_scalar = Vec::new();
                let first_scalar = transform_chunk_f64_scalar(
                    words64,
                    params,
                    &mut enc_scalar,
                    &mut pos_scalar,
                    &mut bits_scalar,
                );

                let mut enc_neon = vec![0i64; words64.len()];
                let mut pos_neon = Vec::new();
                let mut bits_neon = Vec::new();
                let first_neon = transform_chunk_f64_neon(
                    words64,
                    params,
                    &mut enc_neon,
                    &mut pos_neon,
                    &mut bits_neon,
                );

                assert_eq!(first_neon, first_scalar);
                assert_eq!(pos_neon, pos_scalar);
                assert_eq!(bits_neon, bits_scalar);
                assert_eq!(enc_neon, enc_scalar);
            }
        }

        let mut f32_vals = vec![
            -0.0_f32,
            f32::NAN,
            -f32::NAN,
            f32::from_bits(0x7FC0_1234),
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::MIN_POSITIVE,
            f32::from_bits(1),
            -f32::from_bits(1),
            0.0,
            -2.5,
            -1.5,
            -0.5,
            0.5,
            1.5,
            2.5,
            -0.25,
            12.34,
            -56.78,
            10_737_418.0, // near 2^30 / 100
            20_000_000.0, // crosses 2^30 when scaled by 100
            (1i32 << 24) as f32,
            (1i32 << 30) as f32,
            -(1i32 << 30) as f32,
            i32::MAX as f32,
            i32::MIN as f32,
            f32::MAX,
            f32::MIN,
            1.0e-10,
            std::f32::consts::E,
        ];
        for i in 0..69 {
            f32_vals.push(((i - 34) as f32) * 0.01);
        }
        let all_words32: Vec<u32> = f32_vals.iter().map(|v| v.to_bits()).collect();
        let all_exc32: Vec<u32> = vec![
            f32::NAN.to_bits(),
            f32::INFINITY.to_bits(),
            (-0.0_f32).to_bits(),
            std::f32::consts::E.to_bits(),
            f32::NEG_INFINITY.to_bits(),
        ];
        let clean32: Vec<u32> = (0..19).map(|i| ((i - 9) as f32 * 0.01).to_bits()).collect();
        let empty32: Vec<u32> = Vec::new();

        for words32 in [
            empty32.as_slice(),
            &clean32[..1],
            &clean32[..2],
            &clean32[..3],
            clean32.as_slice(),
            all_exc32.as_slice(),
            all_words32.as_slice(),
        ] {
            for params in [
                AlpParams {
                    e: 0,
                    f: 0,
                    use_div: false,
                },
                AlpParams {
                    e: 2,
                    f: 0,
                    use_div: false,
                },
                AlpParams {
                    e: 2,
                    f: 0,
                    use_div: true,
                },
                AlpParams {
                    e: 4,
                    f: 2,
                    use_div: false,
                },
            ] {
                let mut enc_scalar = vec![0i32; words32.len()];
                let mut pos_scalar = Vec::new();
                let mut bits_scalar = Vec::new();
                let first_scalar = transform_chunk_f32_scalar(
                    words32,
                    params,
                    &mut enc_scalar,
                    &mut pos_scalar,
                    &mut bits_scalar,
                );

                let mut enc_neon = vec![0i32; words32.len()];
                let mut pos_neon = Vec::new();
                let mut bits_neon = Vec::new();
                let first_neon = transform_chunk_f32_neon(
                    words32,
                    params,
                    &mut enc_neon,
                    &mut pos_neon,
                    &mut bits_neon,
                );

                assert_eq!(first_neon, first_scalar);
                assert_eq!(pos_neon, pos_scalar);
                assert_eq!(bits_neon, bits_scalar);
                assert_eq!(enc_neon, enc_scalar);
            }
        }

        // Verify the NEON fast path specifically rounds exact half-integers with
        // ties-to-even (not ties-away-from-zero) when all 4 lanes round-trip:
        // for `(e, f) = (4, 1)`, `f32::from_bits(0x4601_d115)` scales to
        // `8_308_270.5`, and both adjacent integers reconstruct identically.
        let half_tie_words = [0x4601_d115_u32; 4];
        let half_tie_params = AlpParams {
            e: 4,
            f: 1,
            use_div: false,
        };
        let mut enc_tie_neon = [0i32; 4];
        let mut pos_tie_neon = Vec::new();
        let mut bits_tie_neon = Vec::new();
        let first_tie_neon = transform_chunk_f32_neon(
            &half_tie_words,
            half_tie_params,
            &mut enc_tie_neon,
            &mut pos_tie_neon,
            &mut bits_tie_neon,
        );
        assert_eq!(first_tie_neon, Some(8_308_270));
        assert!(pos_tie_neon.is_empty());
        assert!(bits_tie_neon.is_empty());
        assert_eq!(enc_tie_neon, [8_308_270; 4]);

        // Verify scaled f32 values in [2^30, 2^31) stay valid and lossless.
        let high_range_words: [u32; 4] = [
            134_217_728.0_f32.to_bits(),
            (134_217_728.0_f32 + 64.0).to_bits(),
            (134_217_728.0_f32 + 128.0).to_bits(),
            (134_217_728.0_f32 + 192.0).to_bits(),
        ];
        let high_range_params = AlpParams {
            e: 1,
            f: 0,
            use_div: false,
        };
        let mut enc_high_neon = [0i32; 4];
        let mut pos_high_neon = Vec::new();
        let mut bits_high_neon = Vec::new();
        let first_high_neon = transform_chunk_f32_neon(
            &high_range_words,
            high_range_params,
            &mut enc_high_neon,
            &mut pos_high_neon,
            &mut bits_high_neon,
        );
        assert_eq!(first_high_neon, Some(1_342_177_280));
        assert!(pos_high_neon.is_empty());
        assert!(bits_high_neon.is_empty());
        assert_eq!(
            enc_high_neon,
            [1_342_177_280, 1_342_177_920, 1_342_178_560, 1_342_179_200]
        );
    }

    fn encode_single_alp_chunk(
        bits_per_value: u64,
        raw_bytes: Vec<u8>,
        num_values: u64,
    ) -> (AlpMiniBlockDecompressor, Vec<LanceBuffer>) {
        let encoder = AlpMiniBlockEncoder::new(bits_per_value);
        let fw = FixedWidthDataBlock {
            data: LanceBuffer::from(raw_bytes),
            bits_per_value,
            num_values,
            block_info: BlockInfo::new(),
        };
        let (compressed, desc) = encoder
            .try_compress_rows(&fw, 1, num_values as usize)
            .unwrap()
            .expect("expected ALP compression");
        let metadata::compressive_encoding::Compression::Alp(alp_desc) =
            desc.compression.expect("expected ALP compression")
        else {
            panic!("expected ALP compression");
        };
        assert_eq!(compressed.chunks.len(), 1, "expected single ALP chunk");
        let chunk = &compressed.chunks[0];
        let bufs: Vec<LanceBuffer> = chunk
            .buffer_sizes
            .iter()
            .zip(compressed.data.iter())
            .map(|(&sz, buf)| buf.slice_with_length(0, sz as usize))
            .collect();
        let decoder = AlpMiniBlockDecompressor::from_description(&alp_desc).unwrap();
        (decoder, bufs)
    }

    fn shift_unaligned(bufs: &[LanceBuffer]) -> Vec<LanceBuffer> {
        bufs.iter()
            .map(|b| {
                let mut shifted = Vec::with_capacity(b.len() + 1);
                shifted.push(0xA5);
                shifted.extend_from_slice(b.as_ref());
                LanceBuffer::from(shifted).slice_with_length(1, b.len())
            })
            .collect()
    }

    fn assert_range_and_single_parity(
        decoder: &AlpMiniBlockDecompressor,
        bufs: &[LanceBuffer],
        num_values: u64,
        ranges: &[Range<u64>],
        single_indices: &[u64],
    ) {
        assert!(decoder.allocates_output());
        let width = (decoder.bits_per_value / 8) as usize;
        let full = match decoder.decompress(bufs.to_vec(), num_values).unwrap() {
            DataBlock::FixedWidth(fw) => fw,
            other => panic!("expected FixedWidth, got {other:?}"),
        };
        assert_eq!(full.num_values, num_values);
        assert_eq!(full.bits_per_value, decoder.bits_per_value);
        let full_bytes = full.data.as_ref();

        for test_bufs in [bufs.to_vec(), shift_unaligned(bufs)] {
            for range in ranges {
                let got = match decoder
                    .decompress_range(test_bufs.clone(), num_values, range.clone())
                    .unwrap()
                {
                    DataBlock::FixedWidth(fw) => fw,
                    other => panic!("expected FixedWidth, got {other:?}"),
                };
                let expected_len = range.end - range.start;
                assert_eq!(got.num_values, expected_len);
                assert_eq!(got.bits_per_value, decoder.bits_per_value);
                let byte_start = range.start as usize * width;
                let byte_end = range.end as usize * width;
                assert_eq!(
                    got.data.as_ref(),
                    &full_bytes[byte_start..byte_end],
                    "range mismatch for {range:?} (n={num_values})"
                );
            }

            let refs: Vec<&[u8]> = test_bufs.iter().map(AsRef::as_ref).collect();
            let mut single = vec![0u8; width];
            for &idx in single_indices {
                decoder
                    .decompress_single_fixed(&refs, num_values, idx, &mut single)
                    .expect("ALP must support decompress_single_fixed")
                    .unwrap();
                let off = idx as usize * width;
                assert_eq!(
                    single.as_slice(),
                    &full_bytes[off..off + width],
                    "single mismatch at row {idx} (n={num_values})"
                );
            }
        }
    }

    #[test]
    fn test_alp_decompress_range_and_single_fixed_all_modes() {
        // 1. f32 FOR (multiply & divide) with exceptions, NaN payloads, -0.0, subnormals.
        let n_multi = 2500usize;
        let mut f32_for: Vec<f32> = (0..n_multi)
            .map(|i| ((i * 73) % 10_000) as f32 / 100.0)
            .collect();
        f32_for[0] = -0.0;
        f32_for[17] = f32::from_bits(0x7FC0_1234);
        f32_for[1023] = f32::from_bits(1); // subnormal
        f32_for[1024] = f32::INFINITY;
        f32_for[2048] = f32::NEG_INFINITY;
        f32_for[n_multi - 1] = f32::from_bits(0x7FC0_BEEF);

        let f32_for_bytes: Vec<u8> = f32_for
            .iter()
            .flat_map(|v| v.to_bits().to_le_bytes())
            .collect();
        let (dec, bufs) = encode_single_alp_chunk(32, f32_for_bytes, n_multi as u64);
        assert_eq!(bufs[1][0] & (MODE_DELTA | MODE_RD), 0);

        let multi_ranges = vec![
            0..0,
            17..17,
            2500..2500,
            0..1,
            17..18,
            1023..1024,
            1024..1025,
            2499..2500,
            0..16,
            10..26,
            1020..1030,
            1023..1026,
            1024..1026,
            1024..2048,
            2040..2060,
            2480..2500,
            500..2200,
            0..2500,
        ];
        let multi_singles = vec![
            0, 1, 17, 63, 64, 512, 1022, 1023, 1024, 1025, 2047, 2048, 2499,
        ];
        assert_range_and_single_parity(&dec, &bufs, n_multi as u64, &multi_ranges, &multi_singles);

        // 2. f64 DELTA with exceptions spanning multiple FastLanes blocks.
        let mut f64_delta: Vec<f64> = (0..n_multi)
            .map(|i| (10_000 + (i as i64) * 3 + ((i % 7) as i64)) as f64 / 100.0)
            .collect();
        f64_delta[0] = -0.0;
        f64_delta[1023] = f64::from_bits(0x7FF8_0000_0000_0042);
        f64_delta[1024] = f64::from_bits(1);
        f64_delta[2049] = f64::INFINITY;
        let f64_delta_bytes: Vec<u8> = f64_delta
            .iter()
            .flat_map(|v| v.to_bits().to_le_bytes())
            .collect();
        let (dec, bufs) = encode_single_alp_chunk(64, f64_delta_bytes, n_multi as u64);
        assert_ne!(bufs[1][0] & MODE_DELTA, 0);
        assert_range_and_single_parity(&dec, &bufs, n_multi as u64, &multi_ranges, &multi_singles);

        // 3. f32 DELTA multi-block with exceptions.
        let mut f32_delta: Vec<f32> = (0..n_multi)
            .map(|i| (1_000 + (i as i32) * 2 + (i % 5) as i32) as f32 / 10.0)
            .collect();
        f32_delta[1024] = f32::from_bits(0x7FC0_0077);
        let f32_delta_bytes: Vec<u8> = f32_delta
            .iter()
            .flat_map(|v| v.to_bits().to_le_bytes())
            .collect();
        let (dec, bufs) = encode_single_alp_chunk(32, f32_delta_bytes, n_multi as u64);
        assert_ne!(bufs[1][0] & MODE_DELTA, 0);
        assert_range_and_single_parity(&dec, &bufs, n_multi as u64, &multi_ranges, &multi_singles);

        // 4. f64 FOR multi-block with exceptions.
        let mut f64_for: Vec<f64> = (0..n_multi)
            .map(|i| ((i * 97) % 10_000) as f64 / 100.0)
            .collect();
        f64_for[1023] = f64::from_bits(0x7FF8_1234_5678_9ABC);
        let f64_for_bytes: Vec<u8> = f64_for
            .iter()
            .flat_map(|v| v.to_bits().to_le_bytes())
            .collect();
        let (dec, bufs) = encode_single_alp_chunk(64, f64_for_bytes, n_multi as u64);
        assert_eq!(bufs[1][0] & (MODE_DELTA | MODE_RD), 0);
        assert_range_and_single_parity(&dec, &bufs, n_multi as u64, &multi_ranges, &multi_singles);

        // 5. f64 ALP-RD multi-prefix (index_bits > 0) multi-block (fits within MAX_MINIBLOCK_BYTES).
        let n_rd = 1100usize;
        let rd_ranges = vec![
            0..0,
            17..17,
            1100..1100,
            0..1,
            17..18,
            1023..1024,
            1024..1025,
            1099..1100,
            0..16,
            10..26,
            1020..1030,
            1023..1026,
            1024..1026,
            1024..1100,
            500..1080,
            0..1100,
        ];
        let rd_singles = vec![0, 1, 17, 63, 64, 512, 1022, 1023, 1024, 1025, 1099];
        let mut state = 0x517c_c1b7_2722_0a95_u64;
        let prefixes = [
            1000.0_f64.to_bits() & !((1u64 << 32) - 1),
            (-1000.0_f64).to_bits() & !((1u64 << 32) - 1),
            2048.0_f64.to_bits() & !((1u64 << 32) - 1),
            (-2048.0_f64).to_bits() & !((1u64 << 32) - 1),
        ];
        let f64_rd: Vec<f64> = (0..n_rd)
            .map(|i| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let low = (state ^ (i as u64)) & ((1u64 << 32) - 1);
                f64::from_bits(prefixes[i % prefixes.len()] | low)
            })
            .collect();
        let f64_rd_bytes: Vec<u8> = f64_rd
            .iter()
            .flat_map(|v| v.to_bits().to_le_bytes())
            .collect();
        let (dec, bufs) = encode_single_alp_chunk(64, f64_rd_bytes, n_rd as u64);
        assert_eq!(bufs[1][0], MODE_RD);
        assert!(bufs[1][2] > 0, "expected multi-prefix ALP-RD");
        assert_range_and_single_parity(&dec, &bufs, n_rd as u64, &rd_ranges, &rd_singles);

        // 6. f64 ALP-RD single-prefix (index_bits == 0) multi-block.
        let base_high = 1e18_f64.to_bits() & !((1u64 << 32) - 1);
        let f64_rd_single: Vec<f64> = (0..n_rd)
            .map(|i| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let low = (state ^ (i as u64)) & ((1u64 << 32) - 1);
                f64::from_bits(base_high | low)
            })
            .collect();
        let f64_rd_single_bytes: Vec<u8> = f64_rd_single
            .iter()
            .flat_map(|v| v.to_bits().to_le_bytes())
            .collect();
        let (dec, bufs) = encode_single_alp_chunk(64, f64_rd_single_bytes, n_rd as u64);
        assert_eq!(bufs[1][0], MODE_RD);
        assert_eq!(bufs[1][2], 0, "expected single-prefix ALP-RD");
        assert_range_and_single_parity(&dec, &bufs, n_rd as u64, &rd_ranges, &rd_singles);
    }

    #[test]
    fn test_alp_decompress_range_synthetic_edge_cases() {
        // Synthetic chunks covering zero-width with raw tail vs padded tail,
        // duplicate/unsorted exceptions (last-wins), n == 1, n == 0, and n > u16::MAX.
        for bits in [32u64, 64u64] {
            let dec = AlpMiniBlockDecompressor::from_description(&metadata::Alp {
                bits_per_value: bits as u32,
            })
            .unwrap();
            let value_bytes = (bits / 8) as usize;

            // A. bit_width == 0 with raw tail (non-zero tail offsets) for both FOR and DELTA.
            let n = 1030u64;
            for mode in [0u8, MODE_DIV, MODE_DELTA, MODE_DELTA | MODE_DIV] {
                let is_delta = mode & MODE_DELTA != 0;
                let offset_count = if is_delta { n - 1 } else { n };
                let tail_items = (offset_count as usize) % FASTLANES_BLOCK_LEN;
                let mut raw_tail = Vec::with_capacity(tail_items * value_bytes);
                for j in 0..tail_items {
                    let v = (j as u64 + 1) * 3;
                    if bits == 32 {
                        raw_tail.extend_from_slice(&(v as u32).to_le_bytes());
                    } else {
                        raw_tail.extend_from_slice(&v.to_le_bytes());
                    }
                }
                let mut header = vec![mode, 2, 0, 0]; // e=2, f=0, bit_width=0
                if bits == 32 {
                    header.extend_from_slice(&100i32.to_le_bytes());
                    if is_delta {
                        header.extend_from_slice(&5i32.to_le_bytes());
                    }
                } else {
                    header.extend_from_slice(&100i64.to_le_bytes());
                    if is_delta {
                        header.extend_from_slice(&5i64.to_le_bytes());
                    }
                }
                // Unsorted + duplicate exception positions: pos 1025 appears twice (last wins).
                let exc_pos: Vec<u8> = [1025u16, 10, 1025u16, 1029u16]
                    .into_iter()
                    .flat_map(u16::to_le_bytes)
                    .collect();
                let mut exc_bits = Vec::new();
                for k in 0..4u64 {
                    if bits == 32 {
                        exc_bits.extend_from_slice(&(0x7FC0_0001u32 + k as u32).to_le_bytes());
                    } else {
                        exc_bits.extend_from_slice(&(0x7FF8_0000_0000_0001u64 + k).to_le_bytes());
                    }
                }
                let bufs = vec![
                    LanceBuffer::from(raw_tail),
                    LanceBuffer::from(header.clone()),
                    LanceBuffer::from(exc_pos.clone()),
                    LanceBuffer::from(exc_bits.clone()),
                ];
                let ranges = vec![
                    0..0,
                    0..1,
                    10..11,
                    0..20,
                    1020..1024,
                    1020..1025,
                    1020..1028,
                    1024..1026,
                    1025..1030,
                    1026..1029,
                    0..n,
                ];
                let singles = vec![0, 10, 500, 1023, 1024, 1025, 1026, 1029];
                assert_range_and_single_parity(&dec, &bufs, n, &ranges, &singles);

                // Also test padded tail (0 bytes for bit_width == 0).
                let padded_bufs = vec![
                    LanceBuffer::empty(),
                    LanceBuffer::from(header),
                    LanceBuffer::from(exc_pos),
                    LanceBuffer::from(exc_bits),
                ];
                assert_range_and_single_parity(&dec, &padded_bufs, n, &ranges, &singles);
            }

            // B. Padded-tail non-zero bit_width (n = 50, padded 1024-value FastLanes block).
            let n_small = 50u64;
            for mode in [0u8, MODE_DELTA] {
                let is_delta = mode & MODE_DELTA != 0;
                let offset_count = if is_delta { n_small - 1 } else { n_small } as usize;
                let padded_payload = packed_zeros(offset_count, bits, 4, true);
                let mut header = vec![mode, 2, 0, 4];
                if bits == 32 {
                    header.extend_from_slice(&42i32.to_le_bytes());
                    if is_delta {
                        header.extend_from_slice(&3i32.to_le_bytes());
                    }
                } else {
                    header.extend_from_slice(&42i64.to_le_bytes());
                    if is_delta {
                        header.extend_from_slice(&3i64.to_le_bytes());
                    }
                }
                let bufs = vec![
                    padded_payload,
                    LanceBuffer::from(header),
                    LanceBuffer::empty(),
                    LanceBuffer::empty(),
                ];
                assert_range_and_single_parity(
                    &dec,
                    &bufs,
                    n_small,
                    &[0..0, 0..1, 10..20, 45..50, 0..50],
                    &[0, 1, 25, 49],
                );
            }

            // C. n == 1 (FOR & DELTA) and n == 0.
            let empty_out = dec.decompress_range(vec![], 0, 0..0).unwrap();
            assert_eq!(empty_out.num_values(), 0);
            for mode in [0u8, MODE_DELTA] {
                let is_delta = mode & MODE_DELTA != 0;
                let packed = if is_delta {
                    LanceBuffer::empty()
                } else if bits == 32 {
                    LanceBuffer::from(7u32.to_le_bytes().to_vec())
                } else {
                    LanceBuffer::from(7u64.to_le_bytes().to_vec())
                };
                let mut header = vec![mode, 1, 0, 4];
                if bits == 32 {
                    header.extend_from_slice(&10i32.to_le_bytes());
                    if is_delta {
                        header.extend_from_slice(&2i32.to_le_bytes());
                    }
                } else {
                    header.extend_from_slice(&10i64.to_le_bytes());
                    if is_delta {
                        header.extend_from_slice(&2i64.to_le_bytes());
                    }
                }
                let bufs = vec![
                    packed,
                    LanceBuffer::from(header),
                    LanceBuffer::empty(),
                    LanceBuffer::empty(),
                ];
                assert_range_and_single_parity(&dec, &bufs, 1, &[0..0, 1..1, 0..1], &[0]);
            }

            // D. n > u16::MAX (65,537) zero-width chunk exercises the > u16::MAX exception path.
            let n_huge = u16::MAX as u64 + 2;
            let mut header = vec![0u8, 2, 0, 0];
            if bits == 32 {
                header.extend_from_slice(&123i32.to_le_bytes());
            } else {
                header.extend_from_slice(&123i64.to_le_bytes());
            }
            let exc_pos: Vec<u8> = [0u16, u16::MAX]
                .into_iter()
                .flat_map(u16::to_le_bytes)
                .collect();
            let exc_bits = vec![0x7Fu8; 2 * value_bytes];
            let bufs = vec![
                LanceBuffer::empty(),
                LanceBuffer::from(header),
                LanceBuffer::from(exc_pos),
                LanceBuffer::from(exc_bits),
            ];
            assert_range_and_single_parity(
                &dec,
                &bufs,
                n_huge,
                &[0..2, 65534..65537, 65536..65537, 65536..65536],
                &[0, 100, u16::MAX as u64, u16::MAX as u64 + 1],
            );
        }

        // E. Padded-tail ALP-RD (n = 10) verifies exact-capacity shrink and range parity.
        let rd_dec =
            AlpMiniBlockDecompressor::from_description(&metadata::Alp { bits_per_value: 64 })
                .unwrap();
        let n_rd = 10u64;
        let rd_header = vec![MODE_RD, 16, 1, 0, 2, 0, 0, 0];
        let mut dict = Vec::new();
        dict.extend_from_slice(&(0x4024_0000_0000_0000u64).to_le_bytes());
        dict.extend_from_slice(&(0xC024_0000_0000_0000u64).to_le_bytes());
        let bufs = vec![
            packed_zeros(n_rd as usize, 64, 16, true),
            LanceBuffer::from(rd_header),
            LanceBuffer::from(dict),
            packed_zeros(n_rd as usize, 64, 1, true),
        ];
        assert_range_and_single_parity(
            &rd_dec,
            &bufs,
            n_rd,
            &[0..0, 0..1, 3..8, 0..10],
            &[0, 5, 9],
        );
        // Verify `allocates_output()` exact-capacity contract (no 8 KiB padded tail retained).
        let DataBlock::FixedWidth(full_rd) = rd_dec.decompress(bufs.clone(), n_rd).unwrap() else {
            panic!("expected FixedWidth");
        };
        assert_eq!(full_rd.data.into_buffer().capacity(), n_rd as usize * 8);
        let DataBlock::FixedWidth(sub_rd) = rd_dec.decompress_range(bufs, n_rd, 3..8).unwrap()
        else {
            panic!("expected FixedWidth");
        };
        assert_eq!(sub_rd.data.into_buffer().capacity(), 5 * 8);
    }

    #[test]
    fn test_alp_decompress_range_and_single_fixed_corrupt_inputs() {
        let dec32 =
            AlpMiniBlockDecompressor::from_description(&metadata::Alp { bits_per_value: 32 })
                .unwrap();
        let dec64 =
            AlpMiniBlockDecompressor::from_description(&metadata::Alp { bits_per_value: 64 })
                .unwrap();

        let vals: Vec<f32> = (0..64).map(|i| i as f32 / 10.0).collect();
        let raw: Vec<u8> = vals
            .iter()
            .flat_map(|v| v.to_bits().to_le_bytes())
            .collect();
        let (dec, bufs) = encode_single_alp_chunk(32, raw, 64);
        let refs: Vec<&[u8]> = bufs.iter().map(AsRef::as_ref).collect();

        // Out-of-bounds / inverted ranges.
        #[allow(clippy::reversed_empty_ranges)]
        let bad_ranges = [10..5, 0..65, 64..65, 65..65];
        for bad in bad_ranges {
            assert!(dec.decompress_range(bufs.clone(), 64, bad).is_err());
        }
        assert!(dec32.decompress_range(vec![], 0, 0..1).is_err());

        // Single-fixed OOB row_idx, wrong output width, wrong buffer count.
        let mut out4 = [0u8; 4];
        let mut out8 = [0u8; 8];
        assert!(
            dec.decompress_single_fixed(&refs, 64, 64, &mut out4)
                .unwrap()
                .is_err()
        );
        assert!(
            dec.decompress_single_fixed(&refs, 0, 0, &mut out4)
                .unwrap()
                .is_err()
        );
        assert!(
            dec.decompress_single_fixed(&refs, 64, 0, &mut out8)
                .unwrap()
                .is_err()
        );
        assert!(
            dec.decompress_single_fixed(&refs[..3], 64, 0, &mut out4)
                .unwrap()
                .is_err()
        );
        assert!(dec.decompress_range(bufs[..3].to_vec(), 64, 0..1).is_err());

        // Out-of-bounds exception position must fail on non-empty range, empty range, and single.
        let mut bad_exc_bufs = bufs.clone();
        bad_exc_bufs[2] = LanceBuffer::from(64u16.to_le_bytes().to_vec());
        bad_exc_bufs[3] = LanceBuffer::from(0u32.to_le_bytes().to_vec());
        let bad_exc_refs: Vec<&[u8]> = bad_exc_bufs.iter().map(AsRef::as_ref).collect();
        assert!(
            dec.decompress_range(bad_exc_bufs.clone(), 64, 0..1)
                .is_err()
        );
        assert!(
            dec.decompress_range(bad_exc_bufs.clone(), 64, 5..5)
                .is_err()
        );
        assert!(
            dec.decompress_single_fixed(&bad_exc_refs, 64, 0, &mut out4)
                .unwrap()
                .is_err()
        );

        // Unaligned exception positions / mismatched exception values length.
        let mut odd_exc_bufs = bufs.clone();
        odd_exc_bufs[2] = LanceBuffer::from(vec![0u8; 3]);
        assert!(dec.decompress_range(odd_exc_bufs, 64, 0..1).is_err());

        // ALP-RD OOB dictionary index must error on both range and single-fixed.
        let rd_header = vec![MODE_RD, 16, 2, 0, 2, 0, 0, 0]; // dict_len=2, index_bits=2 allows idx=3
        let dict = vec![0u8; 16];
        let mut bad_indices = Vec::new();
        bad_indices.extend_from_slice(&0u64.to_le_bytes());
        bad_indices.extend_from_slice(&3u64.to_le_bytes()); // OOB!
        let rd_bufs = vec![
            LanceBuffer::from(vec![0u8; 16]),
            LanceBuffer::from(rd_header),
            LanceBuffer::from(dict),
            LanceBuffer::from(bad_indices),
        ];
        let rd_refs: Vec<&[u8]> = rd_bufs.iter().map(AsRef::as_ref).collect();
        assert!(dec64.decompress_range(rd_bufs.clone(), 2, 1..2).is_err());
        assert!(
            dec64
                .decompress_single_fixed(&rd_refs, 2, 1, &mut out8)
                .unwrap()
                .is_err()
        );
        // Valid index 0 succeeds without touching OOB index 1 on single/range(0..1).
        assert!(dec64.decompress_range(rd_bufs.clone(), 2, 0..1).is_ok());
        assert!(
            dec64
                .decompress_single_fixed(&rd_refs, 2, 0, &mut out8)
                .unwrap()
                .is_ok()
        );

        // Deterministic full-chunk output byte-size overflow must fail even on 1-row reads.
        let zero_hdr_f64 = vec![MODE_DIV, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let huge_n = (isize::MAX as u64 / 8) + 1;
        let huge_bufs = vec![
            LanceBuffer::empty(),
            LanceBuffer::from(zero_hdr_f64),
            LanceBuffer::empty(),
            LanceBuffer::empty(),
        ];
        let huge_refs: Vec<&[u8]> = huge_bufs.iter().map(AsRef::as_ref).collect();
        assert!(
            dec64
                .decompress_range(huge_bufs.clone(), huge_n, 0..1)
                .is_err()
        );
        assert!(
            dec64
                .decompress_single_fixed(&huge_refs, huge_n, 0, &mut out8)
                .unwrap()
                .is_err()
        );
        let overflow_n = u64::MAX / 4;
        assert!(
            dec64
                .decompress_range(huge_bufs.clone(), overflow_n, 0..1)
                .is_err()
        );
        assert!(
            dec64
                .decompress_single_fixed(&huge_refs, overflow_n, 0, &mut out8)
                .unwrap()
                .is_err()
        );
    }
}
