// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Frame-of-reference and delta bitpacking for Lance 2.3 integer mini-blocks.

use std::{
    borrow::Cow,
    cell::RefCell,
    mem::{size_of, size_of_val},
    ops::Range,
    sync::Arc,
};

use arrow_array::{cast::AsArray, types::UInt64Type};
use arrow_buffer::{ArrowNativeType, ScalarBuffer};
use arrow_schema::DataType;
use bytemuck::Pod;
use futures::{FutureExt, future::BoxFuture};
use lance_bitpacking::BitPackingUninit;
use lance_core::{Error, Result, utils::tokio::spawn_cpu};
use num_traits::{PrimInt, WrappingAdd, WrappingSub};
use prost::Message;

use crate::buffer::LanceBuffer;
use crate::compression::MiniBlockDecompressor;
use crate::data::{BlockInfo, DataBlock, FixedWidthDataBlock};
use crate::encoder::DEFAULT_PAGE_BUFFER_ALIGNMENT;
use crate::encodings::logical::primitive::miniblock::{
    MAX_MINIBLOCK_BYTES, MAX_MINIBLOCK_VALUES, MiniBlockChunk, MiniBlockCompressed,
    MiniBlockCompressionContext, MiniBlockCompressor, MiniBlockLevelSizer, MiniBlockLevelSizes,
    uniform_chunk_counts,
};
use crate::encodings::physical::{bitpacking::InlineBitpacking, checked_fixed_values};
use crate::format::{EncodingUtils, metadata::CompressiveEncoding, pb23};
use crate::statistics::{GetStat, Stat};

use super::{bitpacking::ELEMS_PER_CHUNK, value::ValueEncoder};

const LANES_VALUES: usize = ELEMS_PER_CHUNK as usize;
const CODEC: &str = "integer_bitpacking";

pub fn physical_width(data_type: &DataType) -> Option<u32> {
    match data_type {
        DataType::Int8 | DataType::UInt8 => Some(8),
        DataType::Int16 | DataType::UInt16 => Some(16),
        DataType::Int32 | DataType::UInt32 | DataType::Date32 | DataType::Time32(_) => Some(32),
        DataType::Int64
        | DataType::UInt64
        | DataType::Date64
        | DataType::Time64(_)
        | DataType::Duration(_)
        | DataType::Timestamp(_, _) => Some(64),
        _ => None,
    }
}

pub fn validate_leaf_type(encoding: &CompressiveEncoding, ty: &DataType) -> Result<()> {
    if let Some(pb23::compressive_encoding::Compression::IntegerBitpacking(desc)) =
        encoding.compression.as_ref()
        && physical_width(ty) != Some(desc.bits_per_value)
    {
        return Err(Error::corrupt_file_named(
            CODEC,
            format!(
                "descriptor width {} does not match leaf type {ty}",
                desc.bits_per_value
            ),
        ));
    }
    Ok(())
}

pub trait Word:
    ArrowNativeType + BitPackingUninit + Pod + PrimInt + WrappingAdd + WrappingSub
{
    fn from_bits(value: u64) -> Self;
    fn bits(self) -> u64;
}

macro_rules! impl_word {
    ($($ty:ty),+) => {$ (
        impl Word for $ty {
            #[inline]
            fn from_bits(value: u64) -> Self { value as Self }

            #[inline]
            fn bits(self) -> u64 { u64::from(self) }
        }
    )+};
}

impl_word!(u8, u16, u32, u64);

#[derive(Clone, Copy)]
enum Frame<T> {
    For { base: T },
    Delta { first: T, reference_delta: T },
}

impl<T> Frame<T> {
    fn mode(&self) -> usize {
        match self {
            Self::For { .. } => 0,
            Self::Delta { .. } => 1,
        }
    }

    fn header_bytes(&self) -> usize {
        (2 + self.mode()) * size_of::<T>()
    }

    fn residual_count(&self, num_values: usize) -> usize {
        num_values - self.mode()
    }
}

fn payload_bytes(num_values: usize, residual_count: usize, width: usize) -> usize {
    if num_values == LANES_VALUES {
        LANES_VALUES / 8 * width
    } else {
        (residual_count * width).div_ceil(8)
    }
}

struct PlannedChunk<T> {
    frame: Frame<T>,
    width: usize,
    len: usize,
}

impl<T: Word> PlannedChunk<T> {
    fn new(frame: Frame<T>, width: usize, num_values: usize) -> Self {
        Self {
            frame,
            width,
            len: frame.header_bytes()
                + payload_bytes(num_values, frame.residual_count(num_values), width),
        }
    }

    fn plan(values: &[T]) -> Self {
        let first = values[0];
        let (base, width) = choose_reference(first, values.iter().copied());
        let for_frame = Self::new(Frame::For { base }, width, values.len());
        if values.len() == 1 || width == 0 {
            return for_frame;
        }
        let differences = values.windows(2).map(|pair| pair[1].wrapping_sub(&pair[0]));
        let first_delta = values[1].wrapping_sub(&first);
        let (reference_delta, width) = choose_reference(first_delta, differences);
        let delta_frame = Self::new(
            Frame::Delta {
                first,
                reference_delta,
            },
            width,
            values.len(),
        );
        // Favor the frame with independent values when both occupy the same disk space.
        if delta_frame.len.next_multiple_of(8) < for_frame.len.next_multiple_of(8) {
            delta_frame
        } else {
            for_frame
        }
    }

    fn encode(&self, values: &[T], output: &mut Vec<u8>) {
        let start = output.len();
        append_word(
            T::from_bits(((self.width << 2) | self.frame.mode()) as u64),
            output,
        );
        match self.frame {
            Frame::For { base } => {
                append_word(base, output);
                if self.width != 0 {
                    pack_residuals(
                        values.iter().map(|value| value.wrapping_sub(&base)),
                        values.len(),
                        self.width,
                        output,
                    );
                }
            }
            Frame::Delta {
                first,
                reference_delta,
            } => {
                append_word(first, output);
                append_word(reference_delta, output);
                if self.width != 0 {
                    let residuals = values.windows(2).map(|pair| {
                        pair[1]
                            .wrapping_sub(&pair[0])
                            .wrapping_sub(&reference_delta)
                    });
                    pack_residuals(residuals, values.len(), self.width, output);
                }
            }
        }
        debug_assert_eq!(output.len() - start, self.len);
    }
}

/// Order words by signed modular distance from the first word. Every cluster
/// whose span is less than half the domain then stays contiguous, even if it
/// crosses zero or the signed limit. Wider spans simply use the full width.
fn choose_reference<T: Word>(anchor: T, values: impl Iterator<Item = T>) -> (T, usize) {
    let sign_bit = T::one() << (size_of::<T>() * 8 - 1);
    let (min, max) = values.fold((T::max_value(), T::zero()), |(min, max), value| {
        let key = value.wrapping_sub(&anchor) ^ sign_bit;
        (min.min(key), max.max(key))
    });
    let span = max - min;
    let width = size_of::<T>() * 8 - span.leading_zeros() as usize;
    (anchor.wrapping_add(&(min ^ sign_bit)), width)
}

fn append_word<T: Word>(word: T, output: &mut Vec<u8>) {
    output.extend_from_slice(&word.bits().to_le_bytes()[..size_of::<T>()]);
}

fn read_word(bytes: &[u8]) -> u64 {
    let mut word = [0; 8];
    word[..bytes.len()].copy_from_slice(bytes);
    u64::from_le_bytes(word)
}

fn consecutive_residuals<T: Word>(
    bytes: &[u8],
    width: usize,
    range: Range<usize>,
) -> impl Iterator<Item = T> + '_ {
    let start_bit = range.start * width;
    let end_bit = range.end * width;
    let (words, tail) = bytes[start_bit / 8..end_bit.div_ceil(8)].as_chunks::<8>();
    let mut words = words.iter().copied().map(u64::from_le_bytes);
    // The validated range can consume the zero-extended tail at most once.
    let tail = read_word(tail);
    let skip_bits = start_bit % 8;
    let mut pending = u128::from(words.next().unwrap_or(tail) >> skip_bits);
    let mut pending_bits = 64 - skip_bits;
    let mask = u64::MAX >> (64 - width);
    (0..range.len()).map(move |_| {
        if pending_bits < width {
            pending |= u128::from(words.next().unwrap_or(tail)) << pending_bits;
            pending_bits += 64;
        }
        let residual = T::from_bits(pending as u64 & mask);
        pending >>= width;
        pending_bits -= width;
        residual
    })
}

fn pack_residuals<T: Word>(
    residuals: impl Iterator<Item = T>,
    num_values: usize,
    width: usize,
    output: &mut Vec<u8>,
) {
    if num_values == LANES_VALUES {
        let mut input = [T::zero(); LANES_VALUES];
        for (slot, residual) in input.iter_mut().zip(residuals) {
            *slot = residual;
        }
        let mut words = [T::zero(); LANES_VALUES];
        let packed = &mut words[..LANES_VALUES * width / (size_of::<T>() * 8)];
        // SAFETY: width is at most the word width. Input and output lengths are
        // exactly the sizes expected by the 1024-value kernel.
        unsafe { T::unchecked_pack(width, &input, packed) };
        if cfg!(target_endian = "big") {
            packed.iter_mut().for_each(|word| *word = word.to_le());
        }
        output.extend_from_slice(bytemuck::cast_slice(packed));
    } else {
        let mut pending = 0u128;
        let mut pending_bits = 0;
        for residual in residuals {
            pending |= u128::from(residual.bits()) << pending_bits;
            pending_bits += width;
            if pending_bits >= 64 {
                output.extend_from_slice(&(pending as u64).to_le_bytes());
                pending >>= 64;
                pending_bits -= 64;
            }
        }
        output.extend_from_slice(&pending.to_le_bytes()[..pending_bits.div_ceil(8)]);
    }
}

struct PageSizes {
    /// Values in each chunk, in page order.
    chunk_counts: Vec<u64>,
    value_buffers: u64,
    aligned_values_bytes: u64,
}

impl PageSizes {
    fn new(
        num_values: u64,
        values_per_chunk: usize,
        chunk_lengths: impl ExactSizeIterator<Item = u64>,
    ) -> Self {
        let chunk_counts = uniform_chunk_counts(num_values, values_per_chunk as u64);
        debug_assert_eq!(chunk_counts.len(), chunk_lengths.len());
        Self {
            chunk_counts,
            value_buffers: 1,
            aligned_values_bytes: chunk_lengths.map(|len| len.next_multiple_of(8)).sum(),
        }
    }

    /// Sizes of mini-blocks another compressor already produced, whose
    /// chunks may hold different numbers of values (as RLE chunks do).
    fn from_compressed(compressed: &MiniBlockCompressed) -> Self {
        let mut values_before = 0;
        let chunk_counts = compressed
            .chunks
            .iter()
            .map(|chunk| {
                let count = chunk.num_values(values_before, compressed.num_values);
                values_before += count;
                count
            })
            .collect();
        Self {
            chunk_counts,
            value_buffers: compressed.data.len() as u64,
            aligned_values_bytes: compressed
                .chunks
                .iter()
                .flat_map(|chunk| chunk.buffer_sizes.iter())
                .map(|&size| u64::from(size).next_multiple_of(8))
                .sum(),
        }
    }

    /// The page size with the levels of this partition, or `None` when the
    /// levels do not fit this partition's chunk headers.
    fn serialized_bytes_with_levels(
        &self,
        context: MiniBlockCompressionContext,
        encoding: &CompressiveEncoding,
        levels: &dyn MiniBlockLevelSizer,
    ) -> Option<u64> {
        let level_sizes = levels.level_sizes(&self.chunk_counts).ok()?;
        Some(self.serialized_bytes(context, encoding, level_sizes))
    }

    fn serialized_bytes(
        &self,
        context: MiniBlockCompressionContext,
        encoding: &CompressiveEncoding,
        levels: MiniBlockLevelSizes,
    ) -> u64 {
        let num_chunks = self.chunk_counts.len() as u64;
        let chunk_bytes = self.aligned_values_bytes
            + num_chunks * context.chunk_header_bytes(self.value_buffers)
            + levels.chunk_bytes;
        let metadata_bytes = num_chunks * 4;
        chunk_bytes.next_multiple_of(DEFAULT_PAGE_BUFFER_ALIGNMENT)
            + metadata_bytes.next_multiple_of(DEFAULT_PAGE_BUFFER_ALIGNMENT)
            + levels
                .repetition_index_bytes
                .next_multiple_of(DEFAULT_PAGE_BUFFER_ALIGNMENT)
            + encoding.encoded_len() as u64
    }
}

struct PagePlan<T> {
    values_per_chunk: usize,
    chunks: Vec<PlannedChunk<T>>,
}

impl<T: Word> PagePlan<T> {
    fn plan(values: &[T], values_per_chunk: usize) -> Option<Self> {
        let mut chunks = Vec::with_capacity(values.len().div_ceil(values_per_chunk));
        for values in values.chunks(values_per_chunk) {
            let chunk = PlannedChunk::plan(values);
            if chunk.len as u64 > MAX_MINIBLOCK_BYTES {
                return None;
            }
            chunks.push(chunk);
        }
        Some(Self {
            values_per_chunk,
            chunks,
        })
    }

    fn encode(&self, values: &[T]) -> MiniBlockCompressed {
        let mut buffer = Vec::with_capacity(self.chunks.iter().map(|plan| plan.len).sum());
        let mut chunks = Vec::with_capacity(self.chunks.len());
        for (index, (plan, values)) in self
            .chunks
            .iter()
            .zip(values.chunks(self.values_per_chunk))
            .enumerate()
        {
            plan.encode(values, &mut buffer);
            chunks.push(MiniBlockChunk {
                buffer_sizes: smallvec::smallvec![plan.len as u32],
                log_num_values: if index + 1 == self.chunks.len() {
                    0
                } else {
                    self.values_per_chunk.ilog2() as u8
                },
            });
        }
        MiniBlockCompressed {
            data: vec![LanceBuffer::from(buffer)],
            chunks,
            num_values: values.len() as u64,
        }
    }
}

/// Selects integer bitpacking for a page when it is smaller than `fallback`.
///
/// Integer bitpacking chunks must be stored directly, so this compressor never
/// sits below a General codec. A General codec that the field requests wraps
/// `fallback` instead, and its size is then measured rather than estimated.
#[derive(Debug)]
pub struct IntegerMiniBlockCompressor {
    fallback: Arc<dyn MiniBlockCompressor>,
    measure_fallback: bool,
}

/// Chunk plans for a page and the values they encode.
trait PlannedPage: Send {
    fn encode(&self) -> MiniBlockCompressed;
}

struct TypedPlannedPage<T: Word> {
    values: ScalarBuffer<T>,
    plan: PagePlan<T>,
}

impl<T: Word> PlannedPage for TypedPlannedPage<T> {
    fn encode(&self) -> MiniBlockCompressed {
        self.plan.encode(&self.values)
    }
}

/// A planned integer bitpacking page and its exact size in the file. The
/// chunks are only encoded once integer bitpacking is selected.
struct IntegerCandidate {
    page: Box<dyn PlannedPage>,
    encoding: CompressiveEncoding,
    serialized_bytes: u64,
}

impl IntegerCandidate {
    fn encode(self) -> (MiniBlockCompressed, CompressiveEncoding) {
        (self.page.encode(), self.encoding)
    }
}

/// Level sizes for a page without repetition or definition levels.
struct NoLevels;

impl MiniBlockLevelSizer for NoLevels {
    fn level_sizes(&self, _chunk_counts: &[u64]) -> Result<MiniBlockLevelSizes> {
        Ok(MiniBlockLevelSizes::default())
    }
}

/// Adapts the uniform-stride callback of
/// [`MiniBlockCompressor::compress_with_level_sizes`]. Partitions it cannot
/// describe, such as RLE chunks of different lengths, cannot be sized.
struct StrideLevelSizes<'a> {
    level_sizes: RefCell<&'a mut dyn FnMut(u64) -> Result<MiniBlockLevelSizes>>,
}

impl MiniBlockLevelSizer for StrideLevelSizes<'_> {
    fn level_sizes(&self, chunk_counts: &[u64]) -> Result<MiniBlockLevelSizes> {
        let stride = chunk_counts.first().copied().unwrap_or_default();
        let num_values = chunk_counts.iter().sum();
        if uniform_chunk_counts(num_values, stride) != chunk_counts {
            return Err(Error::invalid_input(
                "Mini-block level sizes require chunks of one stride",
            ));
        }
        (*self.level_sizes.borrow_mut())(stride)
    }
}

impl IntegerMiniBlockCompressor {
    /// Compare against the Flat and InlineBitpacking layouts that `fallback`
    /// can produce. Their sizes follow from the page statistics, so
    /// `fallback` only runs when integer bitpacking loses.
    pub fn new(fallback: Box<dyn MiniBlockCompressor>) -> Self {
        Self {
            fallback: Arc::from(fallback),
            measure_fallback: false,
        }
    }

    /// Compare against the output of `fallback`, typically a General codec
    /// whose size cannot be estimated without compressing the page.
    pub fn with_measured_fallback(fallback: Box<dyn MiniBlockCompressor>) -> Self {
        Self {
            fallback: Arc::from(fallback),
            measure_fallback: true,
        }
    }

    fn plan<T: Word>(
        &self,
        context: MiniBlockCompressionContext,
        data: &FixedWidthDataBlock,
        levels: &dyn MiniBlockLevelSizer,
    ) -> Result<Option<IntegerCandidate>> {
        let values = checked_fixed_values::<T>(data, CODEC)?;
        let max_chunk_values = LANES_VALUES.min(*MAX_MINIBLOCK_VALUES as usize);
        if values.is_empty() || max_chunk_values < 2 || !context.supports_large_chunk() {
            return Ok(None);
        }
        let values_per_chunk = 1 << max_chunk_values.ilog2();
        let plan = PagePlan::plan(&values, values_per_chunk).or_else(|| {
            // A full-width 64-bit block can exceed the byte budget. Retry with
            // uniform shorter chunks so row-to-chunk lookup stays arithmetic.
            PagePlan::plan(&values, LANES_VALUES / 2)
        });
        let Some(plan) = plan else {
            return Ok(None);
        };
        let num_values = data.num_values;
        let integer = PageSizes::new(
            num_values,
            plan.values_per_chunk,
            plan.chunks.iter().map(|plan| plan.len as u64),
        );
        let bits = data.bits_per_value;
        let integer_encoding = CompressiveEncoding {
            compression: Some(pb23::compressive_encoding::Compression::IntegerBitpacking(
                pb23::IntegerBitpacking {
                    bits_per_value: bits as u32,
                },
            )),
        };

        let integer_bytes = if self.measure_fallback {
            let Some(integer_bytes) =
                integer.serialized_bytes_with_levels(context, &integer_encoding, levels)
            else {
                return Ok(None);
            };
            integer_bytes
        } else {
            let word_bytes = size_of::<T>();
            let flat_values = ValueEncoder::default_values_per_chunk(word_bytes as u64, 1)?;
            let flat = PageSizes::new(
                num_values,
                flat_values as usize,
                values
                    .chunks(flat_values as usize)
                    .map(|chunk| size_of_val(chunk) as u64),
            );
            let inline_widths = data.expect_stat(Stat::BitWidth);
            let inline = PageSizes::new(
                num_values,
                LANES_VALUES,
                inline_widths
                    .as_primitive::<UInt64Type>()
                    .values()
                    .iter()
                    .map(|&width| word_bytes as u64 + InlineBitpacking::min_size_bytes(width)),
            );
            let flat_encoding = EncodingUtils::flat(bits);
            let inline_encoding = EncodingUtils::inline_bitpacking(bits);

            // Identical partitions share the chunk headers, level buffers and index
            // sizes. Compare value bytes before file-buffer alignment because the
            // levels can separate sizes that would round up to the same boundary.
            let cannot_beat = |other: &PageSizes, encoding: &CompressiveEncoding| {
                integer.chunk_counts == other.chunk_counts
                    && integer.aligned_values_bytes >= other.aligned_values_bytes
                    && integer_encoding.encoded_len() >= encoding.encoded_len()
            };
            if cannot_beat(&flat, &flat_encoding) || cannot_beat(&inline, &inline_encoding) {
                return Ok(None);
            }

            // If a different partition cannot represent the levels, retain the
            // original writer's decision and its normal validation path.
            let (Some(flat_bytes), Some(inline_bytes), Some(integer_bytes)) = (
                flat.serialized_bytes_with_levels(context, &flat_encoding, levels),
                inline.serialized_bytes_with_levels(context, &inline_encoding, levels),
                integer.serialized_bytes_with_levels(context, &integer_encoding, levels),
            ) else {
                return Ok(None);
            };
            if integer_bytes >= flat_bytes.min(inline_bytes) {
                return Ok(None);
            }
            integer_bytes
        };
        Ok(Some(IntegerCandidate {
            page: Box::new(TypedPlannedPage { values, plan }),
            encoding: integer_encoding,
            serialized_bytes: integer_bytes,
        }))
    }

    fn plan_page(
        &self,
        context: MiniBlockCompressionContext,
        page: &DataBlock,
        levels: &dyn MiniBlockLevelSizer,
    ) -> Result<Option<IntegerCandidate>> {
        let DataBlock::FixedWidth(data) = page else {
            return Ok(None);
        };
        match data.bits_per_value {
            8 => self.plan::<u8>(context, data, levels),
            16 => self.plan::<u16>(context, data, levels),
            32 => self.plan::<u32>(context, data, levels),
            64 => self.plan::<u64>(context, data, levels),
            _ => Ok(None),
        }
    }

    /// Keep integer bitpacking unless the measured fallback is strictly
    /// smaller, because integer bitpacking decodes without a general
    /// decompression pass. The fallback's levels are sized from its own chunk
    /// counts. A fallback partition that cannot represent the levels keeps
    /// the integer pages, which were already sized with them.
    fn select(
        context: MiniBlockCompressionContext,
        candidate: IntegerCandidate,
        fallback: (MiniBlockCompressed, CompressiveEncoding),
        levels: &dyn MiniBlockLevelSizer,
    ) -> (MiniBlockCompressed, CompressiveEncoding) {
        let fallback_bytes = PageSizes::from_compressed(&fallback.0).serialized_bytes_with_levels(
            context,
            &fallback.1,
            levels,
        );
        match fallback_bytes {
            Some(fallback_bytes) if fallback_bytes < candidate.serialized_bytes => fallback,
            _ => candidate.encode(),
        }
    }
}

impl MiniBlockCompressor for IntegerMiniBlockCompressor {
    fn compress(
        &self,
        context: MiniBlockCompressionContext,
        page: DataBlock,
    ) -> Result<(MiniBlockCompressed, CompressiveEncoding)> {
        // Without the levels the candidates cannot be compared.
        if context.has_level_buffers() {
            return self.fallback.compress(context, page);
        }
        self.compress_with_chunk_levels(context, page, &NoLevels)
    }

    fn compress_with_level_sizes(
        &self,
        context: MiniBlockCompressionContext,
        page: DataBlock,
        level_sizes: &mut dyn FnMut(u64) -> Result<MiniBlockLevelSizes>,
    ) -> Result<(MiniBlockCompressed, CompressiveEncoding)> {
        let levels = StrideLevelSizes {
            level_sizes: RefCell::new(level_sizes),
        };
        self.compress_with_chunk_levels(context, page, &levels)
    }

    fn compress_with_chunk_levels(
        &self,
        context: MiniBlockCompressionContext,
        page: DataBlock,
        levels: &dyn MiniBlockLevelSizer,
    ) -> Result<(MiniBlockCompressed, CompressiveEncoding)> {
        let Some(candidate) = self.plan_page(context, &page, levels)? else {
            return self.fallback.compress(context, page);
        };
        if !self.measure_fallback {
            return Ok(candidate.encode());
        }
        let fallback = self.fallback.compress(context, page)?;
        Ok(Self::select(context, candidate, fallback, levels))
    }

    fn prefers_async(&self, page: &DataBlock) -> bool {
        self.measure_fallback && self.fallback.prefers_async(page)
    }

    fn compress_async(
        self: Arc<Self>,
        context: MiniBlockCompressionContext,
        page: DataBlock,
    ) -> BoxFuture<'static, Result<(MiniBlockCompressed, CompressiveEncoding)>> {
        // Without the levels the candidates cannot be compared.
        if context.has_level_buffers() {
            return self.fallback.clone().compress_async(context, page);
        }
        self.compress_async_with_chunk_levels(context, page, Arc::new(NoLevels))
    }

    fn compress_async_with_chunk_levels(
        self: Arc<Self>,
        context: MiniBlockCompressionContext,
        page: DataBlock,
        levels: Arc<dyn MiniBlockLevelSizer + Send + Sync>,
    ) -> BoxFuture<'static, Result<(MiniBlockCompressed, CompressiveEncoding)>> {
        async move {
            if !self.measure_fallback {
                return spawn_cpu(move || {
                    self.compress_with_chunk_levels(context, page, levels.as_ref())
                })
                .await;
            }
            let this = self.clone();
            let plan_levels = levels.clone();
            let (candidate, page) = spawn_cpu(move || {
                let candidate = this.plan_page(context, &page, plan_levels.as_ref())?;
                Ok::<_, Error>((candidate, page))
            })
            .await?;
            // The fallback, typically General, keeps its own parallel compression.
            let fallback = self.fallback.clone().compress_async(context, page).await?;
            let Some(candidate) = candidate else {
                return Ok(fallback);
            };
            spawn_cpu(move || {
                Ok::<_, Error>(Self::select(context, candidate, fallback, levels.as_ref()))
            })
            .await
        }
        .boxed()
    }
}

struct Chunk<'a, T: Word> {
    frame: Frame<T>,
    width: usize,
    residuals: Residuals<'a, T>,
}

enum Residuals<'a, T: Word> {
    FastLanes(Cow<'a, [T]>),
    Consecutive(&'a [u8]),
}

impl<'a, T: Word> Chunk<'a, T> {
    fn parse(data: &'a [u8], num_values: usize) -> Result<Self> {
        let word_bytes = size_of::<T>();
        if data.len() < 2 * word_bytes || data.len() as u64 > MAX_MINIBLOCK_BYTES {
            return Err(Error::corrupt_file_named(
                CODEC,
                format!(
                    "buffer length {} is outside {}..={MAX_MINIBLOCK_BYTES}",
                    data.len(),
                    2 * word_bytes
                ),
            ));
        }
        let control = read_word(&data[..word_bytes]);
        let mode = control & 3;
        let width = control >> 2;
        if mode > 1 {
            return Err(Error::corrupt_file_named(
                CODEC,
                format!("invalid chunk mode {mode}"),
            ));
        }
        if width > (word_bytes * 8) as u64 {
            return Err(Error::corrupt_file_named(
                CODEC,
                format!("packed width {width} exceeds {} bits", word_bytes * 8),
            ));
        }
        if mode == 1 && num_values < 2 {
            return Err(Error::corrupt_file_named(
                CODEC,
                "delta mode requires at least two values",
            ));
        }
        let width = width as usize;
        let residual_count = num_values - mode as usize;
        let header_bytes = (2 + mode as usize) * word_bytes;
        let expected = header_bytes + payload_bytes(num_values, residual_count, width);
        if data.len() != expected {
            return Err(Error::corrupt_file_named(
                CODEC,
                format!(
                    "buffer length {}, expected {expected} for {num_values} values at width {width} in mode {mode}",
                    data.len()
                ),
            ));
        }
        let first_word = T::from_bits(read_word(&data[word_bytes..2 * word_bytes]));
        let frame = if mode == 0 {
            Frame::For { base: first_word }
        } else {
            let reference_delta = T::from_bits(read_word(&data[2 * word_bytes..3 * word_bytes]));
            Frame::Delta {
                first: first_word,
                reference_delta,
            }
        };
        let payload = &data[header_bytes..];
        let residuals = if num_values == LANES_VALUES && width != 0 {
            let words = if cfg!(target_endian = "big") {
                let mut words = bytemuck::pod_collect_to_vec::<u8, T>(payload);
                words.iter_mut().for_each(|word| *word = T::from_le(*word));
                Cow::Owned(words)
            } else {
                match bytemuck::try_cast_slice(payload) {
                    Ok(words) => Cow::Borrowed(words),
                    Err(_) => Cow::Owned(bytemuck::pod_collect_to_vec::<u8, T>(payload)),
                }
            };
            if mode == 1 {
                // SAFETY: width and packed length were checked above, and the
                // position is the last of the kernel's 1024 residuals.
                let padding =
                    unsafe { T::unchecked_unpack_single(width, &words, LANES_VALUES - 1) };
                if padding != T::zero() {
                    return Err(Error::corrupt_file_named(
                        CODEC,
                        "nonzero delta padding residual",
                    ));
                }
            }
            Residuals::FastLanes(words)
        } else {
            let final_bits = residual_count * width % 8;
            if final_bits != 0 && payload.last().is_some_and(|last| last >> final_bits != 0) {
                return Err(Error::corrupt_file_named(
                    CODEC,
                    "nonzero padding bits in final payload byte",
                ));
            }
            Residuals::Consecutive(payload)
        };
        Ok(Self {
            frame,
            width,
            residuals,
        })
    }

    fn fastlanes_residual(&self, words: &[T], index: usize) -> T {
        // SAFETY: the chunk parser verifies width and packed length.
        // The caller only requests positions within the chunk.
        unsafe { T::unchecked_unpack_single(self.width, words, index) }
    }

    fn unpack_fastlanes(&self, words: &[T], output: &mut [T; LANES_VALUES]) {
        // SAFETY: the chunk parser verifies width and packed length, and the
        // output has 1024 slots.
        unsafe { T::unchecked_unpack(self.width, words, output) };
    }

    fn decode(self, selection: Range<usize>) -> Vec<T> {
        let mut output = Vec::with_capacity(selection.len());
        self.decode_into(selection, &mut output);
        output
    }

    fn decode_single(self, index: usize) -> T {
        match self.frame {
            Frame::For { base } if self.width == 0 => base,
            Frame::For { base } => match &self.residuals {
                Residuals::FastLanes(words) => {
                    self.fastlanes_residual(words, index).wrapping_add(&base)
                }
                Residuals::Consecutive(bytes) => {
                    consecutive_residuals::<T>(bytes, self.width, index..index + 1)
                        .next()
                        .unwrap()
                        .wrapping_add(&base)
                }
            },
            Frame::Delta {
                first,
                reference_delta,
            } => {
                let mut value = first.wrapping_add(&T::from_bits(
                    reference_delta.bits().wrapping_mul(index as u64),
                ));
                if self.width > 0 && index > 0 {
                    match &self.residuals {
                        Residuals::FastLanes(words) => {
                            for i in 0..index {
                                value = value.wrapping_add(&self.fastlanes_residual(words, i));
                            }
                        }
                        Residuals::Consecutive(bytes) => {
                            for residual in consecutive_residuals::<T>(bytes, self.width, 0..index)
                            {
                                value = value.wrapping_add(&residual);
                            }
                        }
                    }
                }
                value
            }
        }
    }

    fn decode_into(&self, selection: Range<usize>, output: &mut Vec<T>) {
        if selection.is_empty() {
            return;
        }
        match self.frame {
            Frame::For { base } if self.width == 0 => {
                output.resize(output.len() + selection.len(), base);
            }
            Frame::For { base } => match &self.residuals {
                Residuals::FastLanes(words)
                    if selection.len() as u64 > InlineBitpacking::SPARSE_UNPACK_THRESHOLD =>
                {
                    let mut unpacked = [T::zero(); LANES_VALUES];
                    self.unpack_fastlanes(words, &mut unpacked);
                    output.extend(
                        unpacked[selection]
                            .iter()
                            .map(|word| word.wrapping_add(&base)),
                    );
                }
                Residuals::FastLanes(words) => output.extend(
                    selection
                        .map(|index| self.fastlanes_residual(words, index).wrapping_add(&base)),
                ),
                Residuals::Consecutive(bytes) => output.extend(
                    consecutive_residuals::<T>(bytes, self.width, selection)
                        .map(|word| word.wrapping_add(&base)),
                ),
            },
            Frame::Delta {
                first,
                reference_delta,
            } => {
                let first = first.wrapping_add(&T::from_bits(
                    reference_delta.bits().wrapping_mul(selection.start as u64),
                ));
                if self.width == 0 {
                    let mut value = first;
                    output.resize_with(output.len() + selection.len(), || {
                        let current = value;
                        value = value.wrapping_add(&reference_delta);
                        current
                    });
                } else {
                    let residual_range = 0..selection.end - 1;
                    match &self.residuals {
                        Residuals::FastLanes(words)
                            if selection.end as u64 > InlineBitpacking::SPARSE_UNPACK_THRESHOLD =>
                        {
                            let mut unpacked = [T::zero(); LANES_VALUES];
                            self.unpack_fastlanes(words, &mut unpacked);
                            append_delta(
                                first,
                                reference_delta,
                                unpacked[residual_range].iter().copied(),
                                selection.start,
                                output,
                            );
                        }
                        Residuals::FastLanes(words) => append_delta(
                            first,
                            reference_delta,
                            residual_range.map(|index| self.fastlanes_residual(words, index)),
                            selection.start,
                            output,
                        ),
                        Residuals::Consecutive(bytes) => append_delta(
                            first,
                            reference_delta,
                            consecutive_residuals::<T>(bytes, self.width, residual_range),
                            selection.start,
                            output,
                        ),
                    }
                }
            }
        }
    }

    fn decode_ranges_into(&self, selections: &[Range<usize>], output: &mut Vec<T>) {
        if selections.is_empty() {
            return;
        }
        if selections.len() == 1 {
            self.decode_into(selections[0].clone(), output);
            return;
        }
        match self.frame {
            Frame::Delta { .. } if self.width > 0 => {
                // Decode the prefix once up to the furthest selected index so
                // multiple ranges within the same delta chunk do not repeat
                // prefix accumulation or FastLanes unpacking.
                let max_end = selections.iter().map(|r| r.end).max().unwrap_or(0);
                if max_end == 0 {
                    return;
                }
                let mut prefix = Vec::with_capacity(max_end);
                self.decode_into(0..max_end, &mut prefix);
                for sel in selections {
                    output.extend_from_slice(&prefix[sel.clone()]);
                }
            }
            Frame::For { base } => match &self.residuals {
                Residuals::FastLanes(words)
                    if self.width > 0
                        && selections.iter().map(|r| r.len() as u64).sum::<u64>()
                            > InlineBitpacking::SPARSE_UNPACK_THRESHOLD =>
                {
                    let mut unpacked = [T::zero(); LANES_VALUES];
                    self.unpack_fastlanes(words, &mut unpacked);
                    for sel in selections {
                        output.extend(
                            unpacked[sel.clone()]
                                .iter()
                                .map(|word| word.wrapping_add(&base)),
                        );
                    }
                }
                _ => {
                    for sel in selections {
                        self.decode_into(sel.clone(), output);
                    }
                }
            },
            Frame::Delta { .. } => {
                for sel in selections {
                    self.decode_into(sel.clone(), output);
                }
            }
        }
    }
}

fn append_delta<T: Word>(
    first: T,
    reference_delta: T,
    mut residuals: impl Iterator<Item = T>,
    prefix_len: usize,
    output: &mut Vec<T>,
) {
    let prefix = residuals
        .by_ref()
        .take(prefix_len)
        .fold(T::zero(), |sum, word| sum.wrapping_add(&word));
    let mut value = first.wrapping_add(&prefix);
    output.push(value);
    for residual in residuals {
        value = value.wrapping_add(&reference_delta).wrapping_add(&residual);
        output.push(value);
    }
}

#[derive(Debug)]
pub struct IntegerMiniBlockDecompressor {
    bits_per_value: u32,
}

impl IntegerMiniBlockDecompressor {
    pub(crate) fn new(bits_per_value: u32) -> Result<Self> {
        if !matches!(bits_per_value, 8 | 16 | 32 | 64) {
            return Err(Error::corrupt_file_named(
                CODEC,
                format!("invalid physical width {bits_per_value}"),
            ));
        }
        Ok(Self { bits_per_value })
    }

    pub(crate) fn append_selected<T: Word>(
        data: &[u8],
        num_values: u64,
        selection: Range<u64>,
        output: &mut Vec<T>,
    ) -> Result<()> {
        Self::append_selected_ranges(data, num_values, std::slice::from_ref(&selection), output)
    }

    pub(crate) fn append_selected_ranges<T: Word>(
        data: &[u8],
        num_values: u64,
        selections: &[Range<u64>],
        output: &mut Vec<T>,
    ) -> Result<()> {
        if !(1..=ELEMS_PER_CHUNK).contains(&num_values) {
            return Err(Error::corrupt_file_named(
                CODEC,
                format!("invalid chunk count {num_values}, expected 1..={ELEMS_PER_CHUNK}"),
            ));
        }
        let mut usize_selections = Vec::with_capacity(selections.len());
        for selection in selections {
            if selection.start > selection.end || selection.end > num_values {
                return Err(Error::corrupt_file_named(
                    CODEC,
                    format!("selection {selection:?} exceeds {num_values} values"),
                ));
            }
            usize_selections.push(selection.start as usize..selection.end as usize);
        }
        Chunk::<T>::parse(data, num_values as usize)?.decode_ranges_into(&usize_selections, output);
        Ok(())
    }

    fn decode<T: Word>(
        &self,
        data: &[u8],
        num_values: usize,
        selection: Range<usize>,
    ) -> Result<DataBlock> {
        let values = Chunk::<T>::parse(data, num_values)?.decode(selection);
        Ok(DataBlock::FixedWidth(FixedWidthDataBlock {
            num_values: values.len() as u64,
            data: LanceBuffer::reinterpret_vec(values),
            bits_per_value: u64::from(self.bits_per_value),
            block_info: BlockInfo::new(),
        }))
    }
}

impl MiniBlockDecompressor for IntegerMiniBlockDecompressor {
    fn integer_bitpacking_width(&self) -> Option<u32> {
        Some(self.bits_per_value)
    }

    fn single_fixed_value_bytes(&self) -> Option<usize> {
        matches!(self.bits_per_value, 8 | 16 | 32 | 64)
            .then_some((self.bits_per_value / 8) as usize)
    }

    fn single_fixed_is_random_access(&self, buffers: &[&[u8]]) -> bool {
        // Delta chunks with non-zero residual width accumulate from index 0 per row,
        // so multi-row takes should fall back to `decompress_range`.
        let word_bytes = (self.bits_per_value / 8) as usize;
        if buffers.len() != 1 || !(1..=8).contains(&word_bytes) || buffers[0].len() < word_bytes {
            return true;
        }
        let control = read_word(&buffers[0][..word_bytes]);
        let mode = control & 3;
        let width = control >> 2;
        !(mode == 1 && width > 0)
    }

    fn decompress_single_fixed(
        &self,
        buffers: &[&[u8]],
        num_values: u64,
        row_idx: u64,
        out: &mut [u8],
    ) -> Option<Result<()>> {
        if buffers.len() != 1
            || !(1..=ELEMS_PER_CHUNK).contains(&num_values)
            || row_idx >= num_values
        {
            return None;
        }
        let data = buffers[0];
        let n = num_values as usize;
        let idx = row_idx as usize;
        match (self.bits_per_value, out.len()) {
            (8, 1) => Some((|| {
                let val = Chunk::<u8>::parse(data, n)?.decode_single(idx);
                out[0] = val;
                Ok(())
            })()),
            (16, 2) => Some((|| {
                let val = Chunk::<u16>::parse(data, n)?.decode_single(idx);
                out.copy_from_slice(&val.to_ne_bytes());
                Ok(())
            })()),
            (32, 4) => Some((|| {
                let val = Chunk::<u32>::parse(data, n)?.decode_single(idx);
                out.copy_from_slice(&val.to_ne_bytes());
                Ok(())
            })()),
            (64, 8) => Some((|| {
                let val = Chunk::<u64>::parse(data, n)?.decode_single(idx);
                out.copy_from_slice(&val.to_ne_bytes());
                Ok(())
            })()),
            _ => None,
        }
    }

    fn decompress(&self, data: Vec<LanceBuffer>, num_values: u64) -> Result<DataBlock> {
        self.decompress_range(data, num_values, 0..num_values)
    }

    fn decompress_range(
        &self,
        data: Vec<LanceBuffer>,
        num_values: u64,
        range: Range<u64>,
    ) -> Result<DataBlock> {
        let [data] = <[LanceBuffer; 1]>::try_from(data).map_err(|buffers| {
            Error::corrupt_file_named(
                CODEC,
                format!("expected one value buffer, found {}", buffers.len()),
            )
        })?;
        if !(1..=ELEMS_PER_CHUNK).contains(&num_values) {
            return Err(Error::corrupt_file_named(
                CODEC,
                format!("invalid chunk count {num_values}, expected 1..={ELEMS_PER_CHUNK}"),
            ));
        }
        if range.start > range.end || range.end > num_values {
            return Err(Error::corrupt_file_named(
                CODEC,
                format!("selection {range:?} exceeds {num_values} values"),
            ));
        }
        let selection = range.start as usize..range.end as usize;
        let num_values = num_values as usize;
        match self.bits_per_value {
            8 => self.decode::<u8>(&data, num_values, selection),
            16 => self.decode::<u16>(&data, num_values, selection),
            32 => self.decode::<u32>(&data, num_values, selection),
            64 => self.decode::<u64>(&data, num_values, selection),
            bits => Err(Error::corrupt_file_named(
                CODEC,
                format!("invalid physical width {bits}"),
            )),
        }
    }

    fn allocates_output(&self) -> bool {
        true
    }

    fn decoded_size_bytes(&self, num_values: u64) -> Option<u64> {
        num_values.checked_mul(u64::from(self.bits_per_value) / 8)
    }

    fn decoded_bytes_from_chunk(
        &self,
        _buffers: &[LanceBuffer],
        _offset_in_chunk: u64,
        num_rows: u64,
    ) -> Option<u64> {
        self.decoded_size_bytes(num_rows)
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;

    fn encode<T: Word>(values: &[T]) -> (PlannedChunk<T>, Vec<u8>) {
        let plan = PlannedChunk::plan(values);
        let mut encoded = Vec::new();
        plan.encode(values, &mut encoded);
        (plan, encoded)
    }

    fn check_chunk<T: Word>(values: &[T], mode: usize, width: usize) {
        let (plan, encoded) = encode(values);
        assert_eq!((plan.frame.mode(), plan.width), (mode, width));
        let decoder = IntegerMiniBlockDecompressor::new((size_of::<T>() * 8) as u32).unwrap();
        let n = values.len() as u64;
        for selection in [0..n, 0..1, 7..20, n - 11..n - 10, n - 3..n] {
            // Offset by a byte to exercise misaligned FastLanes payloads.
            let data = LanceBuffer::from([&[0][..], &encoded].concat());
            let decoded = decoder
                .decompress_range(
                    vec![data.slice_with_length(1, encoded.len())],
                    n,
                    selection.clone(),
                )
                .unwrap()
                .as_fixed_width()
                .unwrap()
                .data
                .borrow_to_typed_slice::<T>();
            assert_eq!(
                decoded.as_ref(),
                &values[selection.start as usize..selection.end as usize]
            );
        }
    }

    #[rstest]
    #[case::u8(8)]
    #[case::u16(16)]
    #[case::u32(32)]
    #[case::u64(64)]
    fn integer_bitpacking_modular_frames(#[case] word_bits: u32) {
        fn check<T: Word>() {
            let count = LANES_VALUES as u64;
            let descending = (0..count)
                .map(|idx| T::from_bits(2u64.wrapping_sub(idx * 95)))
                .collect::<Vec<_>>();
            check_chunk(&descending, 1, 0);
            let jitter = (0..count)
                .map(|idx| T::from_bits(2u64.wrapping_sub(idx * 17 + idx / 2)))
                .collect::<Vec<_>>();
            check_chunk(&jitter, 1, 1);
            let short_jitter = (0..512)
                .map(|idx| T::from_bits(2u64.wrapping_sub(idx * 95 + (idx % 2) * 30)))
                .collect::<Vec<_>>();
            check_chunk(&short_jitter, 1, 6);
            // The width of the small signed range is independent of the word width.
            let crossings = [2i64, -7, 0, 5, -3, -2, 3, -5];
            let mut narrow = (0..1003)
                .map(|idx| T::from_bits(crossings[idx % crossings.len()] as u64))
                .collect::<Vec<_>>();
            check_chunk(&narrow, 0, 4);
            check_chunk(&[T::from_bits(0xff); 37], 0, 0);

            // Values on both sides of the antipode force a full-width residual.
            // Keep the exact incoming bits, including both signed extrema.
            narrow.truncate(511);
            let sign_bit = 1u64 << (size_of::<T>() * 8 - 1);
            narrow[0] = T::zero();
            narrow[100] = T::from_bits(sign_bit - 1);
            narrow[200] = T::from_bits(sign_bit);
            check_chunk(&narrow, 0, size_of::<T>() * 8);
        }

        match word_bits {
            8 => check::<u8>(),
            16 => check::<u16>(),
            32 => check::<u32>(),
            64 => check::<u64>(),
            _ => unreachable!(),
        }
    }

    #[test]
    fn integer_bitpacking_tail_bytes() {
        // FOR, width 2, base 255, residuals [0, 1, 2].
        assert_eq!(encode(&[255u8, 0, 1]).1, [8, 255, 0b00100100]);
        // Delta, width 1, first 3, reference -511. The nine residual bits
        // in order are [0, 1, 0, 1, 1, 0, 0, 1, 0].
        let values = [
            3u16, 65028, 64518, 64007, 63497, 62987, 62476, 61965, 61455, 60944,
        ];
        let expected = [5, 0, 3, 0, 1, 0xfe, 0x9a, 0];
        assert_eq!(encode(&values).1, expected);
        let decoder = IntegerMiniBlockDecompressor::new(16).unwrap();
        let decoded = decoder
            .decompress(vec![LanceBuffer::from(expected.to_vec())], 10)
            .unwrap();
        assert_eq!(
            decoded
                .as_fixed_width()
                .unwrap()
                .data
                .borrow_to_typed_slice::<u16>()
                .as_ref(),
            values
        );
    }

    #[test]
    fn integer_bitpacking_fastlanes_bytes() {
        let residuals: Vec<u16> = (0..1024).map(|i| (463 * i as u32 % 2048) as u16).collect();
        let chunk = PlannedChunk::new(Frame::For { base: 0x1234u16 }, 11, 1024);
        let values: Vec<u16> = residuals.iter().map(|residual| 0x1234 + residual).collect();
        let mut actual = Vec::new();
        chunk.encode(&values, &mut actual);

        // Independent byte-by-byte packing from the format's lane definition.
        let mut expected = vec![44, 0, 0x34, 0x12];
        expected.resize(4 + 128 * 11, 0);
        let order = [0, 4, 2, 6, 1, 5, 3, 7];
        for row in 0..16 {
            for lane in 0..64 {
                let value = residuals[order[row / 8] * 16 + row % 8 * 128 + lane];
                for bit in 0..11 {
                    let lane_bit = row * 11 + bit;
                    let word = lane_bit / 16 * 64 + lane;
                    let offset = word * 16 + lane_bit % 16;
                    expected[4 + offset / 8] |= (((value >> bit) & 1) as u8) << (offset % 8);
                }
            }
        }
        assert_eq!(actual, expected);
        let decoder = IntegerMiniBlockDecompressor::new(16).unwrap();
        let decoded = decoder
            .decompress(vec![LanceBuffer::from(expected)], 1024)
            .unwrap();
        assert_eq!(
            decoded
                .as_fixed_width()
                .unwrap()
                .data
                .borrow_to_typed_slice::<u16>()
                .as_ref(),
            values
        );
    }

    #[rstest]
    #[case::no_header(&[], 1, "buffer length")]
    #[case::mode_two(&[2, 3], 2, "mode 2")]
    #[case::mode_three(&[3, 3], 2, "mode 3")]
    #[case::width(&[36, 0], 2, "width 9 exceeds 8")]
    #[case::empty_chunk(&[0, 0], 0, "invalid chunk count")]
    #[case::excess_values(&[0, 0], 1025, "invalid chunk count")]
    #[case::singleton_delta(&[1, 0, 0], 1, "at least two values")]
    #[case::truncated_delta_header(&[1, 0], 2, "expected 3")]
    #[case::truncated_tail(&[4, 0], 2, "expected 3")]
    #[case::truncated_fastlanes(&[4, 0, 0], 1024, "expected 130")]
    #[case::extra_bytes(&[0, 0, 0], 2, "expected 2")]
    #[case::tail_padding(&[4, 0, 0b100], 2, "nonzero padding bits")]
    fn integer_bitpacking_rejects_corrupt_chunks(
        #[case] data: &[u8],
        #[case] count: u64,
        #[case] message: &str,
    ) {
        let decoder = IntegerMiniBlockDecompressor::new(8).unwrap();
        let error = decoder
            .decompress(vec![LanceBuffer::from(data.to_vec())], count)
            .unwrap_err();
        assert!(matches!(error, Error::CorruptFile { .. }));
        assert!(error.to_string().contains(message), "{error}");
    }

    #[test]
    fn integer_bitpacking_rejects_oversized_payload() {
        // Width 64 would require 8192 payload bytes plus two 8-byte words.
        let mut data = vec![0; 8208];
        data[..8].copy_from_slice(&(64u64 << 2).to_le_bytes());
        let decoder = IntegerMiniBlockDecompressor::new(64).unwrap();
        let error = decoder
            .decompress(vec![LanceBuffer::from(data)], 1024)
            .unwrap_err();
        assert!(matches!(error, Error::CorruptFile { .. }));
        assert!(error.to_string().contains("outside 16..=8186"), "{error}");
    }

    #[test]
    fn integer_bitpacking_rejects_nonzero_fastlanes_padding() {
        let mut data = vec![5, 0, 0];
        // For W=8 and b=1, residual 1023 is in row 7, lane 127.
        data.resize(3 + 128, 0);
        data[3 + 127] = 0x80;
        let decoder = IntegerMiniBlockDecompressor::new(8).unwrap();
        let error = decoder
            .decompress_range(vec![LanceBuffer::from(data)], 1024, 0..1)
            .unwrap_err();
        assert!(matches!(error, Error::CorruptFile { .. }));
        assert!(
            error.to_string().contains("nonzero delta padding"),
            "{error}"
        );
    }

    #[test]
    fn integer_bitpacking_append_selected_ranges_matches_delta_and_for() {
        // Non-zero bitwidth delta chunk (monotonic with jitter)
        let mut delta_vals = Vec::with_capacity(1024);
        let mut cur = 10_000u32;
        for i in 0..1024u32 {
            cur += 5 + (i % 7);
            delta_vals.push(cur);
        }
        let (delta_plan, delta_bytes) = encode(&delta_vals);
        assert_eq!(delta_plan.frame.mode(), 1);
        assert!(delta_plan.width > 0);

        let ranges = vec![0u64..1, 7..10, 511..515, 900..903, 1020..1024];
        let mut out = Vec::new();
        IntegerMiniBlockDecompressor::append_selected_ranges::<u32>(
            &delta_bytes,
            1024,
            &ranges,
            &mut out,
        )
        .unwrap();
        let expected: Vec<u32> = ranges
            .iter()
            .flat_map(|r| delta_vals[r.start as usize..r.end as usize].iter().copied())
            .collect();
        assert_eq!(out, expected);

        // Non-zero bitwidth FOR chunk
        let for_vals: Vec<u32> = (0..1024u32).map(|i| 500 + ((i * 13) % 29)).collect();
        let (for_plan, for_bytes) = encode(&for_vals);
        assert_eq!(for_plan.frame.mode(), 0);
        assert!(for_plan.width > 0);

        let mut for_out = Vec::new();
        IntegerMiniBlockDecompressor::append_selected_ranges::<u32>(
            &for_bytes,
            1024,
            &ranges,
            &mut for_out,
        )
        .unwrap();
        let for_expected: Vec<u32> = ranges
            .iter()
            .flat_map(|r| for_vals[r.start as usize..r.end as usize].iter().copied())
            .collect();
        assert_eq!(for_out, for_expected);
    }

    /// Stands in for a General codec: records which path compressed the page.
    #[derive(Debug)]
    struct RecordingFallback {
        inner: Box<dyn MiniBlockCompressor>,
        sync_calls: Arc<std::sync::atomic::AtomicUsize>,
        async_calls: Arc<std::sync::atomic::AtomicUsize>,
    }

    impl MiniBlockCompressor for RecordingFallback {
        fn compress(
            &self,
            context: MiniBlockCompressionContext,
            page: DataBlock,
        ) -> Result<(MiniBlockCompressed, CompressiveEncoding)> {
            self.sync_calls
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.inner.compress(context, page)
        }

        fn compress_async(
            self: Arc<Self>,
            context: MiniBlockCompressionContext,
            page: DataBlock,
        ) -> BoxFuture<'static, Result<(MiniBlockCompressed, CompressiveEncoding)>> {
            self.async_calls
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            async move { self.inner.compress(context, page) }.boxed()
        }
    }

    /// Stores a whole page in one tiny chunk, like General on a repetitive page.
    #[derive(Debug)]
    struct OneTinyChunk;

    impl MiniBlockCompressor for OneTinyChunk {
        fn compress(
            &self,
            _context: MiniBlockCompressionContext,
            page: DataBlock,
        ) -> Result<(MiniBlockCompressed, CompressiveEncoding)> {
            Ok((
                MiniBlockCompressed {
                    data: vec![LanceBuffer::from(vec![0_u8; 8])],
                    chunks: vec![MiniBlockChunk {
                        buffer_sizes: smallvec::smallvec![8],
                        log_num_values: 0,
                    }],
                    num_values: page.num_values(),
                },
                EncodingUtils::flat(64),
            ))
        }
    }

    /// Charges two bytes of levels per value and records each partition.
    #[derive(Default)]
    struct RecordingLevels(std::sync::Mutex<Vec<Vec<u64>>>);

    impl MiniBlockLevelSizer for RecordingLevels {
        fn level_sizes(&self, chunk_counts: &[u64]) -> Result<MiniBlockLevelSizes> {
            self.0.lock().unwrap().push(chunk_counts.to_vec());
            Ok(MiniBlockLevelSizes {
                chunk_bytes: chunk_counts
                    .iter()
                    .map(|count| (count * 2).next_multiple_of(8))
                    .sum(),
                repetition_index_bytes: 0,
            })
        }
    }

    /// Pages with levels compress asynchronously: integer bitpacking is still
    /// planned with the levels, the fallback runs on its asynchronous path,
    /// and each candidate's levels follow its own chunk counts.
    #[rstest]
    #[case::integer_wins(false)]
    #[case::fallback_wins(true)]
    #[tokio::test]
    async fn measured_fallback_async_with_levels(#[case] fallback_wins: bool) {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let num_values = 65_536_u64;
        let page = DataBlock::from_array(arrow_array::UInt64Array::from_iter_values(
            (0..num_values).map(|value| 1_000_000 + value * 3),
        ));
        let sync_calls = Arc::new(AtomicUsize::new(0));
        let async_calls = Arc::new(AtomicUsize::new(0));
        let inner: Box<dyn MiniBlockCompressor> = if fallback_wins {
            Box::new(OneTinyChunk)
        } else {
            Box::new(ValueEncoder::default())
        };
        let compressor = Arc::new(IntegerMiniBlockCompressor::with_measured_fallback(
            Box::new(RecordingFallback {
                inner,
                sync_calls: sync_calls.clone(),
                async_calls: async_calls.clone(),
            }),
        ));
        let levels = Arc::new(RecordingLevels::default());
        let context = MiniBlockCompressionContext::new(1, true, true);
        let (compressed, encoding) = compressor
            .clone()
            .compress_async_with_chunk_levels(context, page.clone(), levels.clone())
            .await
            .unwrap();

        assert_eq!(sync_calls.load(Ordering::Relaxed), 0);
        assert_eq!(async_calls.load(Ordering::Relaxed), 1);
        let integer_counts = vec![1024; 64];
        let partitions = levels.0.lock().unwrap().clone();
        assert_eq!(partitions[0], integer_counts);
        if fallback_wins {
            assert_eq!(partitions[1], vec![num_values]);
            assert_eq!(encoding, EncodingUtils::flat(64));
        } else {
            assert!(
                matches!(
                    encoding.compression,
                    Some(pb23::compressive_encoding::Compression::IntegerBitpacking(
                        _
                    ))
                ),
                "{encoding:?}"
            );
        }

        // The synchronous path makes the same choice.
        let (sync_compressed, sync_encoding) = compressor
            .compress_with_chunk_levels(context, page, levels.as_ref())
            .unwrap();
        assert_eq!(sync_encoding, encoding);
        assert_eq!(sync_compressed.data, compressed.data);
    }
}
