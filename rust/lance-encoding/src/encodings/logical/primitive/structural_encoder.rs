// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashMap;
use std::fmt::Debug;
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::{env, iter, vec};

use arrow_array::cast::AsArray;
use arrow_array::types::UInt64Type;
use arrow_array::{Array, ArrayRef, PrimitiveArray, make_array, new_null_array};
use arrow_buffer::{BooleanBuffer, BooleanBufferBuilder, NullBuffer};
use arrow_schema::DataType;
use futures::FutureExt;
use futures::future::BoxFuture;
use lance_arrow::DataTypeExt;
use lance_arrow::deepcopy::deep_copy_nulls;
use lance_core::Result;
use lance_core::datatypes::Field;
use lance_core::error::Error;
use lance_core::utils::bit::pad_bytes;
use lance_core::utils::parse::parse_env_as_bool;
use lance_core::utils::tokio::spawn_cpu;

use crate::buffer::LanceBuffer;
use crate::compression::{CompressionStrategy, FixedPerValueDecompressor, compress_required_block};
use crate::constants::{
    COMPRESSION_LEVEL_META_KEY, COMPRESSION_META_KEY, DICT_DIVISOR_META_KEY,
    DICT_MAX_SIZE_META_KEY, DICT_SIZE_RATIO_META_KEY, DICT_VALUES_COMPRESSION_ENV_VAR,
    DICT_VALUES_COMPRESSION_LEVEL_ENV_VAR, DICT_VALUES_COMPRESSION_LEVEL_META_KEY,
    DICT_VALUES_COMPRESSION_META_KEY, PCODEC_COMPRESSION, STRUCTURAL_ENCODING_FULLZIP,
    STRUCTURAL_ENCODING_META_KEY, STRUCTURAL_ENCODING_MINIBLOCK, STRUCTURAL_ENCODING_SPARSE,
};
use crate::data::{
    BlockInfo, DataBlock, FixedSizeListBlock, FixedWidthDataBlock, NullableDataBlock,
    VariableWidthBlock,
};
use crate::decoder::PageEncoding;
use crate::encoder::{
    EncodeTask, EncodedColumn, EncodedPage, EncodingOptions, FieldEncoder, OutOfLineBuffers,
};
use crate::encodings::logical::primitive::fullzip::{PerValueCompressor, PerValueDataBlock};
use crate::encodings::logical::primitive::miniblock::{
    MAX_LARGE_MINIBLOCK_BYTES, MAX_MINIBLOCK_BYTES, MiniBlockChunk, MiniBlockCompressed,
    MiniBlockCompressionContext, MiniBlockCompressor, MiniBlockLevelSizer, MiniBlockLevelSizes,
};
use crate::encodings::physical::value::{ValueDecompressor, ValueEncoder};
use crate::format::metadata::CompressiveEncoding;
use crate::format::planar::from_dense_execution;
use crate::format::{EncodingUtils, metadata};
use crate::repdef::{
    ControlWordIterator, DefinitionInterpretation, MiniBlockRepDefBudget, NormalizedStructuralPlan,
    RepDefBuilder, RepDefSlicer, RepDefUnraveler, SerializedRepDefs, build_control_word_iterator,
};
use crate::statistics::{ComputeStat, GetStat, Stat};
use crate::utils::accumulation::AccumulationQueue;
use crate::utils::bytepack::BytepackedIntegerEncoder;

use super::streaming_dict::{
    MIN_STREAMING_DICT_CACHE_BYTES, PreEncodedPage, StreamingDictAccumulator, StreamingDictConfig,
};
use super::wide_value_split::wide_value_page_counts;
use super::{
    DEFAULT_DICT_DIVISOR, DEFAULT_DICT_MAX_CARDINALITY, DEFAULT_DICT_MAX_SIZE_BYTES,
    DEFAULT_DICT_SIZE_RATIO, DEFAULT_DICT_VALUES_COMPRESSION, FILL_BYTE, MINIBLOCK_ALIGNMENT,
};
use super::{constant, dict, miniblock, planar, sparse};

mod fixed_size_list;
pub(super) use fixed_size_list::{
    FixedSizeListFallback, FixedSizeListLayouts, FixedSizeListPage, FixedSizeListRequest,
};

/// The serialized representation of full-zip data
struct SerializedFullZip {
    /// The zipped values buffer
    values: LanceBuffer,
    /// The repetition index (only present if there is repetition)
    repetition_index: Option<LanceBuffer>,
}

/// An encoder for primitive (leaf) arrays
///
/// This encoder is fairly complicated and follows a number of paths depending
/// on the data.
///
/// First, we convert the validity & offsets information into repetition and
/// definition levels.  Then we compress the data itself into a single buffer.
///
/// If the data is narrow then we encode the data in small chunks (each chunk
/// should be a few disk sectors and contains a buffer of repetition, a buffer
/// of definition, and a buffer of value data).  This approach is called
/// "mini-block".  These mini-blocks are stored into a single data buffer.
///
/// If the data is wide then we zip together the repetition and definition value
/// with the value data into a single buffer.  This approach is called "zipped".
///
/// If there is any repetition information then we create a repetition index
///
/// In addition, the compression process may create zero or more metadata buffers.
/// For example, a dictionary compression will create dictionary metadata.  Any
/// mini-block approach has a metadata buffer of block sizes.  This metadata is
/// stored in a separate buffer on disk and read at initialization time.
///
/// TODO: We should concatenate metadata buffers from all pages into a single buffer
/// at (roughly) the end of the file so there is, at most, one read per column of
/// metadata per file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MiniblockChunkSize {
    U16,
    U32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ComplexNullEncoding {
    RawLevels,
    CompressedLevels,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum DictionaryEncodingPolicy {
    LegacyU16,
    LegacyU32,
    BoundedU32,
    Planar,
}

pub(super) trait PrimitivePageEncodingBehavior: Send + Sync + Debug {
    fn allows_dictionary(&self) -> bool {
        false
    }

    fn validate_field(&self, _field: &Field, _metadata: &HashMap<String, String>) -> Result<()> {
        Ok(())
    }

    fn try_plan_pages(
        &self,
        _ctx: &PrimitivePlanContext<'_>,
        _arrays: &[ArrayRef],
        _normalized: &NormalizedStructuralPlan,
        _row_number: u64,
        _num_rows: u64,
        _num_values: u64,
    ) -> Result<Option<Vec<PrimitivePageData>>> {
        Ok(None)
    }

    fn try_plan_pre_encoded_page(
        &self,
        _ctx: &PrimitivePlanContext<'_>,
        _pre_encoded: &mut Option<PreEncodedPage>,
        _normalized: &NormalizedStructuralPlan,
        _row_number: u64,
        _num_rows: u64,
        _num_values: u64,
    ) -> Result<Option<PrimitivePageData>> {
        Ok(None)
    }

    fn try_encode_page(
        &self,
        _ctx: &PrimitiveEncodeContext,
        page: PrimitivePageData,
    ) -> Result<PrimitiveEncodeAttempt> {
        Ok(PrimitiveEncodeAttempt::Unhandled(page))
    }
}

/// One executable primitive-page behavior selected by an exact file
/// composition.
#[derive(Debug, Clone)]
pub struct PrimitivePageEncoding {
    behavior: Arc<dyn PrimitivePageEncodingBehavior>,
}

impl PrimitivePageEncoding {
    /// Encode 2.3 pages as independent structural and value planes.
    ///
    /// ```
    /// # use std::sync::Arc;
    /// # use lance_encoding::{compression::CompressionStrategy, encoder::structural::PrimitivePageEncoding};
    /// # fn configure(compression: Arc<dyn CompressionStrategy>) {
    /// let encoding = PrimitivePageEncoding::planar(compression);
    /// # }
    /// ```
    pub fn planar(compression: Arc<dyn CompressionStrategy>) -> Self {
        Self {
            behavior: Arc::new(planar::PlanarPrimitiveEncoding { compression }),
        }
    }

    /// Reject an explicit request for sparse structural encoding.
    pub fn reject_sparse() -> Self {
        Self {
            behavior: Arc::new(RejectSparsePrimitiveEncoding),
        }
    }

    /// Encode constant non-null values as a constant page when applicable.
    pub fn constant() -> Self {
        Self {
            behavior: Arc::new(ConstantPrimitiveEncoding),
        }
    }

    /// Encode dense pages with the original u16 miniblock grammar.
    pub fn dense_u16(compression: Arc<dyn CompressionStrategy>) -> Self {
        Self {
            behavior: Arc::new(DenseU16PrimitiveEncoding { compression }),
        }
    }

    /// Encode dense pages with the u32 miniblock grammar.
    pub fn dense_u32(compression: Arc<dyn CompressionStrategy>) -> Self {
        Self {
            behavior: Arc::new(DenseU32PrimitiveEncoding { compression }),
        }
    }
}

#[derive(Debug)]
struct RejectSparsePrimitiveEncoding;

#[derive(Debug)]
pub(super) struct ConstantPrimitiveEncoding;

#[derive(Debug)]
struct DenseU16PrimitiveEncoding {
    compression: Arc<dyn CompressionStrategy>,
}

#[derive(Debug)]
struct DenseU32PrimitiveEncoding {
    compression: Arc<dyn CompressionStrategy>,
}

pub struct PrimitiveStructuralEncoder {
    // Accumulates arrays until we have enough data to justify a disk page
    accumulation_queue: AccumulationQueue,
    allows_dictionary: bool,
    streaming_dict: Option<StreamingDictAccumulator>,
    streaming_dict_half_cache_probed: bool,

    max_page_bytes: u64,
    keep_original_array: bool,
    buffer_alignment: u64,
    flush_next: bool,
    accumulated_repdefs: Vec<RepDefBuilder>,
    accumulated_repdef_summary: crate::repdef::RepDefSummary,
    page_encodings: Arc<[PrimitivePageEncoding]>,
    column_index: u32,
    field: Arc<Field>,
    encoding_metadata: Arc<HashMap<String, String>>,
}

struct CompressedLevelsChunk {
    data: LanceBuffer,
    num_levels: u64,
}

impl CompressedLevelsChunk {
    fn fits_chunk_header(&self) -> bool {
        self.num_levels <= u16::MAX as u64 && self.data.len() <= u16::MAX as usize
    }
}

struct CompressedLevels {
    data: Vec<CompressedLevelsChunk>,
    compression: CompressiveEncoding,
    rep_index: Option<LanceBuffer>,
}

impl CompressedLevels {
    fn aligned_chunk_bytes(&self) -> u64 {
        self.data
            .iter()
            .map(|chunk| chunk.data.len().next_multiple_of(MINIBLOCK_ALIGNMENT) as u64)
            .sum()
    }
}

struct CompressedMiniBlockLevels {
    repetition: Option<CompressedLevels>,
    definition: Option<CompressedLevels>,
}

impl CompressedMiniBlockLevels {
    fn fits_chunk_header(&self) -> bool {
        self.repetition
            .iter()
            .chain(self.definition.iter())
            .flat_map(|levels| &levels.data)
            .all(CompressedLevelsChunk::fits_chunk_header)
    }

    fn sizes(&self) -> MiniBlockLevelSizes {
        MiniBlockLevelSizes {
            chunk_bytes: self
                .repetition
                .iter()
                .chain(self.definition.iter())
                .map(CompressedLevels::aligned_chunk_bytes)
                .sum(),
            repetition_index_bytes: self
                .repetition
                .as_ref()
                .and_then(|rep| rep.rep_index.as_ref())
                .map_or(0, |index| index.len() as u64),
        }
    }
}

// General compression wraps the selected value chunks without changing their boundaries.
fn fixed_width_chunk_size_is_configurable(encoding: &metadata::CompressiveEncoding) -> bool {
    use metadata::compressive_encoding::Compression;
    match encoding.compression.as_ref() {
        Some(
            Compression::Flat(_)
            | Compression::FixedSizeList(_)
            | Compression::ByteStreamSplit(_)
            | Compression::Pcodec(_),
        ) => true,
        Some(Compression::General(general)) => general
            .values
            .as_deref()
            .is_some_and(fixed_width_chunk_size_is_configurable),
        _ => false,
    }
}

/// Sizes the levels of candidate mini-block partitions and keeps the
/// compressed levels, so the selected partition does not compress them again.
///
/// Levels are cached by the full chunk-count sequence of a partition. Chunks
/// may hold different numbers of values, so a partition is only reused when
/// every chunk count matches.
struct MiniBlockLevelCache<R, S> {
    repdef: R,
    strategy: S,
    sized: std::sync::Mutex<Vec<(Vec<u64>, CompressedMiniBlockLevels)>>,
}

impl<R, S> MiniBlockLevelCache<R, S>
where
    R: std::borrow::Borrow<SerializedRepDefs>,
    S: AsStrategy,
{
    fn new(repdef: R, strategy: S) -> Self {
        Self {
            repdef,
            strategy,
            sized: std::sync::Mutex::new(Vec::new()),
        }
    }

    /// The compressed levels for the partition of `chunks`, if a candidate
    /// with exactly these chunk counts was sized.
    fn take_for(
        &self,
        num_items: u64,
        chunks: &[MiniBlockChunk],
    ) -> Option<CompressedMiniBlockLevels> {
        let mut values_before = 0;
        let chunk_counts = chunks
            .iter()
            .map(|chunk| {
                let count = chunk.num_values(values_before, num_items);
                values_before += count;
                count
            })
            .collect::<Vec<_>>();
        let mut sized = self.sized.lock().ok()?;
        let index = sized
            .iter()
            .position(|(counts, _)| *counts == chunk_counts)?;
        Some(sized.swap_remove(index).1)
    }
}

/// A borrowed or shared compression strategy, for the synchronous and
/// asynchronous mini-block writers.
trait AsStrategy {
    fn strategy(&self) -> &dyn CompressionStrategy;
}

impl AsStrategy for &dyn CompressionStrategy {
    fn strategy(&self) -> &dyn CompressionStrategy {
        *self
    }
}

impl AsStrategy for Arc<dyn CompressionStrategy> {
    fn strategy(&self) -> &dyn CompressionStrategy {
        self.as_ref()
    }
}

impl<R, S> MiniBlockLevelSizer for MiniBlockLevelCache<R, S>
where
    R: std::borrow::Borrow<SerializedRepDefs>,
    S: AsStrategy,
{
    fn level_sizes(&self, chunk_counts: &[u64]) -> Result<MiniBlockLevelSizes> {
        let mut sized = self
            .sized
            .lock()
            .map_err(|_| Error::internal("Mini-block level sizing panicked"))?;
        if let Some((_, levels)) = sized.iter().find(|(counts, _)| counts == chunk_counts) {
            return Ok(levels.sizes());
        }
        let levels = PrimitiveStructuralEncoder::compress_miniblock_levels_for_counts(
            self.repdef.borrow(),
            self.strategy.strategy(),
            chunk_counts.iter().copied(),
        )?;
        if !levels.fits_chunk_header() {
            return Err(Error::invalid_input(
                "Mini-block repetition or definition levels exceed the chunk header limits",
            ));
        }
        let sizes = levels.sizes();
        sized.push((chunk_counts.to_vec(), levels));
        Ok(sizes)
    }
}

struct SerializedMiniBlockPage {
    num_buffers: u64,
    data: LanceBuffer,
    metadata: LanceBuffer,
}

/// A rejected candidate may try the existing dictionary builder using at most 4 MiB
/// of i32 indices, 512 KiB of distinct value bytes and 16K entries. For aligned
/// inputs the builder's growing value, offset, hash and slot vectors (including
/// temporary reallocations and per-1024-index statistics) fit in a further 4 MiB.
/// Four slots bound total incremental builder workspace in one writer process.
/// The normal encoder, its input and its encoded output have separate lifetimes.
static ACTIVE_DICT_PROBES: AtomicUsize = AtomicUsize::new(0);
const MAX_ACTIVE_DICT_PROBES: usize = 4;

#[derive(Debug)]
pub(super) struct DictProbePermit(&'static AtomicUsize);

impl DictProbePermit {
    fn acquire(counter: &'static AtomicUsize) -> Option<Self> {
        counter
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |active| {
                (active < MAX_ACTIVE_DICT_PROBES).then_some(active + 1)
            })
            .ok()?;
        Some(Self(counter))
    }
}

impl Drop for DictProbePermit {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

#[derive(Debug)]
pub(super) struct DictEncodingBudget {
    pub(super) max_dict_entries: u32,
    pub(super) max_encoded_size: usize,
    /// Upper bound on the dictionary's value bytes; see `DICT_MAX_SIZE_META_KEY`.
    pub(super) max_dict_bytes: usize,
    probe_permit: Option<DictProbePermit>,
}

impl DictEncodingBudget {
    fn bounded_probe(mut self, block: &DataBlock) -> Option<Self> {
        const MAX_ENTRIES: u32 = 16 * 1024;
        const MAX_VALUE_BYTES: usize = 512 * 1024;
        const MAX_ROWS: u64 = 1024 * 1024;
        if block.num_values() > MAX_ROWS {
            return None;
        }
        self.max_dict_bytes = self.max_dict_bytes.min(MAX_VALUE_BYTES);
        self.max_dict_entries = self.max_dict_entries.min(MAX_ENTRIES);
        match block {
            DataBlock::FixedWidth(data) => {
                let width = usize::try_from(data.bits_per_value / 8).ok()?;
                if !data.data.as_ptr().addr().is_multiple_of(width) {
                    return None;
                }
                self.max_dict_entries = self
                    .max_dict_entries
                    .min((self.max_dict_bytes / width) as u32);
            }
            DataBlock::VariableWidth(data) => {
                let width = usize::from(data.bits_per_offset / 8);
                // Typed offsets may allocate a full aligned copy. Also bound the
                // builder's initial allocation of 32 times the longest value.
                if !data.offsets.as_ptr().addr().is_multiple_of(width)
                    || data.expect_single_stat::<UInt64Type>(Stat::MaxLength)
                        > (MAX_VALUE_BYTES / 32) as u64
                {
                    return None;
                }
            }
            _ => return None,
        }
        if self.max_dict_entries == 0 {
            return None;
        }
        self.probe_permit = Some(DictProbePermit::acquire(&ACTIVE_DICT_PROBES)?);
        Some(self)
    }
}

pub(super) enum PrimitivePageStructure {
    Dense {
        repdef: SerializedRepDefs,
        single_row_miniblock_repdef_levels: Option<u64>,
    },
    Sparse {
        plan: sparse::SparseStructuralPlan,
        constant: Option<Vec<u8>>,
    },
}

// A primitive page after structural encoding selection and optional dense splitting.
pub(super) struct PrimitivePageData {
    // Arrow leaf arrays that contain this page's visible values.
    pub(super) arrays: Vec<ArrayRef>,
    // Pre-encoded page built during streaming dictionary accumulation, if any.
    pub(super) pre_encoded: Option<PreEncodedPage>,
    // Structural representation aligned to this page.
    pub(super) structure: PrimitivePageStructure,
    // Top-level row number of the first row in this page.
    pub(super) row_number: u64,
    // Number of top-level rows in this page.
    pub(super) num_rows: u64,
}

pub(super) struct PrimitivePlanContext<'a> {
    pub(super) field: &'a Field,
    pub(super) encoding_metadata: &'a HashMap<String, String>,
    pub(super) max_page_bytes: u64,
}

pub(super) enum PageFinalizer {
    None,
    DensePlanar,
    SparsePlanar {
        plan: sparse::SparseStructuralPlan,
        num_rows: u64,
    },
}

impl PageFinalizer {
    pub(super) fn finalize(self, mut encoded: EncodedPage) -> Result<EncodedPage> {
        match self {
            Self::None => Ok(encoded),
            Self::DensePlanar => {
                let PageEncoding::Structural(mut layout) = encoded.description else {
                    return Err(Error::internal(
                        "Dense encoder returned unexpected metadata",
                    ));
                };
                if let Some(metadata::page_layout::Layout::MiniBlockLayout(miniblock)) =
                    &mut layout.layout
                    && miniblock.repetition_index_depth != 0
                {
                    let buffer_index = 2 + usize::from(miniblock.dictionary.is_some());
                    let index = encoded.data.get_mut(buffer_index).ok_or_else(|| {
                        Error::internal("Dense mini-block writer omitted its repetition index")
                    })?;
                    if let Some((buffer, codec)) =
                        super::repetition_index::compress_repetition_index(
                            index,
                            miniblock.repetition_index_depth,
                        )?
                    {
                        *index = buffer;
                        miniblock.repetition_index = Some(Box::new(codec));
                    }
                }
                encoded.description = PageEncoding::from(from_dense_execution(*layout)?);
                Ok(encoded)
            }
            Self::SparsePlanar { plan, num_rows } => {
                sparse::planar::finalize_sparse_page(encoded, &plan, num_rows)
            }
        }
    }
}

pub(super) enum PrimitiveEncodeAttempt {
    Encoded(EncodedPage),
    FullZip(FullZipRequest),
    MiniBlock(Box<MiniBlockRequest>),
    FixedSizeList(Box<FixedSizeListRequest>),
    Unhandled(PrimitivePageData),
}

pub(super) struct FullZipRequest {
    column_idx: u32,
    data: DataBlock,
    compressor: Arc<dyn PerValueCompressor>,
    validity: Option<BooleanBuffer>,
    repdef: SerializedRepDefs,
    num_items: u64,
    num_visible_items: u64,
    row_number: u64,
    num_rows: u64,
    pub(super) finalizer: PageFinalizer,
}

pub(super) struct MiniBlockRequest {
    column_idx: u32,
    field: Arc<Field>,
    compression_strategy: Arc<dyn CompressionStrategy>,
    compressor: Arc<dyn MiniBlockCompressor>,
    data: DataBlock,
    repdef: SerializedRepDefs,
    row_number: u64,
    dictionary_data: Option<DataBlock>,
    num_rows: u64,
    miniblock_chunk_size: MiniblockChunkSize,
    _probe_permit: Option<DictProbePermit>,
    pub(super) finalizer: PageFinalizer,
}

struct MiniBlockRetryState {
    compression_context: MiniBlockCompressionContext,
    repdef: SerializedRepDefs,
    field: Arc<Field>,
    dictionary_data: Option<DataBlock>,
    probe_permit: Option<DictProbePermit>,
    finalizer: PageFinalizer,
}

enum MiniBlockAsyncStep {
    Done(EncodedPage),
    Retry(Box<MiniBlockRetryState>),
}

pub(super) enum DensePageEncoding {
    Encoded(EncodedPage),
    FullZip(FullZipRequest),
    MiniBlock(Box<MiniBlockRequest>),
    FixedSizeList(Box<FixedSizeListRequest>),
}

impl From<DensePageEncoding> for PrimitiveEncodeAttempt {
    fn from(encoding: DensePageEncoding) -> Self {
        match encoding {
            DensePageEncoding::Encoded(page) => Self::Encoded(page),
            DensePageEncoding::FullZip(request) => Self::FullZip(request),
            DensePageEncoding::MiniBlock(request) => Self::MiniBlock(request),
            DensePageEncoding::FixedSizeList(request) => Self::FixedSizeList(request),
        }
    }
}

// Immutable encoder state shared by per-page encode tasks.
//
// Cloning this only clones Arc-backed configuration and field metadata.  Page data
// stays in PrimitivePageData and is moved into exactly one task.
#[derive(Clone)]
pub(super) struct PrimitiveEncodeContext {
    // Column being encoded.
    pub(super) column_idx: u32,
    pub(super) field: Arc<Field>,
    pub(super) encoding_metadata: Arc<HashMap<String, String>>,
    pub(super) is_simple_validity: bool,
    pub(super) has_repdef_info: bool,
    pub(super) buffer_alignment: u64,
}

impl PrimitiveStructuralEncoder {
    pub fn try_new(
        options: &EncodingOptions,
        page_encodings: Arc<[PrimitivePageEncoding]>,
        column_index: u32,
        field: Field,
        encoding_metadata: Arc<HashMap<String, String>>,
    ) -> Result<Self> {
        for page_encoding in page_encodings.iter() {
            page_encoding
                .behavior
                .validate_field(&field, &encoding_metadata)?;
        }
        let allows_dictionary = page_encodings
            .iter()
            .any(|page_encoding| page_encoding.behavior.allows_dictionary());
        Ok(Self {
            accumulation_queue: AccumulationQueue::new(
                options.cache_bytes_per_column,
                column_index,
                options.keep_original_array,
            ),
            allows_dictionary,
            streaming_dict: None,
            streaming_dict_half_cache_probed: false,
            max_page_bytes: options.max_page_bytes,
            keep_original_array: options.keep_original_array,
            buffer_alignment: options.buffer_alignment,
            flush_next: false,
            accumulated_repdefs: Vec::new(),
            accumulated_repdef_summary: crate::repdef::RepDefSummary::default(),
            column_index,
            page_encodings,
            field: Arc::new(field),
            encoding_metadata,
        })
    }

    fn should_encode_inline(page: &PrimitivePageData) -> bool {
        // Avoid rayon task-spawn and channel wakeup overhead when encoding
        // genuinely small dense pages (e.g., wide tables with many tiny
        // columns), while accounting for structural rep/def stream sizes and
        // pre-encoded dictionary buffers so large pages stay off the caller thread.
        const INLINE_ENCODE_BYTE_THRESHOLD: usize = 16 * 1024;
        let array_bytes: usize = page.arrays.iter().map(|a| a.get_array_memory_size()).sum();
        let pre_encoded_bytes: usize = match &page.pre_encoded {
            Some(PreEncodedPage::Dictionary(pre)) => usize::try_from(
                pre.indices
                    .data_size()
                    .saturating_add(pre.dictionary.data_size()),
            )
            .unwrap_or(usize::MAX),
            _ => 0,
        };
        let structural_bytes = match &page.structure {
            PrimitivePageStructure::Dense { repdef, .. } => {
                let rep_bytes = repdef
                    .repetition_levels
                    .as_ref()
                    .map_or(0, |levels| levels.len().saturating_mul(size_of::<u16>()));
                let def_bytes = repdef
                    .definition_levels
                    .as_ref()
                    .map_or(0, |levels| levels.len().saturating_mul(size_of::<u16>()));
                rep_bytes.saturating_add(def_bytes)
            }
            PrimitivePageStructure::Sparse { .. } => return false,
        };
        array_bytes
            .saturating_add(pre_encoded_bytes)
            .saturating_add(structural_bytes)
            < INLINE_ENCODE_BYTE_THRESHOLD
    }

    fn encode_page_async(
        page_encodings: Arc<[PrimitivePageEncoding]>,
        ctx: PrimitiveEncodeContext,
        page: PrimitivePageData,
    ) -> BoxFuture<'static, Result<EncodedPage>> {
        async move {
            let encode_inline = Self::should_encode_inline(&page);
            let run_encode = move || {
                let mut page = page;
                for page_encoding in page_encodings.iter() {
                    match page_encoding.behavior.try_encode_page(&ctx, page)? {
                        PrimitiveEncodeAttempt::Unhandled(unhandled) => page = unhandled,
                        handled => return Ok(handled),
                    }
                }
                Err(Error::invalid_input_source(
                    format!(
                        "No primitive page encoding atom supports field '{}'",
                        ctx.field.name
                    )
                    .into(),
                ))
            };
            let attempt = if encode_inline {
                run_encode()?
            } else {
                spawn_cpu(run_encode).await?
            };
            match attempt {
                PrimitiveEncodeAttempt::Encoded(page) => Ok(page),
                PrimitiveEncodeAttempt::FullZip(request) => {
                    Self::encode_full_zip_async(request).await
                }
                PrimitiveEncodeAttempt::MiniBlock(request) => {
                    Self::encode_miniblock_async(*request).await
                }
                PrimitiveEncodeAttempt::FixedSizeList(request) => request.encode_async().await,
                PrimitiveEncodeAttempt::Unhandled(_) => Err(Error::internal(
                    "primitive page encoding returned an unhandled page after selection",
                )),
            }
        }
        .boxed()
    }

    // TODO: This is a heuristic we may need to tune at some point
    //
    // As data gets narrow then the "zipping" process gets too expensive
    //   and we prefer mini-block
    // As data gets wide then the # of values per block shrinks (very wide)
    //   data doesn't even fit in a mini-block and the block overhead gets
    //   too large and we prefer zipped.
    pub(super) fn is_narrow(data_block: &DataBlock) -> bool {
        const MINIBLOCK_MAX_BYTE_LENGTH_PER_VALUE: u64 = 256;

        // `MaxLength` counts whole bytes, so a fixed-size list of bit-packed booleans
        // reports zero however wide it is. Such a list is narrow only while mini-block
        // chunks can hold its rows.
        if let DataBlock::FixedSizeList(fsl) = data_block
            && !ValueEncoder::fsl_fits_miniblock(fsl)
        {
            return false;
        }

        if let Some(max_len_array) = data_block.get_stat(Stat::MaxLength) {
            let max_len_array = max_len_array
                .as_any()
                .downcast_ref::<PrimitiveArray<UInt64Type>>()
                .unwrap();
            if max_len_array.value(0) < MINIBLOCK_MAX_BYTE_LENGTH_PER_VALUE {
                return true;
            }
        }
        false
    }

    fn prefers_miniblock(
        data_block: &DataBlock,
        encoding_metadata: &HashMap<String, String>,
    ) -> bool {
        // If the user specifically requested miniblock then use it
        if let Some(user_requested) = encoding_metadata.get(STRUCTURAL_ENCODING_META_KEY) {
            return user_requested.to_lowercase() == STRUCTURAL_ENCODING_MINIBLOCK;
        }
        // Otherwise only use miniblock if it is narrow
        Self::is_narrow(data_block)
    }

    /// Whether a packed struct with only fixed-width children has to use mini-blocks
    /// because the file version cannot store it in a full-zip page.
    fn packed_struct_needs_miniblock(
        data_block: &DataBlock,
        encoding_metadata: &HashMap<String, String>,
        compression_strategy: &dyn CompressionStrategy,
    ) -> bool {
        let DataBlock::Struct(packed) = data_block else {
            return false;
        };
        if packed.has_variable_width_child()
            || compression_strategy.allows_fixed_packed_struct_full_zip()
            || encoding_metadata.contains_key(STRUCTURAL_ENCODING_META_KEY)
        {
            return false;
        }
        // A chunk must hold at least two rows.
        let bits_per_row = packed
            .children
            .iter()
            .filter_map(|child| child.as_fixed_width_ref())
            .map(|child| child.bits_per_value)
            .sum::<u64>();
        2 * bits_per_row.div_ceil(8) < MAX_MINIBLOCK_BYTES
    }

    fn prefers_fullzip(encoding_metadata: &HashMap<String, String>) -> bool {
        // Fullzip is the backup option so the only reason we wouldn't use it is if the
        // user specifically requested not to use it (in which case we're probably going
        // to emit an error)
        if let Some(user_requested) = encoding_metadata.get(STRUCTURAL_ENCODING_META_KEY) {
            return user_requested.to_lowercase() == STRUCTURAL_ENCODING_FULLZIP;
        }
        true
    }

    // Converts value data, repetition levels, and definition levels into a single
    // buffer of mini-blocks.  In addition, creates a buffer of mini-block metadata
    // which tells us the size of each block.  Finally, if repetition is present then
    // we also create a buffer for the repetition index.
    //
    // Each chunk is serialized as:
    // | num_bufs (1 byte) | buf_lens (2 bytes per buffer) | P | buf0 | P | buf1 | ... | bufN | P |
    //
    // P - Padding inserted to ensure each buffer is 8-byte aligned and the buffer size is a multiple
    //     of 8 bytes (so that the next chunk is 8-byte aligned).
    //
    // Each block has a u16 word of metadata.  The upper 12 bits contain the
    // # of 8-byte words in the block (if the block does not fill the final word
    // then up to 7 bytes of padding are added).  The lower 4 bits describe the log_2
    // number of values (e.g. if there are 1024 then the lower 4 bits will be
    // 0xA)  All blocks except the last must have power-of-two number of values.
    // This not only makes metadata smaller but it makes decoding easier since
    // batch sizes are typically a power of 2.  4 bits would allow us to express
    // up to 32Ki values.
    //
    // This means blocks can have 1 to 32Ki values and 8 - 32Ki bytes.
    //
    // All metadata words are serialized (as little endian) into a single buffer
    // of metadata values.
    //
    // If there is repetition then we also create a repetition index.  This is a
    // single buffer of integer vectors (stored in row major order).  There is one
    // entry for each chunk.  The size of the vector is based on the depth of random
    // access we want to support.
    //
    // A vector of size 2 is the minimum and will support row-based random access (e.g.
    // "take the 57th row").  A vector of size 3 will support 1 level of nested access
    // (e.g. "take the 3rd item in the 57th row").  A vector of size 4 will support 2
    // levels of nested access and so on.
    //
    // The first number in the vector is the number of top-level rows that complete in
    // the chunk.  The second number is the number of second-level rows that complete
    // after the final top-level row completed (or beginning of the chunk if no top-level
    // row completes in the chunk).  And so on.  The final number in the vector is always
    // the number of leftover items not covered by earlier entries in the vector.
    //
    // Currently we are limited to 0 levels of nested access but that will change in the
    // future.
    //
    // The repetition index and the chunk metadata are read at initialization time and
    // cached in memory.
    fn serialize_miniblocks(
        miniblocks: MiniBlockCompressed,
        rep: Option<Vec<CompressedLevelsChunk>>,
        def: Option<Vec<CompressedLevelsChunk>>,
        miniblock_chunk_size: MiniblockChunkSize,
    ) -> Result<SerializedMiniBlockPage> {
        let bytes_rep = rep
            .as_ref()
            .map(|rep| rep.iter().map(|r| r.data.len()).sum::<usize>())
            .unwrap_or(0);
        let bytes_def = def
            .as_ref()
            .map(|def| def.iter().map(|d| d.data.len()).sum::<usize>())
            .unwrap_or(0);
        let bytes_data = miniblocks.data.iter().map(|d| d.len()).sum::<usize>();
        let mut num_buffers = miniblocks.data.len();
        if rep.is_some() {
            num_buffers += 1;
        }
        if def.is_some() {
            num_buffers += 1;
        }
        // 2 bytes for the length of each buffer and up to 7 bytes of padding per buffer
        let max_extra = 9 * num_buffers;
        let mut data_buffer = Vec::with_capacity(bytes_rep + bytes_def + bytes_data + max_extra);
        let chunk_size_bytes = match miniblock_chunk_size {
            MiniblockChunkSize::U16 => 2,
            MiniblockChunkSize::U32 => 4,
        };
        let mut meta_buffer = Vec::with_capacity(miniblocks.chunks.len() * chunk_size_bytes);

        let mut rep_iter = rep.map(|r| r.into_iter());
        let mut def_iter = def.map(|d| d.into_iter());

        let mut buffer_offsets = vec![0; miniblocks.data.len()];
        for chunk in miniblocks.chunks {
            let start_pos = data_buffer.len();
            // Start of chunk should be aligned
            debug_assert_eq!(start_pos % MINIBLOCK_ALIGNMENT, 0);

            let rep = rep_iter.as_mut().map(|r| r.next().unwrap());
            let def = def_iter.as_mut().map(|d| d.next().unwrap());

            // Write the number of levels, or 0 if there is no rep/def
            let num_levels = rep
                .as_ref()
                .or(def.as_ref())
                .map_or(0, |chunk| chunk.num_levels);
            let num_levels = u16::try_from(num_levels).map_err(|_| {
                Error::invalid_input(format!(
                    "Mini-block cannot encode {num_levels} rep/def levels in one chunk. \
                     This usually means a top-level row contains too much nested structure \
                     for the current layout."
                ))
            })?;
            data_buffer.extend_from_slice(&num_levels.to_le_bytes());

            // Write the buffer lengths
            if let Some(rep) = rep.as_ref() {
                let bytes_rep = u16::try_from(rep.data.len()).map_err(|_| {
                    Error::internal(format!(
                        "Repetition buffer size ({} bytes) too large",
                        rep.data.len()
                    ))
                })?;
                data_buffer.extend_from_slice(&bytes_rep.to_le_bytes());
            }
            if let Some(def) = def.as_ref() {
                let bytes_def = u16::try_from(def.data.len()).map_err(|_| {
                    Error::internal(format!(
                        "Definition buffer size ({} bytes) too large",
                        def.data.len()
                    ))
                })?;
                data_buffer.extend_from_slice(&bytes_def.to_le_bytes());
            }

            if miniblock_chunk_size == MiniblockChunkSize::U32 {
                for &buffer_size in &chunk.buffer_sizes {
                    data_buffer.extend_from_slice(&buffer_size.to_le_bytes());
                }
            } else {
                for &buffer_size in &chunk.buffer_sizes {
                    let buffer_size = u16::try_from(buffer_size).map_err(|_| {
                        Error::internal(format!(
                            "Mini-block buffer size ({} bytes) too large for 16-bit metadata",
                            buffer_size
                        ))
                    })?;
                    data_buffer.extend_from_slice(&buffer_size.to_le_bytes());
                }
            }

            // Pad
            let add_padding = |data_buffer: &mut Vec<u8>| {
                let pad = pad_bytes::<MINIBLOCK_ALIGNMENT>(data_buffer.len());
                data_buffer.extend(iter::repeat_n(FILL_BYTE, pad));
            };
            add_padding(&mut data_buffer);

            // Write the buffers themselves
            if let Some(rep) = rep.as_ref() {
                data_buffer.extend_from_slice(&rep.data);
                add_padding(&mut data_buffer);
            }
            if let Some(def) = def.as_ref() {
                data_buffer.extend_from_slice(&def.data);
                add_padding(&mut data_buffer);
            }
            for (buffer_size, (buffer, buffer_offset)) in chunk
                .buffer_sizes
                .iter()
                .zip(miniblocks.data.iter().zip(buffer_offsets.iter_mut()))
            {
                let start = *buffer_offset;
                let end = start + *buffer_size as usize;
                *buffer_offset += *buffer_size as usize;
                data_buffer.extend_from_slice(&buffer[start..end]);
                add_padding(&mut data_buffer);
            }

            let chunk_bytes = data_buffer.len() - start_pos;
            let max_chunk_size = match miniblock_chunk_size {
                MiniblockChunkSize::U16 => 32 * 1024,
                MiniblockChunkSize::U32 => MAX_LARGE_MINIBLOCK_BYTES,
            };
            if chunk_bytes == 0 || chunk_bytes as u64 > max_chunk_size {
                return Err(Error::internal(format!(
                    "Mini-block chunk size {} bytes exceeds the {} byte metadata limit",
                    chunk_bytes, max_chunk_size
                )));
            }
            if chunk_bytes % MINIBLOCK_ALIGNMENT != 0 {
                return Err(Error::internal(format!(
                    "Mini-block chunk size {} bytes is not aligned to {} bytes",
                    chunk_bytes, MINIBLOCK_ALIGNMENT
                )));
            }
            if chunk.log_num_values > 15 {
                return Err(Error::internal(format!(
                    "Mini-block log_num_values {} exceeds the 4-bit metadata limit",
                    chunk.log_num_values
                )));
            }
            // We subtract 1 here from chunk_bytes because we want to be able to express
            // a size of 32KiB and not (32Ki - 8)B which is what we'd get otherwise with
            // 0xFFF
            let divided_bytes = chunk_bytes / MINIBLOCK_ALIGNMENT;
            let divided_bytes_minus_one = (divided_bytes - 1) as u64;

            let metadata = (divided_bytes_minus_one << 4) | chunk.log_num_values as u64;
            if miniblock_chunk_size == MiniblockChunkSize::U32 {
                meta_buffer.extend_from_slice(&(metadata as u32).to_le_bytes());
            } else {
                meta_buffer.extend_from_slice(&(metadata as u16).to_le_bytes());
            }
        }

        let data_buffer = LanceBuffer::from(data_buffer);
        let metadata_buffer = LanceBuffer::from(meta_buffer);

        Ok(SerializedMiniBlockPage {
            num_buffers: miniblocks.data.len() as u64,
            data: data_buffer,
            metadata: metadata_buffer,
        })
    }

    fn compress_miniblock_levels(
        repdef: &SerializedRepDefs,
        num_items: u64,
        compression_strategy: &dyn CompressionStrategy,
        chunks: &[MiniBlockChunk],
    ) -> Result<CompressedMiniBlockLevels> {
        let mut values_before = 0;
        let counts = chunks.iter().map(move |chunk| {
            let count = chunk.num_values(values_before, num_items);
            values_before += count;
            count
        });
        Self::compress_miniblock_levels_for_counts(repdef, compression_strategy, counts)
    }

    fn compress_miniblock_levels_for_counts(
        repdef: &SerializedRepDefs,
        compression_strategy: &dyn CompressionStrategy,
        counts: impl ExactSizeIterator<Item = u64> + Clone,
    ) -> Result<CompressedMiniBlockLevels> {
        let max_rep = repdef.def_meaning.iter().filter(|l| l.is_list()).count() as u16;
        let repetition = repdef
            .rep_slicer()
            .map(|slicer| {
                Self::compress_levels(slicer, compression_strategy, counts.clone(), max_rep)
            })
            .transpose()?;
        let definition = repdef
            .def_slicer()
            .map(|slicer| Self::compress_levels(slicer, compression_strategy, counts, 0))
            .transpose()?;
        Ok(CompressedMiniBlockLevels {
            repetition,
            definition,
        })
    }

    /// Compresses a buffer of levels into chunks
    ///
    /// If these are repetition levels then we also calculate the repetition index here (that
    /// is the third return value)
    fn compress_levels(
        mut levels: RepDefSlicer<'_>,
        compression_strategy: &dyn CompressionStrategy,
        counts: impl ExactSizeIterator<Item = u64>,
        // This will be 0 if we are compressing def levels
        max_rep: u16,
    ) -> Result<CompressedLevels> {
        let num_chunks = counts.len();
        let mut rep_index = if max_rep > 0 {
            Vec::with_capacity(num_chunks * 2)
        } else {
            vec![]
        };
        // Make the levels into a FixedWidth data block
        let num_levels = levels.num_levels() as u64;
        let levels_buf = levels.all_levels().clone();

        let mut fixed_width_block = FixedWidthDataBlock {
            data: levels_buf,
            bits_per_value: 16,
            num_values: num_levels,
            block_info: BlockInfo::new(),
        };
        // Compute statistics to enable optimal compression for rep/def levels
        fixed_width_block.compute_stat();

        let levels_block = DataBlock::FixedWidth(fixed_width_block);
        let levels_field = Field::new_arrow("", DataType::UInt16, false)?;
        // Pick a block compressor
        let compressor =
            compression_strategy.create_block_compressor(&levels_field, &levels_block)?;
        let mut compressor_desc = None;
        // Compress blocks of levels (sized according to the chunks)
        let mut level_chunks = Vec::with_capacity(num_chunks);
        for (chunk_idx, chunk_num_values) in counts.enumerate() {
            debug_assert!(chunk_num_values > 0);
            let is_final_chunk = chunk_idx + 1 == num_chunks;
            let chunk_levels = if !is_final_chunk {
                levels.slice_next(chunk_num_values as usize)
            } else {
                levels.slice_rest()
            };
            let num_chunk_levels = (chunk_levels.len() / 2) as u64;
            if max_rep > 0 {
                // If max_rep > 0 then we are working with rep levels and we need
                // to calculate the repetition index.  The repetition index for a
                // chunk is currently 2 values (in the future it may be more).
                //
                // The first value is the number of rows that _finish_ in the
                // chunk.
                //
                // The second value is the number of "leftovers" after the last
                // finished row in the chunk.
                let rep_values = chunk_levels.borrow_to_typed_slice::<u16>();
                let rep_values = rep_values.as_ref();

                // We skip 1 here because a max_rep at spot 0 doesn't count as a finished list (we
                // will count it in the previous chunk)
                let mut num_rows = rep_values.iter().skip(1).filter(|v| **v == max_rep).count();
                let num_leftovers = if !is_final_chunk {
                    rep_values
                        .iter()
                        .rev()
                        .position(|v| *v == max_rep)
                        // # of leftovers includes the max_rep spot
                        .map(|pos| pos + 1)
                        .unwrap_or(rep_values.len())
                } else {
                    // Last chunk can't have leftovers
                    0
                };

                if chunk_idx != 0 && rep_values.first() == Some(&max_rep) {
                    // This chunk starts with a new row and so, if we thought we had leftovers
                    // in the previous chunk, we were mistaken
                    // TODO: Can use unchecked here
                    let rep_len = rep_index.len();
                    if rep_index[rep_len - 1] != 0 {
                        // We thought we had leftovers but that was actually a full row
                        rep_index[rep_len - 2] += 1;
                        rep_index[rep_len - 1] = 0;
                    }
                }

                if is_final_chunk {
                    // The final list
                    num_rows += 1;
                }
                rep_index.push(num_rows as u64);
                rep_index.push(num_leftovers as u64);
            }
            let mut chunk_fixed_width = FixedWidthDataBlock {
                data: chunk_levels,
                bits_per_value: 16,
                num_values: num_chunk_levels,
                block_info: BlockInfo::new(),
            };
            chunk_fixed_width.compute_stat();
            let chunk_levels_block = DataBlock::FixedWidth(chunk_fixed_width);
            let (compressed_levels, chunk_compressor_desc) =
                compressor.compress(chunk_levels_block)?;
            if let Some(compressor_desc) = compressor_desc.as_ref() {
                if compressor_desc != &chunk_compressor_desc {
                    return Err(Error::internal(
                        "Rep/def block compressor changed encoding between chunks".to_string(),
                    ));
                }
            } else {
                compressor_desc = Some(chunk_compressor_desc);
            }
            let compressed_levels = compressed_levels.ok_or_else(|| {
                Error::internal(
                    "Rep/def block compressor selected a metadata-only codec".to_string(),
                )
            })?;
            level_chunks.push(CompressedLevelsChunk {
                data: compressed_levels,
                num_levels: num_chunk_levels,
            });
        }
        debug_assert_eq!(levels.num_levels_remaining(), 0);
        let rep_index = if rep_index.is_empty() {
            None
        } else {
            Some(LanceBuffer::reinterpret_vec(rep_index))
        };
        Ok(CompressedLevels {
            data: level_chunks,
            compression: compressor_desc.ok_or_else(|| {
                Error::internal("Rep/def compression produced no chunks".to_string())
            })?,
            rep_index,
        })
    }

    fn encode_simple_all_null(
        column_idx: u32,
        num_rows: u64,
        row_number: u64,
    ) -> Result<EncodedPage> {
        let description =
            EncodingUtils::constant_layout(&[DefinitionInterpretation::NullableItem], None);
        Ok(EncodedPage {
            column_idx,
            data: vec![],
            description: PageEncoding::from(description),
            num_rows,
            row_number,
        })
    }

    fn encode_complex_all_null_vals(
        data: &Arc<[u16]>,
        compression_strategy: &dyn CompressionStrategy,
    ) -> Result<(LanceBuffer, metadata::CompressiveEncoding)> {
        let buffer = LanceBuffer::reinterpret_slice(data.clone());
        let mut fixed_width_block = FixedWidthDataBlock {
            data: buffer,
            bits_per_value: 16,
            num_values: data.len() as u64,
            block_info: BlockInfo::new(),
        };
        fixed_width_block.compute_stat();

        let levels_block = DataBlock::FixedWidth(fixed_width_block);
        let levels_field = Field::new_arrow("", DataType::UInt16, false)?;
        let (compressed_buffer, encoding) =
            compress_required_block(compression_strategy, &levels_field, levels_block)?;
        Ok((compressed_buffer, encoding))
    }

    // Encodes a page where all values are null but we have rep/def
    // information that we need to store (e.g. to distinguish between
    // different kinds of null)
    fn encode_complex_all_null(
        column_idx: u32,
        repdef: crate::repdef::SerializedRepDefs,
        row_number: u64,
        num_rows: u64,
        complex_null_encoding: ComplexNullEncoding,
        compression_strategy: &dyn CompressionStrategy,
    ) -> Result<EncodedPage> {
        if complex_null_encoding == ComplexNullEncoding::RawLevels {
            let rep_bytes = if let Some(rep) = repdef.repetition_levels.as_ref() {
                LanceBuffer::reinterpret_slice(rep.clone())
            } else {
                LanceBuffer::empty()
            };

            let def_bytes = if let Some(def) = repdef.definition_levels.as_ref() {
                LanceBuffer::reinterpret_slice(def.clone())
            } else {
                LanceBuffer::empty()
            };

            let description = EncodingUtils::constant_layout(&repdef.def_meaning, None);
            return Ok(EncodedPage {
                column_idx,
                data: vec![rep_bytes, def_bytes],
                description: PageEncoding::from(description),
                num_rows,
                row_number,
            });
        }

        let (rep_bytes, rep_encoding, num_rep_values) = if let Some(rep) =
            repdef.repetition_levels.as_ref()
        {
            let num_values = rep.len() as u64;
            let (buffer, encoding) = Self::encode_complex_all_null_vals(rep, compression_strategy)?;
            (buffer, Some(encoding), num_values)
        } else {
            (LanceBuffer::empty(), None, 0)
        };

        let (def_bytes, def_encoding, num_def_values) = if let Some(def) =
            repdef.definition_levels.as_ref()
        {
            let num_values = def.len() as u64;
            let (buffer, encoding) = Self::encode_complex_all_null_vals(def, compression_strategy)?;
            (buffer, Some(encoding), num_values)
        } else {
            (LanceBuffer::empty(), None, 0)
        };

        let description = EncodingUtils::compressed_all_null_constant_layout(
            &repdef.def_meaning,
            rep_encoding,
            def_encoding,
            num_rep_values,
            num_def_values,
        );
        Ok(EncodedPage {
            column_idx,
            data: vec![rep_bytes, def_bytes],
            description: PageEncoding::from(description),
            num_rows,
            row_number,
        })
    }

    /// Compute the effective validity of every visible leaf slot (`def == 0` among `def <= max_visible_level`).
    ///
    /// Unlike [`Self::leaf_validity`], this intersects ancestor and leaf validity so layers like
    /// `[AllValidItem, NullableItem]` (non-nullable leaf inside a nullable parent struct) still
    /// exclude ancestor-null placeholder slots from per-value sampling and packing.
    fn visible_row_validity(
        repdef: &crate::repdef::SerializedRepDefs,
        num_visible_items: usize,
    ) -> Result<Option<BooleanBuffer>> {
        let Some(def_levels) = repdef.definition_levels.as_deref() else {
            return Ok(None);
        };
        let max_visible_level = repdef.max_visible_level.unwrap_or(u16::MAX);
        // When `max_visible_level == 0` (e.g. `NullableList<AllValidItem>`), every visible slot
        // already has `def == 0` and is valid.
        if max_visible_level == 0 {
            return Ok(None);
        }
        let mut validity = BooleanBufferBuilder::new(num_visible_items);
        let mut has_invalid = false;
        for &def in def_levels {
            if def <= max_visible_level {
                let is_valid = def == 0;
                has_invalid |= !is_valid;
                validity.append(is_valid);
            }
        }
        if validity.len() != num_visible_items {
            return Err(Error::internal(format!(
                "Visible row validity count {} does not match {} visible items",
                validity.len(),
                num_visible_items
            )));
        }
        if !has_invalid {
            return Ok(None);
        }
        Ok(Some(validity.finish()))
    }

    pub(super) fn leaf_validity(
        repdef: &crate::repdef::SerializedRepDefs,
        num_values: usize,
    ) -> Result<Option<BooleanBuffer>> {
        let rep = repdef
            .repetition_levels
            .as_ref()
            .map(|rep| rep.as_ref().to_vec());
        let def = repdef
            .definition_levels
            .as_ref()
            .map(|def| def.as_ref().to_vec());
        let mut unraveler = RepDefUnraveler::new(
            rep,
            def,
            repdef.def_meaning.clone().into(),
            num_values as u64,
        );
        if unraveler.is_all_valid() {
            return Ok(None);
        }
        let mut validity = BooleanBufferBuilder::new(num_values);
        unraveler.unravel_validity(&mut validity)?;
        Ok(Some(validity.finish()))
    }

    fn is_constant_values(
        arrays: &[ArrayRef],
        scalar: &ArrayRef,
        validity: Option<&BooleanBuffer>,
    ) -> Result<bool> {
        debug_assert_eq!(scalar.len(), 1);
        debug_assert_eq!(scalar.null_count(), 0);

        match scalar.data_type() {
            DataType::Boolean => {
                let mut global_idx = 0usize;
                let scalar_val = scalar.as_boolean().value(0);
                for arr in arrays {
                    let bool_arr = arr.as_boolean();
                    for i in 0..arr.len() {
                        let is_valid = validity.map(|v| v.value(global_idx)).unwrap_or(true);
                        global_idx += 1;
                        if !is_valid {
                            continue;
                        }
                        if bool_arr.value(i) != scalar_val {
                            return Ok(false);
                        }
                    }
                }
                Ok(true)
            }
            DataType::Utf8 => Self::is_constant_utf8::<i32>(arrays, scalar, validity),
            DataType::LargeUtf8 => Self::is_constant_utf8::<i64>(arrays, scalar, validity),
            DataType::Binary => Self::is_constant_binary::<i32>(arrays, scalar, validity),
            DataType::LargeBinary => Self::is_constant_binary::<i64>(arrays, scalar, validity),
            data_type => {
                let mut global_idx = 0usize;
                let Some(byte_width) = data_type.byte_width_opt() else {
                    return Ok(false);
                };
                let scalar_data = scalar.to_data();
                if scalar_data.buffers().len() != 1 || !scalar_data.child_data().is_empty() {
                    return Ok(false);
                }
                let scalar_bytes = scalar_data.buffers()[0].as_slice();
                if scalar_bytes.len() != byte_width {
                    return Ok(false);
                }

                for arr in arrays {
                    let data = arr.to_data();
                    if data.buffers().is_empty() {
                        return Ok(false);
                    }
                    let buf = data.buffers()[0].as_slice();
                    let base = data.offset();
                    for i in 0..arr.len() {
                        let is_valid = validity.map(|v| v.value(global_idx)).unwrap_or(true);
                        global_idx += 1;
                        if !is_valid {
                            continue;
                        }
                        let start = (base + i) * byte_width;
                        if buf[start..start + byte_width] != scalar_bytes[..] {
                            return Ok(false);
                        }
                    }
                }
                Ok(true)
            }
        }
    }

    fn is_constant_utf8<O: arrow_array::OffsetSizeTrait>(
        arrays: &[ArrayRef],
        scalar: &ArrayRef,
        validity: Option<&BooleanBuffer>,
    ) -> Result<bool> {
        debug_assert_eq!(scalar.len(), 1);
        let scalar_val = scalar.as_string::<O>().value(0).as_bytes();
        let mut global_idx = 0usize;
        for arr in arrays {
            let str_arr = arr.as_string::<O>();
            for i in 0..arr.len() {
                let is_valid = validity.map(|v| v.value(global_idx)).unwrap_or(true);
                global_idx += 1;
                if !is_valid {
                    continue;
                }
                if str_arr.value(i).as_bytes() != scalar_val {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }

    fn is_constant_binary<O: arrow_array::OffsetSizeTrait>(
        arrays: &[ArrayRef],
        scalar: &ArrayRef,
        validity: Option<&BooleanBuffer>,
    ) -> Result<bool> {
        debug_assert_eq!(scalar.len(), 1);
        let scalar_val = scalar.as_binary::<O>().value(0);
        let mut global_idx = 0usize;
        for arr in arrays {
            let bin_arr = arr.as_binary::<O>();
            for i in 0..arr.len() {
                let is_valid = validity.map(|v| v.value(global_idx)).unwrap_or(true);
                global_idx += 1;
                if !is_valid {
                    continue;
                }
                if bin_arr.value(i) != scalar_val {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }

    pub(super) fn find_constant_scalar(
        arrays: &[ArrayRef],
        validity: Option<&BooleanBuffer>,
    ) -> Result<Option<ArrayRef>> {
        if arrays.is_empty() {
            return Ok(None);
        }

        let global_scalar_idx = if let Some(validity) = validity {
            let Some(idx) = (0..validity.len()).find(|&i| validity.value(i)) else {
                return Ok(None);
            };
            idx
        } else {
            0
        };

        let mut idx_remaining = global_scalar_idx;
        let mut scalar_arr_idx = 0usize;
        while scalar_arr_idx < arrays.len() {
            let len = arrays[scalar_arr_idx].len();
            if idx_remaining < len {
                break;
            }
            idx_remaining -= len;
            scalar_arr_idx += 1;
        }

        if scalar_arr_idx >= arrays.len() {
            return Ok(None);
        }

        let scalar =
            lance_arrow::scalar::extract_scalar_value(&arrays[scalar_arr_idx], idx_remaining)?;
        if scalar.null_count() != 0 {
            return Ok(None);
        }
        if !Self::is_constant_values(arrays, &scalar, validity)? {
            return Ok(None);
        }
        Ok(Some(scalar))
    }

    fn resolve_dict_values_compression_metadata(
        field_metadata: &HashMap<String, String>,
        env_compression: Option<String>,
        env_compression_level: Option<String>,
    ) -> HashMap<String, String> {
        let mut metadata = HashMap::new();

        let compression = field_metadata
            .get(DICT_VALUES_COMPRESSION_META_KEY)
            .cloned()
            .or(env_compression)
            .unwrap_or_else(|| DEFAULT_DICT_VALUES_COMPRESSION.to_string());
        metadata.insert(COMPRESSION_META_KEY.to_string(), compression);

        if let Some(compression_level) = field_metadata
            .get(DICT_VALUES_COMPRESSION_LEVEL_META_KEY)
            .cloned()
            .or(env_compression_level)
        {
            metadata.insert(COMPRESSION_LEVEL_META_KEY.to_string(), compression_level);
        }

        metadata
    }

    pub(super) fn build_dict_values_compressor_field(field: &Field) -> Result<Field> {
        // This is an internal synthetic field used only to feed metadata into
        // `create_block_compressor` for dictionary values. The concrete type/name here
        // are not semantically meaningful; we rely on explicit metadata below to control
        // general compression selection for dictionary values.
        let mut dict_values_field = Field::new_arrow("", DataType::UInt16, false)?;
        dict_values_field.metadata = Self::resolve_dict_values_compression_metadata(
            &field.metadata,
            env::var(DICT_VALUES_COMPRESSION_ENV_VAR).ok(),
            env::var(DICT_VALUES_COMPRESSION_LEVEL_ENV_VAR).ok(),
        );
        Ok(dict_values_field)
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode_miniblock(
        column_idx: u32,
        field: &Field,
        compression_strategy: &dyn CompressionStrategy,
        data: DataBlock,
        repdef: crate::repdef::SerializedRepDefs,
        row_number: u64,
        dictionary_data: Option<DataBlock>,
        num_rows: u64,
        miniblock_chunk_size: MiniblockChunkSize,
    ) -> Result<EncodedPage> {
        if let DataBlock::AllNull(_null_block) = data {
            // We should not be using mini-block for all-null.  There are other structural
            // encodings for that.
            unreachable!()
        }

        let compressor = if dictionary_data.is_some() {
            compression_strategy.create_dictionary_index_compressor(field, &data)?
        } else {
            compression_strategy.create_miniblock_compressor(field, &data)?
        };
        Self::encode_miniblock_with_compressor(
            column_idx,
            field,
            compression_strategy,
            compressor.as_ref(),
            data,
            repdef,
            row_number,
            dictionary_data,
            num_rows,
            miniblock_chunk_size,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare_or_encode_miniblock(
        column_idx: u32,
        field: Arc<Field>,
        compression_strategy: Arc<dyn CompressionStrategy>,
        data: DataBlock,
        repdef: SerializedRepDefs,
        row_number: u64,
        dictionary_data: Option<DataBlock>,
        num_rows: u64,
        miniblock_chunk_size: MiniblockChunkSize,
        probe_permit: Option<DictProbePermit>,
    ) -> Result<DensePageEncoding> {
        if let DataBlock::AllNull(_null_block) = data {
            unreachable!()
        }

        let compressor = if dictionary_data.is_some() {
            compression_strategy.create_dictionary_index_compressor(&field, &data)?
        } else {
            compression_strategy.create_miniblock_compressor(&field, &data)?
        };
        if compressor.prefers_async(&data) {
            return Ok(DensePageEncoding::MiniBlock(Box::new(MiniBlockRequest {
                column_idx,
                field,
                compression_strategy,
                compressor: Arc::from(compressor),
                data,
                repdef,
                row_number,
                dictionary_data,
                num_rows,
                miniblock_chunk_size,
                _probe_permit: probe_permit,
                finalizer: PageFinalizer::None,
            })));
        }
        Self::encode_miniblock_with_compressor(
            column_idx,
            &field,
            compression_strategy.as_ref(),
            compressor.as_ref(),
            data,
            repdef,
            row_number,
            dictionary_data,
            num_rows,
            miniblock_chunk_size,
        )
        .map(DensePageEncoding::Encoded)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_miniblock_with_compressor(
        column_idx: u32,
        field: &Field,
        compression_strategy: &dyn CompressionStrategy,
        compressor: &dyn MiniBlockCompressor,
        data: DataBlock,
        repdef: crate::repdef::SerializedRepDefs,
        row_number: u64,
        dictionary_data: Option<DataBlock>,
        num_rows: u64,
        miniblock_chunk_size: MiniblockChunkSize,
    ) -> Result<EncodedPage> {
        let num_items = data.num_values();
        let common_chunk_buffers = u64::from(repdef.repetition_levels.is_some())
            + u64::from(repdef.definition_levels.is_some());
        let support_large_chunk = miniblock_chunk_size == MiniblockChunkSize::U32;
        let mut compression_context =
            MiniBlockCompressionContext::new(common_chunk_buffers, support_large_chunk, true);
        let minichunk_size = if support_large_chunk
            && dictionary_data.is_none()
            && matches!(
                &data,
                DataBlock::FixedWidth(_) | DataBlock::FixedSizeList(_)
            ) {
            compression_strategy.minichunk_size(field)?
        } else {
            None
        };
        if let Some(target) = minichunk_size {
            compression_context = compression_context.with_fixed_width_chunk_target(target);
        }
        // Keep a reference to the raw values only for this opt-in path. Dense
        // level counts can exceed the number of visible values, and each
        // compressed level buffer has its own u16 length in the chunk header.
        let retry_data =
            (minichunk_size.is_some() && common_chunk_buffers > 0).then(|| data.clone());
        let mut data = data;
        let (compressed_data, value_encoding, levels) = loop {
            let (compressed_data, value_encoding, cached) = if common_chunk_buffers == 0 {
                let (compressed, encoding) = compressor.compress(compression_context, data)?;
                (compressed, encoding, None)
            } else {
                let level_cache = MiniBlockLevelCache::new(&repdef, compression_strategy);
                let (compressed, encoding) = compressor.compress_with_chunk_levels(
                    compression_context,
                    data,
                    &level_cache,
                )?;
                let cached = level_cache.take_for(num_items, &compressed.chunks);
                (compressed, encoding, cached)
            };
            let chunks = &compressed_data.chunks;
            let levels = match cached {
                Some(levels) => levels,
                None => Self::compress_miniblock_levels(
                    &repdef,
                    num_items,
                    compression_strategy,
                    chunks,
                )?,
            };
            if let Some(raw) = &retry_data
                && fixed_width_chunk_size_is_configurable(&value_encoding)
                && !levels.fits_chunk_header()
                && let Some(first_chunk) = chunks.first()
                && compression_context
                    .reduce_fixed_width_chunk_limit(first_chunk.num_values(0, num_items))
            {
                data = raw.clone();
                continue;
            }
            break (compressed_data, value_encoding, levels);
        };

        Self::finish_miniblock(
            column_idx,
            field,
            compression_strategy,
            &repdef,
            row_number,
            dictionary_data,
            num_rows,
            num_items,
            miniblock_chunk_size,
            compressed_data,
            value_encoding,
            levels,
        )
    }

    pub(super) async fn encode_miniblock_async(request: MiniBlockRequest) -> Result<EncodedPage> {
        let MiniBlockRequest {
            column_idx,
            mut field,
            compression_strategy,
            compressor,
            mut data,
            mut repdef,
            row_number,
            mut dictionary_data,
            num_rows,
            miniblock_chunk_size,
            _probe_permit: mut probe_permit,
            mut finalizer,
        } = request;

        let num_items = data.num_values();
        let common_chunk_buffers = u64::from(repdef.repetition_levels.is_some())
            + u64::from(repdef.definition_levels.is_some());
        let support_large_chunk = miniblock_chunk_size == MiniblockChunkSize::U32;
        let mut compression_context =
            MiniBlockCompressionContext::new(common_chunk_buffers, support_large_chunk, true);
        let minichunk_size = if support_large_chunk
            && dictionary_data.is_none()
            && matches!(
                &data,
                DataBlock::FixedWidth(_) | DataBlock::FixedSizeList(_)
            ) {
            compression_strategy.minichunk_size(&field)?
        } else {
            None
        };
        if let Some(target) = minichunk_size {
            compression_context = compression_context.with_fixed_width_chunk_target(target);
        }
        let retry_data =
            (minichunk_size.is_some() && common_chunk_buffers > 0).then(|| data.clone());

        loop {
            let level_cache = (common_chunk_buffers > 0).then(|| {
                Arc::new(MiniBlockLevelCache::new(
                    repdef.clone(),
                    compression_strategy.clone(),
                ))
            });
            let (compressed_data, value_encoding) = match &level_cache {
                Some(level_cache) => {
                    compressor
                        .clone()
                        .compress_async_with_chunk_levels(
                            compression_context,
                            data,
                            level_cache.clone(),
                        )
                        .await?
                }
                None => {
                    compressor
                        .clone()
                        .compress_async(compression_context, data)
                        .await?
                }
            };
            let strategy = compression_strategy.clone();
            let has_retry = retry_data.is_some();
            let step = spawn_cpu(move || -> Result<_> {
                let cached = level_cache
                    .and_then(|cache| cache.take_for(num_items, &compressed_data.chunks));
                let levels = match cached {
                    Some(levels) => levels,
                    None => Self::compress_miniblock_levels(
                        &repdef,
                        num_items,
                        strategy.as_ref(),
                        &compressed_data.chunks,
                    )?,
                };
                if has_retry
                    && fixed_width_chunk_size_is_configurable(&value_encoding)
                    && !levels.fits_chunk_header()
                    && let Some(first_chunk) = compressed_data.chunks.first()
                    && compression_context
                        .reduce_fixed_width_chunk_limit(first_chunk.num_values(0, num_items))
                {
                    return Ok(MiniBlockAsyncStep::Retry(Box::new(MiniBlockRetryState {
                        compression_context,
                        repdef,
                        field,
                        dictionary_data,
                        probe_permit,
                        finalizer,
                    })));
                }
                let encoded = Self::finish_miniblock(
                    column_idx,
                    &field,
                    strategy.as_ref(),
                    &repdef,
                    row_number,
                    dictionary_data,
                    num_rows,
                    num_items,
                    miniblock_chunk_size,
                    compressed_data,
                    value_encoding,
                    levels,
                )?;
                drop(probe_permit);
                Ok(MiniBlockAsyncStep::Done(finalizer.finalize(encoded)?))
            })
            .await?;

            match step {
                MiniBlockAsyncStep::Done(page) => return Ok(page),
                MiniBlockAsyncStep::Retry(retry) => {
                    let MiniBlockRetryState {
                        compression_context: next_context,
                        repdef: next_repdef,
                        field: next_field,
                        dictionary_data: next_dict,
                        probe_permit: next_permit,
                        finalizer: next_finalizer,
                    } = *retry;
                    compression_context = next_context;
                    repdef = next_repdef;
                    field = next_field;
                    dictionary_data = next_dict;
                    probe_permit = next_permit;
                    finalizer = next_finalizer;
                    data = retry_data
                        .as_ref()
                        .ok_or_else(|| Error::internal("Missing retry data for mini-block"))?
                        .clone();
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_miniblock(
        column_idx: u32,
        field: &Field,
        compression_strategy: &dyn CompressionStrategy,
        repdef: &SerializedRepDefs,
        row_number: u64,
        dictionary_data: Option<DataBlock>,
        num_rows: u64,
        num_items: u64,
        miniblock_chunk_size: MiniblockChunkSize,
        compressed_data: MiniBlockCompressed,
        value_encoding: CompressiveEncoding,
        levels: CompressedMiniBlockLevels,
    ) -> Result<EncodedPage> {
        let CompressedMiniBlockLevels {
            repetition: mut compressed_rep,
            definition: mut compressed_def,
        } = levels;
        let rep_index = compressed_rep
            .as_mut()
            .and_then(|levels| levels.rep_index.take());
        let rep_index_depth = u32::from(rep_index.is_some());

        // TODO: Parquet sparsely encodes values here.  We could do the same but
        // then we won't have log2 values per chunk.  This means more metadata
        // and potentially more decoder asymmetry.  However, it may be worth
        // investigating at some point

        let rep_data = compressed_rep
            .as_mut()
            .map(|cr| std::mem::take(&mut cr.data));
        let def_data = compressed_def
            .as_mut()
            .map(|cd| std::mem::take(&mut cd.data));

        let serialized =
            Self::serialize_miniblocks(compressed_data, rep_data, def_data, miniblock_chunk_size)?;
        let has_large_chunk = miniblock_chunk_size == MiniblockChunkSize::U32;

        // Metadata, Data, Dictionary, (maybe) Repetition Index
        let mut data = Vec::with_capacity(4);
        data.push(serialized.metadata);
        data.push(serialized.data);

        if let Some(dictionary_data) = dictionary_data {
            let num_dictionary_items = dictionary_data.num_values();
            let dict_values_field = Self::build_dict_values_compressor_field(field)?;

            let (dictionary_buffer, dictionary_encoding) =
                compress_required_block(compression_strategy, &dict_values_field, dictionary_data)?;

            data.push(dictionary_buffer);
            if let Some(rep_index) = rep_index {
                data.push(rep_index);
            }

            let description = EncodingUtils::miniblock_layout(
                compressed_rep.map(|cr| cr.compression),
                compressed_def.map(|cd| cd.compression),
                value_encoding,
                rep_index_depth,
                serialized.num_buffers,
                Some((dictionary_encoding, num_dictionary_items)),
                &repdef.def_meaning,
                num_items,
                has_large_chunk,
            );
            Ok(EncodedPage {
                num_rows,
                column_idx,
                data,
                description: PageEncoding::from(description),
                row_number,
            })
        } else {
            let description = EncodingUtils::miniblock_layout(
                compressed_rep.map(|cr| cr.compression),
                compressed_def.map(|cd| cd.compression),
                value_encoding,
                rep_index_depth,
                serialized.num_buffers,
                None,
                &repdef.def_meaning,
                num_items,
                has_large_chunk,
            );

            if let Some(rep_index) = rep_index {
                let view = rep_index.borrow_to_typed_slice::<u64>();
                let total = view.as_chunks::<2>().0.iter().map(|c| c[0]).sum::<u64>();
                debug_assert_eq!(total, num_rows);

                data.push(rep_index);
            }

            Ok(EncodedPage {
                num_rows,
                column_idx,
                data,
                description: PageEncoding::from(description),
                row_number,
            })
        }
    }

    // For fixed-size data we encode < control word | data > for each value
    fn serialize_full_zip_fixed(
        fixed: FixedWidthDataBlock,
        mut repdef: ControlWordIterator,
        num_values: u64,
    ) -> Result<SerializedFullZip> {
        if !fixed.bits_per_value.is_multiple_of(8) {
            return Err(Error::invalid_input_source(
                format!(
                    "Full-zip fixed-width values must be byte aligned, got {} bits per value",
                    fixed.bits_per_value
                )
                .into(),
            ));
        }

        let bytes_per_value = fixed.bits_per_value as usize / 8;
        if repdef.bytes_per_word() == 0 && !repdef.has_repetition() {
            let expected_len = (num_values as usize)
                .checked_mul(bytes_per_value)
                .ok_or_else(|| {
                    Error::invalid_input("Full-zip fixed-width byte length overflows usize")
                })?;
            if fixed.data.len() != expected_len {
                return Err(Error::invalid_input(format!(
                    "Full-zip fixed-width buffer holds {} bytes, expected {expected_len}",
                    fixed.data.len()
                )));
            }
            return Ok(SerializedFullZip {
                values: fixed.data,
                repetition_index: None,
            });
        }

        let len = fixed.data.len() + repdef.bytes_per_word() * num_values as usize;
        let mut zipped_data = Vec::with_capacity(len);

        let max_rep_index_val = if repdef.has_repetition() {
            len as u64
        } else {
            // Setting this to 0 means we won't write a repetition index
            0
        };
        let mut rep_index_builder =
            BytepackedIntegerEncoder::with_capacity(num_values as usize + 1, max_rep_index_val);

        let mut offset = 0;

        if bytes_per_value == 0 {
            // No data, just dump the repdef into the buffer
            while let Some(control) = repdef.append_next(&mut zipped_data) {
                if control.is_new_row {
                    // We have finished a row
                    debug_assert!(offset <= len);
                    rep_index_builder.append_trusted(offset as u64);
                }
                offset = zipped_data.len();
            }
        } else {
            // We have data, zip it with the repdef
            let mut data_iter = fixed.data.chunks_exact(bytes_per_value);
            while let Some(control) = repdef.append_next(&mut zipped_data) {
                if control.is_new_row {
                    // We have finished a row
                    debug_assert!(offset <= len);
                    rep_index_builder.append_trusted(offset as u64);
                }
                if control.is_visible {
                    let value = data_iter.next().unwrap();
                    zipped_data.extend_from_slice(value);
                }
                offset = zipped_data.len();
            }
        }

        debug_assert_eq!(zipped_data.len(), len);
        // Put the final value in the rep index
        rep_index_builder.append_trusted(zipped_data.len() as u64);

        let zipped_data = LanceBuffer::from(zipped_data);
        let rep_index = rep_index_builder.into_data();
        let rep_index = if rep_index.is_empty() {
            None
        } else {
            Some(LanceBuffer::from(rep_index))
        };
        Ok(SerializedFullZip {
            values: zipped_data,
            repetition_index: rep_index,
        })
    }

    // For variable-size data we encode < control word | length | data > for each value
    //
    // In addition, we create a second buffer, the repetition index
    fn serialize_full_zip_variable(
        variable: VariableWidthBlock,
        mut repdef: ControlWordIterator,
        num_items: u64,
    ) -> Result<SerializedFullZip> {
        let bytes_per_offset = variable.bits_per_offset as usize / 8;
        if !variable.bits_per_offset.is_multiple_of(8) {
            return Err(Error::invalid_input_source(
                format!(
                    "Full-zip variable-width offsets must be byte aligned, got {} bits per offset",
                    variable.bits_per_offset
                )
                .into(),
            ));
        }
        let len = variable.data.len()
            + repdef.bytes_per_word() * num_items as usize
            + bytes_per_offset * variable.num_values as usize;
        let mut buf = Vec::with_capacity(len);

        let max_rep_index_val = len as u64;
        let mut rep_index_builder =
            BytepackedIntegerEncoder::with_capacity(num_items as usize + 1, max_rep_index_val);

        // TODO: byte pack the item lengths with varint encoding
        match bytes_per_offset {
            4 => {
                let offs = variable.offsets.borrow_to_typed_slice::<u32>();
                let mut rep_offset = 0;
                let mut windows_iter = offs.as_ref().windows(2);
                while let Some(control) = repdef.append_next(&mut buf) {
                    if control.is_new_row {
                        // We have finished a row
                        debug_assert!(rep_offset <= len);
                        rep_index_builder.append_trusted(rep_offset as u64);
                    }
                    if control.is_visible {
                        let window = windows_iter.next().unwrap();
                        if control.is_valid_item {
                            buf.extend_from_slice(&(window[1] - window[0]).to_le_bytes());
                            buf.extend_from_slice(
                                &variable.data[window[0] as usize..window[1] as usize],
                            );
                        }
                    }
                    rep_offset = buf.len();
                }
            }
            8 => {
                let offs = variable.offsets.borrow_to_typed_slice::<u64>();
                let mut rep_offset = 0;
                let mut windows_iter = offs.as_ref().windows(2);
                while let Some(control) = repdef.append_next(&mut buf) {
                    if control.is_new_row {
                        // We have finished a row
                        debug_assert!(rep_offset <= len);
                        rep_index_builder.append_trusted(rep_offset as u64);
                    }
                    if control.is_visible {
                        let window = windows_iter.next().unwrap();
                        if control.is_valid_item {
                            buf.extend_from_slice(&(window[1] - window[0]).to_le_bytes());
                            buf.extend_from_slice(
                                &variable.data[window[0] as usize..window[1] as usize],
                            );
                        }
                    }
                    rep_offset = buf.len();
                }
            }
            _ => {
                return Err(Error::invalid_input_source(
                    format!(
                        "Full-zip variable-width offsets must be 32 or 64 bits, got {} bits",
                        variable.bits_per_offset
                    )
                    .into(),
                ));
            }
        }

        // We might have saved a few bytes by not copying lengths when the length was zero.  However,
        // if we are over `len` then we have a bug.
        debug_assert!(buf.len() <= len);
        // Put the final value in the rep index
        rep_index_builder.append_trusted(buf.len() as u64);

        let zipped_data = LanceBuffer::from(buf);
        let rep_index = rep_index_builder.into_data();
        debug_assert!(!rep_index.is_empty());
        let rep_index = Some(LanceBuffer::from(rep_index));
        Ok(SerializedFullZip {
            values: zipped_data,
            repetition_index: rep_index,
        })
    }

    /// Serializes data into a single buffer according to the full-zip format which zips
    /// together the repetition, definition, and value data into a single buffer.
    fn serialize_full_zip(
        compressed_data: PerValueDataBlock,
        repdef: ControlWordIterator,
        num_items: u64,
    ) -> Result<SerializedFullZip> {
        match compressed_data {
            PerValueDataBlock::Fixed(fixed) => {
                Self::serialize_full_zip_fixed(fixed, repdef, num_items)
            }
            PerValueDataBlock::Variable(var) => {
                Self::serialize_full_zip_variable(var, repdef, num_items)
            }
        }
    }

    fn expand_boolean_to_bytes(fixed: FixedWidthDataBlock) -> FixedWidthDataBlock {
        debug_assert_eq!(fixed.bits_per_value, 1);
        let num_values = fixed.num_values as usize;
        let bool_buf = BooleanBuffer::new(fixed.data.into_buffer(), 0, num_values);
        let expanded: Vec<u8> = (0..num_values).map(|i| bool_buf.value(i) as u8).collect();
        FixedWidthDataBlock {
            data: LanceBuffer::from(expanded),
            bits_per_value: 8,
            num_values: fixed.num_values,
            block_info: BlockInfo::new(),
        }
    }

    /// Whether a fixed-size list of booleans must store a byte per item in full-zip.
    ///
    /// Full-zip copies whole bytes per row, so a row of bit-packed items must be a whole
    /// number of bytes, and the per-value decoder only splits byte-wide items away from
    /// item validity. A null-free list whose rows fill whole bytes stays bit-packed, the
    /// layout earlier writers produce for it.
    fn fsl_booleans_need_bytes(fsl: &FixedSizeListBlock) -> bool {
        let mut items_per_row = fsl.dimension;
        let mut has_item_validity = false;
        let mut child = fsl.child.as_ref();
        loop {
            match child {
                DataBlock::Nullable(nullable) => {
                    has_item_validity = true;
                    child = nullable.data.as_ref();
                }
                DataBlock::FixedSizeList(inner) => {
                    items_per_row = items_per_row.saturating_mul(inner.dimension);
                    child = inner.child.as_ref();
                }
                DataBlock::FixedWidth(fixed) => {
                    return fixed.bits_per_value == 1
                        && (has_item_validity || !items_per_row.is_multiple_of(8));
                }
                _ => return false,
            }
        }
    }

    /// Why a fixed-size list of booleans that needs byte-wide items cannot be
    /// written with a strategy that does not allow them.
    fn byte_wide_fsl_booleans_error(field: &Field) -> String {
        format!(
            "field '{}': this FixedSizeList<Boolean> column needs one byte per item in the \
             full-zip layout because its rows do not fill whole bytes or its items can be null. \
             Released 2.1 and 2.2 readers cannot read that layout, so write it with file \
             version 2.3",
            field.name
        )
    }

    /// Expands the bit-packed boolean items of a fixed-size list to one byte each,
    /// keeping every layer's validity.
    fn expand_fsl_booleans_to_bytes(data: DataBlock) -> DataBlock {
        match data {
            DataBlock::FixedWidth(fixed) if fixed.bits_per_value == 1 => {
                DataBlock::FixedWidth(Self::expand_boolean_to_bytes(fixed))
            }
            DataBlock::Nullable(nullable) => DataBlock::Nullable(NullableDataBlock {
                data: Box::new(Self::expand_fsl_booleans_to_bytes(*nullable.data)),
                nulls: nullable.nulls,
                block_info: nullable.block_info,
            }),
            DataBlock::FixedSizeList(fsl) => DataBlock::FixedSizeList(FixedSizeListBlock {
                child: Box::new(Self::expand_fsl_booleans_to_bytes(*fsl.child)),
                dimension: fsl.dimension,
            }),
            other => other,
        }
    }

    pub(super) fn encode_full_zip(
        column_idx: u32,
        field: &Field,
        compression_strategy: &dyn CompressionStrategy,
        data: DataBlock,
        repdef: crate::repdef::SerializedRepDefs,
        row_number: u64,
        num_lists: u64,
    ) -> Result<EncodedPage> {
        let request = Self::prepare_full_zip(
            column_idx,
            field,
            compression_strategy,
            data,
            repdef,
            row_number,
            num_lists,
        )?;
        let FullZipRequest {
            column_idx,
            data,
            compressor,
            validity,
            repdef,
            num_items,
            num_visible_items,
            row_number,
            num_rows,
            finalizer: _,
        } = request;
        let (compressed_data, value_encoding) =
            compressor.compress_with_validity(data, validity.as_ref())?;
        Self::finish_full_zip(
            column_idx,
            &repdef,
            compressed_data,
            value_encoding,
            num_items,
            num_visible_items,
            row_number,
            num_rows,
        )
    }

    pub(super) fn prepare_full_zip(
        column_idx: u32,
        field: &Field,
        compression_strategy: &dyn CompressionStrategy,
        data: DataBlock,
        repdef: SerializedRepDefs,
        row_number: u64,
        num_rows: u64,
    ) -> Result<FullZipRequest> {
        // To handle FSL we just flatten
        // let data = data.flatten();

        let (num_items, num_visible_items) =
            if let Some(rep_levels) = repdef.repetition_levels.as_ref() {
                // If there are rep levels there may be "invisible" items and we need to encode
                // rep_levels.len() things which might be larger than data.num_values()
                (rep_levels.len() as u64, data.num_values())
            } else {
                // If there are no rep levels then we encode data.num_values() things
                (data.num_values(), data.num_values())
            };

        // Full-zip requires byte-aligned values; expand 1-bit booleans to 1 byte each.
        let data = match data {
            DataBlock::FixedWidth(fixed) if fixed.bits_per_value == 1 => {
                DataBlock::FixedWidth(Self::expand_boolean_to_bytes(fixed))
            }
            DataBlock::FixedSizeList(fsl) if Self::fsl_booleans_need_bytes(&fsl) => {
                if !compression_strategy.allows_byte_wide_fsl_booleans() {
                    return Err(Error::not_supported_source(
                        Self::byte_wide_fsl_booleans_error(field).into(),
                    ));
                }
                Self::expand_fsl_booleans_to_bytes(DataBlock::FixedSizeList(fsl))
            }
            other => other,
        };

        let compressor: Arc<dyn PerValueCompressor> =
            Arc::from(compression_strategy.create_per_value(field, &data)?);
        let validity = if compressor.needs_row_validity() {
            Self::visible_row_validity(&repdef, data.num_values() as usize)?
        } else {
            None
        };
        Ok(FullZipRequest {
            column_idx,
            data,
            compressor,
            validity,
            repdef,
            num_items,
            num_visible_items,
            row_number,
            num_rows,
            finalizer: PageFinalizer::None,
        })
    }

    pub(super) async fn encode_full_zip_async(request: FullZipRequest) -> Result<EncodedPage> {
        let FullZipRequest {
            column_idx,
            data,
            compressor,
            validity,
            repdef,
            num_items,
            num_visible_items,
            row_number,
            num_rows,
            finalizer,
        } = request;
        let (compressed_data, value_encoding) = compressor
            .compress_with_validity_async(data, validity)
            .await?;

        spawn_cpu(move || {
            let encoded = Self::finish_full_zip(
                column_idx,
                &repdef,
                compressed_data,
                value_encoding,
                num_items,
                num_visible_items,
                row_number,
                num_rows,
            )?;
            finalizer.finalize(encoded)
        })
        .await
    }

    fn full_zip_control_words(
        repdef: &SerializedRepDefs,
        num_items: u64,
    ) -> ControlWordIterator<'_> {
        let max_rep = repdef
            .repetition_levels
            .as_ref()
            .map_or(0, |r| r.iter().max().copied().unwrap_or(0));
        let max_def = repdef
            .definition_levels
            .as_ref()
            .map_or(0, |d| d.iter().max().copied().unwrap_or(0));
        let max_visible_def = repdef.max_visible_level.unwrap_or(u16::MAX);
        build_control_word_iterator(
            repdef.repetition_levels.as_deref(),
            max_rep,
            repdef.definition_levels.as_deref(),
            max_def,
            max_visible_def,
            num_items as usize,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_full_zip(
        column_idx: u32,
        repdef: &SerializedRepDefs,
        compressed_data: PerValueDataBlock,
        value_encoding: CompressiveEncoding,
        num_items: u64,
        num_visible_items: u64,
        row_number: u64,
        num_lists: u64,
    ) -> Result<EncodedPage> {
        let repdef_iter = Self::full_zip_control_words(repdef, num_items);
        let bits_rep = repdef_iter.bits_rep();
        let bits_def = repdef_iter.bits_def();

        let description = match &compressed_data {
            PerValueDataBlock::Fixed(fixed) => EncodingUtils::fixed_full_zip_layout(
                bits_rep,
                bits_def,
                fixed.bits_per_value as u32,
                value_encoding,
                &repdef.def_meaning,
                num_items as u32,
                num_visible_items as u32,
            ),
            PerValueDataBlock::Variable(variable) => EncodingUtils::variable_full_zip_layout(
                bits_rep,
                bits_def,
                variable.bits_per_offset as u32,
                value_encoding,
                &repdef.def_meaning,
                num_items as u32,
                num_visible_items as u32,
            ),
        };

        let zipped = Self::serialize_full_zip(compressed_data, repdef_iter, num_items)?;

        let data = if let Some(repindex) = zipped.repetition_index {
            vec![zipped.values, repindex]
        } else {
            vec![zipped.values]
        };

        Ok(EncodedPage {
            num_rows: num_lists,
            column_idx,
            data,
            description: PageEncoding::from(description),
            row_number,
        })
    }

    /// Configured dictionary entry limit for the physical values in the candidate page.
    pub(super) fn dictionary_entry_limit(num_values: u64, field: &Field) -> u64 {
        let divisor: u64 = field
            .metadata
            .get(DICT_DIVISOR_META_KEY)
            .and_then(|val| val.parse().ok())
            .or_else(|| {
                env::var("LANCE_ENCODING_DICT_DIVISOR")
                    .ok()
                    .and_then(|val| val.parse().ok())
            })
            .unwrap_or(DEFAULT_DICT_DIVISOR);

        let max_cardinality: u64 = env::var("LANCE_ENCODING_DICT_MAX_CARDINALITY")
            .ok()
            .and_then(|val| val.parse().ok())
            .unwrap_or(DEFAULT_DICT_MAX_CARDINALITY);

        num_values
            .checked_div(divisor.max(1))
            .unwrap_or(0)
            .min(max_cardinality)
    }

    pub(super) fn explicit_dictionary_min_values() -> Option<u64> {
        env::var("LANCE_ENCODING_DICT_TOO_SMALL")
            .ok()
            .and_then(|val| val.parse().ok())
    }

    pub(super) fn dictionary_min_values() -> u64 {
        Self::explicit_dictionary_min_values().unwrap_or(100)
    }

    /// Largest encoded-to-raw size ratio at which a dictionary is kept.
    ///
    /// Field metadata wins over the environment, and unparsable text in either falls through.
    fn dictionary_size_ratio(field: &Field) -> Result<f64> {
        let ratio = field
            .metadata
            .get(DICT_SIZE_RATIO_META_KEY)
            .and_then(|val| val.parse::<f64>().ok())
            .or_else(|| {
                env::var("LANCE_ENCODING_DICT_SIZE_RATIO")
                    .ok()
                    .and_then(|val| val.parse().ok())
            })
            .unwrap_or(DEFAULT_DICT_SIZE_RATIO);
        if ratio <= 0.0 || ratio > 1.0 {
            return Err(Error::invalid_input(format!(
                "Field '{}' has a dictionary size ratio of {ratio}; expected a value in (0, 1] \
                 from {DICT_SIZE_RATIO_META_KEY} or LANCE_ENCODING_DICT_SIZE_RATIO",
                field.name
            )));
        }
        Ok(ratio)
    }

    fn max_dictionary_bytes(field: &Field) -> Result<usize> {
        let Some(raw) = field.metadata.get(DICT_MAX_SIZE_META_KEY) else {
            return Ok(DEFAULT_DICT_MAX_SIZE_BYTES);
        };
        raw.parse().map_err(|error| {
            Error::invalid_input(format!(
                "Field '{}' has {DICT_MAX_SIZE_META_KEY}='{raw}'; expected a byte count: {error}",
                field.name
            ))
        })
    }

    fn resolve_streaming_dict_config(&self) -> Result<Option<StreamingDictConfig>> {
        if !self.allows_dictionary {
            return Ok(None);
        }
        if self.accumulation_queue.cache_bytes() < MIN_STREAMING_DICT_CACHE_BYTES {
            return Ok(None);
        }
        let data_type = self.field.data_type();
        let bits_per_offset = match data_type {
            DataType::Utf8 | DataType::Binary => 32,
            DataType::LargeUtf8 | DataType::LargeBinary => 64,
            _ => return Ok(None),
        };
        if self
            .field
            .metadata
            .get(COMPRESSION_META_KEY)
            .is_some_and(|scheme| scheme == PCODEC_COMPRESSION)
        {
            return Ok(None);
        }
        if self
            .encoding_metadata
            .get(STRUCTURAL_ENCODING_META_KEY)
            .is_some_and(|requested| requested.eq_ignore_ascii_case(STRUCTURAL_ENCODING_SPARSE))
        {
            return Ok(None);
        }
        let divisor: u64 = self
            .field
            .metadata
            .get(DICT_DIVISOR_META_KEY)
            .and_then(|val| val.parse().ok())
            .or_else(|| {
                env::var("LANCE_ENCODING_DICT_DIVISOR")
                    .ok()
                    .and_then(|val| val.parse().ok())
            })
            .unwrap_or(DEFAULT_DICT_DIVISOR);
        let max_cardinality: u64 = env::var("LANCE_ENCODING_DICT_MAX_CARDINALITY")
            .ok()
            .and_then(|val| val.parse().ok())
            .unwrap_or(DEFAULT_DICT_MAX_CARDINALITY);
        let threshold_ratio = Self::dictionary_size_ratio(&self.field)?;
        let max_dict_bytes = Self::max_dictionary_bytes(&self.field)?;
        let explicit_min_values = Self::explicit_dictionary_min_values();
        let min_values = explicit_min_values.unwrap_or(100);
        Ok(Some(StreamingDictConfig {
            data_type,
            bits_per_offset,
            divisor,
            max_cardinality,
            threshold_ratio,
            max_dict_bytes,
            cache_bytes_per_column: self.accumulation_queue.cache_bytes(),
            explicit_min_values,
            min_values,
        }))
    }

    pub(super) fn try_dictionary_encode(
        data: &DataBlock,
        field: &Field,
        policy: DictionaryEncodingPolicy,
        num_fallback_values: u64,
        probe_permit: &mut Option<DictProbePermit>,
    ) -> Result<Option<(DataBlock, DataBlock)>> {
        // pcodec encodes repeated values cheaply and compresses far better than a
        // dictionary of float vectors, so an explicit pcodec request wins.
        if field
            .metadata
            .get(COMPRESSION_META_KEY)
            .is_some_and(|scheme| scheme == PCODEC_COMPRESSION)
        {
            return Ok(None);
        }
        if policy == DictionaryEncodingPolicy::Planar
            && let DataBlock::FixedSizeList(fsl) = data
        {
            if data.num_values() < Self::dictionary_min_values() {
                return Ok(None);
            }
            // The existing per-value representation retains nested dimensions and
            // child validity. Byte-aligned leaves permit exact whole-row keys.
            let mut child = fsl.child.as_ref();
            loop {
                child = match child {
                    DataBlock::FixedSizeList(inner) => inner.child.as_ref(),
                    DataBlock::Nullable(inner) => inner.data.as_ref(),
                    DataBlock::FixedWidth(inner) if inner.bits_per_value.is_multiple_of(8) => break,
                    DataBlock::AllNull(_) => break,
                    _ => return Ok(None),
                };
            }
            let (PerValueDataBlock::Fixed(values), encoding) =
                PerValueCompressor::compress(&ValueEncoder::default(), data.clone())?
            else {
                return Err(Error::internal(
                    "Fixed-size-list rows must have fixed width",
                ));
            };
            let block = DataBlock::FixedWidth(values.clone());
            let Some(mut budget) = Self::should_dictionary_encode(&block, field, policy)? else {
                return Ok(None);
            };
            // Sparse zipped pages store only materialized rows. Dictionary indices
            // still cover every slot, so both indices and hidden dictionary items
            // must fit the budget for that compact payload, not the Arrow buffers.
            debug_assert!(num_fallback_values <= values.num_values);
            budget.max_encoded_size = (budget.max_encoded_size as u128
                * num_fallback_values as u128
                / values.num_values as u128) as usize;
            let Some((indices, items)) =
                dict::encode_fixed_rows(&values, budget.max_dict_entries, budget.max_encoded_size)
            else {
                return Ok(None);
            };
            let Some(metadata::compressive_encoding::Compression::FixedSizeList(description)) =
                encoding.compression
            else {
                return Err(Error::internal("Fixed-size-list row encoding is missing"));
            };
            let count = items.num_values;
            let items = FixedPerValueDecompressor::decompress(
                &ValueDecompressor::from_fsl(&description)?,
                items,
                count,
            )?;
            return Ok(Some((indices, items)));
        }
        Ok(
            Self::should_dictionary_encode(data, field, policy)?.and_then(|budget| {
                let encoded = dict::dictionary_encode(
                    data,
                    budget.max_dict_entries,
                    budget.max_encoded_size,
                    budget.max_dict_bytes,
                )?;
                *probe_permit = budget.probe_permit;
                Some(encoded)
            }),
        )
    }

    pub(super) fn should_dictionary_encode(
        data_block: &DataBlock,
        field: &Field,
        dictionary_policy: DictionaryEncodingPolicy,
    ) -> Result<Option<DictEncodingBudget>> {
        const DEFAULT_SAMPLE_SIZE: usize = 4096;
        const DEFAULT_SAMPLE_UNIQUE_RATIO: f64 = 0.98;

        // Since we only dictionary encode FixedWidth and VariableWidth blocks for now, we skip
        // estimating the size for other types.
        match data_block {
            DataBlock::FixedWidth(fixed) => {
                if matches!(fixed.bits_per_value, 32 | 64)
                    && dictionary_policy == DictionaryEncodingPolicy::LegacyU16
                {
                    return Ok(None);
                }
                let vector = dictionary_policy == DictionaryEncodingPolicy::Planar
                    && matches!(field.data_type(), DataType::FixedSizeList(_, _));
                if !vector && !matches!(fixed.bits_per_value, 32 | 64 | 128) {
                    return Ok(None);
                }
                if fixed.bits_per_value % 8 != 0 {
                    return Ok(None);
                }
            }
            DataBlock::VariableWidth(var) => {
                if var.bits_per_offset != 32 && var.bits_per_offset != 64 {
                    return Ok(None);
                }
            }
            _ => return Ok(None),
        }

        // Don't dictionary encode tiny arrays.
        let too_small = Self::dictionary_min_values();
        if data_block.num_values() < too_small {
            return Ok(None);
        }

        let num_values = data_block.num_values();

        let threshold_cardinality = Self::dictionary_entry_limit(num_values, field);
        if threshold_cardinality == 0 {
            return Ok(None);
        }

        let threshold_ratio = Self::dictionary_size_ratio(field)?;

        let data_size = data_block.data_size();
        if data_size == 0 {
            return Ok(None);
        }

        let max_encoded_size = (data_size as f64 * threshold_ratio) as u64;
        let Ok(max_encoded_size) = usize::try_from(max_encoded_size) else {
            return Ok(None);
        };

        let max_dict_bytes = Self::max_dictionary_bytes(field)?;

        let Ok(max_dict_entries) = u32::try_from(threshold_cardinality.min(i32::MAX as u64)) else {
            return Ok(None);
        };
        let budget = DictEncodingBudget {
            max_dict_entries,
            max_encoded_size,
            max_dict_bytes,
            probe_permit: None,
        };

        // A repeated sample can come from either a small dictionary or a high-cardinality
        // page with short runs. Its unique ratio cannot be extrapolated to the whole page.
        // Planar leaves that decision to bounded dictionary construction.
        let Some(sample_unique_ratio) = Self::sample_unique_ratio(data_block, DEFAULT_SAMPLE_SIZE)
        else {
            return Ok(None);
        };
        if let Some(sample_unique_ratio) = sample_unique_ratio {
            if sample_unique_ratio >= DEFAULT_SAMPLE_UNIQUE_RATIO {
                return Ok(None);
            }

            // Preserve the existing candidate selection for legacy writers.
            if dictionary_policy != DictionaryEncodingPolicy::Planar {
                let projected_cardinality = (sample_unique_ratio * num_values as f64).ceil() as u64;
                if projected_cardinality > threshold_cardinality {
                    return Ok(match dictionary_policy {
                        DictionaryEncodingPolicy::BoundedU32 => budget.bounded_probe(data_block),
                        _ => None,
                    });
                }
            }
        }

        Ok(Some(budget))
    }

    /// Samples whether a page looks near-unique before attempting dictionary encoding.
    ///
    /// The probe uses deterministic block sampling (not RNG sampling), which keeps
    /// the check cheap and reproducible across runs. The result is only a gate for
    /// whether we try dictionary encoding, not a cardinality statistic.
    /// Returns `Some(None)` when there are too few reliable samples or the block type does not
    /// support dictionary encoding. Returns `None` for malformed data.
    fn sample_unique_ratio(data_block: &DataBlock, max_samples: usize) -> Option<Option<f64>> {
        use std::collections::HashSet;
        use std::hash::{BuildHasherDefault, Hasher};

        #[derive(Default)]
        struct FastSampleHasher(u64);

        impl Hasher for FastSampleHasher {
            #[inline]
            fn finish(&self) -> u64 {
                self.0
            }

            #[inline]
            fn write(&mut self, bytes: &[u8]) {
                self.0 = xxhash_rust::xxh3::xxh3_64(bytes);
            }

            #[inline]
            fn write_u64(&mut self, i: u64) {
                let mut x = i;
                x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
                x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
                self.0 = x ^ (x >> 31);
            }

            #[inline]
            fn write_u128(&mut self, i: u128) {
                let lo = i as u64;
                let hi = (i >> 64) as u64;
                self.write_u64(lo ^ hi.wrapping_mul(0x9e3779b97f4a7c15));
            }
        }

        #[derive(Default)]
        struct IdentityU64Hasher(u64);

        impl Hasher for IdentityU64Hasher {
            #[inline]
            fn finish(&self) -> u64 {
                self.0
            }

            #[inline]
            fn write(&mut self, bytes: &[u8]) {
                self.0 = xxhash_rust::xxh3::xxh3_64(bytes);
            }

            #[inline]
            fn write_u64(&mut self, i: u64) {
                self.0 = i;
            }
        }

        type FastSampleSet<K> = HashSet<K, BuildHasherDefault<FastSampleHasher>>;
        type PrehashedSet = HashSet<u64, BuildHasherDefault<IdentityU64Hasher>>;

        const NUM_SAMPLE_BLOCKS: usize = 32;
        const MIN_RELIABLE_SAMPLES: usize = 1024;

        let num_values = usize::try_from(data_block.num_values()).ok()?;
        if num_values == 0 {
            return Some(None);
        }

        let sample_count = num_values.min(max_samples).max(1);
        if sample_count < MIN_RELIABLE_SAMPLES {
            return Some(None);
        }

        let block_count = NUM_SAMPLE_BLOCKS.min(sample_count).min(num_values).max(1);
        let samples_per_block = (sample_count / block_count).max(1);

        let mut total_samples = 0usize;
        for block_idx in 0..block_count {
            let block_start = block_idx * num_values / block_count;
            let next_block_start = ((block_idx + 1) * num_values / block_count).min(num_values);
            let block_len = next_block_start.saturating_sub(block_start);
            total_samples += samples_per_block.min(block_len);
        }

        if total_samples < MIN_RELIABLE_SAMPLES {
            return Some(None);
        }

        let for_each_block = |visit: &mut dyn FnMut(usize, usize) -> Option<()>| -> Option<()> {
            for block_idx in 0..block_count {
                let block_start = block_idx * num_values / block_count;
                let next_block_start = ((block_idx + 1) * num_values / block_count).min(num_values);
                let block_len = next_block_start.saturating_sub(block_start);
                let count = samples_per_block.min(block_len);
                if count > 0 {
                    visit(block_start, block_start + count)?;
                }
            }
            Some(())
        };

        let ratio = match data_block {
            DataBlock::FixedWidth(fixed) => match fixed.bits_per_value {
                64 => {
                    let values = fixed.data.borrow_to_typed_slice::<u64>();
                    let values = values.as_ref();
                    let mut unique = FastSampleSet::<u64>::with_capacity_and_hasher(
                        total_samples,
                        BuildHasherDefault::default(),
                    );
                    for_each_block(&mut |start, end| {
                        let slice = values.get(start..end)?;
                        for &v in slice {
                            unique.insert(v);
                        }
                        Some(())
                    })?;
                    unique.len() as f64 / total_samples as f64
                }
                128 => {
                    let values = fixed.data.borrow_to_typed_slice::<u128>();
                    let values = values.as_ref();
                    let mut unique = FastSampleSet::<u128>::with_capacity_and_hasher(
                        total_samples,
                        BuildHasherDefault::default(),
                    );
                    for_each_block(&mut |start, end| {
                        let slice = values.get(start..end)?;
                        for &v in slice {
                            unique.insert(v);
                        }
                        Some(())
                    })?;
                    unique.len() as f64 / total_samples as f64
                }
                bits if bits > 0 && bits.is_multiple_of(8) => {
                    let width = usize::try_from(bits / 8).ok()?;
                    let mut unique = PrehashedSet::with_capacity_and_hasher(
                        total_samples,
                        BuildHasherDefault::default(),
                    );
                    for_each_block(&mut |start, end| {
                        let byte_start = start.checked_mul(width)?;
                        let byte_end = end.checked_mul(width)?;
                        let bytes = fixed.data.get(byte_start..byte_end)?;
                        for chunk in bytes.chunks_exact(width) {
                            unique.insert(xxhash_rust::xxh3::xxh3_64(chunk));
                        }
                        Some(())
                    })?;
                    unique.len() as f64 / total_samples as f64
                }
                _ => return Some(None),
            },
            DataBlock::VariableWidth(var) => {
                use xxhash_rust::xxh3::xxh3_64;

                let mut unique = PrehashedSet::with_capacity_and_hasher(
                    total_samples,
                    BuildHasherDefault::default(),
                );
                let raw_data = var.data.as_ref();
                match var.bits_per_offset {
                    32 => {
                        let offsets_ref = var.offsets.borrow_to_typed_slice::<u32>();
                        let offsets: &[u32] = offsets_ref.as_ref();
                        for_each_block(&mut |start, end| {
                            let win_slice = offsets.get(start..=end)?;
                            for win in win_slice.windows(2) {
                                let s = usize::try_from(win[0]).ok()?;
                                let e = usize::try_from(win[1]).ok()?;
                                if s > e || e > raw_data.len() {
                                    return None;
                                }
                                unique.insert(xxh3_64(&raw_data[s..e]));
                            }
                            Some(())
                        })?;
                    }
                    64 => {
                        let offsets_ref = var.offsets.borrow_to_typed_slice::<u64>();
                        let offsets: &[u64] = offsets_ref.as_ref();
                        for_each_block(&mut |start, end| {
                            let win_slice = offsets.get(start..=end)?;
                            for win in win_slice.windows(2) {
                                let s = usize::try_from(win[0]).ok()?;
                                let e = usize::try_from(win[1]).ok()?;
                                if s > e || e > raw_data.len() {
                                    return None;
                                }
                                unique.insert(xxh3_64(&raw_data[s..e]));
                            }
                            Some(())
                        })?;
                    }
                    _ => return Some(None),
                }
                unique.len() as f64 / total_samples as f64
            }
            _ => return Some(None),
        };

        Some(Some(ratio))
    }

    fn slice_repdef(repdef: &SerializedRepDefs, range: Range<usize>) -> SerializedRepDefs {
        let repetition_levels = repdef
            .repetition_levels
            .as_ref()
            .map(|levels| levels[range.clone()].to_vec());
        let definition_levels = repdef
            .definition_levels
            .as_ref()
            .map(|levels| levels[range].to_vec());
        SerializedRepDefs::new_with_fixed_size_list_levels(
            repetition_levels,
            definition_levels,
            repdef.def_meaning.clone(),
            repdef.has_fixed_size_list_levels(),
        )
    }

    fn slice_arrays(
        arrays: &[ArrayRef],
        value_start: u64,
        num_values: u64,
    ) -> Result<Vec<ArrayRef>> {
        if num_values == 0 {
            return Ok(Vec::new());
        }

        let mut values_to_skip = usize::try_from(value_start).map_err(|_| {
            Error::invalid_input(format!("Value start {} is too large", value_start))
        })?;
        let mut values_remaining = usize::try_from(num_values).map_err(|_| {
            Error::invalid_input(format!("Value count {} is too large", num_values))
        })?;
        let mut sliced = Vec::new();

        for array in arrays {
            if values_to_skip >= array.len() {
                values_to_skip -= array.len();
                continue;
            }

            let offset = values_to_skip;
            let len = (array.len() - offset).min(values_remaining);
            sliced.push(array.slice(offset, len));
            values_remaining -= len;
            values_to_skip = 0;

            if values_remaining == 0 {
                break;
            }
        }

        if values_remaining != 0 {
            return Err(Error::internal(format!(
                "Page split requested {} values starting at {}, but the page did not contain enough values",
                num_values, value_start
            )));
        }

        Ok(sliced)
    }

    pub(super) fn split_dense_pages(
        ctx: &PrimitivePlanContext<'_>,
        arrays: Vec<ArrayRef>,
        repdef: SerializedRepDefs,
        budget: MiniBlockRepDefBudget,
        row_number: u64,
        num_rows: u64,
    ) -> Result<Vec<PrimitivePageData>> {
        if budget == MiniBlockRepDefBudget::WithinBudget
            && let Some(counts) = wide_value_page_counts(ctx, &arrays, &repdef, num_rows)?
        {
            let mut pages = Vec::with_capacity(counts.len());
            let mut start = 0;
            for count in counts {
                let end = start + count;
                pages.push(PrimitivePageData {
                    arrays: Self::slice_arrays(&arrays, start as u64, count as u64)?,
                    pre_encoded: None,
                    structure: PrimitivePageStructure::Dense {
                        repdef: Self::slice_repdef(&repdef, start..end),
                        single_row_miniblock_repdef_levels: None,
                    },
                    row_number: row_number + start as u64,
                    num_rows: count as u64,
                });
                start = end;
            }
            return Ok(pages);
        }
        Self::split_pages_for_miniblock_repdef_budget(arrays, repdef, budget, row_number, num_rows)
    }

    fn split_pages_for_miniblock_repdef_budget(
        arrays: Vec<ArrayRef>,
        repdef: SerializedRepDefs,
        budget: MiniBlockRepDefBudget,
        row_number: u64,
        num_rows: u64,
    ) -> Result<Vec<PrimitivePageData>> {
        if budget == MiniBlockRepDefBudget::WithinBudget {
            return Ok(vec![PrimitivePageData {
                arrays,
                pre_encoded: None,
                structure: PrimitivePageStructure::Dense {
                    repdef,
                    single_row_miniblock_repdef_levels: None,
                },
                row_number,
                num_rows,
            }]);
        }
        if let MiniBlockRepDefBudget::SingleRowOverBudget(num_levels) = budget {
            return Ok(vec![PrimitivePageData {
                arrays,
                pre_encoded: None,
                structure: PrimitivePageStructure::Dense {
                    repdef,
                    single_row_miniblock_repdef_levels: Some(num_levels),
                },
                row_number,
                num_rows,
            }]);
        }

        let MiniBlockRepDefBudget::RequiresPageSplit(splits) = budget else {
            unreachable!();
        };

        let mut pages = Vec::with_capacity(splits.len());
        for split in splits {
            let arrays = Self::slice_arrays(&arrays, split.value_start, split.num_values)?;
            let repdef = Self::slice_repdef(&repdef, split.level_range);
            pages.push(PrimitivePageData {
                arrays,
                pre_encoded: None,
                structure: PrimitivePageStructure::Dense {
                    repdef,
                    single_row_miniblock_repdef_levels: None,
                },
                row_number: row_number + split.row_start,
                num_rows: split.num_rows,
            });
        }
        Ok(pages)
    }

    pub(super) fn encode_dense_page(
        ctx: PrimitiveEncodeContext,
        page: PrimitivePageData,
        compression_strategy: Arc<dyn CompressionStrategy>,
        miniblock_chunk_size: MiniblockChunkSize,
        complex_null_encoding: ComplexNullEncoding,
        dictionary_policy: DictionaryEncodingPolicy,
    ) -> Result<DensePageEncoding> {
        let PrimitiveEncodeContext {
            column_idx,
            field,
            encoding_metadata,
            is_simple_validity,
            has_repdef_info,
            buffer_alignment,
        } = ctx;
        let PrimitivePageData {
            arrays,
            pre_encoded,
            structure,
            row_number,
            num_rows,
        } = page;
        let full_zip_request = |data, repdef| {
            Self::prepare_full_zip(
                column_idx,
                &field,
                compression_strategy.as_ref(),
                data,
                repdef,
                row_number,
                num_rows,
            )
        };

        let (repdef, single_row_miniblock_repdef_levels) = match structure {
            PrimitivePageStructure::Dense {
                repdef,
                single_row_miniblock_repdef_levels,
            } => (repdef, single_row_miniblock_repdef_levels),
            PrimitivePageStructure::Sparse { .. } => {
                unreachable!("dense atom received sparse page")
            }
        };

        // Fast dispatch for pages already encoded by `StreamingDictAccumulator`,
        // skipping `leaf_validity` cloning, `DataBlock::from_arrays`, and re-hashing.
        if let Some(pre) = pre_encoded {
            return match pre {
                PreEncodedPage::AllNull { num_values } => (if is_simple_validity {
                    Self::encode_simple_all_null(column_idx, num_values, row_number)
                } else {
                    Self::encode_complex_all_null(
                        column_idx,
                        repdef,
                        row_number,
                        num_rows,
                        complex_null_encoding,
                        compression_strategy.as_ref(),
                    )
                })
                .map(DensePageEncoding::Encoded),
                PreEncodedPage::Dictionary(pre) => Self::prepare_or_encode_miniblock(
                    column_idx,
                    field,
                    compression_strategy,
                    pre.indices,
                    repdef,
                    row_number,
                    Some(pre.dictionary),
                    num_rows,
                    miniblock_chunk_size,
                    None,
                ),
            };
        }

        let num_values = arrays.iter().map(|arr| arr.len() as u64).sum();

        if num_values == 0 {
            // This page contains only structural events, such as empty/null list rows.
            // The existing complex-null layout stores the rep/def stream without value buffers.
            log::debug!(
                "Encoding column {} with {} items ({} rows) using complex-null layout",
                column_idx,
                num_values,
                num_rows
            );
            return Self::encode_complex_all_null(
                column_idx,
                repdef,
                row_number,
                num_rows,
                complex_null_encoding,
                compression_strategy.as_ref(),
            )
            .map(DensePageEncoding::Encoded);
        }

        let leaf_validity = Self::leaf_validity(&repdef, num_values as usize)?;
        let all_null = leaf_validity
            .as_ref()
            .map(|validity| validity.count_set_bits() == 0)
            .unwrap_or(false);

        if all_null {
            return (if is_simple_validity {
                log::debug!(
                    "Encoding column {} with {} items ({} rows) using simple-null layout",
                    column_idx,
                    num_values,
                    num_rows
                );
                Self::encode_simple_all_null(column_idx, num_values, row_number)
            } else {
                log::debug!(
                    "Encoding column {} with {} items ({} rows) using complex-null layout",
                    column_idx,
                    num_values,
                    num_rows
                );
                Self::encode_complex_all_null(
                    column_idx,
                    repdef,
                    row_number,
                    num_rows,
                    complex_null_encoding,
                    compression_strategy.as_ref(),
                )
            })
            .map(DensePageEncoding::Encoded);
        }

        if let DataType::Struct(fields) = &field.data_type()
            && fields.is_empty()
        {
            if has_repdef_info {
                return Err(Error::invalid_input_source(format!("Empty structs with rep/def information are not yet supported.  The field {} is an empty struct that either has nulls or is in a list.", field.name).into()));
            }
            // This is maybe a little confusing but the reader should never look at this anyways and it
            // seems like overkill to invent a new layout just for "empty structs".
            return Self::encode_simple_all_null(column_idx, num_values, row_number)
                .map(DensePageEncoding::Encoded);
        }

        let data_block = if dictionary_policy == DictionaryEncodingPolicy::Planar
            && matches!(field.data_type(), DataType::FixedSizeList(_, _))
        {
            DataBlock::from_arrays_with_deferred_bit_width(&arrays, num_values)
        } else {
            DataBlock::from_arrays(&arrays, num_values)
        };
        // The data block owns the normalized page buffers.  Release any
        // detached source snapshots before compression allocates its output.
        drop(arrays);

        if let Some(num_levels) = single_row_miniblock_repdef_levels {
            let requested_encoding = encoding_metadata
                .get(STRUCTURAL_ENCODING_META_KEY)
                .map(|requested| requested.to_lowercase());
            let needs_byte_wide_booleans = matches!(
                &data_block,
                DataBlock::FixedSizeList(fsl) if Self::fsl_booleans_need_bytes(fsl)
            ) && !compression_strategy
                .allows_byte_wide_fsl_booleans();
            let fullzip_error = match &data_block {
                // 1-bit booleans are widened to bytes inside `encode_full_zip`.
                DataBlock::FixedWidth(fixed)
                    if fixed.bits_per_value != 1 && !fixed.bits_per_value.is_multiple_of(8) =>
                {
                    Some(format!(
                        "Full-zip fixed-width values must be byte aligned, got {} bits per value",
                        fixed.bits_per_value
                    ))
                }
                DataBlock::VariableWidth(variable)
                    if !variable.bits_per_offset.is_multiple_of(8) =>
                {
                    Some(format!(
                        "Full-zip variable-width offsets must be byte aligned, got {} bits per offset",
                        variable.bits_per_offset
                    ))
                }
                DataBlock::VariableWidth(variable)
                    if variable.bits_per_offset != 32 && variable.bits_per_offset != 64 =>
                {
                    Some(format!(
                        "Full-zip variable-width offsets must be 32 or 64 bits, got {} bits",
                        variable.bits_per_offset
                    ))
                }
                DataBlock::Dictionary(_) => {
                    Some("Full-zip does not encode dictionary data blocks directly".to_string())
                }
                // Full-zip widens these booleans to a byte each when the strategy
                // allows it, so the same check decides here.
                DataBlock::FixedSizeList(fsl) if Self::fsl_booleans_need_bytes(fsl) => {
                    needs_byte_wide_booleans.then(|| Self::byte_wide_fsl_booleans_error(&field))
                }
                DataBlock::FixedSizeList(fsl) => match fsl.clone().try_into_flat() {
                    Some(flat) if flat.bits_per_value.is_multiple_of(8) => None,
                    Some(flat) => Some(format!(
                        "Full-zip fixed-size-list values must be byte aligned after flattening, got {} bits per value",
                        flat.bits_per_value
                    )),
                    None => Some(
                        "Full-zip fixed-size-list capability requires a flat fixed-width child"
                            .to_string(),
                    ),
                },
                DataBlock::FixedWidth(_) | DataBlock::VariableWidth(_) | DataBlock::Struct(_) => {
                    None
                }
                other => Some(format!(
                    "Full-zip does not support value block type {}",
                    other.name()
                )),
            };
            match requested_encoding.as_deref() {
                Some(STRUCTURAL_ENCODING_FULLZIP) => {
                    if let Some(reason) = fullzip_error {
                        return Err(Error::invalid_input_source(reason.into()));
                    }
                    return Ok(DensePageEncoding::FullZip(full_zip_request(
                        data_block, repdef,
                    )?));
                }
                Some(STRUCTURAL_ENCODING_MINIBLOCK) | None => {
                    if requested_encoding.is_none() && fullzip_error.is_none() {
                        log::debug!(
                            "Encoding column {} with {} items using full-zip layout because mini-block cannot split the structural page",
                            column_idx,
                            num_values
                        );
                        return Ok(DensePageEncoding::FullZip(full_zip_request(
                            data_block, repdef,
                        )?));
                    }
                    if requested_encoding.is_none() && needs_byte_wide_booleans {
                        return Err(Error::not_supported_source(
                            Self::byte_wide_fsl_booleans_error(&field).into(),
                        ));
                    }
                    return Err(Error::invalid_input_source(
                        format!(
                            "Mini-block cannot encode {} rep/def levels in one top-level row. \
                             This usually means the row contains too much nested structure \
                             for the current layout.",
                            num_levels
                        )
                        .into(),
                    ));
                }
                _ => {}
            }
        }

        let requires_full_zip_packed_struct =
            if let DataBlock::Struct(ref struct_data_block) = data_block {
                struct_data_block.has_variable_width_child()
            } else {
                false
            };

        if requires_full_zip_packed_struct {
            log::debug!(
                "Encoding column {} with {} items using full-zip packed struct layout",
                column_idx,
                num_values
            );
            return Ok(DensePageEncoding::FullZip(full_zip_request(
                data_block, repdef,
            )?));
        }

        if let DataBlock::Dictionary(dict) = data_block {
            // Merging the buffered chunks can widen dictionary indices beyond
            // the declared key type (see `concat_dict_arrays`).  The physical
            // index width must match the schema, so reject the mismatch instead
            // of persisting a file the reader would later reject as corrupt.
            if let DataType::Dictionary(key_type, _) = field.data_type() {
                let declared_key_bits = key_type.byte_width() as u64 * 8;
                if dict.indices.bits_per_value != declared_key_bits {
                    return Err(Error::invalid_input(format!(
                        "Field '{}' is declared as {} but the merged dictionary needs {} bits per index and the declared key type addresses only {} bits; widen the dictionary key type to hold the merged values",
                        field.name,
                        field.data_type(),
                        dict.indices.bits_per_value,
                        declared_key_bits,
                    )));
                }
            }
            log::debug!(
                "Encoding column {} with {} items using dictionary encoding (already dictionary encoded)",
                column_idx,
                num_values
            );
            let (mut indices_data_block, dictionary_data_block) = dict.into_parts();
            // TODO: https://github.com/lancedb/lance/issues/4809
            // If we compute stats on dictionary_data_block => panic.
            // If we don't compute stats on indices_data_block => panic.
            // This is messy.  Don't make me call compute_stat ever.
            indices_data_block.compute_stat();
            return Self::prepare_or_encode_miniblock(
                column_idx,
                field,
                compression_strategy,
                indices_data_block,
                repdef,
                row_number,
                Some(dictionary_data_block),
                num_rows,
                miniblock_chunk_size,
                None,
            );
        }

        // Try dictionary encoding first if applicable. If encoding aborts, fall back to the
        // preferred structural encoding.
        // Keep a speculative dictionary's slot until its raw indices and values
        // have passed through the ordinary page encoder.
        let mut probe_permit = None;
        let dict_result = if compression_strategy.allows_dictionary() {
            Self::try_dictionary_encode(
                &data_block,
                &field,
                dictionary_policy,
                num_values,
                &mut probe_permit,
            )?
        } else {
            None
        };

        if let Some((indices_data_block, dictionary_data_block)) = dict_result {
            return Self::prepare_or_encode_miniblock(
                column_idx,
                field,
                compression_strategy,
                indices_data_block,
                repdef,
                row_number,
                Some(dictionary_data_block),
                num_rows,
                miniblock_chunk_size,
                probe_permit,
            );
        }
        if dictionary_policy == DictionaryEncodingPolicy::Planar
            && matches!(&data_block, DataBlock::FixedSizeList(_))
            && let Some(layouts) = FixedSizeListLayouts::dense(&data_block, &encoding_metadata)
        {
            let list_page = FixedSizeListPage {
                column_idx,
                field: &field,
                strategy: compression_strategy.as_ref(),
                repdef: &repdef,
                row_number,
                num_rows,
                buffer_alignment,
                layouts,
                is_sparse: false,
            };
            if let Some(bss_config) =
                list_page.deferred_bss_config(&data_block, false, leaf_validity.as_ref())?
            {
                return Ok(DensePageEncoding::FixedSizeList(Box::new(
                    FixedSizeListRequest {
                        column_idx,
                        field,
                        compression_strategy,
                        data_block,
                        compact: None,
                        repdef,
                        leaf_validity,
                        row_number,
                        num_rows,
                        buffer_alignment,
                        layouts,
                        bss_config,
                        fallback: FixedSizeListFallback::Dense {
                            encoding_metadata,
                            miniblock_chunk_size,
                        },
                        finalizer: PageFinalizer::None,
                    },
                )));
            }
            if let Some(encoded) =
                list_page.try_encode(Some(&data_block), None, leaf_validity.as_ref())?
            {
                return Ok(DensePageEncoding::Encoded(encoded));
            }
        }
        if Self::prefers_miniblock(&data_block, encoding_metadata.as_ref())
            || Self::packed_struct_needs_miniblock(
                &data_block,
                encoding_metadata.as_ref(),
                compression_strategy.as_ref(),
            )
        {
            log::debug!(
                "Encoding column {} with {} items using mini-block layout",
                column_idx,
                num_values
            );
            Self::prepare_or_encode_miniblock(
                column_idx,
                field,
                compression_strategy,
                data_block,
                repdef,
                row_number,
                None,
                num_rows,
                miniblock_chunk_size,
                None,
            )
        } else if Self::prefers_fullzip(encoding_metadata.as_ref()) {
            log::debug!(
                "Encoding column {} with {} items using full-zip layout",
                column_idx,
                num_values
            );
            Ok(DensePageEncoding::FullZip(full_zip_request(
                data_block, repdef,
            )?))
        } else {
            Err(Error::invalid_input_source(format!("Cannot determine structural encoding for field {}.  This typically indicates an invalid value of the field metadata key {}", field.name, STRUCTURAL_ENCODING_META_KEY).into()))
        }
    }

    /// Rebuilds dictionary chunks whose values array is empty.
    ///
    /// Such chunks are entirely null and retain their key validity until rep/def has been
    /// recorded.  At flush time their keys are zeroed and attached to a neighboring non-empty
    /// dictionary.  If every chunk is empty, one non-null placeholder value makes key zero valid.
    /// Rep/def retains the logical nullness, so these replacement keys are never exposed.
    fn rebuild_empty_dictionary_chunks(arrays: Vec<ArrayRef>) -> Result<Vec<ArrayRef>> {
        if !arrays.iter().any(|array| {
            array
                .as_any_dictionary_opt()
                .is_some_and(|dictionary| dictionary.values().is_empty())
        }) {
            return Ok(arrays);
        }

        let zeroed = |data_type: &DataType, len: usize| {
            new_null_array(data_type, len)
                .to_data()
                .into_builder()
                .nulls(None)
                .build()
                .map(make_array)
        };
        let rebuild =
            |keys: Vec<ArrayRef>, data_type: &DataType, values: ArrayRef| -> Result<ArrayRef> {
                let keys = keys.iter().map(|keys| keys.as_ref()).collect::<Vec<_>>();
                let keys = arrow_select::concat::concat(&keys)?;
                let data = keys
                    .to_data()
                    .into_builder()
                    .data_type(data_type.clone())
                    .child_data(vec![values.to_data()])
                    .build()?;
                Ok(make_array(data))
            };

        let mut rebuilt = Vec::with_capacity(arrays.len());
        let mut pending_keys = Vec::with_capacity(arrays.len());
        let mut empty_data_type = None;
        for array in arrays {
            let Some(dictionary) = array.as_any_dictionary_opt() else {
                return Err(Error::invalid_input_source(
                    "Cannot mix dictionary and non-dictionary chunks".into(),
                ));
            };
            if dictionary.values().is_empty() {
                pending_keys.push(zeroed(dictionary.keys().data_type(), array.len())?);
                empty_data_type.get_or_insert_with(|| array.data_type().clone());
            } else if pending_keys.is_empty() {
                rebuilt.push(array);
            } else {
                pending_keys.push(make_array(dictionary.keys().to_data()));
                rebuilt.push(rebuild(
                    std::mem::take(&mut pending_keys),
                    array.data_type(),
                    dictionary.values().clone(),
                )?);
            }
        }

        if pending_keys.is_empty() {
            return Ok(rebuilt);
        }
        if let Some(array) = rebuilt.pop() {
            let Some(dictionary) = array.as_any_dictionary_opt() else {
                return Err(Error::invalid_input_source(
                    "Cannot mix dictionary and non-dictionary chunks".into(),
                ));
            };
            let mut keys = Vec::with_capacity(pending_keys.len() + 1);
            keys.push(make_array(dictionary.keys().to_data()));
            keys.append(&mut pending_keys);
            rebuilt.push(rebuild(
                keys,
                array.data_type(),
                dictionary.values().clone(),
            )?);
        } else {
            let data_type = empty_data_type.ok_or_else(|| {
                Error::internal("Missing data type for an empty dictionary chunk")
            })?;
            let DataType::Dictionary(_, value_type) = &data_type else {
                return Err(Error::internal(format!(
                    "Expected dictionary data type, got {data_type}"
                )));
            };
            rebuilt.push(rebuild(pending_keys, &data_type, zeroed(value_type, 1)?)?);
        }
        Ok(rebuilt)
    }

    // Creates encode tasks, consuming all buffered data
    /// Conservative retained heap bytes held inside a planned `PrimitivePageData`
    /// while its lazy `EncodeTask` future awaits polling by the caller.
    fn planned_page_retained_bytes(page: &PrimitivePageData) -> u64 {
        let arrays_bytes = page
            .arrays
            .iter()
            .map(|a| a.get_array_memory_size() as u64)
            .fold(0u64, u64::saturating_add)
            .saturating_add((page.arrays.capacity() * size_of::<ArrayRef>()) as u64);
        let pre_encoded_bytes = match &page.pre_encoded {
            Some(PreEncodedPage::Dictionary(pre)) => pre.retained_bytes.max(
                pre.indices
                    .data_size()
                    .saturating_add(pre.dictionary.data_size()),
            ),
            Some(PreEncodedPage::AllNull { .. }) | None => 0,
        };
        let structural_bytes = match &page.structure {
            PrimitivePageStructure::Dense { repdef, .. } => {
                let rep_bytes = repdef
                    .repetition_levels
                    .as_ref()
                    .map_or(0, |l| (l.len() * size_of::<u16>()) as u64);
                let def_bytes = repdef
                    .definition_levels
                    .as_ref()
                    .map_or(0, |l| (l.len() * size_of::<u16>()) as u64);
                let meaning_bytes =
                    (repdef.def_meaning.capacity() * size_of::<DefinitionInterpretation>()) as u64;
                rep_bytes
                    .saturating_add(def_bytes)
                    .saturating_add(meaning_bytes)
            }
            PrimitivePageStructure::Sparse { plan, constant } => {
                let const_bytes = constant.as_ref().map_or(0, |c| c.capacity() as u64);
                let layers_vec_bytes = (plan.layers.capacity()
                    * size_of::<sparse::SparseStructuralLayerPlan>())
                    as u64;
                let layers_deep_bytes: u64 = plan
                    .layers
                    .iter()
                    .map(|layer| match layer {
                        sparse::SparseStructuralLayerPlan::Validity { validity, .. }
                        | sparse::SparseStructuralLayerPlan::FixedSizeList { validity, .. } => {
                            validity.deep_size() as u64
                        }
                        sparse::SparseStructuralLayerPlan::List {
                            non_empty_positions,
                            counts,
                            validity,
                            ..
                        } => {
                            (non_empty_positions.deep_size()
                                + counts.deep_size()
                                + validity.deep_size()) as u64
                        }
                    })
                    .fold(0u64, u64::saturating_add);
                const_bytes
                    .saturating_add(layers_vec_bytes)
                    .saturating_add(layers_deep_bytes)
            }
        };
        arrays_bytes
            .saturating_add(pre_encoded_bytes)
            .saturating_add(structural_bytes)
    }

    fn do_flush(
        &mut self,
        arrays: Vec<ArrayRef>,
        repdefs: Vec<RepDefBuilder>,
        row_number: u64,
        num_rows: u64,
    ) -> Result<Vec<EncodeTask>> {
        Ok(self
            .do_flush_with_retained_bytes(arrays, repdefs, row_number, num_rows)?
            .0)
    }

    fn do_flush_with_retained_bytes(
        &mut self,
        arrays: Vec<ArrayRef>,
        repdefs: Vec<RepDefBuilder>,
        row_number: u64,
        num_rows: u64,
    ) -> Result<(Vec<EncodeTask>, u64)> {
        let arrays = Self::rebuild_empty_dictionary_chunks(arrays)?;
        DataBlock::validate_arrays(&arrays, &self.field.name)?;
        let num_values = arrays.iter().map(|arr| arr.len() as u64).sum();
        let is_simple_validity = repdefs.iter().all(|rd| rd.is_simple_validity());
        let has_repdef_info = repdefs.iter().any(|rd| !rd.is_empty());
        let normalized = RepDefBuilder::normalize(repdefs);
        let plan_ctx = PrimitivePlanContext {
            field: &self.field,
            encoding_metadata: &self.encoding_metadata,
            max_page_bytes: self.max_page_bytes,
        };
        let mut pages = None;
        for page_encoding in self.page_encodings.iter() {
            if let Some(planned) = page_encoding.behavior.try_plan_pages(
                &plan_ctx,
                &arrays,
                &normalized,
                row_number,
                num_rows,
                num_values,
            )? {
                pages = Some(planned);
                break;
            }
        }
        let pages = pages.ok_or_else(|| {
            Error::invalid_input_source(
                format!(
                    "No primitive page planner supports field '{}'",
                    self.field.name
                )
                .into(),
            )
        })?;

        let mut tasks = Vec::with_capacity(pages.len());
        let mut retained_bytes = 0u64;
        let ctx = PrimitiveEncodeContext {
            column_idx: self.column_index,
            field: self.field.clone(),
            encoding_metadata: self.encoding_metadata.clone(),
            is_simple_validity,
            has_repdef_info,
            buffer_alignment: self.buffer_alignment,
        };
        for page in pages {
            retained_bytes =
                retained_bytes.saturating_add(Self::planned_page_retained_bytes(&page));
            let ctx = ctx.clone();
            let page_encodings = self.page_encodings.clone();
            tasks.push(Self::encode_page_async(page_encodings, ctx, page));
        }
        Ok((tasks, retained_bytes))
    }

    fn do_flush_streaming_dict(
        &mut self,
        acc: StreamingDictAccumulator,
    ) -> Result<Vec<EncodeTask>> {
        Ok(self.do_flush_streaming_dict_with_retained_bytes(acc)?.0)
    }

    fn do_flush_streaming_dict_with_retained_bytes(
        &mut self,
        acc: StreamingDictAccumulator,
    ) -> Result<(Vec<EncodeTask>, u64)> {
        let (pre_encoded, repdefs, row_number, num_rows) = acc.finish()?;
        let num_values = match &pre_encoded {
            PreEncodedPage::AllNull { num_values } => *num_values,
            PreEncodedPage::Dictionary(pre) => pre.num_values,
        };
        let is_simple_validity = repdefs.iter().all(|rd| rd.is_simple_validity());
        let has_repdef_info = repdefs.iter().any(|rd| !rd.is_empty());
        let normalized = RepDefBuilder::normalize(repdefs);
        let plan_ctx = PrimitivePlanContext {
            field: &self.field,
            encoding_metadata: &self.encoding_metadata,
            max_page_bytes: self.max_page_bytes,
        };
        let mut pre_opt = Some(pre_encoded);
        let mut planned_page = None;
        for page_encoding in self.page_encodings.iter() {
            if let Some(planned) = page_encoding.behavior.try_plan_pre_encoded_page(
                &plan_ctx,
                &mut pre_opt,
                &normalized,
                row_number,
                num_rows,
                num_values,
            )? {
                planned_page = Some(planned);
                break;
            }
        }
        let page = planned_page.ok_or_else(|| {
            Error::invalid_input_source(
                format!(
                    "No primitive page planner supports pre-encoded dictionary for field '{}'",
                    self.field.name
                )
                .into(),
            )
        })?;
        let retained_bytes = Self::planned_page_retained_bytes(&page);
        let ctx = PrimitiveEncodeContext {
            column_idx: self.column_index,
            field: self.field.clone(),
            encoding_metadata: self.encoding_metadata.clone(),
            is_simple_validity,
            has_repdef_info,
            buffer_alignment: self.buffer_alignment,
        };
        let page_encodings = self.page_encodings.clone();
        Ok((
            vec![Self::encode_page_async(page_encodings, ctx, page)],
            retained_bytes,
        ))
    }

    fn extract_validity_buf(
        array: Arc<dyn Array>,
        repdef: &mut RepDefBuilder,
        keep_original_array: bool,
    ) -> Result<Arc<dyn Array>> {
        // Primitive list item fields read back as nullable. Use that
        // representation for every chunk so a page can gather chunks
        // with and without masked item nulls together.
        let nullable_list_type = match array.data_type() {
            DataType::FixedSizeList(item, size) if !item.is_nullable() => {
                let item = Arc::new(item.as_ref().clone().with_nullable(true));
                Some(DataType::FixedSizeList(item, *size))
            }
            _ => None,
        };
        if let Some(validity) = array.nulls() {
            if keep_original_array {
                repdef.add_validity_bitmap(validity.clone());
            } else {
                repdef.add_validity_bitmap(deep_copy_nulls(Some(validity)).unwrap());
            }
            // Empty dictionaries have no valid key payload.  Keep the validity until rep/def is
            // grouped with the buffered page; `do_flush` then rebuilds the keys against either a
            // neighboring values array or an all-empty-page placeholder.
            if let Some(dictionary) = array.as_any_dictionary_opt()
                && dictionary.values().is_empty()
            {
                return Ok(array);
            }
        } else {
            repdef.add_no_null(array.len());
            if nullable_list_type.is_none() {
                return Ok(array);
            }
        }
        let mut builder = array.to_data().into_builder().nulls(None);
        if let Some(data_type) = nullable_list_type {
            builder = builder.data_type(data_type);
        }
        Ok(make_array(builder.build()?))
    }

    /// Removes the nulls that `mask` hides from the children of a struct or fixed-size list.
    ///
    /// A child with a visible null keeps all of its nulls. So does a dictionary child, which packed
    /// structs do not support and whose dictionary can be too empty to hold a key for the null.
    fn drop_masked_child_nulls(array: &ArrayRef, mask: &NullBuffer) -> Result<ArrayRef> {
        let (children, mask) = if let Some(array) = array.as_struct_opt() {
            (array.columns().to_vec(), mask.clone())
        } else if let Some(array) = array.as_fixed_size_list_opt() {
            let mask = mask.expand(array.value_length() as usize);
            (vec![array.values().clone()], mask)
        } else {
            return Ok(array.clone());
        };
        let children = children
            .iter()
            .map(|child| {
                if child.as_any_dictionary_opt().is_some()
                    || child.nulls().is_some_and(|nulls| !mask.contains(nulls))
                {
                    return Ok(child.to_data());
                }
                let child = Self::drop_masked_child_nulls(child, &mask)?.to_data();
                if child.nulls().is_none() {
                    return Ok(child);
                }
                Ok(child.into_builder().nulls(None).build()?)
            })
            .collect::<Result<Vec<_>>>()?;
        let array = array
            .to_data()
            .into_builder()
            .child_data(children)
            .build()?;
        Ok(make_array(array))
    }

    fn extract_validity(
        mut array: Arc<dyn Array>,
        repdef: &mut RepDefBuilder,
        keep_original_array: bool,
    ) -> Result<Arc<dyn Array>> {
        match array.data_type() {
            DataType::Null => {
                repdef.add_validity_bitmap(NullBuffer::new(BooleanBuffer::new_unset(array.len())));
                Ok(array)
            }
            DataType::Dictionary(_, _) => {
                array = dict::normalize_dict_nulls(array)?;
                array = dict::clear_out_of_range_null_keys(array)?;
                Self::extract_validity_buf(array, repdef, keep_original_array)
            }
            // Packed structs do not store child validity. Readers return null children for a null
            // struct, so drop those nulls and leave only visible ones for the value encoders to
            // reject.
            DataType::Struct(_) => {
                if let Some(validity) = array.nulls().cloned() {
                    array = Self::drop_masked_child_nulls(&array, &validity)?;
                }
                Self::extract_validity_buf(array, repdef, keep_original_array)
            }
            // Extract our validity buf but NOT any child validity bufs. (they will be encoded in
            // as part of the values).  Note: for FSL we do not use repdef.add_fsl because we do
            // NOT want to increase the repdef depth.
            //
            // This would be quite catasrophic for something like vector embeddings.  Imagine we
            // had thousands of vectors and some were null but no vector contained null items.  If
            // we treated the vectors (primitive FSL) like we treat structural FSL we would end up
            // with a rep/def value for every single item in the vector.
            _ => Self::extract_validity_buf(array, repdef, keep_original_array),
        }
    }
}

impl PrimitivePageEncodingBehavior for RejectSparsePrimitiveEncoding {
    fn validate_field(&self, field: &Field, metadata: &HashMap<String, String>) -> Result<()> {
        if metadata
            .get(STRUCTURAL_ENCODING_META_KEY)
            .is_some_and(|requested| requested.eq_ignore_ascii_case(STRUCTURAL_ENCODING_SPARSE))
        {
            return Err(Error::invalid_input_source(
                format!(
                    "Field '{}' requests sparse structural encoding, which is not enabled by the selected file format",
                    field.name
                )
                .into(),
            ));
        }
        Ok(())
    }
}

fn plan_dense_primitive_pages(
    ctx: &PrimitivePlanContext<'_>,
    arrays: &[ArrayRef],
    normalized: &NormalizedStructuralPlan,
    row_number: u64,
    num_rows: u64,
    num_values: u64,
) -> Result<Vec<PrimitivePageData>> {
    let (repdef, miniblock_repdef_budget) = normalized.serialize_with_miniblock_repdef_budget(
        miniblock::max_repdef_levels_per_chunk,
        num_rows,
        num_values,
    )?;
    PrimitiveStructuralEncoder::split_dense_pages(
        ctx,
        arrays.to_vec(),
        repdef,
        miniblock_repdef_budget,
        row_number,
        num_rows,
    )
}

fn plan_dense_pre_encoded_page(
    pre_encoded: PreEncodedPage,
    normalized: &NormalizedStructuralPlan,
    row_number: u64,
    num_rows: u64,
    num_values: u64,
) -> Result<PrimitivePageData> {
    let (repdef, _budget) = normalized.serialize_with_miniblock_repdef_budget(
        miniblock::max_repdef_levels_per_chunk,
        num_rows,
        num_values,
    )?;
    Ok(PrimitivePageData {
        arrays: Vec::new(),
        pre_encoded: Some(pre_encoded),
        structure: PrimitivePageStructure::Dense {
            repdef,
            single_row_miniblock_repdef_levels: None,
        },
        row_number,
        num_rows,
    })
}

impl PrimitivePageEncodingBehavior for DenseU16PrimitiveEncoding {
    fn allows_dictionary(&self) -> bool {
        self.compression.allows_dictionary()
    }

    fn validate_field(&self, field: &Field, _metadata: &HashMap<String, String>) -> Result<()> {
        self.compression.minichunk_size(field).map(|_| ())
    }

    fn try_plan_pages(
        &self,
        ctx: &PrimitivePlanContext<'_>,
        arrays: &[ArrayRef],
        normalized: &NormalizedStructuralPlan,
        row_number: u64,
        num_rows: u64,
        num_values: u64,
    ) -> Result<Option<Vec<PrimitivePageData>>> {
        Ok(Some(plan_dense_primitive_pages(
            ctx, arrays, normalized, row_number, num_rows, num_values,
        )?))
    }

    fn try_plan_pre_encoded_page(
        &self,
        _ctx: &PrimitivePlanContext<'_>,
        pre_encoded: &mut Option<PreEncodedPage>,
        normalized: &NormalizedStructuralPlan,
        row_number: u64,
        num_rows: u64,
        num_values: u64,
    ) -> Result<Option<PrimitivePageData>> {
        let Some(pre_encoded) = pre_encoded.take() else {
            return Ok(None);
        };
        Ok(Some(plan_dense_pre_encoded_page(
            pre_encoded,
            normalized,
            row_number,
            num_rows,
            num_values,
        )?))
    }

    fn try_encode_page(
        &self,
        ctx: &PrimitiveEncodeContext,
        page: PrimitivePageData,
    ) -> Result<PrimitiveEncodeAttempt> {
        if !matches!(&page.structure, PrimitivePageStructure::Dense { .. }) {
            return Ok(PrimitiveEncodeAttempt::Unhandled(page));
        }
        Ok(PrimitiveStructuralEncoder::encode_dense_page(
            ctx.clone(),
            page,
            self.compression.clone(),
            MiniblockChunkSize::U16,
            ComplexNullEncoding::RawLevels,
            DictionaryEncodingPolicy::LegacyU16,
        )?
        .into())
    }
}

impl PrimitivePageEncodingBehavior for DenseU32PrimitiveEncoding {
    fn allows_dictionary(&self) -> bool {
        self.compression.allows_dictionary()
    }

    fn validate_field(&self, field: &Field, _metadata: &HashMap<String, String>) -> Result<()> {
        self.compression.minichunk_size(field).map(|_| ())
    }

    fn try_plan_pages(
        &self,
        ctx: &PrimitivePlanContext<'_>,
        arrays: &[ArrayRef],
        normalized: &NormalizedStructuralPlan,
        row_number: u64,
        num_rows: u64,
        num_values: u64,
    ) -> Result<Option<Vec<PrimitivePageData>>> {
        Ok(Some(plan_dense_primitive_pages(
            ctx, arrays, normalized, row_number, num_rows, num_values,
        )?))
    }

    fn try_plan_pre_encoded_page(
        &self,
        _ctx: &PrimitivePlanContext<'_>,
        pre_encoded: &mut Option<PreEncodedPage>,
        normalized: &NormalizedStructuralPlan,
        row_number: u64,
        num_rows: u64,
        num_values: u64,
    ) -> Result<Option<PrimitivePageData>> {
        let Some(pre_encoded) = pre_encoded.take() else {
            return Ok(None);
        };
        Ok(Some(plan_dense_pre_encoded_page(
            pre_encoded,
            normalized,
            row_number,
            num_rows,
            num_values,
        )?))
    }

    fn try_encode_page(
        &self,
        ctx: &PrimitiveEncodeContext,
        page: PrimitivePageData,
    ) -> Result<PrimitiveEncodeAttempt> {
        if !matches!(&page.structure, PrimitivePageStructure::Dense { .. }) {
            return Ok(PrimitiveEncodeAttempt::Unhandled(page));
        }
        Ok(PrimitiveStructuralEncoder::encode_dense_page(
            ctx.clone(),
            page,
            self.compression.clone(),
            MiniblockChunkSize::U32,
            ComplexNullEncoding::CompressedLevels,
            if parse_env_as_bool("LANCE_ENCODING_BOUNDED_DICT", true) {
                DictionaryEncodingPolicy::BoundedU32
            } else {
                DictionaryEncodingPolicy::LegacyU32
            },
        )?
        .into())
    }
}

impl PrimitivePageEncodingBehavior for ConstantPrimitiveEncoding {
    fn try_encode_page(
        &self,
        ctx: &PrimitiveEncodeContext,
        page: PrimitivePageData,
    ) -> Result<PrimitiveEncodeAttempt> {
        let PrimitivePageStructure::Dense { repdef, .. } = &page.structure else {
            return Ok(PrimitiveEncodeAttempt::Unhandled(page));
        };
        if page.pre_encoded.is_some() {
            let is_const = matches!(
                &page.pre_encoded,
                Some(PreEncodedPage::Dictionary(dict)) if dict.is_constant
            );
            if !is_const {
                return Ok(PrimitiveEncodeAttempt::Unhandled(page));
            }
            let PrimitivePageData {
                pre_encoded: Some(PreEncodedPage::Dictionary(dict)),
                structure: PrimitivePageStructure::Dense { repdef, .. },
                row_number,
                num_rows,
                ..
            } = page
            else {
                unreachable!()
            };
            let scalar = dict.into_constant_scalar(&ctx.field.data_type())?;
            log::debug!(
                "Encoding column {} ({} rows) using constant layout (streaming dict)",
                ctx.column_idx,
                num_rows
            );
            return Ok(PrimitiveEncodeAttempt::Encoded(
                constant::encode_constant_page(
                    ctx.column_idx,
                    scalar,
                    repdef,
                    row_number,
                    num_rows,
                )?,
            ));
        }
        let num_values: u64 = page.arrays.iter().map(|array| array.len() as u64).sum();
        if num_values == 0 {
            return Ok(PrimitiveEncodeAttempt::Unhandled(page));
        }
        let leaf_validity = PrimitiveStructuralEncoder::leaf_validity(repdef, num_values as usize)?;
        if leaf_validity
            .as_ref()
            .is_some_and(|validity| validity.count_set_bits() == 0)
            || matches!(ctx.field.data_type(), DataType::Struct(fields) if fields.is_empty())
        {
            return Ok(PrimitiveEncodeAttempt::Unhandled(page));
        }
        let Some(scalar) =
            PrimitiveStructuralEncoder::find_constant_scalar(&page.arrays, leaf_validity.as_ref())?
        else {
            return Ok(PrimitiveEncodeAttempt::Unhandled(page));
        };
        let PrimitivePageData {
            structure: PrimitivePageStructure::Dense { repdef, .. },
            row_number,
            num_rows,
            ..
        } = page
        else {
            unreachable!()
        };
        log::debug!(
            "Encoding column {} with {} items ({} rows) using constant layout",
            ctx.column_idx,
            num_values,
            num_rows
        );
        Ok(PrimitiveEncodeAttempt::Encoded(
            constant::encode_constant_page(ctx.column_idx, scalar, repdef, row_number, num_rows)?,
        ))
    }
}

impl FieldEncoder for PrimitiveStructuralEncoder {
    // Buffers data, if there is enough to write a page then we create an encode task
    fn maybe_encode(
        &mut self,
        array: ArrayRef,
        _external_buffers: &mut OutOfLineBuffers,
        mut repdef: RepDefBuilder,
        row_number: u64,
        num_rows: u64,
    ) -> Result<Vec<EncodeTask>> {
        let array = Self::extract_validity(array, &mut repdef, self.keep_original_array)?;
        let mut tasks = Vec::new();
        // Track exact planned bytes retained by any unpolled `EncodeTask`s emitted
        // earlier in this `maybe_encode` call (dictionary rollover, layout-change
        // flush, or split-retry flush) so reactivation never exceeds `cache_bytes`.
        let mut same_call_flushed_bytes = 0u64;

        // If streaming dictionary accumulation is active, attempt atomic append first.
        if let Some(mut acc) = self.streaming_dict.take() {
            let force_flush = self.flush_next;
            if acc.try_append(&array, &repdef, num_rows)? {
                if force_flush {
                    self.flush_next = false;
                    return self.do_flush_streaming_dict(acc);
                }
                self.streaming_dict = Some(acc);
                return Ok(vec![]);
            }
            // Rejected (e.g. cardinality shift or budget reached): flush the
            // committed dictionary page cleanly, then process `array` on the
            // now-empty encoder below while charging the retained task bytes.
            let (flushed_tasks, flushed_bytes) =
                self.do_flush_streaming_dict_with_retained_bytes(acc)?;
            same_call_flushed_bytes = same_call_flushed_bytes.saturating_add(flushed_bytes);
            tasks.extend(flushed_tasks);
        }

        // Keep buffered pages layout-homogeneous (e.g. never mix `Utf8` and
        // `Utf8View` or `Binary` and `BinaryView` in one `do_flush` page, since
        // constant detection and planar encoding dispatch on `arrays[0]`).
        if self
            .accumulation_queue
            .buffered_arrays()
            .first()
            .is_some_and(|first| first.data_type() != array.data_type())
            && let Some((arrays, flushed_row_number, flushed_num_rows)) =
                self.accumulation_queue.flush()
        {
            let flushed_repdefs = std::mem::take(&mut self.accumulated_repdefs);
            self.accumulated_repdef_summary = crate::repdef::RepDefSummary::default();
            self.streaming_dict_half_cache_probed = false;
            let (flushed_tasks, flushed_bytes) = self.do_flush_with_retained_bytes(
                arrays,
                flushed_repdefs,
                flushed_row_number,
                flushed_num_rows,
            )?;
            same_call_flushed_bytes = same_call_flushed_bytes.saturating_add(flushed_bytes);
            tasks.extend(flushed_tasks);
        }

        let logical_leaf_bytes = match array.data_type() {
            DataType::Null => 0,
            DataType::Boolean => array.len().div_ceil(8) as u64,
            DataType::FixedSizeBinary(width) => {
                (array.len() as u64).saturating_mul((*width).max(0) as u64)
            }
            dt if dt.primitive_width().is_some() => {
                (array.len() as u64).saturating_mul(dt.primitive_width().unwrap_or(1) as u64)
            }
            _ => array.get_array_memory_size() as u64,
        };
        let chunk_summary = repdef.summary(logical_leaf_bytes);
        let standalone_extra_bytes = chunk_summary.estimated_serialization_bytes();
        let mut combined_summary = self.accumulated_repdef_summary.merge(chunk_summary);
        let mut coalesce_extra_bytes = combined_summary
            .estimated_serialization_bytes()
            .saturating_sub(
                self.accumulated_repdef_summary
                    .estimated_serialization_bytes(),
            );

        // Attempt bounded streaming dictionary accumulation once buffered + incoming
        // raw bytes pass half of `cache_bytes_per_column` (so >= 50% headroom remains
        // while buffered arrays coexist with activation) or when raw accumulation
        // would flush.
        let would_flush = self.accumulation_queue.would_flush(
            &array,
            coalesce_extra_bytes,
            standalone_extra_bytes,
        );
        let half_cache_trigger = !self.streaming_dict_half_cache_probed
            && self.accumulation_queue.would_exceed_half_cache(
                &array,
                coalesce_extra_bytes,
                standalone_extra_bytes,
            );
        if self.allows_dictionary
            && repdef.has_only_validity()
            && (would_flush || half_cache_trigger)
            && let Some(config) = self.resolve_streaming_dict_config()?
        {
            let start_row_number = if self.accumulation_queue.buffered_arrays().is_empty() {
                row_number
            } else {
                self.accumulation_queue.buffered_row_number()
            };
            let total_rows = self
                .accumulation_queue
                .buffered_num_rows()
                .saturating_add(num_rows);
            if let Some(acc) = StreamingDictAccumulator::try_from_chunks_with_queue_capacity(
                config.clone(),
                self.accumulation_queue.buffered_arrays(),
                self.accumulation_queue.buffered_arrays_capacity(),
                &self.accumulated_repdefs,
                self.accumulated_repdefs.capacity(),
                same_call_flushed_bytes,
                &array,
                &repdef,
                start_row_number,
                total_rows,
            )? {
                self.accumulation_queue.clear();
                self.accumulated_repdefs = Vec::new();
                self.accumulated_repdef_summary = crate::repdef::RepDefSummary::default();
                self.streaming_dict_half_cache_probed = false;
                if self.flush_next {
                    self.flush_next = false;
                    tasks.extend(self.do_flush_streaming_dict(acc)?);
                } else {
                    self.streaming_dict = Some(acc);
                }
                return Ok(tasks);
            }
            if half_cache_trigger {
                self.streaming_dict_half_cache_probed = true;
            }

            // If combined activation failed and raw insertion would flush the
            // buffered page before inserting `array`, flush the buffered page
            // first so `array` can attempt standalone activation with full
            // headroom instead of trapping >50% of the cache in raw arrays.
            if self.accumulation_queue.would_flush_buffered_before_insert(
                &array,
                coalesce_extra_bytes,
                self.flush_next,
            ) && let Some((arrays, flushed_row_number, flushed_num_rows)) =
                self.accumulation_queue.flush()
            {
                let flushed_repdefs = std::mem::take(&mut self.accumulated_repdefs);
                self.accumulated_repdef_summary = crate::repdef::RepDefSummary::default();
                self.streaming_dict_half_cache_probed = false;
                combined_summary = chunk_summary;
                coalesce_extra_bytes = standalone_extra_bytes;
                let (flushed_tasks, flushed_bytes) = self.do_flush_with_retained_bytes(
                    arrays,
                    flushed_repdefs,
                    flushed_row_number,
                    flushed_num_rows,
                )?;
                same_call_flushed_bytes = same_call_flushed_bytes.saturating_add(flushed_bytes);
                tasks.extend(flushed_tasks);

                let standalone_would_flush = self.accumulation_queue.would_flush(
                    &array,
                    standalone_extra_bytes,
                    standalone_extra_bytes,
                );
                let standalone_half_cache = self.accumulation_queue.would_exceed_half_cache(
                    &array,
                    standalone_extra_bytes,
                    standalone_extra_bytes,
                );
                if standalone_would_flush || standalone_half_cache {
                    if let Some(acc) =
                        StreamingDictAccumulator::try_from_chunks_with_queue_capacity(
                            config,
                            &[],
                            0,
                            &[],
                            0,
                            same_call_flushed_bytes,
                            &array,
                            &repdef,
                            row_number,
                            num_rows,
                        )?
                    {
                        if self.flush_next {
                            self.flush_next = false;
                            tasks.extend(self.do_flush_streaming_dict(acc)?);
                        } else {
                            self.streaming_dict = Some(acc);
                        }
                        return Ok(tasks);
                    }
                    if standalone_half_cache {
                        self.streaming_dict_half_cache_probed = true;
                    }
                }
            }
        }

        self.accumulated_repdefs.push(repdef);

        let pages = if self.flush_next {
            self.flush_next = false;
            self.accumulation_queue
                .insert_for_page_boundary_with_extra_bytes(
                    array,
                    row_number,
                    num_rows,
                    coalesce_extra_bytes,
                    standalone_extra_bytes,
                )
        } else {
            self.accumulation_queue.insert_with_pages_and_extra_bytes(
                array,
                row_number,
                num_rows,
                coalesce_extra_bytes,
                standalone_extra_bytes,
            )
        };
        if pages.is_empty() {
            self.accumulated_repdef_summary = combined_summary;
            return Ok(tasks);
        }

        match pages.as_slice() {
            [page] if page.includes_inserted_array => {
                let repdefs = std::mem::take(&mut self.accumulated_repdefs);
                self.accumulated_repdef_summary = crate::repdef::RepDefSummary::default();
                self.streaming_dict_half_cache_probed = false;
                tasks.extend(self.do_flush(
                    page.arrays.clone(),
                    repdefs,
                    page.row_number,
                    page.num_rows,
                )?);
            }
            [page] => {
                let current_repdef = self.accumulated_repdefs.pop();
                let repdefs = std::mem::take(&mut self.accumulated_repdefs);
                self.accumulated_repdef_summary = chunk_summary;
                self.streaming_dict_half_cache_probed = false;
                tasks.extend(self.do_flush(
                    page.arrays.clone(),
                    repdefs,
                    page.row_number,
                    page.num_rows,
                )?);
                if let Some(current_repdef) = current_repdef {
                    self.accumulated_repdefs.push(current_repdef);
                }
            }
            [previous, current] if current.includes_inserted_array => {
                let current_repdef = self
                    .accumulated_repdefs
                    .pop()
                    .ok_or_else(|| Error::internal("missing current repdef"))?;
                let repdefs = std::mem::take(&mut self.accumulated_repdefs);
                self.accumulated_repdef_summary = crate::repdef::RepDefSummary::default();
                self.streaming_dict_half_cache_probed = false;
                tasks.extend(self.do_flush(
                    previous.arrays.clone(),
                    repdefs,
                    previous.row_number,
                    previous.num_rows,
                )?);
                tasks.extend(self.do_flush(
                    current.arrays.clone(),
                    vec![current_repdef],
                    current.row_number,
                    current.num_rows,
                )?);
            }
            _ => {
                return Err(Error::internal(format!(
                    "accumulation queue returned {} pages for one input",
                    pages.len()
                )));
            }
        }
        Ok(tasks)
    }

    fn prepare_for_flush(&mut self) {
        self.flush_next = true;
    }

    // If there is any data left in the buffer then create an encode task from it
    fn flush(&mut self, _external_buffers: &mut OutOfLineBuffers) -> Result<Vec<EncodeTask>> {
        if let Some(acc) = self.streaming_dict.take() {
            debug_assert!(self.accumulation_queue.buffered_arrays().is_empty());
            debug_assert!(self.accumulated_repdefs.is_empty());
            return self.do_flush_streaming_dict(acc);
        }
        if let Some((arrays, row_number, num_rows)) = self.accumulation_queue.flush() {
            let accumulated_repdefs = std::mem::take(&mut self.accumulated_repdefs);
            self.accumulated_repdef_summary = crate::repdef::RepDefSummary::default();
            self.streaming_dict_half_cache_probed = false;
            Ok(self.do_flush(arrays, accumulated_repdefs, row_number, num_rows)?)
        } else {
            self.streaming_dict_half_cache_probed = false;
            Ok(vec![])
        }
    }

    fn num_columns(&self) -> u32 {
        1
    }

    fn finish(
        &mut self,
        _external_buffers: &mut OutOfLineBuffers,
    ) -> BoxFuture<'_, Result<Vec<crate::encoder::EncodedColumn>>> {
        std::future::ready(Ok(vec![EncodedColumn::default()])).boxed()
    }
}

#[cfg(test)]
#[allow(clippy::single_range_in_vec_init)]
mod tests;

#[cfg(test)]
mod inline_threshold_tests {
    use std::sync::Arc;

    use arrow_array::Int32Array;

    use super::{PrimitivePageData, PrimitivePageStructure, PrimitiveStructuralEncoder};
    use crate::repdef::SerializedRepDefs;

    #[test]
    fn test_should_encode_inline_counts_structural_repdef_bytes() {
        let small_dense = PrimitivePageData {
            arrays: vec![Arc::new(Int32Array::from_iter_values(0..64))],
            pre_encoded: None,
            structure: PrimitivePageStructure::Dense {
                repdef: SerializedRepDefs::empty(Vec::new()),
                single_row_miniblock_repdef_levels: None,
            },
            row_number: 0,
            num_rows: 64,
        };
        assert!(PrimitiveStructuralEncoder::should_encode_inline(
            &small_dense
        ));

        // Empty leaf array paired with a > 16 KiB rep/def level stream must
        // not run inline on the caller thread.
        let empty_leaf_large_repdef = PrimitivePageData {
            arrays: vec![Arc::new(Int32Array::from(Vec::<i32>::new()))],
            pre_encoded: None,
            structure: PrimitivePageStructure::Dense {
                repdef: SerializedRepDefs::new(
                    Some(vec![1u16; 10_000]),
                    Some(vec![1u16; 10_000]),
                    Vec::new(),
                ),
                single_row_miniblock_repdef_levels: None,
            },
            row_number: 0,
            num_rows: 10_000,
        };
        assert!(!PrimitiveStructuralEncoder::should_encode_inline(
            &empty_leaf_large_repdef
        ));
    }
}
