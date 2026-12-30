// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use crate::scalar::inverted::search_memory::{CacheBacking, PostingAllocations};

/// The cached position stream and the serialized backing for a disk hit.
#[derive(Clone)]
pub struct Positions(
    pub(in super::super) CompressedPositionStorage,
    pub(in super::super) Option<CacheBacking>,
);

impl Positions {
    pub(in super::super) fn new(storage: CompressedPositionStorage) -> Self {
        Self(storage, None)
    }
}

/// Charge retained Arrow allocations once per cached group, including unused
/// capacity and array objects. A slice keeps its backing allocation alive.
pub(super) fn retained_cache_bytes(
    array: &dyn Array,
    context: &mut lance_core::deepsize::Context,
) -> usize {
    fn buffer_bytes(buffer: &Buffer, context: &mut lance_core::deepsize::Context) -> usize {
        if context.mark_seen(buffer.data_ptr().as_ptr() as usize) {
            buffer.capacity()
        } else {
            0
        }
    }
    if !context.mark_seen(array as *const dyn Array as *const () as usize) {
        return 0;
    }
    let null_bytes = array
        .nulls()
        .map(|nulls| buffer_bytes(nulls.inner().inner(), context))
        .unwrap_or(0);
    let children = match array.data_type() {
        DataType::List(_) => {
            let list = array.as_list::<i32>();
            buffer_bytes(list.offsets().inner().inner(), context)
                + retained_cache_bytes(list.values().as_ref(), context)
        }
        _ => array
            .to_data()
            .buffers()
            .iter()
            .map(|buffer| buffer_bytes(buffer, context))
            .sum(),
    };
    std::mem::size_of_val(array) + null_bytes + children
}

/// Slice-aware cache-size charge for the Arrow array shapes stored in posting
/// caches. [`Array::get_buffer_memory_size`] reports the full capacity of shared
/// backing buffers; cached posting lists often reference only a small slice of a
/// group read. Count the referenced span for the known posting-list types and
/// fall back to Arrow's full-buffer size for anything else.
pub(super) fn sliced_cache_bytes(array: &dyn Array) -> usize {
    let validity_bytes = array
        .nulls()
        .map(|nulls| nulls.len().div_ceil(8))
        .unwrap_or(0);
    match array.data_type() {
        DataType::LargeBinary => {
            let array = array.as_binary::<i64>();
            let data_bytes = if array.is_empty() {
                0
            } else {
                let offsets = array.value_offsets();
                (offsets[array.len()] - offsets[0]) as usize
            };
            data_bytes + (array.len() + 1) * std::mem::size_of::<i64>() + validity_bytes
        }
        DataType::List(_) => {
            let array = array.as_list::<i32>();
            let (child_start, child_end) = if array.is_empty() {
                (0, 0)
            } else {
                let offsets = array.value_offsets();
                (offsets[0] as usize, offsets[array.len()] as usize)
            };
            let offset_bytes = (array.len() + 1) * std::mem::size_of::<i32>();
            let child = array.values().slice(child_start, child_end - child_start);
            offset_bytes + validity_bytes + sliced_cache_bytes(child.as_ref())
        }
        // Fixed-width primitives hold exactly `len * width` bytes regardless of
        // buffer capacity, so this is already slice-aware. Any other type falls
        // back to the full-buffer size.
        other => match other.primitive_width() {
            Some(width) => array.len() * width + validity_bytes,
            None => array.get_buffer_memory_size(),
        },
    }
}

impl DeepSizeOf for Positions {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        self.0.deep_size_of_children(context)
    }
}

// Cache key implementations for type-safe cache access
#[derive(Debug, Clone)]
pub struct PostingListKey {
    pub token_id: u32,
}

impl CacheKey for PostingListKey {
    type ValueType = PostingList;

    fn key(&self) -> std::borrow::Cow<'_, str> {
        format!("postings-{}", self.token_id).into()
    }

    fn type_name() -> &'static str {
        "PostingList"
    }

    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.scalar.inverted.posting-list-key", 1)
    }

    fn write_key(&self, builder: &mut KeyBuilder) {
        builder.write_u32(self.token_id);
    }

    fn codec() -> Option<CacheCodec> {
        Some(CacheCodec::from_impl::<PostingList>())
    }
}

/// Cache key for a group of consecutive posting lists stored as a single
/// entry, covering rows `[start, end)` (issue #7040). The range, not a token
/// id, is the key so a runtime group-size change simply misses old entries
/// instead of serving a differently-shaped group.
#[derive(Debug, Clone)]
pub struct PostingListGroupKey {
    pub start: u32,
    pub end: u32,
}

impl CacheKey for PostingListGroupKey {
    type ValueType = PostingListGroup;

    fn key(&self) -> std::borrow::Cow<'_, str> {
        format!("postings-{}-{}", self.start, self.end).into()
    }

    fn type_name() -> &'static str {
        "PostingListGroup"
    }

    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.scalar.inverted.posting-list-group-key", 1)
    }

    fn write_key(&self, builder: &mut KeyBuilder) {
        builder.write_u32(self.start);
        builder.write_u32(self.end);
    }

    fn codec() -> Option<CacheCodec> {
        Some(CacheCodec::from_impl::<PostingListGroup>())
    }
}

/// Internal cache-key decorator that isolates impact-bearing posting values
/// without changing the source-compatible public posting key structs.
#[derive(Debug, Clone)]
pub(super) struct ImpactAwareCacheKey<K> {
    inner: K,
    has_impacts: bool,
}

impl<K: CacheKey> CacheKey for ImpactAwareCacheKey<K> {
    type ValueType = K::ValueType;

    fn key(&self) -> std::borrow::Cow<'_, str> {
        if self.has_impacts {
            format!("{}-impacts", self.inner.key()).into()
        } else {
            self.inner.key()
        }
    }

    fn type_name() -> &'static str {
        K::type_name()
    }

    fn stable_type_id() -> &'static str {
        K::stable_type_id()
    }

    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.scalar.inverted.impact-aware-key", 1)
    }

    fn write_key(&self, builder: &mut KeyBuilder) {
        let inner_schema = K::schema();
        builder.write_str(K::stable_type_id());
        builder.write_str(inner_schema.id());
        builder.write_u32(inner_schema.version());
        builder.write_variant(if self.has_impacts { 1 } else { 0 });
        self.inner.write_key(builder);
    }

    fn codec() -> Option<CacheCodec> {
        K::codec()
    }
}

pub(super) fn posting_list_cache_key(
    token_id: u32,
    has_impacts: bool,
) -> ImpactAwareCacheKey<PostingListKey> {
    ImpactAwareCacheKey {
        inner: PostingListKey { token_id },
        has_impacts,
    }
}

pub(super) fn posting_list_group_cache_key(
    start: u32,
    end: u32,
    has_impacts: bool,
) -> ImpactAwareCacheKey<PostingListGroupKey> {
    ImpactAwareCacheKey {
        inner: PostingListGroupKey { start, end },
        has_impacts,
    }
}

#[derive(Debug, Clone, DeepSizeOf)]
pub(super) struct PostingMetadataValue {
    pub(super) max_score: f32,
    pub(super) length: u32,
}

#[derive(Debug, Clone)]
pub(super) struct PostingMetadataKey {
    pub(super) token_id: u32,
}

impl CacheKey for PostingMetadataKey {
    type ValueType = PostingMetadataValue;

    fn key(&self) -> std::borrow::Cow<'_, str> {
        format!("posting-metadata-{}", self.token_id).into()
    }

    fn type_name() -> &'static str {
        "PostingMetadata"
    }

    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.scalar.inverted.posting-metadata-key", 1)
    }

    fn write_key(&self, builder: &mut KeyBuilder) {
        builder.write_u32(self.token_id);
    }
}

/// RAM-only cache key for a partition's bulk V2 posting metadata
/// (`max_scores` + `lengths`, `8 * num_tokens` bytes). Owned and weighed by
/// Moka when cache-backed so idle snapshots retain zero strong references.
#[derive(Debug, Clone)]
pub(super) struct PartitionPostingMetadataKey {
    pub(super) partition_id: u64,
}

impl CacheKey for PartitionPostingMetadataKey {
    type ValueType = LoadedPostingMetadata;

    fn key(&self) -> std::borrow::Cow<'_, str> {
        format!("partition-posting-metadata-{}", self.partition_id).into()
    }

    fn type_name() -> &'static str {
        "PartitionPostingMetadata"
    }

    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.scalar.inverted.partition-posting-metadata-key", 1)
    }

    fn write_key(&self, builder: &mut KeyBuilder) {
        builder.write_u64(self.partition_id);
    }
}

/// Fetch the actual RAM-resident `Arc<K::ValueType>` for a RAM-only (`codec() == None`)
/// key during active prewarm verification/recovery, without recording unsupported
/// resident probes as misses and without ever touching disk.
pub(in crate::scalar::inverted) async fn fetch_active_warm_ram_entry<K>(
    cache: &WeakLanceCache,
    key: &K,
) -> Option<Arc<K::ValueType>>
where
    K: CacheKey,
    K::ValueType: DeepSizeOf + Send + Sync + 'static,
{
    debug_assert!(
        K::codec().is_none(),
        "fetch_active_warm_ram_entry is strictly for RAM-only (codec == None) keys"
    );
    let warm_cache = cache.with_load_origin(lance_core::cache::CacheLoadOrigin::Warm);
    if warm_cache.peek_resident_with_key(key).await {
        return warm_cache.get_resident_with_key(key).await;
    }
    if warm_cache.supports_non_promoting_reads() {
        warm_cache.get_without_promotion_with_key(key).await
    } else {
        warm_cache.get_with_key(key).await
    }
}

#[derive(Debug, Clone)]
pub struct PositionKey {
    pub token_id: u32,
}

impl CacheKey for PositionKey {
    type ValueType = Positions;

    fn key(&self) -> std::borrow::Cow<'_, str> {
        format!("positions-{}", self.token_id).into()
    }

    fn type_name() -> &'static str {
        "Position"
    }

    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.scalar.inverted.position-key", 1)
    }

    fn write_key(&self, builder: &mut KeyBuilder) {
        builder.write_u32(self.token_id);
    }

    fn codec() -> Option<CacheCodec> {
        Some(CacheCodec::from_impl::<Positions>())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum CompressedPositionStorage {
    LegacyPerDoc(ListArray),
    SharedStream(SharedPositionStream),
}

impl DeepSizeOf for CompressedPositionStorage {
    fn deep_size_of_children(&self, _context: &mut lance_core::deepsize::Context) -> usize {
        match self {
            Self::LegacyPerDoc(positions) => sliced_cache_bytes(positions),
            Self::SharedStream(stream) => stream.size(),
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct SharedPositionStream {
    codec: PositionStreamCodec,
    block_offsets: Arc<[u32]>,
    // Stored with shared ownership so cache hits can clone position streams
    // without copying either offsets or bytes.
    bytes: bytes::Bytes,
    retained_bytes: usize,
    // Set when `bytes` owns a strict reader reservation covering both
    // `block_offsets` and `bytes` for the lifetime of this stream.
    admitted_owner: bool,
}

impl PartialEq for SharedPositionStream {
    fn eq(&self, other: &Self) -> bool {
        self.codec == other.codec
            && self.block_offsets == other.block_offsets
            && self.bytes == other.bytes
    }
}

impl Eq for SharedPositionStream {}

impl SharedPositionStream {
    pub fn new(codec: PositionStreamCodec, block_offsets: Vec<u32>, bytes: bytes::Bytes) -> Self {
        Self {
            codec,
            block_offsets: Arc::from(block_offsets.into_boxed_slice()),
            retained_bytes: bytes.len(),
            bytes,
            admitted_owner: false,
        }
    }

    pub(super) fn new_admitted(
        codec: PositionStreamCodec,
        block_offsets: Arc<[u32]>,
        bytes: bytes::Bytes,
    ) -> Self {
        Self {
            codec,
            block_offsets,
            retained_bytes: bytes.len(),
            bytes,
            admitted_owner: true,
        }
    }

    pub(super) fn from_arrow(
        codec: PositionStreamCodec,
        block_offsets: Vec<u32>,
        values: LargeBinaryArray,
    ) -> Self {
        debug_assert_eq!(values.len(), 1);
        let offset = values.value_offsets()[0] as usize;
        let len = values.value_length(0) as usize;
        let (_, buffer, _) = values.into_parts();
        let capacity = buffer.capacity();
        // Capacity alone is insufficient: custom owners can report a small
        // visible span while retaining a much larger allocation. Consuming
        // conversions certify unique standard ownership without copying.
        // Permit at most one 64-byte alignment tail, charged in full.
        let bytes = if capacity > 0 && capacity <= len.saturating_add(64) {
            match buffer.into_vec::<u8>() {
                Ok(bytes) => Ok(bytes::Bytes::from(bytes).slice(offset..offset + len)),
                Err(buffer) => buffer.into_mutable().map(|buffer| {
                    let buffer = arrow::buffer::ScalarBuffer::<u8>::from(
                        Buffer::from(buffer).slice_with_length(offset, len),
                    );
                    bytes::Bytes::from_owner(buffer)
                }),
            }
        } else {
            Err(buffer)
        };
        let (bytes, retained_bytes) = match bytes {
            Ok(bytes) => (bytes, capacity),
            Err(buffer) => (
                bytes::Bytes::copy_from_slice(&buffer[offset..offset + len]),
                len,
            ),
        };
        let mut stream = Self::new(codec, block_offsets, bytes);
        stream.retained_bytes = retained_bytes;
        stream
    }

    pub fn codec(&self) -> PositionStreamCodec {
        self.codec
    }

    pub fn block_count(&self) -> usize {
        self.block_offsets.len()
    }

    pub fn block_range(&self, index: usize) -> Range<usize> {
        let start = self.block_offsets[index] as usize;
        let end = self
            .block_offsets
            .get(index + 1)
            .map(|offset| *offset as usize)
            .unwrap_or(self.bytes.len());
        start..end
    }

    pub fn block(&self, index: usize) -> &[u8] {
        let range = self.block_range(index);
        &self.bytes[range]
    }

    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    pub fn block_offsets(&self) -> &[u32] {
        self.block_offsets.as_ref()
    }

    pub fn size(&self) -> usize {
        self.block_offsets.len() * std::mem::size_of::<u32>() + self.retained_bytes
    }

    pub(super) fn add_allocations(
        &self,
        allocations: &mut PostingAllocations,
        backing: Option<CacheBacking>,
    ) {
        if self.admitted_owner {
            return;
        }
        allocations.add(
            self.block_offsets.as_ptr() as usize,
            2 * size_of::<usize>() + size_of_val(self.block_offsets.as_ref()),
        );
        allocations.add_buffer(self.bytes.as_ptr() as usize, self.retained_bytes, backing);
    }
}

/// A group of consecutive posting lists held in a single cache entry, in row
/// order (issue #7040). Prewarmed modern groups without positions retain only
/// the compact Arrow posting rows read from `invert.lance`; max-score/length
/// metadata stays in the reader and is injected when a query creates a
/// posting-list view. Cold-loaded groups may keep inline metadata to preserve
/// one-read query loading. Legacy and position-bearing prewarm paths use the
/// materialized fallback.
#[derive(Debug, Clone)]
pub struct PostingListGroup {
    pub(in super::super) storage: PostingListGroupStorage,
}

// A materialized group owns up to a group's worth of posting lists, next to
// which the packed variant's extra inline bytes are small, while boxing the
// packed variant would add a cold pointer chase to every posting view.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone)]
pub(in super::super) enum PostingListGroupStorage {
    Packed(PackedPostingListGroup),
    Compact(CompactPostingListGroup),
    Materialized(Vec<PostingList>),
}

pub(in super::super) const COMPACT_FLAG_HAS_IMPACTS: u8 = 1 << 0;
pub(in super::super) const COMPACT_FLAG_HAS_INLINE_METADATA: u8 = 1 << 1;
pub(in super::super) const COMPACT_FLAG_IS_MIXED: u8 = 1 << 2;
pub(in super::super) const COMPACT_FLAGS_MASK: u8 =
    COMPACT_FLAG_HAS_IMPACTS | COMPACT_FLAG_HAS_INLINE_METADATA | COMPACT_FLAG_IS_MIXED;

#[derive(Debug, Clone, Copy)]
struct CompactSectionOffsets {
    bitmap_words: usize,
    bitmap_off: usize,
    ranks_off: usize,
    doc_ids_off: usize,
    wide_freqs_off: usize,
    max_scores_off: usize,
    freqs_u8_off: usize,
    norms_u8_off: usize,
    total_len: usize,
}

impl CompactSectionOffsets {
    fn compute(
        num_slots: u32,
        num_singletons: u32,
        num_wide_freqs: u32,
        flags: u8,
    ) -> Result<Self> {
        let is_mixed = (flags & COMPACT_FLAG_IS_MIXED) != 0;
        let has_inline_metadata = (flags & COMPACT_FLAG_HAS_INLINE_METADATA) != 0;
        let has_impacts = (flags & COMPACT_FLAG_HAS_IMPACTS) != 0;

        let n = num_slots as usize;
        let s = num_singletons as usize;
        let w = num_wide_freqs as usize;
        let bitmap_words = if is_mixed { n.div_ceil(64) } else { 0 };

        let bitmap_off = 0usize;
        let bitmap_len = bitmap_words
            .checked_mul(size_of::<u64>())
            .ok_or_else(|| Error::index("compact posting group bitmap size overflow"))?;
        let ranks_off = bitmap_off
            .checked_add(bitmap_len)
            .ok_or_else(|| Error::index("compact posting group ranks offset overflow"))?;
        let ranks_len = bitmap_words
            .checked_mul(size_of::<u32>())
            .ok_or_else(|| Error::index("compact posting group ranks size overflow"))?;
        let doc_ids_off = ranks_off
            .checked_add(ranks_len)
            .ok_or_else(|| Error::index("compact posting group doc_ids offset overflow"))?;
        let doc_ids_len = s
            .checked_mul(size_of::<u32>())
            .ok_or_else(|| Error::index("compact posting group doc_ids size overflow"))?;
        let wide_freqs_off = doc_ids_off
            .checked_add(doc_ids_len)
            .ok_or_else(|| Error::index("compact posting group wide_freqs offset overflow"))?;
        let wide_freqs_len = w
            .checked_mul(2 * size_of::<u32>())
            .ok_or_else(|| Error::index("compact posting group wide_freqs size overflow"))?;
        let max_scores_off = wide_freqs_off
            .checked_add(wide_freqs_len)
            .ok_or_else(|| Error::index("compact posting group max_scores offset overflow"))?;
        let max_scores_len = if has_inline_metadata {
            s.checked_mul(size_of::<f32>())
                .ok_or_else(|| Error::index("compact posting group max_scores size overflow"))?
        } else {
            0
        };
        let freqs_u8_off = max_scores_off
            .checked_add(max_scores_len)
            .ok_or_else(|| Error::index("compact posting group freqs_u8 offset overflow"))?;
        let norms_u8_off = freqs_u8_off
            .checked_add(s)
            .ok_or_else(|| Error::index("compact posting group norms_u8 offset overflow"))?;
        let norms_u8_len = if has_impacts { s } else { 0 };
        let total_len = norms_u8_off
            .checked_add(norms_u8_len)
            .ok_or_else(|| Error::index("compact posting group total size overflow"))?;

        Ok(Self {
            bitmap_words,
            bitmap_off,
            ranks_off,
            doc_ids_off,
            wide_freqs_off,
            max_scores_off,
            freqs_u8_off,
            norms_u8_off,
            total_len,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CompactSlotLookup {
    Singleton(usize),
    Fallback(usize),
}

/// Compact in-memory group representation storing canonical singleton (`df = 1`)
/// postings in a single contiguous little-endian [`bytes::Bytes`] buffer with
/// zero Arrow buffers and zero lazy impact-cache reservations (~6 B/token with
/// impacts, ~5 B/token without). Mixed groups keep only non-singleton /
/// non-canonical fallback rows in a boxed [`PackedPostingListGroup`].
#[derive(Debug, Clone)]
pub(in super::super) struct CompactPostingListGroup {
    pub(in super::super) data: bytes::Bytes,
    pub(in super::super) fallback: Option<Box<PackedPostingListGroup>>,
    pub(in super::super) num_slots: u32,
    pub(in super::super) num_singletons: u32,
    pub(in super::super) num_wide_freqs: u32,
    pub(in super::super) block_size: u32,
    pub(in super::super) posting_tail_codec: PostingTailCodec,
    pub(in super::super) flags: u8,
}

impl CompactPostingListGroup {
    #[inline]
    pub(in super::super) fn has_impacts(&self) -> bool {
        (self.flags & COMPACT_FLAG_HAS_IMPACTS) != 0
    }

    #[inline]
    pub(in super::super) fn has_inline_metadata(&self) -> bool {
        (self.flags & COMPACT_FLAG_HAS_INLINE_METADATA) != 0
    }

    #[inline]
    pub(in super::super) fn is_mixed(&self) -> bool {
        (self.flags & COMPACT_FLAG_IS_MIXED) != 0
    }

    #[inline]
    fn offsets(&self) -> CompactSectionOffsets {
        CompactSectionOffsets::compute(
            self.num_slots,
            self.num_singletons,
            self.num_wide_freqs,
            self.flags,
        )
        .expect("validated compact posting group offsets cannot overflow")
    }

    #[inline]
    fn read_u32_le(&self, offset: usize) -> u32 {
        u32::from_le_bytes(self.data[offset..offset + 4].try_into().unwrap())
    }

    #[inline]
    fn read_u64_le(&self, offset: usize) -> u64 {
        u64::from_le_bytes(self.data[offset..offset + 8].try_into().unwrap())
    }

    #[inline]
    fn read_f32_le(&self, offset: usize) -> f32 {
        f32::from_le_bytes(self.data[offset..offset + 4].try_into().unwrap())
    }

    #[inline]
    fn lookup_slot(&self, slot: usize, offsets: &CompactSectionOffsets) -> CompactSlotLookup {
        debug_assert!(slot < self.num_slots as usize);
        if !self.is_mixed() {
            return CompactSlotLookup::Singleton(slot);
        }
        let word_idx = slot >> 6;
        let bit_idx = slot & 63;
        let word = self.read_u64_le(offsets.bitmap_off + word_idx * 8);
        let mask = (1u64 << bit_idx) - 1;
        let rank_before = self.read_u32_le(offsets.ranks_off + word_idx * 4) as usize
            + (word & mask).count_ones() as usize;
        if (word >> bit_idx) & 1 != 0 {
            CompactSlotLookup::Singleton(rank_before)
        } else {
            CompactSlotLookup::Fallback(slot - rank_before)
        }
    }

    #[inline]
    fn doc_id(&self, singleton_idx: usize, offsets: &CompactSectionOffsets) -> u32 {
        self.read_u32_le(offsets.doc_ids_off + singleton_idx * 4)
    }

    #[inline]
    fn inline_max_score(&self, singleton_idx: usize, offsets: &CompactSectionOffsets) -> f32 {
        debug_assert!(self.has_inline_metadata());
        self.read_f32_le(offsets.max_scores_off + singleton_idx * 4)
    }

    #[inline]
    fn frequency(&self, singleton_idx: usize, offsets: &CompactSectionOffsets) -> u32 {
        let freq_byte = self.data[offsets.freqs_u8_off + singleton_idx];
        if freq_byte != 0 {
            return u32::from(freq_byte);
        }
        let target = singleton_idx as u32;
        let mut lo = 0usize;
        let mut hi = self.num_wide_freqs as usize;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let entry_off = offsets.wide_freqs_off + mid * 8;
            let key = self.read_u32_le(entry_off);
            match key.cmp(&target) {
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
                std::cmp::Ordering::Equal => return self.read_u32_le(entry_off + 4),
            }
        }
        unreachable!(
            "validated compact posting group wide_freqs must contain every 0-sentinel slot"
        )
    }

    #[inline]
    fn impact_norm(&self, singleton_idx: usize, offsets: &CompactSectionOffsets) -> Option<u8> {
        self.has_impacts()
            .then(|| self.data[offsets.norms_u8_off + singleton_idx])
    }

    #[allow(clippy::too_many_arguments)]
    pub(in super::super) fn from_serialized(
        num_slots: u32,
        num_singletons: u32,
        num_wide_freqs: u32,
        block_size: u32,
        posting_tail_codec: PostingTailCodec,
        flags: u8,
        data: bytes::Bytes,
        fallback_batch: Option<RecordBatch>,
        cache_backing: Option<CacheBacking>,
    ) -> Result<Self> {
        if (flags & !COMPACT_FLAGS_MASK) != 0 {
            return Err(Error::io(format!(
                "compact posting group has reserved flag bits set: {flags:#04x}"
            )));
        }
        let block_size_usize = validate_block_size(block_size as usize)?;
        if num_singletons == 0 || num_singletons > num_slots {
            return Err(Error::io(format!(
                "compact posting group has invalid singleton count {num_singletons} for {num_slots} slots"
            )));
        }
        if num_wide_freqs > num_singletons {
            return Err(Error::io(format!(
                "compact posting group wide_freqs count {num_wide_freqs} exceeds singletons {num_singletons}"
            )));
        }
        let is_mixed = (flags & COMPACT_FLAG_IS_MIXED) != 0;
        let has_impacts = (flags & COMPACT_FLAG_HAS_IMPACTS) != 0;
        let has_inline_metadata = (flags & COMPACT_FLAG_HAS_INLINE_METADATA) != 0;
        if is_mixed != (num_singletons < num_slots) {
            return Err(Error::io(format!(
                "compact posting group is_mixed={is_mixed} disagrees with singletons={num_singletons}, slots={num_slots}"
            )));
        }
        let offsets =
            CompactSectionOffsets::compute(num_slots, num_singletons, num_wide_freqs, flags)
                .map_err(|err| Error::io(err.to_string()))?;
        if data.len() != offsets.total_len {
            return Err(Error::io(format!(
                "compact posting group payload length {} does not match expected {}",
                data.len(),
                offsets.total_len
            )));
        }

        if is_mixed {
            let rem = (num_slots as usize) % 64;
            if rem != 0 {
                let last_word_off = offsets.bitmap_off + (offsets.bitmap_words - 1) * 8;
                let last_word =
                    u64::from_le_bytes(data[last_word_off..last_word_off + 8].try_into().unwrap());
                if (last_word >> rem) != 0 {
                    return Err(Error::io(
                        "compact posting group bitmap has non-zero unused trailing padding bits"
                            .to_string(),
                    ));
                }
            }
            let mut running_popcount = 0u32;
            for word_idx in 0..offsets.bitmap_words {
                let rank_off = offsets.ranks_off + word_idx * 4;
                let stored_rank =
                    u32::from_le_bytes(data[rank_off..rank_off + 4].try_into().unwrap());
                if stored_rank != running_popcount {
                    return Err(Error::io(format!(
                        "compact posting group prefix rank[{word_idx}]={stored_rank} does not match expected {running_popcount}"
                    )));
                }
                let word_off = offsets.bitmap_off + word_idx * 8;
                let word = u64::from_le_bytes(data[word_off..word_off + 8].try_into().unwrap());
                running_popcount = running_popcount
                    .checked_add(word.count_ones())
                    .ok_or_else(|| Error::io("compact posting group bitmap rank overflow"))?;
            }
            if running_popcount != num_singletons {
                return Err(Error::io(format!(
                    "compact posting group bitmap popcount {running_popcount} does not match num_singletons {num_singletons}"
                )));
            }
        }

        let mut wide_cursor = 0usize;
        let num_wide = num_wide_freqs as usize;
        for singleton_idx in 0..num_singletons as usize {
            let doc_off = offsets.doc_ids_off + singleton_idx * 4;
            let doc_id = u32::from_le_bytes(data[doc_off..doc_off + 4].try_into().unwrap());
            if doc_id == u32::MAX {
                return Err(Error::io(format!(
                    "compact posting group singleton {singleton_idx} has reserved doc_id u32::MAX"
                )));
            }
            let freq_byte = data[offsets.freqs_u8_off + singleton_idx];
            if freq_byte == 0 {
                if wide_cursor >= num_wide {
                    return Err(Error::io(format!(
                        "compact posting group singleton {singleton_idx} missing wide_freqs entry"
                    )));
                }
                let entry_off = offsets.wide_freqs_off + wide_cursor * 8;
                let entry_idx =
                    u32::from_le_bytes(data[entry_off..entry_off + 4].try_into().unwrap());
                let entry_freq =
                    u32::from_le_bytes(data[entry_off + 4..entry_off + 8].try_into().unwrap());
                if entry_idx != singleton_idx as u32 || entry_freq < 256 {
                    return Err(Error::io(format!(
                        "compact posting group wide_freqs[{wide_cursor}]=({entry_idx}, {entry_freq}) invalid for singleton {singleton_idx}"
                    )));
                }
                wide_cursor += 1;
            }
        }
        if wide_cursor != num_wide {
            return Err(Error::io(format!(
                "compact posting group has {} unreferenced wide_freqs entries",
                num_wide - wide_cursor
            )));
        }

        let fallback = match (is_mixed, fallback_batch) {
            (false, None) => None,
            (false, Some(_)) => {
                return Err(Error::io(
                    "non-mixed compact posting group must not contain a fallback batch".to_string(),
                ));
            }
            (true, None) => {
                return Err(Error::io(
                    "mixed compact posting group is missing its fallback batch".to_string(),
                ));
            }
            (true, Some(batch)) => {
                let expected_fallback_rows = (num_slots - num_singletons) as usize;
                let mut packed =
                    PackedPostingListGroup::try_new(batch, posting_tail_codec, block_size_usize)
                        .map_err(|err| Error::io(err.to_string()))?;
                if packed.batch.num_rows() != expected_fallback_rows {
                    return Err(Error::io(format!(
                        "compact posting group fallback row count {} does not match expected {expected_fallback_rows}",
                        packed.batch.num_rows()
                    )));
                }
                if packed.has_impacts() != has_impacts {
                    return Err(Error::io(format!(
                        "compact posting group fallback has_impacts={} disagrees with header has_impacts={has_impacts}",
                        packed.has_impacts()
                    )));
                }
                if packed.has_inline_metadata() != has_inline_metadata {
                    return Err(Error::io(format!(
                        "compact posting group fallback has_inline_metadata={} disagrees with header has_inline_metadata={has_inline_metadata}",
                        packed.has_inline_metadata()
                    )));
                }
                packed.cache_backing = cache_backing;
                Some(Box::new(packed))
            }
        };

        Ok(Self {
            data,
            fallback,
            num_slots,
            num_singletons,
            num_wide_freqs,
            block_size,
            posting_tail_codec,
            flags,
        })
    }

    fn take_slot(&self, slot: usize) -> Result<PostingListGroup> {
        if slot >= self.num_slots as usize {
            return Err(Error::index(format!(
                "compact posting group slot {slot} out of bounds for {} slots",
                self.num_slots
            )));
        }
        let offsets = self.offsets();
        match self.lookup_slot(slot, &offsets) {
            CompactSlotLookup::Singleton(singleton_idx) => {
                let doc_id = self.doc_id(singleton_idx, &offsets);
                let freq = self.frequency(singleton_idx, &offsets);
                let norm = self.impact_norm(singleton_idx, &offsets);
                let inline_max_score = self
                    .has_inline_metadata()
                    .then(|| self.inline_max_score(singleton_idx, &offsets));
                let detached_flags = self.flags & !COMPACT_FLAG_IS_MIXED;
                let num_wide = u32::from(freq >= 256);
                let detached_offsets =
                    CompactSectionOffsets::compute(1, 1, num_wide, detached_flags)?;
                let mut buf = vec![0u8; detached_offsets.total_len];
                buf[detached_offsets.doc_ids_off..detached_offsets.doc_ids_off + 4]
                    .copy_from_slice(&doc_id.to_le_bytes());
                if freq >= 256 {
                    buf[detached_offsets.wide_freqs_off..detached_offsets.wide_freqs_off + 4]
                        .copy_from_slice(&0u32.to_le_bytes());
                    buf[detached_offsets.wide_freqs_off + 4..detached_offsets.wide_freqs_off + 8]
                        .copy_from_slice(&freq.to_le_bytes());
                    buf[detached_offsets.freqs_u8_off] = 0;
                } else {
                    buf[detached_offsets.freqs_u8_off] = freq as u8;
                }
                if let Some(max_score) = inline_max_score {
                    buf[detached_offsets.max_scores_off..detached_offsets.max_scores_off + 4]
                        .copy_from_slice(&max_score.to_le_bytes());
                }
                if let Some(norm) = norm {
                    buf[detached_offsets.norms_u8_off] = norm;
                }
                Ok(PostingListGroup {
                    storage: PostingListGroupStorage::Compact(Self {
                        data: bytes::Bytes::from(buf),
                        fallback: None,
                        num_slots: 1,
                        num_singletons: 1,
                        num_wide_freqs: num_wide,
                        block_size: self.block_size,
                        posting_tail_codec: self.posting_tail_codec,
                        flags: detached_flags,
                    }),
                })
            }
            CompactSlotLookup::Fallback(fb_slot) => {
                let fallback = self.fallback.as_deref().ok_or_else(|| {
                    Error::index("mixed compact posting group missing fallback storage")
                })?;
                fallback.take_slot(fb_slot)
            }
        }
    }

    fn query_posting(
        &self,
        slot: usize,
        max_score: Option<f32>,
        length: Option<u32>,
    ) -> Result<Option<QueryPosting>> {
        if slot >= self.num_slots as usize {
            return Ok(None);
        }
        let offsets = self.offsets();
        match self.lookup_slot(slot, &offsets) {
            CompactSlotLookup::Singleton(singleton_idx) => {
                let resolved_max_score = if self.has_inline_metadata() {
                    self.inline_max_score(singleton_idx, &offsets)
                } else {
                    max_score.ok_or_else(|| {
                        Error::index(
                            "compact posting group requires max-score metadata".to_string(),
                        )
                    })?
                };
                if let Some(ext_length) = length
                    && ext_length != 1
                {
                    return Err(Error::index(format!(
                        "compact posting group singleton slot {slot} disagrees with external length {ext_length}"
                    )));
                }
                let doc_id = self.doc_id(singleton_idx, &offsets);
                let frequency = self.frequency(singleton_idx, &offsets);
                let impact_norm = self.impact_norm(singleton_idx, &offsets);
                Ok(Some(QueryPosting::Singleton(SingletonPostingList::new(
                    doc_id,
                    frequency,
                    resolved_max_score,
                    self.block_size as usize,
                    self.posting_tail_codec,
                    impact_norm,
                ))))
            }
            CompactSlotLookup::Fallback(fb_slot) => {
                let fallback = self.fallback.as_deref().ok_or_else(|| {
                    Error::index("mixed compact posting group missing fallback storage")
                })?;
                fallback
                    .posting_list(fb_slot, max_score, length)
                    .map(|opt| opt.map(QueryPosting::from))
            }
        }
    }

    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        let data_bytes = if !self.data.is_empty() && context.mark_seen(self.data.as_ptr() as usize)
        {
            self.data.len()
        } else {
            0
        };
        let fallback_bytes = self
            .fallback
            .as_deref()
            .map(|fb| {
                size_of::<PackedPostingListGroup>()
                    .saturating_add(fb.deep_size_of_children(context))
            })
            .unwrap_or(0);
        data_bytes.saturating_add(fallback_bytes)
    }
}

/// Shared lazily decoded derived state for multi-block (`> 1` block) slots in a
/// [`PackedPostingListGroup`]. Single-block slots (`<= 1` block) dominate sparse
/// and Zipfian vocabularies and do not retain per-token `OnceLock` state in the
/// cache group.
#[derive(Debug)]
pub(super) struct PackedMultiBlockStates {
    /// Strictly increasing row indices in `batch` whose posting list has > 1 block.
    pub(super) slots: Box<[u32]>,
    /// Shared lazily decoded block-head arrays, aligned with `slots`.
    pub(super) first_docs: Arc<[OnceLock<Box<[u32]>>]>,
    first_docs_bytes: usize,
    /// Shared lazily decoded impact skip data, aligned with `slots` when `IMPACT_COL` exists.
    pub(super) impacts: Option<Box<[OnceLock<ImpactSkipData>]>>,
}

impl PackedMultiBlockStates {
    #[inline]
    fn slot_index(&self, slot: u32) -> Option<usize> {
        self.slots.binary_search(&slot).ok()
    }
}

#[derive(Debug, Clone)]
pub(in super::super) struct PackedPostingListGroup {
    pub(in super::super) batch: RecordBatch,
    pub(in super::super) posting_tail_codec: PostingTailCodec,
    pub(in super::super) block_size: usize,
    // Every query builds one posting view per (partition, term), so what a
    // view reads is resolved from `batch` once: views neither search the
    // schema nor chase `ArrayRef`s into cold array objects. Only those buffers
    // are kept, since each group holds them inline and prewarm caches compact
    // contiguous ranges of dictionary rows.
    posting_offsets: OffsetBuffer<i32>,
    posting_blocks: LargeBinaryArray,
    // Inline (max_score, length) values; absent when the reader supplies them.
    metadata: Option<(ScalarBuffer<f32>, ScalarBuffer<u32>)>,
    // The impact column position, read only when a slot builds impact skip data.
    impact_column: Option<usize>,
    // Shared lazy state for multi-block slots only; absent when every slot in
    // the group has <= 1 posting block.
    pub(super) multi_block_states: Option<Arc<PackedMultiBlockStates>>,
    // Bounded lazy cache for keyed impact bounds on hot single-block slots;
    // absent when the group has no impact column or no single-block slots.
    pub(super) single_block_impact_cache: Option<Arc<SingleBlockImpactCache>>,
    pub(super) first_docs_state_capacity_bytes: usize,
    pub(super) impact_state_capacity_bytes: usize,
    pub(in super::super) cache_backing: Option<CacheBacking>,
}

impl PackedPostingListGroup {
    #[inline]
    pub(in super::super) fn has_impacts(&self) -> bool {
        self.impact_column.is_some()
    }

    #[inline]
    pub(in super::super) fn has_inline_metadata(&self) -> bool {
        self.metadata.is_some()
    }

    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        self.batch
            .columns()
            .iter()
            .map(|column| retained_cache_bytes(column.as_ref(), context))
            .sum::<usize>()
            .saturating_add(self.first_docs_state_capacity_bytes)
            .saturating_add(self.impact_state_capacity_bytes)
    }

    fn try_new(
        batch: RecordBatch,
        posting_tail_codec: PostingTailCodec,
        block_size: usize,
    ) -> Result<Self> {
        validate_block_size(block_size)?;
        if let Some(encoded_block_size) = batch.schema_ref().metadata().get(POSTING_BLOCK_SIZE_KEY)
        {
            let encoded_block_size = encoded_block_size.parse::<usize>().map_err(|err| {
                Error::index(format!(
                    "invalid {POSTING_BLOCK_SIZE_KEY} metadata value {encoded_block_size:?}: {err}"
                ))
            })?;
            if encoded_block_size != block_size {
                return Err(Error::index(format!(
                    "packed posting group {POSTING_BLOCK_SIZE_KEY}={encoded_block_size} does not match block_size={block_size}"
                )));
            }
        }

        // Projected reads may drop schema metadata. Restore the reader's
        // validated block size before the batch enters the packed cache so IPC
        // roundtrips remain self-describing. Older packed cache entries omit
        // the key and enter through new_packed with the legacy 128-doc default.
        let mut schema = batch.schema().as_ref().clone();
        schema
            .metadata
            .insert(POSTING_BLOCK_SIZE_KEY.to_owned(), block_size.to_string());
        let batch = batch.with_schema(Arc::new(schema))?;
        let posting_column = packed_list_column(&batch, POSTING_COL)?.ok_or_else(|| {
            Error::index(format!(
                "packed posting group column {POSTING_COL} must be List<LargeBinary>"
            ))
        })?;
        let postings = batch.column(posting_column).as_list::<i32>();
        let posting_offsets = postings.offsets().clone();
        let posting_blocks = postings.values().as_binary::<i64>().clone();
        let impact_column = packed_list_column(&batch, IMPACT_COL)?;
        let impact_list = impact_column.map(|col| batch.column(col).as_list::<i32>());

        let mut multi_block_slots = Vec::new();
        let mut multi_block_posting_blocks = 0usize;
        let mut multi_block_impact_derived_bytes = 0usize;
        let mut single_block_count = 0usize;
        for slot in 0..batch.num_rows() {
            let slot_blocks = postings.value_length(slot) as usize;
            let impact_entries = if let Some(impacts) = impact_list {
                let impact_entries = impacts.value_length(slot) as usize;
                let expected_impact_entries =
                    slot_blocks.saturating_add(slot_blocks.div_ceil(IMPACT_LEVEL1_BLOCKS));
                if impact_entries != expected_impact_entries {
                    return Err(Error::index(format!(
                        "packed posting group impact slot {slot} has {impact_entries} entries, expected {expected_impact_entries} for {slot_blocks} posting blocks"
                    )));
                }
                Some(impact_entries)
            } else {
                None
            };
            if slot_blocks > 1 {
                let slot_u32 = u32::try_from(slot).map_err(|_| {
                    Error::index(format!("packed posting group slot {slot} exceeds u32"))
                })?;
                multi_block_slots.push(slot_u32);
                multi_block_posting_blocks = multi_block_posting_blocks.saturating_add(slot_blocks);
                if let Some(impact_entries) = impact_entries {
                    multi_block_impact_derived_bytes = multi_block_impact_derived_bytes
                        .saturating_add(ImpactSkipData::derived_cache_bytes_for_entries(
                            impact_entries,
                        ));
                }
            } else if slot_blocks == 1 {
                single_block_count = single_block_count.saturating_add(1);
            }
        }

        let (single_block_impact_cache, single_block_impact_capacity_bytes) =
            if impact_column.is_some() && single_block_count > 0 {
                (
                    Some(Arc::new(SingleBlockImpactCache::new(single_block_count))),
                    SingleBlockImpactCache::capacity_bytes(single_block_count),
                )
            } else {
                (None, 0)
            };

        let (multi_block_states, first_docs_state_capacity_bytes, multi_block_impact_capacity) =
            if multi_block_slots.is_empty() {
                (None, 0, 0)
            } else {
                let count = multi_block_slots.len();
                let slots = multi_block_slots.into_boxed_slice();
                let first_docs: Arc<[OnceLock<Box<[u32]>>]> = (0..count)
                    .map(|_| OnceLock::new())
                    .collect::<Vec<_>>()
                    .into();
                let impacts = impact_column.map(|_| {
                    (0..count)
                        .map(|_| OnceLock::new())
                        .collect::<Vec<_>>()
                        .into_boxed_slice()
                });
                // Reserve the multi-block state container, slot index, lazy
                // first-docs slab, and block-head arrays it can retain so
                // warming derived state cannot grow past admission charge.
                let first_docs_capacity = 2 * std::mem::size_of::<usize>()
                    + std::mem::size_of::<PackedMultiBlockStates>()
                    + count.saturating_mul(std::mem::size_of::<u32>())
                    + 2 * std::mem::size_of::<usize>()
                    + count.saturating_mul(std::mem::size_of::<OnceLock<Box<[u32]>>>())
                    + multi_block_posting_blocks.saturating_mul(std::mem::size_of::<u32>());
                let impact_capacity = if impacts.is_some() {
                    count
                        .saturating_mul(std::mem::size_of::<OnceLock<ImpactSkipData>>())
                        .saturating_add(multi_block_impact_derived_bytes)
                } else {
                    0
                };
                (
                    Some(Arc::new(PackedMultiBlockStates {
                        slots,
                        first_docs_bytes: 2 * size_of::<usize>()
                            + size_of_val(first_docs.as_ref())
                            + multi_block_posting_blocks * size_of::<u32>(),
                        first_docs,
                        impacts,
                    })),
                    first_docs_capacity,
                    impact_capacity,
                )
            };
        let impact_state_capacity_bytes =
            multi_block_impact_capacity.saturating_add(single_block_impact_capacity_bytes);
        let metadata = match (
            batch.column_by_name(MAX_SCORE_COL),
            batch.column_by_name(LENGTH_COL),
        ) {
            (None, None) => None,
            (Some(max_scores), Some(lengths)) => {
                let max_scores = max_scores
                    .as_primitive_opt::<Float32Type>()
                    .ok_or_else(|| {
                        Error::index(format!(
                            "packed posting group column {MAX_SCORE_COL} must be Float32"
                        ))
                    })?;
                let lengths = lengths.as_primitive_opt::<UInt32Type>().ok_or_else(|| {
                    Error::index(format!(
                        "packed posting group column {LENGTH_COL} must be UInt32"
                    ))
                })?;
                if max_scores.null_count() != 0 || lengths.null_count() != 0 {
                    return Err(Error::index(
                        "packed posting group metadata columns must not contain nulls".to_string(),
                    ));
                }
                Some((max_scores.values().clone(), lengths.values().clone()))
            }
            _ => {
                return Err(Error::index(format!(
                    "packed posting group must contain both {MAX_SCORE_COL} and {LENGTH_COL}, or neither"
                )));
            }
        };

        Ok(Self {
            batch,
            posting_tail_codec,
            block_size,
            posting_offsets,
            posting_blocks,
            metadata,
            impact_column,
            multi_block_states,
            single_block_impact_cache,
            first_docs_state_capacity_bytes,
            impact_state_capacity_bytes,
            cache_backing: None,
        })
    }

    fn take_slot(&self, slot: usize) -> Result<PostingListGroup> {
        let slot_u32 = u32::try_from(slot)
            .map_err(|_| Error::index(format!("packed posting group slot {slot} exceeds u32")))?;
        let batch =
            arrow_select::take::take_record_batch(&self.batch, &UInt32Array::from(vec![slot_u32]))?;
        PostingListGroup::new_packed_with_block_size(
            batch,
            self.posting_tail_codec,
            self.block_size,
        )
    }

    fn validate_slot_doc_id(
        &self,
        slot: usize,
        token_id: u32,
        external_length: Option<u32>,
        num_docs: usize,
        validator: &mut ModernPostingValidator,
    ) -> Result<()> {
        let inline_length = self
            .metadata
            .as_ref()
            .map(|(_, inline_lengths)| inline_lengths[slot]);
        if let (Some(inline_len), Some(ext_len)) = (inline_length, external_length)
            && inline_len != ext_len
        {
            return Err(Error::index(format!(
                "packed posting group inline length {inline_len} disagrees with external length {ext_len} for token {token_id}"
            )));
        }
        let length = inline_length.or(external_length).ok_or_else(|| {
            Error::index(format!(
                "packed posting group requires length metadata for token {token_id}"
            ))
        })?;
        let block_start = self.posting_offsets[slot] as usize;
        let block_end = self.posting_offsets[slot + 1] as usize;
        let block_count = block_end - block_start;
        let expected_blocks = (length as usize).div_ceil(self.block_size);
        if block_count != expected_blocks {
            return Err(Error::index(format!(
                "packed posting group token {token_id} has {block_count} blocks, expected {expected_blocks} for length {length}"
            )));
        }
        let last_block = (block_count > 0).then(|| self.posting_blocks.value(block_end - 1));
        validator.validate_compressed(
            last_block,
            block_count,
            length,
            self.posting_tail_codec,
            self.block_size,
            &format!("token id {token_id}"),
            num_docs,
        )
    }

    fn posting_list(
        &self,
        slot: usize,
        max_score: Option<f32>,
        length: Option<u32>,
    ) -> Result<Option<PostingList>> {
        if slot >= self.batch.num_rows() {
            return Ok(None);
        }
        let blocks = list_slot(&self.posting_offsets, &self.posting_blocks, slot);
        let (max_score, length) = match &self.metadata {
            Some((max_scores, lengths)) => (max_scores[slot], lengths[slot]),
            None => (
                max_score.ok_or_else(|| {
                    Error::index("packed posting group requires max-score metadata".to_string())
                })?,
                length.ok_or_else(|| {
                    Error::index("packed posting group requires length metadata".to_string())
                })?,
            ),
        };
        let multi_idx = if blocks.len() > 1 {
            let slot_u32 = u32::try_from(slot).map_err(|_| {
                Error::index(format!("packed posting group slot {slot} exceeds u32"))
            })?;
            self.multi_block_states
                .as_ref()
                .and_then(|states| states.slot_index(slot_u32))
        } else {
            None
        };
        let first_docs = match (multi_idx, self.multi_block_states.as_ref()) {
            (Some(idx), Some(states)) => {
                FirstDocsState::packed(states.first_docs.clone(), idx, states.first_docs_bytes)
            }
            _ => FirstDocsState::inline_for_blocks(blocks.len()),
        };
        let impacts = self.impact_column.map(|impact_column| {
            let entries = || {
                let impacts = self.batch.column(impact_column).as_list::<i32>();
                list_slot(impacts.offsets(), impacts.values().as_binary(), slot)
            };
            match (multi_idx, self.multi_block_states.as_ref()) {
                (Some(idx), Some(states)) => states
                    .impacts
                    .as_ref()
                    .expect("packed multi-block impact states must match impact_column")[idx]
                    .get_or_init(|| {
                        ImpactSkipData::new(entries(), blocks.len())
                            .expect("packed impact entry count was validated at construction")
                    })
                    .clone(),
                _ if blocks.len() == 1 => {
                    if let (Some(slot_u32), Some(sb_cache)) = (
                        u32::try_from(slot).ok().filter(|&s| s != u32::MAX),
                        self.single_block_impact_cache.as_ref(),
                    ) {
                        sb_cache.get_or_insert(slot_u32, entries)
                    } else {
                        ImpactSkipData::new(entries(), 1)
                            .expect("packed impact entry count was validated at construction")
                    }
                }
                _ => ImpactSkipData::new(entries(), blocks.len())
                    .expect("packed impact entry count was validated at construction"),
            }
        });
        Ok(Some(PostingList::Compressed(
            CompressedPostingList::new_packed_slot(
                blocks,
                max_score,
                length,
                self.posting_tail_codec,
                self.block_size,
                impacts,
                first_docs,
            )
            .with_cache_backing(self.cache_backing),
        )))
    }
}

/// Position of the named column after checking that it is a non-null
/// `List<LargeBinary>`, so slot lookups can downcast it infallibly.
fn packed_list_column(batch: &RecordBatch, column_name: &str) -> Result<Option<usize>> {
    let Some((position, _)) = batch.schema_ref().column_with_name(column_name) else {
        return Ok(None);
    };
    let lists = batch.column(position).as_list_opt::<i32>().ok_or_else(|| {
        Error::index(format!(
            "packed posting group column {column_name} must be List<LargeBinary>"
        ))
    })?;
    if lists.values().as_binary_opt::<i64>().is_none() {
        return Err(Error::index(format!(
            "packed posting group column {column_name} must contain LargeBinary values, got {}",
            lists.values().data_type()
        )));
    }
    if lists.null_count() != 0 {
        return Err(Error::index(format!(
            "packed posting group column {column_name} must not contain nulls"
        )));
    }
    Ok(Some(position))
}

/// Same values as `ListArray::value(slot)` for a list with `offsets` into
/// `values`, sliced without boxing an `ArrayRef`.
fn list_slot(
    offsets: &OffsetBuffer<i32>,
    values: &LargeBinaryArray,
    slot: usize,
) -> LargeBinaryArray {
    let start = offsets[slot] as usize;
    let end = offsets[slot + 1] as usize;
    values.slice(start, end - start)
}

/// Pre-extracted raw Arrow slice view over a `List<LargeBinary>` posting/impact
/// column slot, allowing hot loops to avoid repeated downcasts while sharing
/// one canonical-singleton classifier.
#[derive(Clone, Copy)]
pub(super) struct RawBinaryListSlot<'a> {
    pub start: usize,
    pub end: usize,
    pub values: &'a LargeBinaryArray,
    pub offsets: &'a [i64],
    pub bytes: &'a [u8],
    pub has_nulls: bool,
}

/// Single source of truth for canonical-singleton row classification shared by
/// prewarm adaptive planning (`grouping.rs`) and cold/fallback packing (`cache.rs`).
///
/// Guarantees identical block-count, null, impact-entry, and fallback rules
/// across prewarm and reload without per-row allocations or Arrow downcasts.
#[inline]
pub(super) fn classify_canonical_singleton_row(
    length: u32,
    max_score: f32,
    posting: RawBinaryListSlot<'_>,
    impact: Option<RawBinaryListSlot<'_>>,
    posting_tail_codec: PostingTailCodec,
    block_size: usize,
) -> Option<(u32, u32, f32, Option<u8>)> {
    if length != 1 || posting.end - posting.start != 1 {
        return None;
    }
    if posting.has_nulls && posting.values.is_null(posting.start) {
        return None;
    }
    let p_start = posting.offsets[posting.start] as usize;
    let p_end = posting.offsets[posting.end] as usize;
    let (doc_id, freq) = super::super::encoding::decode_canonical_singleton_posting_block(
        &posting.bytes[p_start..p_end],
        max_score,
        posting_tail_codec,
        block_size,
    )?;
    if let Some(impact) = impact {
        if impact.end - impact.start != 2 {
            return None;
        }
        if impact.has_nulls
            && (impact.values.is_null(impact.start) || impact.values.is_null(impact.start + 1))
        {
            return None;
        }
        let i0_start = impact.offsets[impact.start] as usize;
        let i0_end = impact.offsets[impact.start + 1] as usize;
        let i1_end = impact.offsets[impact.start + 2] as usize;
        super::super::impact::decode_canonical_singleton_impact_entry(
            &impact.bytes[i0_start..i0_end],
            &impact.bytes[i0_end..i1_end],
            doc_id,
            freq,
        )
        .map(|norm| (doc_id, freq, max_score, Some(norm)))
    } else {
        Some((doc_id, freq, max_score, None))
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn decode_canonical_singleton_row(
    postings: &ListArray,
    posting_blocks: &LargeBinaryArray,
    impact_list: Option<&ListArray>,
    slot: usize,
    length: u32,
    max_score: f32,
    posting_tail_codec: PostingTailCodec,
    block_size: usize,
) -> Option<(u32, u32, f32, Option<u8>)> {
    let block_start = postings.value_offsets()[slot] as usize;
    let block_end = postings.value_offsets()[slot + 1] as usize;
    let posting = RawBinaryListSlot {
        start: block_start,
        end: block_end,
        values: posting_blocks,
        offsets: posting_blocks.value_offsets(),
        bytes: posting_blocks.values().as_slice(),
        has_nulls: posting_blocks.null_count() > 0,
    };
    let impact = impact_list.map(|impacts| {
        let impact_offsets = impacts.value_offsets();
        let impact_values = impacts.values().as_binary::<i64>();
        RawBinaryListSlot {
            start: impact_offsets[slot] as usize,
            end: impact_offsets[slot + 1] as usize,
            values: impact_values,
            offsets: impact_values.value_offsets(),
            bytes: impact_values.values().as_slice(),
            has_nulls: impact_values.null_count() > 0,
        }
    });
    classify_canonical_singleton_row(
        length,
        max_score,
        posting,
        impact,
        posting_tail_codec,
        block_size,
    )
}

/// Overhead charged by `LanceCache` for `Arc<T>` reference counters
/// (`lance_core::cache::cache_entry_size`).
pub(super) const CACHE_ARC_OVERHEAD_BYTES: usize =
    std::mem::size_of::<std::sync::atomic::AtomicUsize>() * 2;

/// Exact fixed overhead (excluding row payload/offset bytes, bitmap/ranks,
/// child null bitmaps, and fallback derived lazy caches) of a mixed
/// `CompactPostingListGroup` built via [`build_exact_fallback_batch`],
/// including worst-case unloaded inline metadata (`Float32Array` + `UInt32Array`)
/// and `LanceCache`'s `Arc` refcount header.
pub(super) fn exact_mixed_fixed_overhead(has_impacts: bool) -> usize {
    let list_cols = 1 + usize::from(has_impacts);
    std::mem::size_of::<PostingListGroup>()
        + CACHE_ARC_OVERHEAD_BYTES
        + std::mem::size_of::<PackedPostingListGroup>()
        + list_cols
            * (std::mem::size_of::<ListArray>()
                + std::mem::size_of::<LargeBinaryArray>()
                + std::mem::size_of::<i32>()
                + std::mem::size_of::<i64>())
        + std::mem::size_of::<Float32Array>()
        + std::mem::size_of::<UInt32Array>()
}

/// Copy selected rows from a `List<LargeBinary>` column into exact-capacity
/// Arrow buffers (`Buffer::from_vec`), avoiding `arrow_select::take::take_list`'s
/// child capacity over-allocation proportional to an un-sliced parent chunk.
fn build_exact_fallback_list_column(list: &ListArray, indices: &[u32]) -> Result<ArrayRef> {
    let list_offsets_in = list.offsets();
    let values_in = list.values().as_binary::<i64>();
    let value_offsets_in = values_in.offsets();
    let value_bytes_in = values_in.values().as_slice();
    let item_field = match list.data_type() {
        DataType::List(field) => field.clone(),
        other => {
            return Err(Error::index(format!(
                "expected List<LargeBinary> fallback column, got {other:?}"
            )));
        }
    };

    let mut total_entries = 0usize;
    let mut total_payload = 0usize;
    let mut any_list_null = false;
    let mut any_child_null = false;
    for &idx in indices {
        let row = idx as usize;
        if list.is_null(row) {
            any_list_null = true;
            continue;
        }
        let start = list_offsets_in[row] as usize;
        let end = list_offsets_in[row + 1] as usize;
        total_entries = total_entries
            .checked_add(end - start)
            .ok_or_else(|| Error::index("fallback list entry count overflow"))?;
        for child in start..end {
            if values_in.is_null(child) {
                any_child_null = true;
            } else {
                let b_start = value_offsets_in[child] as usize;
                let b_end = value_offsets_in[child + 1] as usize;
                total_payload = total_payload
                    .checked_add(b_end - b_start)
                    .ok_or_else(|| Error::index("fallback binary payload size overflow"))?;
            }
        }
    }

    let mut list_offsets = Vec::<i32>::with_capacity(indices.len() + 1);
    list_offsets.push(0);
    let mut bin_offsets = Vec::<i64>::with_capacity(total_entries + 1);
    bin_offsets.push(0);
    let mut bin_values = Vec::<u8>::with_capacity(total_payload);
    let mut list_validity = any_list_null.then(|| vec![0u8; indices.len().div_ceil(8)]);
    let mut child_validity = any_child_null.then(|| vec![0u8; total_entries.div_ceil(8)]);

    let mut cur_entry = 0usize;
    for (out_row, &idx) in indices.iter().enumerate() {
        let row = idx as usize;
        if list.is_null(row) {
            list_offsets.push(
                i32::try_from(cur_entry)
                    .map_err(|_| Error::index("fallback list offset exceeds i32"))?,
            );
            continue;
        }
        if let Some(bits) = list_validity.as_mut() {
            bits[out_row >> 3] |= 1u8 << (out_row & 7);
        }
        let start = list_offsets_in[row] as usize;
        let end = list_offsets_in[row + 1] as usize;
        for child in start..end {
            if !values_in.is_null(child) {
                if let Some(bits) = child_validity.as_mut() {
                    bits[cur_entry >> 3] |= 1u8 << (cur_entry & 7);
                }
                let b_start = value_offsets_in[child] as usize;
                let b_end = value_offsets_in[child + 1] as usize;
                bin_values.extend_from_slice(&value_bytes_in[b_start..b_end]);
            }
            bin_offsets.push(
                i64::try_from(bin_values.len())
                    .map_err(|_| Error::index("fallback binary offset exceeds i64"))?,
            );
            cur_entry += 1;
        }
        list_offsets.push(
            i32::try_from(cur_entry)
                .map_err(|_| Error::index("fallback list offset exceeds i32"))?,
        );
    }

    let child_nulls = child_validity.map(|bits| {
        arrow::buffer::NullBuffer::new(arrow::buffer::BooleanBuffer::new(
            Buffer::from_vec(bits),
            0,
            total_entries,
        ))
    });
    let list_nulls = list_validity.map(|bits| {
        arrow::buffer::NullBuffer::new(arrow::buffer::BooleanBuffer::new(
            Buffer::from_vec(bits),
            0,
            indices.len(),
        ))
    });
    let values = LargeBinaryArray::try_new(
        OffsetBuffer::new(ScalarBuffer::from(bin_offsets)),
        Buffer::from_vec(bin_values),
        child_nulls,
    )?;
    let list_array = ListArray::try_new(
        item_field,
        OffsetBuffer::new(ScalarBuffer::from(list_offsets)),
        Arc::new(values),
        list_nulls,
    )?;
    Ok(Arc::new(list_array))
}

/// Build an exact-capacity fallback `RecordBatch` for a mixed
/// [`CompactPostingListGroup`], independent of parent prewarm chunk width.
pub(super) fn build_exact_fallback_batch(
    batch: &RecordBatch,
    fallback_indices: &[u32],
    store_inline_metadata: bool,
    has_batch_metadata: bool,
    external_max_scores: Option<&[f32]>,
    external_lengths: Option<&[u32]>,
) -> Result<RecordBatch> {
    let mut fields = Vec::with_capacity(batch.num_columns() + 2);
    let mut columns = Vec::with_capacity(batch.num_columns() + 2);
    let mut take_indices_cache: Option<UInt32Array> = None;

    for (field, col) in batch.schema_ref().fields().iter().zip(batch.columns()) {
        let name = field.name().as_str();
        let rebuilt: ArrayRef = if name == POSTING_COL || name == IMPACT_COL {
            let list = col.as_list_opt::<i32>().ok_or_else(|| {
                Error::index(format!(
                    "packed posting group column {name} must be List<LargeBinary>"
                ))
            })?;
            build_exact_fallback_list_column(list, fallback_indices)?
        } else if name == MAX_SCORE_COL {
            let scores = col.as_primitive::<Float32Type>().values();
            let mut out = Vec::with_capacity(fallback_indices.len());
            for &idx in fallback_indices {
                out.push(scores[idx as usize]);
            }
            Arc::new(Float32Array::from(out))
        } else if name == LENGTH_COL {
            let lens = col.as_primitive::<UInt32Type>().values();
            let mut out = Vec::with_capacity(fallback_indices.len());
            for &idx in fallback_indices {
                out.push(lens[idx as usize]);
            }
            Arc::new(UInt32Array::from(out))
        } else {
            let indices = take_indices_cache
                .get_or_insert_with(|| UInt32Array::from(fallback_indices.to_vec()));
            arrow_select::take::take(col.as_ref(), indices, None)?
        };
        fields.push(field.clone());
        columns.push(rebuilt);
    }

    if store_inline_metadata && !has_batch_metadata {
        let ext_scores = external_max_scores.ok_or_else(|| {
            Error::internal("inline metadata requested without external max_scores")
        })?;
        let ext_lens = external_lengths
            .ok_or_else(|| Error::internal("inline metadata requested without external lengths"))?;
        let mut fb_scores = Vec::with_capacity(fallback_indices.len());
        let mut fb_lens = Vec::with_capacity(fallback_indices.len());
        for &idx in fallback_indices {
            fb_scores.push(ext_scores[idx as usize]);
            fb_lens.push(ext_lens[idx as usize]);
        }
        fields.push(Arc::new(Field::new(
            MAX_SCORE_COL,
            DataType::Float32,
            false,
        )));
        columns.push(Arc::new(Float32Array::from(fb_scores)));
        fields.push(Arc::new(Field::new(LENGTH_COL, DataType::UInt32, false)));
        columns.push(Arc::new(UInt32Array::from(fb_lens)));
    }

    let schema = Arc::new(Schema::new_with_metadata(
        fields,
        batch.schema_ref().metadata().clone(),
    ));
    Ok(RecordBatch::try_new(schema, columns)?)
}

/// Concatenate two exact-capacity fallback `RecordBatch`es into a single
/// exact-capacity `RecordBatch` using `Buffer::from_vec`, avoiding
/// `arrow_select::concat`'s 64-byte/growth capacity over-allocation on
/// `List<LargeBinary>` columns across chunk boundaries.
pub(super) fn concat_exact_fallback_batches(
    head: &RecordBatch,
    tail: &RecordBatch,
) -> Result<RecordBatch> {
    let mut columns = Vec::with_capacity(head.num_columns());
    for (col_idx, field) in head.schema_ref().fields().iter().enumerate() {
        let name = field.name().as_str();
        let a = head.column(col_idx);
        let b = tail.column(col_idx);
        let combined: ArrayRef = if name == POSTING_COL || name == IMPACT_COL {
            let la = a.as_list::<i32>();
            let lb = b.as_list::<i32>();
            let item_field = match la.data_type() {
                DataType::List(f) => f.clone(),
                other => {
                    return Err(Error::index(format!(
                        "expected List<LargeBinary> fallback column, got {other:?}"
                    )));
                }
            };
            let va = la.values().as_binary::<i64>();
            let vb = lb.values().as_binary::<i64>();
            let total_rows = la.len() + lb.len();
            let total_entries = va.len() + vb.len();
            let a_payload = va.value_offsets()[va.len()] as usize - va.value_offsets()[0] as usize;
            let b_payload = vb.value_offsets()[vb.len()] as usize - vb.value_offsets()[0] as usize;
            let total_payload = a_payload + b_payload;
            let any_list_null = la.null_count() > 0 || lb.null_count() > 0;
            let any_child_null = va.null_count() > 0 || vb.null_count() > 0;

            let mut list_offsets = Vec::<i32>::with_capacity(total_rows + 1);
            list_offsets.push(0);
            let mut bin_offsets = Vec::<i64>::with_capacity(total_entries + 1);
            bin_offsets.push(0);
            let mut bin_values = Vec::<u8>::with_capacity(total_payload);
            let mut list_validity = any_list_null.then(|| vec![0u8; total_rows.div_ceil(8)]);
            let mut child_validity = any_child_null.then(|| vec![0u8; total_entries.div_ceil(8)]);

            let mut out_row = 0usize;
            let mut cur_entry = 0usize;
            for (list, vals) in [(la, va), (lb, vb)] {
                let lo = list.offsets();
                let vo = vals.offsets();
                let vb_slice = vals.values().as_slice();
                for row in 0..list.len() {
                    if list.is_null(row) {
                        list_offsets.push(
                            i32::try_from(cur_entry)
                                .map_err(|_| Error::index("fallback list offset exceeds i32"))?,
                        );
                        out_row += 1;
                        continue;
                    }
                    if let Some(bits) = list_validity.as_mut() {
                        bits[out_row >> 3] |= 1u8 << (out_row & 7);
                    }
                    let start = lo[row] as usize;
                    let end = lo[row + 1] as usize;
                    for child in start..end {
                        if !vals.is_null(child) {
                            if let Some(bits) = child_validity.as_mut() {
                                bits[cur_entry >> 3] |= 1u8 << (cur_entry & 7);
                            }
                            let b_start = vo[child] as usize;
                            let b_end = vo[child + 1] as usize;
                            bin_values.extend_from_slice(&vb_slice[b_start..b_end]);
                        }
                        bin_offsets.push(
                            i64::try_from(bin_values.len())
                                .map_err(|_| Error::index("fallback binary offset exceeds i64"))?,
                        );
                        cur_entry += 1;
                    }
                    list_offsets.push(
                        i32::try_from(cur_entry)
                            .map_err(|_| Error::index("fallback list offset exceeds i32"))?,
                    );
                    out_row += 1;
                }
            }
            let child_nulls = child_validity.map(|bits| {
                arrow::buffer::NullBuffer::new(arrow::buffer::BooleanBuffer::new(
                    Buffer::from_vec(bits),
                    0,
                    total_entries,
                ))
            });
            let list_nulls = list_validity.map(|bits| {
                arrow::buffer::NullBuffer::new(arrow::buffer::BooleanBuffer::new(
                    Buffer::from_vec(bits),
                    0,
                    total_rows,
                ))
            });
            let values = LargeBinaryArray::try_new(
                OffsetBuffer::new(ScalarBuffer::from(bin_offsets)),
                Buffer::from_vec(bin_values),
                child_nulls,
            )?;
            Arc::new(ListArray::try_new(
                item_field,
                OffsetBuffer::new(ScalarBuffer::from(list_offsets)),
                Arc::new(values),
                list_nulls,
            )?)
        } else if name == MAX_SCORE_COL {
            let sa = a.as_primitive::<Float32Type>().values();
            let sb = b.as_primitive::<Float32Type>().values();
            let mut out = Vec::with_capacity(sa.len() + sb.len());
            out.extend_from_slice(sa);
            out.extend_from_slice(sb);
            Arc::new(Float32Array::from(out))
        } else if name == LENGTH_COL {
            let la = a.as_primitive::<UInt32Type>().values();
            let lb = b.as_primitive::<UInt32Type>().values();
            let mut out = Vec::with_capacity(la.len() + lb.len());
            out.extend_from_slice(la);
            out.extend_from_slice(lb);
            Arc::new(UInt32Array::from(out))
        } else {
            arrow_select::concat::concat(&[a.as_ref(), b.as_ref()])?
        };
        columns.push(combined);
    }
    Ok(RecordBatch::try_new(head.schema(), columns)?)
}

/// Encode decoded canonical-singleton arrays into the compact flat payload
/// buffer shared by [`PostingListGroup::new_compact_or_packed`] and
/// single-pass adaptive prewarm planning.
#[allow(clippy::too_many_arguments)]
pub(super) fn encode_compact_singleton_buffer(
    num_slots: u32,
    bitmap: &[u64],
    doc_ids: &[u32],
    freqs_u8: &[u8],
    wide_freqs: &[(u32, u32)],
    singleton_max_scores: &[f32],
    norms_u8: &[u8],
    has_impacts: bool,
    store_inline_metadata: bool,
    is_mixed: bool,
) -> Result<(bytes::Bytes, u8)> {
    let mut flags = 0u8;
    if has_impacts {
        flags |= COMPACT_FLAG_HAS_IMPACTS;
    }
    if store_inline_metadata {
        flags |= COMPACT_FLAG_HAS_INLINE_METADATA;
    }
    if is_mixed {
        flags |= COMPACT_FLAG_IS_MIXED;
    }
    let num_singletons = doc_ids.len();
    let num_singletons_u32 = u32::try_from(num_singletons)
        .map_err(|_| Error::index(format!("singleton count {num_singletons} exceeds u32")))?;
    let num_wide_freqs_u32 = u32::try_from(wide_freqs.len())
        .map_err(|_| Error::index("wide_freqs count exceeds u32"))?;
    let offsets =
        CompactSectionOffsets::compute(num_slots, num_singletons_u32, num_wide_freqs_u32, flags)?;

    let mut buf = vec![0u8; offsets.total_len];
    if is_mixed {
        let mut running = 0u32;
        for (word_idx, &word) in bitmap.iter().enumerate() {
            let bm_off = offsets.bitmap_off + word_idx * 8;
            buf[bm_off..bm_off + 8].copy_from_slice(&word.to_le_bytes());
            let rk_off = offsets.ranks_off + word_idx * 4;
            buf[rk_off..rk_off + 4].copy_from_slice(&running.to_le_bytes());
            running += word.count_ones();
        }
        debug_assert_eq!(running, num_singletons_u32);
    }
    for (dst, &doc_id) in buf[offsets.doc_ids_off..offsets.doc_ids_off + num_singletons * 4]
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(doc_ids)
    {
        *dst = doc_id.to_le_bytes();
    }
    for (idx, &(singleton_idx, freq)) in wide_freqs.iter().enumerate() {
        let off = offsets.wide_freqs_off + idx * 8;
        buf[off..off + 4].copy_from_slice(&singleton_idx.to_le_bytes());
        buf[off + 4..off + 8].copy_from_slice(&freq.to_le_bytes());
    }
    if store_inline_metadata {
        for (dst, &score) in buf
            [offsets.max_scores_off..offsets.max_scores_off + num_singletons * 4]
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(singleton_max_scores)
        {
            *dst = score.to_le_bytes();
        }
    }
    buf[offsets.freqs_u8_off..offsets.freqs_u8_off + num_singletons].copy_from_slice(freqs_u8);
    if has_impacts {
        buf[offsets.norms_u8_off..offsets.norms_u8_off + num_singletons].copy_from_slice(norms_u8);
    }
    Ok((bytes::Bytes::from(buf), flags))
}

impl DeepSizeOf for PostingListGroup {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        match &self.storage {
            PostingListGroupStorage::Packed(group) => group.deep_size_of_children(context),
            PostingListGroupStorage::Compact(group) => group.deep_size_of_children(context),
            PostingListGroupStorage::Materialized(posting_lists) => {
                posting_lists.deep_size_of_children(context)
            }
        }
    }
}

impl PostingListGroup {
    pub(in super::super) fn new(posting_lists: Vec<PostingList>) -> Self {
        Self {
            storage: PostingListGroupStorage::Materialized(posting_lists),
        }
    }

    pub(in super::super) fn new_packed(
        batch: RecordBatch,
        posting_tail_codec: PostingTailCodec,
    ) -> Result<Self> {
        let block_size = parse_posting_block_size(batch.schema_ref().metadata())?;
        Self::new_packed_with_block_size(batch, posting_tail_codec, block_size)
    }

    pub(super) fn new_packed_with_block_size(
        batch: RecordBatch,
        posting_tail_codec: PostingTailCodec,
        block_size: usize,
    ) -> Result<Self> {
        Ok(Self {
            storage: PostingListGroupStorage::Packed(PackedPostingListGroup::try_new(
                batch,
                posting_tail_codec,
                block_size,
            )?),
        })
    }

    /// Build a compact singleton group when at least one row is a verified
    /// canonical singleton (`df = 1`), otherwise fall back to
    /// [`PackedPostingListGroup`] with zero singleton overhead.
    ///
    /// Transcodes eligible rows directly from `batch` (avoiding Arrow
    /// `shrink_to_fit` copies for singletons) and fuses modern DocId boundary
    /// validation when `validate_num_docs` is provided.
    #[allow(clippy::too_many_arguments)]
    pub(in super::super) fn new_compact_or_packed(
        batch: RecordBatch,
        posting_tail_codec: PostingTailCodec,
        block_size: usize,
        inline_metadata: bool,
        external_max_scores: Option<&[f32]>,
        external_lengths: Option<&[u32]>,
        validate_num_docs: Option<(u32, usize)>,
    ) -> Result<Self> {
        validate_block_size(block_size)?;
        let num_rows = batch.num_rows();
        let num_slots_u32 = u32::try_from(num_rows)
            .map_err(|_| Error::index(format!("posting group row count {num_rows} exceeds u32")))?;

        let posting_column = packed_list_column(&batch, POSTING_COL)?.ok_or_else(|| {
            Error::index(format!(
                "packed posting group column {POSTING_COL} must be List<LargeBinary>"
            ))
        })?;
        let postings = batch.column(posting_column).as_list::<i32>();
        let posting_offsets = postings.offsets();
        let posting_blocks = postings.values().as_binary::<i64>();
        let impact_column = packed_list_column(&batch, IMPACT_COL)?;
        let impact_list = impact_column.map(|col| batch.column(col).as_list::<i32>());

        let batch_metadata = match (
            batch.column_by_name(MAX_SCORE_COL),
            batch.column_by_name(LENGTH_COL),
        ) {
            (None, None) => None,
            (Some(max_scores), Some(lengths)) => {
                let max_scores = max_scores
                    .as_primitive_opt::<Float32Type>()
                    .ok_or_else(|| {
                        Error::index(format!(
                            "packed posting group column {MAX_SCORE_COL} must be Float32"
                        ))
                    })?;
                let lengths = lengths.as_primitive_opt::<UInt32Type>().ok_or_else(|| {
                    Error::index(format!(
                        "packed posting group column {LENGTH_COL} must be UInt32"
                    ))
                })?;
                if max_scores.null_count() != 0 || lengths.null_count() != 0 {
                    return Err(Error::index(
                        "packed posting group metadata columns must not contain nulls".to_string(),
                    ));
                }
                Some((max_scores.values(), lengths.values()))
            }
            _ => {
                return Err(Error::index(format!(
                    "packed posting group must contain both {MAX_SCORE_COL} and {LENGTH_COL}, or neither"
                )));
            }
        };

        let store_inline_metadata = inline_metadata || batch_metadata.is_some();
        let has_impacts = impact_list.is_some();
        if let Some(ext_lens) = external_lengths
            && ext_lens.len() < num_rows
        {
            return Err(Error::index(format!(
                "external length slice has {} entries, expected at least {num_rows}",
                ext_lens.len()
            )));
        }
        if let Some(ext_scores) = external_max_scores
            && ext_scores.len() < num_rows
        {
            return Err(Error::index(format!(
                "external max_score slice has {} entries, expected at least {num_rows}",
                ext_scores.len()
            )));
        }

        // Without length metadata we cannot verify canonical `df = 1` singletons;
        // stay on the existing packed path.
        let can_inspect_singletons =
            num_rows > 0 && (batch_metadata.is_some() || external_lengths.is_some());
        if !can_inspect_singletons {
            let group_batch = materialize_packed_batch(
                batch,
                inline_metadata,
                external_max_scores,
                external_lengths,
            )?;
            let group =
                Self::new_packed_with_block_size(group_batch, posting_tail_codec, block_size)?;
            if let Some((start_token_id, num_docs)) = validate_num_docs {
                group.validate_modern_doc_ids(start_token_id, external_lengths, num_docs)?;
            }
            return Ok(group);
        }

        let bitmap_words = num_rows.div_ceil(64);
        let mut bitmap = vec![0u64; bitmap_words];
        let mut doc_ids = Vec::<u32>::new();
        let mut freqs_u8 = Vec::<u8>::new();
        let mut wide_freqs = Vec::<(u32, u32)>::new();
        let mut norms_u8 = Vec::<u8>::new();
        let mut singleton_max_scores = Vec::<f32>::new();
        let mut fallback_indices = Vec::<u32>::new();
        let mut validator = validate_num_docs.map(|_| ModernPostingValidator::new(block_size));

        for slot in 0..num_rows {
            let (inline_score, inline_len) = match batch_metadata {
                Some((scores, lens)) => (Some(scores[slot]), Some(lens[slot])),
                None => (None, None),
            };
            let ext_score = external_max_scores.map(|s| s[slot]);
            let ext_len = external_lengths.map(|l| l[slot]);
            if let (Some(inl), Some(ext)) = (inline_len, ext_len)
                && inl != ext
            {
                let tok = validate_num_docs.map_or(slot as u32, |(start, _)| start + slot as u32);
                return Err(Error::index(format!(
                    "posting group inline length {inl} disagrees with external length {ext} for token {tok}"
                )));
            }
            let length = inline_len
                .or(ext_len)
                .expect("can_inspect_singletons guaranteed length availability");
            let max_score_opt = inline_score.or(ext_score);

            let block_start = posting_offsets[slot] as usize;
            let block_end = posting_offsets[slot + 1] as usize;
            let block_count = block_end - block_start;

            // Validate impact entry count early for every row (matches PackedPostingListGroup).
            if let Some(impacts) = impact_list {
                let impact_entries = impacts.value_length(slot) as usize;
                let expected_impact_entries =
                    block_count.saturating_add(block_count.div_ceil(IMPACT_LEVEL1_BLOCKS));
                if impact_entries != expected_impact_entries {
                    return Err(Error::index(format!(
                        "packed posting group impact slot {slot} has {impact_entries} entries, expected {expected_impact_entries} for {block_count} posting blocks"
                    )));
                }
            }

            let singleton_decoded = max_score_opt.and_then(|max_score| {
                decode_canonical_singleton_row(
                    postings,
                    posting_blocks,
                    impact_list,
                    slot,
                    length,
                    max_score,
                    posting_tail_codec,
                    block_size,
                )
            });

            if let Some((doc_id, freq, max_score, norm)) = singleton_decoded {
                if let Some((start_token_id, num_docs)) = validate_num_docs
                    && doc_id as usize >= num_docs
                {
                    let token_id = start_token_id + slot as u32;
                    return Err(Error::index(format!(
                        "modern FTS posting for token \"token id {token_id}\" contains DocId {doc_id}, outside [0, {num_docs})"
                    )));
                }
                let singleton_idx = doc_ids.len() as u32;
                bitmap[slot >> 6] |= 1u64 << (slot & 63);
                doc_ids.push(doc_id);
                if freq <= u32::from(u8::MAX) {
                    freqs_u8.push(freq as u8);
                } else {
                    freqs_u8.push(0);
                    wide_freqs.push((singleton_idx, freq));
                }
                if store_inline_metadata {
                    singleton_max_scores.push(max_score);
                }
                if let Some(norm) = norm {
                    norms_u8.push(norm);
                }
            } else {
                if let (Some((start_token_id, num_docs)), Some(validator)) =
                    (validate_num_docs, validator.as_mut())
                {
                    let token_id = start_token_id + slot as u32;
                    let expected_blocks = (length as usize).div_ceil(block_size);
                    if block_count != expected_blocks {
                        return Err(Error::index(format!(
                            "packed posting group token {token_id} has {block_count} blocks, expected {expected_blocks} for length {length}"
                        )));
                    }
                    let last_block = (block_count > 0).then(|| posting_blocks.value(block_end - 1));
                    validator.validate_compressed(
                        last_block,
                        block_count,
                        length,
                        posting_tail_codec,
                        block_size,
                        &format!("token id {token_id}"),
                        num_docs,
                    )?;
                }
                fallback_indices.push(slot as u32);
            }
        }

        // All-fallback (S == 0): return PackedPostingListGroup directly with
        // zero compact wrapper overhead (negative control invariant).
        let num_singletons = doc_ids.len();
        if num_singletons == 0 {
            let group_batch = materialize_packed_batch(
                batch,
                inline_metadata,
                external_max_scores,
                external_lengths,
            )?;
            return Self::new_packed_with_block_size(group_batch, posting_tail_codec, block_size);
        }

        let is_mixed = !fallback_indices.is_empty();
        let (data, flags) = encode_compact_singleton_buffer(
            num_slots_u32,
            &bitmap,
            &doc_ids,
            &freqs_u8,
            &wide_freqs,
            &singleton_max_scores,
            &norms_u8,
            has_impacts,
            store_inline_metadata,
            is_mixed,
        )?;
        let fallback_batch = if is_mixed {
            Some(build_exact_fallback_batch(
                &batch,
                &fallback_indices,
                store_inline_metadata,
                batch_metadata.is_some(),
                external_max_scores,
                external_lengths,
            )?)
        } else {
            None
        };
        Self::from_compact_data(
            data,
            fallback_batch,
            num_slots_u32,
            num_singletons as u32,
            wide_freqs.len() as u32,
            posting_tail_codec,
            block_size,
            flags,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn from_compact_data(
        data: bytes::Bytes,
        fallback_batch: Option<RecordBatch>,
        num_slots: u32,
        num_singletons: u32,
        num_wide_freqs: u32,
        posting_tail_codec: PostingTailCodec,
        block_size: usize,
        flags: u8,
    ) -> Result<Self> {
        validate_block_size(block_size)?;
        let block_size_u32 = u32::try_from(block_size).map_err(|_| {
            Error::index(format!("posting group block_size {block_size} exceeds u32"))
        })?;
        let fallback = match fallback_batch {
            Some(batch) => Some(Box::new(PackedPostingListGroup::try_new(
                batch,
                posting_tail_codec,
                block_size,
            )?)),
            None => None,
        };
        Ok(Self {
            storage: PostingListGroupStorage::Compact(CompactPostingListGroup {
                data,
                fallback,
                num_slots,
                num_singletons,
                num_wide_freqs,
                block_size: block_size_u32,
                posting_tail_codec,
                flags,
            }),
        })
    }

    /// Detach a single row into a standalone 1-slot group without retaining
    /// backing buffers of the larger group.
    pub(super) fn take_slot(&self, slot: usize) -> Result<Option<Self>> {
        match &self.storage {
            PostingListGroupStorage::Packed(packed) => packed.take_slot(slot).map(Some),
            PostingListGroupStorage::Compact(compact) => compact.take_slot(slot).map(Some),
            PostingListGroupStorage::Materialized(_) => Ok(None),
        }
    }

    /// Validate dense DocId bounds across every slot in a group directly on
    /// compact/packed storage, without constructing `PostingList` views or
    /// warming lazy `ImpactSkipData` / `first_docs` states.
    pub(super) fn validate_modern_doc_ids(
        &self,
        start_token_id: u32,
        lengths: Option<&[u32]>,
        num_docs: usize,
    ) -> Result<()> {
        match &self.storage {
            PostingListGroupStorage::Packed(group) => {
                let num_rows = group.batch.num_rows();
                if let Some(ext_lens) = lengths
                    && ext_lens.len() < num_rows
                {
                    return Err(Error::index(format!(
                        "packed posting group length metadata has {} entries, expected at least {num_rows}",
                        ext_lens.len()
                    )));
                }
                let mut validator = ModernPostingValidator::new(group.block_size);
                for slot in 0..num_rows {
                    let token_id = start_token_id + slot as u32;
                    let ext_len = lengths.map(|slice| slice[slot]);
                    group.validate_slot_doc_id(
                        slot,
                        token_id,
                        ext_len,
                        num_docs,
                        &mut validator,
                    )?;
                }
                Ok(())
            }
            PostingListGroupStorage::Compact(compact) => {
                let num_slots = compact.num_slots as usize;
                if let Some(ext_lens) = lengths
                    && ext_lens.len() < num_slots
                {
                    return Err(Error::index(format!(
                        "compact posting group length metadata has {} entries, expected at least {num_slots}",
                        ext_lens.len()
                    )));
                }
                let offsets = compact.offsets();
                let mut validator = compact
                    .fallback
                    .as_ref()
                    .map(|fb| ModernPostingValidator::new(fb.block_size));
                for slot in 0..num_slots {
                    let token_id = start_token_id + slot as u32;
                    let ext_len = lengths.map(|slice| slice[slot]);
                    match compact.lookup_slot(slot, &offsets) {
                        CompactSlotLookup::Singleton(singleton_idx) => {
                            if let Some(ext_len) = ext_len
                                && ext_len != 1
                            {
                                return Err(Error::index(format!(
                                    "compact posting group singleton token {token_id} disagrees with external length {ext_len}"
                                )));
                            }
                            let doc_id = compact.doc_id(singleton_idx, &offsets);
                            if doc_id as usize >= num_docs {
                                return Err(Error::index(format!(
                                    "modern FTS posting for token \"token id {token_id}\" contains DocId {doc_id}, outside [0, {num_docs})"
                                )));
                            }
                        }
                        CompactSlotLookup::Fallback(fb_slot) => {
                            let fallback = compact.fallback.as_deref().ok_or_else(|| {
                                Error::index("mixed compact posting group missing fallback storage")
                            })?;
                            let validator = validator
                                .as_mut()
                                .expect("mixed compact group initializes fallback validator");
                            fallback.validate_slot_doc_id(
                                fb_slot, token_id, ext_len, num_docs, validator,
                            )?;
                        }
                    }
                }
                Ok(())
            }
            PostingListGroupStorage::Materialized(posting_lists) => {
                for (slot, posting) in posting_lists.iter().enumerate() {
                    let token_id = start_token_id + slot as u32;
                    validate_modern_posting_doc_ids(
                        posting,
                        &format!("token id {token_id}"),
                        num_docs,
                    )?;
                }
                Ok(())
            }
        }
    }

    pub(in super::super) fn len(&self) -> usize {
        match &self.storage {
            PostingListGroupStorage::Packed(group) => group.batch.num_rows(),
            PostingListGroupStorage::Compact(group) => group.num_slots as usize,
            PostingListGroupStorage::Materialized(posting_lists) => posting_lists.len(),
        }
    }

    #[cfg(test)]
    pub(in super::super) fn is_packed(&self) -> bool {
        matches!(
            &self.storage,
            PostingListGroupStorage::Packed(_) | PostingListGroupStorage::Compact(_)
        )
    }

    #[cfg(test)]
    pub(in super::super) fn is_compact(&self) -> bool {
        matches!(&self.storage, PostingListGroupStorage::Compact(_))
    }

    pub(super) fn needs_external_metadata(&self) -> bool {
        match &self.storage {
            PostingListGroupStorage::Packed(group) => group.metadata.is_none(),
            PostingListGroupStorage::Compact(group) => !group.has_inline_metadata(),
            PostingListGroupStorage::Materialized(_) => false,
        }
    }

    /// Build a crate-private [`QueryPosting`] view for `slot`, avoiding Arrow
    /// materialization for canonical singleton slots in [`CompactPostingListGroup`].
    pub(in super::super) fn query_posting(
        &self,
        slot: usize,
        max_score: Option<f32>,
        length: Option<u32>,
    ) -> Result<Option<QueryPosting>> {
        match &self.storage {
            PostingListGroupStorage::Materialized(posting_lists) => {
                Ok(posting_lists.get(slot).cloned().map(QueryPosting::from))
            }
            PostingListGroupStorage::Packed(group) => group
                .posting_list(slot, max_score, length)
                .map(|opt| opt.map(QueryPosting::from)),
            PostingListGroupStorage::Compact(group) => group.query_posting(slot, max_score, length),
        }
    }

    /// Build an owned public [`PostingList`] view for `slot`.
    #[cfg(test)]
    pub(in super::super) fn posting_list(
        &self,
        slot: usize,
        max_score: Option<f32>,
        length: Option<u32>,
    ) -> Result<Option<PostingList>> {
        self.query_posting(slot, max_score, length)
            .map(|opt| opt.map(QueryPosting::into_posting_list))
    }
}

fn materialize_packed_batch(
    batch: RecordBatch,
    inline_metadata: bool,
    external_max_scores: Option<&[f32]>,
    external_lengths: Option<&[u32]>,
) -> Result<RecordBatch> {
    let mut group_batch = batch.shrink_to_fit()?;
    if inline_metadata && group_batch.column_by_name(MAX_SCORE_COL).is_none() {
        let num_rows = group_batch.num_rows();
        let scores = external_max_scores.ok_or_else(|| {
            Error::internal("inline metadata requested without external max_scores")
        })?;
        let lengths = external_lengths
            .ok_or_else(|| Error::internal("inline metadata requested without external lengths"))?;
        group_batch = group_batch
            .try_with_column(
                Field::new(MAX_SCORE_COL, DataType::Float32, false),
                Arc::new(Float32Array::from(scores[..num_rows].to_vec())),
            )?
            .try_with_column(
                Field::new(LENGTH_COL, DataType::UInt32, false),
                Arc::new(UInt32Array::from(lengths[..num_rows].to_vec())),
            )?;
    }
    Ok(group_batch)
}
