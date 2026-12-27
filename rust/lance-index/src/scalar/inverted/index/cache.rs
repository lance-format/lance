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
    Materialized(Vec<PostingList>),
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

impl DeepSizeOf for PostingListGroup {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        match &self.storage {
            PostingListGroupStorage::Packed(group) => group
                .batch
                .columns()
                .iter()
                .map(|column| retained_cache_bytes(column.as_ref(), context))
                .sum::<usize>()
                .saturating_add(group.first_docs_state_capacity_bytes)
                .saturating_add(group.impact_state_capacity_bytes),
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
            storage: PostingListGroupStorage::Packed(PackedPostingListGroup {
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
            }),
        })
    }

    /// Validate dense DocId bounds across every slot in a packed group directly
    /// on `POSTING_COL`, without constructing `PostingList` views or warming
    /// lazy `ImpactSkipData` / `first_docs` states.
    pub(super) fn validate_modern_doc_ids(
        &self,
        start_token_id: u32,
        lengths: Option<&[u32]>,
        num_docs: usize,
    ) -> Result<()> {
        match &self.storage {
            PostingListGroupStorage::Packed(group) => {
                let num_rows = group.batch.num_rows();
                let mut validator = ModernPostingValidator::new(group.block_size);
                for slot in 0..num_rows {
                    let token_id = start_token_id + slot as u32;
                    let length = match &group.metadata {
                        Some((_, inline_lengths)) => inline_lengths[slot],
                        None => lengths
                            .and_then(|slice| slice.get(slot).copied())
                            .ok_or_else(|| {
                                Error::index(format!(
                                    "packed posting group requires length metadata for token {token_id}"
                                ))
                            })?,
                    };
                    let block_start = group.posting_offsets[slot] as usize;
                    let block_end = group.posting_offsets[slot + 1] as usize;
                    let block_count = block_end - block_start;
                    let last_block =
                        (block_count > 0).then(|| group.posting_blocks.value(block_end - 1));
                    validator.validate_compressed(
                        last_block,
                        block_count,
                        length,
                        group.posting_tail_codec,
                        group.block_size,
                        &format!("token id {token_id}"),
                        num_docs,
                    )?;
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
            PostingListGroupStorage::Materialized(posting_lists) => posting_lists.len(),
        }
    }

    #[cfg(test)]
    pub(in super::super) fn is_packed(&self) -> bool {
        matches!(&self.storage, PostingListGroupStorage::Packed(_))
    }

    pub(super) fn needs_external_metadata(&self) -> bool {
        match &self.storage {
            PostingListGroupStorage::Packed(group) => group.metadata.is_none(),
            PostingListGroupStorage::Materialized(_) => false,
        }
    }

    /// Build an owned posting-list view for `slot`. Packed groups clone only
    /// Arrow array metadata; the compressed posting bytes remain shared with
    /// the group's `List<LargeBinary>` child buffers.
    pub(in super::super) fn posting_list(
        &self,
        slot: usize,
        max_score: Option<f32>,
        length: Option<u32>,
    ) -> Result<Option<PostingList>> {
        match &self.storage {
            PostingListGroupStorage::Materialized(posting_lists) => {
                Ok(posting_lists.get(slot).cloned())
            }
            PostingListGroupStorage::Packed(group) => {
                if slot >= group.batch.num_rows() {
                    return Ok(None);
                }
                let blocks = list_slot(&group.posting_offsets, &group.posting_blocks, slot);
                let (max_score, length) = match &group.metadata {
                    Some((max_scores, lengths)) => (max_scores[slot], lengths[slot]),
                    None => (
                        max_score.ok_or_else(|| {
                            Error::index(
                                "packed posting group requires max-score metadata".to_string(),
                            )
                        })?,
                        length.ok_or_else(|| {
                            Error::index(
                                "packed posting group requires length metadata".to_string(),
                            )
                        })?,
                    ),
                };
                let multi_idx = if blocks.len() > 1 {
                    let slot_u32 = u32::try_from(slot).map_err(|_| {
                        Error::index(format!("packed posting group slot {slot} exceeds u32"))
                    })?;
                    group
                        .multi_block_states
                        .as_ref()
                        .and_then(|states| states.slot_index(slot_u32))
                } else {
                    None
                };
                let first_docs = match (multi_idx, group.multi_block_states.as_ref()) {
                    (Some(idx), Some(states)) => FirstDocsState::packed(
                        states.first_docs.clone(),
                        idx,
                        states.first_docs_bytes,
                    ),
                    _ => FirstDocsState::inline_for_blocks(blocks.len()),
                };
                let impacts =
                    group.impact_column.map(|impact_column| {
                        let entries = || {
                            let impacts = group.batch.column(impact_column).as_list::<i32>();
                            list_slot(impacts.offsets(), impacts.values().as_binary(), slot)
                        };
                        match (multi_idx, group.multi_block_states.as_ref()) {
                            (Some(idx), Some(states)) => states.impacts.as_ref().expect(
                                "packed multi-block impact states must match impact_column",
                            )[idx]
                                .get_or_init(|| {
                                    ImpactSkipData::new(entries(), blocks.len()).expect(
                                        "packed impact entry count was validated at construction",
                                    )
                                })
                                .clone(),
                            _ if blocks.len() == 1 => {
                                if let (Some(slot_u32), Some(sb_cache)) = (
                                    u32::try_from(slot).ok().filter(|&s| s != u32::MAX),
                                    group.single_block_impact_cache.as_ref(),
                                ) {
                                    sb_cache.get_or_insert(slot_u32, entries)
                                } else {
                                    ImpactSkipData::new(entries(), 1).expect(
                                        "packed impact entry count was validated at construction",
                                    )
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
                        group.posting_tail_codec,
                        group.block_size,
                        impacts,
                        first_docs,
                    )
                    .with_cache_backing(group.cache_backing),
                )))
            }
        }
    }
}
