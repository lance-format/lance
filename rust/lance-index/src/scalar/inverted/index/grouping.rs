// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use arc_swap::ArcSwapWeak;
use lance_core::cache::{CacheCodecImpl, CacheEntryReader, CacheEntryWriter};
use std::sync::Weak;

pub(super) const DEFAULT_POSTING_GROUP_BYTES: usize = 32 * 1024;
/// Default logical source-buffer cap (4x retained budget = 128 KiB) for
/// adaptive expected-in-memory posting grouping when
/// `LANCE_FTS_POSTING_GROUP_MAX_BYTES` is unset. Bounds cold `ReadAhead`
/// reloads while letting canonical `df = 1` singletons pack tightly.
pub(super) const DEFAULT_ADAPTIVE_POSTING_GROUP_SOURCE_BYTES: usize =
    DEFAULT_POSTING_GROUP_BYTES * 4;
const UNPLANNED_GROUP_TOKENS: u32 = 128;
const GROUP_BYTES_ENV: &str = "LANCE_FTS_POSTING_GROUP_MAX_BYTES";
const GROUP_TOKENS_ENV: &str = "LANCE_FTS_POSTING_GROUP_MAX_TOKENS";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PostingGroupPolicy {
    Bytes {
        max_bytes: usize,
        adaptive_source_cap: Option<usize>,
    },
    Tokens(u32),
}

impl PostingGroupPolicy {
    pub(super) fn parse(bytes: Option<&str>, tokens: Option<&str>) -> Result<Self> {
        if bytes.is_some() && tokens.is_some() {
            return Err(Error::invalid_input(format!(
                "{GROUP_BYTES_ENV} and {GROUP_TOKENS_ENV} are mutually exclusive"
            )));
        }
        let positive = |name: &str, value: &str| {
            value
                .parse::<usize>()
                .ok()
                .filter(|value| *value > 0)
                .ok_or_else(|| {
                    Error::invalid_input(format!(
                        "{name} must be a positive integer, got {value:?}"
                    ))
                })
        };
        if let Some(tokens) = tokens {
            let count = positive(GROUP_TOKENS_ENV, tokens)?;
            let count = u32::try_from(count).map_err(|_| {
                Error::invalid_input(format!("{GROUP_TOKENS_ENV}={count} exceeds {}", u32::MAX))
            })?;
            Ok(Self::Tokens(count))
        } else if let Some(bytes) = bytes {
            Ok(Self::Bytes {
                max_bytes: positive(GROUP_BYTES_ENV, bytes)?,
                adaptive_source_cap: None,
            })
        } else {
            Ok(Self::Bytes {
                max_bytes: DEFAULT_POSTING_GROUP_BYTES,
                adaptive_source_cap: Some(DEFAULT_ADAPTIVE_POSTING_GROUP_SOURCE_BYTES),
            })
        }
    }
}

static GROUP_POLICY: LazyLock<std::result::Result<PostingGroupPolicy, String>> =
    LazyLock::new(|| {
        let read = |name| {
            std::env::var(name).map(Some).or_else(|error| match error {
                std::env::VarError::NotPresent => Ok(None),
                error => Err(format!("invalid {name}: {error}")),
            })
        };
        let bytes = read(GROUP_BYTES_ENV)?;
        let tokens = read(GROUP_TOKENS_ENV)?;
        PostingGroupPolicy::parse(bytes.as_deref(), tokens.as_deref())
            .map_err(|error| error.to_string())
    });

/// Runtime cache ranges. Byte boundaries are learned during prewarm and stored
/// in the cache, never in the source index. Without that directory, retain the
/// existing bounded read-ahead policy instead of scanning the entire index or
/// multiplying cold fuzzy-query requests into singleton reads.
#[derive(Debug, Clone)]
pub(super) enum PostingGrouping {
    None,
    SyntheticFixed {
        group_size: u32,
    },
    Bytes {
        max_bytes: usize,
        adaptive_source_cap: Option<usize>,
        shared_boundaries: Arc<ArcSwapWeak<PostingGroupBoundaries>>,
        /// Live-reader-only fallback populated ONLY inside `publish_for_cache`
        /// (immediately after `insert_with_key`) or `restore` / `ensure_restored`
        /// (immediately after promoting `get_with_key`) when the backend does not
        /// retain a strong RAM `Arc` (e.g. `LanceCache::no_cache()`,
        /// `SerializedPostingCache`, or immediate RAM rejection).
        /// NEVER populated by non-promoting `get_without_promotion_with_key` reads,
        /// and NEVER copied into idle `FtsMappingSnapshot`.
        live_fallback_boundaries: Arc<OnceLock<Arc<PostingGroupBoundaries>>>,
        boundaries_known: Arc<AtomicBool>,
    },
}

impl DeepSizeOf for PostingGrouping {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        match self {
            Self::Bytes {
                live_fallback_boundaries,
                ..
            } if context.mark_seen(Arc::as_ptr(live_fallback_boundaries) as usize) => {
                live_fallback_boundaries
                    .get()
                    .map(|value| {
                        std::mem::size_of_val(live_fallback_boundaries.as_ref())
                            + value.deep_size_of_children(context)
                    })
                    .unwrap_or(0)
            }
            _ => 0,
        }
    }
}

impl PostingGrouping {
    pub(super) async fn for_reader(
        is_legacy: bool,
        positions: PositionsLayout,
        token_count: usize,
        cache: &LanceCache,
    ) -> Result<Self> {
        if is_legacy || token_count == 0 {
            return Ok(Self::None);
        }
        u32::try_from(token_count).map_err(|_| {
            Error::index(format!(
                "posting token count {token_count} exceeds the u32 token ID range"
            ))
        })?;
        let policy = GROUP_POLICY
            .as_ref()
            .map_err(|error| Error::invalid_input(error.clone()))?;
        match *policy {
            PostingGroupPolicy::Tokens(group_size) => Ok(Self::SyntheticFixed { group_size }),
            // The old per-document position representation retains its existing
            // materialized prewarm path. Current writers use shared streams.
            PostingGroupPolicy::Bytes { .. } if positions == PositionsLayout::LegacyPerDoc => {
                Ok(Self::SyntheticFixed { group_size: 128 })
            }
            PostingGroupPolicy::Bytes {
                max_bytes,
                adaptive_source_cap,
            } => {
                let grouping = match adaptive_source_cap {
                    Some(source_cap) => Self::adaptive_byte_bounded(max_bytes, source_cap),
                    None => Self::byte_bounded(max_bytes),
                };
                grouping.restore(token_count, cache).await;
                Ok(grouping)
            }
        }
    }

    pub(super) fn byte_bounded(max_bytes: usize) -> Self {
        Self::Bytes {
            max_bytes,
            adaptive_source_cap: None,
            shared_boundaries: Arc::new(ArcSwapWeak::from(Weak::new())),
            live_fallback_boundaries: Arc::new(OnceLock::new()),
            boundaries_known: Arc::new(AtomicBool::new(false)),
        }
    }

    pub(super) fn adaptive_byte_bounded(max_bytes: usize, source_cap: usize) -> Self {
        Self::Bytes {
            max_bytes,
            adaptive_source_cap: Some(source_cap.max(max_bytes)),
            shared_boundaries: Arc::new(ArcSwapWeak::from(Weak::new())),
            live_fallback_boundaries: Arc::new(OnceLock::new()),
            boundaries_known: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Snapshot clone for idle `FtsMappingSnapshot`: shares the weak directory
    /// handle and `boundaries_known` flag while ALWAYS clearing
    /// `live_fallback_boundaries` so idle snapshots hold zero strong references.
    pub(super) fn snapshot_clone(&self) -> Self {
        match self {
            Self::None => Self::None,
            Self::SyntheticFixed { group_size } => Self::SyntheticFixed {
                group_size: *group_size,
            },
            Self::Bytes {
                max_bytes,
                adaptive_source_cap,
                shared_boundaries,
                boundaries_known,
                ..
            } => Self::Bytes {
                max_bytes: *max_bytes,
                adaptive_source_cap: *adaptive_source_cap,
                shared_boundaries: shared_boundaries.clone(),
                live_fallback_boundaries: Arc::new(OnceLock::new()),
                boundaries_known: boundaries_known.clone(),
            },
        }
    }

    pub(super) fn current_boundaries(&self) -> Option<Arc<PostingGroupBoundaries>> {
        match self {
            Self::Bytes {
                shared_boundaries,
                live_fallback_boundaries,
                ..
            } => shared_boundaries
                .load()
                .upgrade()
                .or_else(|| live_fallback_boundaries.get().cloned()),
            _ => None,
        }
    }

    pub(super) fn pinned_weak_boundaries(&self) -> Option<Arc<PostingGroupBoundaries>> {
        match self {
            Self::Bytes {
                shared_boundaries, ..
            } => shared_boundaries.load().upgrade(),
            _ => None,
        }
    }

    pub(super) fn mark_boundaries_known(&self) {
        if let Self::Bytes {
            boundaries_known, ..
        } = self
        {
            boundaries_known.store(true, Ordering::Release);
        }
    }

    pub(super) fn set_shared_boundaries(&self, value: &Arc<PostingGroupBoundaries>) {
        if let Self::Bytes {
            shared_boundaries,
            boundaries_known,
            ..
        } = self
        {
            shared_boundaries.store(Arc::downgrade(value));
            boundaries_known.store(true, Ordering::Release);
        }
    }

    pub(super) async fn peek_boundaries_resident(
        &self,
        cache: &WeakLanceCache,
        token_count: usize,
    ) -> bool {
        let Self::Bytes {
            max_bytes,
            adaptive_source_cap,
            ..
        } = self
        else {
            return true;
        };
        match adaptive_source_cap {
            Some(source_cap) => {
                cache
                    .peek_resident_with_key(&AdaptivePostingGroupBoundariesKey {
                        max_bytes: *max_bytes,
                        source_cap: *source_cap,
                        token_count,
                    })
                    .await
            }
            None => {
                cache
                    .peek_resident_with_key(&PostingGroupBoundariesKey {
                        max_bytes: *max_bytes,
                        token_count,
                    })
                    .await
            }
        }
    }

    pub(super) async fn get_boundaries_for_prewarm_check(
        &self,
        warm_cache: &WeakLanceCache,
        token_count: usize,
        non_promoting: bool,
    ) -> Option<(Arc<PostingGroupBoundaries>, bool)> {
        let Self::Bytes {
            max_bytes,
            adaptive_source_cap,
            ..
        } = self
        else {
            return None;
        };
        match adaptive_source_cap {
            Some(source_cap) => {
                let bkey = AdaptivePostingGroupBoundariesKey {
                    max_bytes: *max_bytes,
                    source_cap: *source_cap,
                    token_count,
                };
                let bounds = if warm_cache.peek_resident_with_key(&bkey).await {
                    warm_cache.get_resident_with_key(&bkey).await
                } else if non_promoting {
                    warm_cache.get_without_promotion_with_key(&bkey).await
                } else {
                    warm_cache.get_with_key(&bkey).await
                }?;
                let resident = warm_cache.peek_resident_with_key(&bkey).await;
                Some((bounds, resident))
            }
            None => {
                let bkey = PostingGroupBoundariesKey {
                    max_bytes: *max_bytes,
                    token_count,
                };
                let bounds = if warm_cache.peek_resident_with_key(&bkey).await {
                    warm_cache.get_resident_with_key(&bkey).await
                } else if non_promoting {
                    warm_cache.get_without_promotion_with_key(&bkey).await
                } else {
                    warm_cache.get_with_key(&bkey).await
                }?;
                let resident = warm_cache.peek_resident_with_key(&bkey).await;
                Some((bounds, resident))
            }
        }
    }

    pub(super) async fn insert_boundaries(
        &self,
        cache: &WeakLanceCache,
        token_count: usize,
        bounds: Arc<PostingGroupBoundaries>,
    ) {
        let Self::Bytes {
            max_bytes,
            adaptive_source_cap,
            ..
        } = self
        else {
            return;
        };
        match adaptive_source_cap {
            Some(source_cap) => {
                cache
                    .insert_with_key(
                        &AdaptivePostingGroupBoundariesKey {
                            max_bytes: *max_bytes,
                            source_cap: *source_cap,
                            token_count,
                        },
                        bounds,
                    )
                    .await;
            }
            None => {
                cache
                    .insert_with_key(
                        &PostingGroupBoundariesKey {
                            max_bytes: *max_bytes,
                            token_count,
                        },
                        bounds,
                    )
                    .await;
            }
        }
    }

    pub(super) async fn publish_for_cache(
        &self,
        value: Arc<PostingGroupBoundaries>,
        cache: &WeakLanceCache,
        token_count: usize,
    ) {
        if let Self::Bytes {
            shared_boundaries,
            live_fallback_boundaries,
            boundaries_known,
            ..
        } = self
        {
            shared_boundaries.store(Arc::downgrade(&value));
            boundaries_known.store(true, Ordering::Release);
            let retained_in_ram = Arc::strong_count(&value) >= 2
                || self.peek_boundaries_resident(cache, token_count).await;
            if !retained_in_ram {
                let _ = live_fallback_boundaries.set(value);
            }
        }
    }

    pub(super) async fn restore(&self, token_count: usize, cache: &LanceCache) {
        let Self::Bytes {
            max_bytes,
            adaptive_source_cap,
            ..
        } = self
        else {
            return;
        };
        let bounds = match adaptive_source_cap {
            Some(source_cap) => {
                cache
                    .get_with_key(&AdaptivePostingGroupBoundariesKey {
                        max_bytes: *max_bytes,
                        source_cap: *source_cap,
                        token_count,
                    })
                    .await
            }
            None => {
                cache
                    .get_with_key(&PostingGroupBoundariesKey {
                        max_bytes: *max_bytes,
                        token_count,
                    })
                    .await
            }
        };
        if let Some(bounds) = bounds
            && bounds.ends.last().copied().map(|end| end as usize) == Some(token_count)
        {
            self.publish_for_cache(bounds, &WeakLanceCache::from(cache), token_count)
                .await;
        }
    }

    /// Promote/restore byte-group boundaries on demand when a live reader
    /// previously observed planned byte boundaries (`boundaries_known == true`)
    /// whose RAM copy was evicted (e.g. after a non-promoting disk readiness check).
    pub(super) async fn ensure_restored(
        &self,
        token_count: usize,
        cache: &WeakLanceCache,
    ) -> Option<Arc<PostingGroupBoundaries>> {
        let Self::Bytes {
            max_bytes,
            adaptive_source_cap,
            boundaries_known,
            ..
        } = self
        else {
            return None;
        };
        if let Some(bounds) = self.current_boundaries() {
            return Some(bounds);
        }
        if !boundaries_known.load(Ordering::Acquire) {
            return None;
        }
        let bounds = match adaptive_source_cap {
            Some(source_cap) => {
                cache
                    .get_with_key(&AdaptivePostingGroupBoundariesKey {
                        max_bytes: *max_bytes,
                        source_cap: *source_cap,
                        token_count,
                    })
                    .await
            }
            None => {
                cache
                    .get_with_key(&PostingGroupBoundariesKey {
                        max_bytes: *max_bytes,
                        token_count,
                    })
                    .await
            }
        };
        if let Some(bounds) = bounds
            && bounds.ends.last().copied().map(|end| end as usize) == Some(token_count)
        {
            self.publish_for_cache(bounds.clone(), cache, token_count)
                .await;
            return Some(bounds);
        }
        None
    }

    pub(super) fn is_grouped(&self) -> bool {
        !matches!(self, Self::None)
    }

    pub(super) fn range_for_token(&self, token_id: u32, token_count: usize) -> Option<(u32, u32)> {
        self.range_for_token_with_bounds(token_id, token_count, None)
    }

    pub(super) fn range_for_token_with_bounds(
        &self,
        token_id: u32,
        token_count: usize,
        bounds: Option<&PostingGroupBoundaries>,
    ) -> Option<(u32, u32)> {
        if token_id as usize >= token_count {
            return None;
        }
        match self {
            Self::None => None,
            Self::SyntheticFixed { group_size } => {
                let start = (token_id / *group_size) * *group_size;
                Some((
                    start,
                    start.saturating_add(*group_size).min(token_count as u32),
                ))
            }
            Self::Bytes { .. } => {
                let loaded = if bounds.is_none() {
                    self.current_boundaries()
                } else {
                    None
                };
                let effective = bounds.or(loaded.as_deref());
                Some(match effective {
                    Some(bounds) => {
                        let slot = bounds.ends.partition_point(|end| *end <= token_id);
                        (
                            slot.checked_sub(1)
                                .map(|slot| bounds.ends[slot])
                                .unwrap_or(0),
                            bounds.ends[slot],
                        )
                    }
                    None => {
                        let start = token_id / UNPLANNED_GROUP_TOKENS * UNPLANNED_GROUP_TOKENS;
                        (
                            start,
                            start
                                .saturating_add(UNPLANNED_GROUP_TOKENS)
                                .min(token_count as u32),
                        )
                    }
                })
            }
        }
    }

    pub(super) fn aligned_chunk_end(
        &self,
        token_count: usize,
        tok_start: usize,
        desired_end: usize,
    ) -> usize {
        match self {
            Self::SyntheticFixed { group_size } => synthetic_group_aligned_chunk_end(
                *group_size as usize,
                token_count,
                tok_start,
                desired_end,
            ),
            // Byte prewarm carries the unfinished group across read chunks.
            _ => desired_end,
        }
    }

    pub(super) fn ranges_for_chunk(
        &self,
        tok_start: usize,
        tok_end: usize,
        token_count: usize,
    ) -> Vec<(u32, u32)> {
        match self {
            Self::None => Vec::new(),
            Self::SyntheticFixed { group_size } => synthetic_group_ranges_for_chunk(
                *group_size as usize,
                tok_start,
                tok_end,
                token_count,
            ),
            Self::Bytes { .. } => {
                let mut ranges = Vec::new();
                let mut start = tok_start as u32;
                while start < tok_end as u32 {
                    let Some(range) = self.range_for_token(start, token_count) else {
                        break;
                    };
                    ranges.push(range);
                    start = range.1;
                }
                ranges
            }
        }
    }
}

#[derive(Debug, DeepSizeOf)]
pub(super) struct PostingGroupBoundaries {
    pub(super) ends: Vec<u32>,
}

impl CacheCodecImpl for PostingGroupBoundaries {
    const TYPE_ID: &'static str = "lance.fts.PostingGroupBoundaries";
    const CURRENT_VERSION: u32 = 1;

    fn serialize(&self, writer: &mut CacheEntryWriter<'_>) -> Result<()> {
        let bytes: Vec<u8> = self.ends.iter().flat_map(|end| end.to_le_bytes()).collect();
        writer.write_raw(&bytes)
    }

    fn deserialize(reader: &mut CacheEntryReader<'_>) -> Result<Self> {
        if reader.version() != Self::CURRENT_VERSION {
            return Err(Error::io(format!(
                "unsupported posting group boundaries version {}",
                reader.version()
            )));
        }
        let bytes = reader.read_raw()?;
        if bytes.is_empty() || bytes.len() % 4 != 0 {
            return Err(Error::io(format!(
                "invalid posting group boundaries byte length {}",
                bytes.len()
            )));
        }
        let ends: Vec<u32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|value| u32::from_le_bytes(*value))
            .collect();
        if ends[0] == 0 || ends.windows(2).any(|pair| pair[0] >= pair[1]) {
            return Err(Error::io(
                "posting group boundaries must be strictly increasing and positive",
            ));
        }
        Ok(Self { ends })
    }
}

#[derive(Debug, Clone)]
pub(super) struct PostingGroupBoundariesKey {
    pub(super) max_bytes: usize,
    pub(super) token_count: usize,
}

impl CacheKey for PostingGroupBoundariesKey {
    type ValueType = PostingGroupBoundaries;
    fn type_name() -> &'static str {
        "PostingGroupBoundaries"
    }
    fn key(&self) -> std::borrow::Cow<'_, str> {
        format!(
            "posting-group-boundaries-{}-{}",
            self.max_bytes, self.token_count
        )
        .into()
    }
    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.scalar.inverted.posting-group-boundaries", 1)
    }
    fn write_key(&self, builder: &mut KeyBuilder) {
        builder.write_u64(self.max_bytes as u64);
        builder.write_u64(self.token_count as u64);
    }
    fn codec() -> Option<CacheCodec> {
        Some(CacheCodec::from_impl::<PostingGroupBoundaries>())
    }
}

#[derive(Debug, Clone)]
pub(super) struct AdaptivePostingGroupBoundariesKey {
    pub(super) max_bytes: usize,
    pub(super) source_cap: usize,
    pub(super) token_count: usize,
}

impl CacheKey for AdaptivePostingGroupBoundariesKey {
    type ValueType = PostingGroupBoundaries;
    fn type_name() -> &'static str {
        "PostingGroupBoundaries"
    }
    fn key(&self) -> std::borrow::Cow<'_, str> {
        format!(
            "posting-group-boundaries-adaptive-{}-{}-{}",
            self.max_bytes, self.source_cap, self.token_count
        )
        .into()
    }
    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.scalar.inverted.posting-group-boundaries-adaptive", 1)
    }
    fn write_key(&self, builder: &mut KeyBuilder) {
        builder.write_u64(self.max_bytes as u64);
        builder.write_u64(self.source_cap as u64);
        builder.write_u64(self.token_count as u64);
    }
    fn codec() -> Option<CacheCodec> {
        Some(CacheCodec::from_impl::<PostingGroupBoundaries>())
    }
}

/// Logical row-buffer weights used by the byte grouping policy. Account for
/// both list and binary offsets and the score/length scalars, even when the
/// latter are supplied by the reader. Positions have independent cache keys.
#[cfg(test)]
pub(super) fn posting_row_bytes(batch: &RecordBatch) -> Result<Vec<usize>> {
    let mut sizes = vec![8usize; batch.num_rows()];
    for name in [POSTING_COL, IMPACT_COL] {
        let Some(column) = batch.column_by_name(name) else {
            if name == POSTING_COL {
                return Err(Error::index(
                    "posting group batch is missing the posting column",
                ));
            }
            continue;
        };
        let lists = column.as_list_opt::<i32>().ok_or_else(|| {
            Error::index(format!(
                "posting group column {name} must be List<LargeBinary>"
            ))
        })?;
        let values = lists.values().as_binary_opt::<i64>().ok_or_else(|| {
            Error::index(format!(
                "posting group column {name} must contain LargeBinary values"
            ))
        })?;
        for (row, size) in sizes.iter_mut().enumerate() {
            let start = lists.value_offsets()[row] as usize;
            let end = lists.value_offsets()[row + 1] as usize;
            let payload = (values.value_offsets()[end] - values.value_offsets()[start]) as usize;
            *size = size
                .checked_add(payload)
                .and_then(|size| size.checked_add(8 * (end - start) + 4))
                .ok_or_else(|| {
                    Error::index(format!("posting row {row} buffer size overflows usize"))
                })?;
        }
    }
    Ok(sizes)
}

pub(super) type PostingGroupBatch = (u32, u32, RecordBatch);

/// Output of [`ByteGroupPlanner::push_planned_with_metadata`]: either a raw
/// Arrow slice (non-adaptive or pure-fallback), an already-encoded pure-singleton
/// [`PostingListGroup`], or mixed compact buffers paired with an exact-capacity
/// fallback `RecordBatch` whose `PackedPostingListGroup` construction and DocId
/// validation run in parallel in `build_packed_groups`.
pub(super) enum PlannedPostingGroup {
    RawBatch(u32, u32, RecordBatch),
    Prebuilt(u32, u32, Box<PostingListGroup>),
    MixedCompact {
        start: u32,
        end: u32,
        data: bytes::Bytes,
        fallback_batch: RecordBatch,
        num_slots: u32,
        num_singletons: u32,
        num_wide_freqs: u32,
        flags: u8,
    },
}

#[derive(Debug, Clone, Copy)]
struct AdaptivePlannerConfig {
    source_cap: usize,
    posting_tail_codec: PostingTailCodec,
    block_size: usize,
}

#[derive(Debug, Default, Clone, Copy)]
struct PendingGroupStats {
    singletons: usize,
    fallbacks: usize,
    singleton_reload_bytes: usize,
    fallback_bytes: usize,
    fallback_posting_blocks: usize,
    fallback_impact_entries: usize,
    fallback_posting_has_nulls: bool,
    fallback_impact_has_nulls: bool,
    source_bytes: usize,
    has_impacts: bool,
}

impl PendingGroupStats {
    fn is_empty(&self) -> bool {
        self.singletons == 0 && self.fallbacks == 0
    }

    fn total_slots(&self) -> usize {
        self.singletons + self.fallbacks
    }

    /// Exact expected retained cache bytes (including `LanceCache`'s `Arc`
    /// refcount header, excluding fallback derived lazy caches) under
    /// worst-case unloaded reload (`store_inline_metadata = true`).
    ///
    /// - Pure fallback (`singletons == 0`): exact shipped `posting_row_bytes`
    ///   sum, keeping 0%-singleton common-token cuts bit-for-bit identical.
    /// - Pure verified canonical singleton (`fallbacks == 0`): exact
    ///   `size_of::<PostingListGroup>() + CACHE_ARC_OVERHEAD_BYTES + compact_data_len`
    ///   on unloaded reload.
    /// - Mixed (`singletons > 0 && fallbacks > 0`): exact outer/Arc/fallback/Arrow
    ///   fixed overhead + bitmap/ranks + singleton reload payload + fallback
    ///   row bytes + optional child null bitmaps.
    fn expected_retained_bytes(&self) -> Result<usize> {
        if self.singletons == 0 {
            return Ok(self.fallback_bytes);
        }
        if self.fallbacks == 0 {
            return std::mem::size_of::<PostingListGroup>()
                .checked_add(super::cache::CACHE_ARC_OVERHEAD_BYTES)
                .and_then(|v| v.checked_add(self.singleton_reload_bytes))
                .ok_or_else(|| Error::index("posting group retained size overflows usize"));
        }
        let total_slots = self
            .singletons
            .checked_add(self.fallbacks)
            .ok_or_else(|| Error::index("posting group slot count overflows usize"))?;
        let bitmap_and_ranks = total_slots
            .div_ceil(64)
            .checked_mul(std::mem::size_of::<u64>() + std::mem::size_of::<u32>())
            .ok_or_else(|| Error::index("posting group bitmap size overflows usize"))?;
        let child_null_bytes = (if self.fallback_posting_has_nulls {
            self.fallback_posting_blocks.div_ceil(8)
        } else {
            0
        })
        .saturating_add(if self.fallback_impact_has_nulls {
            self.fallback_impact_entries.div_ceil(8)
        } else {
            0
        });
        super::cache::exact_mixed_fixed_overhead(self.has_impacts)
            .checked_add(bitmap_and_ranks)
            .and_then(|v| v.checked_add(self.singleton_reload_bytes))
            .and_then(|v| v.checked_add(self.fallback_bytes))
            .and_then(|v| v.checked_add(child_null_bytes))
            .ok_or_else(|| Error::index("posting group retained size overflows usize"))
    }

    fn try_add_row(&self, weight: RowPlanWeight, has_impacts: bool) -> Result<Self> {
        let mut next = *self;
        next.has_impacts |= has_impacts;
        next.source_bytes = next
            .source_bytes
            .checked_add(weight.source_bytes)
            .ok_or_else(|| Error::index("posting group source size overflows usize"))?;
        if let Some(singleton_bytes) = weight.singleton_reload_bytes {
            next.singletons = next
                .singletons
                .checked_add(1)
                .ok_or_else(|| Error::index("posting group singleton count overflows usize"))?;
            next.singleton_reload_bytes = next
                .singleton_reload_bytes
                .checked_add(singleton_bytes)
                .ok_or_else(|| Error::index("posting group singleton size overflows usize"))?;
        } else {
            next.fallbacks = next
                .fallbacks
                .checked_add(1)
                .ok_or_else(|| Error::index("posting group fallback count overflows usize"))?;
            next.fallback_bytes = next
                .fallback_bytes
                .checked_add(weight.source_bytes)
                .ok_or_else(|| Error::index("posting group fallback size overflows usize"))?;
            next.fallback_posting_blocks = next
                .fallback_posting_blocks
                .checked_add(weight.posting_blocks)
                .ok_or_else(|| Error::index("posting group block count overflows usize"))?;
            next.fallback_impact_entries = next
                .fallback_impact_entries
                .checked_add(weight.impact_entries)
                .ok_or_else(|| Error::index("posting group impact count overflows usize"))?;
            next.fallback_posting_has_nulls |= weight.posting_has_nulls;
            next.fallback_impact_has_nulls |= weight.impact_has_nulls;
        }
        Ok(next)
    }

    fn from_single_row(weight: RowPlanWeight, has_impacts: bool) -> Self {
        let mut stats = Self {
            has_impacts,
            source_bytes: weight.source_bytes,
            ..Self::default()
        };
        if let Some(singleton_bytes) = weight.singleton_reload_bytes {
            stats.singletons = 1;
            stats.singleton_reload_bytes = singleton_bytes;
        } else {
            stats.fallbacks = 1;
            stats.fallback_bytes = weight.source_bytes;
            stats.fallback_posting_blocks = weight.posting_blocks;
            stats.fallback_impact_entries = weight.impact_entries;
            stats.fallback_posting_has_nulls = weight.posting_has_nulls;
            stats.fallback_impact_has_nulls = weight.impact_has_nulls;
        }
        stats
    }
}

#[derive(Debug, Clone, Copy)]
struct RowPlanWeight {
    source_bytes: usize,
    singleton_reload_bytes: Option<usize>,
    posting_blocks: usize,
    impact_entries: usize,
    posting_has_nulls: bool,
    impact_has_nulls: bool,
}

type DecodedSingleton = (u32, u32, f32, Option<u8>);

struct AdaptiveBatchCols<'a> {
    posting_offsets: &'a [i32],
    posting_blocks: &'a LargeBinaryArray,
    posting_block_offsets: &'a [i64],
    posting_bytes: &'a [u8],
    posting_has_nulls: bool,
    impact_offsets: Option<&'a [i32]>,
    impact_values: Option<&'a LargeBinaryArray>,
    impact_value_offsets: Option<&'a [i64]>,
    impact_bytes: Option<&'a [u8]>,
    impact_has_nulls: bool,
    batch_scores: Option<&'a [f32]>,
    batch_lengths: Option<&'a [u32]>,
    scores: Option<&'a [f32]>,
    lengths: Option<&'a [u32]>,
    can_classify: bool,
}

impl<'a> AdaptiveBatchCols<'a> {
    fn extract(
        batch: &'a RecordBatch,
        external_max_scores: Option<&'a [f32]>,
        external_lengths: Option<&'a [u32]>,
    ) -> Result<Self> {
        let num_rows = batch.num_rows();
        let postings = batch
            .column_by_name(POSTING_COL)
            .ok_or_else(|| Error::index("posting group batch is missing the posting column"))?
            .as_list_opt::<i32>()
            .ok_or_else(|| {
                Error::index(format!(
                    "posting group column {POSTING_COL} must be List<LargeBinary>"
                ))
            })?;
        let posting_blocks = postings.values().as_binary_opt::<i64>().ok_or_else(|| {
            Error::index(format!(
                "posting group column {POSTING_COL} must contain LargeBinary values"
            ))
        })?;
        let impact_list = batch
            .column_by_name(IMPACT_COL)
            .map(|col| {
                col.as_list_opt::<i32>().ok_or_else(|| {
                    Error::index(format!(
                        "posting group column {IMPACT_COL} must be List<LargeBinary>"
                    ))
                })
            })
            .transpose()?;
        let impact_values = impact_list
            .map(|list| {
                list.values().as_binary_opt::<i64>().ok_or_else(|| {
                    Error::index(format!(
                        "posting group column {IMPACT_COL} must contain LargeBinary values"
                    ))
                })
            })
            .transpose()?;

        let batch_scores = batch
            .column_by_name(MAX_SCORE_COL)
            .and_then(|col| col.as_primitive_opt::<Float32Type>())
            .filter(|arr| arr.null_count() == 0)
            .map(|arr| arr.values().as_ref());
        let batch_lengths = batch
            .column_by_name(LENGTH_COL)
            .and_then(|col| col.as_primitive_opt::<UInt32Type>())
            .filter(|arr| arr.null_count() == 0)
            .map(|arr| arr.values().as_ref());
        let scores = batch_scores.or(external_max_scores);
        let lengths = batch_lengths.or(external_lengths);
        let can_classify = scores.is_some_and(|s| s.len() >= num_rows)
            && lengths.is_some_and(|l| l.len() >= num_rows);

        Ok(Self {
            posting_offsets: postings.value_offsets(),
            posting_blocks,
            posting_block_offsets: posting_blocks.value_offsets(),
            posting_bytes: posting_blocks.values().as_slice(),
            posting_has_nulls: posting_blocks.null_count() > 0,
            impact_offsets: impact_list.map(|l| l.value_offsets()),
            impact_values,
            impact_value_offsets: impact_values.map(|v| v.value_offsets()),
            impact_bytes: impact_values.map(|v| v.values().as_slice()),
            impact_has_nulls: impact_values.is_some_and(|v| v.null_count() > 0),
            batch_scores,
            batch_lengths,
            scores,
            lengths,
            can_classify,
        })
    }

    #[inline]
    fn has_impacts(&self) -> bool {
        self.impact_offsets.is_some()
    }

    #[inline]
    fn has_batch_metadata(&self) -> bool {
        self.batch_scores.is_some() && self.batch_lengths.is_some()
    }

    /// Zero-allocation streaming row inspection: computes logical source bytes
    /// and classifies canonical `df = 1` singletons in a single pass directly
    /// over hoisted Arrow byte slices (zero per-row downcasts) with a
    /// 1-instruction `length == 1` fast reject for multi-doc rows.
    #[inline]
    fn inspect_row(
        &self,
        slot: usize,
        config: AdaptivePlannerConfig,
    ) -> Result<(RowPlanWeight, Option<DecodedSingleton>)> {
        let p_start = self.posting_offsets[slot] as usize;
        let p_end = self.posting_offsets[slot + 1] as usize;
        let p_blocks = p_end - p_start;
        let p_val_start = self.posting_block_offsets[p_start] as usize;
        let p_val_end = self.posting_block_offsets[p_end] as usize;
        let p_payload = p_val_end - p_val_start;
        let mut source_bytes = 8usize
            .checked_add(p_payload)
            .and_then(|s| s.checked_add(8 * p_blocks + 4))
            .ok_or_else(|| {
                Error::index(format!("posting row {slot} buffer size overflows usize"))
            })?;
        let p_has_nulls =
            self.posting_has_nulls && (p_start..p_end).any(|idx| self.posting_blocks.is_null(idx));

        let (i_start, i_entries, i_has_nulls) =
            if let (Some(i_offs), Some(i_val_offs), Some(i_vals)) = (
                self.impact_offsets,
                self.impact_value_offsets,
                self.impact_values,
            ) {
                let i_start = i_offs[slot] as usize;
                let i_end = i_offs[slot + 1] as usize;
                let entries = i_end - i_start;
                let i_payload = (i_val_offs[i_end] - i_val_offs[i_start]) as usize;
                source_bytes = source_bytes
                    .checked_add(i_payload)
                    .and_then(|s| s.checked_add(8 * entries + 4))
                    .ok_or_else(|| {
                        Error::index(format!("posting row {slot} buffer size overflows usize"))
                    })?;
                let has_nulls =
                    self.impact_has_nulls && (i_start..i_end).any(|idx| i_vals.is_null(idx));
                (i_start, entries, has_nulls)
            } else {
                (0, 0, false)
            };

        let decoded = if self.can_classify
            && p_blocks == 1
            && !p_has_nulls
            && self.lengths.expect("checked")[slot] == 1
        {
            let max_score = self.scores.expect("checked")[slot];
            let block_bytes = &self.posting_bytes[p_val_start..p_val_end];
            if let Some((doc_id, freq)) =
                super::super::encoding::decode_canonical_singleton_posting_block(
                    block_bytes,
                    max_score,
                    config.posting_tail_codec,
                    config.block_size,
                )
            {
                if let (Some(i_val_offs), Some(i_bytes)) =
                    (self.impact_value_offsets, self.impact_bytes)
                {
                    if i_entries == 2 && !i_has_nulls {
                        let i0_start = i_val_offs[i_start] as usize;
                        let i0_end = i_val_offs[i_start + 1] as usize;
                        let i1_end = i_val_offs[i_start + 2] as usize;
                        super::super::impact::decode_canonical_singleton_impact_entry(
                            &i_bytes[i0_start..i0_end],
                            &i_bytes[i0_end..i1_end],
                            doc_id,
                            freq,
                        )
                        .map(|norm| (doc_id, freq, max_score, Some(norm)))
                    } else {
                        None
                    }
                } else {
                    Some((doc_id, freq, max_score, None))
                }
            } else {
                None
            }
        } else {
            None
        };

        let singleton_reload_bytes = decoded.map(|(_, freq, _, norm)| {
            // Always reserve worst-case unloaded reload bytes:
            // doc_id (4) + freq_u8 (1) + norm_u8 (0|1) + inline max_score (4)
            // + optional wide_freq (8 when freq > u8::MAX).
            4 + 1 + usize::from(norm.is_some()) + 4 + if freq > u32::from(u8::MAX) { 8 } else { 0 }
        });

        Ok((
            RowPlanWeight {
                source_bytes,
                singleton_reload_bytes,
                posting_blocks: p_blocks,
                impact_entries: i_entries,
                posting_has_nulls: p_has_nulls,
                impact_has_nulls: i_has_nulls,
            },
            decoded,
        ))
    }
}

/// Bounded in-progress state for at most ONE adaptive group currently being
/// assembled across chunk boundaries (`<= 32 KiB`).
#[derive(Default)]
struct PendingAdaptiveGroup {
    start_token: u32,
    num_slots: u32,
    bitmap: Vec<u64>,
    doc_ids: Vec<u32>,
    freqs_u8: Vec<u8>,
    wide_freqs: Vec<(u32, u32)>,
    norms_u8: Vec<u8>,
    singleton_max_scores: Vec<f32>,
    /// Carried fallback rows from earlier chunks (if any). For pure-fallback
    /// groups this holds the raw shrunk slice; for mixed groups this holds an
    /// exact-capacity fallback `RecordBatch` (with inline metadata if requested).
    fallback_head: Option<RecordBatch>,
    fallback_head_is_mixed_exact: bool,
    /// Only populated when a pure-fallback cross-chunk head may need inline
    /// metadata synthesized if a later chunk turns it into a mixed group.
    fallback_head_ext_scores: Vec<f32>,
    fallback_head_ext_lens: Vec<u32>,
}

impl PendingAdaptiveGroup {
    fn clear(&mut self, start_token: u32) {
        self.start_token = start_token;
        self.num_slots = 0;
        self.bitmap.clear();
        self.doc_ids.clear();
        self.freqs_u8.clear();
        self.wide_freqs.clear();
        self.norms_u8.clear();
        self.singleton_max_scores.clear();
        self.fallback_head = None;
        self.fallback_head_is_mixed_exact = false;
        self.fallback_head_ext_scores.clear();
        self.fallback_head_ext_lens.clear();
    }

    #[inline]
    fn ensure_bitmap_len(&mut self, num_slots: u32) {
        let words = (num_slots as usize).div_ceil(64);
        if self.bitmap.len() < words {
            self.bitmap.resize(words, 0);
        }
    }

    #[inline]
    fn set_bitmap_bit(&mut self, slot: u32) {
        let slot = slot as usize;
        let word = slot >> 6;
        if self.bitmap.len() <= word {
            self.bitmap.resize(word + 1, 0);
        }
        self.bitmap[word] |= 1u64 << (slot & 63);
    }

    fn push_singleton(
        &mut self,
        decoded: DecodedSingleton,
        store_inline_metadata: bool,
        had_fallbacks: bool,
    ) {
        let slot = self.num_slots;
        let (doc_id, freq, max_score, norm) = decoded;
        let singleton_idx = self.doc_ids.len() as u32;
        if had_fallbacks {
            self.set_bitmap_bit(slot);
        }
        self.doc_ids.push(doc_id);
        if freq <= u32::from(u8::MAX) {
            self.freqs_u8.push(freq as u8);
        } else {
            self.freqs_u8.push(0);
            self.wide_freqs.push((singleton_idx, freq));
        }
        if store_inline_metadata {
            self.singleton_max_scores.push(max_score);
        }
        if let Some(norm) = norm {
            self.norms_u8.push(norm);
        }
        self.num_slots += 1;
    }

    fn push_fallback(&mut self, had_singletons: bool, had_fallbacks: bool) {
        let slot = self.num_slots;
        if had_singletons && !had_fallbacks {
            // Transition pure-singleton -> mixed: backfill bitmap bits [0..slot) to 1.
            self.ensure_bitmap_len(slot + 1);
            for prev in 0..slot {
                self.set_bitmap_bit(prev);
            }
        } else if had_singletons {
            self.ensure_bitmap_len(slot + 1);
        }
        self.num_slots += 1;
    }

    #[allow(clippy::too_many_arguments)]
    fn materialize_mixed_fallback(
        &mut self,
        batch: &RecordBatch,
        chunk_fallback_indices: &[u32],
        store_inline_metadata: bool,
        has_batch_metadata: bool,
        external_max_scores: Option<&[f32]>,
        external_lengths: Option<&[u32]>,
    ) -> Result<RecordBatch> {
        let head = match self.fallback_head.take() {
            Some(head_batch) => {
                if self.fallback_head_is_mixed_exact {
                    Some(head_batch)
                } else {
                    let all_rows: Vec<u32> = (0..head_batch.num_rows() as u32).collect();
                    let head_has_meta = head_batch.column_by_name(MAX_SCORE_COL).is_some()
                        && head_batch.column_by_name(LENGTH_COL).is_some();
                    let ext_s = (!self.fallback_head_ext_scores.is_empty())
                        .then_some(self.fallback_head_ext_scores.as_slice());
                    let ext_l = (!self.fallback_head_ext_lens.is_empty())
                        .then_some(self.fallback_head_ext_lens.as_slice());
                    let exact = super::cache::build_exact_fallback_batch(
                        &head_batch,
                        &all_rows,
                        store_inline_metadata,
                        head_has_meta,
                        ext_s,
                        ext_l,
                    )?;
                    self.fallback_head_ext_scores.clear();
                    self.fallback_head_ext_lens.clear();
                    Some(exact)
                }
            }
            None => None,
        };
        let tail = if !chunk_fallback_indices.is_empty() {
            Some(super::cache::build_exact_fallback_batch(
                batch,
                chunk_fallback_indices,
                store_inline_metadata,
                has_batch_metadata,
                external_max_scores,
                external_lengths,
            )?)
        } else {
            None
        };
        match (head, tail) {
            (Some(h), Some(t)) => super::cache::concat_exact_fallback_batches(&h, &t),
            (Some(h), None) => Ok(h),
            (None, Some(t)) => Ok(t),
            (None, None) => Err(Error::internal(
                "mixed compact group missing fallback rows during prewarm",
            )),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn finish(
        &mut self,
        batch: &RecordBatch,
        local_start: usize,
        local_end: usize,
        chunk_start: u32,
        chunk_fallback_indices: &mut Vec<u32>,
        stats: PendingGroupStats,
        config: AdaptivePlannerConfig,
        store_inline_metadata: bool,
        has_batch_metadata: bool,
        external_max_scores: Option<&[f32]>,
        external_lengths: Option<&[u32]>,
    ) -> Result<PlannedPostingGroup> {
        let start = self.start_token;
        let end = chunk_start + local_end as u32;
        let num_slots = self.num_slots;
        debug_assert_eq!(end - start, num_slots);

        let result = if stats.singletons == 0 {
            let tail = batch.slice(local_start, local_end - local_start);
            let combined = match self.fallback_head.take() {
                Some(head) if tail.num_rows() == 0 => head,
                Some(head) => {
                    arrow_select::concat::concat_batches(&batch.schema(), [&head, &tail])?
                }
                None => tail,
            };
            PlannedPostingGroup::RawBatch(start, end, combined)
        } else if stats.fallbacks == 0 {
            let (data, flags) = super::cache::encode_compact_singleton_buffer(
                num_slots,
                &[],
                &self.doc_ids,
                &self.freqs_u8,
                &self.wide_freqs,
                &self.singleton_max_scores,
                &self.norms_u8,
                stats.has_impacts,
                store_inline_metadata,
                false,
            )?;
            let group = PostingListGroup::from_compact_data(
                data,
                None,
                num_slots,
                self.doc_ids.len() as u32,
                self.wide_freqs.len() as u32,
                config.posting_tail_codec,
                config.block_size,
                flags,
            )?;
            PlannedPostingGroup::Prebuilt(start, end, Box::new(group))
        } else {
            self.ensure_bitmap_len(num_slots);
            let (data, flags) = super::cache::encode_compact_singleton_buffer(
                num_slots,
                &self.bitmap,
                &self.doc_ids,
                &self.freqs_u8,
                &self.wide_freqs,
                &self.singleton_max_scores,
                &self.norms_u8,
                stats.has_impacts,
                store_inline_metadata,
                true,
            )?;
            let fallback_batch = self.materialize_mixed_fallback(
                batch,
                chunk_fallback_indices,
                store_inline_metadata,
                has_batch_metadata,
                external_max_scores,
                external_lengths,
            )?;
            PlannedPostingGroup::MixedCompact {
                start,
                end,
                data,
                fallback_batch,
                num_slots,
                num_singletons: self.doc_ids.len() as u32,
                num_wide_freqs: self.wide_freqs.len() as u32,
                flags,
            }
        };

        chunk_fallback_indices.clear();
        self.clear(end);
        Ok(result)
    }

    #[allow(clippy::too_many_arguments)]
    fn carry_across_chunk(
        &mut self,
        batch: &RecordBatch,
        local_start: usize,
        local_end: usize,
        chunk_fallback_indices: &mut Vec<u32>,
        stats: PendingGroupStats,
        store_inline_metadata: bool,
        has_batch_metadata: bool,
        external_max_scores: Option<&[f32]>,
        external_lengths: Option<&[u32]>,
    ) -> Result<()> {
        if stats.singletons == 0 {
            let tail = batch.slice(local_start, local_end - local_start);
            let combined = match self.fallback_head.take() {
                Some(head) if tail.num_rows() == 0 => head,
                Some(head) => {
                    arrow_select::concat::concat_batches(&batch.schema(), [&head, &tail])?
                }
                None => tail.shrink_to_fit()?,
            };
            self.fallback_head = Some(combined);
            self.fallback_head_is_mixed_exact = false;
            if store_inline_metadata && !has_batch_metadata {
                if let Some(ext_s) = external_max_scores {
                    self.fallback_head_ext_scores
                        .extend_from_slice(&ext_s[local_start..local_end]);
                }
                if let Some(ext_l) = external_lengths {
                    self.fallback_head_ext_lens
                        .extend_from_slice(&ext_l[local_start..local_end]);
                }
            }
        } else if stats.fallbacks > 0 {
            let exact = self.materialize_mixed_fallback(
                batch,
                chunk_fallback_indices,
                store_inline_metadata,
                has_batch_metadata,
                external_max_scores,
                external_lengths,
            )?;
            self.fallback_head = Some(exact);
            self.fallback_head_is_mixed_exact = true;
        }
        // Pure-singleton tails carry only decoded vectors with zero Arrow buffers!
        chunk_fallback_indices.clear();
        Ok(())
    }
}

/// Carries at most one incomplete group between reads, so grouping is greedy
/// over the partition rather than dependent on the prewarm read chunk size.
pub(super) struct ByteGroupPlanner {
    max_bytes: usize,
    adaptive: Option<AdaptivePlannerConfig>,
    next_token: u32,
    pending: Option<PostingGroupBatch>,
    pending_stats: PendingGroupStats,
    pending_adaptive: PendingAdaptiveGroup,
}

impl ByteGroupPlanner {
    pub(super) fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            adaptive: None,
            next_token: 0,
            pending: None,
            pending_stats: PendingGroupStats::default(),
            pending_adaptive: PendingAdaptiveGroup::default(),
        }
    }

    pub(super) fn new_adaptive(
        max_bytes: usize,
        source_cap: usize,
        posting_tail_codec: PostingTailCodec,
        block_size: usize,
    ) -> Self {
        Self {
            max_bytes,
            adaptive: Some(AdaptivePlannerConfig {
                source_cap: source_cap.max(max_bytes),
                posting_tail_codec,
                block_size,
            }),
            next_token: 0,
            pending: None,
            pending_stats: PendingGroupStats::default(),
            pending_adaptive: PendingAdaptiveGroup::default(),
        }
    }

    #[cfg(test)]
    pub(super) fn push(
        &mut self,
        batch: RecordBatch,
        last: bool,
    ) -> Result<Vec<PostingGroupBatch>> {
        self.push_with_metadata(batch, last, None, None)
    }

    #[cfg(test)]
    pub(super) fn push_with_metadata(
        &mut self,
        batch: RecordBatch,
        last: bool,
        external_max_scores: Option<&[f32]>,
        external_lengths: Option<&[u32]>,
    ) -> Result<Vec<PostingGroupBatch>> {
        let count = u32::try_from(batch.num_rows())
            .map_err(|_| Error::index("posting chunk row count exceeds u32"))?;
        let chunk_start = self.next_token;
        self.next_token = chunk_start
            .checked_add(count)
            .ok_or_else(|| Error::index("posting token count exceeds u32"))?;

        let Some(adaptive) = self.adaptive else {
            let sizes = posting_row_bytes(&batch)?;
            let mut groups = Vec::new();
            let mut local_start = 0;
            let mut bytes = self.pending_stats.source_bytes;
            for (row, size) in sizes.into_iter().enumerate() {
                if (self.pending.is_some() || row > local_start)
                    && size > self.max_bytes.saturating_sub(bytes)
                {
                    groups.push(self.finish_group(&batch, chunk_start, local_start, row)?);
                    local_start = row;
                    bytes = 0;
                }
                bytes = bytes
                    .checked_add(size)
                    .ok_or_else(|| Error::index("posting group buffer size overflows usize"))?;
            }
            if batch.num_rows() > local_start || self.pending.is_some() {
                let (start, end, tail) =
                    self.finish_group(&batch, chunk_start, local_start, batch.num_rows())?;
                if last || bytes >= self.max_bytes {
                    groups.push((start, end, tail));
                    self.pending_stats = PendingGroupStats::default();
                } else {
                    self.pending = Some((start, end, tail.shrink_to_fit()?));
                    self.pending_stats.source_bytes = bytes;
                }
            }
            return Ok(groups);
        };

        let cols = AdaptiveBatchCols::extract(&batch, external_max_scores, external_lengths)?;
        let has_impacts = cols.has_impacts();
        let num_rows = batch.num_rows();
        let mut groups = Vec::new();
        let mut local_start = 0;
        let mut stats = self.pending_stats;
        stats.has_impacts |= has_impacts;

        for row in 0..num_rows {
            let (weight, _) = cols.inspect_row(row, adaptive)?;
            let next = stats.try_add_row(weight, has_impacts)?;
            let next_retained = next.expected_retained_bytes()?;
            if (self.pending.is_some() || row > local_start)
                && (next_retained > self.max_bytes || next.source_bytes > adaptive.source_cap)
            {
                groups.push(self.finish_group(&batch, chunk_start, local_start, row)?);
                local_start = row;
                stats = PendingGroupStats::from_single_row(weight, has_impacts);
            } else {
                stats = next;
            }
        }

        if num_rows > local_start || self.pending.is_some() {
            let (start, end, tail) =
                self.finish_group(&batch, chunk_start, local_start, num_rows)?;
            let retained = stats.expected_retained_bytes()?;
            if last
                || stats.is_empty()
                || retained >= self.max_bytes
                || stats.source_bytes >= adaptive.source_cap
            {
                groups.push((start, end, tail));
                self.pending_stats = PendingGroupStats::default();
            } else {
                self.pending = Some((start, end, tail.shrink_to_fit()?));
                self.pending_stats = stats;
            }
        }
        Ok(groups)
    }

    /// Single-pass zero-chunk-allocation planner used by `prewarm_byte_groups`.
    /// Decodes canonical singletons once (never a second time in
    /// `new_compact_or_packed`), avoids chunk-wide weight vectors, and drops
    /// raw Arrow chunk buffers for pure-singleton and mixed groups immediately.
    pub(super) fn push_planned_with_metadata(
        &mut self,
        batch: RecordBatch,
        last: bool,
        external_max_scores: Option<&[f32]>,
        external_lengths: Option<&[u32]>,
        inline_metadata: bool,
        validate_num_docs: Option<usize>,
    ) -> Result<Vec<PlannedPostingGroup>> {
        let num_rows = batch.num_rows();
        let count = u32::try_from(num_rows)
            .map_err(|_| Error::index("posting chunk row count exceeds u32"))?;
        let chunk_start = self.next_token;
        self.next_token = chunk_start
            .checked_add(count)
            .ok_or_else(|| Error::index("posting token count exceeds u32"))?;

        let Some(adaptive) = self.adaptive else {
            let cols = AdaptiveBatchCols::extract(&batch, None, None)?;
            let mut groups = Vec::new();
            let mut local_start = 0;
            let mut bytes = self.pending_stats.source_bytes;
            for row in 0..num_rows {
                let p_start = cols.posting_offsets[row] as usize;
                let p_end = cols.posting_offsets[row + 1] as usize;
                let p_blocks = p_end - p_start;
                let p_payload = (cols.posting_block_offsets[p_end]
                    - cols.posting_block_offsets[p_start]) as usize;
                let mut size = 8usize
                    .checked_add(p_payload)
                    .and_then(|s| s.checked_add(8 * p_blocks + 4))
                    .ok_or_else(|| {
                        Error::index(format!("posting row {row} buffer size overflows usize"))
                    })?;
                if let (Some(i_offs), Some(i_val_offs)) =
                    (cols.impact_offsets, cols.impact_value_offsets)
                {
                    let i_start = i_offs[row] as usize;
                    let i_end = i_offs[row + 1] as usize;
                    let i_payload = (i_val_offs[i_end] - i_val_offs[i_start]) as usize;
                    size = size
                        .checked_add(i_payload)
                        .and_then(|s| s.checked_add(8 * (i_end - i_start) + 4))
                        .ok_or_else(|| {
                            Error::index(format!("posting row {row} buffer size overflows usize"))
                        })?;
                }
                if (self.pending.is_some() || row > local_start)
                    && size > self.max_bytes.saturating_sub(bytes)
                {
                    let (start, end, grp) =
                        self.finish_group(&batch, chunk_start, local_start, row)?;
                    groups.push(PlannedPostingGroup::RawBatch(start, end, grp));
                    local_start = row;
                    bytes = 0;
                }
                bytes = bytes
                    .checked_add(size)
                    .ok_or_else(|| Error::index("posting group buffer size overflows usize"))?;
            }
            if num_rows > local_start || self.pending.is_some() {
                let (start, end, tail) =
                    self.finish_group(&batch, chunk_start, local_start, num_rows)?;
                if last || bytes >= self.max_bytes {
                    groups.push(PlannedPostingGroup::RawBatch(start, end, tail));
                    self.pending_stats = PendingGroupStats::default();
                } else {
                    self.pending = Some((start, end, tail.shrink_to_fit()?));
                    self.pending_stats.source_bytes = bytes;
                }
            }
            return Ok(groups);
        };

        let cols = AdaptiveBatchCols::extract(&batch, external_max_scores, external_lengths)?;
        if let (Some(inl), Some(ext)) = (cols.batch_lengths, external_lengths)
            && inl[..num_rows] != ext[..num_rows]
        {
            let row = inl[..num_rows]
                .iter()
                .zip(&ext[..num_rows])
                .position(|(a, b)| a != b)
                .unwrap();
            let tok = chunk_start + row as u32;
            return Err(Error::index(format!(
                "posting group inline length {} disagrees with external length {} for token {tok}",
                inl[row], ext[row]
            )));
        }

        let has_impacts = cols.has_impacts();
        let has_batch_metadata = cols.has_batch_metadata();
        let store_inline_metadata = inline_metadata || has_batch_metadata;

        // Zero-overhead fast path for 0%-singleton chunks when no singletons
        // are pending: skip per-row singleton inspection, PendingGroupStats
        // copies, and fallback index tracking, executing the exact raw-slice
        // byte loop of the non-adaptive planner.
        let chunk_has_no_singletons =
            !cols.can_classify || !cols.lengths.expect("checked")[..num_rows].contains(&1);
        if self.pending_stats.singletons == 0 && chunk_has_no_singletons {
            let mut groups = Vec::new();
            let mut local_start = 0usize;
            let mut bytes = self.pending_stats.source_bytes;
            let mut has_head = self.pending_adaptive.fallback_head.is_some();
            for row in 0..num_rows {
                let p_start = cols.posting_offsets[row] as usize;
                let p_end = cols.posting_offsets[row + 1] as usize;
                let p_blocks = p_end - p_start;
                let p_payload = (cols.posting_block_offsets[p_end]
                    - cols.posting_block_offsets[p_start]) as usize;
                let mut size = 8usize
                    .checked_add(p_payload)
                    .and_then(|s| s.checked_add(8 * p_blocks + 4))
                    .ok_or_else(|| {
                        Error::index(format!("posting row {row} buffer size overflows usize"))
                    })?;
                if let (Some(i_offs), Some(i_val_offs)) =
                    (cols.impact_offsets, cols.impact_value_offsets)
                {
                    let i_start = i_offs[row] as usize;
                    let i_end = i_offs[row + 1] as usize;
                    let i_payload = (i_val_offs[i_end] - i_val_offs[i_start]) as usize;
                    size = size
                        .checked_add(i_payload)
                        .and_then(|s| s.checked_add(8 * (i_end - i_start) + 4))
                        .ok_or_else(|| {
                            Error::index(format!("posting row {row} buffer size overflows usize"))
                        })?;
                }
                if (has_head || row > local_start) && size > self.max_bytes.saturating_sub(bytes) {
                    let end = chunk_start + row as u32;
                    let tail = batch.slice(local_start, row - local_start);
                    let (start, grp) = match self.pending_adaptive.fallback_head.take() {
                        Some(head) => {
                            let start = self.pending_adaptive.start_token;
                            self.pending_adaptive.clear(end);
                            has_head = false;
                            if tail.num_rows() == 0 {
                                (start, head)
                            } else {
                                (
                                    start,
                                    arrow_select::concat::concat_batches(
                                        &batch.schema(),
                                        [&head, &tail],
                                    )?,
                                )
                            }
                        }
                        None => (chunk_start + local_start as u32, tail),
                    };
                    groups.push(PlannedPostingGroup::RawBatch(start, end, grp));
                    local_start = row;
                    bytes = 0;
                    self.pending_stats = PendingGroupStats::default();
                }
                bytes = bytes
                    .checked_add(size)
                    .ok_or_else(|| Error::index("posting group buffer size overflows usize"))?;
            }
            if num_rows > local_start || has_head {
                let end = chunk_start + count;
                if last || bytes >= self.max_bytes {
                    let tail = batch.slice(local_start, num_rows - local_start);
                    let (start, grp) = match self.pending_adaptive.fallback_head.take() {
                        Some(head) => {
                            let start = self.pending_adaptive.start_token;
                            self.pending_adaptive.clear(end);
                            if tail.num_rows() == 0 {
                                (start, head)
                            } else {
                                (
                                    start,
                                    arrow_select::concat::concat_batches(
                                        &batch.schema(),
                                        [&head, &tail],
                                    )?,
                                )
                            }
                        }
                        None => (chunk_start + local_start as u32, tail),
                    };
                    groups.push(PlannedPostingGroup::RawBatch(start, end, grp));
                    self.pending_stats = PendingGroupStats::default();
                } else {
                    if !has_head {
                        self.pending_adaptive
                            .clear(chunk_start + local_start as u32);
                        self.pending_stats = PendingGroupStats::default();
                    }
                    self.pending_stats.has_impacts |= has_impacts;
                    for row in local_start..num_rows {
                        let (weight, _) = cols.inspect_row(row, adaptive)?;
                        self.pending_stats = self.pending_stats.try_add_row(weight, has_impacts)?;
                        self.pending_adaptive.num_slots += 1;
                    }
                    let mut empty_fallback_indices = Vec::new();
                    self.pending_adaptive.carry_across_chunk(
                        &batch,
                        local_start,
                        num_rows,
                        &mut empty_fallback_indices,
                        self.pending_stats,
                        store_inline_metadata,
                        has_batch_metadata,
                        external_max_scores,
                        external_lengths,
                    )?;
                }
            }
            return Ok(groups);
        }

        let pure_singleton_overhead =
            std::mem::size_of::<PostingListGroup>() + super::cache::CACHE_ARC_OVERHEAD_BYTES;
        if self.pending_adaptive.doc_ids.capacity() == 0 {
            let init_cap = num_rows.min(2_560);
            self.pending_adaptive.doc_ids.reserve(init_cap);
            self.pending_adaptive.freqs_u8.reserve(init_cap);
            if has_impacts {
                self.pending_adaptive.norms_u8.reserve(init_cap);
            }
            if store_inline_metadata {
                self.pending_adaptive.singleton_max_scores.reserve(init_cap);
            }
        }
        let mut groups = Vec::new();
        let mut local_start = 0usize;
        let mut chunk_fallback_indices = Vec::<u32>::new();
        let mut stats = self.pending_stats;
        if stats.is_empty() {
            self.pending_adaptive.clear(chunk_start);
        }
        stats.has_impacts |= has_impacts;

        for row in 0..num_rows {
            let (weight, decoded) = cols.inspect_row(row, adaptive)?;
            if let (Some(num_docs), Some((doc_id, _, _, _))) = (validate_num_docs, decoded)
                && doc_id as usize >= num_docs
            {
                let tok = chunk_start + row as u32;
                return Err(Error::index(format!(
                    "modern FTS posting for token \"token id {tok}\" contains DocId {doc_id}, outside [0, {num_docs})"
                )));
            }
            // Fast path for pure-singleton runs: avoid copying 72-byte
            // PendingGroupStats and recomputing mixed overhead per row.
            if stats.fallbacks == 0
                && let (Some(decoded), Some(s_bytes)) = (decoded, weight.singleton_reload_bytes)
            {
                let next_source = stats.source_bytes + weight.source_bytes;
                let next_singleton_reload = stats.singleton_reload_bytes + s_bytes;
                let next_retained = pure_singleton_overhead + next_singleton_reload;
                if stats.singletons > 0
                    && (next_retained > self.max_bytes || next_source > adaptive.source_cap)
                {
                    groups.push(self.pending_adaptive.finish(
                        &batch,
                        local_start,
                        row,
                        chunk_start,
                        &mut chunk_fallback_indices,
                        stats,
                        adaptive,
                        store_inline_metadata,
                        has_batch_metadata,
                        external_max_scores,
                        external_lengths,
                    )?);
                    local_start = row;
                    stats = PendingGroupStats::from_single_row(weight, has_impacts);
                } else {
                    stats.singletons += 1;
                    stats.singleton_reload_bytes = next_singleton_reload;
                    stats.source_bytes = next_source;
                }
                self.pending_adaptive
                    .push_singleton(decoded, store_inline_metadata, false);
                continue;
            }
            let next = stats.try_add_row(weight, has_impacts)?;
            let next_retained = next.expected_retained_bytes()?;
            if stats.total_slots() > 0
                && (next_retained > self.max_bytes || next.source_bytes > adaptive.source_cap)
            {
                groups.push(self.pending_adaptive.finish(
                    &batch,
                    local_start,
                    row,
                    chunk_start,
                    &mut chunk_fallback_indices,
                    stats,
                    adaptive,
                    store_inline_metadata,
                    has_batch_metadata,
                    external_max_scores,
                    external_lengths,
                )?);
                local_start = row;
                stats = PendingGroupStats::from_single_row(weight, has_impacts);
                if let Some(decoded) = decoded {
                    self.pending_adaptive
                        .push_singleton(decoded, store_inline_metadata, false);
                } else {
                    self.pending_adaptive.push_fallback(false, false);
                    chunk_fallback_indices.push(row as u32);
                }
            } else {
                let had_singletons = stats.singletons > 0;
                let had_fallbacks = stats.fallbacks > 0;
                stats = next;
                if let Some(decoded) = decoded {
                    self.pending_adaptive.push_singleton(
                        decoded,
                        store_inline_metadata,
                        had_fallbacks,
                    );
                } else {
                    self.pending_adaptive
                        .push_fallback(had_singletons, had_fallbacks);
                    chunk_fallback_indices.push(row as u32);
                }
            }
        }

        if stats.total_slots() > 0 {
            let retained = stats.expected_retained_bytes()?;
            if last || retained >= self.max_bytes || stats.source_bytes >= adaptive.source_cap {
                groups.push(self.pending_adaptive.finish(
                    &batch,
                    local_start,
                    num_rows,
                    chunk_start,
                    &mut chunk_fallback_indices,
                    stats,
                    adaptive,
                    store_inline_metadata,
                    has_batch_metadata,
                    external_max_scores,
                    external_lengths,
                )?);
                self.pending_stats = PendingGroupStats::default();
            } else {
                self.pending_adaptive.carry_across_chunk(
                    &batch,
                    local_start,
                    num_rows,
                    &mut chunk_fallback_indices,
                    stats,
                    store_inline_metadata,
                    has_batch_metadata,
                    external_max_scores,
                    external_lengths,
                )?;
                self.pending_stats = stats;
            }
        }
        Ok(groups)
    }

    fn finish_group(
        &mut self,
        batch: &RecordBatch,
        chunk_start: u32,
        start: usize,
        end: usize,
    ) -> Result<PostingGroupBatch> {
        let tail = batch.slice(start, end - start);
        let end_token = chunk_start + end as u32;
        match self.pending.take() {
            Some((first, _, head)) if tail.num_rows() == 0 => Ok((first, end_token, head)),
            Some((first, _, head)) => {
                let combined =
                    arrow_select::concat::concat_batches(&batch.schema(), [&head, &tail])?;
                Ok((first, end_token, combined))
            }
            None => Ok((chunk_start + start as u32, end_token, tail)),
        }
    }
}
