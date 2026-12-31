// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::super::wand::validate_modern_query_posting_doc_ids;
use super::*;
use crate::metrics::{get_cached, get_or_load};
use arc_swap::ArcSwapWeak;
use std::sync::Weak;

pub(super) fn stored_posting_lengths(batch: &RecordBatch) -> Result<&UInt32Array> {
    batch
        .column_by_name(LENGTH_COL)
        .and_then(|column| column.as_primitive_opt::<UInt32Type>())
        .filter(|lengths| lengths.null_count() == 0)
        .ok_or_else(|| {
            Error::index("FTS posting length column must contain non-null UInt32 values")
        })
}

/// Read one token's metadata using the same projected-row path for search
/// and physical statistics. The latter only requests the length.
pub(super) async fn read_posting_metadata_row(
    reader: &dyn IndexReader,
    token_id: u32,
    include_max_score: bool,
) -> Result<(Option<f32>, u32)> {
    let row = token_id as usize;
    if row >= reader.num_rows() {
        return Err(Error::index(format!(
            "FTS token ID {token_id} exceeds the posting table"
        )));
    }
    let columns = [LENGTH_COL, MAX_SCORE_COL];
    let projection = if include_max_score {
        &columns[..]
    } else {
        &columns[..1]
    };
    let batch = reader.read_range(row..row + 1, Some(projection)).await?;
    if batch.num_rows() != 1 {
        return Err(Error::index(format!(
            "expected one FTS metadata row for token ID {token_id}, got {}",
            batch.num_rows()
        )));
    }
    let length = stored_posting_lengths(&batch)?.value(0);
    let max_score = if include_max_score {
        Some(
            batch
                .column_by_name(MAX_SCORE_COL)
                .and_then(|column| column.as_primitive_opt::<Float32Type>())
                .filter(|scores| scores.null_count() == 0)
                .ok_or_else(|| {
                    Error::index(
                        "FTS posting max score column must contain non-null Float32 values",
                    )
                })?
                .value(0),
        )
    } else {
        None
    };
    Ok((max_score, length))
}

#[derive(Debug, DeepSizeOf)]
pub(super) struct PostingFileMetadata {
    pub(super) schema: lance_core::datatypes::Schema,
    pub(super) num_rows: usize,
    pub(super) file_size: Option<u64>,
}

impl PostingFileMetadata {
    pub(super) fn from_reader(reader: &dyn IndexReader) -> Self {
        Self {
            schema: reader.schema().clone(),
            num_rows: reader.num_rows(),
            file_size: reader.file_size_bytes(),
        }
    }
}

/// A request's reader is opened only when decoded posting data is missing.
/// Shared metadata never retains the reader or store that supplied it.
pub(super) enum PostingReader {
    Opened {
        reader: Arc<dyn IndexReader>,
        metadata: OnceLock<Arc<PostingFileMetadata>>,
    },
    Deferred {
        metadata: Arc<PostingFileMetadata>,
        store: Arc<dyn IndexStore>,
        path: String,
        reader: OnceCell<Arc<dyn IndexReader>>,
    },
}

impl PostingReader {
    pub(super) fn deferred(
        metadata: Arc<PostingFileMetadata>,
        store: Arc<dyn IndexStore>,
        path: String,
    ) -> Self {
        Self::Deferred {
            metadata,
            store,
            path,
            reader: OnceCell::new(),
        }
    }

    pub(super) fn file_metadata(&self) -> Arc<PostingFileMetadata> {
        match self {
            Self::Opened { reader, metadata } => metadata
                .get_or_init(|| Arc::new(PostingFileMetadata::from_reader(reader.as_ref())))
                .clone(),
            Self::Deferred { metadata, .. } => metadata.clone(),
        }
    }

    fn with_store(&self, store: Arc<dyn IndexStore>, path: String) -> Self {
        Self::deferred(self.file_metadata(), store, path)
    }

    /// Share immutable open state while binding a recorder only for this read.
    ///
    /// When a deferred reader is opened for the first time, file-open metadata
    /// I/O is attributed to the triggering query's recorder while an unbound
    /// handle is cached in the `OnceCell` so future callers never leak into it.
    pub(super) async fn for_query(
        &self,
        metrics: Option<&dyn MetricsCollector>,
    ) -> Result<Arc<dyn IndexReader>> {
        let recorder = metrics
            .and_then(|metrics| metrics.io_stats())
            .map(|stats| stats.recorder());
        let reader = self.get_with_open_io_stats(recorder.clone()).await?;
        Ok(recorder
            .and_then(|stats| reader.with_io_stats(stats))
            .unwrap_or_else(|| reader.clone()))
    }

    pub(super) async fn get(&self) -> Result<&Arc<dyn IndexReader>> {
        self.get_with_open_io_stats(None).await
    }

    async fn get_with_open_io_stats(
        &self,
        open_io_stats: Option<Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>>,
    ) -> Result<&Arc<dyn IndexReader>> {
        match self {
            Self::Opened { reader, .. } => Ok(reader),
            Self::Deferred {
                metadata,
                store,
                path,
                reader,
            } => {
                reader
                    .get_or_try_init(|| async {
                        let opened = match open_io_stats {
                            Some(stats) => {
                                store.open_index_file_recording_open(path, stats).await?
                            }
                            None => store.open_index_file(path).await?,
                        };
                        if opened.num_rows() != metadata.num_rows
                            || opened.schema() != &metadata.schema
                            || opened.schema().metadata != metadata.schema.metadata
                        {
                            return Err(Error::index(format!(
                                "FTS posting file {path} changed while reopening an immutable index: expected {} rows, got {}",
                                metadata.num_rows, opened.num_rows()
                            )));
                        }
                        Ok(opened)
                    })
                    .await
            }
        }
    }

    pub(super) fn format_version(&self) -> Result<InvertedListFormatVersion> {
        let schema = match self {
            Self::Opened { reader, .. } => reader.schema(),
            Self::Deferred { metadata, .. } => &metadata.schema,
        };
        parse_format_version_from_metadata(&schema.metadata)
    }

    pub(super) fn num_rows(&self) -> usize {
        match self {
            Self::Opened { reader, .. } => reader.num_rows(),
            Self::Deferred { metadata, .. } => metadata.num_rows,
        }
    }

    pub(super) fn file_size_bytes(&self) -> Option<u64> {
        match self {
            Self::Opened { reader, .. } => reader.file_size_bytes(),
            Self::Deferred { metadata, .. } => metadata.file_size,
        }
    }
}

pub struct PostingListReader {
    pub(super) reader: PostingReader,
    /// Row count of the posting file. Kept here because every query term
    /// needs it to find its cache group, and asking `reader` costs a dynamic
    /// call into file metadata that is usually cold.
    num_rows: usize,

    /// Layout-specific metadata. V2 keeps its per-token max-score and
    /// length columns lazy so opening a partition doesn't drag O(num_tokens)
    /// bytes off cold storage when the caller only needs `df` for a few terms.
    pub(super) metadata: PostingMetadata,

    pub(super) has_position: bool,
    pub(super) has_impacts: bool,
    /// True iff the posting file schema carries a format/codec marker or modern
    /// column introduced in Lance v4.0.0+, guaranteeing stored `_max_score`
    /// includes the BM25 `K1 + 1` factor (added in v2.0.0).
    max_score_includes_k1_plus_1: bool,
    pub(super) posting_tail_codec: PostingTailCodec,
    pub(super) block_size: usize,
    pub(super) positions_layout: PositionsLayout,

    /// Runtime cache groups. Byte boundaries are cached separately from the
    /// immutable source index and shared by request-local reader handles.
    pub(super) grouping: PostingGrouping,

    /// Modern postings contain dense DocIds into the partition document table.
    /// Cache successful boundary validation per immutable token so repeated
    /// queries do not decode the final posting block again.
    /// One byte per token: a synchronizing cell here costs 56 bytes per token,
    /// which dominates memory when every partition is opened at once (segment
    /// merge). Validation is a pure check, so a racing duplicate is harmless.
    pub(super) modern_doc_id_validations: Option<Arc<[AtomicBool]>>,
    _validation_reservation: Option<Arc<dyn Send + Sync>>,
    /// Skips per-token readiness checks once the whole immutable table is validated.
    pub(super) modern_postings_validated: Arc<AtomicBool>,
    pub(super) modern_num_docs: Option<usize>,

    pub(super) partition_id: Option<u64>,
    pub(super) use_physical_cache: bool,

    pub(super) index_cache: WeakLanceCache,

    #[cfg(test)]
    pub(super) position_read_hooks: Arc<std::sync::Mutex<PositionReadTestHooks>>,
}

#[cfg(test)]
pub(super) type PositionReadTestHook =
    Arc<dyn Fn(u32) -> futures::future::BoxFuture<'static, ()> + Send + Sync>;

#[cfg(test)]
pub(super) type PositionReadTestHooks =
    (Option<PositionReadTestHook>, Option<PositionReadTestHook>);

/// Per-token metadata (max_score, length) needed by the BM25 query and stats
/// paths. The legacy and v2 formats store this metadata in different
/// places, with very different cost profiles for cold-load: the variants
/// surface that asymmetry so callers can choose a per-token or bulk access
/// pattern.
pub(super) enum PostingMetadata {
    /// Legacy v1: offsets and max_scores are encoded in the file's schema
    /// metadata, so they are already in memory by the time `try_new` returns.
    LegacyV1 {
        offsets: Vec<usize>,
        max_scores: Option<Vec<f32>>,
    },
    /// V2: per-token `max_score` and `length` live as columns in the
    /// posting file. When physical caching is enabled on a live cache, Moka
    /// owns the bulk table under [`PartitionPostingMetadataKey`] and `shared`
    /// holds a weak reference so idle snapshots retain zero strong weight.
    /// `local` serves direct loads, admitted readers, and zero-capacity caches.
    V2 {
        local: Arc<OnceCell<Arc<LoadedPostingMetadata>>>,
        shared: Arc<ArcSwapWeak<LoadedPostingMetadata>>,
    },
}

#[derive(Debug, Clone, DeepSizeOf)]
pub(in crate::scalar::inverted) struct LoadedPostingMetadata {
    pub(super) max_scores: Vec<f32>,
    pub(super) lengths: Vec<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PositionsLayout {
    None,
    LegacyPerDoc,
    SharedStream(PositionStreamCodec),
}

/// Selects whether a posting lookup may read neighboring token rows on a
/// cache miss. Exact reads still reuse an already-resident read-ahead group.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in super::super) enum PostingReadPolicy {
    ReadAhead,
    CacheAwareExact,
}

impl std::fmt::Debug for PostingListReader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut s = f.debug_struct("InvertedListReader");
        match &self.metadata {
            PostingMetadata::LegacyV1 {
                offsets,
                max_scores,
            } => {
                s.field("layout", &"legacy_v1")
                    .field("offsets", offsets)
                    .field("max_scores", max_scores);
            }
            PostingMetadata::V2 { local, shared } => {
                s.field("layout", &"v2").field(
                    "metadata_loaded",
                    &(local.initialized() || shared.load().strong_count() > 0),
                );
            }
        }
        s.finish()
    }
}

impl DeepSizeOf for PostingListReader {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        let metadata_size = match &self.metadata {
            PostingMetadata::LegacyV1 {
                offsets,
                max_scores,
            } => offsets.deep_size_of_children(context) + max_scores.deep_size_of_children(context),
            PostingMetadata::V2 { local, .. } => local
                .get()
                .map(|loaded| {
                    loaded.max_scores.deep_size_of_children(context)
                        + loaded.lengths.deep_size_of_children(context)
                })
                .unwrap_or(0),
        };
        let validation_size = self
            .modern_doc_id_validations
            .as_ref()
            .map(|validations| {
                validations
                    .len()
                    .saturating_mul(std::mem::size_of::<AtomicBool>())
            })
            .unwrap_or(0);
        metadata_size + self.grouping.deep_size_of_children(context) + validation_size
    }
}

pub(super) struct V2PostingFileDescriptor {
    pub(super) metadata: Arc<PostingFileMetadata>,
    pub(super) has_position: bool,
    pub(super) has_impacts: bool,
    pub(super) max_score_includes_k1_plus_1: bool,
    pub(super) posting_tail_codec: PostingTailCodec,
    pub(super) block_size: usize,
    pub(super) positions_layout: PositionsLayout,
}

impl PostingListReader {
    pub(in crate::scalar::inverted) fn file_size_bytes(&self) -> Option<u64> {
        self.reader.file_size_bytes()
    }

    /// Peak transient bytes allocated for `modern_doc_id_validations` while
    /// constructing a modern `PostingListReader` with `num_rows` tokens.
    pub(crate) fn validation_roster_peak_bytes(num_rows: usize) -> usize {
        num_rows
            .saturating_mul(2 * std::mem::size_of::<AtomicBool>())
            .saturating_add(2 * std::mem::size_of::<usize>())
    }

    /// Peak transient and resident bytes allocated for
    /// `modern_doc_id_validations` when constructing a `PostingListReader` for
    /// `reader`.
    pub(crate) fn validation_roster_budget_bytes(reader: &dyn IndexReader) -> (usize, usize) {
        if reader.schema().field(POSTING_COL).is_none() {
            return (0, 0);
        }
        let resident = reader
            .num_rows()
            .saturating_mul(std::mem::size_of::<AtomicBool>())
            .saturating_add(2 * std::mem::size_of::<usize>());
        let peak = Self::validation_roster_peak_bytes(reader.num_rows());
        (peak, resident)
    }

    pub(super) fn parse_v2_file_descriptor(
        reader: &dyn IndexReader,
    ) -> Result<Option<V2PostingFileDescriptor>> {
        if reader.schema().field(POSTING_COL).is_none() {
            return Ok(None);
        }
        let positions_layout = if reader.schema().field(COMPRESSED_POSITION_COL).is_some() {
            PositionsLayout::SharedStream(parse_shared_position_codec(&reader.schema().metadata)?)
        } else if reader.schema().field(POSITION_COL).is_some() {
            PositionsLayout::LegacyPerDoc
        } else {
            PositionsLayout::None
        };
        let posting_tail_codec = parse_posting_tail_codec(&reader.schema().metadata)?;
        let block_size = parse_posting_block_size(&reader.schema().metadata)?;
        let has_position = positions_layout != PositionsLayout::None;
        let has_impacts = reader.schema().field(IMPACT_COL).is_some();
        let schema_metadata = &reader.schema().metadata;
        let max_score_includes_k1_plus_1 = schema_metadata.contains_key(FTS_FORMAT_VERSION_KEY)
            || schema_metadata.contains_key(POSTING_TAIL_CODEC_KEY)
            || schema_metadata.contains_key(POSTING_BLOCK_SIZE_KEY)
            || schema_metadata.contains_key(POSITIONS_LAYOUT_KEY)
            || schema_metadata.contains_key(POSITIONS_CODEC_KEY)
            || has_impacts
            || matches!(positions_layout, PositionsLayout::SharedStream(_));
        Ok(Some(V2PostingFileDescriptor {
            metadata: Arc::new(PostingFileMetadata::from_reader(reader)),
            has_position,
            has_impacts,
            max_score_includes_k1_plus_1,
            posting_tail_codec,
            block_size,
            positions_layout,
        }))
    }

    pub(crate) async fn try_new(
        reader: Arc<dyn IndexReader>,
        index_cache: &LanceCache,
    ) -> Result<Self> {
        Self::try_new_with_budget(reader, index_cache, None).await
    }

    pub(super) async fn try_new_with_budget(
        reader: Arc<dyn IndexReader>,
        index_cache: &LanceCache,
        budget: Option<&dyn lance_io::scheduler::PayloadReadBudget>,
    ) -> Result<Self> {
        let positions_layout = if reader.schema().field(COMPRESSED_POSITION_COL).is_some() {
            PositionsLayout::SharedStream(parse_shared_position_codec(&reader.schema().metadata)?)
        } else if reader.schema().field(POSITION_COL).is_some() {
            PositionsLayout::LegacyPerDoc
        } else {
            PositionsLayout::None
        };
        let posting_tail_codec = parse_posting_tail_codec(&reader.schema().metadata)?;
        let block_size = parse_posting_block_size(&reader.schema().metadata)?;
        let has_position = positions_layout != PositionsLayout::None;
        let has_impacts = reader.schema().field(IMPACT_COL).is_some();
        let schema_metadata = &reader.schema().metadata;
        let max_score_includes_k1_plus_1 = schema_metadata.contains_key(FTS_FORMAT_VERSION_KEY)
            || schema_metadata.contains_key(POSTING_TAIL_CODEC_KEY)
            || schema_metadata.contains_key(POSTING_BLOCK_SIZE_KEY)
            || schema_metadata.contains_key(POSITIONS_LAYOUT_KEY)
            || schema_metadata.contains_key(POSITIONS_CODEC_KEY)
            || has_impacts
            || matches!(positions_layout, PositionsLayout::SharedStream(_));
        let metadata = if reader.schema().field(POSTING_COL).is_none() {
            if budget.is_some() {
                return Err(Error::backpressure(
                    "cannot size the legacy posting metadata before loading",
                ));
            }
            let (offsets, max_scores) = Self::load_metadata(reader.schema())?;
            PostingMetadata::LegacyV1 {
                offsets,
                max_scores,
            }
        } else {
            PostingMetadata::V2 {
                local: Arc::new(OnceCell::new()),
                shared: Arc::new(ArcSwapWeak::from(Weak::new())),
            }
        };

        let is_legacy_layout = matches!(&metadata, PostingMetadata::LegacyV1 { .. });
        let (grouping, index_cache, validation_reservation) = if let Some(budget) = budget {
            // Both the initial Vec and the retained Arc slice can be live
            // while the validation roster is constructed.
            let bytes = (reader.num_rows() as u64)
                .checked_mul(2 * std::mem::size_of::<AtomicBool>() as u64)
                .and_then(|bytes| bytes.checked_add(2 * std::mem::size_of::<usize>() as u64))
                .ok_or_else(|| Error::backpressure("FTS posting validation roster overflow"))?;
            let reservation = Arc::from(budget.reserve(bytes)?);
            let cache = WeakLanceCache::from(&LanceCache::no_cache());
            (PostingGrouping::None, cache, Some(reservation))
        } else {
            let grouping = PostingGrouping::for_reader(
                is_legacy_layout,
                positions_layout,
                reader.num_rows(),
                index_cache,
            )
            .await?;
            (grouping, WeakLanceCache::from(index_cache), None)
        };
        let modern_doc_id_validations = (!is_legacy_layout).then(|| {
            (0..reader.num_rows())
                .map(|_| AtomicBool::new(false))
                .collect::<Vec<_>>()
                .into()
        });

        Ok(Self {
            num_rows: reader.num_rows(),
            reader: PostingReader::Opened {
                reader,
                metadata: OnceLock::new(),
            },
            metadata,
            has_position,
            has_impacts,
            max_score_includes_k1_plus_1,
            posting_tail_codec,
            block_size,
            positions_layout,
            grouping,
            modern_doc_id_validations,
            _validation_reservation: validation_reservation,
            modern_postings_validated: Arc::new(AtomicBool::new(false)),
            modern_num_docs: None,
            partition_id: None,
            use_physical_cache: false,
            index_cache,
            #[cfg(test)]
            position_read_hooks: Arc::new(std::sync::Mutex::new((None, None))),
        })
    }

    /// Construct a deferred V2 posting reader from a cached
    /// [`PhysicalInvertedPartition`] handle, binding its weak metadata and
    /// grouping handles to the physically-scoped partition cache.
    #[allow(clippy::too_many_arguments)]
    pub(super) async fn from_physical(
        store: Arc<dyn IndexStore>,
        path: String,
        partition_id: u64,
        metadata: Arc<PostingFileMetadata>,
        has_position: bool,
        has_impacts: bool,
        max_score_includes_k1_plus_1: bool,
        posting_tail_codec: PostingTailCodec,
        block_size: usize,
        positions_layout: PositionsLayout,
        modern_doc_id_validations: Option<Arc<[AtomicBool]>>,
        modern_postings_validated: Arc<AtomicBool>,
        modern_num_docs: Option<usize>,
        grouping: Option<PostingGrouping>,
        shared_v2_metadata: Option<Arc<ArcSwapWeak<LoadedPostingMetadata>>>,
        part_cache: &LanceCache,
    ) -> Result<Self> {
        let num_rows = metadata.num_rows;
        let grouping = match grouping {
            Some(grouping) => grouping,
            None => {
                PostingGrouping::for_reader(false, positions_layout, num_rows, part_cache).await?
            }
        };
        let shared = shared_v2_metadata.unwrap_or_else(|| Arc::new(ArcSwapWeak::from(Weak::new())));
        let reader = Self::from_physical_with_grouping(
            store,
            path,
            partition_id,
            metadata,
            has_position,
            has_impacts,
            max_score_includes_k1_plus_1,
            posting_tail_codec,
            block_size,
            positions_layout,
            modern_doc_id_validations,
            modern_postings_validated,
            modern_num_docs,
            grouping,
            shared,
            WeakLanceCache::from(part_cache),
        );
        reader.prebind_v2_metadata_from_cache_async().await;
        Ok(reader)
    }

    /// Synchronous sibling of [`Self::from_physical`] used when rebinding an
    /// idle `FtsMappingSnapshot` whose [`PostingGrouping`] is already known.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn from_physical_with_grouping(
        store: Arc<dyn IndexStore>,
        path: String,
        partition_id: u64,
        metadata: Arc<PostingFileMetadata>,
        has_position: bool,
        has_impacts: bool,
        max_score_includes_k1_plus_1: bool,
        posting_tail_codec: PostingTailCodec,
        block_size: usize,
        positions_layout: PositionsLayout,
        modern_doc_id_validations: Option<Arc<[AtomicBool]>>,
        modern_postings_validated: Arc<AtomicBool>,
        modern_num_docs: Option<usize>,
        grouping: PostingGrouping,
        shared_v2_metadata: Arc<ArcSwapWeak<LoadedPostingMetadata>>,
        index_cache: WeakLanceCache,
    ) -> Self {
        let num_rows = metadata.num_rows;
        let reader = Self {
            reader: PostingReader::deferred(metadata, store, path),
            num_rows,
            metadata: PostingMetadata::V2 {
                local: Arc::new(OnceCell::new()),
                shared: shared_v2_metadata,
            },
            has_position,
            has_impacts,
            max_score_includes_k1_plus_1,
            posting_tail_codec,
            block_size,
            positions_layout,
            grouping,
            modern_doc_id_validations,
            _validation_reservation: None,
            modern_postings_validated,
            modern_num_docs,
            partition_id: Some(partition_id),
            use_physical_cache: true,
            index_cache,
            #[cfg(test)]
            position_read_hooks: Arc::new(std::sync::Mutex::new((None, None))),
        };
        reader.prebind_v2_metadata_from_cache();
        reader
    }

    /// O(1) non-I/O RAM probe to bind `shared` to an already-resident
    /// [`PartitionPostingMetadataKey`] so the first sync query on a new
    /// address mapping hits with zero source I/O.
    pub(super) fn prebind_v2_metadata_from_cache(&self) {
        if !self.use_physical_cache || self.is_empty() {
            return;
        }
        let (Some(partition_id), PostingMetadata::V2 { shared, .. }) =
            (self.partition_id, &self.metadata)
        else {
            return;
        };
        if shared.load().strong_count() > 0 {
            return;
        }
        if let Some(loaded) = self
            .index_cache
            .try_get_immediate_with_key(&PartitionPostingMetadataKey { partition_id })
        {
            shared.store(Arc::downgrade(&loaded));
        }
    }

    /// Async RAM-only probe sibling of [`Self::prebind_v2_metadata_from_cache`]
    /// so async-only backends (such as Moka, where immediate sync lookup
    /// returns `Deferred`) also prebind resident bulk V2 metadata across
    /// address mappings without promoting from disk.
    pub(super) async fn prebind_v2_metadata_from_cache_async(&self) {
        if !self.use_physical_cache || self.is_empty() {
            return;
        }
        let (Some(partition_id), PostingMetadata::V2 { shared, .. }) =
            (self.partition_id, &self.metadata)
        else {
            return;
        };
        if shared.load().strong_count() > 0 {
            return;
        }
        let key = PartitionPostingMetadataKey { partition_id };
        if let Some(loaded) = self.index_cache.try_get_immediate_with_key(&key) {
            shared.store(Arc::downgrade(&loaded));
            return;
        }
        if let Some(loaded) = self.index_cache.get_resident_with_key(&key).await {
            shared.store(Arc::downgrade(&loaded));
        }
    }

    pub(super) fn shared_v2_metadata_handle(
        &self,
    ) -> Option<Arc<ArcSwapWeak<LoadedPostingMetadata>>> {
        match &self.metadata {
            PostingMetadata::V2 { shared, .. } => Some(shared.clone()),
            PostingMetadata::LegacyV1 { .. } => None,
        }
    }

    pub(in crate::scalar::inverted) fn loaded_v2_metadata(
        &self,
    ) -> Option<Arc<LoadedPostingMetadata>> {
        match &self.metadata {
            PostingMetadata::LegacyV1 { .. } => None,
            PostingMetadata::V2 { local, shared } => {
                shared.load().upgrade().or_else(|| local.get().cloned())
            }
        }
    }

    pub(in crate::scalar::inverted) fn posting_len_with_v2_metadata(
        &self,
        token_id: u32,
        pinned_v2: Option<&LoadedPostingMetadata>,
    ) -> Option<usize> {
        let token_id = token_id as usize;
        match &self.metadata {
            PostingMetadata::LegacyV1 { offsets, .. } => {
                let offset = offsets.get(token_id).copied()?;
                let next_offset = offsets
                    .get(token_id.checked_add(1)?)
                    .copied()
                    .unwrap_or(self.reader.num_rows());
                next_offset.checked_sub(offset)
            }
            PostingMetadata::V2 { .. } => pinned_v2?
                .lengths
                .get(token_id)
                .copied()
                .map(|length| length as usize),
        }
    }

    fn uses_cached_v2_metadata(&self, cache: &WeakLanceCache) -> Option<u64> {
        if self.use_physical_cache && cache.is_enabled() {
            self.partition_id
        } else {
            None
        }
    }

    /// Reuse immutable posting state with deferred I/O through the current store.
    /// The caller must preserve the index cache namespace: these cells describe
    /// one immutable posting file, not an arbitrary reader with the same schema.
    pub(super) fn with_store(&self, store: Arc<dyn IndexStore>, path: String) -> Result<Self> {
        self.with_store_and_cache(store, path, None)
    }

    /// Like [`Self::with_store`], optionally rebinding the weak partition cache
    /// handle to a live `LanceCache` so posting reads continue hitting cached
    /// entries after an earlier session handle is dropped.
    pub(super) fn with_store_and_cache(
        &self,
        store: Arc<dyn IndexStore>,
        path: String,
        index_cache: Option<&LanceCache>,
    ) -> Result<Self> {
        let PostingMetadata::V2 { local, shared } = &self.metadata else {
            return Err(Error::not_supported(
                "rebinding legacy FTS posting readers requires a full index load",
            ));
        };
        Ok(Self {
            reader: self.reader.with_store(store, path),
            num_rows: self.num_rows,
            metadata: PostingMetadata::V2 {
                local: local.clone(),
                shared: shared.clone(),
            },
            has_position: self.has_position,
            has_impacts: self.has_impacts,
            max_score_includes_k1_plus_1: self.max_score_includes_k1_plus_1,
            posting_tail_codec: self.posting_tail_codec,
            block_size: self.block_size,
            positions_layout: self.positions_layout,
            grouping: self.grouping.clone(),
            modern_doc_id_validations: self.modern_doc_id_validations.clone(),
            _validation_reservation: self._validation_reservation.clone(),
            modern_postings_validated: self.modern_postings_validated.clone(),
            modern_num_docs: self.modern_num_docs,
            partition_id: self.partition_id,
            use_physical_cache: self.use_physical_cache,
            index_cache: index_cache
                .map(WeakLanceCache::from)
                .unwrap_or_else(|| self.index_cache.clone()),
            #[cfg(test)]
            position_read_hooks: self.position_read_hooks.clone(),
        })
    }

    #[cfg(test)]
    pub(super) fn set_position_read_hooks(
        &self,
        before: Option<PositionReadTestHook>,
        after: Option<PositionReadTestHook>,
    ) {
        *self.position_read_hooks.lock().unwrap() = (before, after);
    }

    // for legacy format
    // returns the offsets and max scores
    fn load_metadata(
        schema: &lance_core::datatypes::Schema,
    ) -> Result<(Vec<usize>, Option<Vec<f32>>)> {
        let offsets = schema
            .metadata
            .get("offsets")
            .ok_or(Error::index("offsets not found in metadata".to_owned()))?;
        let offsets = serde_json::from_str(offsets)?;

        let max_scores = schema
            .metadata
            .get("max_scores")
            .map(|max_scores| serde_json::from_str(max_scores))
            .transpose()?;
        Ok((offsets, max_scores))
    }

    // the number of posting lists
    pub fn len(&self) -> usize {
        match &self.metadata {
            PostingMetadata::LegacyV1 { offsets, .. } => offsets.len(),
            PostingMetadata::V2 { .. } => self.num_rows,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub(crate) fn has_positions(&self) -> bool {
        self.has_position
    }

    pub(crate) fn posting_tail_codec(&self) -> PostingTailCodec {
        self.posting_tail_codec
    }

    pub(crate) fn block_size(&self) -> usize {
        self.block_size
    }

    /// Whether stored `_max_score` values are guaranteed to include the BM25
    /// `K1 + 1` factor. Pre-v2.0.0 segments (such as v0.38.0) omit both the
    /// factor and modern format/codec metadata markers.
    pub(super) fn max_score_includes_k1_plus_1(&self) -> bool {
        self.max_score_includes_k1_plus_1
    }

    pub(super) fn is_legacy_layout(&self) -> bool {
        matches!(self.metadata, PostingMetadata::LegacyV1 { .. })
    }

    /// Sync access to `posting_len`. Requires v2 metadata to already be
    /// loaded via [`ensure_metadata_loaded`]; the bm25 scoring path enforces
    /// that contract before kicking off wand. The stats path uses
    /// [`Self::posting_len_for_token`] instead, which avoids the bulk load.
    pub(crate) fn posting_len(&self, token_id: u32) -> usize {
        let token_id = token_id as usize;
        match &self.metadata {
            PostingMetadata::LegacyV1 { offsets, .. } => {
                let next_offset = offsets
                    .get(token_id + 1)
                    .copied()
                    .unwrap_or(self.reader.num_rows());
                next_offset - offsets[token_id]
            }
            PostingMetadata::V2 { .. } => {
                let metadata = self
                    .loaded_v2_metadata()
                    .expect("v2 posting metadata must be bulk-loaded before sync posting_len; call ensure_metadata_loaded first");
                metadata.lengths[token_id] as usize
            }
        }
    }

    /// Return a posting-list length only when its metadata is already resident.
    ///
    /// Legacy offsets are loaded with the schema. Modern lengths remain absent
    /// until an explicit bulk metadata load, so this probe never starts I/O or
    /// relies on the scoring path's stronger [`Self::posting_len`] contract.
    pub(crate) fn loaded_posting_len(&self, token_id: u32) -> Option<usize> {
        let token_id = token_id as usize;
        match &self.metadata {
            PostingMetadata::LegacyV1 { offsets, .. } => {
                let offset = offsets.get(token_id).copied()?;
                let next_offset = offsets
                    .get(token_id.checked_add(1)?)
                    .copied()
                    .unwrap_or(self.reader.num_rows());
                next_offset.checked_sub(offset)
            }
            PostingMetadata::V2 { .. } => self
                .loaded_v2_metadata()?
                .lengths
                .get(token_id)
                .copied()
                .map(|length| length as usize),
        }
    }

    /// Whether every posting length can be read synchronously without I/O.
    #[cfg(test)]
    pub(crate) fn posting_lengths_loaded(&self) -> bool {
        match &self.metadata {
            PostingMetadata::LegacyV1 { .. } => true,
            PostingMetadata::V2 { .. } => self.is_empty() || self.loaded_v2_metadata().is_some(),
        }
    }

    /// Batched async access to posting list lengths for multiple tokens in this
    /// partition. Reads all cache-missed rows in a single `read_ranges` call.
    pub(crate) async fn posting_lens_for_tokens(
        &self,
        token_ids: &[u32],
        metrics: Option<&dyn MetricsCollector>,
    ) -> Result<Vec<usize>> {
        if token_ids.is_empty() {
            return Ok(Vec::new());
        }
        match &self.metadata {
            PostingMetadata::LegacyV1 { .. } => Ok(token_ids
                .iter()
                .map(|&token_id| self.posting_len(token_id))
                .collect()),
            PostingMetadata::V2 { .. } => {
                if let Some(metadata) = self.loaded_v2_metadata() {
                    return Ok(token_ids
                        .iter()
                        .map(|&token_id| metadata.lengths[token_id as usize] as usize)
                        .collect());
                }
                if token_ids.len() == 1 {
                    let len = self.posting_len_for_token(token_ids[0], metrics).await?;
                    return Ok(vec![len]);
                }
                let mut results = vec![0usize; token_ids.len()];
                let mut missed_positions: Vec<(usize, u32)> = Vec::new();
                for (pos, &token_id) in token_ids.iter().enumerate() {
                    if let Some(cached) = self
                        .index_cache
                        .get_with_key(&PostingMetadataKey { token_id })
                        .await
                    {
                        if let Some(metrics) = metrics {
                            metrics.record_index_cache_hit();
                        }
                        results[pos] = cached.length as usize;
                    } else {
                        if let Some(metrics) = metrics {
                            metrics.record_index_cache_miss();
                        }
                        missed_positions.push((pos, token_id));
                    }
                }
                if !missed_positions.is_empty() {
                    let reader = self.reader.for_query(metrics).await?;
                    let num_rows = reader.num_rows();
                    // Deduplicate and sort missed token IDs for a single ordered read_ranges.
                    let mut unique_missed: Vec<u32> =
                        missed_positions.iter().map(|&(_, id)| id).collect();
                    unique_missed.sort_unstable();
                    unique_missed.dedup();
                    let mut ranges = Vec::with_capacity(unique_missed.len());
                    for &token_id in &unique_missed {
                        let row = token_id as usize;
                        if row >= num_rows {
                            return Err(Error::index(format!(
                                "FTS token ID {token_id} exceeds the posting table"
                            )));
                        }
                        ranges.push(row..row + 1);
                    }
                    let columns = [LENGTH_COL, MAX_SCORE_COL];
                    let batch = reader.read_ranges(&ranges, Some(&columns)).await?;
                    if batch.num_rows() != unique_missed.len() {
                        return Err(Error::index(format!(
                            "expected {} FTS metadata rows, got {}",
                            unique_missed.len(),
                            batch.num_rows()
                        )));
                    }
                    let lengths = stored_posting_lengths(&batch)?;
                    let max_scores = batch
                        .column_by_name(MAX_SCORE_COL)
                        .and_then(|column| column.as_primitive_opt::<Float32Type>())
                        .filter(|scores| scores.null_count() == 0)
                        .ok_or_else(|| {
                            Error::index(
                                "FTS posting max score column must contain non-null Float32 values",
                            )
                        })?;
                    let mut loaded_lengths = Vec::with_capacity(unique_missed.len());
                    for (idx, &token_id) in unique_missed.iter().enumerate() {
                        let length = lengths.value(idx);
                        let max_score = max_scores.value(idx);
                        loaded_lengths.push((token_id, length));
                        self.index_cache
                            .insert_with_key(
                                &PostingMetadataKey { token_id },
                                Arc::new(PostingMetadataValue { max_score, length }),
                            )
                            .await;
                    }
                    for (pos, token_id) in missed_positions {
                        let idx = loaded_lengths
                            .binary_search_by_key(&token_id, |&(id, _)| id)
                            .expect("missed token must be in unique_missed");
                        results[pos] = loaded_lengths[idx].1 as usize;
                    }
                }
                Ok(results)
            }
        }
    }

    /// Async access to a single token's posting list length. For v2
    /// indexes this reads one row of posting metadata if the bulk metadata has
    /// not been loaded yet, and never triggers the bulk load itself. The stats
    /// path uses this so a single-term `df` lookup costs O(1) bytes rather
    /// than O(num_unique_tokens).
    pub(crate) async fn posting_len_for_token(
        &self,
        token_id: u32,
        metrics: Option<&dyn MetricsCollector>,
    ) -> Result<usize> {
        match &self.metadata {
            PostingMetadata::LegacyV1 { .. } => Ok(self.posting_len(token_id)),
            PostingMetadata::V2 { .. } => {
                if let Some(metadata) = self.loaded_v2_metadata() {
                    return Ok(metadata.lengths[token_id as usize] as usize);
                }
                let (_, length) = self.posting_metadata_for_token(token_id, metrics).await?;
                length
                    .map(|len| len as usize)
                    .ok_or_else(|| Error::index("posting length metadata missing".to_string()))
            }
        }
    }

    /// Async access to a single token's `(max_score, length)` pair. Mirrors
    /// [`Self::posting_len_for_token`] but covers both columns the scoring
    /// path needs, in one read. For v2 indexes that have not been
    /// bulk-loaded this issues one `read_range(token..token+1, [MAX_SCORE,
    /// LENGTH])`; for legacy v1 the values come from in-memory schema
    /// metadata.
    pub(crate) async fn posting_metadata_for_token(
        &self,
        token_id: u32,
        metrics: Option<&dyn MetricsCollector>,
    ) -> Result<(Option<f32>, Option<u32>)> {
        match &self.metadata {
            PostingMetadata::LegacyV1 { max_scores, .. } => {
                Ok((max_scores.as_ref().map(|m| m[token_id as usize]), None))
            }
            PostingMetadata::V2 { .. } => {
                if let Some(loaded) = self.loaded_v2_metadata() {
                    return Ok((
                        Some(loaded.max_scores[token_id as usize]),
                        Some(loaded.lengths[token_id as usize]),
                    ));
                }
                let result = self
                    .index_cache
                    .get_or_insert_with_key_hit(PostingMetadataKey { token_id }, || async move {
                        let reader = self.reader.for_query(metrics).await?;
                        let (max_score, length) =
                            read_posting_metadata_row(reader.as_ref(), token_id, true).await?;
                        let max_score = max_score
                            .ok_or_else(|| Error::index("FTS posting max score missing"))?;
                        Ok(PostingMetadataValue { max_score, length })
                    })
                    .await;
                if let Some(metrics) = metrics {
                    match &result {
                        Ok((_, true)) => metrics.record_index_cache_hit(),
                        _ => metrics.record_index_cache_miss(),
                    }
                }
                let metadata = result.map(|(value, _)| value)?;
                Ok((Some(metadata.max_score), Some(metadata.length)))
            }
        }
    }

    /// Zero-I/O lookup of cached `(max_score, length)` metadata for a token.
    /// Returns `None` when not resident in memory or for legacy v1 layouts.
    pub(crate) async fn cached_posting_metadata(&self, token_id: u32) -> Option<(f32, u32)> {
        match &self.metadata {
            PostingMetadata::LegacyV1 { .. } => None,
            PostingMetadata::V2 { .. } => {
                if let Some(loaded) = self.loaded_v2_metadata() {
                    let idx = token_id as usize;
                    return Some((*loaded.max_scores.get(idx)?, *loaded.lengths.get(idx)?));
                }
                self.index_cache
                    .get_resident_with_key(&PostingMetadataKey { token_id })
                    .await
                    .map(|value| (value.max_score, value.length))
            }
        }
    }

    async fn read_v2_bulk_metadata(&self) -> Result<LoadedPostingMetadata> {
        let batch = self
            .reader
            .get()
            .await?
            .read_range(
                0..self.reader.num_rows(),
                Some(&[MAX_SCORE_COL, LENGTH_COL]),
            )
            .await?;
        let mut max_scores = batch[MAX_SCORE_COL]
            .as_primitive::<Float32Type>()
            .values()
            .to_vec();
        let mut lengths = stored_posting_lengths(&batch)?.values().to_vec();
        max_scores.shrink_to_fit();
        lengths.shrink_to_fit();
        Ok(LoadedPostingMetadata {
            max_scores,
            lengths,
        })
    }

    /// Force the v2 bulk metadata (`max_scores`, `lengths`) into memory and
    /// return an operation-scoped pinned `Arc` so concurrent cache eviction
    /// cannot drop it mid-operation. Returns `Ok(None)` for legacy v1 layouts.
    pub(super) async fn ensure_v2_metadata_pinned(
        &self,
    ) -> Result<Option<Arc<LoadedPostingMetadata>>> {
        let PostingMetadata::V2 { local, shared } = &self.metadata else {
            return Ok(None);
        };
        if let Some(partition_id) = self.uses_cached_v2_metadata(&self.index_cache) {
            if let Some(loaded) = shared.load().upgrade() {
                return Ok(Some(loaded));
            }
            let key = PartitionPostingMetadataKey { partition_id };
            if let Some(local_loaded) = local.get() {
                // Promote a local OnceCell value loaded while cache capacity was 0
                // into the now-enabled cache with zero duplicate I/O.
                let cached = match self.index_cache.get_resident_with_key(&key).await {
                    Some(existing) => existing,
                    None => {
                        self.index_cache
                            .insert_with_key(&key, local_loaded.clone())
                            .await;
                        local_loaded.clone()
                    }
                };
                shared.store(Arc::downgrade(&cached));
                return Ok(Some(cached));
            }
            let loaded = self
                .index_cache
                .get_or_insert_with_key(key, || self.read_v2_bulk_metadata())
                .await?;
            shared.store(Arc::downgrade(&loaded));
            return Ok(Some(loaded));
        }
        if let Some(loaded) = self.loaded_v2_metadata() {
            return Ok(Some(loaded));
        }
        let loaded = local
            .get_or_try_init(|| async {
                Ok::<_, Error>(Arc::new(self.read_v2_bulk_metadata().await?))
            })
            .await?;
        Ok(Some(loaded.clone()))
    }

    /// Pin-proof warm prewarm verification/recovery for V2 bulk metadata:
    /// verifies actual presence in `warm_cache`, re-inserting an already-pinned
    /// `Arc` with zero source I/O if evicted while a query held it, or loading
    /// via single-flight into `warm_cache` otherwise.
    pub(super) async fn ensure_v2_metadata_cached_and_pinned(
        &self,
        warm_cache: &WeakLanceCache,
    ) -> Result<Option<Arc<LoadedPostingMetadata>>> {
        let PostingMetadata::V2 { local, shared } = &self.metadata else {
            return Ok(None);
        };
        if let Some(partition_id) = self.uses_cached_v2_metadata(warm_cache) {
            let key = PartitionPostingMetadataKey { partition_id };
            if let Some(actual) = fetch_active_warm_ram_entry(&self.index_cache, &key).await {
                shared.store(Arc::downgrade(&actual));
                return Ok(Some(actual));
            }
            if let Some(pinned) = self.loaded_v2_metadata() {
                warm_cache.insert_with_key(&key, pinned.clone()).await;
                shared.store(Arc::downgrade(&pinned));
                return Ok(Some(pinned));
            }
            let loaded = warm_cache
                .get_or_insert_with_key(key, || self.read_v2_bulk_metadata())
                .await?;
            shared.store(Arc::downgrade(&loaded));
            return Ok(Some(loaded));
        }
        let loaded = local
            .get_or_try_init(|| async {
                Ok::<_, Error>(Arc::new(self.read_v2_bulk_metadata().await?))
            })
            .await?;
        Ok(Some(loaded.clone()))
    }

    /// Force the v2 bulk metadata (`max_scores`, `lengths`) into
    /// memory. Cheap to call repeatedly; no-op for legacy v1 indexes whose
    /// metadata is already populated from schema metadata at `try_new` time.
    #[cfg(test)]
    pub(crate) async fn ensure_metadata_loaded(&self) -> Result<()> {
        let _ = self.ensure_v2_metadata_pinned().await?;
        Ok(())
    }

    async fn posting_batch(
        &self,
        token_id: u32,
        with_position: bool,
        metrics: &dyn MetricsCollector,
    ) -> Result<RecordBatch> {
        if self.is_legacy_layout() {
            self.posting_batch_legacy(token_id, with_position).await
        } else {
            let token_id = token_id as usize;
            let columns = self.posting_columns(with_position);
            let batch = self
                .reader
                .for_query(Some(metrics))
                .await?
                .read_range(token_id..token_id + 1, Some(&columns))
                .await?;
            Ok(batch)
        }
    }

    async fn posting_batch_legacy(
        &self,
        token_id: u32,
        with_position: bool,
    ) -> Result<RecordBatch> {
        let mut columns = vec![ROW_ID, FREQUENCY_COL];
        if with_position {
            columns.push(POSITION_COL);
        }

        let length = self.posting_len(token_id);
        let PostingMetadata::LegacyV1 { offsets, .. } = &self.metadata else {
            unreachable!("posting_batch_legacy is only reachable on legacy v1 layout");
        };
        let token_id = token_id as usize;
        let offset = offsets[token_id];
        let batch = self
            .reader
            .get()
            .await?
            .read_range(offset..offset + length, Some(&columns))
            .await?;
        Ok(batch)
    }

    pub(crate) async fn posting_list(
        &self,
        token_id: u32,
        is_phrase_query: bool,
        metrics: &dyn MetricsCollector,
    ) -> Result<PostingList> {
        self.posting_list_with_policy(
            token_id,
            is_phrase_query,
            metrics,
            PostingReadPolicy::ReadAhead,
        )
        .await
    }

    pub(in super::super) async fn posting_list_with_policy(
        &self,
        token_id: u32,
        is_phrase_query: bool,
        metrics: &dyn MetricsCollector,
        read_policy: PostingReadPolicy,
    ) -> Result<PostingList> {
        self.query_posting_with_policy(token_id, is_phrase_query, metrics, read_policy)
            .await
            .map(QueryPosting::into_posting_list)
    }

    pub(in super::super) async fn query_posting(
        &self,
        token_id: u32,
        is_phrase_query: bool,
        metrics: &dyn MetricsCollector,
    ) -> Result<QueryPosting> {
        self.query_posting_with_policy(
            token_id,
            is_phrase_query,
            metrics,
            PostingReadPolicy::ReadAhead,
        )
        .await
    }

    #[instrument(name = "posting_list", level = "debug", skip(self, metrics))]
    pub(in super::super) async fn query_posting_with_policy(
        &self,
        token_id: u32,
        is_phrase_query: bool,
        metrics: &dyn MetricsCollector,
        read_policy: PostingReadPolicy,
    ) -> Result<QueryPosting> {
        let pinned_bounds = self.ensure_grouping_boundaries_restored().await;
        let mut posting = match self
            .group_range_for_token_with_bounds(token_id, pinned_bounds.as_deref())
        {
            // Grouped path (issue #7040): one cache entry covers rows
            // [start, end), so neighbouring rare terms share a single read.
            Some((start, end)) => {
                let exact_end = token_id.checked_add(1).ok_or_else(|| {
                    Error::index(format!(
                        "posting token id {token_id} cannot form an exclusive singleton range"
                    ))
                })?;
                if read_policy == PostingReadPolicy::CacheAwareExact
                    && (start != token_id || end != exact_end)
                    && let Some(posting) = self
                        .cached_exact_query_posting(token_id, exact_end, start, end, metrics)
                        .await?
                {
                    metrics.record_index_cache_hit();
                    posting
                } else {
                    let (selected_start, selected_end) = match read_policy {
                        PostingReadPolicy::ReadAhead => (start, end),
                        PostingReadPolicy::CacheAwareExact => (token_id, exact_end),
                    };
                    self.load_cached_posting_group(token_id, selected_start, selected_end, metrics)
                        .await?
                }
            }
            // Fallback for layouts that cannot use row-based groups: one cache
            // entry per token.
            None => {
                let result = get_or_load(
                    &self.index_cache,
                    posting_list_cache_key(token_id, self.has_impacts),
                    metrics,
                    // Legacy layouts read through a reader that cannot estimate.
                    || async {
                        if self.is_legacy_layout() {
                            return Ok(0);
                        }
                        let token = token_id as usize;
                        self.reader
                            .get()
                            .await?
                            .estimate_read(&[token..token + 1], Some(&self.posting_columns(false)))
                            .await
                    },
                        || async move {
                            metrics.record_part_load();
                            info!(target: TRACE_IO_EVENTS, r#type=IO_TYPE_LOAD_SCALAR_PART, index_type="inverted", part_id=token_id);
                            // Fetch the posting batch and this token's (max_score,
                            // length) in parallel; for cold v2 partitions this is one
                            // single-row metadata read plus one posting-row read,
                            // instead of pulling the full per-token metadata table.
                            let (batch, (max_score, length)) = futures::try_join!(
                                self.posting_batch(token_id, false, metrics),
                                self.posting_metadata_for_token(token_id, Some(metrics)),
                            )?;
                            self.posting_list_from_batch(&batch, max_score, length)
                        },
                )
                .await;
                match &result {
                    Ok((_, true)) => metrics.record_index_cache_hit(),
                    _ => metrics.record_index_cache_miss(),
                }
                let (posting, charge) = result?.0.into_parts();
                let mut posting = QueryPosting::from(posting.as_ref().clone());
                posting.hold_read(charge);
                posting
            }
        };

        if !self.modern_posting_is_validated(token_id)? {
            self.ensure_modern_query_posting_validated(token_id, &posting)
                .await?;
        }

        if is_phrase_query && !posting.has_position() {
            // hit the cache and when the cache was populated, the positions column was not loaded
            let (positions, charge) = self.read_positions(token_id, metrics).await?.into_parts();
            posting.set_cached_positions(&positions);
            posting.hold_read(charge);
        }

        Ok(posting)
    }

    async fn cached_exact_query_posting(
        &self,
        token_id: u32,
        exact_end: u32,
        start: u32,
        end: u32,
        metrics: &dyn MetricsCollector,
    ) -> Result<Option<QueryPosting>> {
        let group_key = posting_list_group_cache_key(start, end, self.has_impacts);
        if let Some(group) = self.index_cache.get_resident_with_key(&group_key).await {
            return self
                .query_posting_from_group(token_id, start, end, group.as_ref(), metrics)
                .await
                .map(Some);
        }

        let exact_key = posting_list_group_cache_key(token_id, exact_end, self.has_impacts);
        if let Some(group) = get_cached(&self.index_cache, &exact_key, metrics).await {
            return self
                .query_posting_from_group(token_id, token_id, exact_end, group.as_ref(), metrics)
                .await
                .map(Some);
        }

        let Some(group) = get_cached(&self.index_cache, &group_key, metrics).await else {
            return Ok(None);
        };
        // A persistent group can avoid a remote source read. Retain a compact
        // singleton after paying for that read, so later exact requests do not
        // repeatedly decode the larger group once it leaves RAM. Detaching the
        // row copies only its payload; a slice would pin unrelated posting bytes.
        if let Some(singleton) = group.take_slot((token_id - start) as usize)? {
            let singleton = Arc::new(singleton);
            // Persistent-cache insertion can wait for spill backpressure. Do
            // not pin the superseded group while waiting to publish its copy.
            drop(group);
            self.index_cache
                .insert_with_key(&exact_key, singleton.clone())
                .await;
            self.query_posting_from_group(
                token_id,
                token_id,
                exact_end,
                singleton.as_ref(),
                metrics,
            )
            .await
            .map(Some)
        } else {
            self.query_posting_from_group(token_id, start, end, group.as_ref(), metrics)
                .await
                .map(Some)
        }
    }

    async fn load_cached_posting_group(
        &self,
        token_id: u32,
        start: u32,
        end: u32,
        metrics: &dyn MetricsCollector,
    ) -> Result<QueryPosting> {
        // Pin one strong metadata Arc across `estimate_read`, `read_range`, and
        // group packing so weak metadata eviction between estimate and load
        // cannot change the projected columns or underestimate read bytes.
        let pinned_v2_meta = self.loaded_v2_metadata().filter(|meta| {
            (end as usize) <= meta.lengths.len() && (end as usize) <= meta.max_scores.len()
        });
        let has_pinned_v2_meta = pinned_v2_meta.is_some();
        let result = get_or_load(
            &self.index_cache,
            posting_list_group_cache_key(start, end, self.has_impacts),
            metrics,
            || async {
                self.reader
                    .get()
                    .await?
                    .estimate_read(
                        &[start as usize..end as usize],
                        Some(
                            &self
                                .posting_group_columns(start, end, has_pinned_v2_meta)
                                .await,
                        ),
                    )
                    .await
            },
            || async move {
                metrics.record_part_load();
                info!(target: TRACE_IO_EVENTS, r#type=IO_TYPE_LOAD_SCALAR_PART, index_type="inverted", part_id=start);
                self.load_posting_list_group(start, end, pinned_v2_meta, metrics)
                    .await
            },
        )
        .await;
        match &result {
            Ok((_, true)) => metrics.record_index_cache_hit(),
            _ => metrics.record_index_cache_miss(),
        }
        let (group, _) = result?;
        let (group, charge) = group.into_parts();
        // The query's slice keeps the whole group's buffers (or holds read
        // charges while unpinned).
        let mut posting = self
            .query_posting_from_group(token_id, start, end, group.as_ref(), metrics)
            .await?;
        posting.hold_read(charge);
        Ok(posting)
    }

    async fn query_posting_from_group(
        &self,
        token_id: u32,
        start: u32,
        end: u32,
        group: &PostingListGroup,
        metrics: &dyn MetricsCollector,
    ) -> Result<QueryPosting> {
        let (max_score, length) = if group.needs_external_metadata() {
            self.posting_metadata_for_token(token_id, Some(metrics))
                .await?
        } else {
            (None, None)
        };
        let slot = (token_id - start) as usize;
        group
            .query_posting(slot, max_score, length)?
            .ok_or_else(|| {
                Error::index(format!(
                    "token {token_id} maps to slot {slot} outside posting group [{start}, {end})"
                ))
            })
    }

    pub(super) async fn ensure_modern_query_posting_validated(
        &self,
        token_id: u32,
        posting: &QueryPosting,
    ) -> Result<()> {
        let (Some(validations), Some(num_docs)) =
            (&self.modern_doc_id_validations, self.modern_num_docs)
        else {
            return Ok(());
        };
        let validation = validations.get(token_id as usize).ok_or_else(|| {
            Error::index(format!(
                "modern FTS token id {token_id} is outside validation state [0, {})",
                validations.len()
            ))
        })?;
        if validation.load(Ordering::Acquire) {
            return Ok(());
        }
        validate_modern_query_posting_doc_ids(posting, &format!("token id {token_id}"), num_docs)?;
        validation.store(true, Ordering::Release);
        Ok(())
    }

    #[inline]
    pub(super) fn modern_posting_is_validated(&self, token_id: u32) -> Result<bool> {
        if self.modern_postings_validated.load(Ordering::Acquire) {
            return Ok(true);
        }
        let (Some(validations), Some(_)) = (&self.modern_doc_id_validations, self.modern_num_docs)
        else {
            return Ok(true);
        };
        let validation = validations.get(token_id as usize).ok_or_else(|| {
            Error::index(format!(
                "modern FTS token id {token_id} is outside validation state [0, {})",
                validations.len()
            ))
        })?;
        Ok(validation.load(Ordering::Acquire))
    }

    pub(super) fn validate_modern_posting(
        token_id: u32,
        posting: &PostingList,
        num_docs: usize,
    ) -> Result<()> {
        validate_modern_posting_doc_ids(posting, &format!("token id {token_id}"), num_docs)
    }

    pub(super) async fn publish_modern_posting_validated(&self, token_id: u32) -> Result<()> {
        let Some(validations) = &self.modern_doc_id_validations else {
            return Ok(());
        };
        let validation = validations.get(token_id as usize).ok_or_else(|| {
            Error::index(format!(
                "modern FTS token id {token_id} is outside validation state [0, {})",
                validations.len()
            ))
        })?;
        validation.store(true, Ordering::Release);
        Ok(())
    }

    pub(super) fn modern_posting_validation_ready(&self) -> bool {
        if self.modern_postings_validated.load(Ordering::Acquire) {
            return true;
        }
        let ready = self
            .modern_doc_id_validations
            .as_ref()
            .is_none_or(|validations| {
                validations
                    .iter()
                    .all(|state| state.load(Ordering::Acquire))
            });
        if ready {
            self.modern_postings_validated
                .store(true, Ordering::Release);
        }
        ready
    }

    /// Restore evicted byte-group boundaries on demand before selecting a
    /// posting group range. No-op when boundaries are already resident or were
    /// never planned for this reader.
    pub(super) async fn ensure_grouping_boundaries_restored(
        &self,
    ) -> Option<Arc<PostingGroupBoundaries>> {
        self.grouping
            .ensure_restored(self.len(), &self.index_cache)
            .await
    }

    /// Map a token id to its cache group's row range `[start, end)`, or `None`
    /// when grouping is not available so the caller falls back to the per-token
    /// path. In v2 the token id is the row offset, so the group range is also
    /// the physical row range.
    #[cfg(test)]
    pub(super) fn group_range_for_token(&self, token_id: u32) -> Option<(u32, u32)> {
        self.grouping.range_for_token(token_id, self.len())
    }

    pub(super) fn group_range_for_token_with_bounds(
        &self,
        token_id: u32,
        bounds: Option<&PostingGroupBoundaries>,
    ) -> Option<(u32, u32)> {
        self.grouping
            .range_for_token_with_bounds(token_id, self.len(), bounds)
    }

    /// The columns a posting group of rows `[start, end)` reads: skips
    /// `MAX_SCORE_COL` and `LENGTH_COL` whenever pinned bulk V2 metadata covers
    /// the range (or for a single token whose metadata is already loaded/cached).
    pub(super) async fn posting_group_columns(
        &self,
        start: u32,
        end: u32,
        has_pinned_v2_meta: bool,
    ) -> Vec<&'static str> {
        let skip_metadata_cols = if has_pinned_v2_meta {
            true
        } else if start + 1 == end {
            match &self.metadata {
                PostingMetadata::LegacyV1 { .. } => true,
                PostingMetadata::V2 { .. } => self
                    .index_cache
                    .get_with_key(&PostingMetadataKey { token_id: start })
                    .await
                    .is_some(),
            }
        } else {
            false
        };
        let mut columns = if skip_metadata_cols {
            vec![POSTING_COL]
        } else {
            vec![POSTING_COL, MAX_SCORE_COL, LENGTH_COL]
        };
        if self.has_impacts {
            columns.push(IMPACT_COL);
        }
        columns
    }

    /// Read rows `[start, end)` into one compact Arrow-backed cache value.
    /// Positions are excluded; phrase queries load them on demand via
    /// [`Self::read_positions`].
    async fn load_posting_list_group(
        &self,
        start: u32,
        end: u32,
        pinned_v2_meta: Option<Arc<LoadedPostingMetadata>>,
        metrics: &dyn MetricsCollector,
    ) -> Result<PostingListGroup> {
        let columns = self
            .posting_group_columns(start, end, pinned_v2_meta.is_some())
            .await;
        let single_cached_meta =
            if pinned_v2_meta.is_none() && start + 1 == end && !columns.contains(&MAX_SCORE_COL) {
                self.cached_posting_metadata(start).await
            } else {
                None
            };
        let batch = self
            .reader
            .for_query(Some(metrics))
            .await?
            .read_range(start as usize..end as usize, Some(&columns))
            .await?;
        let single_score = single_cached_meta.map(|(score, _)| [score]);
        let single_len = single_cached_meta.map(|(_, len)| [len]);
        let ext_scores = pinned_v2_meta
            .as_deref()
            .map(|meta| &meta.max_scores[start as usize..end as usize])
            .or(single_score.as_ref().map(|s| s.as_slice()));
        let ext_lens = pinned_v2_meta
            .as_deref()
            .map(|meta| &meta.lengths[start as usize..end as usize])
            .or(single_len.as_ref().map(|l| l.as_slice()));
        PostingListGroup::new_compact_or_packed(
            batch,
            self.posting_tail_codec,
            self.block_size,
            false,
            ext_scores,
            ext_lens,
            None,
        )
    }

    pub(super) fn posting_list_from_batch_parts(
        batch: &RecordBatch,
        max_score: Option<f32>,
        length: Option<u32>,
        posting_tail_codec: PostingTailCodec,
        block_size: usize,
        positions_layout: PositionsLayout,
    ) -> Result<PostingList> {
        let posting_list = PostingList::from_batch_with_tail_codec_and_positions_layout(
            batch,
            max_score,
            length,
            posting_tail_codec,
            block_size,
            positions_layout,
        )?;
        Ok(posting_list)
    }

    pub(crate) fn posting_list_from_batch(
        &self,
        batch: &RecordBatch,
        max_score: Option<f32>,
        length: Option<u32>,
    ) -> Result<PostingList> {
        Self::posting_list_from_batch_parts(
            batch,
            max_score,
            length,
            self.posting_tail_codec,
            self.block_size,
            self.positions_layout,
        )
    }
}
