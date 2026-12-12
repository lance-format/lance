// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::token_set::DictionaryOpenBudget;
use super::*;
use crate::scalar::RowAddrTranslatorRef;
use crate::scalar::inverted::documents::{DocumentRemapping, PartitionDocumentsSharedState};
use crate::scalar::inverted::remap_budget;
use crate::scalar::inverted::search_memory::{FtsSearchMemory, reserve_bytes};
use crate::scalar::lance_format::{
    PhysicalStoreIdentity, admitted_index_path_len, index_payload_budget, physical_store_identity,
};
use arc_swap::ArcSwapWeak;
use lance_core::cache::CacheLoadOrigin;
use lance_core::datatypes::FieldId;
use lance_core::utils::row_addr_remap::RowAddrRemap;
use lance_core::{ROW_ADDR, ROW_ID};
use lance_index_core::metrics::{IndexTiming, LocalMetricsCollector};
use lance_index_core::remapping::RowAddrTranslator;
use std::sync::Weak;
use uuid::Uuid;

#[derive(Debug, Default)]
pub(in super::super) struct InvertedPrewarmState {
    query_ready: bool,
    positions_ready: bool,
}

impl InvertedPrewarmState {
    pub(super) fn satisfies(&self, with_position: bool) -> bool {
        self.query_ready && (!with_position || self.positions_ready)
    }
}

pub(super) struct PhysicalInvertedIndex {
    pub(super) params: Arc<InvertedIndexParams>,
    pub(super) tokenizer: Arc<dyn LanceTokenizer>,
    pub(super) token_set_format: TokenSetFormat,
    pub(super) format_version: InvertedListFormatVersion,
    pub(super) partitions: Vec<PhysicalInvertedPartition>,
    pub(super) corpus_stats: Arc<OnceCell<(u64, usize)>>,
    pub(super) deleted_fragments: Arc<RoaringBitmap>,
    pub(super) results_are_row_addresses: bool,
}

impl DeepSizeOf for PhysicalInvertedIndex {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        self.partitions.deep_size_of_children(context) + self.deleted_fragments.serialized_size()
    }
}

pub(super) struct PhysicalInvertedPartition {
    pub(super) id: u64,
    pub(super) tokens: Arc<TokenSet>,
    pub(super) token_set_format: TokenSetFormat,
    pub(super) posting_file_metadata: Arc<PostingFileMetadata>,
    pub(super) has_position: bool,
    pub(super) has_impacts: bool,
    pub(super) max_score_includes_k1_plus_1: bool,
    pub(super) posting_tail_codec: PostingTailCodec,
    pub(super) block_size: usize,
    pub(super) positions_layout: PositionsLayout,
    pub(super) modern_doc_id_validations: Option<Arc<[AtomicBool]>>,
    pub(super) modern_postings_validated: Arc<AtomicBool>,
    pub(super) modern_num_docs: Option<usize>,
    pub(super) docs_path: String,
    pub(super) num_docs: usize,
    pub(super) coordinate_rank: usize,
    pub(super) persisted_total_tokens: Option<u64>,
    pub(super) quantized_scoring: bool,
    pub(super) identity_column: &'static str,
}

impl DeepSizeOf for PhysicalInvertedPartition {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        self.tokens.deep_size_of_children(context)
            + self.posting_file_metadata.deep_size_of_children(context)
            + self.modern_doc_id_validations.as_ref().map_or(0, |v| {
                v.len().saturating_mul(std::mem::size_of::<AtomicBool>())
            })
            + self.docs_path.capacity()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct FtsPhysicalIndexCacheKey {
    pub(super) results_are_row_addresses: bool,
    pub(super) partition_ids: Option<Arc<[u64]>>,
}

impl CacheKey for FtsPhysicalIndexCacheKey {
    type ValueType = PhysicalInvertedIndex;

    fn key(&self) -> std::borrow::Cow<'_, str> {
        let domain = if self.results_are_row_addresses {
            "ra"
        } else {
            "ri"
        };
        match &self.partition_ids {
            None => format!("fts-physical-{domain}-all").into(),
            Some(ids) => {
                let joined = ids.iter().map(u64::to_string).collect::<Vec<_>>().join(",");
                format!("fts-physical-{domain}-parts-{joined}").into()
            }
        }
    }

    fn type_name() -> &'static str {
        "FtsPhysicalIndex"
    }
}

#[derive(Clone)]
pub(super) struct FtsMappingSnapshot {
    pub(super) physical: Weak<PhysicalInvertedIndex>,
    pub(super) physical_key: FtsPhysicalIndexCacheKey,
    pub(super) physical_identity: PhysicalStoreIdentity,
    pub(super) partitions: Arc<Vec<FtsMappingSnapshotPartition>>,
}

impl DeepSizeOf for FtsMappingSnapshot {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        let key_bytes = self.physical_key.partition_ids.as_ref().map_or(0, |ids| {
            ids.len().saturating_mul(std::mem::size_of::<u64>())
        });
        let identity_bytes = self.physical_identity.index_dir.capacity();
        let parts_vec_bytes = std::mem::size_of::<Vec<FtsMappingSnapshotPartition>>()
            .saturating_add(
                self.partitions
                    .capacity()
                    .saturating_mul(std::mem::size_of::<FtsMappingSnapshotPartition>()),
            );
        let parts_children: usize = self
            .partitions
            .iter()
            .map(|p| p.deep_size_of_children(context))
            .sum();
        key_bytes
            .saturating_add(identity_bytes)
            .saturating_add(parts_vec_bytes)
            .saturating_add(parts_children)
    }
}

#[derive(Clone)]
pub(super) struct FtsMappingSnapshotPartition {
    pub(super) id: u64,
    pub(super) num_rows: usize,
    pub(super) has_position: bool,
    pub(super) has_impacts: bool,
    pub(super) quantized_scoring: bool,
    pub(super) grouping: PostingGrouping,
    pub(super) shared_v2_metadata: Arc<ArcSwapWeak<LoadedPostingMetadata>>,
    pub(super) docs_shared: PartitionDocumentsSharedState,
    pub(super) part_cache: WeakLanceCache,
}

impl DeepSizeOf for FtsMappingSnapshotPartition {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        self.grouping
            .deep_size_of_children(context)
            .saturating_add(std::mem::size_of::<ArcSwapWeak<LoadedPostingMetadata>>())
            .saturating_add(self.docs_shared.deep_size_of_children(context))
    }
}

#[derive(Clone)]
pub struct InvertedIndex {
    pub(super) params: Arc<InvertedIndexParams>,
    pub(in crate::scalar::inverted) store: Option<Arc<dyn IndexStore>>,
    pub(super) tokenizer: Arc<dyn LanceTokenizer>,
    pub(super) token_set_format: TokenSetFormat,
    pub(super) format_version: InvertedListFormatVersion,
    pub(crate) partitions: Arc<Vec<Arc<InvertedPartition>>>,
    pub(super) corpus_stats: Arc<OnceCell<(u64, usize)>>,
    pub(super) prewarm_state: Arc<Mutex<InvertedPrewarmState>>,
    /// Optimistic fast-path hint. Cache eviction can make it stale; the
    /// resident resolver clears it when a weak projection upgrade misses.
    pub(super) document_projections_resident: Arc<AtomicBool>,
    // Fragments which are contained in the index, but no longer in the dataset.
    // These should be pruned at search time since we don't prune them at update time.
    pub(super) deleted_fragments: Arc<RoaringBitmap>,
    /// Rows this segment may report, intersected into every mask it searches with.
    /// See [`Self::with_allowed_rows`].
    pub(super) allowed_rows: Option<Arc<RowAddrMask>>,
    /// Whether `docs.lance`'s identity column holds physical row addresses
    /// (`true`) or row ids directly (`false`, a segment persisted before
    /// [`INVERTED_ROW_ADDR_DOMAIN_VERSION`]). See
    /// [`ScalarIndex::results_are_row_addresses`].
    pub(super) results_are_row_addresses: bool,
    /// Whether the stored document identities are untranslated physical row
    /// addresses (either a `>= INVERTED_ROW_ADDR_DOMAIN_VERSION` `_rowaddr`
    /// segment, or a `< INVERTED_ROW_ADDR_DOMAIN_VERSION` `_rowid` segment on a
    /// dataset without stable row IDs or fragment reuse).
    pub(super) identities_are_row_addresses: bool,
    _admitted_settings: Option<Arc<dyn Send + Sync>>,
    /// Keeps the root cached `Arc<InvertedIndex>` strongly alive when a query
    /// creates a lightweight `allowed_rows`-restricted view via
    /// [`Self::with_allowed_rows_shared`], so cache-side weak live references
    /// stay valid for the query lifetime and drop cleanly afterwards.
    /// Always `None` in snapshots and rebound handles; excluded from `DeepSizeOf`.
    _live_owner: Option<Arc<Self>>,
    physical_handle: Option<Arc<PhysicalInvertedIndex>>,
    physical_key: Option<FtsPhysicalIndexCacheKey>,
    physical_identity: Option<PhysicalStoreIdentity>,
    pub(in crate::scalar) unverified_physical_store: bool,
    payload_cache: WeakLanceCache,
    mapping_id: Uuid,
    snapshot: Option<FtsMappingSnapshot>,
}

struct IndexOpenSettings {
    params: InvertedIndexParams,
    partitions: Vec<u64>,
    token_set_format: TokenSetFormat,
    format_version: InvertedListFormatVersion,
    admission: Option<Arc<dyn Send + Sync>>,
}

enum InvertedLoadRemapping {
    RowId(Option<Arc<dyn RowIdRemapper>>),
    Batch(Option<Arc<dyn BatchRowIdRemapper>>),
}

/// A pending [`InvertedIndex::load`]. Awaited directly in the common case; the
/// builder exists only so the rare legacy load can name its domain.
///
/// The domain carried here is the one the *manifest* declares through
/// `index_version`; the load rejects a segment whose `docs.lance` names the
/// other domain's column, so the two cannot disagree past this point. Defaulting it to row addresses -- what every
/// build from [`INVERTED_ROW_ADDR_DOMAIN_VERSION`] onward writes -- leaves
/// only the legacy segments spelling their domain out.
#[must_use = "a load does nothing until it is awaited"]
pub struct InvertedIndexLoad<'a> {
    store: Arc<dyn IndexStore>,
    remapping: InvertedLoadRemapping,
    index_cache: &'a LanceCache,
    results_are_row_addresses: bool,
    row_ids_are_addresses: bool,
    partition_ids: Option<Arc<[u64]>>,
    use_physical_cache: bool,
}

impl InvertedIndexLoad<'_> {
    /// Read `docs.lance`'s identity column as row ids rather than row
    /// addresses, for a segment persisted before
    /// [`INVERTED_ROW_ADDR_DOMAIN_VERSION`].
    pub fn in_legacy_row_id_domain(mut self) -> Self {
        self.results_are_row_addresses = false;
        self
    }

    /// Resolve the domain from the segment's `index_version` instead of
    /// naming it: the row-id domain below [`INVERTED_ROW_ADDR_DOMAIN_VERSION`],
    /// row addresses from it onward.
    pub fn in_domain_of_version(self, index_version: u32) -> Self {
        if index_version < INVERTED_ROW_ADDR_DOMAIN_VERSION {
            self.in_legacy_row_id_domain()
        } else {
            self
        }
    }

    /// Mark a `< INVERTED_ROW_ADDR_DOMAIN_VERSION` `_rowid` segment as storing
    /// physical row addresses directly when opened on a dataset without stable
    /// row IDs or fragment reuse.
    #[doc(hidden)]
    pub fn with_row_ids_as_addresses(mut self, row_ids_are_addresses: bool) -> Self {
        self.row_ids_are_addresses = row_ids_are_addresses;
        self
    }

    /// Restrict the load to an explicit non-empty subset of physical
    /// `InvertedPartition` IDs recorded in `metadata.lance`.
    ///
    /// Duplicate IDs are deduplicated and sorted ascending. Unknown partition
    /// IDs, an empty list, or an unpartitioned legacy segment without
    /// `metadata.lance` return an error rather than silently widening to the
    /// whole segment.
    pub fn with_partition_ids(mut self, partition_ids: impl Into<Arc<[u64]>>) -> Self {
        self.partition_ids = Some(partition_ids.into());
        self
    }

    pub(in crate::scalar::inverted) fn with_physical_cache(mut self) -> Self {
        self.use_physical_cache = true;
        self
    }
}

impl<'a> std::future::IntoFuture for InvertedIndexLoad<'a> {
    type Output = Result<Arc<InvertedIndex>>;
    type IntoFuture = futures::future::BoxFuture<'a, Self::Output>;

    fn into_future(self) -> Self::IntoFuture {
        let Self {
            store,
            remapping,
            index_cache,
            results_are_row_addresses,
            row_ids_are_addresses,
            partition_ids,
            use_physical_cache,
        } = self;
        match remapping {
            InvertedLoadRemapping::RowId(frag_reuse_index) => {
                Box::pin(InvertedIndex::load_in_domain_impl(
                    store,
                    frag_reuse_index.map(DocumentRemapping::Sync),
                    false,
                    index_cache,
                    results_are_row_addresses,
                    row_ids_are_addresses,
                    partition_ids,
                    use_physical_cache,
                ))
            }
            InvertedLoadRemapping::Batch(remapping) => {
                Box::pin(InvertedIndex::load_in_domain_impl(
                    store,
                    remapping.map(DocumentRemapping::Batch),
                    true,
                    index_cache,
                    results_are_row_addresses,
                    row_ids_are_addresses,
                    partition_ids,
                    use_physical_cache,
                ))
            }
        }
    }
}

impl Debug for InvertedIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("InvertedIndex")
            .field("params", &self.params)
            .field("token_set_format", &self.token_set_format)
            .field("format_version", &self.format_version)
            .field("partitions", &self.partitions)
            .field("deleted_fragments", &self.deleted_fragments)
            .finish()
    }
}

impl DeepSizeOf for InvertedIndex {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        let partitions_bytes = self.partitions.deep_size_of_children(context);
        let snapshot_bytes = self
            .snapshot
            .as_ref()
            .map_or(0, |snap| snap.deep_size_of_children(context));
        let deleted_bytes = self.deleted_fragments.serialized_size();
        partitions_bytes
            .saturating_add(snapshot_bytes)
            .saturating_add(deleted_bytes)
            .saturating_add(std::mem::size_of::<InvertedPrewarmState>())
    }
}

impl InvertedIndex {
    pub(in crate::scalar::inverted) fn live_store(&self) -> Result<&Arc<dyn IndexStore>> {
        self.store.as_ref().ok_or_else(|| {
            Error::internal("FTS index snapshot must be rebound to a live store before use")
        })
    }

    pub(in crate::scalar::inverted) fn store_ref(&self) -> Option<&dyn IndexStore> {
        self.store.as_deref()
    }

    pub(in crate::scalar::inverted) fn ensure_live(&self) -> Result<()> {
        if self.snapshot.is_some() || self.store.is_none() {
            return Err(Error::internal(
                "FTS index snapshot must be rebound to a live store before use",
            ));
        }
        Ok(())
    }

    pub(super) fn is_snapshot(&self) -> bool {
        self.snapshot.is_some()
    }

    #[cfg(test)]
    pub(super) fn physical_handle_ref(&self) -> Option<&Arc<PhysicalInvertedIndex>> {
        self.physical_handle.as_ref()
    }

    #[cfg(test)]
    pub(super) fn physical_key_ref(&self) -> Option<&FtsPhysicalIndexCacheKey> {
        self.physical_key.as_ref()
    }

    #[cfg(test)]
    pub(super) fn payload_cache_ref(&self) -> &WeakLanceCache {
        &self.payload_cache
    }

    /// Reject a segment whose `docs.lance` names its identity column for one
    /// domain while the manifest declares the other.
    ///
    /// The two are written from a single `index_version`
    /// ([`InvertedIndexPlugin::identity_column_for_version`]), so a
    /// disagreement means the segment was produced by something other than
    /// that path -- and the numbers inside are `u64` either way, so without
    /// this check the mismatch would be read as the wrong numbering system
    /// rather than reported.
    fn check_identity_domain(
        partitions: &[Arc<InvertedPartition>],
        results_are_row_addresses: bool,
    ) -> Result<()> {
        let expected = if results_are_row_addresses {
            ROW_ADDR
        } else {
            ROW_ID
        };
        for partition in partitions {
            let found = partition.docs.identity_column();
            if found != expected {
                return Err(Error::index(format!(
                    "FTS partition {} stores its document identities under `{found}`, but this \
                     segment is declared in the {} domain, whose column is `{expected}`",
                    partition.id(),
                    if results_are_row_addresses {
                        "row-address"
                    } else {
                        "row-id"
                    },
                )));
            }
        }
        Ok(())
    }

    pub(super) fn format_version(&self) -> InvertedListFormatVersion {
        self.format_version
    }

    pub(super) fn index_version(&self) -> u32 {
        if self.results_are_row_addresses {
            return INVERTED_ROW_ADDR_DOMAIN_VERSION;
        }
        if self.params.get_document_granularity().is_list_element() {
            return INVERTED_INDEX_VERSION_V3;
        }
        match (self.token_set_format, self.format_version()) {
            (
                TokenSetFormat::Arrow,
                InvertedListFormatVersion::V1 | InvertedListFormatVersion::V2,
            ) => 0,
            (_, format_version) => format_version.index_version(),
        }
    }

    fn posting_tail_codec(&self) -> PostingTailCodec {
        self.partitions
            .first()
            .map(|partition| partition.inverted_list.posting_tail_codec())
            .unwrap_or_else(|| {
                // Empty segments have no partition-level codec metadata, so
                // derive the codec from the segment's declared format.
                self.format_version().posting_tail_codec()
            })
    }

    /// Inherit the opened segment's identity domain when rewriting it.
    pub(super) fn to_builder(&self) -> Result<InvertedIndexBuilder> {
        self.ensure_live()?;
        let builder = if self.is_legacy() {
            // for legacy format, we re-create the index in the new format
            InvertedIndexBuilder::from_existing_index(
                self.params.as_ref().clone(),
                None,
                Vec::new(),
                self.token_set_format,
                None,
                self.deleted_fragments.as_ref().clone(),
            )
            .with_posting_tail_codec(self.posting_tail_codec())
        } else {
            let partitions = self.partitions.iter().map(|part| part.id()).collect();

            InvertedIndexBuilder::from_existing_index(
                self.params.as_ref().clone(),
                Some(self.live_store()?.clone()),
                partitions,
                self.token_set_format,
                None,
                self.deleted_fragments.as_ref().clone(),
            )
            .with_format_version(self.format_version())
        };
        Ok(builder.at_index_version(self.index_version()))
    }

    pub fn tokenizer(&self) -> Box<dyn LanceTokenizer> {
        self.tokenizer.box_clone()
    }

    /// Tokenize one exact plain-text query with the index's own analyzer.
    /// Retain the returned reservation with the tokens, including when they
    /// are moved to a prepared scorer or shared across physical row windows.
    #[doc(hidden)]
    pub fn tokenize_exact_admitted(
        &self,
        text: &str,
        memory: &FtsSearchMemory,
    ) -> Result<(Tokens, datafusion_execution::memory_pool::MemoryReservation)> {
        let (mut tokenizer, lease) = self.admitted_tokenizer(text, memory)?;
        let tokens = try_collect_query_tokens(text, &mut tokenizer)?;
        Ok((tokens, lease))
    }

    pub(super) fn admitted_tokenizer(
        &self,
        text: &str,
        memory: &FtsSearchMemory,
    ) -> Result<(
        Box<dyn LanceTokenizer>,
        datafusion_execution::memory_pool::MemoryReservation,
    )> {
        self.validate_admitted_row_documents(memory)?;
        if self._admitted_settings.is_none() {
            return Err(Error::backpressure(
                "FTS analyzer settings were not admitted",
            ));
        }
        // The admitted analyzers emit one token per source word. Allow for
        // tokenizer cloning, transient normalization and stemmer scratch,
        // token strings and simultaneous old/new position and group arrays.
        let bytes = text
            .len()
            .checked_mul(512)
            .and_then(|bytes| bytes.checked_add(32 * 1024))
            .ok_or_else(|| Error::backpressure("FTS tokenizer workspace exceeds its size bound"))?;
        let lease = memory.reservation();
        reserve_bytes(Some(&lease), bytes)?;
        Ok((self.tokenizer(), lease))
    }

    /// Get the configured tokenizer with the query syntax for the requested fuzziness.
    ///
    /// ```
    /// use lance_index::scalar::inverted::{InvertedIndex, query::MatchQuery};
    ///
    /// # fn example(index: &InvertedIndex, query: &MatchQuery) {
    /// let mut tokenizer = index.tokenizer_for_match_query(query.fuzziness);
    /// let tokens = tokenizer.token_stream_for_search(&query.terms);
    /// # }
    /// ```
    pub fn tokenizer_for_match_query(&self, fuzziness: Option<u32>) -> Box<dyn LanceTokenizer> {
        self.params
            .match_query_tokenizer_override(self.tokenizer.as_ref(), fuzziness)
            .unwrap_or_else(|| self.tokenizer())
    }

    pub fn params(&self) -> &InvertedIndexParams {
        &self.params
    }

    /// Returns the number of partitions in this inverted index.
    pub fn partition_count(&self) -> usize {
        if let Some(snap) = &self.snapshot {
            snap.partitions.len()
        } else {
            self.partitions.len()
        }
    }

    /// Returns the persistent physical partition IDs loaded in this index.
    pub fn partition_ids(&self) -> Vec<u64> {
        if let Some(snap) = &self.snapshot {
            snap.partitions.iter().map(|part| part.id).collect()
        } else {
            self.partitions.iter().map(|part| part.id()).collect()
        }
    }
    /// Returns the set of fragments which are contained in the index, but no longer in the dataset.
    ///
    /// Most other indices remove data from deleted fragments when the index updates (copy-on-write).
    /// However, this would require an expensive copy of the FTS index.  Instead, we track the deleted
    /// fragments and prune them at search time (merge-on-read).
    pub fn deleted_fragments(&self) -> &RoaringBitmap {
        &self.deleted_fragments
    }

    /// Only report rows that `allowed` selects.
    ///
    /// A segment's postings describe rows as they were when it covered their fragments.
    /// Under stable row ids a rewritten row keeps its row id while it moves to a fragment
    /// another segment may cover, so the old segment still lists it under its old tokens
    /// and a prefilter built over the union of all segments lets it through. The opener
    /// passes the live rows currently stored in the fragments this segment covers.
    pub fn with_allowed_rows(mut self, allowed: Arc<RowAddrMask>) -> Self {
        self.allowed_rows = Some(allowed);
        self
    }

    /// Return a lightweight view restricted to `allowed` rows, sharing this
    /// handle's immutable state (`params`, `tokenizer`, `partitions`,
    /// `deleted_fragments`) without cloning them and keeping the root live
    /// `Arc<InvertedIndex>` alive for the lifetime of the view.
    pub fn with_allowed_rows_shared(self: &Arc<Self>, allowed: Arc<RowAddrMask>) -> Arc<Self> {
        Arc::new(Self {
            params: self.params.clone(),
            store: self.store.clone(),
            tokenizer: self.tokenizer.clone(),
            token_set_format: self.token_set_format,
            format_version: self.format_version,
            partitions: self.partitions.clone(),
            corpus_stats: self.corpus_stats.clone(),
            prewarm_state: self.prewarm_state.clone(),
            document_projections_resident: self.document_projections_resident.clone(),
            deleted_fragments: self.deleted_fragments.clone(),
            allowed_rows: Some(allowed),
            results_are_row_addresses: self.results_are_row_addresses,
            identities_are_row_addresses: self.identities_are_row_addresses,
            _admitted_settings: self._admitted_settings.clone(),
            _live_owner: Some(self._live_owner.clone().unwrap_or_else(|| Arc::clone(self))),
            physical_handle: self.physical_handle.clone(),
            physical_key: self.physical_key.clone(),
            physical_identity: self.physical_identity.clone(),
            unverified_physical_store: self.unverified_physical_store,
            payload_cache: self.payload_cache.clone(),
            mapping_id: self.mapping_id,
            snapshot: self.snapshot.clone(),
        })
    }

    /// The rows this segment may answer for, when the opener restricted it
    /// (see [`Self::with_allowed_rows`]).
    pub fn allowed_rows(&self) -> Option<&Arc<RowAddrMask>> {
        self.allowed_rows.as_ref()
    }

    /// The mask this segment searches with: `mask` restricted to its allowed rows.
    pub(crate) fn restrict_mask(&self, mask: Arc<RowAddrMask>) -> Arc<RowAddrMask> {
        match &self.allowed_rows {
            None => mask,
            Some(allowed) if mask.is_select_all() => allowed.clone(),
            Some(allowed) => Arc::new(mask.as_ref().clone() & allowed.as_ref().clone()),
        }
    }

    pub async fn merge_segments(
        segments: &[Arc<Self>],
        new_data: SendableRecordBatchStream,
        dest_store: &dyn IndexStore,
        old_data_filters: &[Option<OldIndexDataFilter>],
        progress: Arc<dyn IndexBuildProgress>,
    ) -> Result<CreatedIndex> {
        crate::resources::admission::check_unscoped_index_build("inverted segment merge")?;
        if segments.len() != old_data_filters.len() {
            return Err(Error::invalid_input(
                "expected one old-data filter per inverted segment",
            ));
        }
        for segment in segments {
            segment.ensure_live()?;
        }
        let total = segments
            .iter()
            .map(|index| index.partitions.len() as u64)
            .sum();
        let all_segments_resident_bytes: usize = segments
            .iter()
            .flat_map(|seg| seg.partitions.iter())
            .map(|p| {
                p.tokens
                    .deep_size_of()
                    .saturating_add(p.inverted_list.deep_size_of())
            })
            .sum();
        let sources = stream::iter(
            segments
                .iter()
                .cloned()
                .zip(old_data_filters.iter().cloned())
                .map(Ok),
        );
        Self::merge_source_stream_with_resident_bytes(
            sources.boxed(),
            Some(total),
            new_data,
            dest_store,
            progress,
            all_segments_resident_bytes,
        )
        .await
    }

    /// Merge lazily opened segments. Each filter belongs to the segment it travels with.
    /// Sources are consumed in order. Pass the partition total for progress reporting
    /// if it is already known; otherwise the builder reports completed partitions.
    ///
    /// ```
    /// # use std::sync::Arc;
    /// # use futures::{StreamExt, stream};
    /// # use datafusion_execution::SendableRecordBatchStream;
    /// # use lance_core::Result;
    /// # use lance_index::{progress::noop_progress, scalar::{IndexStore, OldIndexDataFilter, inverted::InvertedIndex}};
    /// # async fn example(store: &dyn IndexStore, tail: SendableRecordBatchStream,
    /// #     open: impl Future<Output = Result<Arc<InvertedIndex>>> + Send) -> Result<()> {
    /// let sources = stream::once(async { Ok((open.await?, None::<OldIndexDataFilter>)) });
    /// InvertedIndex::merge_source_stream(sources.boxed(), None, tail, store, noop_progress()).await?;
    /// # Ok(()) }
    /// ```
    pub async fn merge_source_stream(
        sources: stream::BoxStream<'_, Result<(Arc<Self>, Option<OldIndexDataFilter>)>>,
        total_partitions: Option<u64>,
        new_data: SendableRecordBatchStream,
        dest_store: &dyn IndexStore,
        progress: Arc<dyn IndexBuildProgress>,
    ) -> Result<CreatedIndex> {
        Self::merge_source_stream_with_resident_bytes(
            sources,
            total_partitions,
            new_data,
            dest_store,
            progress,
            0,
        )
        .await
    }

    async fn merge_source_stream_with_resident_bytes(
        mut sources: stream::BoxStream<'_, Result<(Arc<Self>, Option<OldIndexDataFilter>)>>,
        total_partitions: Option<u64>,
        new_data: SendableRecordBatchStream,
        dest_store: &dyn IndexStore,
        progress: Arc<dyn IndexBuildProgress>,
        retained_segments_resident_bytes: usize,
    ) -> Result<CreatedIndex> {
        crate::resources::admission::check_unscoped_index_build("inverted segment merge")?;
        let (first, filter) = sources.try_next().await?.ok_or_else(|| {
            Error::invalid_input("cannot merge inverted index without at least one source segment")
        })?;
        first.ensure_live()?;
        // Extract lightweight compatibility metadata up front so `first` does not
        // stay pinned across the entire merge stream (allowing `Arc::try_unwrap`
        // to consume its partitions without cloning and release them immediately).
        let compat = MergeCompatibility::from_index(&first);
        // Only peek a second segment when `first` could take the single-partition
        // in-place update shortcut; otherwise avoid opening two segments at once.
        let (second, can_update) =
            if first.partitions.len() == 1 && first.deleted_fragments.is_empty() {
                let second = sources.try_next().await?;
                if let Some((ref seg, _)) = second {
                    seg.ensure_live()?;
                }
                let can_update = if second.is_none() {
                    match first.partitions[0].docs.modern() {
                        Some(docs) => docs.can_copy_unchanged(filter.as_ref()).await?,
                        None => false,
                    }
                } else {
                    false
                };
                (second, can_update)
            } else {
                (None, false)
            };

        let mut builder;
        let files = if can_update {
            builder = first.to_builder()?.with_progress(progress);
            builder.update(new_data, dest_store, None).await?
        } else {
            let peeked_second_resident_bytes: usize = second
                .as_ref()
                .map(|(seg, _)| {
                    seg.partitions
                        .iter()
                        .map(|p| {
                            p.tokens
                                .deep_size_of()
                                .saturating_add(p.inverted_list.deep_size_of())
                        })
                        .sum()
                })
                .unwrap_or(0);
            builder = InvertedIndexBuilder::new(compat.params.clone())
                .with_progress(progress)
                .with_token_set_format(compat.token_set_format)
                .with_format_version(compat.format_version)
                .at_index_version(compat.index_version);
            let compat_for_stream = compat.clone();
            let following = stream::iter(second.map(Ok))
                .chain(sources)
                .map(move |source| {
                    let (segment, filter) = source?;
                    segment.ensure_live()?;
                    compat_for_stream.check(&segment)?;
                    Ok((segment, filter))
                });
            let sources = stream::iter([Ok((first, filter))]).chain(following).boxed();
            builder
                .update_from_source_stream_with_resident_bytes(
                    new_data,
                    dest_store,
                    sources,
                    total_partitions,
                    retained_segments_resident_bytes,
                    peeked_second_resident_bytes,
                )
                .await?
        };

        builder.into_created_index(files, compat.index_version)
    }
}

#[derive(Clone)]
struct MergeCompatibility {
    params: InvertedIndexParams,
    token_set_format: TokenSetFormat,
    format_version: InvertedListFormatVersion,
    posting_tail_codec: PostingTailCodec,
    results_are_row_addresses: bool,
    index_version: u32,
}

impl MergeCompatibility {
    fn from_index(index: &InvertedIndex) -> Self {
        Self {
            params: index.params.as_ref().clone(),
            token_set_format: index.token_set_format,
            format_version: index.format_version(),
            posting_tail_codec: index.posting_tail_codec(),
            results_are_row_addresses: index.results_are_row_addresses,
            index_version: index.index_version(),
        }
    }

    fn check(&self, segment: &InvertedIndex) -> Result<()> {
        if segment.params.as_ref() != &self.params {
            if !segment.params.same_tokenization(&self.params) {
                return Err(Error::invalid_input(
                    "FTS index has inconsistent tokenization across segments",
                ));
            }
            return Err(Error::index(
                "cannot merge inverted index segments with different parameters".to_string(),
            ));
        }
        if segment.token_set_format != self.token_set_format {
            return Err(Error::index(
                "cannot merge inverted index segments with different token set formats".to_string(),
            ));
        }
        if segment.format_version() != self.format_version {
            return Err(Error::index(
                "cannot merge inverted index segments with different format versions".to_string(),
            ));
        }
        if segment.posting_tail_codec() != self.posting_tail_codec {
            return Err(Error::index(
                "cannot merge inverted index segments with different posting tail codecs"
                    .to_string(),
            ));
        }
        if segment.results_are_row_addresses != self.results_are_row_addresses {
            return Err(Error::index(
                "cannot merge inverted index segments that disagree on whether they store \
                     row ids or row addresses -- rebuild them into one segment first"
                    .to_string(),
            ));
        }
        Ok(())
    }
}

impl InvertedIndex {
    fn read_open_settings(
        reader: &dyn IndexReader,
        store: &dyn IndexStore,
        requested: Option<Arc<[u64]>>,
    ) -> Result<IndexOpenSettings> {
        let metadata = &reader.schema().metadata;
        let params = metadata
            .get("params")
            .ok_or_else(|| Error::index("params not found in metadata"))?;
        let partitions = metadata
            .get("partitions")
            .ok_or_else(|| Error::index("partitions not found in metadata"))?;
        let admission = if let Some(budget) = index_payload_budget(store) {
            let overflows = || Error::backpressure("FTS index settings exceed their size bound");
            let partitions_count = partitions.bytes().filter(|byte| *byte == b',').count() + 1;
            // Include decoded JSON strings and vectors, the simple text
            // analyzer and built-in English stop-word table, and the limited
            // per-partition owners that are not stored in file read leases.
            let partition_bytes = (admitted_index_path_len(store) as u64)
                .checked_mul(12)
                .and_then(|bytes| bytes.checked_add(8192))
                .ok_or_else(overflows)?;
            let workspace = (params.len() as u64)
                .checked_mul(96)
                .and_then(|bytes| bytes.checked_add(128 * 1024))
                .and_then(|bytes| {
                    bytes.checked_add((partitions_count as u64).checked_mul(partition_bytes)?)
                })
                .and_then(|bytes| {
                    bytes.checked_add(
                        (requested.as_deref().map_or(0, <[u64]>::len) as u64).checked_mul(64)?,
                    )
                })
                .ok_or_else(overflows)?;
            Some(Arc::from(budget.reserve(workspace)?))
        } else {
            None
        };
        let params: InvertedIndexParams = serde_json::from_str(params)?;
        if admission.is_some()
            && (!matches!(
                params.base_tokenizer.as_str(),
                "simple" | "whitespace" | "raw"
            ) || !matches!(params.lance_tokenizer.as_deref(), None | Some("text"))
                || params.language != super::super::tokenizer::Language::English
                || params.custom_stop_words.is_some()
                || params.max_token_length.is_none_or(|length| length > 256))
        {
            return Err(Error::backpressure(
                "admitted FTS requires a bounded plain-text analyzer",
            ));
        }
        let partitions: Vec<u64> = serde_json::from_str(partitions)?;
        let partitions = Self::select_requested_partitions(partitions, requested)?;
        let token_set_format = metadata
            .get(TOKEN_SET_FORMAT_KEY)
            .map(|name| TokenSetFormat::from_str(name))
            .transpose()?
            .unwrap_or(TokenSetFormat::Arrow);
        let format_version = parse_format_version_from_metadata(metadata)?;
        Ok(IndexOpenSettings {
            params,
            partitions,
            token_set_format,
            format_version,
            admission,
        })
    }

    async fn read_deleted_fragments(
        reader: &dyn IndexReader,
        admitted: bool,
    ) -> Result<RoaringBitmap> {
        if reader.num_rows() == 0 {
            return Ok(RoaringBitmap::new());
        }
        let metadata = reader.read_range(0..1, None).await?;
        let Some(column) = metadata.column_by_name(DELETED_FRAGMENTS_COL) else {
            return Ok(RoaringBitmap::new());
        };
        let values = column.as_binary_opt::<i32>().expect_ok()?;
        let bytes = values.value(0);
        if admitted {
            let empty = RoaringBitmap::new();
            let mut serialized = [0; 2 * std::mem::size_of::<u32>()];
            empty.serialize_into(&mut serialized[..])?;
            if bytes != serialized {
                return Err(Error::backpressure(
                    "admitted FTS search requires a segment without deleted fragments",
                ));
            }
            Ok(empty)
        } else {
            Ok(RoaringBitmap::deserialize_from(bytes)?)
        }
    }

    /// Preserve shared decoded state without retaining request-owned readers.
    pub(in super::super) fn cache_snapshot(&self) -> Result<Option<Self>> {
        // Path 1: Admitted, legacy, or unverified plugin stores never snapshot.
        if self
            .store
            .as_ref()
            .is_some_and(|store| index_payload_budget(store.as_ref()).is_some())
            || self.is_legacy()
            || self.partitions.iter().any(|part| part.is_legacy())
            || self.unverified_physical_store
        {
            return Ok(None);
        }

        // Already an idle verified mapping snapshot.
        if self.snapshot.is_some() {
            return Ok(Some(self.clone()));
        }

        // Path 2: Verified plugin load -> zero-strong-ref `FtsMappingSnapshot`.
        if let (Some(physical), Some(physical_key), Some(physical_identity)) = (
            &self.physical_handle,
            &self.physical_key,
            &self.physical_identity,
        ) {
            let mut snap_parts = Vec::with_capacity(self.partitions.len());
            for part in self.partitions.iter() {
                let Some(docs) = part.docs.modern() else {
                    return Err(Error::internal("modern FTS partition has legacy documents"));
                };
                let Some(shared_v2_metadata) = part.inverted_list.shared_v2_metadata_handle()
                else {
                    return Ok(None);
                };
                snap_parts.push(FtsMappingSnapshotPartition {
                    id: part.id,
                    num_rows: part.inverted_list.len(),
                    has_position: part.inverted_list.has_positions(),
                    has_impacts: part.inverted_list.has_impacts,
                    quantized_scoring: part.inverted_list.block_size() == MAX_POSTING_BLOCK_SIZE,
                    grouping: part.inverted_list.grouping.snapshot_clone(),
                    shared_v2_metadata,
                    docs_shared: docs.shared_state(),
                    part_cache: part.inverted_list.index_cache.clone(),
                });
            }
            return Ok(Some(Self {
                params: self.params.clone(),
                store: None,
                tokenizer: self.tokenizer.clone(),
                token_set_format: self.token_set_format,
                format_version: self.format_version,
                partitions: Arc::new(Vec::new()),
                corpus_stats: self.corpus_stats.clone(),
                prewarm_state: self.prewarm_state.clone(),
                document_projections_resident: self.document_projections_resident.clone(),
                deleted_fragments: self.deleted_fragments.clone(),
                allowed_rows: self.allowed_rows.clone(),
                results_are_row_addresses: self.results_are_row_addresses,
                identities_are_row_addresses: self.identities_are_row_addresses,
                _admitted_settings: None,
                _live_owner: None,
                physical_handle: None,
                physical_key: Some(physical_key.clone()),
                physical_identity: Some(physical_identity.clone()),
                unverified_physical_store: false,
                payload_cache: self.payload_cache.clone(),
                mapping_id: self.mapping_id,
                snapshot: Some(FtsMappingSnapshot {
                    physical: Arc::downgrade(physical),
                    physical_key: physical_key.clone(),
                    physical_identity: physical_identity.clone(),
                    partitions: Arc::new(snap_parts),
                }),
            }));
        }

        // Path 3: Direct public load -> preserve exact reader-free `with_store`
        // snapshot compatibility.
        let mut snapshot = self.clone();
        snapshot._live_owner = None;
        snapshot.partitions = self
            .partitions
            .iter()
            .map(|part| {
                let Some(docs) = part.docs.modern() else {
                    return Err(Error::internal("modern FTS partition has legacy documents"));
                };
                Ok(Arc::new(InvertedPartition {
                    inverted_list: Arc::new(
                        part.inverted_list
                            .with_store(part.store.clone(), posting_file_path(part.id))?,
                    ),
                    docs: PartitionDocumentStore::Modern(Arc::new(
                        docs.with_store(part.store.clone(), None),
                    )),
                    ..part.as_ref().clone()
                }))
            })
            .collect::<Result<Vec<_>>>()?
            .into();
        Ok(Some(snapshot))
    }

    /// Rebind a modern index within its immutable index/fragment-reuse cache
    /// namespace. Only reader-free state crosses the request boundary; all
    /// future posting and document I/O uses the supplied store and remapper.
    pub(in super::super) fn with_store(
        &self,
        store: Arc<dyn IndexStore>,
        remapping: Option<DocumentRemapping>,
    ) -> Result<Option<Self>> {
        self.with_store_and_cache(store, remapping, None)
    }

    /// Like [`Self::with_store`], also rebinding each partition's weak cache
    /// handle to the caller's live segment-scoped `index_cache` when provided.
    pub(in super::super) fn with_store_and_cache(
        &self,
        store: Arc<dyn IndexStore>,
        remapping: Option<DocumentRemapping>,
        index_cache: Option<&LanceCache>,
    ) -> Result<Option<Self>> {
        if self.unverified_physical_store {
            return Ok(None);
        }
        let self_admitted = self
            .store
            .as_ref()
            .is_some_and(|s| index_payload_budget(s.as_ref()).is_some());
        if self_admitted || index_payload_budget(store.as_ref()).is_some() {
            // Request-owned readers and the metadata they share may only be
            // reused under the same budget and unchanged physical mapping.
            let same_request = remapping.is_none()
                && self
                    .store
                    .as_ref()
                    .is_some_and(|s| s.is_same_storage_binding(store.as_ref()));
            return Ok(same_request.then(|| {
                let mut cloned = self.clone();
                cloned._live_owner = None;
                cloned
            }));
        }

        // Verified plugin idle snapshot rebind.
        if let Some(snap) = &self.snapshot {
            let Some(caller_id) = physical_store_identity(store.as_ref()) else {
                return Ok(None);
            };
            if caller_id != snap.physical_identity {
                return Ok(None);
            }
            let Some(physical) = snap.physical.upgrade() else {
                return Ok(None);
            };
            let phys_cache = index_cache.map(|cache| {
                cache.with_key_prefix(&format!(
                    "phys/{}/{}",
                    caller_id.store_id, caller_id.index_dir
                ))
            });
            let payload_cache = phys_cache
                .as_ref()
                .map(WeakLanceCache::from)
                .unwrap_or_else(|| self.payload_cache.clone());
            let mut partitions = Vec::with_capacity(snap.partitions.len());
            for (priority, snap_part) in snap.partitions.iter().enumerate() {
                let Some(phys_part) = physical.partitions.iter().find(|p| p.id == snap_part.id)
                else {
                    return Ok(None);
                };
                let part_store = store.with_io_priority(priority as u64);
                let part_cache = phys_cache
                    .as_ref()
                    .map(|cache| {
                        WeakLanceCache::from(
                            &cache.with_key_prefix(&format!("part-{}", snap_part.id)),
                        )
                    })
                    .unwrap_or_else(|| snap_part.part_cache.clone());
                let inverted_list = PostingListReader::from_physical_with_grouping(
                    part_store.clone(),
                    posting_file_path(phys_part.id),
                    phys_part.id,
                    phys_part.posting_file_metadata.clone(),
                    phys_part.has_position,
                    phys_part.has_impacts,
                    phys_part.max_score_includes_k1_plus_1,
                    phys_part.posting_tail_codec,
                    phys_part.block_size,
                    phys_part.positions_layout,
                    phys_part.modern_doc_id_validations.clone(),
                    phys_part.modern_postings_validated.clone(),
                    phys_part.modern_num_docs,
                    snap_part.grouping.snapshot_clone(),
                    snap_part.shared_v2_metadata.clone(),
                    part_cache.clone(),
                );
                let docs = PartitionDocuments::from_physical(
                    part_store.clone(),
                    phys_part.docs_path.clone(),
                    phys_part.id,
                    part_cache,
                    self.mapping_id,
                    phys_part.num_docs,
                    phys_part.coordinate_rank,
                    phys_part.persisted_total_tokens,
                    phys_part.quantized_scoring,
                    phys_part.identity_column,
                    remapping.clone(),
                    Some(snap_part.docs_shared.clone()),
                );
                partitions.push(Arc::new(InvertedPartition {
                    id: phys_part.id,
                    store: part_store,
                    tokens: phys_part.tokens.clone(),
                    inverted_list: Arc::new(inverted_list),
                    docs: PartitionDocumentStore::Modern(Arc::new(docs)),
                    token_set_format: phys_part.token_set_format,
                    #[cfg(test)]
                    is_same_position_union_eager: false,
                    #[cfg(test)]
                    member_split_probe: None,
                }));
            }
            return Ok(Some(Self {
                params: self.params.clone(),
                store: Some(store),
                tokenizer: self.tokenizer.clone(),
                token_set_format: self.token_set_format,
                format_version: self.format_version,
                partitions: Arc::new(partitions),
                corpus_stats: self.corpus_stats.clone(),
                prewarm_state: self.prewarm_state.clone(),
                document_projections_resident: self.document_projections_resident.clone(),
                deleted_fragments: self.deleted_fragments.clone(),
                allowed_rows: self.allowed_rows.clone(),
                results_are_row_addresses: self.results_are_row_addresses,
                identities_are_row_addresses: self.identities_are_row_addresses,
                _admitted_settings: None,
                _live_owner: None,
                physical_handle: Some(physical),
                physical_key: Some(snap.physical_key.clone()),
                physical_identity: Some(snap.physical_identity.clone()),
                unverified_physical_store: false,
                payload_cache,
                mapping_id: self.mapping_id,
                snapshot: None,
            }));
        }

        if self.is_legacy() || self.partitions.iter().any(|part| part.is_legacy()) {
            return Ok(None);
        }

        // Live verified plugin handle rebind: enforce physical store identity match.
        let phys_cache = if let Some(old_id) = &self.physical_identity {
            let Some(caller_id) = physical_store_identity(store.as_ref()) else {
                return Ok(None);
            };
            if caller_id != *old_id {
                return Ok(None);
            }
            index_cache.map(|cache| {
                cache.with_key_prefix(&format!(
                    "phys/{}/{}",
                    caller_id.store_id, caller_id.index_dir
                ))
            })
        } else {
            None
        };
        let payload_cache = phys_cache
            .as_ref()
            .map(WeakLanceCache::from)
            .unwrap_or_else(|| self.payload_cache.clone());

        let mut partitions = Vec::with_capacity(self.partitions.len());
        for (priority, part) in self.partitions.iter().enumerate() {
            let store = store.with_io_priority(priority as u64);
            let Some(docs) = part.docs.modern() else {
                return Err(Error::internal("modern FTS partition has legacy documents"));
            };
            let part_cache = match (&phys_cache, index_cache) {
                (Some(phys), _) => Some(phys.with_key_prefix(format!("part-{}", part.id).as_str())),
                (None, Some(cache)) => {
                    Some(cache.with_key_prefix(format!("part-{}", part.id).as_str()))
                }
                (None, None) => None,
            };
            partitions.push(Arc::new(InvertedPartition {
                id: part.id,
                store: store.clone(),
                tokens: part.tokens.clone(),
                inverted_list: Arc::new(part.inverted_list.with_store_and_cache(
                    store.clone(),
                    posting_file_path(part.id),
                    part_cache.as_ref(),
                )?),
                docs: PartitionDocumentStore::Modern(Arc::new(docs.with_store_and_cache(
                    store,
                    remapping.clone(),
                    part_cache.as_ref(),
                ))),
                token_set_format: part.token_set_format,
                #[cfg(test)]
                is_same_position_union_eager: false,
                #[cfg(test)]
                member_split_probe: None,
            }));
        }
        Ok(Some(Self {
            params: self.params.clone(),
            store: Some(store),
            tokenizer: self.tokenizer.clone(),
            token_set_format: self.token_set_format,
            format_version: self.format_version,
            partitions: Arc::new(partitions),
            corpus_stats: self.corpus_stats.clone(),
            prewarm_state: self.prewarm_state.clone(),
            document_projections_resident: self.document_projections_resident.clone(),
            deleted_fragments: self.deleted_fragments.clone(),
            allowed_rows: self.allowed_rows.clone(),
            results_are_row_addresses: self.results_are_row_addresses,
            identities_are_row_addresses: self.identities_are_row_addresses,
            _admitted_settings: self._admitted_settings.clone(),
            _live_owner: None,
            physical_handle: self.physical_handle.clone(),
            physical_key: self.physical_key.clone(),
            physical_identity: self.physical_identity.clone(),
            unverified_physical_store: false,
            payload_cache,
            mapping_id: self.mapping_id,
            snapshot: None,
        }))
    }

    async fn load_legacy_index(
        store: Arc<dyn IndexStore>,
        token_reader: Arc<dyn IndexReader>,
        frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,
        index_cache: &LanceCache,
        dict_budget: Option<Arc<DictionaryOpenBudget>>,
    ) -> Result<Arc<Self>> {
        log::warn!("loading legacy FTS index");
        let token_uncompressed =
            crate::scalar::lance_format::opened_index_file_uncompressed_bound_bytes(
                store.as_ref(),
                TOKENS_FILE,
            );
        let tokens_fut = lance_core::utils::tokio::spawn(async move {
            let tokenizer = token_reader
                .schema()
                .metadata
                .get("tokenizer")
                .map(|s| serde_json::from_str::<InvertedIndexParams>(s))
                .transpose()?
                .unwrap_or_default();
            let tokens = TokenSet::load_with_budget(
                token_reader,
                TokenSetFormat::Arrow,
                dict_budget.as_ref(),
                token_uncompressed,
            )
            .await?;
            Result::Ok((tokenizer, tokens))
        });
        let invert_list_fut = lance_core::utils::tokio::spawn({
            let store = store.clone();
            let index_cache_clone = index_cache.clone();
            async move {
                let invert_list_reader = store.open_index_file(INVERT_LIST_FILE).await?;
                let invert_list =
                    PostingListReader::try_new(invert_list_reader, &index_cache_clone).await?;
                Result::Ok(Arc::new(invert_list))
            }
        });
        let docs_fut = lance_core::utils::tokio::spawn({
            let store = store.clone();
            async move {
                let docs_reader = store.open_index_file(DOCS_FILE).await?;
                let docs = DocSet::load(docs_reader, true, frag_reuse_index).await?;
                Result::Ok(docs)
            }
        });

        let ((tokenizer_config, tokens), inverted_list, docs) = if remap_budget::active() {
            let (tokens, inverted_list, docs) = tokio::join!(tokens_fut, invert_list_fut, docs_fut);
            (
                tokens?.map_err(remap_budget::terminal)?,
                inverted_list??,
                docs??,
            )
        } else {
            (
                tokens_fut.await??,
                invert_list_fut.await??,
                docs_fut.await??,
            )
        };

        let tokenizer = tokenizer_config.build_for_unpartitioned_index()?;

        Ok(Arc::new(Self {
            params: Arc::new(tokenizer_config),
            store: Some(store.clone()),
            tokenizer: Arc::from(tokenizer),
            token_set_format: TokenSetFormat::Arrow,
            format_version: InvertedListFormatVersion::V1,
            partitions: Arc::new(vec![Arc::new(InvertedPartition {
                id: 0,
                store,
                tokens: Arc::new(tokens),
                inverted_list,
                docs: PartitionDocumentStore::Legacy(Arc::new(docs)),
                token_set_format: TokenSetFormat::Arrow,
                #[cfg(test)]
                is_same_position_union_eager: false,
                #[cfg(test)]
                member_split_probe: None,
            })]),
            corpus_stats: Arc::new(OnceCell::new()),
            prewarm_state: Arc::new(Mutex::new(InvertedPrewarmState::default())),
            document_projections_resident: Arc::new(AtomicBool::new(false)),
            deleted_fragments: Arc::new(RoaringBitmap::new()),
            allowed_rows: None,
            _admitted_settings: None,
            _live_owner: None,
            physical_handle: None,
            physical_key: None,
            physical_identity: None,
            unverified_physical_store: false,
            payload_cache: WeakLanceCache::from(index_cache),
            mapping_id: Uuid::new_v4(),
            snapshot: None,
            // This ancient (pre-partitioned, no `metadata.lance`) format
            // predates the row-address-domain migration entirely.
            results_are_row_addresses: false,
            identities_are_row_addresses: false,
        }))
    }

    /// Additive sibling of [`Self::load_legacy_index`] for mappings that
    /// require asynchronous batch row-ID translation.
    async fn load_legacy_index_with_remapping(
        store: Arc<dyn IndexStore>,
        token_reader: Arc<dyn IndexReader>,
        remapping: Option<Arc<dyn BatchRowIdRemapper>>,
        index_cache: &LanceCache,
        dict_budget: Option<Arc<DictionaryOpenBudget>>,
    ) -> Result<Arc<Self>> {
        log::warn!("loading legacy FTS index");
        let token_uncompressed =
            crate::scalar::lance_format::opened_index_file_uncompressed_bound_bytes(
                store.as_ref(),
                TOKENS_FILE,
            );
        let tokens_fut = lance_core::utils::tokio::spawn(async move {
            let tokenizer = token_reader
                .schema()
                .metadata
                .get("tokenizer")
                .map(|s| serde_json::from_str::<InvertedIndexParams>(s))
                .transpose()?
                .unwrap_or_default();
            let tokens = TokenSet::load_with_budget(
                token_reader,
                TokenSetFormat::Arrow,
                dict_budget.as_ref(),
                token_uncompressed,
            )
            .await?;
            Result::Ok((tokenizer, tokens))
        });
        let invert_list_fut = lance_core::utils::tokio::spawn({
            let store = store.clone();
            let index_cache_clone = index_cache.clone();
            async move {
                let invert_list_reader = store.open_index_file(INVERT_LIST_FILE).await?;
                let invert_list =
                    PostingListReader::try_new(invert_list_reader, &index_cache_clone).await?;
                Result::Ok(Arc::new(invert_list))
            }
        });
        let docs_fut = lance_core::utils::tokio::spawn({
            let store = store.clone();
            async move {
                let docs_reader = store.open_index_file(DOCS_FILE).await?;
                let docs = DocSet::load_with_remapping(docs_reader, true, remapping).await?;
                Result::Ok(docs)
            }
        });

        let ((tokenizer_config, tokens), inverted_list, docs) = if remap_budget::active() {
            let (tokens, inverted_list, docs) = tokio::join!(tokens_fut, invert_list_fut, docs_fut);
            (
                tokens?.map_err(remap_budget::terminal)?,
                inverted_list??,
                docs??,
            )
        } else {
            (
                tokens_fut.await??,
                invert_list_fut.await??,
                docs_fut.await??,
            )
        };

        let tokenizer = tokenizer_config.build_for_unpartitioned_index()?;

        Ok(Arc::new(Self {
            params: Arc::new(tokenizer_config),
            store: Some(store.clone()),
            tokenizer: Arc::from(tokenizer),
            token_set_format: TokenSetFormat::Arrow,
            format_version: InvertedListFormatVersion::V1,
            partitions: Arc::new(vec![Arc::new(InvertedPartition {
                id: 0,
                store,
                tokens: tokens.into(),
                inverted_list,
                docs: PartitionDocumentStore::Legacy(Arc::new(docs)),
                token_set_format: TokenSetFormat::Arrow,
                #[cfg(test)]
                is_same_position_union_eager: false,
                #[cfg(test)]
                member_split_probe: None,
            })]),
            corpus_stats: Arc::new(OnceCell::new()),
            prewarm_state: Arc::new(Mutex::new(InvertedPrewarmState::default())),
            document_projections_resident: Arc::new(AtomicBool::new(false)),
            deleted_fragments: Arc::new(RoaringBitmap::new()),
            allowed_rows: None,
            _admitted_settings: None,
            _live_owner: None,
            physical_handle: None,
            physical_key: None,
            physical_identity: None,
            unverified_physical_store: false,
            payload_cache: WeakLanceCache::from(index_cache),
            mapping_id: Uuid::new_v4(),
            snapshot: None,
            // This ancient (pre-partitioned, no `metadata.lance`) format
            // predates the row-address-domain migration entirely.
            results_are_row_addresses: false,
            identities_are_row_addresses: false,
        }))
    }

    pub fn is_legacy(&self) -> bool {
        self.partitions.len() == 1 && self.partitions[0].docs.legacy().is_some()
    }

    /// Returns whether bounded WAND results can certify exact global top-k membership.
    ///
    /// The certificate requires a modern index whose every physical partition
    /// contains impact metadata. Modern postings without impacts can prune with
    /// partition-local scores before applying a corpus-wide scorer, so their
    /// bounded candidate set cannot establish global exactness.
    pub fn supports_wand_exactness_certificate(&self) -> bool {
        !self.is_legacy()
            && self.snapshot.is_none()
            && self
                .partitions
                .iter()
                .all(|partition| partition.inverted_list.has_impacts)
    }

    /// Read only the index's [`InvertedIndexParams`],
    /// Contains more complete info than manifest's lossy `InvertedIndexDetails`.
    pub async fn load_params(store: &dyn IndexStore) -> Result<InvertedIndexParams> {
        Ok(Self::load_params_with_metadata(store).await?.0)
    }

    /// Recover training parameters without opening the index's partitions.
    ///
    /// Reads the tokenizer parameters and physical posting format from the
    /// index files. `document_granularity` must come from the segment's manifest
    /// details, since it is not stored in the tokenizer parameters. Build-time
    /// resource settings such as worker counts and memory limits are not retained.
    ///
    /// ```
    /// use lance_index::scalar::{IndexStore, inverted::{DocumentGranularity, InvertedIndex}};
    /// # async fn example(store: &dyn IndexStore) -> lance_core::Result<()> {
    /// let params = InvertedIndex::load_training_params(store, DocumentGranularity::Row).await?;
    /// assert_eq!(params.index_type, "inverted");
    /// # Ok(())
    /// # }
    /// ```
    pub async fn load_training_params(
        store: &dyn IndexStore,
        document_granularity: DocumentGranularity,
    ) -> Result<ScalarIndexParams> {
        Self::to_scalar_params(
            Self::load_inverted_training_params(store, document_granularity).await?,
        )
    }

    /// Read the typed configuration needed to rebuild a segment.
    /// The manifest supplies the document boundary. The physical metadata supplies the
    /// tokenizer and posting format, even when the merge retains no postings.
    ///
    /// ```
    /// use lance_index::scalar::{IndexStore, inverted::{DocumentGranularity, InvertedIndex}};
    /// # async fn example(store: &dyn IndexStore) -> lance_core::Result<()> {
    /// let params = InvertedIndex::load_inverted_training_params(store, DocumentGranularity::Row).await?;
    /// assert_eq!(params.get_document_granularity(), DocumentGranularity::Row);
    /// # Ok(())
    /// # }
    /// ```
    pub async fn load_inverted_training_params(
        store: &dyn IndexStore,
        document_granularity: DocumentGranularity,
    ) -> Result<InvertedIndexParams> {
        let (params, metadata_reader) = Self::load_params_with_metadata(store).await?;
        let format_version = match metadata_reader {
            Some(reader) => parse_format_version_from_metadata(&reader.schema().metadata)?,
            None => InvertedListFormatVersion::V1,
        };
        Ok(Self::params_for_training(
            params.document_granularity(document_granularity),
            format_version,
        ))
    }

    fn params_for_training(
        mut params: InvertedIndexParams,
        format_version: InvertedListFormatVersion,
    ) -> InvertedIndexParams {
        if params.base_tokenizer.is_empty() {
            // Empty tokenizer metadata only appears in legacy simple-tokenizer indices.
            params.base_tokenizer = "simple".to_string();
        }
        params.format_version(format_version)
    }

    fn to_scalar_params(params: InvertedIndexParams) -> Result<ScalarIndexParams> {
        Ok(ScalarIndexParams {
            index_type: BuiltinIndexType::Inverted.as_str().to_string(),
            params: Some(params.to_training_json()?.to_string()),
        })
    }

    async fn load_params_with_metadata(
        store: &dyn IndexStore,
    ) -> Result<(InvertedIndexParams, Option<Arc<dyn IndexReader>>)> {
        match store.open_index_file(METADATA_FILE).await {
            Ok(reader) => {
                let schema = reader.schema();
                let params = schema
                    .metadata
                    .get("params")
                    .ok_or(Error::index("params not found in metadata".to_owned()))?;
                Ok((
                    serde_json::from_str::<InvertedIndexParams>(params)?,
                    Some(reader),
                ))
            }
            Err(metadata_error) => {
                // Legacy format: params live in the tokens file (see
                // `load_legacy_index`). Some S3 configurations return 403 for
                // a missing object, so the readable legacy file is the
                // authoritative format probe.
                let Ok(reader) = store.open_index_file(TOKENS_FILE).await else {
                    return Err(metadata_error);
                };
                let params = reader
                    .schema()
                    .metadata
                    .get("tokenizer")
                    .map(|s| serde_json::from_str::<InvertedIndexParams>(s))
                    .transpose()?
                    .unwrap_or_default();
                Ok((params, None))
            }
        }
    }

    /// Load a segment whose `docs.lance` identity column holds physical row
    /// addresses -- what every build from [`INVERTED_ROW_ADDR_DOMAIN_VERSION`]
    /// onward writes.
    ///
    /// For a segment persisted before that version, whose identity column holds
    /// row ids instead, chain [`InvertedIndexLoad::in_legacy_row_id_domain`]
    /// before awaiting.
    fn select_requested_partitions(
        available: Vec<u64>,
        requested: Option<Arc<[u64]>>,
    ) -> Result<Vec<u64>> {
        let Some(requested) = requested else {
            return Ok(available);
        };
        if requested.is_empty() {
            return Err(Error::invalid_input(
                "partition-scoped FTS load requires at least one partition ID".to_string(),
            ));
        }
        if requested.len() == 1 {
            let part_id = requested[0];
            if !available.contains(&part_id) {
                return Err(Error::invalid_input(format!(
                    "requested FTS partition {part_id} does not exist in segment metadata"
                )));
            }
            return Ok(vec![part_id]);
        }
        let available_set: HashSet<u64> = available.into_iter().collect();
        let mut selected = requested.to_vec();
        selected.sort_unstable();
        selected.dedup();
        for &part_id in &selected {
            if !available_set.contains(&part_id) {
                return Err(Error::invalid_input(format!(
                    "requested FTS partition {part_id} does not exist in segment metadata"
                )));
            }
        }
        Ok(selected)
    }

    /// Resolve a `metadata.lance` open failure by probing root `tokens.lance`
    /// (matching `load_params_with_metadata` for S3 buckets without
    /// `s3:ListBucket` that return 403 for a missing object).
    ///
    /// Returns `Ok(token_reader)` only when a readable legacy root `tokens.lance`
    /// is confirmed for an unscoped load.
    async fn resolve_legacy_fallback_after_metadata_error(
        store: &dyn IndexStore,
        metadata_error: Error,
        requested_partitions: Option<&Arc<[u64]>>,
    ) -> Result<Arc<dyn IndexReader>> {
        if requested_partitions.is_some() && metadata_error.is_not_found() {
            return Err(Error::invalid_input(format!(
                "partition-scoped FTS load requires partitioned metadata.lance: {metadata_error}"
            )));
        }
        match store.open_index_file(TOKENS_FILE).await {
            Ok(token_reader) => {
                if requested_partitions.is_some() {
                    return Err(Error::invalid_input(format!(
                        "partition-scoped FTS load requires partitioned metadata.lance: {metadata_error}"
                    )));
                }
                Ok(token_reader)
            }
            Err(token_error) => {
                if metadata_error.is_not_found() && !token_error.is_not_found() {
                    return Err(token_error);
                }
                Err(metadata_error)
            }
        }
    }

    pub fn load(
        store: Arc<dyn IndexStore>,
        frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,
        index_cache: &LanceCache,
    ) -> InvertedIndexLoad<'_> {
        InvertedIndexLoad {
            store,
            remapping: InvertedLoadRemapping::RowId(frag_reuse_index),
            index_cache,
            results_are_row_addresses: true,
            row_ids_are_addresses: false,
            partition_ids: None,
            use_physical_cache: false,
        }
    }

    /// Strict dictionary open budget enforced only on uncached
    /// (`index_cache.capacity_bytes() == Some(0)`, e.g. maintenance remap)
    /// non-admitted FTS opens inside a Linux cgroup, leaving normal cached
    /// foreground queries governed by their existing `LanceCache` / payload
    /// budget admission.
    pub(crate) fn open_dictionary_budget_bytes(
        cgroup_limit: Option<u64>,
        index_cache: &LanceCache,
    ) -> Option<usize> {
        if index_cache.capacity_bytes() != Some(0) {
            return None;
        }
        let limit = cgroup_limit?;
        let budget = (limit / 2).max(1);
        Some(usize::try_from(budget).unwrap_or(usize::MAX))
    }

    async fn preflight_dictionary_open_budget(
        store: &dyn IndexStore,
        partitions: &[u64],
        budget_bytes: usize,
        constrained_cgroup: bool,
    ) -> Result<usize> {
        let mut total_known_token_bytes = 0usize;
        let mut all_sizes_known = partitions.len() <= 1;
        if partitions.len() > 1
            && let Ok(files) = store.list_files_with_sizes().await
        {
            let sizes: HashMap<String, u64> =
                files.into_iter().map(|f| (f.path, f.size_bytes)).collect();
            let mut found = 0usize;
            for &id in partitions {
                if let Some(&sz) = sizes.get(&token_file_path(id)) {
                    total_known_token_bytes = total_known_token_bytes
                        .saturating_add(usize::try_from(sz).unwrap_or(usize::MAX));
                    found += 1;
                }
            }
            all_sizes_known = found == partitions.len();
            if total_known_token_bytes > budget_bytes {
                return Err(remap_budget::terminal_refusal(format!(
                    "FTS index open dictionaries require at least {total_known_token_bytes} bytes \
                     across {} partitions, exceeding strict dictionary budget of \
                     {budget_bytes} bytes",
                    partitions.len()
                )));
            }
        }
        // Load partitions sequentially under constrained cgroups, when any
        // token file size is unknown, or when concurrent transient decode
        // spikes could exceed the budget.
        let concurrency = if remap_budget::serial_open()
            || constrained_cgroup
            || !all_sizes_known
            || (partitions.len() > 1 && total_known_token_bytes.saturating_mul(2) > budget_bytes)
        {
            1
        } else {
            store.io_parallelism().max(1)
        };
        Ok(concurrency.min(partitions.len().max(1)))
    }

    #[cfg(test)]
    pub(crate) async fn load_with_dictionary_budget_for_test(
        store: Arc<dyn IndexStore>,
        index_cache: &LanceCache,
        dict_budget_bytes: usize,
        constrained_cgroup: bool,
    ) -> Result<Arc<Self>> {
        Self::load_in_domain_impl_with_dict_budget(
            store,
            None,
            false,
            index_cache,
            true,
            false,
            None,
            false,
            Some((dict_budget_bytes, constrained_cgroup)),
        )
        .await
    }

    /// Additive sibling of [`Self::load`] for mappings that require
    /// asynchronous batch row-ID translation. Carries the same domain default
    /// and the same [`InvertedIndexLoad::in_legacy_row_id_domain`] opt-out.
    pub(crate) fn load_with_remapping(
        store: Arc<dyn IndexStore>,
        remapping: Option<Arc<dyn BatchRowIdRemapper>>,
        index_cache: &LanceCache,
    ) -> InvertedIndexLoad<'_> {
        InvertedIndexLoad {
            store,
            remapping: InvertedLoadRemapping::Batch(remapping),
            index_cache,
            results_are_row_addresses: true,
            row_ids_are_addresses: false,
            partition_ids: None,
            use_physical_cache: false,
        }
    }

    fn normalize_requested_partitions(requested: Option<Arc<[u64]>>) -> Result<Option<Arc<[u64]>>> {
        let Some(requested) = requested else {
            return Ok(None);
        };
        if requested.is_empty() {
            return Err(Error::invalid_input(
                "partition-scoped FTS load requires at least one partition ID".to_string(),
            ));
        }
        let mut selected = requested.to_vec();
        selected.sort_unstable();
        selected.dedup();
        Ok(Some(selected.into()))
    }

    async fn load_physical_inverted_index(
        store: &Arc<dyn IndexStore>,
        phys_cache: &LanceCache,
        results_are_row_addresses: bool,
        requested_partitions: Option<Arc<[u64]>>,
        dict_budget_spec: Option<(usize, bool)>,
    ) -> Result<PhysicalInvertedIndex> {
        const PHYSICAL_LEGACY_UNPARTITIONED_SENTINEL: &str =
            "__lance_internal_fts_physical_legacy_unpartitioned__";
        const PHYSICAL_LEGACY_POSTING_SENTINEL: &str =
            "__lance_internal_fts_physical_legacy_posting__";

        let reader = match store.open_index_file(METADATA_FILE).await {
            Ok(reader) => reader,
            Err(metadata_error) => {
                // Resolve legacy unpartitioned vs real metadata error inside the
                // single-flight leader so Moka's `CloneableError` delivers the
                // exact concrete error to every coalesced waiter without retrying
                // `metadata.lance` or leaking sentinels, and only returns the
                // legacy sentinel when `TOKENS_FILE` actually exists.
                Self::resolve_legacy_fallback_after_metadata_error(
                    store.as_ref(),
                    metadata_error,
                    requested_partitions.as_ref(),
                )
                .await?;
                return Err(Error::not_supported(PHYSICAL_LEGACY_UNPARTITIONED_SENTINEL));
            }
        };
        let IndexOpenSettings {
            mut params,
            partitions,
            token_set_format,
            format_version,
            ..
        } = Self::read_open_settings(reader.as_ref(), store.as_ref(), requested_partitions)?;
        let deleted_fragments = Self::read_deleted_fragments(reader.as_ref(), false).await?;

        let dict_budget = dict_budget_spec
            .map(|(limit, constrained)| (DictionaryOpenBudget::new(limit), constrained));
        let load_concurrency = match &dict_budget {
            Some((budget, constrained)) => {
                Self::preflight_dictionary_open_budget(
                    store.as_ref(),
                    &partitions,
                    budget.limit_bytes(),
                    *constrained,
                )
                .await?
            }
            None => store.io_parallelism(),
        };
        let budget_arc = dict_budget.as_ref().map(|(b, _)| b.clone());

        let part_futs = partitions.into_iter().enumerate().map(|(priority, id)| {
            let part_store = store.with_io_priority(priority as u64);
            let part_cache = phys_cache.with_key_prefix(&format!("part-{id}"));
            let budget_clone = budget_arc.clone();
            async move {
                let token_path = token_file_path(id);
                let posting_path = posting_file_path(id);
                let docs_path = doc_file_path(id);
                let (tokens, posting_reader, docs_reader) = tokio::try_join!(
                    TokenSet::load_partition_dictionary_with_budget(
                        &part_cache,
                        part_store.as_ref(),
                        &token_path,
                        token_set_format,
                        budget_clone.as_ref(),
                    ),
                    part_store.open_index_file(&posting_path),
                    part_store.open_index_file(&docs_path),
                )?;
                let Some(v2) =
                    PostingListReader::parse_v2_file_descriptor(posting_reader.as_ref())?
                else {
                    return Err(Error::not_supported(PHYSICAL_LEGACY_POSTING_SENTINEL));
                };
                let docs_meta =
                    PartitionDocuments::parse_file_metadata(docs_reader.as_ref(), &docs_path)?;
                let num_rows = v2.metadata.num_rows;
                let modern_doc_id_validations = Some(
                    (0..num_rows)
                        .map(|_| AtomicBool::new(false))
                        .collect::<Vec<_>>()
                        .into(),
                );
                Result::Ok(PhysicalInvertedPartition {
                    id,
                    tokens,
                    token_set_format,
                    posting_file_metadata: v2.metadata,
                    has_position: v2.has_position,
                    has_impacts: v2.has_impacts,
                    max_score_includes_k1_plus_1: v2.max_score_includes_k1_plus_1,
                    posting_tail_codec: v2.posting_tail_codec,
                    block_size: v2.block_size,
                    positions_layout: v2.positions_layout,
                    modern_doc_id_validations,
                    modern_postings_validated: Arc::new(AtomicBool::new(false)),
                    modern_num_docs: Some(docs_meta.num_docs),
                    docs_path,
                    num_docs: docs_meta.num_docs,
                    coordinate_rank: docs_meta.coordinate_rank,
                    persisted_total_tokens: docs_meta.persisted_total_tokens,
                    quantized_scoring: v2.block_size == MAX_POSTING_BLOCK_SIZE,
                    identity_column: docs_meta.identity_column,
                })
            }
        });
        let mut phys_partitions = stream::iter(part_futs)
            .buffer_unordered(load_concurrency)
            .try_collect::<Vec<_>>()
            .await?;
        phys_partitions.sort_by_key(|part| part.id);

        let coordinate_rank = phys_partitions
            .first()
            .map(|part| part.coordinate_rank)
            .unwrap_or(0);
        if phys_partitions
            .iter()
            .any(|part| part.coordinate_rank != coordinate_rank)
        {
            return Err(Error::index(
                "FTS partitions have inconsistent document coordinate ranks".to_string(),
            ));
        }
        params.document_granularity = if coordinate_rank == 0 {
            DocumentGranularity::Row
        } else {
            DocumentGranularity::ListElement
        };

        let expected_col = if results_are_row_addresses {
            ROW_ADDR
        } else {
            ROW_ID
        };
        for part in &phys_partitions {
            if part.identity_column != expected_col {
                return Err(Error::index(format!(
                    "FTS partition {} stores its document identities under `{}`, but this \
                     segment is declared in the {} domain, whose column is `{expected_col}`",
                    part.id,
                    part.identity_column,
                    if results_are_row_addresses {
                        "row-address"
                    } else {
                        "row-id"
                    },
                )));
            }
        }

        let tokenizer = params.build()?;
        Ok(PhysicalInvertedIndex {
            params: Arc::new(params),
            tokenizer: Arc::from(tokenizer),
            token_set_format,
            format_version,
            partitions: phys_partitions,
            corpus_stats: Arc::new(OnceCell::new()),
            deleted_fragments: Arc::new(deleted_fragments),
            results_are_row_addresses,
        })
    }

    #[allow(clippy::too_many_arguments)]
    async fn build_live_from_physical(
        store: Arc<dyn IndexStore>,
        physical: Arc<PhysicalInvertedIndex>,
        physical_key: FtsPhysicalIndexCacheKey,
        physical_identity: PhysicalStoreIdentity,
        phys_cache: &LanceCache,
        remapping: Option<DocumentRemapping>,
        identities_are_row_addresses: bool,
        requested_partitions: Option<&[u64]>,
    ) -> Result<Arc<Self>> {
        let selected_parts: Vec<&PhysicalInvertedPartition> = match requested_partitions {
            Some(ids) => {
                let mut selected = Vec::with_capacity(ids.len());
                for &part_id in ids {
                    let Some(part) = physical.partitions.iter().find(|p| p.id == part_id) else {
                        return Err(Error::invalid_input(format!(
                            "requested FTS partition {part_id} does not exist in segment metadata"
                        )));
                    };
                    selected.push(part);
                }
                selected
            }
            None => physical.partitions.iter().collect(),
        };

        let mapping_id = Uuid::new_v4();
        let part_futs = selected_parts
            .into_iter()
            .enumerate()
            .map(|(priority, phys_part)| {
                let part_store = store.with_io_priority(priority as u64);
                let part_cache = phys_cache.with_key_prefix(&format!("part-{}", phys_part.id));
                let remapping = remapping.clone();
                async move {
                    let inverted_list = PostingListReader::from_physical(
                        part_store.clone(),
                        posting_file_path(phys_part.id),
                        phys_part.id,
                        phys_part.posting_file_metadata.clone(),
                        phys_part.has_position,
                        phys_part.has_impacts,
                        phys_part.max_score_includes_k1_plus_1,
                        phys_part.posting_tail_codec,
                        phys_part.block_size,
                        phys_part.positions_layout,
                        phys_part.modern_doc_id_validations.clone(),
                        phys_part.modern_postings_validated.clone(),
                        phys_part.modern_num_docs,
                        None,
                        None,
                        &part_cache,
                    )
                    .await?;
                    let docs = PartitionDocuments::from_physical(
                        part_store.clone(),
                        phys_part.docs_path.clone(),
                        phys_part.id,
                        WeakLanceCache::from(&part_cache),
                        mapping_id,
                        phys_part.num_docs,
                        phys_part.coordinate_rank,
                        phys_part.persisted_total_tokens,
                        phys_part.quantized_scoring,
                        phys_part.identity_column,
                        remapping,
                        None,
                    );
                    docs.prebind_from_cache_async().await;
                    Result::Ok(Arc::new(InvertedPartition {
                        id: phys_part.id,
                        store: part_store,
                        tokens: phys_part.tokens.clone(),
                        inverted_list: Arc::new(inverted_list),
                        docs: PartitionDocumentStore::Modern(Arc::new(docs)),
                        token_set_format: phys_part.token_set_format,
                        #[cfg(test)]
                        is_same_position_union_eager: false,
                        #[cfg(test)]
                        member_split_probe: None,
                    }))
                }
            });
        let partitions = futures::future::try_join_all(part_futs).await?;

        // Subset sliced from a whole-segment handle uses its own `corpus_stats`
        // so it never shares whole-segment totals with a partition subset.
        let corpus_stats = if requested_partitions.is_some() && physical_key.partition_ids.is_none()
        {
            Arc::new(OnceCell::new())
        } else {
            physical.corpus_stats.clone()
        };

        Ok(Arc::new(Self {
            params: physical.params.clone(),
            store: Some(store),
            tokenizer: physical.tokenizer.clone(),
            token_set_format: physical.token_set_format,
            format_version: physical.format_version,
            partitions: Arc::new(partitions),
            corpus_stats,
            prewarm_state: Arc::new(Mutex::new(InvertedPrewarmState::default())),
            document_projections_resident: Arc::new(AtomicBool::new(false)),
            deleted_fragments: physical.deleted_fragments.clone(),
            allowed_rows: None,
            results_are_row_addresses: physical.results_are_row_addresses,
            identities_are_row_addresses,
            _admitted_settings: None,
            _live_owner: None,
            physical_handle: Some(physical),
            physical_key: Some(physical_key),
            physical_identity: Some(physical_identity),
            unverified_physical_store: false,
            payload_cache: WeakLanceCache::from(phys_cache),
            mapping_id,
            snapshot: None,
        }))
    }

    #[allow(clippy::too_many_arguments)]
    async fn load_in_domain_impl(
        store: Arc<dyn IndexStore>,
        remapping: Option<DocumentRemapping>,
        is_batch_entry: bool,
        index_cache: &LanceCache,
        results_are_row_addresses: bool,
        row_ids_are_addresses: bool,
        requested_partitions: Option<Arc<[u64]>>,
        use_physical_cache: bool,
    ) -> Result<Arc<Self>>
    where
        Self: Sized,
    {
        let cgroup_limit = lance_core::memory::cgroup_memory_limit_bytes();
        let dict_budget_spec =
            Self::open_dictionary_budget_bytes(cgroup_limit, index_cache).map(|budget| {
                (
                    budget,
                    lance_core::memory::constrained_cgroup_limit_bytes(cgroup_limit).is_some(),
                )
            });
        Self::load_in_domain_impl_with_dict_budget(
            store,
            remapping,
            is_batch_entry,
            index_cache,
            results_are_row_addresses,
            row_ids_are_addresses,
            requested_partitions,
            use_physical_cache,
            dict_budget_spec,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn load_in_domain_impl_with_dict_budget(
        store: Arc<dyn IndexStore>,
        remapping: Option<DocumentRemapping>,
        is_batch_entry: bool,
        index_cache: &LanceCache,
        results_are_row_addresses: bool,
        row_ids_are_addresses: bool,
        requested_partitions: Option<Arc<[u64]>>,
        use_physical_cache: bool,
        dict_budget_spec: Option<(usize, bool)>,
    ) -> Result<Arc<Self>>
    where
        Self: Sized,
    {
        if is_batch_entry {
            lance_index_core::remapping::check_batch_remapping_entry()?;
        }
        // Remap uses the direct loader's strict reservations for dictionaries
        // and posting validation. Serving can reuse physical cache handles.
        let use_physical_cache = use_physical_cache && !remap_budget::active();
        let admitted = index_payload_budget(store.as_ref()).is_some();
        let identities_are_row_addresses =
            results_are_row_addresses || (row_ids_are_addresses && remapping.is_none());
        if admitted && (!identities_are_row_addresses || remapping.is_some()) {
            return Err(Error::backpressure(
                "admitted FTS search requires the native address domain without remapping",
            ));
        }

        // Case D: Verified plugin load -> unconditional `phys/{store_id}/{index_dir}`
        // namespace (independent of current cache capacity, safe across
        // QuickCache::set_capacity(0 -> N)) + `FtsPhysicalIndexCacheKey`.
        if use_physical_cache
            && !admitted
            && let Some(identity) = physical_store_identity(store.as_ref())
        {
            let normalized_requested = Self::normalize_requested_partitions(requested_partitions)?;
            let phys_cache = index_cache.with_key_prefix(&format!(
                "phys/{}/{}",
                identity.store_id, identity.index_dir
            ));
            let exact_key = FtsPhysicalIndexCacheKey {
                results_are_row_addresses,
                partition_ids: normalized_requested.clone(),
            };

            let mut cached_physical: Option<(
                Arc<PhysicalInvertedIndex>,
                FtsPhysicalIndexCacheKey,
            )> = None;
            if phys_cache.capacity_bytes() != Some(0) {
                if let Some(hit) = phys_cache.get_with_key(&exact_key).await {
                    cached_physical = Some((hit, exact_key.clone()));
                } else if normalized_requested.is_some() {
                    let whole_key = FtsPhysicalIndexCacheKey {
                        results_are_row_addresses,
                        partition_ids: None,
                    };
                    if let Some(whole) = phys_cache.get_with_key(&whole_key).await {
                        cached_physical = Some((whole, whole_key));
                    }
                }
            }

            if let Some((physical, physical_key)) = cached_physical {
                return Self::build_live_from_physical(
                    store,
                    physical,
                    physical_key,
                    identity,
                    &phys_cache,
                    remapping,
                    identities_are_row_addresses,
                    normalized_requested.as_deref(),
                )
                .await;
            }

            const PHYSICAL_LEGACY_UNPARTITIONED_SENTINEL: &str =
                "__lance_internal_fts_physical_legacy_unpartitioned__";
            const PHYSICAL_LEGACY_POSTING_SENTINEL: &str =
                "__lance_internal_fts_physical_legacy_posting__";

            let loaded = if phys_cache.capacity_bytes() != Some(0) {
                phys_cache
                    .get_or_insert_with_key(exact_key.clone(), || async {
                        Self::load_physical_inverted_index(
                            &store,
                            &phys_cache,
                            results_are_row_addresses,
                            normalized_requested.clone(),
                            None,
                        )
                        .await
                    })
                    .await
            } else {
                Self::load_physical_inverted_index(
                    &store,
                    &phys_cache,
                    results_are_row_addresses,
                    normalized_requested.clone(),
                    dict_budget_spec,
                )
                .await
                .map(Arc::new)
            };

            match loaded {
                Ok(physical) => {
                    return Self::build_live_from_physical(
                        store,
                        physical,
                        exact_key,
                        identity,
                        &phys_cache,
                        remapping,
                        identities_are_row_addresses,
                        normalized_requested.as_deref(),
                    )
                    .await;
                }
                Err(err)
                    if err
                        .to_string()
                        .contains(PHYSICAL_LEGACY_UNPARTITIONED_SENTINEL) =>
                {
                    let token_reader = store.open_index_file(TOKENS_FILE).await?;
                    let legacy_budget =
                        dict_budget_spec.map(|(limit, _)| DictionaryOpenBudget::new(limit));
                    return Self::load_legacy_for_remapping(
                        store,
                        token_reader,
                        remapping,
                        is_batch_entry,
                        &phys_cache,
                        legacy_budget,
                    )
                    .await;
                }
                Err(err) if err.to_string().contains(PHYSICAL_LEGACY_POSTING_SENTINEL) => {
                    // Fall through to the direct partitioned loader below with
                    // `phys_cache` so legacy non-V2 partitioned fixtures still load.
                    return Self::load_direct_partitioned(
                        store,
                        remapping,
                        is_batch_entry,
                        &phys_cache,
                        results_are_row_addresses,
                        identities_are_row_addresses,
                        normalized_requested,
                        admitted,
                        false,
                        dict_budget_spec,
                    )
                    .await;
                }
                Err(err) => return Err(err),
            }
        }

        // Case A (admitted), Case B (direct public load), or Case C (unverified plugin load).
        let unverified_physical_store =
            use_physical_cache && !admitted && physical_store_identity(store.as_ref()).is_none();
        let no_cache;
        let isolated_cache;
        let effective_cache = if admitted {
            no_cache = LanceCache::no_cache();
            &no_cache
        } else if unverified_physical_store {
            // Unconditional per-open prefix (independent of current cache capacity).
            isolated_cache = index_cache.with_key_prefix(&format!("unverified/{}", Uuid::new_v4()));
            &isolated_cache
        } else {
            index_cache
        };
        Self::load_direct_partitioned(
            store,
            remapping,
            is_batch_entry,
            effective_cache,
            results_are_row_addresses,
            identities_are_row_addresses,
            requested_partitions,
            admitted,
            unverified_physical_store,
            dict_budget_spec,
        )
        .await
    }

    async fn load_legacy_for_remapping(
        store: Arc<dyn IndexStore>,
        token_reader: Arc<dyn IndexReader>,
        remapping: Option<DocumentRemapping>,
        is_batch_entry: bool,
        index_cache: &LanceCache,
        dict_budget: Option<Arc<DictionaryOpenBudget>>,
    ) -> Result<Arc<Self>> {
        if is_batch_entry {
            if remapping.is_some() {
                return Err(Error::not_supported(
                    "a legacy-layout full-text index cannot be translated under a tagged \
                     fragment reuse history; rebuild the index to use it there",
                ));
            }
            Self::load_legacy_index_with_remapping(
                store,
                token_reader,
                None,
                index_cache,
                dict_budget,
            )
            .await
        } else {
            let sync_remapper = match remapping {
                Some(DocumentRemapping::Sync(remapper)) => Some(remapper),
                Some(DocumentRemapping::Batch(_)) => None,
                None => None,
            };
            Self::load_legacy_index(store, token_reader, sync_remapper, index_cache, dict_budget)
                .await
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn load_direct_partitioned(
        store: Arc<dyn IndexStore>,
        remapping: Option<DocumentRemapping>,
        is_batch_entry: bool,
        index_cache: &LanceCache,
        results_are_row_addresses: bool,
        identities_are_row_addresses: bool,
        requested_partitions: Option<Arc<[u64]>>,
        admitted: bool,
        unverified_physical_store: bool,
        dict_budget_spec: Option<(usize, bool)>,
    ) -> Result<Arc<Self>> {
        let dict_budget = if admitted {
            None
        } else {
            dict_budget_spec
                .map(|(limit, constrained)| (DictionaryOpenBudget::new(limit), constrained))
        };
        // for new index format, there is a metadata file and multiple partitions,
        // each partition is a separate index containing tokens, inverted list and docs.
        // for old index format, there is no metadata file, and it's just like a single partition
        match store.open_index_file(METADATA_FILE).await {
            Ok(reader) => {
                let IndexOpenSettings {
                    mut params,
                    partitions,
                    token_set_format,
                    format_version,
                    admission,
                } = Self::read_open_settings(
                    reader.as_ref(),
                    store.as_ref(),
                    requested_partitions,
                )?;
                let deleted_fragments =
                    Self::read_deleted_fragments(reader.as_ref(), admitted).await?;

                let load_concurrency = match &dict_budget {
                    Some((budget, constrained)) => {
                        Self::preflight_dictionary_open_budget(
                            store.as_ref(),
                            &partitions,
                            budget.limit_bytes(),
                            *constrained,
                        )
                        .await?
                    }
                    None => store.io_parallelism(),
                };
                if let Some((budget, _)) = &dict_budget {
                    budget.set_parallel_open(load_concurrency);
                }
                let budget_arc = dict_budget.as_ref().map(|(b, _)| b.clone());

                let format = token_set_format;
                let partitions = partitions.into_iter().enumerate().map(|(priority, id)| {
                    let store = store.with_io_priority(priority as u64);
                    let remapping = remapping.clone();
                    let index_cache_for_part =
                        index_cache.with_key_prefix(format!("part-{}", id).as_str());
                    let token_set_format = format;
                    let budget_clone = budget_arc.clone();
                    async move {
                        let partition = match remapping {
                            Some(DocumentRemapping::Batch(batch)) => {
                                InvertedPartition::load_with_remapping_and_dictionary_budget(
                                    store,
                                    id,
                                    Some(batch),
                                    &index_cache_for_part,
                                    token_set_format,
                                    budget_clone.as_ref(),
                                )
                                .await?
                            }
                            Some(DocumentRemapping::Sync(sync)) => {
                                InvertedPartition::load_with_dictionary_budget(
                                    store,
                                    id,
                                    Some(sync),
                                    &index_cache_for_part,
                                    token_set_format,
                                    budget_clone.as_ref(),
                                )
                                .await?
                            }
                            None => {
                                if is_batch_entry {
                                    InvertedPartition::load_with_remapping_and_dictionary_budget(
                                        store,
                                        id,
                                        None,
                                        &index_cache_for_part,
                                        token_set_format,
                                        budget_clone.as_ref(),
                                    )
                                    .await?
                                } else {
                                    InvertedPartition::load_with_dictionary_budget(
                                        store,
                                        id,
                                        None,
                                        &index_cache_for_part,
                                        token_set_format,
                                        budget_clone.as_ref(),
                                    )
                                    .await?
                                }
                            }
                        };
                        Result::Ok(Arc::new(partition))
                    }
                });
                let mut partitions = stream::iter(partitions)
                    .buffer_unordered(load_concurrency)
                    .try_collect::<Vec<_>>()
                    .await?;
                partitions.sort_by_key(|part| part.id());

                let coordinate_rank = partitions
                    .first()
                    .map(|partition| partition.docs.coordinate_rank())
                    .unwrap_or(0);
                if partitions
                    .iter()
                    .any(|partition| partition.docs.coordinate_rank() != coordinate_rank)
                {
                    return Err(Error::index(
                        "FTS partitions have inconsistent document coordinate ranks".to_string(),
                    ));
                }
                params.document_granularity = if coordinate_rank == 0 {
                    DocumentGranularity::Row
                } else {
                    DocumentGranularity::ListElement
                };

                Self::check_identity_domain(&partitions, results_are_row_addresses)?;

                let tokenizer = params.build()?;
                Ok(Arc::new(Self {
                    params: Arc::new(params),
                    store: Some(store),
                    tokenizer: Arc::from(tokenizer),
                    token_set_format,
                    format_version,
                    partitions: Arc::new(partitions),
                    corpus_stats: Arc::new(OnceCell::new()),
                    prewarm_state: Arc::new(Mutex::new(InvertedPrewarmState::default())),
                    document_projections_resident: Arc::new(AtomicBool::new(false)),
                    deleted_fragments: Arc::new(deleted_fragments),
                    allowed_rows: None,
                    results_are_row_addresses,
                    identities_are_row_addresses,
                    _admitted_settings: admission,
                    _live_owner: None,
                    physical_handle: None,
                    physical_key: None,
                    physical_identity: None,
                    unverified_physical_store,
                    payload_cache: WeakLanceCache::from(index_cache),
                    mapping_id: Uuid::new_v4(),
                    snapshot: None,
                }))
            }
            Err(metadata_error) if admitted => Err(metadata_error),
            Err(metadata_error) => {
                let token_reader = Self::resolve_legacy_fallback_after_metadata_error(
                    store.as_ref(),
                    metadata_error,
                    requested_partitions.as_ref(),
                )
                .await?;
                Self::load_legacy_for_remapping(
                    store,
                    token_reader,
                    remapping,
                    is_batch_entry,
                    index_cache,
                    dict_budget.map(|(b, _)| b),
                )
                .await
            }
        }
    }
}

#[async_trait]
impl Index for InvertedIndex {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_index(self: Arc<Self>) -> Arc<dyn Index> {
        self
    }

    fn statistics(&self) -> Result<serde_json::Value> {
        self.ensure_live()?;
        let num_tokens = self
            .partitions
            .iter()
            .map(|part| part.tokens.len())
            .sum::<usize>();
        let num_docs = self
            .partitions
            .iter()
            .map(|part| part.docs.len())
            .sum::<usize>();
        Ok(serde_json::json!({
            "params": self.params,
            "num_tokens": num_tokens,
            "num_docs": num_docs,
        }))
    }

    async fn prewarm(&self) -> Result<()> {
        self.prewarm_with_options(&FtsPrewarmOptions::default())
            .await
    }

    fn index_type(&self) -> crate::IndexType {
        crate::IndexType::Inverted
    }

    async fn calculate_included_frags(&self) -> Result<RoaringBitmap> {
        // The posting lists store row ids (trained with `with_row_id`), which
        // no longer identify a fragment once stable row ids are enabled; the
        // fragment bitmap recorded in the index metadata is authoritative.
        // Return not_supported like MinHash LSH rather than derive a wrong set
        // (`migrate_indices` handles the error without failing the commit).
        Err(Error::not_supported(
            "inverted indices do not recalculate fragment coverage from their files; \
             the fragment bitmap of the index metadata is authoritative"
                .to_string(),
        ))
    }
}

impl InvertedIndex {
    /// Return whether both handles share the same runtime prewarm state.
    ///
    /// Cloning or rebinding readers preserves this identity; independently
    /// loading the same index does not. This checks neither cache residency nor
    /// whether the handles' storage bindings are interchangeable.
    ///
    /// ```
    /// use lance_index::scalar::inverted::InvertedIndex;
    ///
    /// fn cloned_handle_shares_state(index: &InvertedIndex) -> bool {
    ///     index.shares_prewarm_state(&index.clone())
    /// }
    /// ```
    pub fn shares_prewarm_state(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.prewarm_state, &other.prewarm_state)
    }

    /// Return whether an explicit prewarm prepared everything this query needs.
    ///
    /// This is an O(1) routing hint for query planning. It never starts I/O or
    /// waits for a concurrent prewarm. The projection check also clears a stale
    /// optimistic hint after cache eviction; an unexpected posting eviction is
    /// still handled exactly by the normal eager loader.
    pub(in super::super) fn prewarmed_query_state_ready(&self, with_position: bool) -> bool {
        let Ok(state) = self.prewarm_state.try_lock() else {
            return false;
        };
        state.satisfies(with_position) && self.has_resident_document_projections()
    }

    /// Prewarm postings and, optionally, positions into the index cache.
    ///
    /// Modern posting groups default to adaptive expected-in-memory sizing with
    /// a 32 KiB retained budget (and a bounded logical source cap), packing
    /// rare canonical `df = 1` singletons tightly while preserving common-token
    /// group bounds. Setting `LANCE_FTS_POSTING_GROUP_MAX_BYTES` explicitly
    /// overrides this with a strict logical row-buffer budget; an oversized
    /// posting remains a singleton. Positions and cache serialization overhead
    /// are excluded. Group boundaries are cached alongside postings, so source
    /// index files do not change and existing indices need no rebuild.
    ///
    /// `LANCE_FTS_POSTING_GROUP_MAX_TOKENS` explicitly selects the previous
    /// token-count policy instead. Both settings require positive integers and
    /// are mutually exclusive. Set them before the first index is opened.
    /// Without cached byte boundaries, cold queries keep their existing read
    /// policy. Legacy per-document position layouts keep token-count grouping.
    ///
    /// ```
    /// # use lance_index::{FtsPrewarmOptions, scalar::inverted::InvertedIndex};
    /// # async fn example(index: &InvertedIndex) -> lance_core::Result<()> {
    /// index.prewarm_with_options(&FtsPrewarmOptions::default()).await?;
    /// # Ok(())
    /// # }
    /// ```
    pub async fn prewarm_with_options(&self, options: &FtsPrewarmOptions) -> Result<()> {
        self.prewarm_with_options_result(options).await.map(|_| ())
    }

    pub async fn prewarm_with_options_result(
        &self,
        options: &FtsPrewarmOptions,
    ) -> Result<FtsPrewarmResult> {
        self.ensure_live()?;
        let mut state = self.prewarm_state.lock().await;
        if state.satisfies(options.with_position)
            && self
                .prewarm_readiness_diagnostics(options.with_position)
                .await
                .fully_resident()
        {
            return Ok(FtsPrewarmResult::fully_resident());
        }
        let with_position = options.with_position || state.positions_ready;
        state.query_ready = false;
        state.positions_ready = false;
        self.document_projections_resident
            .store(false, Ordering::Release);
        let result = self
            .prewarm_query_state(with_position, options.mode.is_best_effort())
            .await?;
        if result.fully_resident {
            state.query_ready = true;
            state.positions_ready = with_position;
        }
        Ok(result)
    }

    async fn prewarm_query_state(
        &self,
        with_position: bool,
        best_effort: bool,
    ) -> Result<FtsPrewarmResult> {
        self.ensure_live()?;
        if let (Some(physical), Some(physical_key)) = (&self.physical_handle, &self.physical_key)
            && self.payload_cache.is_enabled()
        {
            let needs_republish =
                match fetch_active_warm_ram_entry(&self.payload_cache, physical_key).await {
                    Some(actual) => !Arc::ptr_eq(&actual, physical),
                    None => true,
                };
            if needs_republish {
                self.payload_cache
                    .with_load_origin(CacheLoadOrigin::Warm)
                    .insert_with_key(physical_key, Arc::clone(physical))
                    .await;
            }
        }

        let chunk_concurrency = self.live_store()?.io_parallelism().max(1);
        let prewarm_started = Instant::now();
        info!(
            partition_count = self.partitions.len(),
            with_position, best_effort, chunk_concurrency, "fts index prewarm started"
        );
        for part in self.partitions.iter() {
            let partition_started = Instant::now();
            info!(
                partition_id = part.id(),
                token_count = part.tokens.len(),
                with_position,
                chunk_concurrency,
                "fts partition prewarm started"
            );
            if let Err(err) = part
                .inverted_list
                .prewarm_posting_lists(with_position, chunk_concurrency)
                .await
            {
                warn!(
                    partition_id = part.id(),
                    error = %err,
                    elapsed_ms = partition_started.elapsed().as_millis() as u64,
                    "fts partition posting list prewarm failed"
                );
                return Err(err);
            }
            info!(
                partition_id = part.id(),
                elapsed_ms = partition_started.elapsed().as_millis() as u64,
                "fts partition posting lists prewarmed"
            );
            let docs_started = Instant::now();
            if let Err(err) = part.docs.prewarm().await {
                warn!(
                    partition_id = part.id(),
                    error = %err,
                    elapsed_ms = docs_started.elapsed().as_millis() as u64,
                    total_elapsed_ms = partition_started.elapsed().as_millis() as u64,
                    "fts partition docset prewarm failed"
                );
                return Err(err);
            }
            info!(
                partition_id = part.id(),
                docset_elapsed_ms = docs_started.elapsed().as_millis() as u64,
                elapsed_ms = partition_started.elapsed().as_millis() as u64,
                "fts partition prewarm finished"
            );
        }
        self.aggregate_corpus_stats().await?;
        for part in self.partitions.iter() {
            part.docs.prewarm().await?;
        }
        let diagnostics = self.prewarm_readiness_diagnostics(with_position).await;
        if !diagnostics.fully_resident() {
            if best_effort {
                warn!(
                    partition_count = diagnostics.partition_count,
                    failing_partition_count = diagnostics.failing_partitions.len(),
                    diagnostics = %diagnostics,
                    elapsed_ms = prewarm_started.elapsed().as_millis() as u64,
                    "fts index prewarm finished with partial residency"
                );
                return Ok(FtsPrewarmResult::partial(diagnostics));
            }
            return Err(Error::internal(diagnostics.to_string()));
        }
        self.document_projections_resident
            .store(true, Ordering::Release);
        info!(
            partition_count = self.partitions.len(),
            query_ready = true,
            elapsed_ms = prewarm_started.elapsed().as_millis() as u64,
            "fts index prewarm finished"
        );
        Ok(FtsPrewarmResult::fully_resident())
    }

    pub async fn prewarm_residency_result(&self, with_position: bool) -> FtsPrewarmResult {
        let diagnostics = self.prewarm_readiness_diagnostics(with_position).await;
        if diagnostics.fully_resident() {
            FtsPrewarmResult::fully_resident()
        } else {
            FtsPrewarmResult::partial(diagnostics)
        }
    }

    #[cfg(test)]
    pub(in crate::scalar::inverted) async fn prewarm_residency_diagnostics(
        &self,
        with_position: bool,
    ) -> FtsPrewarmDiagnostics {
        self.prewarm_diagnostics_impl(with_position, true).await
    }

    async fn prewarm_readiness_diagnostics(&self, with_position: bool) -> FtsPrewarmDiagnostics {
        self.prewarm_diagnostics_impl(with_position, false).await
    }

    async fn prewarm_diagnostics_impl(
        &self,
        with_position: bool,
        passive_only: bool,
    ) -> FtsPrewarmDiagnostics {
        if let Some(snap) = &self.snapshot {
            let physical_arc = if passive_only {
                if self
                    .payload_cache
                    .peek_resident_with_key(&snap.physical_key)
                    .await
                {
                    snap.physical.upgrade()
                } else {
                    None
                }
            } else {
                fetch_active_warm_ram_entry(&self.payload_cache, &snap.physical_key)
                    .await
                    .filter(|actual| {
                        snap.physical
                            .upgrade()
                            .is_some_and(|expected| Arc::ptr_eq(actual, &expected))
                    })
            };
            let statuses = futures::future::join_all(snap.partitions.iter().map(|snap_part| {
                let physical_arc = physical_arc.as_ref();
                async move {
                    let (posting_resident, position_resident) =
                        PostingListReader::prewarm_status_from_snapshot(
                            &snap_part.part_cache,
                            snap_part.id,
                            snap_part.num_rows,
                            snap_part.has_position,
                            snap_part.has_impacts,
                            &snap_part.grouping,
                            &snap_part.shared_v2_metadata,
                            with_position,
                            passive_only,
                        )
                        .await;
                    let documents = PartitionDocuments::prewarm_status_from_shared(
                        &snap_part.docs_shared,
                        &snap_part.part_cache,
                        self.mapping_id,
                        snap_part.id,
                        snap_part.quantized_scoring,
                        passive_only,
                    )
                    .await;
                    let posting_validation_ready = physical_arc
                        .and_then(|phys| phys.partitions.iter().find(|p| p.id == snap_part.id))
                        .is_some_and(|phys_part| {
                            phys_part.modern_postings_validated.load(Ordering::Acquire)
                        });
                    FtsPrewarmPartitionStatus {
                        segment_id: None,
                        partition_id: snap_part.id,
                        documents,
                        posting_validation_ready,
                        posting_resident,
                        position_resident,
                    }
                }
            }))
            .await;
            return self.prewarm_diagnostics_from_statuses(snap.partitions.len(), statuses);
        }

        let physical_ok = match (&self.physical_handle, &self.physical_key) {
            (Some(live_physical), Some(physical_key)) if self.payload_cache.is_enabled() => {
                if passive_only {
                    self.payload_cache
                        .peek_resident_with_key(physical_key)
                        .await
                } else {
                    fetch_active_warm_ram_entry(&self.payload_cache, physical_key)
                        .await
                        .is_some_and(|actual| Arc::ptr_eq(&actual, live_physical))
                }
            }
            _ => true,
        };

        let statuses = futures::future::join_all(self.partitions.iter().map(|partition| async {
            let (posting_resident, position_resident) = if passive_only {
                partition
                    .inverted_list
                    .prewarm_residency_status(with_position)
                    .await
            } else {
                partition
                    .inverted_list
                    .prewarm_readiness_status(with_position)
                    .await
            };
            let documents = partition.docs.prewarm_status_async(passive_only).await;
            FtsPrewarmPartitionStatus {
                segment_id: None,
                partition_id: partition.id(),
                documents,
                posting_validation_ready: physical_ok
                    && partition.inverted_list.modern_posting_validation_ready(),
                posting_resident,
                position_resident,
            }
        }))
        .await;
        self.prewarm_diagnostics_from_statuses(self.partitions.len(), statuses)
    }

    fn prewarm_diagnostics_from_statuses(
        &self,
        partition_count: usize,
        statuses: Vec<FtsPrewarmPartitionStatus>,
    ) -> FtsPrewarmDiagnostics {
        let failing_partitions = statuses
            .into_iter()
            .filter(|status| !status.query_ready())
            .collect();
        FtsPrewarmDiagnostics {
            partition_count,
            failing_segments: Vec::new(),
            failing_partitions,
        }
    }
    /// Search docs match the input tokens.
    async fn do_search(
        &self,
        tokens: Tokens,
        metrics: &dyn MetricsCollector,
    ) -> Result<RecordBatch> {
        self.ensure_live()?;
        struct ScopedMetricsCollector {
            local: LocalMetricsCollector,
            io_stats: Option<lance_io::scheduler::IoStats>,
            read_budget: Option<lance_io::read_budget::BudgetReader>,
        }

        impl MetricsCollector for ScopedMetricsCollector {
            fn record_parts_loaded(&self, num_parts: usize) {
                self.local.record_parts_loaded(num_parts);
            }
            fn record_index_loads(&self, num_indexes: usize) {
                self.local.record_index_loads(num_indexes);
            }
            fn record_comparisons(&self, num_comparisons: usize) {
                self.local.record_comparisons(num_comparisons);
            }
            fn record_timing(&self, stage: IndexTiming, elapsed: std::time::Duration) {
                self.local.record_timing(stage, elapsed);
            }
            fn record_index_cache_hits(&self, num_hits: usize) {
                self.local.record_index_cache_hits(num_hits);
            }
            fn record_index_cache_misses(&self, num_misses: usize) {
                self.local.record_index_cache_misses(num_misses);
            }
            fn record_batch_reads(&self, num_reads: usize) {
                self.local.record_batch_reads(num_reads);
            }
            fn record_single_page_reads(&self, num_reads: usize) {
                self.local.record_single_page_reads(num_reads);
            }
            fn io_stats(&self) -> Option<lance_io::scheduler::IoStats> {
                self.io_stats.clone()
            }
            fn read_budget(&self) -> Option<lance_io::read_budget::BudgetReader> {
                self.read_budget
                    .as_ref()
                    .map(lance_io::read_budget::BudgetReader::sibling)
            }
        }

        let scoped = Arc::new(ScopedMetricsCollector {
            local: LocalMetricsCollector::default(),
            io_stats: metrics.io_stats(),
            read_budget: metrics.read_budget(),
        });
        let params = FtsSearchParams::new();
        let res = self
            .bm25_search(
                Arc::new(tokens),
                params.into(),
                Operator::And,
                Arc::new(NoFilter),
                scoped.clone(),
                None,
            )
            .boxed()
            .await;
        scoped.local.record_into(metrics);
        let (doc_ids, _) = res?;

        Ok(RecordBatch::try_new(
            ROW_ID_SCHEMA.clone(),
            vec![Arc::new(UInt64Array::from(doc_ids))],
        )?)
    }
}

impl InvertedIndex {
    /// The one remap implementation: the legacy `remap` (an in-memory
    /// mapping, borrowed as a synchronous translator) and `remap_streaming`
    /// both come here, so neither copies a map nor delegates to the other.
    async fn remap_with(
        &self,
        mapping: RowAddrTranslatorRef<'_>,
        dest_store: &dyn IndexStore,
    ) -> Result<CreatedIndex> {
        self.remap_with_columns(mapping, dest_store, &[]).await
    }

    /// Physically remap a partitioned index and carry the declared document
    /// columns through the same removed-ordinal selection as its postings.
    /// The source and destination stores contain all the data this reads.
    ///
    /// ```
    /// # use lance_core::datatypes::FieldId;
    /// # use lance_index::scalar::{IndexStore, RowAddrTranslatorRef, inverted::InvertedIndex};
    /// # async fn example(index: &InvertedIndex, map: RowAddrTranslatorRef<'_>, dest: &dyn IndexStore) -> lance_core::Result<()> {
    /// index.remap_with_columns(map, dest, &[FieldId::from(3)]).await?;
    /// # Ok(()) }
    /// ```
    pub async fn remap_with_columns(
        &self,
        mapping: RowAddrTranslatorRef<'_>,
        dest_store: &dyn IndexStore,
        fields: &[FieldId],
    ) -> Result<CreatedIndex> {
        crate::resources::admission::check_unscoped_index_build("FTS remap")?;
        let mut builder = self.to_builder()?;
        let existing_tokens: HashMap<u64, Arc<TokenSet>> = self
            .partitions
            .iter()
            .map(|part| (part.id(), part.tokens.clone()))
            .collect();
        let existing_partition_overhead_bytes: usize = self
            .partitions
            .iter()
            .map(|part| part.inverted_list.deep_size_of())
            .sum();
        let files = builder
            .remap_with_existing_tokens(
                mapping,
                self.live_store()?.clone(),
                dest_store,
                fields,
                &existing_tokens,
                existing_partition_overhead_bytes,
            )
            .await?;

        builder.into_created_index(files, self.index_version())
    }
}

#[async_trait]
impl ScalarIndex for InvertedIndex {
    // return the row ids of the documents that contain the query
    #[instrument(level = "debug", skip_all)]
    async fn search(
        &self,
        query: &dyn AnyQuery,
        metrics: &dyn MetricsCollector,
    ) -> Result<SearchResult> {
        self.ensure_live()?;
        let query = query.as_any().downcast_ref::<TokenQuery>().unwrap();

        match query {
            TokenQuery::TokensContains(text) => {
                let mut tokenizer = self.tokenizer.box_clone();
                let tokens = try_collect_query_tokens(text, &mut tokenizer)?;
                // A query the index tokenizer empties, such as one made only of
                // stop words, may still match rows; the index cannot narrow them.
                if tokens.is_empty() {
                    return Ok(SearchResult::at_least(RowAddrTreeMap::new()));
                }
                let records = self.do_search(tokens, metrics).await?;
                let row_ids = records
                    .column(0)
                    .as_any()
                    .downcast_ref::<UInt64Array>()
                    .unwrap();
                let row_ids = row_ids.iter().flatten().collect_vec();
                Ok(SearchResult::at_most(RowAddrTreeMap::from_iter(row_ids)))
            }
        }
    }

    fn can_remap(&self) -> bool {
        true
    }

    async fn remap(
        &self,
        mapping: &RowAddrRemap,
        dest_store: &dyn IndexStore,
    ) -> Result<CreatedIndex> {
        self.remap_with(mapping.into(), dest_store).await
    }

    async fn remap_streaming(
        &self,
        translator: &RowAddrTranslator,
        dest_store: &dyn IndexStore,
    ) -> Result<CreatedIndex> {
        self.remap_with(translator.as_ref(), dest_store).await
    }

    async fn update(
        &self,
        new_data: SendableRecordBatchStream,
        dest_store: &dyn IndexStore,
        old_data_filter: Option<crate::scalar::OldIndexDataFilter>,
    ) -> Result<CreatedIndex> {
        crate::resources::admission::check_unscoped_index_build("inverted update")?;
        let mut builder = self.to_builder()?;
        let files = builder
            .update(new_data, dest_store, old_data_filter)
            .await?;

        builder.into_created_index(files, self.index_version())
    }

    fn update_criteria(&self) -> UpdateCriteria {
        let criteria = TrainingCriteria::new(TrainingOrdering::None).with_row_addr();
        if self.is_legacy() {
            UpdateCriteria::requires_old_data(criteria)
        } else {
            UpdateCriteria::only_new_data(criteria)
        }
    }

    fn derive_index_params(&self) -> Result<ScalarIndexParams> {
        Self::to_scalar_params(Self::params_for_training(
            self.params.as_ref().clone(),
            self.format_version(),
        ))
    }

    fn results_are_row_addresses(&self) -> bool {
        self.results_are_row_addresses
    }
}
