// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! FTS segment access, coverage filtering, and posting search helpers.
//!
//! Segment algorithms live in `lance-index`; this module only adapts dataset
//! metadata and prefilters into calls on opened inverted indexes.
//!
//! The cross-segment merge here is cut 3 of the four a bounded FTS query
//! passes through, and the tie-completion and exhaustive-replay helpers below
//! exist because cuts 1-3 rank on the identity the index holds at cut time
//! rather than on the row address the plan sorts by. Before changing any of
//! them, read "Ordering and cutoffs in a bounded search" in the
//! `lance_index::scalar::inverted` module docs.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use datafusion::execution::memory_pool::{MemoryPool, MemoryReservation};
use futures::future::{BoxFuture, try_join_all};
use futures::stream::{self, StreamExt};
use futures::{FutureExt, TryStreamExt};
use lance_core::utils::tokio::get_num_compute_intensive_cpus;
use lance_core::{Error, Result};
use lance_index::metrics::MetricsCollector;
use lance_index::prefilter::PreFilter;
use lance_index::scalar::inverted::builder::ScoredDoc;
use lance_index::scalar::inverted::document_tokenizer::LanceTokenizer;
use lance_index::scalar::inverted::query::{
    FtsSearchParams, FtsStableRowIdResolver, Operator, Tokens,
};
use lance_index::scalar::inverted::{
    CombinedFieldColumn, FtsRankedDocumentHeap, FtsSearchMemory, FtsSearchResults, InvertedIndex,
    MemBM25Scorer, reserve_heap,
};
use lance_index::vector::graph::OrderedFloat;
use lance_table::format::IndexMetadata;
use uuid::Uuid;

use super::matches::{PreparedMatch, stable_row_id_lookup_for_fragments, stable_row_id_rank_order};
use super::selection::FtsIndexMetrics;
use crate::Dataset;
use crate::dataset::index::IndexReadSchedulers;
use crate::index::prefilter::prefilter_may_match_segment;
use crate::index::scalar::{open_inverted_index_partitions, open_scalar_index_for_pruning};
use crate::index::segment_coverage::{SegmentCoverage, SegmentRowDomain};

/// Whether `segments`' own stored identifiers are physical row addresses, for
/// code that must pick between an address-domain and a row-id-domain
/// representation of the same restriction (a `PreFilter` mask, a prefilter's
/// per-segment coverage check -- see `fts_row_addr_to_row_id`'s doc for why
/// FTS cannot just translate its result afterward the way `ScalarIndexExec`
/// does).
///
/// True whenever the two domains coincide regardless of what a segment's own
/// `results_are_row_addrs()` reports: without stable row ids a row id and a
/// row address are the same value, and `build_scalar_index` relabels a fresh
/// build's segment to a pre-`INVERTED_ROW_ADDR_DOMAIN_VERSION` version in
/// that case specifically so an old reader still understands it -- not
/// because its stored values differ in kind. Mixed labels are therefore both
/// expected and harmless on such a dataset, and are not checked.
///
/// With stable row ids the two domains genuinely differ, and every segment
/// reaching one query has to agree on which one it stores. A caller passes
/// every segment the query will read, which for a multi-column query
/// (`combined_fields`, a cross-column compound) spans *several named
/// indexes*: their postings are merged on the stored identifier alone, so
/// one column's row id `2` and another's row address `1 << 32` for the same
/// row would be scored as two unrelated documents. Within a single named
/// index that mix is already refused at write time -- `optimize_indices`'
/// `legacy_domain_mismatch` rebuilds rather than merging across domains, and
/// `manifest_build` rejects a commit that would publish one -- but nothing
/// couples two columns' indexes, and nothing could: rebuilding one column's
/// index is a legitimate commit on its own, and only a query spanning both
/// makes the pair wrong. Disagreement is therefore rejected here, at the one
/// point that sees every index a query reads.
pub fn fts_segments_are_address_domain(
    dataset: &Dataset,
    segments: &[IndexMetadata],
) -> Result<bool> {
    if !dataset.manifest.uses_stable_row_ids() {
        return Ok(true);
    }
    let address_domain = shared_segment_domain(segments)?;
    if !address_domain && let Some(first) = segments.first() {
        warn_legacy_row_id_segments(first);
    }
    Ok(address_domain)
}

/// The one domain every segment in `segments` agrees on, or an error naming
/// the two that disagree. `true` for an empty set, which has nothing to
/// contradict.
///
/// Within one named index a mixed set is already refused when it is committed
/// (`manifest_build`'s per-name check), so reaching this with one is a sign of
/// a manifest written by something other than that path. Across named indexes
/// -- the columns of one multi-column query -- nothing refuses it at write
/// time and nothing could: rebuilding one column's index is a legitimate
/// commit on its own, and only a query spanning both makes the pair wrong.
fn shared_segment_domain(segments: &[IndexMetadata]) -> Result<bool> {
    let Some(first) = segments.first() else {
        return Ok(true);
    };
    let first_is_row_addrs = first.results_are_row_addrs();
    if let Some(other) = segments
        .iter()
        .find(|segment| segment.results_are_row_addrs() != first_is_row_addrs)
    {
        let describe = |segment: &IndexMetadata| {
            format!(
                "'{}' ({}, index_version {}) stores row {}",
                segment.name,
                segment.uuid,
                segment.index_version,
                if segment.results_are_row_addrs() {
                    "addresses"
                } else {
                    "ids"
                },
            )
        };
        return Err(Error::invalid_input(format!(
            "FTS index segments disagree on the identity domain they store: segment {} \
             while segment {}. A query merges their postings on that identifier alone and \
             cannot combine the two domains. Rebuild the older index with \
             create_index(..., replace: true).",
            describe(first),
            describe(other),
        )));
    }
    Ok(first_is_row_addrs)
}

/// Warn once per process: a workload reading a legacy index reads it on every
/// query, and the operator only needs telling once.
fn warn_legacy_row_id_segments(segment: &IndexMetadata) {
    static WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    log::warn!(
        "Full-text index '{}' ({}, index_version {}) stores row ids, which predates \
         INVERTED_ROW_ADDR_DOMAIN_VERSION. Querying it on a dataset with stable row IDs costs a \
         row-id lookup per hit; support will be removed in a future release. Rebuild it with \
         create_index(..., replace: true).",
        segment.name,
        segment.uuid,
        segment.index_version,
    );
}

/// Bind a stable-ID resolver to the pinned dataset. The index supplies the
/// actual scoring fragment scope after opening its selected partitions.
pub(super) fn indexed_stable_row_id_resolver(
    dataset: Arc<Dataset>,
    address_domain: bool,
    memory: Option<Arc<FtsSearchMemory>>,
) -> FtsStableRowIdResolver {
    if !address_domain {
        return FtsStableRowIdResolver::StoredIds;
    }
    FtsStableRowIdResolver::RowAddresses(Arc::new(move |fragments| {
        let dataset = dataset.clone();
        let memory = memory.clone();
        async move { stable_row_id_lookup_for_fragments(&dataset, fragments, memory.as_deref()).await }.boxed()
    }))
}

/// Convert a legacy segment's hits from the row ids it stores into the row
/// addresses the rest of the plan ranks, pages and fetches on.
///
/// Only reachable when [`fts_segments_are_address_domain`] answered `false`:
/// an index written before `INVERTED_ROW_ADDR_DOMAIN_VERSION`, on a dataset
/// with stable row ids. Everything inside the index still reads and prefilters
/// in that segment's own domain -- this converts only the result, once the
/// search has already cut to its limit, so the cost is one lookup per
/// *surviving* candidate rather than per match.
///
/// A row id with no live address was deleted after the segment was written;
/// its hit is dropped, as the prefilter would have dropped it had the index
/// known about the deletion.
pub async fn translate_legacy_row_ids(
    dataset: &Dataset,
    documents: &mut Vec<ScoredDoc>,
) -> Result<()> {
    translate_legacy_hits(dataset, documents, |doc| doc).await
}

pub(super) async fn translate_legacy_hits<T>(
    dataset: &Dataset,
    documents: &mut Vec<T>,
    document_mut: impl Fn(&mut T) -> &mut ScoredDoc,
) -> Result<()> {
    if documents.is_empty() {
        return Ok(());
    }
    let row_id_index = legacy_row_id_index(dataset).await?;
    // Compact in place so the segment result keeps its reserved allocation.
    let mut live = 0;
    for i in 0..documents.len() {
        let document = document_mut(&mut documents[i]);
        if let Some(address) = row_id_index.get(document.row_id)? {
            document.row_id = u64::from(address);
            documents.swap(live, i);
            live += 1;
        }
    }
    documents.truncate(live);
    Ok(())
}

/// [`translate_legacy_row_ids`] for the `(identity, score)` pair the compound
/// and cross-field searches return instead of [`ScoredDoc`]s. The two vectors
/// stay aligned, and a hit whose row id no longer resolves is dropped from
/// both.
pub(super) async fn translate_legacy_row_ids_and_scores(
    dataset: &Dataset,
    row_ids: Vec<u64>,
    scores: Vec<f32>,
) -> Result<(Vec<u64>, Vec<f32>)> {
    if row_ids.is_empty() {
        return Ok((row_ids, scores));
    }
    let row_id_index = legacy_row_id_index(dataset).await?;
    let mut translated_ids = Vec::with_capacity(row_ids.len());
    let mut translated_scores = Vec::with_capacity(scores.len());
    for (row_id, score) in row_ids.into_iter().zip(scores) {
        if let Some(address) = row_id_index.get(row_id)? {
            translated_ids.push(u64::from(address));
            translated_scores.push(score);
        }
    }
    Ok((translated_ids, translated_scores))
}

/// The dataset's row id index, which a legacy FTS index needs to place its
/// hits. A dataset with stable row ids always has one; the error is for a
/// manifest that somehow lost it, where answering would mean inventing
/// addresses.
async fn legacy_row_id_index(dataset: &Dataset) -> Result<Arc<lance_table::rowids::RowIdIndex>> {
    crate::dataset::rowids::get_row_id_index(dataset)
        .await?
        .ok_or_else(|| {
            Error::invalid_input(
                "an FTS index that stores row ids needs the dataset's row id index to answer a \
                 query, and this dataset has none; rebuild the index with \
                 create_index(..., replace: true)"
                    .to_string(),
            )
        })
}

/// Flat scans need the committed tokenizer, but never search this segment's postings.
pub(super) async fn open_fts_tokenizer(
    dataset: &Dataset,
    column: &str,
    segment: &IndexMetadata,
    metrics: &dyn MetricsCollector,
) -> Result<Box<dyn LanceTokenizer>> {
    let index =
        open_inverted_index_partitions(dataset, column, &segment.uuid, None, metrics).await?;
    Ok(index.tokenizer())
}

/// One column's selected segments in the order used to resolve their coverage.
pub(super) struct SearchSegments<'a> {
    dataset: &'a Dataset,
    column: &'a str,
    segments: &'a [IndexMetadata],
    // For a single segment the scan's union mask already covers just that segment.
    coverage: Option<SegmentCoverage>,
}

impl<'a> SearchSegments<'a> {
    pub(super) async fn resolve(
        dataset: &'a Dataset,
        column: &'a str,
        segments: &'a [IndexMetadata],
    ) -> Result<Self> {
        // Without stable row ids even a segment with a row-id label stores addresses.
        let domain = if fts_segments_are_address_domain(dataset, segments)? {
            SegmentRowDomain::RowAddress
        } else {
            SegmentRowDomain::RowId
        };
        let refs = segments.iter().collect::<Vec<_>>();
        let coverage = SegmentCoverage::resolve(dataset, &refs, domain).await?;
        Ok(Self {
            dataset,
            column,
            segments,
            coverage,
        })
    }

    pub(super) fn iter(&self) -> impl Iterator<Item = SearchSegment<'_>> {
        (0..self.segments.len()).map(|position| SearchSegment {
            selection: self,
            position,
        })
    }
}

/// Keep the segment and its mask paired even when a caller schedules opens out of order.
pub(super) struct SearchSegment<'a> {
    selection: &'a SearchSegments<'a>,
    position: usize,
}

impl SearchSegment<'_> {
    pub(super) async fn open(
        self,
        partition_scopes: Option<&BTreeMap<Uuid, Vec<u64>>>,
        metrics: &dyn MetricsCollector,
    ) -> Result<Arc<InvertedIndex>> {
        let selection = self.selection;
        let uuid = &selection.segments[self.position].uuid;
        let partitions = partition_scopes
            .and_then(|scopes| scopes.get(uuid))
            .map(Vec::as_slice);
        let open = open_inverted_index_partitions(
            selection.dataset,
            selection.column,
            uuid,
            partitions,
            metrics,
        );
        if let Some(coverage) = &selection.coverage {
            let (index, allowed) =
                futures::try_join!(open, coverage.allowed_row_mask(self.position))?;
            Ok(index.with_allowed_rows_shared(allowed))
        } else {
            open.await
        }
    }
}

/// Open all committed FTS segments for a column.
///
/// Exact multi-segment BM25 still needs every segment's local corpus statistics, so the
/// current correctness-first path opens each committed segment before scoring.
///
/// Under stable row ids a rewritten row keeps its row id while it moves to a fragment
/// another segment may cover, so the old segment still lists it under its old tokens. The
/// shared prefilter only knows the union of all segments, so each segment is restricted to
/// the live rows currently stored in the fragments it covers.
pub async fn open_fts_segments(
    dataset: &Dataset,
    column: &str,
    segments: &[IndexMetadata],
    metrics: &dyn MetricsCollector,
) -> Result<Vec<Arc<InvertedIndex>>> {
    open_fts_segments_with_partitions(dataset, column, segments, None, metrics).await
}

/// Like [`open_fts_segments`], optionally scoping individual segments to an
/// explicit non-empty subset of physical postings-partition IDs.
pub(super) async fn open_fts_segments_with_partitions(
    dataset: &Dataset,
    column: &str,
    segments: &[IndexMetadata],
    partition_scopes: Option<&BTreeMap<Uuid, Vec<u64>>>,
    metrics: &dyn MetricsCollector,
) -> Result<Vec<Arc<InvertedIndex>>> {
    let selected = SearchSegments::resolve(dataset, column, segments).await?;
    try_join_all(
        selected
            .iter()
            .map(|segment| segment.open(partition_scopes, metrics)),
    )
    .await
}

/// Extra candidates to retain past a query's own `limit` so that a tie
/// straddling the top-k cutoff survives long enough to be re-ranked on row id.
///
/// Mirrors `WAND_TIE_COMPLETION_BUDGET`: it bounds how large a tie group can
/// be and still be resolved exactly, rather than promising to resolve one of
/// any size.
pub(super) const FTS_TIE_RERANK_BUDGET: usize = 128;

/// The limit a search should actually run with, given the one the query asked
/// for. Widened only for a query that re-ranks its survivors afterwards (see
/// [`fts_completes_cutoff_ties`]), so a query that does not pays nothing.
pub fn widen_limit_for_tie_rerank(limit: Option<usize>, completing_ties: bool) -> Option<usize> {
    match limit {
        Some(limit) if completing_ties => Some(limit.saturating_add(FTS_TIE_RERANK_BUDGET)),
        other => other,
    }
}

/// Whether a search could have cut a tie at all, decided from counts alone.
///
/// The cheap half of [`cutoff_tie_unresolved`]'s preconditions, split out so a
/// caller can skip materializing the scores when the answer is already no --
/// which is every unbounded search, where the match set is also at its
/// largest. `cutoff_tie_unresolved` calls it too, so the two cannot drift
/// apart.
///
/// False when the search was unbounded (no cutoff exists), asked for nothing,
/// ran out of matches before reaching its cap (nothing was cut), or returned
/// no more than the requested limit (everything it found survives anyway).
pub fn cutoff_may_be_tied(
    count: usize,
    requested_limit: Option<usize>,
    searched_limit: Option<usize>,
) -> bool {
    let (Some(requested), Some(searched)) = (requested_limit, searched_limit) else {
        return false;
    };
    requested > 0 && count >= searched && count > requested
}

/// Whether a bounded search may have cut a tie group that straddles the top-k
/// cutoff, so its result cannot be re-ranked into the right order.
///
/// True only when the search actually filled the widened cap *and* the score
/// at the requested cutoff still equals the last score retained: then rows
/// beyond the cap may tie the cutoff too, and which of them belong in the
/// top-k cannot be decided from what came back. The caller completes the tie
/// by re-running the search exactly, the same escape hatch the WAND tie
/// certificate takes when its own completion budget is exhausted --
/// [`FTS_TIE_RERANK_BUDGET`] alone silently truncates a larger tie, and equal
/// scores across many short documents are an ordinary FTS case, not a corner
/// one.
pub fn cutoff_tie_unresolved(
    scores: &[f32],
    requested_limit: Option<usize>,
    searched_limit: Option<usize>,
) -> bool {
    let Some(requested) = requested_limit else {
        return false;
    };
    if !cutoff_may_be_tied(scores.len(), requested_limit, searched_limit) {
        return false;
    }
    scores
        .get(requested - 1)
        .zip(scores.last())
        .is_some_and(|(cutoff, last)| cutoff == last)
}

/// An upper bound on how many rows any query over `dataset` could match:
/// every row it physically stores.
///
/// Completing a cutoff tie needs a search that sees every match, but not every
/// collector accepts an unbounded limit -- `cross_column_compound_search`
/// rejects `None` outright -- so the replay passes a bound no result set can
/// exceed instead. Read from the manifest, with no per-fragment I/O; a legacy
/// fragment that does not record its row count falls back to no bound at all
/// rather than to an undercount that would silently truncate the tie again.
pub(super) async fn exhaustive_limit(dataset: &Dataset) -> Result<usize> {
    let fragments = dataset.table_view().load_all_fragments().await?;
    let mut total: usize = 0;
    for fragment in fragments.iter() {
        let Some(physical_rows) = fragment.physical_rows else {
            return Ok(usize::MAX);
        };
        total = total.saturating_add(physical_rows);
    }
    // A zero limit means "no results"; a dataset with no rows has none to
    // return anyway, and the collectors reject 0.
    Ok(total.max(1))
}

/// Whether a query's results are re-ranked onto the plan's sort key before
/// `limit` is applied, and its search widened so a tie group at the cutoff
/// survives to be re-ranked.
///
/// Every FTS node emits the row address, and the plan above sorts on
/// `(score DESC, _rowaddr ASC)`. On a dataset with stable row ids, selection
/// never cuts on that key:
///
/// * an address-domain segment keeps the lowest *posting doc id* of a tie, and
///   doc id order equals address order only while a partition's addresses
///   ascend with its doc ids -- which a fragment-reuse remap, a parallel build
///   or a consolidation all break (see `AddressDocIdLookup::build`, which
///   tests exactly that and falls back to a sorted view);
/// * a legacy segment keeps the lowest *row id*, and its hits are converted to
///   addresses afterwards (see [`translate_legacy_row_ids`]), so the order it
///   cut in is not the order it leaves in at all.
///
/// Either way a bounded search's result is not a prefix of the order the plan
/// emits in, so a tie straddling the cutoff is cut on a key the sort
/// disagrees with, and paging widens into rows that sort ahead of ones
/// already returned. Both cases therefore complete the tie and re-rank, which
/// is why the segments' own domain does not appear here.
///
/// Without stable row ids a row id *is* a row address, and such a dataset has
/// never paid for completion. The mismatch above exists there too -- selection
/// still cuts on the doc id -- but closing it would widen every bounded search
/// by [`FTS_TIE_RERANK_BUDGET`] candidates for a case that predates this
/// domain move, so it belongs in its own change rather than being smuggled in
/// here.
pub fn fts_completes_cutoff_ties(dataset: &Dataset) -> bool {
    dataset.manifest.uses_stable_row_ids()
}

/// Apply the final limit after ordering score ties by the requested identity.
///
/// `rerank` is [`fts_completes_cutoff_ties`]' answer for the query. When it is
/// false the search ran at the caller's own limit and nothing was held back,
/// so there is no tie group to settle and the result is returned untouched.
///
/// When it is true the search ran [`FTS_TIE_RERANK_BUDGET`] candidates wide
/// (see [`widen_limit_for_tie_rerank`]), which holds a tie group at the cutoff
/// whole; sorting those survivors by the requested key and truncating picks the
/// rows the plan's own sort would have picked, so paging through the tie
/// neither skips nor repeats.
///
/// Re-ranking inside selection is not an option and never was: the heap's
/// pruning is only sound because a candidate that ties the threshold arrives
/// after -- and so loses to -- every incumbent, which is a statement about the
/// order candidates are *discovered* in, not the order they are emitted in.
pub(super) async fn finalize_row_addrs_and_scores(
    row_addrs: Vec<u64>,
    scores: Vec<f32>,
    rerank: bool,
    limit: Option<usize>,
    stable_row_id_dataset: Option<&Dataset>,
    memory: Option<&FtsSearchMemory>,
) -> Result<(Vec<u64>, Vec<f32>)> {
    if !rerank {
        return Ok((row_addrs, scores));
    }
    let mut ranked = row_addrs.into_iter().zip(scores).collect::<Vec<_>>();
    if let Some(dataset) = stable_row_id_dataset {
        let order = stable_row_id_rank_order(dataset, &ranked, limit, memory, |&(addr, score)| {
            (addr, score, &[])
        })
        .await?;
        return Ok(order.iter().map(|&(index, _)| ranked[index]).unzip());
    }
    sort_and_truncate_row_addrs_and_scores(&mut ranked, limit);
    Ok(ranked.into_iter().unzip())
}

/// Sort `(row_addr, score)` pairs by `(score DESC, row_addr ASC)` and apply an
/// optional `limit` without allocating an auxiliary `O(N)` buffer.
///
/// When `0 < limit < len / 2` and no score is `NaN` or `-0.0`, elements that
/// compare equal under `(score DESC, row_addr ASC)` are bit-for-bit identical,
/// so unstable partial selection followed by sorting the retained prefix is
/// bit-exact with full stable sorting. Otherwise we fall back to `sort_by` to
/// preserve exact ordering semantics for `NaN`, `-0.0`/`+0.0` stability, and
/// large limits.
fn sort_and_truncate_row_addrs_and_scores(ranked: &mut Vec<(u64, f32)>, limit: Option<usize>) {
    const NEG_ZERO_BITS: u32 = (-0.0f32).to_bits();
    let cmp = |(left_addr, left_score): &(u64, f32), (right_addr, right_score): &(u64, f32)| {
        right_score
            .partial_cmp(left_score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| left_addr.cmp(right_addr))
    };

    if let Some(limit) = limit {
        if limit == 0 {
            ranked.clear();
            return;
        }
        if limit < ranked.len() / 2
            && !ranked
                .iter()
                .any(|&(_, score)| score.is_nan() || score.to_bits() == NEG_ZERO_BITS)
        {
            ranked.select_nth_unstable_by(limit - 1, cmp);
            ranked.truncate(limit);
            ranked.sort_unstable_by(cmp);
            return;
        }
    }

    ranked.sort_by(cmp);
    if let Some(limit) = limit {
        ranked.truncate(limit);
    }
}

/// Hard upper bound on committed FTS segments opened concurrently while
/// aggregating global BM25 statistics, even when individual segments are small.
pub const MAX_CONCURRENT_FTS_STATS_OPENS: usize = 64;

/// Target memory budget for concurrently open `Arc<InvertedIndex>` handles
/// during global FTS statistics aggregation when the process is not inside a
/// constrained cgroup (`< 2 GiB`). Large enough to keep normal multi-segment
/// tables (including 32-segment multi-MiB FSTs) in one parallel object-store
/// wave with zero cold latency regression, while bounding huge multi-hundred-
/// segment tables to `O(1)` memory.
pub const FTS_STATS_OPEN_MEMORY_BUDGET_BYTES: usize = 256 * 1024 * 1024;

/// Floor for the cgroup-scaled open-segment memory budget under tight cgroups.
pub const MIN_CGROUP_FTS_STATS_OPEN_MEMORY_BUDGET_BYTES: usize = 16 * 1024 * 1024;

/// Compute the byte budget for concurrently open `Arc<InvertedIndex>` handles
/// from an optional process cgroup memory limit, following `lance`'s
/// constrained-cgroup (`< 2 GiB`) scaling contract:
/// - Uncapped or `>= 2 GiB`: [`FTS_STATS_OPEN_MEMORY_BUDGET_BYTES`] (`256 MiB`)
/// - Constrained cgroup (`< 2 GiB`): `(limit / 4)` clamped to
///   `[16 MiB, 256 MiB]` so tight containers stay well under `memory.max` with
///   zero OOM kills while ample-memory hosts preserve full single-wave S3 I/O.
pub fn fts_stats_open_memory_budget_for_cgroup(cgroup_limit: Option<u64>) -> usize {
    match lance_core::memory::constrained_cgroup_limit_bytes(cgroup_limit) {
        Some(limit) => usize::try_from(limit / 4)
            .unwrap_or(FTS_STATS_OPEN_MEMORY_BUDGET_BYTES)
            .clamp(
                MIN_CGROUP_FTS_STATS_OPEN_MEMORY_BUDGET_BYTES,
                FTS_STATS_OPEN_MEMORY_BUDGET_BYTES,
            ),
        None => FTS_STATS_OPEN_MEMORY_BUDGET_BYTES,
    }
}

/// Per-partition baseline footprint in bytes for Lance file readers, Arrow
/// metadata, `PostingListReader` headers, and `PartitionDocuments` state even
/// when the FST dictionary is tiny.
const MIN_FTS_STATS_PARTITION_FOOTPRINT_BYTES: usize = 512 * 1024;

/// Conservative fallback footprint for legacy segments whose `IndexMetadata.files`
/// manifest does not record `tokens.lance` byte sizes.
const UNKNOWN_FTS_STATS_SEGMENT_FOOTPRINT_BYTES: usize = 4 * 1024 * 1024;

/// Permit granularity for the byte-budgeted segment-open semaphore (`64 KiB`
/// per permit keeps permit counts comfortably within `u32` even for multi-GiB
/// budgets).
const FTS_STATS_PERMIT_UNIT_BYTES: usize = 64 * 1024;

/// Estimate the peak in-memory footprint of holding one FTS segment open during
/// global statistics aggregation, using manifest file sizes without issuing any
/// extra object-store requests.
pub fn estimated_fts_stats_segment_bytes(segment: &IndexMetadata) -> usize {
    let Some(files) = segment.files.as_ref().filter(|files| !files.is_empty()) else {
        return UNKNOWN_FTS_STATS_SEGMENT_FOOTPRINT_BYTES;
    };
    let mut token_file_count = 0usize;
    let mut token_bytes = 0u64;
    for file in files {
        if file.path.ends_with("tokens.lance") && file.size_bytes > 0 {
            token_file_count += 1;
            token_bytes = token_bytes.saturating_add(file.size_bytes);
        }
    }
    if token_file_count == 0 {
        return UNKNOWN_FTS_STATS_SEGMENT_FOOTPRINT_BYTES;
    }
    // Decoding a partition dictionary transiently holds the Arrow batch
    // alongside the parsed FST (`~2x` on-disk token file size), plus baseline
    // per-partition reader/metadata state.
    let token_mem = usize::try_from(token_bytes)
        .unwrap_or(usize::MAX)
        .saturating_mul(2);
    let base_mem = token_file_count.saturating_mul(MIN_FTS_STATS_PARTITION_FOOTPRINT_BYTES);
    token_mem.saturating_add(base_mem)
}

/// Choose how many leading segments fit into Wave 0 within `max_concurrency`
/// and `budget_bytes`. Always admits at least one segment when `segments` is
/// non-empty so oversized segments still make progress.
pub fn fts_stats_first_wave_len(
    segments: &[IndexMetadata],
    max_concurrency: usize,
    budget_bytes: usize,
) -> usize {
    if segments.is_empty() {
        return 0;
    }
    let max_len = max_concurrency.max(1).min(segments.len());
    let mut used_bytes = 0usize;
    let mut count = 0usize;
    for segment in &segments[..max_len] {
        let seg_bytes = estimated_fts_stats_segment_bytes(segment);
        if count > 0 && used_bytes.saturating_add(seg_bytes) > budget_bytes {
            break;
        }
        used_bytes = used_bytes.saturating_add(seg_bytes);
        count += 1;
    }
    count.max(1)
}

/// Convert a byte count into non-zero semaphore permit units (`64 KiB` each).
pub fn fts_stats_budget_permits(bytes: usize) -> u32 {
    let units = bytes.div_ceil(FTS_STATS_PERMIT_UNIT_BYTES).max(1);
    u32::try_from(units).unwrap_or(u32::MAX)
}

/// Compute the bounded segment-open concurrency for global FTS statistics
/// aggregation across `segments`, respecting the tightest store I/O
/// parallelism and [`MAX_CONCURRENT_FTS_STATS_OPENS`].
pub async fn fts_global_statistics_open_concurrency(
    dataset: &Dataset,
    segments: &[IndexMetadata],
) -> usize {
    if segments.len() <= 1 {
        return 1;
    }
    let mut cap = dataset
        .table_state
        .storage
        .io_parallelism()
        .clamp(1, MAX_CONCURRENT_FTS_STATS_OPENS);
    let mut seen_base_ids = HashSet::new();
    for segment in segments {
        if !seen_base_ids.insert(segment.base_id) {
            continue;
        }
        let Ok(store) = dataset.storage_for_index(segment).await else {
            // Defer base-store resolution errors until opening reaches that segment.
            return 1;
        };
        cap = cap.min(store.io_parallelism().max(1));
    }
    cap.min(segments.len()).max(1)
}

/// Open one committed FTS segment without resolving live-row coverage,
/// reusing pre-loaded index metadata and per-store read schedulers.
///
/// Global statistics describe the committed corpus rather than the rows currently stored
/// in each segment's fragments, so resolving coverage would add deletion and row-id I/O
/// without changing the result.
pub async fn open_fts_segment_without_coverage_shared(
    dataset: &Dataset,
    column: &str,
    segment: &IndexMetadata,
    stored: &[IndexMetadata],
    schedulers: &IndexReadSchedulers,
) -> Result<Arc<InvertedIndex>> {
    let index =
        open_scalar_index_for_pruning(dataset, column, segment, stored, None, Some(schedulers))
            .await?;
    lance_index::scalar::downcast_scalar_index::<InvertedIndex>(index).map_err(|_| {
        Error::invalid_input(format!(
            "Index for column {} and segment {} is not an inverted index",
            column, segment.uuid
        ))
    })
}

/// The segments whose candidate search the prefilter cannot rule out, in
/// `indices` order; `segments` is their metadata in the same order and the
/// prefilter must be ready.
///
/// Corpus statistics and vocabulary expansion use every segment. Pruning only
/// skips candidate search. The prefilter uses the segment's allowed rows when
/// available, or its resolved fragment coverage for address-domain postings.
/// A nonempty prefilter keeps segments when both are unavailable.
pub async fn filter_segments_for_prefilter(
    dataset: &Dataset,
    indices: &[Arc<InvertedIndex>],
    segments: &[IndexMetadata],
    pre_filter: &dyn PreFilter,
    address_domain: bool,
) -> Vec<Arc<InvertedIndex>> {
    matching_segments(
        dataset,
        indices,
        segments,
        pre_filter,
        address_domain,
        |_, index| index.clone(),
    )
    .await
}

pub(super) async fn matching_segments<T>(
    dataset: &Dataset,
    indices: &[Arc<InvertedIndex>],
    segments: &[IndexMetadata],
    pre_filter: &dyn PreFilter,
    address_domain: bool,
    select: impl Fn(usize, &Arc<InvertedIndex>) -> T,
) -> Vec<T> {
    if indices.len() != segments.len() {
        return indices
            .iter()
            .enumerate()
            .map(|(i, index)| select(i, index))
            .collect();
    }
    let segment_refs: Vec<&IndexMetadata> = segments.iter().collect();
    let coverages = if address_domain {
        match crate::index::frag_reuse::resolve_query_segment_coverages(dataset, &segment_refs)
            .await
        {
            Ok(coverages) => Some(coverages),
            Err(err) => {
                log::debug!("keeping every FTS segment: coverage unresolved ({err})");
                None
            }
        }
    } else {
        None
    };
    let mask = pre_filter.mask();
    indices
        .iter()
        .enumerate()
        .filter(|(position, index)| {
            prefilter_may_match_segment(
                &mask,
                index.allowed_rows().map(Arc::as_ref),
                coverages.as_ref().map(|coverages| &coverages[*position]),
                address_domain,
            )
        })
        .map(|(position, index)| select(position, index))
        .collect()
}

/// Prune candidate segments and record skips in the execution metrics.
pub(super) async fn segments_the_prefilter_may_match(
    dataset: &Dataset,
    indices: &[Arc<InvertedIndex>],
    segments: &[IndexMetadata],
    pre_filter: &dyn PreFilter,
    address_domain: bool,
    metrics: &FtsIndexMetrics,
) -> Vec<Arc<InvertedIndex>> {
    let retained =
        filter_segments_for_prefilter(dataset, indices, segments, pre_filter, address_domain).await;
    metrics.record_segments_skipped(indices.len() - retained.len());
    retained
}

/// [`segments_the_prefilter_may_match`] per target column of a combined
/// fields scan, whose `segments` list every column's segments in column
/// order. A column may end up with no segment to search.
pub(super) async fn combined_columns_the_prefilter_may_match(
    dataset: &Dataset,
    columns: Vec<CombinedFieldColumn>,
    segments: &[IndexMetadata],
    pre_filter: &dyn PreFilter,
    address_domain: bool,
    metrics: &FtsIndexMetrics,
) -> Vec<CombinedFieldColumn> {
    let total: usize = columns.iter().map(|column| column.indices.len()).sum();
    if total != segments.len() {
        return columns;
    }
    let mut offset = 0;
    let mut retained = Vec::with_capacity(columns.len());
    for column in columns {
        let count = column.indices.len();
        let indices = segments_the_prefilter_may_match(
            dataset,
            &column.indices,
            &segments[offset..offset + count],
            pre_filter,
            address_domain,
            metrics,
        )
        .await;
        offset += count;
        retained.push(CombinedFieldColumn { indices, ..column });
    }
    retained
}

/// One segment's hit under the order a multi-segment search emits in: higher
/// score first, then the lower segment ordinal, then the segment's own rank.
///
/// A segment cannot be ranked here on its stored identifier. Each one has
/// already cut to its own top-k keyed on `(score DESC, partition ASC, doc id
/// ASC)`, so ordering the merge on the identifier would cut on a key the
/// segments did not select by, and a bounded result would stop being a prefix
/// of either order. `rank` -- the hit's position in the list its segment
/// returned -- *is* that segment's key, already materialized, so keying on
/// `(segment, rank)` extends each segment's own order into a total one across
/// all of them. This is what Lucene's `TopDocs.merge` does with
/// `(shardIndex, doc)`.
///
/// Both ordinals are stored reversed so the derived order ranks a later
/// segment and a later rank lower: the heap's smallest element is then the
/// candidate a full heap should evict.
#[derive(Debug)]
struct RankedSegmentDoc<D> {
    score: OrderedFloat,
    segment_ordinal: std::cmp::Reverse<usize>,
    rank: std::cmp::Reverse<usize>,
    document: D,
    coordinate_charge: Option<MemoryReservation>,
}

impl<D> RankedSegmentDoc<D> {
    fn new(segment_ordinal: usize, rank: usize, score: OrderedFloat, document: D) -> Self {
        Self {
            score,
            segment_ordinal: std::cmp::Reverse(segment_ordinal),
            rank: std::cmp::Reverse(rank),
            document,
            coordinate_charge: None,
        }
    }

    fn key(
        &self,
    ) -> (
        OrderedFloat,
        std::cmp::Reverse<usize>,
        std::cmp::Reverse<usize>,
    ) {
        (self.score, self.segment_ordinal, self.rank)
    }
}

impl<D> PartialEq for RankedSegmentDoc<D> {
    fn eq(&self, other: &Self) -> bool {
        self.key() == other.key()
    }
}

impl<D> Eq for RankedSegmentDoc<D> {}

impl<D> Ord for RankedSegmentDoc<D> {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.key().cmp(&other.key())
    }
}

impl<D> PartialOrd for RankedSegmentDoc<D> {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// Merge one segment's hits into a bounded best-`limit` heap on
/// [`RankedSegmentDoc`]'s order.
///
/// Both segment searches route through this. They had separate copies of the
/// loop before, and only one of them was given a tie key -- which left the
/// Phrase path deciding ties by whichever segment finished first.
fn merge_segment_hits<D>(
    candidates: &mut std::collections::BinaryHeap<std::cmp::Reverse<RankedSegmentDoc<D>>>,
    limit: usize,
    segment_ordinal: usize,
    documents: FtsSearchResults<D>,
    memory: Option<&MemoryReservation>,
    scored: impl Fn(&D) -> &ScoredDoc,
) -> Result<()> {
    let (documents, segment_memory) = documents.into_parts();
    for (rank, document) in documents.into_iter().enumerate() {
        let doc = scored(&document);
        let coordinate_bytes = doc.doc_index.capacity() * size_of::<u32>();
        let mut document = RankedSegmentDoc::new(segment_ordinal, rank, doc.score, document);
        let coordinate_memory = segment_memory
            .reservation()
            .filter(|_| coordinate_bytes > 0);
        if candidates.len() < limit {
            reserve_heap(candidates, memory)?;
        } else if candidates.peek().is_some_and(|worst| worst.0 < document) {
            candidates.pop();
        } else {
            drop(document);
            if let Some(reservation) = coordinate_memory {
                reservation.shrink(coordinate_bytes);
            }
            continue;
        }
        // The coordinate Vec moves into the heap. Its existing reservation
        // follows it, while the segment's Vec still owns its own capacity.
        document.coordinate_charge =
            coordinate_memory.map(|reservation| reservation.split(coordinate_bytes));
        candidates.push(std::cmp::Reverse(document));
    }
    Ok(())
}

// Erase the individual search future before combining it with the executor's
// stream so its Send bound is checked where it owns the segment inputs.
pub(super) type SegmentSearch<D = ScoredDoc> =
    BoxFuture<'static, Result<(usize, FtsSearchResults<D>)>>;

/// Monotonic exclusive raw-score floor shared across segment searches.
///
/// Backed by IEEE-754 float bits with a CAS loop rather than `AtomicU32::fetch_max`
/// because negative floats invert unsigned integer ordering.
#[derive(Clone)]
pub(super) struct SharedScoreFloor(Arc<AtomicU32>);

impl SharedScoreFloor {
    fn new(initial: Option<f32>) -> Self {
        let bits = initial
            .filter(|v| v.is_finite())
            .unwrap_or(f32::NEG_INFINITY)
            .to_bits();
        Self(Arc::new(AtomicU32::new(bits)))
    }

    fn shared_atomic(&self) -> Arc<AtomicU32> {
        Arc::clone(&self.0)
    }

    fn load(&self) -> Option<f32> {
        let value = f32::from_bits(self.0.load(Ordering::Acquire));
        value.is_finite().then_some(value)
    }

    fn raise(&self, floor: f32) {
        if !floor.is_finite() {
            return;
        }
        let new_bits = floor.to_bits();
        let mut cur_bits = self.0.load(Ordering::Acquire);
        loop {
            let cur = f32::from_bits(cur_bits);
            if cur >= floor {
                break;
            }
            match self.0.compare_exchange_weak(
                cur_bits,
                new_bits,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(actual) => cur_bits = actual,
            }
        }
    }
}

#[cfg(test)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(super) struct StableSegmentSearchStats {
    pub ub_available: usize,
    pub pruned_before_payload_io: usize,
    pub already_in_flight: usize,
    pub max_in_flight_segments: usize,
}

#[cfg(test)]
mod stable_segment_test_stats {
    use super::StableSegmentSearchStats;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Default)]
    pub(super) struct AtomicStableSegmentStats {
        ub_available: AtomicUsize,
        pruned_before_payload_io: AtomicUsize,
        already_in_flight: AtomicUsize,
        max_in_flight: AtomicUsize,
    }

    tokio::task_local! {
        static SCOPED: Arc<AtomicStableSegmentStats>;
    }

    pub(super) async fn scope<F, T>(fut: F) -> (T, StableSegmentSearchStats)
    where
        F: std::future::Future<Output = T>,
    {
        let stats = Arc::new(AtomicStableSegmentStats::default());
        let out = SCOPED.scope(stats.clone(), fut).await;
        let snap = StableSegmentSearchStats {
            ub_available: stats.ub_available.load(Ordering::Relaxed),
            pruned_before_payload_io: stats.pruned_before_payload_io.load(Ordering::Relaxed),
            already_in_flight: stats.already_in_flight.load(Ordering::Relaxed),
            max_in_flight_segments: stats.max_in_flight.load(Ordering::Relaxed),
        };
        (out, snap)
    }

    pub(super) fn record_ub_available() {
        let _ = SCOPED.try_with(|s| s.ub_available.fetch_add(1, Ordering::Relaxed));
    }

    pub(super) fn record_pruned() {
        let _ = SCOPED.try_with(|s| s.pruned_before_payload_io.fetch_add(1, Ordering::Relaxed));
    }

    pub(super) fn record_already_in_flight() {
        let _ = SCOPED.try_with(|s| s.already_in_flight.fetch_add(1, Ordering::Relaxed));
    }

    pub(super) fn record_in_flight(active: usize) {
        let _ = SCOPED.try_with(|s| s.max_in_flight.fetch_max(active, Ordering::Relaxed));
    }
}

async fn plan_segments_by_upper_bound(
    indices: &[Arc<InvertedIndex>],
    prepared: &PreparedMatch,
    memory: Option<&FtsSearchMemory>,
    dynamic_enabled: bool,
) -> Vec<(usize, Arc<InvertedIndex>, Option<f32>)> {
    let mut plan: Vec<(usize, Arc<InvertedIndex>, Option<f32>)> = Vec::with_capacity(indices.len());
    for (ordinal, index) in indices.iter().cloned().enumerate() {
        let bound = if dynamic_enabled {
            index
                .cached_bm25_upper_bound(
                    &prepared.query,
                    &prepared.params,
                    prepared.operator,
                    memory,
                )
                .await
        } else {
            None
        };
        plan.push((ordinal, index, bound));
    }
    if dynamic_enabled {
        plan.sort_unstable_by(|(ord_a, _, bound_a), (ord_b, _, bound_b)| {
            match (bound_a, bound_b) {
                (Some(a), Some(b)) => b.total_cmp(a).then_with(|| ord_a.cmp(ord_b)),
                (Some(_), None) => std::cmp::Ordering::Less,
                (None, Some(_)) => std::cmp::Ordering::Greater,
                (None, None) => ord_a.cmp(ord_b),
            }
        });
    }
    plan
}

#[allow(clippy::too_many_arguments)]
pub async fn search_prepared_segments(
    indices: &[Arc<InvertedIndex>],
    prepared: Arc<PreparedMatch>,
    pre_filter: Arc<dyn PreFilter>,
    metrics: Arc<dyn MetricsCollector>,
    initial_score_floor: Option<f32>,
    unordered_results: bool,
    memory: Option<Arc<FtsSearchMemory>>,
) -> Result<FtsSearchResults<ScoredDoc>> {
    let limit = prepared.params.limit.unwrap_or(usize::MAX);
    if let [index] = indices {
        let mut documents = index
            .bm25_search_prepared_documents_with_memory(
                prepared.query.clone(),
                prepared.params.clone(),
                prepared.operator,
                pre_filter,
                metrics,
                initial_score_floor,
                memory,
            )
            .await?;
        documents.rows.truncate(limit);
        return Ok(documents);
    }

    let shared_floor = SharedScoreFloor::new(initial_score_floor);
    // `Wand` multiplies `shared_threshold` by `params.wand_factor`, so only
    // enable UB ordering, pre-I/O pruning, and dynamic floor sharing when
    // `wand_factor == 1.0` and any caller floor is finite. Skip bound planning
    // completely when `limit == 0` or there is neither a bounded limit nor a
    // caller floor.
    let bounded_limit = limit > 0 && limit < usize::MAX;
    let dynamic_enabled = prepared.params.wand_factor == 1.0
        && initial_score_floor.is_none_or(|v| v.is_finite())
        && limit != 0
        && (bounded_limit || initial_score_floor.is_some());
    let dynamic_floor = dynamic_enabled.then_some(&shared_floor);
    let live_threshold_enabled = dynamic_enabled && bounded_limit;

    let plan =
        plan_segments_by_upper_bound(indices, &prepared, memory.as_deref(), dynamic_enabled).await;

    let searches: Vec<SegmentSearch> = plan
        .into_iter()
        .map(|(ordinal, index, segment_ub)| -> SegmentSearch {
            let prepared = prepared.clone();
            let pre_filter = pre_filter.clone();
            let metrics = metrics.clone();
            let memory = memory.clone();
            let shared_floor = shared_floor.clone();
            async move {
                // Strict `<` preserves equal-score ties from lower ordinals.
                if let Some(ub) = segment_ub
                    && let Some(floor) = shared_floor.load()
                    && ub < floor
                {
                    return Ok((ordinal, FtsSearchResults::unaccounted(Vec::new())));
                }
                let is_legacy_or_non_finite =
                    index.is_legacy() || initial_score_floor.is_some_and(|v| !v.is_finite());
                let (score_floor, shared_threshold) = if is_legacy_or_non_finite {
                    (initial_score_floor, None)
                } else if live_threshold_enabled {
                    // Keep the caller floor separate from the live sibling cutoff
                    // carried via `shared_threshold`.
                    (initial_score_floor, Some(shared_floor.shared_atomic()))
                } else {
                    (shared_floor.load(), None)
                };
                let documents = index
                    .bm25_search_prepared_documents_with_shared_floor(
                        prepared.query.clone(),
                        prepared.params.clone(),
                        prepared.operator,
                        pre_filter,
                        metrics,
                        score_floor,
                        shared_threshold,
                        memory,
                    )
                    .await?;
                Ok((ordinal, documents))
            }
            .boxed()
        })
        .collect();

    merge_segment_results(
        searches.into_iter(),
        limit,
        unordered_results,
        memory.as_deref(),
        dynamic_floor,
        |doc| doc,
    )
    .await
}

/// Search each segment using the final tie key, then merge at the original limit.
#[allow(clippy::too_many_arguments)]
pub(super) async fn search_prepared_segments_with_stable_row_ids(
    indices: &[Arc<InvertedIndex>],
    prepared: Arc<PreparedMatch>,
    pre_filter: Arc<dyn PreFilter>,
    metrics: Arc<dyn MetricsCollector>,
    boost: f32,
    stable_row_id: FtsStableRowIdResolver,
    pool: Arc<dyn MemoryPool>,
    memory: Option<Arc<FtsSearchMemory>>,
) -> Result<FtsSearchResults<ScoredDoc>> {
    let limit = prepared.params.limit.ok_or_else(|| {
        Error::internal("stable row ID FTS segment collector requires a bounded limit")
    })?;
    if let [index] = indices {
        return index
            .bm25_search_prepared_with_stable_row_ids(
                prepared.query.clone(),
                prepared.params.clone(),
                prepared.operator,
                pre_filter,
                metrics,
                boost,
                stable_row_id,
                Some(pool),
                memory,
                |mut doc, stored| {
                    doc.row_id = stored;
                    doc
                },
            )
            .await;
    }
    let bounded_limit = limit > 0 && limit < usize::MAX;
    let dynamic_enabled =
        prepared.params.wand_factor == 1.0 && bounded_limit && boost > 0.0 && boost.is_finite();
    let plan =
        plan_segments_by_upper_bound(indices, &prepared, memory.as_deref(), dynamic_enabled).await;
    let shared_floor = SharedScoreFloor::new(None);
    #[cfg(test)]
    let in_flight = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let mut searches = Vec::with_capacity(plan.len());
    for (_ordinal, index, segment_ub) in plan {
        #[cfg(test)]
        if segment_ub.is_some() {
            stable_segment_test_stats::record_ub_available();
        }
        let prepared = prepared.clone();
        let pre_filter = pre_filter.clone();
        let metrics = metrics.clone();
        let stable_row_id = stable_row_id.clone();
        let pool = pool.clone();
        let memory = memory.clone();
        let shared_floor = shared_floor.clone();
        #[cfg(test)]
        let in_flight = in_flight.clone();
        let search: BoxFuture<'static, _> = async move {
            // Strict `<` preserves equal-score ties at `ub == floor`.
            if let Some(ub) = segment_ub
                && let Some(floor) = shared_floor.load()
                && ub < floor
            {
                #[cfg(test)]
                stable_segment_test_stats::record_pruned();
                return Ok(FtsSearchResults::unaccounted(Vec::new()));
            }
            #[cfg(test)]
            let _in_flight_guard = {
                struct InFlightGuard(Arc<std::sync::atomic::AtomicUsize>);
                impl Drop for InFlightGuard {
                    fn drop(&mut self) {
                        self.0.fetch_sub(1, Ordering::AcqRel);
                    }
                }
                let active = in_flight.fetch_add(1, Ordering::AcqRel) + 1;
                stable_segment_test_stats::record_in_flight(active);
                if active > 1 {
                    stable_segment_test_stats::record_already_in_flight();
                }
                InFlightGuard(in_flight)
            };
            index
                .bm25_search_prepared_with_stable_row_ids(
                    prepared.query.clone(),
                    prepared.params.clone(),
                    prepared.operator,
                    pre_filter,
                    metrics,
                    boost,
                    stable_row_id,
                    Some(pool),
                    memory,
                    |doc, stored| (doc, stored),
                )
                .await
        }
        .boxed();
        searches.push(search);
    }
    let mut searches =
        stream::iter(searches).buffer_unordered(segment_parallelism(memory.as_deref()));
    let mut ranked = FtsRankedDocumentHeap::new(limit, memory.as_deref());
    let mut top_k_boosted: BinaryHeap<Reverse<OrderedFloat>> = BinaryHeap::new();
    let floor_heap_memory = memory
        .as_deref()
        .filter(|_| dynamic_enabled)
        .map(FtsSearchMemory::reservation);
    while let Some(documents) = searches.try_next().await? {
        if dynamic_enabled {
            for (doc, _) in documents.iter() {
                let score = OrderedFloat(doc.score.0);
                if top_k_boosted.len() < limit {
                    lance_index::scalar::inverted::reserve_heap(
                        &mut top_k_boosted,
                        floor_heap_memory.as_ref(),
                    )?;
                    top_k_boosted.push(Reverse(score));
                } else if let Some(mut min_entry) = top_k_boosted.peek_mut()
                    && score > min_entry.0
                {
                    *min_entry = Reverse(score);
                }
            }
            if top_k_boosted.len() == limit
                && let Some(Reverse(OrderedFloat(kth_boosted))) = top_k_boosted.peek().copied()
            {
                let raw_floor = if boost == 1.0 {
                    if kth_boosted.is_finite() && kth_boosted > 0.0 && !kth_boosted.is_subnormal() {
                        kth_boosted
                    } else {
                        0.0
                    }
                } else {
                    lance_index::scalar::inverted::exclusive_scaled_score_floor(kth_boosted, boost)
                        .map(f32::next_up)
                        .unwrap_or(0.0)
                };
                if raw_floor > 0.0 && raw_floor.is_finite() {
                    shared_floor.raise(raw_floor);
                }
            }
        }
        ranked.merge_segment(documents)?;
    }
    drop(top_k_boosted);
    drop(floor_heap_memory);
    ranked.into_documents()
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn search_segments(
    indices: &[Arc<InvertedIndex>],
    tokens: Arc<Tokens>,
    params: Arc<FtsSearchParams>,
    operator: Operator,
    pre_filter: Arc<dyn PreFilter>,
    metrics: Arc<FtsIndexMetrics>,
    base_scorer: Arc<MemBM25Scorer>,
    initial_score_floor: Option<f32>,
    memory: Option<Arc<FtsSearchMemory>>,
) -> Result<FtsSearchResults<ScoredDoc>> {
    let limit = params.limit.unwrap_or(usize::MAX);
    let shared_floor = SharedScoreFloor::new(initial_score_floor);
    let searches = indices
        .iter()
        .cloned()
        .enumerate()
        .map(|(ordinal, index)| -> SegmentSearch {
            let tokens = tokens.clone();
            let params = params.clone();
            let pre_filter = pre_filter.clone();
            let metrics = metrics.clone();
            let base_scorer = base_scorer.clone();
            let memory = memory.clone();
            let shared_floor = shared_floor.clone();
            async move {
                let score_floor =
                    if index.is_legacy() || initial_score_floor.is_some_and(|v| !v.is_finite()) {
                        initial_score_floor
                    } else {
                        shared_floor.load()
                    };
                let documents = index
                    .bm25_search_documents_with_memory(
                        tokens,
                        params,
                        operator,
                        pre_filter,
                        metrics,
                        Some(&base_scorer),
                        score_floor,
                        memory,
                    )
                    .await?;
                Ok((ordinal, documents))
            }
            .boxed()
        })
        .collect::<Vec<_>>();
    // `Wand` multiplies `shared_threshold` by `params.wand_factor`, so only
    // propagate the dynamic top-k floor when `wand_factor == 1.0`.
    let dynamic_floor = (params.wand_factor == 1.0).then_some(&shared_floor);
    merge_segment_results(
        searches.into_iter(),
        limit,
        false,
        memory.as_deref(),
        dynamic_floor,
        |doc| doc,
    )
    .await
}

// Partition admission ends after the local merge. A segment still owns its
// top-k heap between partitions, so finish merging it into the global heap
// before polling another segment against the same finite pool.
pub(super) fn segment_parallelism(memory: Option<&FtsSearchMemory>) -> usize {
    if memory.is_some() {
        1
    } else {
        get_num_compute_intensive_cpus()
    }
}

pub(super) async fn merge_segment_results<D: Send + 'static>(
    mut searches: impl ExactSizeIterator<Item = SegmentSearch<D>> + Send,
    limit: usize,
    unordered_results: bool,
    memory: Option<&FtsSearchMemory>,
    score_floor: Option<&SharedScoreFloor>,
    scored: impl Fn(&D) -> &ScoredDoc + Send + Sync,
) -> Result<FtsSearchResults<D>> {
    if searches.len() == 1
        && let Some(search) = searches.next()
    {
        let (_, mut documents) = search.await?;
        documents.rows.truncate(limit);
        return Ok(documents);
    }
    let mut candidates = std::collections::BinaryHeap::new();
    let heap_memory = memory.map(FtsSearchMemory::reservation);
    let mut searches = stream::iter(searches).buffer_unordered(segment_parallelism(memory));
    while let Some((segment_ordinal, documents)) = searches.try_next().await? {
        merge_segment_hits(
            &mut candidates,
            limit,
            segment_ordinal,
            documents,
            heap_memory.as_ref(),
            &scored,
        )?;
        // Propagate one ULP below the worst retained score so equal-score ties
        // from lower segment ordinals remain strictly above the exclusive floor.
        if let Some(floor) = score_floor
            && limit > 0
            && limit < usize::MAX
            && candidates.len() == limit
            && let Some(worst) = candidates.peek()
        {
            let score = worst.0.score.0;
            if score.is_finite() {
                floor.raise(score.next_down());
            }
        }
    }
    let documents = if unordered_results {
        candidates.into_vec()
    } else {
        candidates.into_sorted_vec()
    };
    if memory.is_none() {
        return Ok(FtsSearchResults::unaccounted(
            documents
                .into_iter()
                .map(|std::cmp::Reverse(document)| document.document)
                .collect(),
        ));
    }
    let mut results = FtsSearchResults::with_capacity(documents.len(), memory)?;
    for std::cmp::Reverse(document) in documents {
        if let Some(charge) = document.coordinate_charge {
            results.retain_allocation(charge)?;
        }
        results.rows.push(document.document);
    }
    Ok(results)
}

#[cfg(test)]
mod tests {
    use datafusion::execution::memory_pool::GreedyMemoryPool;
    use lance_index::scalar::inverted::{INVERTED_ROW_ADDR_DOMAIN_VERSION, reserve_bytes};

    use super::*;

    #[tokio::test]
    async fn posting_admission_merges_before_loading_another_segment() {
        const LIMIT: usize = 4;
        let global = LIMIT * size_of::<RankedSegmentDoc<ScoredDoc>>();
        let budget = 2 * global + LIMIT * size_of::<ScoredDoc>();
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(budget));
        let memory = FtsSearchMemory::for_pool(&pool).unwrap();
        let searches = (0..3).map(|ordinal| -> SegmentSearch {
            let pool = pool.clone();
            let memory = memory.clone();
            async move {
                // Only the global heap may survive the previous segment.
                assert_eq!(pool.reserved(), if ordinal == 0 { 0 } else { global });
                let mut local = FtsRankedDocumentHeap::new(LIMIT, Some(&memory));
                for rank in 0..LIMIT {
                    let id = (3 * rank + ordinal) as u64;
                    local.merge_segment(FtsSearchResults::unaccounted(vec![(
                        ScoredDoc::new(id, 16.0 - id as f32),
                        id,
                    )]))?;
                }
                // Give the stream a chance to poll another segment while this
                // one still owns its heap, without depending on CPU scheduling.
                tokio::task::yield_now().await;
                Ok((ordinal, local.into_documents()?))
            }
            .boxed()
        });
        let hits = merge_segment_results(searches, LIMIT, false, Some(&memory), None, |doc| doc)
            .await
            .unwrap();
        assert_eq!(
            hits.iter()
                .map(|doc| (doc.row_id, doc.score.0))
                .collect::<Vec<_>>(),
            [(0, 16.0), (1, 15.0), (2, 14.0), (3, 13.0)]
        );
        assert_eq!(
            pool.reserved(),
            hits.rows.capacity() * size_of::<ScoredDoc>()
        );
        drop(hits);
        assert_eq!(pool.reserved(), 0);
    }

    #[rstest::rstest]
    #[case::all(4)]
    #[case::cutoff_tie(3)]
    #[tokio::test]
    async fn multisegment_list_element_moves_coordinate_reservations(#[case] limit: usize) {
        const COORDINATE_CAPACITY: usize = 256;
        let coordinate_bytes = COORDINATE_CAPACITY * size_of::<u32>();
        let input_bytes = 4 * size_of::<ScoredDoc>();
        let heap_bytes = 4 * size_of::<RankedSegmentDoc<ScoredDoc>>();
        let output_bytes = limit * size_of::<ScoredDoc>() + 4 * size_of::<MemoryReservation>();
        // Both segments can be live when the heap first allocates. Only the
        // output Vec and its reservation Vec are allocated during the final
        // handoff. Charging any one coordinate Vec twice exceeds this pool.
        let budget = 4 * coordinate_bytes + heap_bytes + input_bytes.max(output_bytes);
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(budget));
        let memory = FtsSearchMemory::for_pool(&pool).unwrap();
        let make_segment = |ordinal, rows: [(u64, u32, f32); 2]| -> SegmentSearch {
            let mut docs = Vec::with_capacity(rows.len());
            for (row_id, coordinate, score) in rows {
                let mut doc_index = Vec::with_capacity(COORDINATE_CAPACITY);
                doc_index.push(coordinate);
                docs.push(ScoredDoc::with_doc_index(row_id, doc_index, score));
            }
            let reservation = memory.reservation();
            reserve_bytes(
                Some(&reservation),
                docs.capacity() * size_of::<ScoredDoc>()
                    + docs
                        .iter()
                        .map(|doc| doc.doc_index.capacity() * size_of::<u32>())
                        .sum::<usize>(),
            )
            .unwrap();
            std::future::ready(Ok((
                ordinal,
                FtsSearchResults::from_reserved(docs, Some(reservation)),
            )))
            .boxed()
        };
        let segments = [
            make_segment(0, [(40, 7, 4.0), (40, 8, 2.0)]),
            make_segment(1, [(10, 3, 4.0), (10, 4, 2.0)]),
        ];
        let expected = [(40, 7, 4.0_f32), (10, 3, 4.0), (40, 8, 2.0), (10, 4, 2.0)];
        let results = merge_segment_results(
            segments.into_iter(),
            limit,
            false,
            Some(&memory),
            None,
            |doc| doc,
        )
        .await
        .unwrap();
        assert_eq!(results.len(), limit);
        let physical_rows = results.rows.capacity() * size_of::<ScoredDoc>();
        for (hit, &(row_id, coordinate, score)) in results.iter().zip(&expected[..limit]) {
            assert_eq!(
                (hit.row_id, hit.doc_index.as_slice(), hit.score.0.to_bits()),
                (row_id, &[coordinate][..], score.to_bits())
            );
        }
        assert_eq!(
            pool.reserved(),
            physical_rows + limit * coordinate_bytes + 4 * size_of::<MemoryReservation>()
        );
        drop(results);
        assert_eq!(pool.reserved(), 0);
    }

    /// The cheap gate never hides a tie the full check would have found: for
    /// every shape of (count, requested, searched), `cutoff_tie_unresolved`
    /// implies `cutoff_may_be_tied`. Callers skip materializing scores on the
    /// strength of that, so a drift between the two would silently stop
    /// completing ties.
    #[test]
    fn test_cutoff_may_be_tied_admits_everything_the_full_check_resolves() {
        let mut resolved_any = false;
        for count in 0..6usize {
            // All-equal scores, the case most likely to be reported as a tie.
            let scores = vec![1.0f32; count];
            for requested in [None, Some(0), Some(1), Some(2), Some(5)] {
                for searched in [None, Some(0), Some(1), Some(2), Some(5)] {
                    let unresolved = super::cutoff_tie_unresolved(&scores, requested, searched);
                    let may = super::cutoff_may_be_tied(count, requested, searched);
                    assert!(
                        !unresolved || may,
                        "count={count} requested={requested:?} searched={searched:?}: \
                         the full check resolved a tie the gate would have skipped"
                    );
                    resolved_any |= unresolved;
                }
            }
        }
        assert!(
            resolved_any,
            "no case reported a tie, so the implication above held vacuously"
        );
    }

    /// The gate is what keeps an unbounded search from paying for scores it
    /// cannot use -- it has no cutoff to tie at, and is the case with the
    /// largest match set.
    #[test]
    fn test_cutoff_may_be_tied_is_false_without_a_bound() {
        assert!(!super::cutoff_may_be_tied(10_000, None, None));
        assert!(!super::cutoff_may_be_tied(10_000, None, Some(4)));
        assert!(!super::cutoff_may_be_tied(10_000, Some(4), None));
        assert!(super::cutoff_may_be_tied(10, Some(2), Some(4)));
    }

    /// `cutoff_tie_unresolved` reads its scores positionally, so a caller has
    /// to hand them over in rank order. The same page of the same tie answers
    /// the opposite way unordered, which would cut a tie at an arbitrary
    /// address instead of completing it -- see the sort in `MatchQueryExec`.
    #[test]
    fn test_cutoff_tie_unresolved_reads_scores_positionally() {
        let ranked = [2.0, 1.0, 1.0, 1.0];
        assert!(super::cutoff_tie_unresolved(&ranked, Some(2), Some(4)));
        let unordered = [1.0, 1.0, 1.0, 2.0];
        assert!(!super::cutoff_tie_unresolved(&unordered, Some(2), Some(4)));
    }

    #[tokio::test]
    async fn test_exhaustive_limit_reads_via_table_view() {
        use crate::utils::test::{DatagenExt, FragmentCount, FragmentRowCount};

        let dataset = lance_datagen::gen_batch()
            .col(
                "i",
                lance_datagen::array::step::<arrow_array::types::Int32Type>(),
            )
            .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(5))
            .await
            .unwrap();
        assert_eq!(super::exhaustive_limit(&dataset).await.unwrap(), 10);

        let mut restricted = (*dataset.manifest).clone();
        restricted.fragments = Arc::new(vec![dataset.fragments()[0].clone()]);
        let detached = dataset.with_manifest_view(Arc::new(restricted));
        assert_eq!(super::exhaustive_limit(&detached).await.unwrap(), 5);

        let mut missing_rows = (*dataset.manifest).clone();
        let mut frag = dataset.fragments()[0].clone();
        frag.physical_rows = None;
        missing_rows.fragments = Arc::new(vec![frag]);
        let missing_ds = dataset.with_manifest_view(Arc::new(missing_rows));
        assert_eq!(
            super::exhaustive_limit(&missing_ds).await.unwrap(),
            usize::MAX
        );

        let mut empty = (*dataset.manifest).clone();
        empty.fragments = Arc::new(Vec::new());
        let empty_ds = dataset.with_manifest_view(Arc::new(empty));
        assert_eq!(super::exhaustive_limit(&empty_ds).await.unwrap(), 1);
    }

    fn segment(name: &str, index_version: i32) -> IndexMetadata {
        IndexMetadata {
            uuid: uuid::Uuid::new_v4(),
            fields: vec![0],
            covering_fields: Vec::new(),
            name: name.to_string(),
            dataset_version: 1,
            fragment_bitmap: None,
            // `results_are_row_addrs` reads the details' type alongside the
            // version, so the stub has to carry an FTS identity.
            index_details: Some(Arc::new(prost_types::Any {
                type_url: "type.googleapis.com/lance.table.InvertedIndexDetails".to_string(),
                value: Vec::new(),
            })),
            index_version,
            created_at: None,
            base_id: None,
            files: None,
            clustering_id: None,
            local_fragment_aliases: Default::default(),
            metadata: Default::default(),
            minor_version: 0,
        }
    }

    const ADDR_VERSION: i32 = INVERTED_ROW_ADDR_DOMAIN_VERSION as i32;
    const LEGACY_VERSION: i32 = ADDR_VERSION - 1;

    #[test]
    fn empty_and_uniform_segment_sets_resolve_to_one_domain() {
        assert!(shared_segment_domain(&[]).unwrap());
        assert!(
            shared_segment_domain(&[
                segment("title_idx", ADDR_VERSION),
                segment("title_idx", ADDR_VERSION),
            ])
            .unwrap()
        );
        assert!(
            !shared_segment_domain(&[
                segment("title_idx", LEGACY_VERSION),
                segment("title_idx", LEGACY_VERSION),
            ])
            .unwrap()
        );
    }

    /// A manifest written outside `manifest_build`'s commit-time check can
    /// still pair the two domains, and a multi-column query pairs two named
    /// indexes that nothing checks together at all. Either way the read side
    /// has to refuse rather than let one segment's domain speak for the rest.
    #[test]
    fn disagreeing_segments_are_rejected_and_both_are_named() {
        for (left, right) in [("title_idx", "body_idx"), ("title_idx", "title_idx")] {
            let error = shared_segment_domain(&[
                segment(left, ADDR_VERSION),
                segment(right, LEGACY_VERSION),
            ])
            .expect_err("disagreeing segments should be rejected");
            let message = error.to_string();
            assert!(
                message.contains("disagree on the identity domain"),
                "unexpected error: {message}"
            );
            assert!(
                message.contains("stores row addresses") && message.contains("stores row ids"),
                "error should say what each segment stores: {message}"
            );
            assert!(
                message.contains(left) && message.contains(right),
                "error should name both segments: {message}"
            );
        }
    }

    /// Order must not decide the outcome: the disagreement is symmetric.
    #[test]
    fn a_legacy_segment_first_is_rejected_too() {
        assert!(
            shared_segment_domain(&[
                segment("title_idx", LEGACY_VERSION),
                segment("body_idx", ADDR_VERSION),
            ])
            .is_err()
        );
    }

    #[test]
    fn shared_score_floor_monotonic_across_signs_and_ignores_non_finite() {
        let floor = SharedScoreFloor::new(None);
        assert_eq!(floor.load(), None);

        // Non-finite inputs are ignored when unset.
        floor.raise(f32::NAN);
        floor.raise(f32::INFINITY);
        floor.raise(f32::NEG_INFINITY);
        floor.raise(f32::MIN.next_down());
        assert_eq!(floor.load(), None);

        // Negative -> less negative -> zero -> positive (must not use u32::fetch_max).
        floor.raise(-10.0);
        assert_eq!(floor.load(), Some(-10.0));
        floor.raise(-20.0);
        assert_eq!(floor.load(), Some(-10.0));
        floor.raise(-2.5);
        assert_eq!(floor.load(), Some(-2.5));
        floor.raise(0.0);
        assert_eq!(floor.load(), Some(0.0));
        floor.raise(-0.5);
        assert_eq!(floor.load(), Some(0.0));
        floor.raise(3.25);
        assert_eq!(floor.load(), Some(3.25));
        floor.raise(3.0);
        assert_eq!(floor.load(), Some(3.25));
        floor.raise(f32::NAN);
        floor.raise(f32::INFINITY);
        floor.raise(f32::NEG_INFINITY);
        assert_eq!(floor.load(), Some(3.25));

        let initialized = SharedScoreFloor::new(Some(-4.0));
        assert_eq!(initialized.load(), Some(-4.0));
        initialized.raise(-5.0);
        assert_eq!(initialized.load(), Some(-4.0));
        initialized.raise(-1.0);
        assert_eq!(initialized.load(), Some(-1.0));
    }

    #[tokio::test]
    async fn merge_segment_results_raises_floor_with_next_down_for_ties() {
        let floor = SharedScoreFloor::new(None);
        let floor_reader = floor.clone();
        // Segment 1 is enqueued first so it completes and fills the top-2 heap
        // with score 5.0 even when `segment_parallelism == 1`. Segment 0 runs
        // afterwards with an equal-score tie (5.0), which must stay strictly
        // above the propagated exclusive floor and win the tiebreak.
        let searches: Vec<SegmentSearch> = vec![
            std::future::ready(Ok((
                1,
                FtsSearchResults::unaccounted(vec![ScoredDoc::new(1, 5.0), ScoredDoc::new(2, 5.0)]),
            )))
            .boxed(),
            async move {
                let seen = floor_reader.load();
                if let Some(seen) = seen {
                    assert!(
                        5.0 > seen,
                        "equal-score tie from lower ordinal must be strictly above floor {seen:?}"
                    );
                }
                Ok((
                    0,
                    FtsSearchResults::unaccounted(vec![ScoredDoc::new(100, 5.0)]),
                ))
            }
            .boxed(),
        ];

        let hits =
            merge_segment_results(searches.into_iter(), 2, false, None, Some(&floor), |doc| {
                doc
            })
            .await
            .unwrap();
        assert_eq!(floor.load(), Some(5.0_f32.next_down()));
        assert_eq!(
            hits.iter()
                .map(|doc| (doc.row_id, doc.score.0))
                .collect::<Vec<_>>(),
            [(100, 5.0), (1, 5.0)]
        );
    }

    #[tokio::test]
    async fn merge_segment_results_skips_floor_raise_when_unbounded_or_underfilled() {
        for (limit, expected) in [
            (0, None),
            (usize::MAX, None),
            (5, None),
            (2, Some(2.0_f32.next_down())),
        ] {
            let floor = SharedScoreFloor::new(None);
            let searches: Vec<SegmentSearch> = vec![
                std::future::ready(Ok((
                    0,
                    FtsSearchResults::unaccounted(vec![ScoredDoc::new(1, 4.0)]),
                )))
                .boxed(),
                std::future::ready(Ok((
                    1,
                    FtsSearchResults::unaccounted(vec![ScoredDoc::new(2, 2.0)]),
                )))
                .boxed(),
            ];
            let _ = merge_segment_results(
                searches.into_iter(),
                limit,
                false,
                None,
                Some(&floor),
                |doc| doc,
            )
            .await
            .unwrap();
            assert_eq!(floor.load(), expected, "limit={limit}");
        }
    }

    #[tokio::test]
    async fn merge_segment_results_preserves_caller_initial_floor() {
        let floor = SharedScoreFloor::new(Some(10.0));
        let searches: Vec<SegmentSearch> = vec![
            std::future::ready(Ok((
                0,
                FtsSearchResults::unaccounted(vec![ScoredDoc::new(1, 4.0)]),
            )))
            .boxed(),
            std::future::ready(Ok((
                1,
                FtsSearchResults::unaccounted(vec![ScoredDoc::new(2, 3.0)]),
            )))
            .boxed(),
        ];
        let _ = merge_segment_results(searches.into_iter(), 2, false, None, Some(&floor), |doc| {
            doc
        })
        .await
        .unwrap();
        assert_eq!(floor.load(), Some(10.0));
    }

    #[tokio::test]
    async fn search_prepared_segments_dynamic_floor_parity_across_modes_and_queries() {
        use arrow_array::{RecordBatch, RecordBatchIterator, StringArray};
        use arrow_schema::{DataType, Field, Schema};
        use datafusion_physical_plan::metrics::ExecutionPlanMetricsSet;
        use lance_index::IndexType;
        use lance_index::prefilter::NoFilter;
        use lance_index::scalar::InvertedIndexParams;
        use lance_index::scalar::inverted::{DocumentGranularity, prepare_bm25_query};

        use crate::dataset::WriteParams;
        use crate::index::DatasetIndexExt;
        use crate::io::exec::fts::matches::PreparedMatch;
        use crate::io::exec::utils::IndexMetrics;

        let schema = Arc::new(Schema::new(vec![Field::new("text", DataType::Utf8, false)]));
        let mut batches = Vec::new();
        // Segment 0: low-scoring docs with common terms.
        // Segment 1: high-scoring docs with repeated query terms (skewed scores).
        // Segment 2: equal-score ties matching segment 0/1 scores.
        for seg in 0..4usize {
            let mut texts = Vec::new();
            for doc in 0..64usize {
                let text = match seg {
                    1 if doc < 12 => "alpha beta alpha beta alpha beta alpha beta",
                    2 if doc < 8 => "alpha beta",
                    3 if doc < 8 => "alpha beta",
                    _ => {
                        "alpha beta common filler words repeated many times in a long document to reduce bm25 score"
                    }
                };
                texts.push(text.to_string());
            }
            batches.push(Ok(RecordBatch::try_new(
                schema.clone(),
                vec![Arc::new(StringArray::from(texts))],
            )
            .unwrap()));
        }
        let mut ds = Dataset::write(
            RecordBatchIterator::new(batches, schema),
            "memory://fts_score_floor_parity",
            Some(WriteParams {
                max_rows_per_file: 64,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let frag_ids: Vec<u32> = ds.get_fragments().iter().map(|f| f.id() as u32).collect();
        let index_params = InvertedIndexParams::default()
            .stem(false)
            .with_position(true);
        let mut metas = Vec::new();
        for fid in frag_ids {
            let mut builder = ds
                .create_index_builder(&["text"], IndexType::Inverted, &index_params)
                .name("text_idx".to_string())
                .fragments(vec![fid]);
            metas.push(builder.execute_uncommitted().await.unwrap());
        }
        ds.commit_existing_index_segments("text_idx", "text", metas)
            .await
            .unwrap();
        let ds = Arc::new(ds);
        let segments =
            crate::index::scalar::inverted::load_segments(&ds, "text", DocumentGranularity::Row)
                .await
                .unwrap()
                .unwrap();
        assert_eq!(segments.len(), 4);
        let metrics_set = ExecutionPlanMetricsSet::new();
        let index_metrics = Arc::new(IndexMetrics::new(&metrics_set, 0));
        let indices = open_fts_segments(&ds, "text", &segments, index_metrics.as_ref())
            .await
            .unwrap();
        // Put high-scoring segment 1 first so it raises the floor before segments 0/2/3.
        let ordered = vec![
            indices[1].clone(),
            indices[0].clone(),
            indices[2].clone(),
            indices[3].clone(),
        ];
        let pre_filter: Arc<dyn PreFilter> = Arc::new(NoFilter);
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 * 1024 * 1024));

        for (operator, phrase_slop) in [
            (Operator::Or, None),
            (Operator::And, None),
            (Operator::And, Some(0)),
        ] {
            let mut params = FtsSearchParams::new().with_limit(Some(10));
            params.phrase_slop = phrase_slop;
            let tokens = Tokens::new(
                vec!["alpha".to_string(), "beta".to_string()],
                ordered[0].tokenizer().doc_type(),
            );
            let query = Arc::new(
                prepare_bm25_query(&ordered, tokens, &params, None, None)
                    .await
                    .unwrap(),
            );
            let prepared = Arc::new(PreparedMatch {
                query,
                params: Arc::new(params.clone()),
                operator,
            });
            for use_memory in [false, true] {
                let memory = use_memory.then(|| FtsSearchMemory::for_pool(&pool).unwrap());
                let dynamic = search_prepared_segments(
                    &ordered,
                    prepared.clone(),
                    pre_filter.clone(),
                    index_metrics.clone(),
                    None,
                    false,
                    memory.clone(),
                )
                .await
                .unwrap();

                // Oracle: search each segment independently with no floor and merge.
                let mut oracle_searches = Vec::new();
                for (ordinal, idx) in ordered.iter().enumerate() {
                    let prepared = prepared.clone();
                    let pre_filter = pre_filter.clone();
                    let index_metrics = index_metrics.clone();
                    let memory = memory.clone();
                    let idx = idx.clone();
                    oracle_searches.push(
                        async move {
                            let docs = idx
                                .bm25_search_prepared_documents_with_memory(
                                    prepared.query.clone(),
                                    prepared.params.clone(),
                                    prepared.operator,
                                    pre_filter,
                                    index_metrics,
                                    None,
                                    memory,
                                )
                                .await?;
                            Ok((ordinal, docs))
                        }
                        .boxed(),
                    );
                }
                let oracle = merge_segment_results(
                    oracle_searches.into_iter(),
                    10,
                    false,
                    memory.as_deref(),
                    None,
                    |doc| doc,
                )
                .await
                .unwrap();

                assert_eq!(
                    dynamic
                        .iter()
                        .map(|d| (d.row_id, d.score.0.to_bits()))
                        .collect::<Vec<_>>(),
                    oracle
                        .iter()
                        .map(|d| (d.row_id, d.score.0.to_bits()))
                        .collect::<Vec<_>>(),
                    "operator={operator:?} phrase_slop={phrase_slop:?} use_memory={use_memory}"
                );
            }
        }
    }

    fn oracle_sort_and_truncate(ranked: &mut Vec<(u64, f32)>, limit: Option<usize>) {
        ranked.sort_by(|(left_addr, left_score), (right_addr, right_score)| {
            right_score
                .partial_cmp(left_score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| left_addr.cmp(right_addr))
        });
        if let Some(limit) = limit {
            ranked.truncate(limit);
        }
    }

    fn assert_matches_oracle(input: &[(u64, f32)], limit: Option<usize>, label: &str) {
        let mut expected = input.to_vec();
        let mut actual = input.to_vec();
        oracle_sort_and_truncate(&mut expected, limit);
        sort_and_truncate_row_addrs_and_scores(&mut actual, limit);
        let to_bits = |rows: &[(u64, f32)]| {
            rows.iter()
                .map(|&(addr, score)| (addr, score.to_bits()))
                .collect::<Vec<_>>()
        };
        assert_eq!(
            to_bits(&actual),
            to_bits(&expected),
            "mismatch for {label}, limit={limit:?}, len={}",
            input.len()
        );
    }

    #[test]
    fn sort_and_truncate_matches_oracle_across_limits_and_ties() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };

        let len = 64usize;
        let random: Vec<(u64, f32)> = (0..len)
            .map(|_| (next() % 1000, ((next() % 500) as f32) / 10.0))
            .collect();
        let heavy_ties: Vec<(u64, f32)> = (0..len)
            .map(|_| (next() % 6, ((next() % 3) as f32) * 1.5))
            .collect();

        let limits = [
            None,
            Some(0),
            Some(1),
            Some(2),
            Some(17),
            Some(len / 2 - 1),
            Some(len / 2),
            Some(len - 1),
            Some(len),
            Some(len + 10),
        ];

        for &limit in &limits {
            assert_matches_oracle(&[], limit, "empty");
            assert_matches_oracle(&[(42, 1.0)], limit, "single");
            assert_matches_oracle(&random, limit, "random");
            assert_matches_oracle(&heavy_ties, limit, "heavy_ties");
        }
    }

    #[test]
    fn sort_and_truncate_preserves_special_floats_and_signed_zero_order() {
        let limits = [None, Some(0), Some(1), Some(2), Some(3), Some(5), Some(12)];

        let infs: Vec<(u64, f32)> = vec![
            (5, 1.0),
            (2, f32::INFINITY),
            (1, f32::NEG_INFINITY),
            (4, f32::INFINITY),
            (3, 1.0),
            (0, f32::NEG_INFINITY),
            (6, 2.0),
            (7, 0.0),
            (8, 100.0),
            (9, -100.0),
        ];

        let signed_zeros: Vec<(u64, f32)> = vec![
            (1, -0.0),
            (1, 0.0),
            (2, 0.0),
            (1, -0.0),
            (1, 0.0),
            (0, 1.0),
            (3, -1.0),
            (1, 0.0),
            (1, -0.0),
            (4, 2.0),
        ];

        let nan_payload_1 = f32::from_bits(0x7fc0_0001);
        let nan_payload_2 = f32::from_bits(0xffc0_1234);
        let nans: Vec<(u64, f32)> = vec![
            (4, 1.0),
            (1, nan_payload_1),
            (2, f32::NAN),
            (3, 5.0),
            (1, nan_payload_2),
            (0, -1.0),
            (5, 2.0),
            (6, 0.0),
            (7, 3.0),
            (8, 4.0),
        ];

        for &limit in &limits {
            assert_matches_oracle(&infs, limit, "infs");
            assert_matches_oracle(&signed_zeros, limit, "signed_zeros");
            assert_matches_oracle(&nans, limit, "nans");
        }
    }

    fn assert_send<F: std::future::Future + Send>(_: &F) {}

    async fn build_multi_segment_fts_dataset(
        uri: &str,
        texts_per_segment: Vec<Vec<String>>,
    ) -> (Arc<Dataset>, Vec<Arc<InvertedIndex>>) {
        use arrow_array::{RecordBatch, RecordBatchIterator, StringArray};
        use arrow_schema::{DataType, Field, Schema};
        use datafusion_physical_plan::metrics::ExecutionPlanMetricsSet;
        use lance_index::IndexType;
        use lance_index::scalar::InvertedIndexParams;
        use lance_index::scalar::inverted::DocumentGranularity;

        use crate::dataset::WriteParams;
        use crate::index::DatasetIndexExt;
        use crate::io::exec::utils::IndexMetrics;

        let max_rows = texts_per_segment.iter().map(Vec::len).max().unwrap_or(1);
        let schema = Arc::new(Schema::new(vec![Field::new("text", DataType::Utf8, false)]));
        let batches = texts_per_segment
            .into_iter()
            .map(|texts| {
                Ok(
                    RecordBatch::try_new(schema.clone(), vec![Arc::new(StringArray::from(texts))])
                        .unwrap(),
                )
            })
            .collect::<Vec<_>>();
        let mut ds = Dataset::write(
            RecordBatchIterator::new(batches, schema),
            uri,
            Some(WriteParams {
                max_rows_per_file: max_rows,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let frag_ids: Vec<u32> = ds.get_fragments().iter().map(|f| f.id() as u32).collect();
        let index_params = InvertedIndexParams::default()
            .stem(false)
            .with_position(true);
        let mut metas = Vec::new();
        for fid in frag_ids {
            let mut builder = ds
                .create_index_builder(&["text"], IndexType::Inverted, &index_params)
                .name("text_idx".to_string())
                .fragments(vec![fid]);
            metas.push(builder.execute_uncommitted().await.unwrap());
        }
        ds.commit_existing_index_segments("text_idx", "text", metas)
            .await
            .unwrap();
        let ds = Arc::new(ds);
        let segments =
            crate::index::scalar::inverted::load_segments(&ds, "text", DocumentGranularity::Row)
                .await
                .unwrap()
                .unwrap();
        let metrics_set = ExecutionPlanMetricsSet::new();
        let index_metrics = Arc::new(IndexMetrics::new(&metrics_set, 0));
        let indices = open_fts_segments(&ds, "text", &segments, index_metrics.as_ref())
            .await
            .unwrap();
        (ds, indices)
    }

    fn doc_keys(results: &FtsSearchResults<ScoredDoc>) -> Vec<(u64, u32)> {
        results
            .iter()
            .map(|d| (d.row_id, d.score.0.to_bits()))
            .collect()
    }

    async fn oracle_search_segments(
        indices: &[Arc<InvertedIndex>],
        prepared: &Arc<PreparedMatch>,
        pre_filter: &Arc<dyn PreFilter>,
        metrics: &Arc<dyn MetricsCollector>,
        floor: Option<f32>,
        memory: Option<Arc<FtsSearchMemory>>,
    ) -> FtsSearchResults<ScoredDoc> {
        let searches = indices
            .iter()
            .cloned()
            .enumerate()
            .map(|(ordinal, idx)| -> SegmentSearch {
                let (p, pf, m, mem) = (
                    prepared.clone(),
                    pre_filter.clone(),
                    metrics.clone(),
                    memory.clone(),
                );
                async move {
                    let docs = idx
                        .bm25_search_prepared_documents_with_memory(
                            p.query.clone(),
                            p.params.clone(),
                            p.operator,
                            pf,
                            m,
                            floor,
                            mem,
                        )
                        .await?;
                    Ok((ordinal, docs))
                }
                .boxed()
            })
            .collect::<Vec<_>>();
        let limit = prepared.params.limit.unwrap_or(usize::MAX);
        merge_segment_results(
            searches.into_iter(),
            limit,
            false,
            memory.as_deref(),
            None,
            |d| d,
        )
        .await
        .unwrap()
    }

    #[tokio::test]
    async fn search_prepared_segments_ub_pruning_parity_matrix() {
        use datafusion_physical_plan::metrics::ExecutionPlanMetricsSet;
        use lance_index::prefilter::NoFilter;
        use lance_index::scalar::inverted::prepare_bm25_query;

        use crate::io::exec::fts::matches::PreparedMatch;
        use crate::io::exec::utils::IndexMetrics;

        // 6 segments covering skewed hot, uniform, equal-score ties, separated/missing
        // terms (so phrase0/phrase1 reject candidates), and negative caller floor.
        let per_seg = (0..6usize)
            .map(|seg| {
                (0..64usize)
                    .map(|doc| match seg {
                        5 if doc < 12 => "alpha beta alpha beta alpha beta alpha beta common",
                        5 if doc < 16 => "alpha gap beta common",
                        2 | 3 if doc < 10 => "alpha beta common",
                        2 | 3 if doc < 12 => "alpha common",
                        _ => "alpha beta common filler filler filler filler filler filler filler filler",
                    })
                    .map(str::to_string)
                    .collect()
            })
            .collect();
        let (_ds, indices) =
            build_multi_segment_fts_dataset("memory://fts_ub_parity_matrix", per_seg).await;
        let pre_filter: Arc<dyn PreFilter> = Arc::new(NoFilter);
        let metrics_set = ExecutionPlanMetricsSet::new();
        let index_metrics = Arc::new(IndexMetrics::new(&metrics_set, 0));
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 * 1024 * 1024));

        // Put equal-score tie segments (2, 3) before hot tail (5) so tiebreak
        // must keep lower original ordinals even though segment 5 runs first.
        let layouts: &[(&str, &[usize])] = &[
            ("tail_hot_with_ties", &[2, 3, 0, 1, 4, 5]),
            ("early_hot_with_ties", &[5, 2, 3, 0, 1, 4]),
            ("uniform_ties", &[0, 1, 2, 3]),
        ];
        type ParityCase<'a> = (
            &'a str,
            &'a [&'a str],
            Operator,
            Option<u32>,
            Option<usize>,
            f32,
            Option<f32>,
            bool,
        );
        #[rustfmt::skip]
        let cases: &[ParityCase<'_>] = &[
            ("or_top5",     &["alpha", "beta"],  Operator::Or,  None,    Some(5), 1.0, None,        false),
            ("or_top1_tie", &["alpha", "beta"],  Operator::Or,  None,    Some(1), 1.0, None,        false),
            ("and_top5",    &["alpha", "beta"],  Operator::And, None,    Some(5), 1.0, None,        false),
            ("phrase0",     &["alpha", "beta"],  Operator::And, Some(0), Some(5), 1.0, None,        false),
            ("phrase1",     &["alpha", "beta"],  Operator::And, Some(1), Some(5), 1.0, None,        false),
            ("repeated_or", &["alpha", "alpha"], Operator::Or,  None,    Some(5), 1.0, None,        false),
            ("neg_floor",   &["common"],         Operator::Or,  None,    Some(5), 1.0, Some(-10.0), false),
            ("pos_floor",   &["alpha", "beta"],  Operator::Or,  None,    Some(5), 1.0, Some(0.5),   false),
            ("limit_zero",  &["alpha", "beta"],  Operator::Or,  None,    Some(0), 1.0, None,        false),
            ("unbounded",   &["alpha", "beta"],  Operator::Or,  None,    None,    1.0, None,        false),
            ("wand_factor", &["alpha", "beta"],  Operator::Or,  None,    Some(5), 1.5, None,        false),
            ("mem_or",      &["alpha", "beta"],  Operator::Or,  None,    Some(5), 1.0, None,        true),
        ];

        let metrics_dyn: Arc<dyn MetricsCollector> = index_metrics.clone();
        for &(layout_name, order) in layouts {
            let ordered: Vec<Arc<InvertedIndex>> =
                order.iter().map(|&i| indices[i].clone()).collect();
            for &(name, terms, operator, slop, limit, wand_factor, floor, use_mem) in cases {
                let mut params = FtsSearchParams::new()
                    .with_limit(limit)
                    .with_wand_factor(wand_factor);
                params.phrase_slop = slop;
                let tokens = Tokens::new(
                    terms.iter().map(|s| (*s).to_string()).collect(),
                    ordered[0].tokenizer().doc_type(),
                );
                let query = Arc::new(
                    prepare_bm25_query(&ordered, tokens, &params, None, None)
                        .await
                        .unwrap(),
                );
                let prepared = Arc::new(PreparedMatch {
                    query,
                    params: Arc::new(params),
                    operator,
                });
                let memory = use_mem.then(|| FtsSearchMemory::for_pool(&pool).unwrap());
                let fut = search_prepared_segments(
                    &ordered,
                    prepared.clone(),
                    pre_filter.clone(),
                    index_metrics.clone(),
                    floor,
                    false,
                    memory.clone(),
                );
                assert_send(&fut);
                let actual = fut.await.unwrap();
                let oracle = oracle_search_segments(
                    &ordered,
                    &prepared,
                    &pre_filter,
                    &metrics_dyn,
                    floor,
                    memory,
                )
                .await;
                assert_eq!(
                    doc_keys(&actual),
                    doc_keys(&oracle),
                    "layout={layout_name} case={name}"
                );
            }
        }

        // Deterministic k=1 tie: higher ordinal publishes exact score first; lower ordinal wins.
        let tie_params = Arc::new(FtsSearchParams::new().with_limit(Some(1)));
        let tie_tokens = Tokens::new(vec!["alpha".to_string()], indices[2].tokenizer().doc_type());
        let tie_q = Arc::new(
            prepare_bm25_query(&indices[2..=3], tie_tokens, &tie_params, None, None)
                .await
                .unwrap(),
        );
        let tie_floor = SharedScoreFloor::new(None);
        let hi_hits = indices[3]
            .bm25_search_prepared_documents_with_shared_floor(
                tie_q.clone(),
                tie_params.clone(),
                Operator::Or,
                pre_filter.clone(),
                index_metrics.clone(),
                None,
                Some(tie_floor.shared_atomic()),
                None,
            )
            .await
            .unwrap();
        assert_eq!(tie_floor.load(), Some(hi_hits[0].score.0));
        let lo_hits = indices[2]
            .bm25_search_prepared_documents_with_shared_floor(
                tie_q,
                tie_params,
                Operator::Or,
                pre_filter.clone(),
                index_metrics.clone(),
                None,
                Some(tie_floor.shared_atomic()),
                None,
            )
            .await
            .unwrap();
        let lo_row = lo_hits[0].row_id;
        assert_eq!(hi_hits[0].score.0.to_bits(), lo_hits[0].score.0.to_bits());
        let merged = merge_segment_results(
            vec![
                std::future::ready(Ok((1, hi_hits))).boxed(),
                std::future::ready(Ok((0, lo_hits))).boxed(),
            ]
            .into_iter(),
            1,
            false,
            None,
            Some(&tie_floor),
            |d| d,
        )
        .await
        .unwrap();
        assert_eq!(merged[0].row_id, lo_row);

        // Non-finite caller floor must still return InvalidInput rather than skipping.
        let params = Arc::new(FtsSearchParams::new().with_limit(Some(5)));
        let tokens = Tokens::new(vec!["alpha".to_string()], indices[0].tokenizer().doc_type());
        let query = Arc::new(
            prepare_bm25_query(&indices[..2], tokens, &params, None, None)
                .await
                .unwrap(),
        );
        let prepared = Arc::new(PreparedMatch {
            query,
            params,
            operator: Operator::Or,
        });
        assert!(matches!(
            search_prepared_segments(
                &indices[..2],
                prepared,
                pre_filter,
                index_metrics,
                Some(f32::NAN),
                false,
                None,
            )
            .await
            .unwrap_err(),
            Error::InvalidInput { .. }
        ));
    }

    #[tokio::test]
    async fn search_prepared_segments_prunes_cold_segments_before_io() {
        use datafusion_physical_plan::metrics::ExecutionPlanMetricsSet;
        use lance_index::prefilter::NoFilter;
        use lance_index::scalar::inverted::prepare_bm25_query;

        use crate::io::exec::fts::matches::PreparedMatch;
        use crate::io::exec::utils::IndexMetrics;

        // Ensure segment count always exceeds default parallelism so cold segments
        // are deterministically queued behind the hot segments on any core count.
        let total_segments = segment_parallelism(None) + 6;
        let hot_start = total_segments - 2;
        let make_docs = || -> Vec<Vec<String>> {
            (0..total_segments)
                .map(|seg| {
                    let text = if seg >= hot_start {
                        "alpha alpha alpha alpha alpha alpha"
                    } else {
                        "alpha filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler filler"
                    };
                    vec![text.to_string(); 48]
                })
                .collect()
        };
        let pre_filter: Arc<dyn PreFilter> = Arc::new(NoFilter);
        let metrics_set = ExecutionPlanMetricsSet::new();
        let index_metrics = Arc::new(IndexMetrics::new(&metrics_set, 0));
        let metrics_dyn: Arc<dyn MetricsCollector> = index_metrics.clone();
        let params = Arc::new(FtsSearchParams::new().with_limit(Some(5)));

        async fn prepare(
            indices: &[Arc<InvertedIndex>],
            p: &Arc<FtsSearchParams>,
        ) -> Arc<PreparedMatch> {
            let tokens = Tokens::new(vec!["alpha".to_string()], indices[0].tokenizer().doc_type());
            Arc::new(PreparedMatch {
                query: Arc::new(
                    prepare_bm25_query(indices, tokens, p, None, None)
                        .await
                        .unwrap(),
                ),
                params: p.clone(),
                operator: Operator::Or,
            })
        }

        let (ds, indices) =
            build_multi_segment_fts_dataset("memory://fts_pre_io_pruning", make_docs()).await;
        let prepared = prepare(&indices, &params).await;
        let pruned = search_prepared_segments(
            &indices,
            prepared,
            pre_filter.clone(),
            index_metrics.clone(),
            None,
            false,
            None,
        )
        .await
        .unwrap();

        let (_oracle_ds, oracle_indices) =
            build_multi_segment_fts_dataset("memory://fts_pre_io_oracle", make_docs()).await;
        let oracle_prepared = prepare(&oracle_indices, &params).await;
        let oracle = oracle_search_segments(
            &oracle_indices,
            &oracle_prepared,
            &pre_filter,
            &metrics_dyn,
            None,
            None,
        )
        .await;

        assert_eq!(doc_keys(&pruned), doc_keys(&oracle));
        let _ = ds;

        // Isolate pre-I/O pruning from live WAND threshold sharing: with
        // `limit = None` and a finite caller floor strictly between the cold
        // segment upper bound and the hot segment score, both paths pass the
        // exact same cutoff to WAND (`shared_threshold == None`), so fewer reads
        // can only come from skipping cold segments before native search starts.
        let floor_params = Arc::new(FtsSearchParams::new().with_limit(None));
        let (iso_ds, iso_indices) =
            build_multi_segment_fts_dataset("memory://fts_pre_io_isolated", make_docs()).await;
        let iso_prepared = prepare(&iso_indices, &floor_params).await;
        let cold_ub = iso_indices[0]
            .cached_bm25_upper_bound(&iso_prepared.query, &floor_params, Operator::Or, None)
            .await
            .unwrap();
        let hot_ub = iso_indices[hot_start]
            .cached_bm25_upper_bound(&iso_prepared.query, &floor_params, Operator::Or, None)
            .await
            .unwrap();
        assert!(
            cold_ub < hot_ub,
            "expected cold_ub ({cold_ub}) < hot_ub ({hot_ub})"
        );
        let caller_floor = (cold_ub + hot_ub) * 0.5;
        assert!(cold_ub < caller_floor && caller_floor < hot_ub);

        let _ = iso_ds.io_stats_incremental();
        let iso_pruned = search_prepared_segments(
            &iso_indices,
            iso_prepared,
            pre_filter.clone(),
            index_metrics,
            Some(caller_floor),
            false,
            None,
        )
        .await
        .unwrap();
        let iso_pruned_io = iso_ds.io_stats_incremental();

        let (iso_oracle_ds, iso_oracle_indices) =
            build_multi_segment_fts_dataset("memory://fts_pre_io_isolated_oracle", make_docs())
                .await;
        let iso_oracle_prepared = prepare(&iso_oracle_indices, &floor_params).await;
        let _ = iso_oracle_ds.io_stats_incremental();
        let iso_oracle = oracle_search_segments(
            &iso_oracle_indices,
            &iso_oracle_prepared,
            &pre_filter,
            &metrics_dyn,
            Some(caller_floor),
            None,
        )
        .await;
        let iso_oracle_io = iso_oracle_ds.io_stats_incremental();

        assert_eq!(doc_keys(&iso_pruned), doc_keys(&iso_oracle));
        assert!(
            !iso_pruned.is_empty(),
            "expected hot segment hits above caller_floor ({caller_floor})"
        );
        assert!(
            iso_pruned_io.read_iops < iso_oracle_io.read_iops,
            "expected isolated pre-I/O pruning read_iops ({}) < unpruned ({})",
            iso_pruned_io.read_iops,
            iso_oracle_io.read_iops
        );
    }

    #[tokio::test]
    async fn cold_two_segment_dominated_dense_segment_attempt1_and_attempt2_pruning() {
        use datafusion::execution::memory_pool::{GreedyMemoryPool, UnboundedMemoryPool};
        use datafusion_physical_plan::metrics::ExecutionPlanMetricsSet;
        use lance_index::prefilter::NoFilter;
        use lance_index::scalar::inverted::prepare_bm25_query;

        use crate::io::exec::utils::IndexMetrics;

        // Segment 0: dense low-score ties (long docs, freq=1)
        // Segment 1: high-score ties (short docs, freq=8) -> higher UB, scheduled FIRST!
        // Under finite pool, Seg 1 runs first, establishes SharedScoreFloor, and Seg 0 is
        // pruned BEFORE payload I/O (pruned_before_payload_io == 1).
        // Under UnboundedMemoryPool, both segments overlap (max_in_flight_segments >= 2,
        // already_in_flight >= 1).
        let make_docs = || -> Vec<Vec<String>> {
            let mut seg0 = Vec::with_capacity(500);
            for _ in 0..500 {
                let mut s = String::from("alpha");
                for j in 0..80 {
                    s.push_str(&format!(" pad{j}"));
                }
                seg0.push(s);
            }
            let mut seg1 = Vec::with_capacity(60);
            for _ in 0..60 {
                seg1.push("alpha alpha alpha alpha alpha alpha alpha alpha".to_string());
            }
            vec![seg0, seg1]
        };

        for (label, use_unbounded) in [("finite_serial", false), ("unbounded_concurrent", true)] {
            let (_ds, indices) = build_multi_segment_fts_dataset(
                &format!("memory://ld3078_2seg_dom_{label}"),
                make_docs(),
            )
            .await;
            let pre_filter: Arc<dyn PreFilter> = Arc::new(NoFilter);
            let metrics_set = ExecutionPlanMetricsSet::new();
            let index_metrics = Arc::new(IndexMetrics::new(&metrics_set, 0));
            let metrics_dyn: Arc<dyn MetricsCollector> = index_metrics.clone();
            let params = Arc::new(FtsSearchParams::new().with_limit(Some(20)));
            let tokens = Tokens::new(vec!["alpha".to_string()], indices[0].tokenizer().doc_type());
            let prepared = Arc::new(PreparedMatch {
                query: Arc::new(
                    prepare_bm25_query(&indices, tokens, &params, None, None)
                        .await
                        .unwrap(),
                ),
                params: params.clone(),
                operator: Operator::Or,
            });
            let pool: Arc<dyn MemoryPool> = if use_unbounded {
                Arc::new(UnboundedMemoryPool::default())
            } else {
                Arc::new(GreedyMemoryPool::new(64 << 20))
            };
            let memory = FtsSearchMemory::for_pool(&pool);
            let (results, stats) =
                stable_segment_test_stats::scope(search_prepared_segments_with_stable_row_ids(
                    &indices,
                    prepared.clone(),
                    pre_filter.clone(),
                    index_metrics.clone(),
                    1.0,
                    FtsStableRowIdResolver::StoredIds,
                    pool.clone(),
                    memory,
                ))
                .await;
            let results = results.unwrap();
            let oracle =
                oracle_search_segments(&indices, &prepared, &pre_filter, &metrics_dyn, None, None)
                    .await;
            assert_eq!(
                doc_keys(&results),
                doc_keys(&oracle),
                "parity failed for {label}"
            );
            assert_eq!(
                stats.ub_available, 2,
                "both segments must have cached_bm25_upper_bound available for {label}"
            );
            if !use_unbounded {
                assert_eq!(
                    stats.pruned_before_payload_io, 1,
                    "queued dominated dense segment MUST be pruned before payload I/O under finite pool"
                );
                assert_eq!(stats.max_in_flight_segments, 1);
                assert_eq!(stats.already_in_flight, 0);
            } else if segment_parallelism(None) >= 2 {
                assert!(
                    stats.max_in_flight_segments >= 2,
                    "UnboundedMemoryPool must overlap segment execution when parallelism >= 2 (got {})",
                    stats.max_in_flight_segments
                );
                assert!(stats.already_in_flight >= 1);
            } else {
                assert_eq!(stats.max_in_flight_segments, 1);
            }
            drop(results);
            assert_eq!(pool.reserved(), 0);
        }
    }

    #[tokio::test]
    async fn boost_0_8_cross_segment_rounding_collision_is_not_pruned() {
        use datafusion::execution::memory_pool::GreedyMemoryPool;
        use datafusion_physical_plan::metrics::ExecutionPlanMetricsSet;
        use lance_index::prefilter::NoFilter;
        use lance_index::scalar::inverted::query::normalize_fts_score;
        use lance_index::scalar::inverted::{Scorer, prepare_bm25_query};

        use crate::io::exec::utils::IndexMetrics;

        // Construct N=10,000 docs (avgdl=10.0), df=500 for term "collide":
        // - Seg 0 (smaller _rowaddr, LOWER raw score): 250 docs of (tf=5, dl=5)
        //   + 250 filler docs of dl=15 + 4,500 filler docs of dl=10 (5,000 docs, total_tokens=50,000).
        // - Seg 1 (larger _rowaddr, HIGHER raw score): 250 docs of (tf=8, dl=10)
        //   + 4,750 filler docs of dl=10 (5,000 docs, total_tokens=50,000).
        // At N=10,000, df=500, avgdl=10.0:
        //   raw(tf=5, dl=5) = 0x40b755fa < raw(tf=8, dl=10) = 0x40b755fb,
        //   YET (raw * 0.8_f32) collides to the EXACT same boosted f32 (0x4092ab2f)!
        // Because Seg 1 has higher UB, `plan_segments_by_upper_bound` runs Seg 1 FIRST.
        // Under `SharedScoreFloor`, `exclusive_scaled_score_floor(boosted, 0.8).next_up()`
        // equals 0x40b755fa, so Seg 0 (ub == 0x40b755fa) MUST NOT be pruned and its
        // smaller _rowaddr docs MUST win all top-20 slots!
        let make_doc = |tf: usize, dl: usize| -> String {
            let mut parts = Vec::with_capacity(dl);
            parts.extend(std::iter::repeat_n("collide", tf));
            parts.extend(std::iter::repeat_n("pad", dl - tf));
            parts.join(" ")
        };
        let mut seg0 = Vec::with_capacity(5000);
        for _ in 0..250 {
            seg0.push(make_doc(5, 5));
        }
        for _ in 0..250 {
            seg0.push(make_doc(0, 15));
        }
        for _ in 0..4500 {
            seg0.push(make_doc(0, 10));
        }
        let mut seg1 = Vec::with_capacity(5000);
        for _ in 0..250 {
            seg1.push(make_doc(8, 10));
        }
        for _ in 0..4750 {
            seg1.push(make_doc(0, 10));
        }

        let (_ds, indices) = build_multi_segment_fts_dataset(
            "memory://ld3078_2seg_boost_0_8_collision",
            vec![seg0, seg1],
        )
        .await;
        let pre_filter: Arc<dyn PreFilter> = Arc::new(NoFilter);
        let metrics_set = ExecutionPlanMetricsSet::new();
        let index_metrics = Arc::new(IndexMetrics::new(&metrics_set, 0));
        let params = Arc::new(FtsSearchParams::new().with_limit(Some(20)));
        let tokens = Tokens::new(
            vec!["collide".to_string()],
            indices[0].tokenizer().doc_type(),
        );
        let prepared = Arc::new(PreparedMatch {
            query: Arc::new(
                prepare_bm25_query(&indices, tokens, &params, None, None)
                    .await
                    .unwrap(),
            ),
            params: params.clone(),
            operator: Operator::Or,
        });
        let scorer = prepared.query.scorer();
        let qw = scorer.query_weight("collide");
        let raw_seg0 = qw * scorer.doc_weight(5, 5);
        let raw_seg1 = qw * scorer.doc_weight(8, 10);
        let boost = 0.8_f32;
        assert!(
            raw_seg0 < raw_seg1,
            "expected Seg 0 raw ({raw_seg0:?} 0x{:08x}) < Seg 1 raw ({raw_seg1:?} 0x{:08x})",
            raw_seg0.to_bits(),
            raw_seg1.to_bits()
        );
        assert_eq!(
            normalize_fts_score(raw_seg0 * boost).to_bits(),
            normalize_fts_score(raw_seg1 * boost).to_bits(),
            "expected real BM25 * 0.8 rounding collision"
        );

        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 << 20));
        let memory = FtsSearchMemory::for_pool(&pool);
        let (results, stats) =
            stable_segment_test_stats::scope(search_prepared_segments_with_stable_row_ids(
                &indices,
                prepared.clone(),
                pre_filter.clone(),
                index_metrics.clone(),
                boost,
                FtsStableRowIdResolver::StoredIds,
                pool.clone(),
                memory,
            ))
            .await;
        let results = results.unwrap();
        assert_eq!(
            stats.pruned_before_payload_io, 0,
            "Seg 0 collides to exact boosted score and MUST NOT be pruned"
        );
        assert_eq!(results.len(), 20);
        // Seg 0 owns fragment 0 (row_addr 0..250); Seg 1 owns fragment 1 (row_addr >= 1<<32).
        // All 20 winners MUST come from Seg 0 (smallest _rowaddr)!
        for (i, doc) in results.iter().enumerate() {
            assert_eq!(
                doc.row_id, i as u64,
                "winner {i} must come from Seg 0 (smaller _rowaddr) despite lower raw BM25 score"
            );
            assert_eq!(
                doc.score.0.to_bits(),
                normalize_fts_score(raw_seg0 * boost).to_bits()
            );
        }
        drop(results);
        assert_eq!(pool.reserved(), 0);
    }
}
