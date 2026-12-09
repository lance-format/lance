// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::{cmp::Ordering, collections::HashSet, sync::Arc};

use futures::{FutureExt, future::BoxFuture};
use lance_core::utils::address::RowAddress;
use lance_index::{
    metrics::MetricsCollector,
    prefilter::PreFilter,
    scalar::inverted::{
        InvertedIndex, MemBM25Scorer, PreparedBm25Query,
        builder::ScoredDoc,
        prepare_bm25_query_with_operator,
        query::{FtsSearchParams, Operator, Tokens, uses_fuzzy_expansion},
        tokenizer::DocumentGranularity,
    },
};
use lance_select::{MaskDomain, RowAddrMask, RowAddrTreeMap};
use lance_table::format::{Fragment, IndexMetadata};
use roaring::RoaringBitmap;
use uuid::Uuid;

use crate::dataset::SnapshotIdentity;
use crate::dataset::rowids::{
    live_row_addr_to_row_id_lookup, translate_addr_treemap_to_row_ids,
    translate_row_id_plain_mask_to_row_addrs,
};
use crate::index::scalar::inverted::{load_segments, resolve_named_fts_index};
use crate::index::{DatasetIndexExt, prefilter::DatasetPreFilter, visibility::IndexVisibility};
use crate::io::exec::fts::{
    matches::PreparedMatch,
    segments::{
        cutoff_may_be_tied, cutoff_tie_unresolved, filter_segments_for_prefilter,
        fts_completes_cutoff_ties, fts_segments_are_address_domain, open_fts_segments,
        search_prepared_segments, translate_legacy_row_ids, widen_limit_for_tie_rerank,
    },
};
use crate::{Dataset, Error, Result};

use super::snapshot::has_unselected_fri_contributor;
use super::{RowIdMode, ScoreDomain};

/// Local FTS segment search results in logical row-ID space (`MaskDomain::RowId`)
/// and descending BM25 score order.
#[derive(Debug, Clone, PartialEq)]
pub struct FtsCandidates {
    /// Document granularity of the matched index.
    pub granularity: DocumentGranularity,
    /// Logical row IDs of matching documents.
    pub row_ids: Vec<u64>,
    /// Element coordinates for list-element matches, aligned with `row_ids`.
    pub doc_paths: Option<Vec<Vec<u32>>>,
    /// BM25 relevance scores in descending order.
    pub scores: Vec<f32>,
    /// Coordinate domain of `row_ids` (always [`MaskDomain::RowId`]).
    pub coordinate_domain: MaskDomain,
    /// Score domain of `scores` (always [`ScoreDomain::Score`]).
    pub score_domain: ScoreDomain,
}

impl FtsCandidates {
    /// Number of candidate matches.
    pub fn len(&self) -> usize {
        self.row_ids.len()
    }

    /// Whether there are no matches.
    pub fn is_empty(&self) -> bool {
        self.row_ids.is_empty()
    }
}

/// One opened FTS index segment together with its stored posting identity domain.
pub struct ResolvedFtsSegment {
    pub metadata: IndexMetadata,
    pub index: Arc<InvertedIndex>,
    /// Identity domain stored by this segment's posting lists.
    pub domain: MaskDomain,
}

/// Snapshot-bound indexed search target for one FTS field and document granularity.
pub struct ResolvedFtsTarget {
    dataset: Arc<Dataset>,
    /// Resolved column name.
    pub column: String,
    /// Opened inverted index segments.
    pub segments: Vec<ResolvedFtsSegment>,
    /// Document granularity of the resolved index.
    pub granularity: DocumentGranularity,
    /// Row-ID mode of the resolved snapshot.
    pub row_id_mode: RowIdMode,
    /// Fragments needing flat evaluation. Empty for explicit segment-only targets.
    pub uncovered_fragments: Vec<Fragment>,
    /// Physical addresses whose indexed contents were superseded by newer data
    /// overlays and must be excluded from indexed hits and replayed flat.
    pub stale_overlay_addrs: Option<Arc<RowAddrTreeMap>>,
    /// Whether incomplete FRI coverage or unknown stale coverage requires full
    /// flat evaluation over `uncovered_fragments`.
    pub force_full_flat: bool,
    indexed_fragments: Option<RoaringBitmap>,
    address_domain: bool,
}

/// Resolve snapshot-bound FTS segments and coverage for one column and document
/// granularity without constructing a DataFusion plan.
///
/// Supplying `index_segments` without `requested_fragments` resolves a
/// segment-only target (`uncovered_fragments` is empty). Supplying both checks
/// fragment-reuse coverage and forces full flat fallback if an unselected
/// sibling segment still contributes to a requested fragment.
pub async fn resolve_fts_target(
    dataset: &Arc<Dataset>,
    column: &str,
    granularity: DocumentGranularity,
    index_name: Option<&str>,
    index_segments: Option<&[Uuid]>,
    requested_fragments: Option<&RoaringBitmap>,
    metrics: &dyn MetricsCollector,
) -> Result<ResolvedFtsTarget> {
    let inferred_name = if index_name.is_none() {
        if let Some(segments) = index_segments {
            let first = segments.first().ok_or_else(|| {
                Error::invalid_input("explicit FTS segment selection cannot be empty")
            })?;
            Some(
                dataset
                    .load_indices()
                    .await?
                    .iter()
                    .find(|segment| &segment.uuid == first)
                    .ok_or_else(|| Error::invalid_input(format!("unknown FTS segment {first}")))?
                    .name
                    .clone(),
            )
        } else {
            None
        }
    } else {
        None
    };

    let mut metadata = if let Some(name) = index_name.or(inferred_name.as_deref()) {
        if name.is_empty() {
            return Err(Error::invalid_input("FTS index_name must not be empty"));
        }
        let resolved = resolve_named_fts_index(dataset, name).await?;
        resolved.validate_target(dataset, column, granularity)?;
        resolved.segments.to_vec()
    } else {
        load_segments(dataset, column, granularity)
            .await?
            .unwrap_or_default()
    };

    let selected = index_segments.map(|segments| segments.iter().copied().collect::<HashSet<_>>());
    if let Some(selected) = &selected {
        if selected.is_empty() {
            return Err(Error::invalid_input(
                "explicit FTS segment selection cannot be empty",
            ));
        }
        metadata.retain(|segment| selected.contains(&segment.uuid));
        if metadata.len() != selected.len() {
            return Err(Error::invalid_input(format!(
                "the requested FTS segments do not belong to one index on {column}"
            )));
        }
    }

    let segment_only = selected.is_some() && requested_fragments.is_none();
    let fragments: Vec<Fragment> = dataset
        .fragments()
        .iter()
        .filter(|fragment| {
            requested_fragments.is_none_or(|scope| scope.contains(fragment.id as u32))
        })
        .cloned()
        .collect();
    let live_fragments = dataset.table_state.fragment_bitmap.as_ref();
    let indexed_fragments = metadata
        .iter()
        .try_fold(RoaringBitmap::new(), |mut coverage, segment| {
            coverage |= segment.effective_fragment_bitmap(live_fragments)?;
            Some(coverage)
        })
        .map(|coverage| match requested_fragments {
            Some(scope) => coverage & scope,
            None => coverage,
        });

    let missing_contributor = if let (Some(selected), Some(covered), Some(segment)) =
        (&selected, &indexed_fragments, metadata.first())
        && requested_fragments.is_some()
    {
        let all_indices = dataset.load_indices().await?;
        has_unselected_fri_contributor(&all_indices, &segment.name, selected, covered)
    } else {
        false
    };

    let visibility = IndexVisibility::from_segments(dataset.clone(), &metadata, &fragments)?;
    let replay_unknown = if visibility.has_stale_unknown_coverage() {
        if segment_only {
            return Err(Error::not_supported(
                "cannot answer segment-only FTS search when a segment with unknown fragment coverage has stale overlay rows",
            ));
        }
        true
    } else {
        false
    };

    let force_full_flat =
        missing_contributor || (!segment_only && indexed_fragments.is_none()) || replay_unknown;
    let stale_overlay_addrs = (!force_full_flat && !visibility.is_empty())
        .then(|| Arc::new(visibility.physical_selection()));
    let uncovered_fragments = if force_full_flat {
        metadata.clear();
        fragments
    } else if segment_only {
        Vec::new()
    } else {
        fragments
            .into_iter()
            .filter(|fragment| {
                indexed_fragments
                    .as_ref()
                    .is_none_or(|covered| !covered.contains(fragment.id as u32))
            })
            .collect()
    };

    let address_domain = fts_segments_are_address_domain(dataset, &metadata)?;
    let opened = open_fts_segments(dataset, column, &metadata, metrics).await?;
    let segments = metadata
        .into_iter()
        .zip(opened)
        .map(|(metadata, index)| {
            let domain = if metadata.results_are_row_addrs() {
                MaskDomain::RowAddress
            } else {
                MaskDomain::RowId
            };
            ResolvedFtsSegment {
                metadata,
                index,
                domain,
            }
        })
        .collect();

    Ok(ResolvedFtsTarget {
        row_id_mode: RowIdMode::of_dataset(dataset),
        dataset: dataset.clone(),
        column: column.to_owned(),
        segments,
        granularity,
        uncovered_fragments,
        stale_overlay_addrs,
        force_full_flat,
        indexed_fragments,
        address_domain,
    })
}

impl ResolvedFtsTarget {
    /// Snapshot dataset handle this target is bound to.
    pub fn dataset(&self) -> &Arc<Dataset> {
        &self.dataset
    }

    /// Manifest version of the resolved snapshot.
    pub fn manifest_version(&self) -> u64 {
        self.dataset.manifest.version
    }

    /// Immutable revision identity of the resolved snapshot, if available.
    pub fn snapshot_identity(&self) -> Option<SnapshotIdentity> {
        self.dataset.snapshot_identity()
    }

    /// Identity domain of the resolved segments' posting lists.
    pub fn posting_domain(&self) -> MaskDomain {
        if self.address_domain {
            MaskDomain::RowAddress
        } else {
            MaskDomain::RowId
        }
    }

    /// Build the canonical vocabulary and BM25 statistics over the opened
    /// segments.
    ///
    /// For distributed fuzzy queries, prepare once over the full corpus and
    /// pass the resulting [`PreparedBm25Query`] to
    /// [`search_prepared_fts_segments`].
    pub async fn prepare_query(
        &self,
        tokens: Tokens,
        params: &FtsSearchParams,
        operator: Operator,
        global_scorer: Option<Arc<MemBM25Scorer>>,
        metrics: &dyn MetricsCollector,
    ) -> Result<PreparedBm25Query> {
        if global_scorer.is_some() && uses_fuzzy_expansion(params.fuzziness) {
            return Err(Error::invalid_input(
                "a scorer alone does not specify the canonical fuzzy vocabulary",
            ));
        }
        let indices: Vec<_> = self
            .segments
            .iter()
            .map(|segment| segment.index.clone())
            .collect();
        prepare_bm25_query_with_operator(
            &indices,
            tokens,
            params,
            operator,
            Some(metrics),
            global_scorer,
        )
        .await
    }
}

/// Search the indexed segments of a single-field FTS query without building a
/// DataFusion `ExecutionPlan`.
///
/// Supply corpus-wide `global_scorer` statistics when searching a segment
/// subset. The optional `filter` is translated automatically when its
/// `filter_domain` differs from the opened segments' posting domain on a
/// stable-row-ID dataset. Current values from `target.uncovered_fragments` and
/// `target.stale_overlay_addrs` must be evaluated separately for complete
/// results.
#[allow(clippy::too_many_arguments)]
pub async fn search_fts_segments(
    target: &ResolvedFtsTarget,
    tokens: Tokens,
    params: FtsSearchParams,
    operator: Operator,
    filter: Option<BoxFuture<'static, Result<Arc<RowAddrMask>>>>,
    filter_domain: MaskDomain,
    global_scorer: Option<Arc<MemBM25Scorer>>,
    metrics: Arc<dyn MetricsCollector>,
) -> Result<FtsCandidates> {
    if target.segments.is_empty() || params.limit == Some(0) {
        return Ok(fts_candidates(target.granularity, Vec::new()));
    }
    let prepared = target
        .prepare_query(tokens, &params, operator, global_scorer, metrics.as_ref())
        .await?;
    search_prepared_fts_segments(
        target,
        Arc::new(prepared),
        params,
        operator,
        filter,
        filter_domain,
        metrics,
    )
    .await
}

/// Search a resolved FTS segment set using a precomputed vocabulary and BM25
/// scorer (`PreparedBm25Query`).
///
/// `params` and `operator` must agree with how `prepared` was built.
pub async fn search_prepared_fts_segments(
    target: &ResolvedFtsTarget,
    prepared: Arc<PreparedBm25Query>,
    mut params: FtsSearchParams,
    operator: Operator,
    filter: Option<BoxFuture<'static, Result<Arc<RowAddrMask>>>>,
    filter_domain: MaskDomain,
    metrics: Arc<dyn MetricsCollector>,
) -> Result<FtsCandidates> {
    if target.segments.is_empty() || params.limit == Some(0) {
        return Ok(fts_candidates(target.granularity, Vec::new()));
    }

    let dataset = &target.dataset;
    let stable_row_ids = dataset.manifest.uses_stable_row_ids();
    let posting_domain = target.posting_domain();

    let filter = match (filter, filter_domain, posting_domain, stable_row_ids) {
        (Some(filter), MaskDomain::RowAddress, MaskDomain::RowId, true) => {
            let dataset = dataset.clone();
            Some(
                async move {
                    let mask = filter.await?;
                    let ids = match mask.as_ref() {
                        RowAddrMask::AllowList(rows) => RowAddrMask::from_allowed(
                            translate_addr_treemap_to_row_ids(&dataset, rows).await?,
                        ),
                        RowAddrMask::BlockList(rows) => RowAddrMask::from_block(
                            translate_addr_treemap_to_row_ids(&dataset, rows).await?,
                        ),
                    };
                    Ok(Arc::new(ids))
                }
                .boxed(),
            )
        }
        (Some(filter), MaskDomain::RowId, MaskDomain::RowAddress, true) => {
            let dataset = dataset.clone();
            Some(
                async move {
                    let mask = filter.await?;
                    let addrs = translate_row_id_plain_mask_to_row_addrs(
                        &dataset,
                        Arc::unwrap_or_clone(mask),
                    )
                    .await?;
                    Ok(Arc::new(addrs))
                }
                .boxed(),
            )
        }
        (filter, _, _, _) => filter,
    };

    let metadata: Vec<IndexMetadata> = target
        .segments
        .iter()
        .map(|segment| segment.metadata.clone())
        .collect();
    let mut prefilter = if let Some(scope) = &target.indexed_fragments {
        DatasetPreFilter::new_restricted_to_fragments_in_domain(
            dataset.clone(),
            scope.clone(),
            filter,
            target.address_domain,
        )
    } else {
        DatasetPreFilter::new_with_filter_future_in_domain(
            dataset.clone(),
            &metadata,
            filter,
            target.address_domain,
        )
    };

    let deleted_fragments =
        target
            .segments
            .iter()
            .fold(RoaringBitmap::new(), |mut deleted, segment| {
                deleted |= segment.index.deleted_fragments();
                deleted
            });
    if !deleted_fragments.is_empty() {
        prefilter.set_deleted_fragments(deleted_fragments);
    }

    if let Some(stale) = &target.stale_overlay_addrs {
        let stale = if !target.address_domain && stable_row_ids {
            translate_addr_treemap_to_row_ids(dataset, stale).await?
        } else {
            stale.as_ref().clone()
        };
        prefilter = prefilter.with_overlay_block(RowAddrMask::from_block(stale));
    }

    prefilter.wait_for_ready().await?;
    if prefilter.selects_nothing() {
        return Ok(fts_candidates(target.granularity, Vec::new()));
    }

    let indices: Vec<Arc<InvertedIndex>> = target
        .segments
        .iter()
        .map(|segment| segment.index.clone())
        .collect();
    let indices = filter_segments_for_prefilter(
        dataset,
        &indices,
        &metadata,
        &prefilter,
        target.address_domain,
    )
    .await;
    if indices.is_empty() {
        return Ok(fts_candidates(target.granularity, Vec::new()));
    }

    let requested_limit = params.limit;
    let completing_ties = fts_completes_cutoff_ties(dataset);
    params.limit = widen_limit_for_tie_rerank(requested_limit, completing_ties);
    let prefilter = Arc::new(prefilter);

    let search = |search_params: FtsSearchParams| {
        search_prepared_segments(
            &indices,
            Arc::new(PreparedMatch {
                query: prepared.clone(),
                params: Arc::new(search_params),
                operator,
            }),
            prefilter.clone(),
            metrics.clone(),
            None,
            false,
        )
    };

    let mut documents = search(params.clone()).await?;
    if cutoff_may_be_tied(documents.len(), requested_limit, params.limit) {
        let mut scores: Vec<f32> = documents.iter().map(|doc| doc.score.0).collect();
        scores.sort_unstable_by(|left, right| right.total_cmp(left));
        if cutoff_tie_unresolved(&scores, requested_limit, params.limit) {
            // Rows beyond the widened cap may tie and rank earlier in physical
            // `_rowaddr` order; rerun without a cap to complete the tie group
            // identically to `MatchQueryExec`.
            documents = search(params.with_limit(None)).await?;
        }
    }

    if !target.address_domain {
        // Legacy row-ID segments translate hits into `_rowaddr` before cutoff
        // tie-breaking so selection order matches `MatchQueryExec`.
        translate_legacy_row_ids(dataset, &mut documents).await?;
    }

    documents.retain(|doc| !doc.score.0.is_nan());
    if completing_ties {
        // Match `scored_documents_batch`: settle cutoff ties in physical
        // `_rowaddr` order before translating surviving rows to logical row IDs.
        documents.sort_unstable_by(compare_scored_docs);
        if let Some(limit) = requested_limit {
            documents.truncate(limit);
        }
    }

    if stable_row_ids && !documents.is_empty() {
        let fragment_ids: HashSet<u32> = documents
            .iter()
            .map(|doc| RowAddress::from(doc.row_id).fragment_id())
            .collect();
        let lookup = live_row_addr_to_row_id_lookup(dataset, fragment_ids).await?;
        documents.retain_mut(|doc| {
            if let Some(id) = lookup(doc.row_id) {
                doc.row_id = id;
                true
            } else {
                false
            }
        });
    }

    Ok(fts_candidates(target.granularity, documents))
}

fn compare_scored_docs(left: &ScoredDoc, right: &ScoredDoc) -> Ordering {
    right
        .score
        .0
        .total_cmp(&left.score.0)
        .then_with(|| left.row_id.cmp(&right.row_id))
        .then_with(|| left.doc_index.cmp(&right.doc_index))
}

fn fts_candidates(granularity: DocumentGranularity, documents: Vec<ScoredDoc>) -> FtsCandidates {
    let mut doc_paths =
        (granularity != DocumentGranularity::Row).then(|| Vec::with_capacity(documents.len()));
    let mut row_ids = Vec::with_capacity(documents.len());
    let mut scores = Vec::with_capacity(documents.len());
    for document in documents {
        row_ids.push(document.row_id);
        scores.push(document.score.0);
        if let Some(paths) = &mut doc_paths {
            paths.push(document.doc_index);
        }
    }
    FtsCandidates {
        granularity,
        row_ids,
        doc_paths,
        scores,
        coordinate_domain: MaskDomain::RowId,
        score_domain: ScoreDomain::Score,
    }
}
