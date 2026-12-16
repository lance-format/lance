// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashSet;
use std::sync::Arc;

use arrow_schema::DataType;
use futures::{FutureExt, StreamExt, TryStreamExt, future::BoxFuture, stream};
use lance_index::{
    metrics::NoOpMetricsCollector,
    pb::{VectorIndexDetails, vector_index_details::Compression},
    prefilter::PreFilter,
    vector::{Query, VectorIndex},
};
use lance_linalg::distance::DistanceType;
use lance_select::{MaskDomain, RowAddrMask, RowAddrTreeMap};
use lance_table::format::{Fragment, IndexMetadata};
use roaring::RoaringBitmap;
use uuid::Uuid;

use crate::dataset::SnapshotIdentity;
use crate::dataset::rowids::{DomainMask, translate_addr_treemap_to_row_ids};
use crate::index::DatasetIndexExt;
use crate::index::append::is_definition_only_segment;
use crate::index::loading::DatasetIndexInternalExt;
use crate::index::prefilter::DatasetPreFilter;
use crate::index::vector::details::{
    derive_vector_index_type, metric_type_from_index_metadata, vector_index_distance_scales,
};
use crate::index::vector::utils::{
    default_distance_type_for, get_vector_dim, get_vector_type, validate_distance_type_for,
};
use crate::index::vector::vector_segments_are_address_domain;
use crate::index::visibility::IndexVisibility;
use crate::io::exec::knn::{SegmentPreFilter, check_segment_contract, segment_ownership_mask};
use crate::{Dataset, Error, Result};

use super::{RowIdMode, VectorQueryContract};

/// Request parameters for resolving a snapshot-bound vector search target.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct VectorTargetRequest {
    /// Name of the fixed-size list vector column to search.
    pub column: String,
    /// Optional distance metric requested by the caller. When `None`, the
    /// selected index's metric (or the column element type's default metric for
    /// flat searches) is used.
    pub requested_metric: Option<DistanceType>,
    /// Optional explicit set of index segment UUIDs to search. When `Some`,
    /// must be non-empty and reference segments from a single logical index on
    /// `column`.
    pub index_segments: Option<Vec<Uuid>>,
    /// Optional physical fragment IDs restricting query scope. When `None` and
    /// `index_segments` is `Some`, only the named segments are searched
    /// (without reading unindexed tail fragments).
    pub requested_fragments: Option<RoaringBitmap>,
    /// When `true`, omit unindexed tail fragments from fallback coverage.
    /// Stale overlay rows are still excluded from indexed results.
    pub fast_search: bool,
}

/// An opened vector index segment and its current snapshot's live ownership,
/// in whichever identity domain the segment stores.
pub struct ResolvedVectorSegment {
    pub(crate) dataset: Arc<Dataset>,
    pub(crate) metadata: IndexMetadata,
    pub(crate) index: Arc<dyn VectorIndex>,
    /// Live rows owned by this segment, in whichever domain the segment
    /// stores (see [`segment_ownership_mask`]), or `None` when the segment has
    /// no fragment bitmap and needs no per-segment restriction.
    pub(crate) ownership_mask: Option<Arc<RowAddrMask>>,
}

impl ResolvedVectorSegment {
    /// Committed metadata for this segment on the resolved snapshot.
    pub fn metadata(&self) -> &IndexMetadata {
        &self.metadata
    }

    /// Opened vector index handle used for partition selection and search.
    pub fn index(&self) -> &Arc<dyn VectorIndex> {
        &self.index
    }

    /// Current live ownership mask in logical row-ID space, when restricted.
    pub fn ownership_mask(&self) -> Option<&Arc<RowAddrMask>> {
        self.ownership_mask.as_ref()
    }
}

/// Query-wide physical coverage on a resolved snapshot, independent of each
/// segment's individual ownership mask.
#[derive(Clone, Debug)]
pub enum QueryCoverageScope {
    /// Search the requested fragments (or the entire snapshot when unscoped).
    /// Fragment-reuse compaction or stale unknown coverage can force a full
    /// flat search within the requested scope.
    FullTable {
        fallback_fragments: Vec<Fragment>,
        stale_overlay_addrs: Option<Arc<RowAddrTreeMap>>,
        force_full_flat: bool,
    },
    /// Search only the explicitly named segments without reading unindexed tail
    /// fragments.
    ExplicitSegmentsOnly {
        stale_overlay_addrs: Option<Arc<RowAddrTreeMap>>,
    },
    /// Search the explicitly named segments and read any remaining requested
    /// fragments via flat scan.
    ExplicitSegmentsWithFragments {
        requested_fragments: RoaringBitmap,
        fallback_fragments: Vec<Fragment>,
        stale_overlay_addrs: Option<Arc<RowAddrTreeMap>>,
    },
}

impl QueryCoverageScope {
    /// Physical row addresses whose indexed vectors were superseded by newer
    /// data overlays and must be excluded from ANN results and replayed flat.
    pub fn stale_overlay_addrs(&self) -> Option<&Arc<RowAddrTreeMap>> {
        match self {
            Self::FullTable {
                stale_overlay_addrs,
                ..
            }
            | Self::ExplicitSegmentsOnly {
                stale_overlay_addrs,
            }
            | Self::ExplicitSegmentsWithFragments {
                stale_overlay_addrs,
                ..
            } => stale_overlay_addrs.as_ref(),
        }
    }

    /// Unindexed or fallback fragments that must be scanned flat alongside
    /// indexed segments.
    pub fn fallback_fragments(&self) -> &[Fragment] {
        match self {
            Self::FullTable {
                fallback_fragments, ..
            }
            | Self::ExplicitSegmentsWithFragments {
                fallback_fragments, ..
            } => fallback_fragments.as_slice(),
            Self::ExplicitSegmentsOnly { .. } => &[],
        }
    }

    /// Whether index coverage cannot safely answer the requested scope and a
    /// full flat scan over `fallback_fragments()` is required.
    pub fn forces_full_flat(&self) -> bool {
        matches!(
            self,
            Self::FullTable {
                force_full_flat: true,
                ..
            }
        )
    }
}

/// Snapshot-bound vector index handles, distance scaling, and flat-tail
/// coverage resolved for one vector query target.
pub struct ResolvedVectorTarget {
    pub(crate) dataset: Arc<Dataset>,
    pub(crate) column: String,
    pub(crate) segments: Vec<ResolvedVectorSegment>,
    /// Distance metric used by all resolved segments (or fallback flat search).
    pub index_metric: DistanceType,
    /// Native input distance scale of the index. Multiply an exact metric
    /// distance by this factor to express bounds or flat scores in the index's
    /// raw distance units (e.g., `2.0` for quantized cosine indices scored as
    /// squared L2 on unit vectors).
    pub distance_scale: f32,
    /// Output scale factor applied to raw index distances when returning
    /// unrefined scores (e.g., `0.5` for `IVF_RQ` cosine indices so returned
    /// distances match cosine units; `1.0` otherwise).
    pub output_distance_scale: f32,
    /// Element data type of the fixed-size list vector column.
    pub element_type: DataType,
    /// Vector dimension of the column.
    pub dimension: usize,
    /// Row-ID mode of the resolved snapshot.
    pub row_id_mode: RowIdMode,
    /// Whether these segments store row addresses rather than row ids. The
    /// masks pushed into their own search are consulted against the
    /// identifiers the partitions actually store, so they are built in this
    /// domain; `search_vector_segment` translates the hits back.
    pub address_domain: bool,
    /// Query contract shared by all opened segments (`None` for flat-only or
    /// empty targets).
    pub contract: Option<VectorQueryContract>,
    pub(crate) coverage: QueryCoverageScope,
    pub(crate) requested_fragments: Option<RoaringBitmap>,
}

/// A query-level prefilter in the logical row-ID domain of a resolved vector
/// target.
pub struct VectorPreFilter {
    pub(crate) dataset: Arc<Dataset>,
    pub(crate) filter: Arc<DatasetPreFilter>,
    pub(crate) has_requested_fragments: bool,
}

impl VectorPreFilter {
    /// Snapshot dataset handle this prefilter is bound to.
    pub fn dataset(&self) -> &Arc<Dataset> {
        &self.dataset
    }

    /// Underlying query-level [`DatasetPreFilter`].
    pub fn dataset_prefilter(&self) -> &Arc<DatasetPreFilter> {
        &self.filter
    }
}

impl ResolvedVectorTarget {
    /// Snapshot dataset handle this target is bound to.
    pub fn dataset(&self) -> &Arc<Dataset> {
        &self.dataset
    }

    /// Name of the resolved vector column.
    pub fn column(&self) -> &str {
        &self.column
    }

    /// Manifest version of the resolved snapshot.
    pub fn manifest_version(&self) -> u64 {
        self.dataset.manifest.version
    }

    /// Immutable revision identity of the resolved snapshot, if available.
    pub fn snapshot_identity(&self) -> Option<SnapshotIdentity> {
        self.dataset.snapshot_identity()
    }

    /// Opened vector index segments available on this snapshot.
    pub fn segments(&self) -> &[ResolvedVectorSegment] {
        &self.segments
    }

    /// Coverage scope, unindexed tail fragments, and stale overlay addresses.
    pub fn coverage(&self) -> &QueryCoverageScope {
        &self.coverage
    }

    /// Build a query-level prefilter bound to this resolved snapshot.
    ///
    /// The mask is built in whichever domain these segments store, because it
    /// is pushed into the index's own search and consulted against a
    /// partition's stored rows before anything translates them. A predicate
    /// mask arrives in the domain `domain` names, so it is translated into the
    /// segments' domain whenever the two differ -- in either direction, since
    /// a caller may hand either kind to either kind of segment. The stale
    /// overlay block, which is always addresses, follows the same rule. Keep
    /// the original predicate mask for flat replay.
    pub async fn query_prefilter(
        &self,
        filter: Option<BoxFuture<'static, Result<Arc<RowAddrMask>>>>,
        domain: MaskDomain,
    ) -> Result<VectorPreFilter> {
        let dataset = &self.dataset;
        let stable_row_ids = dataset.manifest.uses_stable_row_ids();
        let translates_to_row_ids = !self.address_domain && stable_row_ids;
        let filter = match (filter, domain, stable_row_ids) {
            // An address predicate against row-id-domain segments.
            (Some(filter), MaskDomain::RowAddress, true) if !self.address_domain => {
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
            // A row-id predicate against address-domain segments. Left
            // untranslated it is compared with the addresses a partition
            // stores and selects whatever happens to collide: nothing, for
            // every row past the first fragment.
            (Some(filter), MaskDomain::RowId, true) if self.address_domain => {
                let dataset = dataset.clone();
                Some(
                    async move {
                        let mask = filter.await?;
                        DomainMask::row_ids(mask)
                            .into_domain(&dataset, MaskDomain::RowAddress)
                            .await
                    }
                    .boxed(),
                )
            }
            (filter, _, _) => filter,
        };
        let all_segments_owned = !self.segments.is_empty()
            && self
                .segments
                .iter()
                .all(|segment| segment.ownership_mask.is_some());
        let mut prefilter = if let Some(fragments) = &self.requested_fragments {
            DatasetPreFilter::new_restricted_to_fragments(
                dataset.clone(),
                fragments.clone(),
                filter,
                self.address_domain,
            )
        } else if all_segments_owned {
            // Every segment carries its cached ownership+deletion mask, so
            // intersecting each segment's mask covers deletions without
            // spawning a redundant per-query deletion union across fragments.
            DatasetPreFilter::new_filter_only(filter)
        } else {
            let indices: Vec<_> = self
                .segments
                .iter()
                .map(|segment| segment.metadata.clone())
                .collect();
            DatasetPreFilter::new_with_filter_future(
                dataset.clone(),
                &indices,
                filter,
                self.address_domain,
            )
        };
        if let Some(stale) = self.coverage.stale_overlay_addrs() {
            let stale = if translates_to_row_ids {
                translate_addr_treemap_to_row_ids(dataset, stale).await?
            } else {
                stale.as_ref().clone()
            };
            prefilter = prefilter.with_overlay_block(RowAddrMask::from_block(stale));
        }
        Ok(VectorPreFilter {
            dataset: dataset.clone(),
            filter: Arc::new(prefilter),
            has_requested_fragments: self.requested_fragments.is_some(),
        })
    }
}

/// Restrict `query_prefilter` to the live rows owned by `segment`.
///
/// Both arguments must originate from the same [`ResolvedVectorTarget`].
pub fn intersect_segment_ownership(
    query_prefilter: &VectorPreFilter,
    segment: &ResolvedVectorSegment,
) -> Result<Arc<dyn PreFilter>> {
    if !Arc::ptr_eq(&query_prefilter.dataset, &segment.dataset) {
        return Err(Error::invalid_input(
            "vector segment and prefilter must come from the same resolved target",
        ));
    }
    let base = query_prefilter.filter.clone();
    if let Some(mask) = &segment.ownership_mask {
        let segment_filter = if query_prefilter.has_requested_fragments {
            SegmentPreFilter::with_mask(base, mask.clone())
        } else {
            SegmentPreFilter::new(base, mask.clone())
        };
        return Ok(Arc::new(segment_filter));
    }
    Ok(base)
}

impl Dataset {
    /// Resolve vector index handles, distance scaling, and flat-tail coverage
    /// bound to this dataset snapshot.
    pub async fn resolve_vector_target(
        &self,
        request: &VectorTargetRequest,
    ) -> Result<ResolvedVectorTarget> {
        let (vector_type, element_type) = get_vector_type(self.schema(), &request.column)?;
        if !matches!(vector_type, DataType::FixedSizeList(_, _)) {
            return Err(Error::not_supported(
                "snapshot-bound vector retrieval requires fixed-size list vectors",
            ));
        }
        let dimension = get_vector_dim(self.schema(), &request.column)?;
        let column_id = self.schema().field_id(request.column.as_str())?;

        let requested = request.requested_fragments.as_ref().map(|ids| {
            self.fragments()
                .iter()
                .filter(|fragment| ids.contains(fragment.id as u32))
                .cloned()
                .collect::<Vec<_>>()
        });
        let fragments = requested.as_deref().unwrap_or_else(|| self.fragments());
        let indices = self.load_indices().await?;

        let mut chosen_index_metric = None;
        let mut selected = if let Some(requested_segments) = request.index_segments.as_ref() {
            if requested_segments.is_empty() {
                return Err(Error::invalid_input(
                    "explicit vector segment selection cannot be empty",
                ));
            }
            let requested_set: HashSet<Uuid> = requested_segments.iter().copied().collect();
            let requested_index_segments: Vec<IndexMetadata> = indices
                .iter()
                .filter(|idx| requested_set.contains(&idx.uuid))
                .cloned()
                .collect();
            if requested_index_segments.len() != requested_set.len() {
                let found: HashSet<Uuid> = requested_index_segments
                    .iter()
                    .map(|idx| idx.uuid)
                    .collect();
                let missing: Vec<String> = requested_set
                    .difference(&found)
                    .map(ToString::to_string)
                    .collect();
                return Err(Error::invalid_input(format!(
                    "requested unknown vector index segments: {missing:?}"
                )));
            }
            if requested_index_segments
                .iter()
                .any(|idx| idx.fields.first() != Some(&column_id))
            {
                return Err(Error::invalid_input(format!(
                    "requested segment does not belong to vector column '{}'",
                    request.column
                )));
            }
            let index_name = requested_index_segments[0].name.clone();
            if requested_index_segments
                .iter()
                .any(|idx| idx.name != index_name)
            {
                return Err(Error::invalid_input(
                    "requested vector segments must belong to a single logical index",
                ));
            }
            chosen_index_metric = requested_index_segments
                .iter()
                .find_map(metric_type_from_index_metadata);
            let relevant = retain_relevant_segments(
                requested_index_segments,
                request.requested_fragments.as_ref(),
            );
            if relevant.is_empty() {
                None
            } else {
                let index_metric = if is_definition_only_segment(&relevant[0]) {
                    metric_type_from_index_metadata(&relevant[0]).ok_or_else(|| {
                        Error::not_supported(format!(
                            "vector search requires current vector index details for definition-only segment {}",
                            relevant[0].uuid
                        ))
                    })?
                } else if let Some(metric) = metric_type_from_index_metadata(&relevant[0]) {
                    metric
                } else {
                    self.open_vector_index(
                        request.column.as_str(),
                        &relevant[0].uuid,
                        &NoOpMetricsCollector,
                    )
                    .await?
                    .metric_type()
                };
                if let Some(user_metric) = request.requested_metric
                    && user_metric != index_metric
                {
                    return Err(Error::invalid_input(format!(
                        "requested metric {user_metric:?} does not match selected vector segments metric {index_metric:?}"
                    )));
                }
                Some((index_name, relevant, index_metric))
            }
        } else {
            let candidates = indices.iter().filter(|idx| {
                idx.fields.first() == Some(&column_id)
                    && crate::index::segment::index_type_is_known(idx)
                    && (request.requested_metric != Some(DistanceType::Cosine)
                        || crate::index::segment::segment_may_be_vector(idx))
            });
            let mut matched = None;
            for candidate in candidates {
                let index_metric = if let Some(metric) = metric_type_from_index_metadata(candidate)
                {
                    metric
                } else {
                    self.open_vector_index(
                        request.column.as_str(),
                        &candidate.uuid,
                        &NoOpMetricsCollector,
                    )
                    .await?
                    .metric_type()
                };
                match request.requested_metric {
                    None => {
                        matched = Some((candidate, index_metric));
                        break;
                    }
                    Some(user_metric) if user_metric == index_metric => {
                        matched = Some((candidate, index_metric));
                        break;
                    }
                    Some(_) => continue,
                }
            }
            match matched {
                Some((index, index_metric)) => {
                    chosen_index_metric = Some(index_metric);
                    let all_segments = self.load_indices_by_name(&index.name).await?;
                    let relevant = retain_relevant_segments(
                        all_segments,
                        request.requested_fragments.as_ref(),
                    );
                    let covered = indexed_fragment_union(&relevant);
                    if !relevant.is_empty() && !covered.is_empty() {
                        Some((index.name.clone(), relevant, index_metric))
                    } else {
                        None
                    }
                }
                None => None,
            }
        };

        // Explicit segment selection may omit a contributor to an FRI-compacted
        // destination fragment. When fragments are explicitly requested, force
        // full flat coverage over those fragments rather than returning partial
        // results.
        let mut force_full_flat = false;
        if request.index_segments.is_some()
            && request.requested_fragments.is_some()
            && let Some((name, segments, _)) = &selected
        {
            let selected_ids: HashSet<Uuid> = segments.iter().map(|s| s.uuid).collect();
            let covered = indexed_fragment_union(segments);
            if has_unselected_fri_contributor(&indices, name, &selected_ids, &covered) {
                selected = None;
                force_full_flat = true;
            }
        }

        let default_metric = request
            .requested_metric
            .or(chosen_index_metric
                .filter(|metric| validate_distance_type_for(*metric, &element_type).is_ok()))
            .unwrap_or_else(|| default_distance_type_for(&element_type));

        let (mut metadata, index_metric, mut fallback_fragments) = match selected {
            Some((name, mut metadata, index_metric)) => {
                metadata.retain(|segment| !is_definition_only_segment(segment));
                let fallback = if request.fast_search {
                    Vec::new()
                } else if request.requested_fragments.is_some() {
                    let covered = indexed_fragment_union(&metadata);
                    fragments
                        .iter()
                        .filter(|fragment| !covered.contains(fragment.id as u32))
                        .cloned()
                        .collect()
                } else if request.index_segments.is_some() {
                    Vec::new()
                } else {
                    self.unindexed_fragments(&name).await?
                };
                (metadata, index_metric, fallback)
            }
            None => {
                let fallback = if request.fast_search
                    || (request.index_segments.is_some() && request.requested_fragments.is_none())
                {
                    Vec::new()
                } else {
                    fragments.to_vec()
                };
                (Vec::new(), default_metric, fallback)
            }
        };
        validate_distance_type_for(index_metric, &element_type)?;

        let dataset = Arc::new(self.clone());
        let segment_only =
            request.index_segments.is_some() && request.requested_fragments.is_none();
        let visibility = IndexVisibility::from_segments(dataset.clone(), &metadata, fragments)?;
        if visibility.has_stale_unknown_coverage() {
            if segment_only {
                return Err(Error::not_supported(
                    "cannot answer segment-only vector search when a segment with unknown fragment coverage has stale overlay rows",
                ));
            }
            force_full_flat = true;
            metadata.clear();
            fallback_fragments = fragments.to_vec();
        }
        let stale_overlay_addrs = (!force_full_flat && !visibility.is_empty())
            .then(|| Arc::new(visibility.physical_selection()));

        let coverage = match (
            force_full_flat,
            &request.index_segments,
            &request.requested_fragments,
        ) {
            (false, Some(_), Some(requested_fragments)) => {
                QueryCoverageScope::ExplicitSegmentsWithFragments {
                    requested_fragments: requested_fragments.clone(),
                    fallback_fragments,
                    stale_overlay_addrs,
                }
            }
            (false, Some(_), None) => QueryCoverageScope::ExplicitSegmentsOnly {
                stale_overlay_addrs,
            },
            (true, _, _) | (false, None, _) => QueryCoverageScope::FullTable {
                fallback_fragments,
                stale_overlay_addrs,
                force_full_flat,
            },
        };

        let segments: Vec<ResolvedVectorSegment> = stream::iter(metadata)
            .map(|metadata| {
                let dataset = &dataset;
                let column = &request.column;
                async move {
                    let index = dataset
                        .open_vector_index_from_metadata_for_query(
                            column,
                            &metadata,
                            &NoOpMetricsCollector,
                        )
                        .await?;
                    let ownership_mask = segment_ownership_mask(dataset, &metadata).await?;
                    Ok::<_, Error>(ResolvedVectorSegment {
                        dataset: dataset.clone(),
                        metadata,
                        index,
                        ownership_mask,
                    })
                }
            })
            .buffered(lance_core::utils::tokio::get_num_compute_intensive_cpus().max(1))
            .try_collect()
            .await?;

        let mut contract = None;
        for segment in &segments {
            check_segment_contract(
                &mut contract,
                segment.metadata.uuid,
                VectorQueryContract::of_index(segment.index.as_ref()),
            )?;
            if segment.index.metric_type() != index_metric {
                return Err(Error::index(format!(
                    "vector index segment {} uses {:?}, expected {index_metric:?}",
                    segment.metadata.uuid,
                    segment.index.metric_type()
                )));
            }
        }

        let (distance_scale, output_distance_scale) = vector_index_distance_scales(
            index_metric,
            segments.iter().map(|segment| segment.index.index_type()),
            segments.iter().map(|segment| &segment.metadata),
        );

        Ok(ResolvedVectorTarget {
            row_id_mode: RowIdMode::of_dataset(self),
            address_domain: vector_segments_are_address_domain(
                segments.iter().map(|segment| &segment.metadata),
            )?,
            dataset,
            column: request.column.clone(),
            segments,
            index_metric,
            distance_scale,
            output_distance_scale,
            element_type,
            dimension,
            contract: contract.map(|(_, contract)| contract),
            coverage,
            requested_fragments: request.requested_fragments.clone(),
        })
    }
}

/// Filter index segments to those whose fragment coverage overlaps `scope` (or
/// whose coverage is unknown).
fn retain_relevant_segments(
    segments: Vec<IndexMetadata>,
    scope: Option<&RoaringBitmap>,
) -> Vec<IndexMetadata> {
    let Some(scope) = scope else {
        return segments;
    };
    segments
        .into_iter()
        .filter(|segment| {
            segment
                .fragment_bitmap
                .as_ref()
                .is_none_or(|bitmap| !bitmap.is_disjoint(scope))
        })
        .collect()
}

/// Union of known fragment bitmaps across `segments`.
fn indexed_fragment_union(segments: &[IndexMetadata]) -> RoaringBitmap {
    let mut covered = RoaringBitmap::new();
    for segment in segments {
        if let Some(bitmap) = &segment.fragment_bitmap {
            covered |= bitmap;
        }
    }
    covered
}

/// Return `true` when tagged FRI is present and an unselected sibling segment
/// of `index_name` still contributes to a fragment in `covered`.
pub(super) fn has_unselected_fri_contributor(
    all_indices: &[IndexMetadata],
    index_name: &str,
    selected_uuids: &HashSet<Uuid>,
    covered: &RoaringBitmap,
) -> bool {
    if !all_indices
        .iter()
        .any(lance_table::system_index::frag_reuse::metadata::is_tagged)
    {
        return false;
    }
    all_indices.iter().any(|index| {
        index.name == index_name
            && !selected_uuids.contains(&index.uuid)
            && index
                .fragment_bitmap
                .as_ref()
                .is_some_and(|bitmap| !bitmap.is_disjoint(covered))
    })
}

/// Validate that a quantized refinement factor is supported by `segments`.
pub(super) fn validate_quantized_refinement<'a>(
    query: &Query,
    segments: impl IntoIterator<Item = &'a IndexMetadata>,
    factor: u32,
) -> Result<()> {
    if factor == 0 {
        return Err(Error::invalid_input(
            "quantized refine factor cannot be zero",
        ));
    }
    let candidate_count = query
        .k
        .checked_mul(query.refine_factor.unwrap_or(1) as usize)
        .and_then(|count| count.checked_mul(factor as usize))
        .ok_or_else(|| {
            Error::invalid_input(format!(
                "quantized refinement candidate count overflows: k={}, quantized_refine_factor={factor}, exact_refine_factor={}",
                query.k,
                query.refine_factor.unwrap_or(1)
            ))
        })?;
    for segment in segments {
        let unsupported = || {
            Error::not_supported(format!(
                "quantized refinement requires an IVF_RQ flat, IVF_SQ, or IVF_HNSW_SQ index, got {} (segment {})",
                segment
                    .index_details
                    .as_ref()
                    .map(|details| derive_vector_index_type(details))
                    .unwrap_or_else(|| "legacy index".to_string()),
                segment.uuid
            ))
        };
        let raw_details = segment.index_details.as_ref().ok_or_else(unsupported)?;
        let details = raw_details
            .to_msg::<VectorIndexDetails>()
            .map_err(|error| {
                Error::index(format!(
                    "invalid vector index details for segment {}: {error}",
                    segment.uuid
                ))
            })?;
        match &details.compression {
            Some(Compression::Rq(_)) if details.hnsw_index_config.is_none() => {}
            Some(Compression::Sq(sq)) => {
                if sq.num_bits != 8 {
                    return Err(Error::not_supported(format!(
                        "quantized refinement requires SQ8, got SQ num_bits={}",
                        sq.num_bits
                    )));
                }
                if details.hnsw_index_config.is_some()
                    && let Some(ef) = query.ef
                    && ef < candidate_count
                {
                    return Err(Error::invalid_input(format!(
                        "ef must be greater than or equal to the quantized refinement candidate count: ef={ef}, candidate_count={candidate_count}"
                    )));
                }
            }
            _ => return Err(unsupported()),
        }
    }
    Ok(())
}
