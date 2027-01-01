// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Replacement data shared by scalar segment optimization and physical merges.

use std::borrow::Cow;
use std::cell::LazyCell;
use std::collections::HashMap;
use std::sync::Arc;

use datafusion::execution::SendableRecordBatchStream;
use datafusion::execution::memory_pool::MemoryPool;
use lance_index::frag_reuse::CompactFragReuseIndex;
use lance_index::progress::IndexBuildProgress;
use lance_index::scalar::bloomfilter::{
    BloomFilterIndex, BloomFilterScanSummary, merge_bloomfilter_indices,
    read_bloomfilter_file_info, read_bloomfilter_scan_summary, read_bloomfilter_zone_fragments,
};
use lance_index::scalar::lance_format::LanceIndexStore;
use lance_index::scalar::zoned::read_zone_file_fragments;
use lance_index::scalar::zonemap::{
    ZONEMAP_INDEX_FILENAME, ZoneMapIndex, collect_zonemap_sources_with_remapping,
    merge_zonemap_indices_with_filters,
};
use lance_index::scalar::{OldIndexDataFilter, TrainingCriteria};
use lance_select::{RowAddrTreeMap, RowSetOps};
use lance_table::format::overlay::staleness::remove_overlay_stale_frags;
use lance_table::format::{Fragment, IndexMetadata};
use roaring::RoaringBitmap;
use uuid::Uuid;

use super::segment_merge::{
    MergeSources, RowMergeKind, downcast_sources, effective_coverage, open_dyn_source,
};
use super::{TrainingRows, TrainingScanOptions, scan_training_data};
use crate::dataset::index::LanceIndexStoreExt;
use crate::dataset::optimize::remapping::{
    MAX_NEW_SUMMARY_BYTES, bloom_filter_geometry, open_budgeted_source_store,
    open_budgeted_source_store_for_inspection, supports_repair, total_summary_bytes,
};
use crate::dataset::overlay::{
    collect_overlay_stale_frags, collect_overlay_stale_rows_for_segment, overlaid_fragments,
};
use crate::dataset::rowids::translate_addr_treemap_to_row_ids;
use crate::index::append::{build_old_data_filter, fragment_reuse_affects_segments};
use crate::index::frag_reuse::StagedRemappingPlans;
use crate::index::segment::{
    copied_minor_version, segment_has_bloomfilter_details, segment_has_zonemap_details,
};
use crate::{Dataset, Error, Result};

/// A physical row merge has one filter per source. The selection and output
/// coverage are derived together, including both appended and replacement rows.
pub(in crate::index) struct RowMergePlan {
    pub(super) kind: RowMergeKind,
    pub output_coverage: RoaringBitmap,
    pub source_filters: Vec<Option<OldIndexDataFilter>>,
    pub new_data: Option<TrainingRows>,
}

impl RowMergePlan {
    pub(in crate::index) async fn take_training_stream(
        &mut self,
        dataset: &Dataset,
        column: &str,
        criteria: &TrainingCriteria,
    ) -> Result<Option<SendableRecordBatchStream>> {
        self.take_training_stream_with_pool(dataset, column, criteria, None)
            .await
    }

    pub(in crate::index) async fn take_training_stream_with_pool(
        &mut self,
        dataset: &Dataset,
        column: &str,
        criteria: &TrainingCriteria,
        memory_pool: Option<Arc<dyn MemoryPool>>,
    ) -> Result<Option<SendableRecordBatchStream>> {
        let Some(rows) = self.new_data.take() else {
            return Ok(None);
        };
        scan_training_data(
            dataset,
            column,
            criteria,
            Some(rows),
            TrainingScanOptions {
                memory_pool,
                ..Default::default()
            },
        )
        .await
        .map(Some)
    }
}

/// Summary indices replace every zone (and its null data) in an affected fragment.
pub(super) struct SummaryMergePlan {
    pub output_coverage: RoaringBitmap,
    pub retained_fragments: Vec<RoaringBitmap>,
    pub training_fragments: Vec<Fragment>,
}

/// Bind one physical strategy to the source order its filters describe.
pub(in crate::index) struct ScalarMergePlan<'a> {
    sources: &'a MergeSources<'a>,
    strategy: MergeStrategy,
}

enum MergeStrategy {
    Rows(RowMergePlan),
    ZoneMap(SummaryMergePlan),
    BloomFilter(SummaryMergePlan),
}

/// A newly written file inherits the input generation only if it reused old data.
pub(in crate::index) struct MergeOutput {
    pub coverage: RoaringBitmap,
    pub index: super::BuiltScalarIndex,
    pub copied_minor_version: Option<u32>,
}

impl<'a> ScalarMergePlan<'a> {
    pub(in crate::index) async fn rows(
        dataset: &Dataset,
        sources: &'a MergeSources<'a>,
        refresh: &RefreshScope,
        live_coverage: Option<&HashMap<Uuid, RoaringBitmap>>,
        unindexed: &[Fragment],
        kind: RowMergeKind,
    ) -> Result<Self> {
        let segments = sources.segments();
        // FTS trains on addresses, but its stored document domain determines
        // whether to filter deletion vectors.
        let address_domain = kind != RowMergeKind::Inverted
            || super::shared_segment_domain(dataset, "Inverted", segments)?;
        let (stale, selection) = refresh
            .row_replacements(dataset, unindexed, address_domain)
            .await?;
        let live = dataset.load_fragment_bitmap().await?;
        let live = live.as_ref();
        let mut coverage = RoaringBitmap::new();
        let mut filters = Vec::with_capacity(segments.len());
        for segment in segments {
            // A projected source already exposes live addresses. Only an unprojected
            // source can still refer to retired fragments in its stored bitmap.
            let (keep, retired) = if let Some(projected) = live_coverage {
                let keep = projected.get(&segment.uuid).ok_or_else(|| {
                    Error::internal(format!(
                        "live coverage missing for segment {}",
                        segment.uuid
                    ))
                })?;
                (Cow::Borrowed(keep), RoaringBitmap::new())
            } else {
                let keep = segment.effective_fragment_bitmap(live).ok_or_else(|| {
                    Error::invalid_input(format!(
                        "CreateIndex: segment {} is missing fragment coverage",
                        segment.uuid
                    ))
                })?;
                (
                    Cow::Owned(keep),
                    segment.deleted_fragment_bitmap(live).unwrap_or_default(),
                )
            };
            coverage |= keep.as_ref();
            let filter = build_old_data_filter(dataset, &keep, &retired, address_domain).await?;
            filters.push(exclude_stale_rows(dataset, filter, &stale).await?);
        }
        coverage |= &refresh.rescan_fragments;
        coverage.extend(unindexed.iter().map(|fragment| fragment.id as u32));
        let plan = RowMergePlan {
            kind,
            output_coverage: coverage,
            source_filters: filters,
            new_data: (!refresh.is_empty() || !unindexed.is_empty()).then_some(selection),
        };
        Ok(Self {
            sources,
            strategy: MergeStrategy::Rows(plan),
        })
    }

    pub(in crate::index) async fn staged_fm_merge(
        dataset: &Dataset,
        sources: &'a MergeSources<'a>,
    ) -> Result<Self> {
        let segments = sources.segments();
        let live_fragments = dataset.load_fragment_bitmap().await?;
        // Pure merges preserve values from the source snapshot. A deletion
        // in a still-live fragment can be undone before committing this segment.
        let mut coverage = RoaringBitmap::new();
        let mut filters = Vec::with_capacity(segments.len());
        for (segment, to_keep) in segments
            .iter()
            .zip(effective_coverage(dataset, segments).await?)
        {
            coverage |= &to_keep;
            filters.push(Some(OldIndexDataFilter::Fragments {
                to_keep,
                to_remove: segment
                    .deleted_fragment_bitmap(&live_fragments)
                    .unwrap_or_default(),
            }));
        }
        let plan = RowMergePlan {
            kind: RowMergeKind::Fm,
            output_coverage: coverage,
            source_filters: filters,
            new_data: None,
        };
        Ok(Self {
            sources,
            strategy: MergeStrategy::Rows(plan),
        })
    }

    pub(in crate::index) async fn summary(
        dataset: &Dataset,
        sources: &'a MergeSources<'a>,
        refresh: &RefreshScope,
        unindexed: &[Fragment],
    ) -> Result<Self> {
        let segments = sources.segments();
        let training_fragments = refresh.fragments_to_scan(dataset, unindexed).await?;
        let replaced: RoaringBitmap = training_fragments.iter().map(|f| f.id as u32).collect();
        let mut retained_fragments = effective_coverage(dataset, segments).await?;
        let mut output_coverage = replaced.clone();
        for retained in &mut retained_fragments {
            *retained -= &replaced;
            output_coverage |= &*retained;
        }
        let plan = SummaryMergePlan {
            output_coverage,
            retained_fragments,
            training_fragments,
        };
        let strategy = if segment_has_zonemap_details(segments[0]) {
            MergeStrategy::ZoneMap(plan)
        } else if segment_has_bloomfilter_details(segments[0]) {
            MergeStrategy::BloomFilter(plan)
        } else {
            return Err(Error::internal(format!(
                "No physical merge adapter for {}",
                segments[0].name
            )));
        };
        Ok(Self { sources, strategy })
    }

    pub(in crate::index) async fn execute(
        self,
        dataset: &Dataset,
        staged: Option<&StagedRemappingPlans>,
        uuid: Uuid,
        progress: Arc<dyn IndexBuildProgress>,
    ) -> Result<MergeOutput> {
        let Self { sources, strategy } = self;
        let segments = sources.segments();
        // A source used only for settings contributes no old layout to the output.
        let copied_minor_version = segments
            .iter()
            .enumerate()
            .filter_map(|(i, source)| {
                let retained = match &strategy {
                    MergeStrategy::Rows(plan) => !plan.source_filters[i]
                        .as_ref()
                        .is_some_and(OldIndexDataFilter::has_empty_allowlist),
                    MergeStrategy::ZoneMap(plan) | MergeStrategy::BloomFilter(plan) => {
                        !plan.retained_fragments[i].is_empty()
                    }
                };
                retained.then(|| copied_minor_version(source))
            })
            .min();
        let store = LanceIndexStore::from_dataset_for_new(dataset, &uuid)?;
        let (coverage, created) = match strategy {
            MergeStrategy::Rows(mut plan) => {
                let created = plan
                    .execute(dataset, sources, &store, staged, progress)
                    .await?;
                (plan.output_coverage, created)
            }
            MergeStrategy::ZoneMap(plan) => {
                let created = super::zonemap::open_and_merge_segments(
                    dataset,
                    segments,
                    sources.field_path(),
                    &plan,
                    staged,
                    &store,
                    progress.as_ref(),
                )
                .await?;
                (plan.output_coverage, created)
            }
            MergeStrategy::BloomFilter(plan) => {
                let created = super::bloomfilter::open_and_merge_segments(
                    dataset,
                    sources.field_path(),
                    segments,
                    &plan.retained_fragments,
                    plan.training_fragments,
                    &store,
                    staged,
                )
                .await?;
                (plan.output_coverage, created)
            }
        };
        Ok(MergeOutput {
            coverage,
            index: super::BuiltScalarIndex::from_created(created, &store),
            copied_minor_version,
        })
    }
}

/// Upper bound on total stored physical rows translated in memory during
/// v0 summary remap (`remap_zone` + `null_rows` remapping). Segments above
/// this budget fall back to bounded destination-only fragment repair, which
/// loads the raw index with `fri = None` and copies untouched zones without
/// row-level translation.
pub const MAX_SUMMARY_REMAP_TRANSLATED_ROWS: u64 = 32 * 1024 * 1024;

pub fn summary_remap_translated_rows(
    dataset: &Dataset,
    stored_physical: &RoaringBitmap,
    frag_reuse_index: &CompactFragReuseIndex,
) -> Option<u64> {
    let mut retired_rows: HashMap<u32, u64> = HashMap::new();
    for version in &frag_reuse_index.details.versions {
        for group in &version.groups {
            for old_frag in &group.old_frags {
                if let Ok(id) = u32::try_from(old_frag.id) {
                    retired_rows.insert(id, old_frag.physical_rows as u64);
                }
            }
        }
    }
    let mut total = 0u64;
    for frag_id in stored_physical.iter() {
        let rows = dataset
            .get_fragment(frag_id as usize)
            .and_then(|fragment| fragment.metadata().physical_rows)
            .map(|rows| rows as u64)
            .or_else(|| retired_rows.get(&frag_id).copied())?;
        total = total.checked_add(rows)?;
    }
    Some(total)
}

fn bloomfilter_remap_dest_bytes_within_budget(
    dataset: &Dataset,
    segment: &IndexMetadata,
    summary: &BloomFilterScanSummary,
    stored_physical: &RoaringBitmap,
    coverage: &RoaringBitmap,
    max_bloom_dest_bytes: u64,
) -> bool {
    if summary.num_blocks == 0 {
        return true;
    }
    let Some(geometry) = bloom_filter_geometry(summary) else {
        return false;
    };
    let nullable = segment
        .keyed_field()
        .and_then(|id| dataset.schema().field_by_id(id))
        .map(|field| field.nullable)
        .unwrap_or(true);
    let rewritten_dests = coverage - stored_physical;
    total_summary_bytes(
        dataset,
        &rewritten_dests,
        geometry.source_summary_cost(nullable),
    )
    .is_some_and(|bytes| bytes <= max_bloom_dest_bytes)
}

/// Whether an untagged-v0 `BloomFilter` segment with a pending fragment-reuse
/// rewrite exceeds the bounded summary-remap budget (`open_budgeted_source_store`,
/// `MAX_SUMMARY_REMAP_TRANSLATED_ROWS`, or `MAX_NEW_SUMMARY_BYTES`) and must be
/// safely deferred rather than merged or rebuilt during `optimize_indices()`.
///
/// Segments that require an explicit format/alias/stale-claim rebuild (legacy
/// files without null rows, local aliases, or non-empty physical coverage gaps)
/// return `Ok(false)` so the existing rebuild path handles them unchanged.
pub(in crate::index) async fn bloomfilter_pending_remap_exceeds_budget(
    dataset: &Dataset,
    segment: &IndexMetadata,
    frag_reuse_index: &CompactFragReuseIndex,
) -> Result<bool> {
    if !supports_repair(segment)
        || !segment_has_bloomfilter_details(segment)
        || !fragment_reuse_affects_segments(frag_reuse_index, [segment])
    {
        return Ok(false);
    }
    let Some(coverage) = segment.effective_fragment_bitmap(dataset.fragment_bitmap()) else {
        return Ok(false);
    };
    if coverage.is_empty() {
        return Ok(false);
    }
    let Some(store) = open_budgeted_source_store(dataset, segment).await? else {
        return Ok(true);
    };
    let info = read_bloomfilter_file_info(store.as_ref()).await?;
    if !info.has_null_rows {
        return Ok(false);
    }
    let stored_physical = read_bloomfilter_zone_fragments(store.as_ref()).await?;
    let mut projected_physical = stored_physical.clone();
    frag_reuse_index.remap_fragment_bitmap_for_index(&mut projected_physical, &segment.name)?;
    let non_empty_coverage: RoaringBitmap = coverage
        .iter()
        .filter(|&id| {
            dataset
                .get_fragment(id as usize)
                .and_then(|fragment| fragment.metadata().physical_rows)
                .unwrap_or(1)
                > 0
        })
        .collect();
    if !non_empty_coverage.is_subset(&projected_physical) {
        return Ok(false);
    }
    if summary_remap_translated_rows(dataset, &stored_physical, frag_reuse_index)
        .is_none_or(|rows| rows > MAX_SUMMARY_REMAP_TRANSLATED_ROWS)
    {
        return Ok(true);
    }
    let summary = read_bloomfilter_scan_summary(store.as_ref()).await?;
    Ok(!bloomfilter_remap_dest_bytes_within_budget(
        dataset,
        segment,
        &summary,
        &stored_physical,
        &coverage,
        MAX_NEW_SUMMARY_BYTES,
    ))
}

/// Outcome of attempting an in-memory v0 summary remap for a single
/// `BloomFilter` or `ZoneMap` segment.
pub enum SummaryRemapOutcome {
    /// Remapped in memory with zero table data scans.
    Remapped(Box<IndexMetadata>),
    /// The physical file is missing a claimed live fragment outside
    /// `destinations`, so callers must fall back to a full rebuild.
    StaleClaim,
    /// The segment cannot be remapped purely in memory (inexact ZoneMap zones,
    /// legacy format, missing null rows, aliases, partial physical rewrite
    /// coverage, or translated rows / BloomFilter output expansion exceeding
    /// budget), so callers may fall back to fragment-scoped repair or rebuild.
    FallbackToFragmentRepair,
}

/// Dry-run admission result for exact in-memory v0 summary remap, sharing the
/// exact preflight rules of [`try_summary_remap_segment_verified`] so repair
/// scheduling and execution stay in lockstep.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SummaryRemapEligibility {
    /// Exact in-memory summary remap is eligible within translation and
    /// summary-expansion budgets without scanning table data.
    Eligible,
    /// The physical file is missing a claimed live fragment outside
    /// `destinations`, so execution falls back to a full rebuild.
    StaleClaim,
    /// Summary remap cannot run purely in memory; execution falls back to
    /// destination-only fragment repair (or `SafeDefer` when training exceeds
    /// budget).
    FallbackToFragmentRepair,
}

/// Shared segment-level preconditions checked before attempting or admitting
/// exact in-memory v0 summary remap.
pub fn v0_summary_remap_preconditions_met(
    dataset: &Dataset,
    source: &IndexMetadata,
    coverage: &RoaringBitmap,
) -> bool {
    if coverage.is_empty()
        || source.clustering_id.is_some()
        || !source.metadata.is_empty()
        || !source.local_fragment_aliases.is_empty()
    {
        return false;
    }
    let mut effective_coverage = coverage.clone();
    remove_overlay_stale_frags(
        &mut effective_coverage,
        &dataset.manifest.fragments,
        source,
        dataset.schema(),
    );
    effective_coverage == *coverage
}

enum SummaryRemapPreflight {
    Ready {
        is_bloomfilter: bool,
        owned_store: Option<Arc<LanceIndexStore>>,
    },
    StaleClaim,
    FallbackToFragmentRepair,
}

#[allow(clippy::too_many_arguments)]
async fn preflight_summary_remap_segment(
    dataset: &Dataset,
    segment: &IndexMetadata,
    coverage: &RoaringBitmap,
    frag_reuse_index: &CompactFragReuseIndex,
    destinations: Option<&RoaringBitmap>,
    existing_store: Option<&LanceIndexStore>,
    max_translated_rows: u64,
    max_bloom_dest_bytes: u64,
    enforce_build_admission: bool,
) -> Result<SummaryRemapPreflight> {
    if coverage.is_empty() || !segment.local_fragment_aliases.is_empty() {
        return Ok(SummaryRemapPreflight::FallbackToFragmentRepair);
    }
    let is_bloomfilter = segment_has_bloomfilter_details(segment);
    let is_zonemap = segment_has_zonemap_details(segment);
    if !is_bloomfilter && !is_zonemap {
        return Ok(SummaryRemapPreflight::FallbackToFragmentRepair);
    }
    if is_zonemap
        && segment.index_version
            != lance_index::scalar::zonemap::ZoneMapIndexVersion::CURRENT as i32
    {
        return Ok(SummaryRemapPreflight::FallbackToFragmentRepair);
    }
    let owned_store = match existing_store {
        Some(_) => None,
        None => {
            let store = if enforce_build_admission {
                open_budgeted_source_store(dataset, segment).await?
            } else {
                open_budgeted_source_store_for_inspection(dataset, segment).await?
            };
            match store {
                Some(store) => Some(store),
                None => return Ok(SummaryRemapPreflight::FallbackToFragmentRepair),
            }
        }
    };
    let source_store = existing_store.unwrap_or_else(|| owned_store.as_deref().unwrap());
    let bloom_summary = if is_bloomfilter {
        let info = read_bloomfilter_file_info(source_store).await?;
        if !info.has_null_rows {
            return Ok(SummaryRemapPreflight::FallbackToFragmentRepair);
        }
        Some(read_bloomfilter_scan_summary(source_store).await?)
    } else {
        None
    };

    // Verify stored physical fragment coverage at the fragment level (never via
    // a row-level `RowAddrTreeMap` over all untouched rows) and project through
    // the rewrite history so partial rewrite groups are dropped rather than
    // falsely claiming full destination coverage.
    let stored_physical = if is_bloomfilter {
        read_bloomfilter_zone_fragments(source_store).await?
    } else {
        read_zone_file_fragments(source_store, ZONEMAP_INDEX_FILENAME, "ZoneMapIndex").await?
    };
    let mut projected_physical = stored_physical.clone();
    frag_reuse_index.remap_fragment_bitmap_for_index(&mut projected_physical, &segment.name)?;
    if let Some(destinations) = destinations
        && !(coverage - &projected_physical).is_subset(destinations)
    {
        return Ok(SummaryRemapPreflight::StaleClaim);
    }
    if !coverage.is_subset(&projected_physical) {
        return Ok(SummaryRemapPreflight::FallbackToFragmentRepair);
    }
    if summary_remap_translated_rows(dataset, &stored_physical, frag_reuse_index)
        .is_none_or(|rows| rows > max_translated_rows)
    {
        return Ok(SummaryRemapPreflight::FallbackToFragmentRepair);
    }
    // Bound BloomFilter output expansion before loading filter blocks: splitting
    // a coarse SBBF across many destination fragments clones the full filter per
    // destination run and must match `TrainingBudget`'s summary-byte cap.
    if let Some(summary) = bloom_summary.as_ref()
        && !bloomfilter_remap_dest_bytes_within_budget(
            dataset,
            segment,
            summary,
            &stored_physical,
            coverage,
            max_bloom_dest_bytes,
        )
    {
        return Ok(SummaryRemapPreflight::FallbackToFragmentRepair);
    }
    Ok(SummaryRemapPreflight::Ready {
        is_bloomfilter,
        owned_store,
    })
}

#[allow(clippy::too_many_arguments)]
async fn inspect_v0_summary_remap_eligibility_inner(
    dataset: &Dataset,
    segment: &IndexMetadata,
    coverage: &RoaringBitmap,
    frag_reuse_index: &CompactFragReuseIndex,
    destinations: &RoaringBitmap,
    max_translated_rows: u64,
    max_bloom_dest_bytes: u64,
) -> Result<SummaryRemapEligibility> {
    if !v0_summary_remap_preconditions_met(dataset, segment, coverage) {
        return Ok(SummaryRemapEligibility::FallbackToFragmentRepair);
    }
    let (is_bloomfilter, owned_store) = match preflight_summary_remap_segment(
        dataset,
        segment,
        coverage,
        frag_reuse_index,
        Some(destinations),
        None,
        max_translated_rows,
        max_bloom_dest_bytes,
        false,
    )
    .await?
    {
        SummaryRemapPreflight::Ready {
            is_bloomfilter,
            owned_store,
        } => (is_bloomfilter, owned_store),
        SummaryRemapPreflight::StaleClaim => return Ok(SummaryRemapEligibility::StaleClaim),
        SummaryRemapPreflight::FallbackToFragmentRepair => {
            return Ok(SummaryRemapEligibility::FallbackToFragmentRepair);
        }
    };
    if is_bloomfilter {
        return Ok(SummaryRemapEligibility::Eligible);
    }
    let source_store = owned_store.expect("inspection opens budgeted source store");
    let segment_slice = [segment];
    let sources = MergeSources::new(dataset, &segment_slice)?;
    let opened = open_dyn_source(dataset, sources.field_path(), segment, None).await?;
    let opened_slice = [opened];
    let zones = downcast_sources::<ZoneMapIndex>(&opened_slice, &segment_slice, "ZoneMap")?;
    match collect_zonemap_sources_with_remapping(&[(zones[0], coverage)], source_store.as_ref())
        .await
    {
        Ok(_) => Ok(SummaryRemapEligibility::Eligible),
        Err(Error::NotSupported { .. }) => Ok(SummaryRemapEligibility::FallbackToFragmentRepair),
        Err(err) => Err(err),
    }
}

/// Check whether an untagged-v0 `BloomFilter` or `ZoneMap` segment is eligible
/// for exact in-memory summary remap without writing files, polluting
/// `dataset.index_cache`, or triggering unscoped build admission checks.
#[allow(clippy::too_many_arguments)]
pub async fn inspect_v0_summary_remap_eligibility(
    dataset: &Dataset,
    segment: &IndexMetadata,
    coverage: &RoaringBitmap,
    frag_reuse_index: &CompactFragReuseIndex,
    destinations: &RoaringBitmap,
    max_translated_rows: u64,
    max_bloom_dest_bytes: u64,
) -> Result<SummaryRemapEligibility> {
    dataset
        .index_cache
        .without_admission(inspect_v0_summary_remap_eligibility_inner(
            dataset,
            segment,
            coverage,
            frag_reuse_index,
            destinations,
            max_translated_rows,
            max_bloom_dest_bytes,
        ))
        .await
}

#[allow(clippy::too_many_arguments)]
async fn try_summary_remap_segment_inner(
    dataset: &Dataset,
    segment: &IndexMetadata,
    coverage: &RoaringBitmap,
    frag_reuse_index: &CompactFragReuseIndex,
    destinations: Option<&RoaringBitmap>,
    existing_store: Option<&LanceIndexStore>,
    max_translated_rows: u64,
    max_bloom_dest_bytes: u64,
) -> Result<SummaryRemapOutcome> {
    let is_bloomfilter = match preflight_summary_remap_segment(
        dataset,
        segment,
        coverage,
        frag_reuse_index,
        destinations,
        existing_store,
        max_translated_rows,
        max_bloom_dest_bytes,
        true,
    )
    .await?
    {
        SummaryRemapPreflight::Ready { is_bloomfilter, .. } => is_bloomfilter,
        SummaryRemapPreflight::StaleClaim => return Ok(SummaryRemapOutcome::StaleClaim),
        SummaryRemapPreflight::FallbackToFragmentRepair => {
            return Ok(SummaryRemapOutcome::FallbackToFragmentRepair);
        }
    };

    let segment_slice = [segment];
    let sources = MergeSources::new(dataset, &segment_slice)?;
    let opened = open_dyn_source(dataset, sources.field_path(), segment, None).await?;

    let uuid = Uuid::new_v4();
    let store = LanceIndexStore::from_dataset_for_new(dataset, &uuid)?;
    let opened_slice = [opened];
    let created = if is_bloomfilter {
        let filters =
            downcast_sources::<BloomFilterIndex>(&opened_slice, &segment_slice, "BloomFilter")?;
        match merge_bloomfilter_indices(&[(filters[0], coverage)], &store).await {
            Ok(created) => created,
            Err(Error::NotSupported { .. }) => {
                return Ok(SummaryRemapOutcome::FallbackToFragmentRepair);
            }
            Err(err) => return Err(err),
        }
    } else {
        let zones = downcast_sources::<ZoneMapIndex>(&opened_slice, &segment_slice, "ZoneMap")?;
        match merge_zonemap_indices_with_filters(&[(zones[0], coverage)], &store).await {
            Ok(created) => created,
            Err(Error::NotSupported { .. }) => {
                return Ok(SummaryRemapOutcome::FallbackToFragmentRepair);
            }
            Err(err) => return Err(err),
        }
    };
    let built = super::BuiltScalarIndex::from_created(created, &store);
    let copied_minor = Some(copied_minor_version(segment));
    let mut metadata = sources.build_metadata(uuid, coverage.clone(), built, copied_minor);
    metadata.created_at = segment.created_at;
    metadata.clustering_id = segment.clustering_id;
    metadata.metadata = segment.metadata.clone();
    Ok(SummaryRemapOutcome::Remapped(Box::new(metadata)))
}

/// Remap a single untagged-v0 `BloomFilter` or `ZoneMap` segment in memory
/// through the table's fragment-reuse index while verifying fragment-level
/// physical coverage against `destinations`, bounding total translated rows
/// and BloomFilter destination summary expansion, and avoiding cold admission
/// into `dataset.index_cache` (reusing already-resident cache hits when hot).
#[allow(clippy::too_many_arguments)]
pub async fn try_summary_remap_segment_verified(
    dataset: &Dataset,
    segment: &IndexMetadata,
    coverage: &RoaringBitmap,
    frag_reuse_index: &CompactFragReuseIndex,
    destinations: &RoaringBitmap,
    existing_store: &LanceIndexStore,
    max_translated_rows: u64,
    max_bloom_dest_bytes: u64,
) -> Result<SummaryRemapOutcome> {
    dataset
        .index_cache
        .without_admission(try_summary_remap_segment_inner(
            dataset,
            segment,
            coverage,
            frag_reuse_index,
            Some(destinations),
            Some(existing_store),
            max_translated_rows,
            max_bloom_dest_bytes,
        ))
        .await
}

/// Remap a single untagged-v0 `BloomFilter` or `ZoneMap` segment in memory
/// through the table's fragment-reuse index without rereading already-indexed
/// data files. Returns `Ok(None)` when the segment requires a full rebuild
/// (JSON wrapper, legacy format/missing null rows, aliases, stale zone claim,
/// partial physical rewrite coverage, empty live coverage, inexact remapped
/// ZoneMap zones, or source/translation/BloomFilter-expansion budget overflow).
pub async fn try_summary_remap_segment(
    dataset: &Dataset,
    segment: &IndexMetadata,
    coverage: &RoaringBitmap,
    frag_reuse_index: &CompactFragReuseIndex,
    zone_has_stale_claim: bool,
) -> Result<Option<IndexMetadata>> {
    if zone_has_stale_claim {
        return Ok(None);
    }
    match dataset
        .index_cache
        .without_admission(try_summary_remap_segment_inner(
            dataset,
            segment,
            coverage,
            frag_reuse_index,
            None,
            None,
            MAX_SUMMARY_REMAP_TRANSLATED_ROWS,
            MAX_NEW_SUMMARY_BYTES,
        ))
        .await?
    {
        SummaryRemapOutcome::Remapped(metadata) => Ok(Some(*metadata)),
        SummaryRemapOutcome::StaleClaim | SummaryRemapOutcome::FallbackToFragmentRepair => Ok(None),
    }
}

/// What a scalar merge must read from the current snapshot.
pub(in crate::index) struct RefreshScope {
    /// Overlay replacements in physical row coordinates.
    stale_rows: RowAddrTreeMap,
    /// Whole live fragments whose entries cannot be safely copied from the sources.
    rescan_fragments: RoaringBitmap,
}

// Planning and execution must use the same live coverage and build watermark.
async fn visit_overlay_sources<'a>(
    dataset: &Dataset,
    selected_old_indices: &[&'a IndexMetadata],
    live_coverage: Option<&HashMap<Uuid, RoaringBitmap>>,
    known_overlays: Option<&HashMap<u32, &Fragment>>,
    mut visit: impl FnMut(&'a IndexMetadata, &IndexMetadata, &HashMap<u32, &Fragment>) -> Result<()>,
) -> Result<()> {
    let fragments = match known_overlays {
        Some(_) => Arc::default(),
        None => dataset.load_all_fragments().await?,
    };
    let local = LazyCell::new(|| overlaid_fragments(&fragments));
    for &source in selected_old_indices {
        let mut segment = Cow::Borrowed(source);
        // A foreign build watermark cannot rule out any local overlay.
        if crate::index::provenance::is_plain_address_fts(&segment)
            && crate::index::provenance::local_build_version(dataset, &segment).is_none()
        {
            segment.to_mut().dataset_version = 0;
        }
        if segment.dataset_version >= dataset.manifest.version {
            continue;
        }
        let overlaid = known_overlays.unwrap_or_else(|| &local);
        if overlaid.is_empty() {
            break;
        }
        if let Some(coverage) = live_coverage {
            // Tagged bitmaps name retired sources. Match overlays against each
            // segment's live coverage, retaining its own fields and version gate.
            let bitmap = coverage.get(&segment.uuid).ok_or_else(|| {
                Error::internal(format!(
                    "live coverage missing for segment {}",
                    segment.uuid
                ))
            })?;
            segment.to_mut().fragment_bitmap = Some(bitmap.clone());
        }
        // A source without known live coverage contributes no retained entries.
        if segment.fragment_bitmap.is_none() {
            continue;
        }
        visit(source, segment.as_ref(), overlaid)?;
    }
    Ok(())
}

pub(in crate::index) fn has_overlay_files(dataset: &Dataset) -> bool {
    dataset.manifest.reader_feature_flags
        & lance_table::feature_flags::FLAG_UNSTABLE_DATA_OVERLAY_FILES
        != 0
}

/// Select whole source owners. The fragment list passed to a build remains
/// reserved for genuinely uncovered data.
pub(in crate::index) async fn overlay_owners<'a>(
    dataset: &Dataset,
    segments: &[&'a IndexMetadata],
    overlaid: Option<&HashMap<u32, &Fragment>>,
) -> Result<Vec<&'a IndexMetadata>> {
    if !has_overlay_files(dataset)
        || segments.iter().any(|s| {
            s.index_details.is_none()
                || (dataset.manifest.reader_feature_flags
                    & lance_table::feature_flags::FLAG_FRAG_REUSE_WITH_STABLE_ROW_IDS
                    != 0
                    && crate::index::frag_reuse_with_stable_row_ids::is_hidden_by_frag_reuse(s))
        })
    {
        return Ok(Vec::new());
    }
    let mut owners = Vec::new();
    visit_overlay_sources(
        dataset,
        segments,
        None,
        overlaid,
        |source, segment, fragments| {
            let mut stale = RoaringBitmap::new();
            collect_overlay_stale_frags(segment, fragments, &mut stale, dataset.schema())?;
            if !stale.is_empty() {
                owners.push(source);
            }
            Ok(())
        },
    )
    .await?;
    Ok(owners)
}

/// Scheduling needs just the fragment ids. Workers compute offsets from their pinned sources.
pub(in crate::index) async fn refresh_fragments(
    dataset: &Dataset,
    segments: &[&IndexMetadata],
    live_coverage: &HashMap<Uuid, RoaringBitmap>,
    mut missing: RoaringBitmap,
) -> Result<Vec<Fragment>> {
    visit_overlay_sources(
        dataset,
        segments,
        Some(live_coverage),
        None,
        |_, segment, overlaid| {
            collect_overlay_stale_frags(segment, overlaid, &mut missing, dataset.schema())
        },
    )
    .await?;
    super::fragments_by_id(dataset, missing.iter().collect()).await
}

impl RefreshScope {
    pub(in crate::index) async fn from_segments(
        dataset: &Dataset,
        selected_old_indices: &[&IndexMetadata],
        live_coverage: Option<&HashMap<Uuid, RoaringBitmap>>,
        mut rescan_fragments: RoaringBitmap,
    ) -> Result<Self> {
        let mut stale_offsets = HashMap::new();
        visit_overlay_sources(
            dataset,
            selected_old_indices,
            live_coverage,
            None,
            |_, segment, overlaid| {
                // Summary indices replace whole fragments. Retain only their ids.
                if segment_has_zonemap_details(segment) || segment_has_bloomfilter_details(segment)
                {
                    collect_overlay_stale_frags(
                        segment,
                        overlaid,
                        &mut rescan_fragments,
                        dataset.schema(),
                    )
                } else {
                    collect_overlay_stale_rows_for_segment(
                        segment,
                        overlaid,
                        &mut stale_offsets,
                        dataset.schema(),
                    )
                }
            },
        )
        .await?;
        if !(stale_offsets.is_empty() && rescan_fragments.is_empty())
            && let Some(source) = selected_old_indices.first()
            && !source.covering_fields.is_empty()
            // FTS fetches carried values from the merge snapshot by document address.
            && crate::index::fts_covering::stored_fields(source).is_none()
        {
            return Err(Error::not_supported(format!(
                "cannot refresh index '{}' with covering fields {:?} from a single-column training stream",
                source.name, source.covering_fields
            )));
        }
        let mut stale_rows = RowAddrTreeMap::new();
        for (fragment_id, offsets) in stale_offsets {
            stale_rows.insert_bitmap(fragment_id, offsets);
        }
        Ok(Self {
            stale_rows,
            rescan_fragments,
        })
    }

    pub(in crate::index) fn is_empty(&self) -> bool {
        self.stale_rows.is_empty() && self.rescan_fragments.is_empty()
    }

    pub(in crate::index) fn affected_fragments(&self) -> RoaringBitmap {
        let mut fragments = self.rescan_fragments.clone();
        fragments.extend(self.stale_rows.iter().map(|(id, _)| *id));
        fragments
    }

    /// Select the current values without computing an old-index filter.
    pub(in crate::index) async fn training_rows(
        &self,
        dataset: &Dataset,
        unindexed: &[Fragment],
    ) -> Result<TrainingRows> {
        let ids: Vec<u64> = self.rescan_fragments.iter().map(u64::from).collect();
        let rescan = dataset.load_fragments(&ids).await?;
        let fragments = unindexed
            .iter()
            .chain(rescan.iter().filter_map(|fragment| fragment.as_deref()));
        if self.stale_rows.is_empty() {
            return Ok(TrainingRows::Fragments(fragments.cloned().collect()));
        }
        let mut selection = self.stale_rows.clone();
        for fragment in fragments {
            selection.insert_fragment(fragment.id as u32);
        }
        Ok(TrainingRows::RowAddrs(selection))
    }

    /// Old entries use the index's identifier domain. Training reads physical rows of this snapshot.
    pub(in crate::index) async fn row_replacements(
        &self,
        dataset: &Dataset,
        unindexed: &[Fragment],
        address_domain: bool,
    ) -> Result<(RowAddrTreeMap, TrainingRows)> {
        let stale_rows = if !self.stale_rows.is_empty()
            && !address_domain
            && dataset.manifest.uses_stable_row_ids()
        {
            translate_addr_treemap_to_row_ids(dataset, &self.stale_rows).await?
        } else {
            self.stale_rows.clone()
        };
        Ok((stale_rows, self.training_rows(dataset, unindexed).await?))
    }

    pub(in crate::index) async fn fragments_to_scan(
        &self,
        dataset: &Dataset,
        unindexed: &[Fragment],
    ) -> Result<Vec<Fragment>> {
        let mut ids = self.affected_fragments();
        ids.extend(unindexed.iter().map(|f| f.id as u32));
        super::fragments_by_id(dataset, ids.iter().collect()).await
    }
}

/// Remove `stale_rows` from a segment's old-data filter ([`OldIndexDataFilter`]): the rows
/// an overlay replaced after the segment was built, keyed like the filter (see
/// [`RefreshScope::row_replacements`]). The merge re-reads them.
pub(in crate::index) async fn exclude_stale_rows(
    dataset: &Dataset,
    filter: Option<OldIndexDataFilter>,
    stale_rows: &RowAddrTreeMap,
) -> Result<Option<OldIndexDataFilter>> {
    if stale_rows.is_empty() {
        return Ok(filter);
    }
    let Some(filter) = filter else {
        return Ok(None);
    };
    let (mut to_keep, to_remove, mut deleted_rows) = match filter {
        OldIndexDataFilter::RowIds(valid) => {
            return Ok(Some(OldIndexDataFilter::RowIds(valid - stale_rows)));
        }
        OldIndexDataFilter::Fragments { to_keep, to_remove } => {
            (to_keep, to_remove, RowAddrTreeMap::new())
        }
        OldIndexDataFilter::RowAddresses {
            to_keep,
            to_remove,
            deleted_rows,
        } => (to_keep, to_remove, deleted_rows),
    };
    // Each source owns only its fragments. Copying the entire overlay mask per
    // source would multiply memory by the number of segments in the merge.
    let mut replaced = RoaringBitmap::new();
    for id in to_keep.iter() {
        if let Some(stale) = stale_rows.get_fragment_bitmap(id) {
            let mut positions = stale.clone();
            if let Some(deleted) = deleted_rows.get_fragment_bitmap(id) {
                positions |= deleted;
            }
            // A fully replaced fragment still belongs to the output, but contributes
            // no old entries or layout. Only retire it from this source's allow-list.
            if let Some(rows) = dataset
                .load_fragment(u64::from(id))
                .await?
                .and_then(|f| f.physical_rows)
                && positions.len() == rows as u64
                && let Some(last) = positions.max()
                && u64::from(last) + 1 == positions.len()
            {
                replaced.insert(id);
            } else {
                deleted_rows.insert_bitmap(id, positions);
            }
        }
    }
    to_keep -= &replaced;
    if deleted_rows.is_empty() {
        Ok(Some(OldIndexDataFilter::Fragments { to_keep, to_remove }))
    } else {
        Ok(Some(OldIndexDataFilter::RowAddresses {
            to_keep,
            to_remove,
            deleted_rows,
        }))
    }
}
