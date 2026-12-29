// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Replacement data shared by scalar segment optimization and physical merges.

use std::borrow::Cow;
use std::cell::LazyCell;
use std::collections::HashMap;
use std::sync::Arc;

use datafusion::execution::SendableRecordBatchStream;
use lance_index::IndexType;
use lance_index::progress::IndexBuildProgress;
use lance_index::scalar::json::JsonIndex;
use lance_index::scalar::lance_format::LanceIndexStore;
use lance_index::scalar::{CreatedIndex, OldIndexDataFilter, TrainingCriteria};
use lance_select::{RowAddrTreeMap, RowSetOps};
use lance_table::format::{Fragment, IndexDetailsType, IndexMetadata};
use roaring::RoaringBitmap;
use uuid::Uuid;

use super::segment_merge::{MergeSources, RowMergeKind, effective_coverage};
use super::{TrainingRows, TrainingScanOptions, scan_training_data};
use crate::dataset::index::LanceIndexStoreExt;
use crate::dataset::overlay::{
    collect_overlay_stale_frags, collect_overlay_stale_rows_for_segment, overlaid_fragments,
};
use crate::dataset::rowids::translate_addr_treemap_to_row_ids;
use crate::index::append::build_old_data_filter;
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
        let Some(rows) = self.new_data.take() else {
            return Ok(None);
        };
        scan_training_data(
            dataset,
            column,
            criteria,
            Some(rows),
            TrainingScanOptions::default(),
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

/// A JSON path has the same address ordering as its column, but only the
/// extracted values participate in zone training.
#[derive(Clone, Copy)]
pub(super) struct SummaryTraining<'a> {
    pub criteria: &'a TrainingCriteria,
    pub json: Option<&'a JsonIndex>,
}

impl SummaryTraining<'_> {
    pub async fn scan(
        self,
        dataset: &Dataset,
        column: &str,
        rows: TrainingRows,
        options: TrainingScanOptions,
    ) -> Result<SendableRecordBatchStream> {
        let scan = scan_training_data(dataset, column, self.criteria, Some(rows), options).await?;
        match self.json {
            Some(json) => json.prepare_update_data(scan).await,
            None => Ok(scan),
        }
    }

    pub fn wrap(self, created: CreatedIndex) -> Result<CreatedIndex> {
        match self.json {
            Some(json) => json.wrap_target(created),
            None => Ok(created),
        }
    }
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
        let live = dataset.fragment_bitmap().as_ref();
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
            filters.push(exclude_stale_rows(dataset, filter, &stale));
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

    pub(in crate::index) fn staged_fm_merge(
        dataset: &Dataset,
        sources: &'a MergeSources<'a>,
    ) -> Result<Self> {
        let segments = sources.segments();
        let live_fragments = dataset.fragment_bitmap();
        // Pure merges preserve values from the source snapshot. A deletion
        // in a still-live fragment can be undone before committing this segment.
        let mut coverage = RoaringBitmap::new();
        let mut filters = Vec::with_capacity(segments.len());
        for (segment, to_keep) in segments.iter().zip(effective_coverage(dataset, segments)?) {
            coverage |= &to_keep;
            filters.push(Some(OldIndexDataFilter::Fragments {
                to_keep,
                to_remove: segment
                    .deleted_fragment_bitmap(live_fragments)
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

    pub(in crate::index) fn summary(
        dataset: &Dataset,
        sources: &'a MergeSources<'a>,
        refresh: &RefreshScope,
        unindexed: &[Fragment],
    ) -> Result<Self> {
        let segments = sources.segments();
        let training_fragments = refresh.fragments_to_scan(dataset, unindexed)?;
        let replaced: RoaringBitmap = training_fragments.iter().map(|f| f.id as u32).collect();
        let mut retained_fragments = effective_coverage(dataset, segments)?;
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
        let json_target = super::json::summary_target_type(segments[0]);
        if json_target.is_some() {
            sources.reject_legacy_segments_on_stable(dataset, "JSON")?;
            let operation = if plan.training_fragments.is_empty() {
                super::json::Maintenance::Reuse
            } else {
                super::json::Maintenance::Train
            };
            super::json::validate_merge_sources(segments, operation)?;
        }
        let strategy = if segment_has_zonemap_details(segments[0])
            || json_target == Some(IndexType::ZoneMap)
        {
            MergeStrategy::ZoneMap(plan)
        } else if segment_has_bloomfilter_details(segments[0])
            || json_target == Some(IndexType::BloomFilter)
        {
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
        let (coverage, mut created) = match strategy {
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
        // Match the domain of newly trained JSON segments for both row and
        // summary targets on tables where addresses and row ids coincide.
        if !dataset.manifest.uses_stable_row_ids()
            && IndexDetailsType::from_url(&created.index_details.type_url)
                == Some(IndexDetailsType::Json)
        {
            lance_index::scalar::json::relabel_as_row_id_domain(&mut created)?;
        }
        Ok(MergeOutput {
            coverage,
            index: super::BuiltScalarIndex::from_created(created, &store),
            copied_minor_version,
        })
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
fn visit_overlay_sources<'a>(
    dataset: &Dataset,
    selected_old_indices: &[&'a IndexMetadata],
    live_coverage: Option<&HashMap<Uuid, RoaringBitmap>>,
    known_overlays: Option<&HashMap<u32, &Fragment>>,
    mut visit: impl FnMut(&'a IndexMetadata, &IndexMetadata, &HashMap<u32, &Fragment>) -> Result<()>,
) -> Result<()> {
    let local = LazyCell::new(|| overlaid_fragments(&dataset.manifest.fragments));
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
pub(in crate::index) fn overlay_owners<'a>(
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
    )?;
    Ok(owners)
}

/// Scheduling needs just the fragment ids. Workers compute offsets from their pinned sources.
pub(in crate::index) fn refresh_fragments(
    dataset: &Dataset,
    segments: &[&IndexMetadata],
    live_coverage: &HashMap<Uuid, RoaringBitmap>,
    mut missing: RoaringBitmap,
) -> Result<Vec<Fragment>> {
    collect_overlay_fragments(dataset, segments, Some(live_coverage), &mut missing)?;
    super::fragments_by_id(dataset, missing.iter().collect())
}

fn collect_overlay_fragments(
    dataset: &Dataset,
    segments: &[&IndexMetadata],
    live_coverage: Option<&HashMap<Uuid, RoaringBitmap>>,
    fragments: &mut RoaringBitmap,
) -> Result<()> {
    visit_overlay_sources(
        dataset,
        segments,
        live_coverage,
        None,
        |_, segment, overlaid| {
            collect_overlay_stale_frags(segment, overlaid, fragments, dataset.schema())
        },
    )
}

/// The rows whose values changed since the covering segments were built.
/// A summary may need to rewrite a whole fragment, but only these offsets
/// supply new values to a logical consumer such as JSON type inference.
pub(super) fn overlay_rows(
    dataset: &Dataset,
    segments: &[&IndexMetadata],
    live_coverage: Option<&HashMap<Uuid, RoaringBitmap>>,
) -> Result<RowAddrTreeMap> {
    let mut offsets = HashMap::new();
    visit_overlay_sources(
        dataset,
        segments,
        live_coverage,
        None,
        |_, segment, overlaid| {
            collect_overlay_stale_rows_for_segment(
                segment,
                overlaid,
                &mut offsets,
                dataset.schema(),
            )
        },
    )?;
    let mut rows = RowAddrTreeMap::new();
    for (fragment, bitmap) in offsets {
        rows.insert_bitmap(fragment, bitmap);
    }
    Ok(rows)
}

/// Combine partial and whole fragments in physical row order. Whole fragments
/// subsume any offsets in them. Avoid a row prefilter for fragment-only scans.
pub(super) fn training_rows(
    dataset: &Dataset,
    mut rows: RowAddrTreeMap,
    fragments: RoaringBitmap,
) -> Result<TrainingRows> {
    if rows.is_empty() {
        return Ok(TrainingRows::Fragments(super::fragments_by_id(
            dataset,
            fragments.iter().collect(),
        )?));
    }
    for id in fragments {
        rows.insert_fragment(id);
    }
    Ok(TrainingRows::RowAddrs(rows))
}

impl RefreshScope {
    pub(in crate::index) fn from_segments(
        dataset: &Dataset,
        selected_old_indices: &[&IndexMetadata],
        live_coverage: Option<&HashMap<Uuid, RoaringBitmap>>,
        mut rescan_fragments: RoaringBitmap,
    ) -> Result<Self> {
        let summary = selected_old_indices.first().is_some_and(|segment| {
            segment_has_zonemap_details(segment)
                || segment_has_bloomfilter_details(segment)
                || super::json::summary_target_type(segment).is_some()
        });
        let stale_rows = if summary {
            collect_overlay_fragments(
                dataset,
                selected_old_indices,
                live_coverage,
                &mut rescan_fragments,
            )?;
            RowAddrTreeMap::new()
        } else {
            overlay_rows(dataset, selected_old_indices, live_coverage)?
        };
        if !(stale_rows.is_empty() && rescan_fragments.is_empty())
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
        let mut fragments = self.rescan_fragments.clone();
        fragments.extend(unindexed.iter().map(|f| f.id as u32));
        let selection = training_rows(dataset, self.stale_rows.clone(), fragments)?;
        Ok((stale_rows, selection))
    }

    pub(in crate::index) fn fragments_to_scan(
        &self,
        dataset: &Dataset,
        unindexed: &[Fragment],
    ) -> Result<Vec<Fragment>> {
        let mut ids = self.affected_fragments();
        ids.extend(unindexed.iter().map(|f| f.id as u32));
        super::fragments_by_id(dataset, ids.iter().collect())
    }
}

/// Remove `stale_rows` from a segment's old-data filter ([`OldIndexDataFilter`]): the rows
/// an overlay replaced after the segment was built, keyed like the filter (see
/// [`RefreshScope::row_replacements`]). The merge re-reads them.
pub(in crate::index) fn exclude_stale_rows(
    dataset: &Dataset,
    filter: Option<OldIndexDataFilter>,
    stale_rows: &RowAddrTreeMap,
) -> Option<OldIndexDataFilter> {
    if stale_rows.is_empty() {
        return filter;
    }
    let (mut to_keep, to_remove, mut deleted_rows) = match filter? {
        OldIndexDataFilter::RowIds(valid) => {
            return Some(OldIndexDataFilter::RowIds(valid - stale_rows));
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
                .find_fragment(u64::from(id))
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
        Some(OldIndexDataFilter::Fragments { to_keep, to_remove })
    } else {
        Some(OldIndexDataFilter::RowAddresses {
            to_keep,
            to_remove,
            deleted_rows,
        })
    }
}
