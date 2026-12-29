// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Decisions shared by the split planner and the single-task executor.
//! Row limits affect packing only. Choose mandatory replacements across the
//! entire index, then decide whether each output can reuse its own sources.

use std::borrow::Cow;
use std::collections::HashSet;

use lance_index::IndexType;
use lance_index::metrics::NoOpMetricsCollector;
use lance_index::scalar::ScalarIndex;
use lance_table::format::overlay::staleness::overlay_affects_index;
use lance_table::format::{Fragment, IndexDetailsType, IndexMetadata};
use roaring::RoaringBitmap;

use super::merge::RefreshScope;
use super::segment_merge::RowMergeKind;
use super::{IndexDetails, bloomfilter, fetch_index_details, json, label_list, zonemap};
use crate::index::append::fragment_reuse_affects_segments;
use crate::index::loading::DatasetIndexInternalExt;
use crate::index::segment::{
    rebuild_changes_index_version, segment_has_label_list_details, segment_has_merge_primitive,
    segment_has_zonemap_details,
};
use crate::{Dataset, Error, Result};

/// Constraints for physically grouping already selected inputs.
#[derive(Clone, Copy)]
pub(in crate::index) enum Training {
    Incremental,
    /// Summary parameters need to agree only within each output.
    Summary,
    /// Standalone builds must use the resolved type, even on null-only input.
    Json,
}

/// The row merge in a single build can filter retired postings. A separate
/// physical NGram merge cannot accept those sources without a reuse mapping.
/// Split plans have already excluded pending remaps.
pub(in crate::index) fn requires_rebuild_for_merge(
    dataset: &Dataset,
    source: &IndexMetadata,
) -> bool {
    source
        .index_details
        .as_deref()
        .and_then(IndexDetailsType::backing_type)
        == Some(IndexDetailsType::NGram)
        && source
            .fragment_bitmap
            .as_ref()
            .is_some_and(|stored| !stored.is_subset(dataset.fragment_bitmap()))
}

/// A learned JSON definition may come from outside the merge window.
/// It supplies parameters only, never coverage.
pub(in crate::index) enum TrainingPlan<'a> {
    Incremental(&'a IndexMetadata),
    Rebuild(Box<Cow<'a, IndexMetadata>>),
}

impl TrainingPlan<'_> {
    pub fn reference(&self) -> &IndexMetadata {
        match self {
            Self::Incremental(reference) => reference,
            Self::Rebuild(template) => template,
        }
    }
}

pub(in crate::index) struct Selection<'a> {
    pub sources: Vec<&'a IndexMetadata>,
    pub training: TrainingPlan<'a>,
}

pub(in crate::index) async fn select<'a>(
    dataset: &Dataset,
    path: &str,
    segments: &[&'a IndexMetadata],
    unindexed: &[Fragment],
    mut sources: Vec<&'a IndexMetadata>,
    upgrade: bool,
) -> Result<Selection<'a>> {
    let Some(&last) = segments.last() else {
        return Err(Error::index("Scalar maintenance needs a reference segment"));
    };
    let mut rebuild = upgrade;
    if dataset.manifest.uses_stable_row_ids() {
        // Even an append must replace every legacy owner and any zone that
        // still claims a fragment which verification found to be missing.
        let missing = std::cell::LazyCell::new(|| {
            unindexed
                .iter()
                .map(|f| f.id as u32)
                .collect::<RoaringBitmap>()
        });
        let mut window = None;
        for &segment in segments {
            let stale = segment.zone_coverage_requires_verification()
                && segment
                    .fragment_bitmap
                    .as_ref()
                    .is_some_and(|b| !b.is_disjoint(&missing));
            let mut recovered;
            let source = if segment.index_details.is_none() {
                // Pre-details segments still need the same writer-domain check.
                recovered = (*segment).clone();
                recovered.index_details = Some(fetch_index_details(dataset, path, segment).await?);
                &recovered
            } else {
                segment
            };
            if stale || rebuild_changes_index_version(&dataset.manifest, source) {
                rebuild = true;
                let selected = window
                    .get_or_insert_with(|| sources.iter().map(|s| s.uuid).collect::<HashSet<_>>());
                if !selected.contains(&segment.uuid) {
                    sources.push(segment);
                }
            }
        }
    }

    let mut training =
        if last.index_details.as_deref().is_some_and(|d| {
            IndexDetailsType::from_url(&d.type_url) == Some(IndexDetailsType::Json)
        }) {
            let training = json::training_reference(dataset, path, segments, unindexed).await?;
            if matches!(training, TrainingPlan::Rebuild(_)) {
                sources = segments.to_vec();
            }
            training
        } else if segment_has_label_list_details(last) {
            rebuild |= !label_list::matches_writer_domain(dataset, &sources);
            TrainingPlan::Incremental(last)
        } else {
            TrainingPlan::Incremental(sources.first().copied().unwrap_or(last))
        };
    // A selected legacy owner needs new statistics even if packing leaves
    // it alone. A dormant definition supplies only settings.
    if segment_has_zonemap_details(last) {
        rebuild |= sources.iter().any(|s| {
            zonemap::requires_version_rebuild(s)
                && s.fragment_bitmap
                    .as_ref()
                    .is_some_and(|b| !b.is_disjoint(dataset.fragment_bitmap()))
        });
    }
    if rebuild && let TrainingPlan::Incremental(reference) = training {
        training = TrainingPlan::Rebuild(Box::new(Cow::Borrowed(reference)));
    }
    Ok(Selection { sources, training })
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::index) enum Action {
    Rebuild,
    MergeRows(RowMergeKind),
    MergeZones,
    Update,
}

pub(in crate::index) struct Output {
    pub action: Action,
    pub dataset_version: u64,
}

/// A single unbounded merge and each packed output use the same rules.
/// The effective coverage has already been translated for tagged sources.
pub(in crate::index) struct Group<'a> {
    pub reference: &'a IndexMetadata,
    pub sources: &'a [&'a IndexMetadata],
    pub effective: &'a RoaringBitmap,
    pub unindexed: &'a RoaringBitmap,
    pub overlay: &'a RefreshScope,
    pub tagged: bool,
}

impl Group<'_> {
    pub async fn decide(
        &self,
        dataset: &Dataset,
        loaded: Option<&dyn ScalarIndex>,
    ) -> Result<Output> {
        let output = Output {
            action: Action::Rebuild,
            dataset_version: dataset.manifest.version,
        };
        if self.effective.is_empty() {
            return Ok(output);
        }
        let reuse = dataset.open_frag_reuse_index(&NoOpMetricsCollector).await?;
        let single = self.sources.len() == 1;
        // Opening a ZoneMap decodes every zone. Only the single-source
        // remap check needs those statistics on the planner.
        let opened;
        let (kind, remappable) =
            if segment_has_zonemap_details(self.reference) && !(single && reuse.is_some()) {
                (IndexType::ZoneMap, false)
            } else {
                let index = if let Some(index) = loaded {
                    index
                } else {
                    let (path, _) =
                        crate::index::append::index_field_path(dataset, self.reference).await?;
                    opened = dataset
                        .open_scalar_index_for_maintenance(
                            &path,
                            &self.reference.uuid,
                            &NoOpMetricsCollector,
                        )
                        .await?;
                    opened.as_ref()
                };
                let kind = index.index_type();
                if index.update_criteria().requires_old_data {
                    return Ok(output);
                }
                if kind == IndexType::ZoneMap
                    && single
                    && let Some(reuse) = reuse.as_deref()
                    && zonemap::refresh_overlaps_remapped_zones(
                        index,
                        reuse,
                        &(self.unindexed | self.overlay.affected_fragments()),
                    )?
                {
                    return Ok(output);
                }
                (kind, self.remappable(dataset, index).await?)
            };
        let summary = matches!(kind, IndexType::ZoneMap | IndexType::BloomFilter);
        if summary {
            let affected = self.overlay.affected_fragments();
            // An alias or a retired source addressed through tagged history
            // cannot be removed by replacing a zone keyed by the live ID.
            if self.effective.is_subset(&affected)
                || self
                    .sources
                    .iter()
                    .any(|s| !s.local_fragment_aliases.is_empty())
                || (self.tagged
                    && !affected.is_empty()
                    && self.sources.iter().any(|s| {
                        !s.fragment_bitmap
                            .as_ref()
                            .is_some_and(|b| b.is_subset(dataset.fragment_bitmap()))
                    }))
            {
                return Ok(output);
            }
        }

        let pending = reuse
            .as_ref()
            .is_some_and(|fri| fragment_reuse_affects_segments(fri, self.sources.iter().copied()));
        if pending
            && (kind == IndexType::NGram
                || self
                    .reference
                    .index_details
                    .as_deref()
                    .and_then(json::merge_target_type)
                    == Some(IndexType::NGram))
        {
            return Ok(output);
        }
        let fold = self.fold_output(dataset, kind, pending, remappable);
        match kind {
            IndexType::ZoneMap => {
                if (!single && fold.action != Action::MergeZones)
                    || zonemap::requires_rebuild_from_metadata(
                        dataset,
                        self.reference,
                        self.sources,
                    )
                    .await?
                {
                    return Ok(output);
                }
            }
            IndexType::BloomFilter => {
                if fold.action == Action::MergeZones {
                    if !bloomfilter::segments_merge_by_zones(dataset, self.reference, self.sources)
                        .await?
                    {
                        return Ok(output);
                    }
                } else if !single || !self.overlay.is_empty() {
                    return Ok(output);
                }
            }
            _ => {
                let can_merge_many = matches!(fold.action, Action::MergeRows(_))
                    && segment_has_merge_primitive(self.reference);
                if !can_merge_many && (!single || (!self.overlay.is_empty() && !remappable)) {
                    return Ok(output);
                }
            }
        }
        if pending && !remappable {
            // Keeping untranslated entries requires their original watermark.
            // It cannot also describe a newly materialized overlay.
            let oldest = fold.dataset_version;
            let fields = self.reference.dependency_fields();
            if dataset.fragments().iter().any(|f| {
                (self.effective.contains(f.id as u32) || self.unindexed.contains(f.id as u32))
                    && f.overlays
                        .iter()
                        .any(|o| overlay_affects_index(o, &fields, oldest, dataset.schema()))
            }) {
                return Ok(output);
            }
        }
        Ok(fold)
    }

    /// Bind the chosen fold to the physical reader at the pinned version.
    /// This may translate postings or retain a zone watermark. It cannot
    /// change owners, choose a new template or fall back to scanning old rows.
    pub async fn execute_fold(&self, dataset: &Dataset, index: &dyn ScalarIndex) -> Result<Output> {
        let reuse = dataset.open_frag_reuse_index(&NoOpMetricsCollector).await?;
        let pending = reuse
            .as_ref()
            .is_some_and(|fri| fragment_reuse_affects_segments(fri, self.sources.iter().copied()));
        let remappable = self.remappable(dataset, index).await?;
        let fold = self.fold_output(dataset, index.index_type(), pending, remappable);
        if self.sources.is_empty()
            || index.update_criteria().requires_old_data
            || (fold.action == Action::Update && self.sources.len() != 1)
        {
            return Err(Error::index(format!(
                "Cannot execute planned fold of {} sources for index '{}'",
                self.sources.len(),
                self.reference.name
            )));
        }
        Ok(fold)
    }

    fn fold_output(
        &self,
        dataset: &Dataset,
        kind: IndexType,
        pending: bool,
        remappable: bool,
    ) -> Output {
        let action = match kind {
            IndexType::ZoneMap | IndexType::BloomFilter => {
                if !remappable
                    && !self.tagged
                    && !pending
                    && self.sources.iter().all(|s| s.fragment_bitmap.is_some())
                {
                    Action::MergeZones
                } else {
                    Action::Update
                }
            }
            _ => {
                RowMergeKind::for_segment(self.reference).map_or(Action::Update, Action::MergeRows)
            }
        };
        let dataset_version = if pending && !remappable {
            self.sources
                .iter()
                .map(|s| s.dataset_version)
                .min()
                .unwrap_or(dataset.manifest.version)
        } else {
            dataset.manifest.version
        };
        Output {
            action,
            dataset_version,
        }
    }

    async fn remappable(&self, dataset: &Dataset, index: &dyn ScalarIndex) -> Result<bool> {
        // Preserve the instance veto for older external plugins.
        #[allow(deprecated)]
        if !index.can_remap() {
            return Ok(false);
        }
        let details = match &self.reference.index_details {
            Some(details) => details.clone(),
            None => {
                let (path, _) =
                    crate::index::append::index_field_path(dataset, self.reference).await?;
                fetch_index_details(dataset, &path, self.reference).await?
            }
        };
        IndexDetails(details.clone())
            .get_plugin()?
            .can_remap(details.as_ref())
    }
}
