// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use futures::{FutureExt, StreamExt, TryStreamExt, stream};
use lance_core::utils::address::RowAddress;
use lance_core::{Error, Result};
use lance_file::reader::FileReaderOptions;
use lance_file::versions::data_file_columns;
use lance_index::scalar::inverted::is_inverted_details_type;
use lance_index::scalar::zonemap::{ZoneMapIndex, ZoneMapIndexBuilderParams};
use lance_index::{
    INDEX_FILE_NAME, IndexType,
    frag_reuse::CompactFragReuseIndex,
    metrics::NoOpMetricsCollector,
    optimize::OptimizeOptions,
    progress::{IndexBuildProgress, NoopIndexBuildProgress},
    scalar::{
        OldIndexDataFilter, ScalarIndex,
        inverted::{InvertedIndex, METADATA_FILE},
        json,
        lance_format::LanceIndexStore,
        registry::{TrainingCriteria, TrainingOrdering},
        seed::{FragmentSeed, SEED_META_KEY_PREFIX},
        zonemap::ZoneMapIndexVersion,
    },
};
use lance_io::scheduler::{ScanScheduler, SchedulerConfig};
use lance_select::{RowAddrTreeMap, RowSetOps};
use lance_table::format::overlay::staleness::field_affects_index;
use lance_table::format::{Fragment, IndexMetadata};
use prost::Message;
use roaring::RoaringBitmap;
use uuid::Uuid;

use super::provenance::plain_fts_merge_source_coverage;
use super::segment::{merged_minor_version, needs_deletion_cleanup, written_minor_version};
use super::vector::ivf::{
    IVFIndex, PlanningModelByteBudget, SteadyStateRebalance, SteadyStateRebalanceAccumulator,
    VectorQuerySummary, VectorSegmentCompatibility, VectorSegmentModelRef,
    check_legacy_segment_readable, inspect_vector_segment_planning_model,
    inspect_vector_segment_query_summary, optimize_vector_indices,
    validate_vector_query_summary_against_first, vector_models_match,
    vector_models_share_merge_model,
};
use super::vector::{LogicalVectorIndex, VectorIndexParams, details, fresh_vector_segment_params};
use super::{IndexSegmentBuilder, loading::DatasetIndexInternalExt};
use crate::dataset::Dataset;
use crate::dataset::index::LanceIndexStoreExt;
use crate::dataset::overlay::{collect_overlay_stale_rows_for_segment, overlaid_fragments};
use crate::dataset::rowids::{load_row_id_sequences, translate_addr_treemap_to_row_ids};
use crate::index::frag_reuse::{
    MergeClaim, OpenPurpose, open_row_id_remapping_with_plan, tagged_merge_claim,
};
use crate::index::scalar::zonemap;
use crate::index::scalar::{
    IndexDetails, TrainingRows, TrainingScanOptions, fetch_index_details, label_list, list_element,
    load_fts_training_data, load_training_data, scan_training_data,
};
use crate::index::vector::builder::rename_identity_column_to_row_id;
use crate::index::vector::details::vector_index_details_default;

#[derive(Debug, Clone)]
pub struct IndexMergeResults<'a> {
    pub new_uuid: Uuid,
    pub removed_indices: Vec<&'a IndexMetadata>,
    pub new_fragment_bitmap: RoaringBitmap,
    pub new_dataset_version: u64,
    pub new_index_version: i32,
    pub new_index_details: prost_types::Any,
    /// List of files and their sizes for the merged index
    pub files: Vec<lance_table::format::IndexFile>,
    /// The generation of the segments whose contents the new one copies.
    /// `None` when it was built from source rows, which records what this
    /// build writes for the segment it produced.
    pub copied_minor_version: Option<u32>,
}

impl IndexMergeResults<'_> {
    /// The new segment as manifest metadata, named and keyed like `template`
    /// (the segment it replaces or extends).
    pub fn into_metadata(self, template: &IndexMetadata) -> IndexMetadata {
        let mut metadata = IndexMetadata {
            uuid: self.new_uuid,
            name: template.name.clone(),
            fields: template.fields.clone(),
            covering_fields: template.covering_fields.clone(),
            dataset_version: self.new_dataset_version,
            fragment_bitmap: Some(self.new_fragment_bitmap),
            index_details: Some(Arc::new(self.new_index_details)),
            index_version: self.new_index_version,
            created_at: Some(chrono::Utc::now()),
            base_id: None,
            files: Some(self.files),
            clustering_id: None,
            metadata: Default::default(),
            local_fragment_aliases: Default::default(),
            minor_version: 0,
        };
        let generation = self
            .copied_minor_version
            .unwrap_or_else(|| written_minor_version(&metadata));
        metadata.minor_version = generation;
        metadata
    }
}

async fn build_stable_row_id_filter(
    dataset: &Dataset,
    effective_old_frags: &RoaringBitmap,
) -> Result<RowAddrTreeMap> {
    // For stable row IDs we cannot derive fragment ownership from row_id bits.
    // Instead, we:
    // 1) keep only fragments still considered "effective" for the old index, and
    // 2) load their persisted row-id sequences from dataset metadata, then
    // 3) build one exact allow-list used to retain only still-valid old rows.
    let retained_frags = dataset
        .manifest
        .fragments
        .iter()
        .filter(|frag| effective_old_frags.contains(frag.id as u32))
        .cloned()
        .collect::<Vec<_>>();

    if retained_frags.is_empty() {
        return Ok(RowAddrTreeMap::new());
    }

    let row_id_sequences = load_row_id_sequences(dataset, &retained_frags)
        .try_collect::<Vec<_>>()
        .await?;

    let frag_by_id: std::collections::HashMap<u32, _> = dataset
        .get_fragments()
        .into_iter()
        .map(|f| (f.id() as u32, f))
        .collect();

    let mut row_id_maps = Vec::with_capacity(row_id_sequences.len());
    for (frag_id, seq) in &row_id_sequences {
        row_id_maps.push(live_row_ids(frag_by_id.get(frag_id), seq).await?);
    }
    let row_id_map_refs = row_id_maps.iter().collect::<Vec<_>>();

    // Merge all fragment-local row-id sets into one exact membership structure.
    Ok(<RowAddrTreeMap as RowSetOps>::union_all(&row_id_map_refs))
}

/// The fragment's live row ids: its persisted row-id sequence minus the rows
/// its deletion vector marks gone. A persisted sequence covers every row the
/// fragment ever held, so a row whose old copy was deleted (e.g. rewritten by an
/// update under the same stable row id) would otherwise be retained as a stale
/// old-index entry.
async fn live_row_ids(
    fragment: Option<&crate::dataset::fragment::FileFragment>,
    seq: &lance_table::rowids::RowIdSequence,
) -> Result<RowAddrTreeMap> {
    // Propagate a deletion-vector read failure rather than swallowing it: a
    // swallowed error would fall through to the "no deletions" branch below,
    // putting the deleted rows back into the allow-list as stale entries.
    let deletion_vector = match fragment {
        Some(f) if f.metadata().deletion_file.is_some() => f.get_deletion_vector().await?,
        _ => None,
    };
    Ok(match deletion_vector {
        Some(dv) => seq
            .iter()
            .enumerate()
            .filter(|(offset, _)| !dv.contains(*offset as u32))
            .map(|(_, row_id)| row_id)
            .collect(),
        None => RowAddrTreeMap::from(seq),
    })
}

/// Build the [`OldIndexDataFilter`] that must be applied to existing index
/// rows when their owning fragments have been pruned by compaction or
/// deletions.
///
/// `address_domain` must be `true` when the consuming index stores physical
/// row addresses rather than row ids (see
/// `ScalarIndex::results_are_row_addresses`). `build_stable_row_id_filter`
/// below produces row ids, which would be the wrong domain to filter such an
/// index's stored addresses against. Address-domain indices instead use fragment
/// membership and deletion vectors, without reading row-ID sequences or building
/// an allow-list of every live row. The filter is applied after address remapping.
pub async fn build_old_data_filter(
    dataset: &Dataset,
    effective_old_frags: &RoaringBitmap,
    deleted_old_frags: &RoaringBitmap,
    address_domain: bool,
) -> Result<Option<OldIndexDataFilter>> {
    if !address_domain && dataset.manifest.uses_stable_row_ids() {
        let valid_old_row_ids = build_stable_row_id_filter(dataset, effective_old_frags).await?;
        Ok(Some(OldIndexDataFilter::RowIds(valid_old_row_ids)))
    } else {
        if address_domain {
            let reader_dataset = Arc::new(dataset.clone());
            let fragments = effective_old_frags.iter().filter_map(|fragment_id| {
                dataset
                    .find_fragment(u64::from(fragment_id))
                    .filter(|fragment| fragment.deletion_file.is_some())
                    .map(|fragment| (fragment_id, fragment.clone()))
            });
            let mut deletions = stream::iter(fragments)
                .map(|(fragment_id, metadata)| {
                    let reader_dataset = reader_dataset.clone();
                    async move {
                        let fragment =
                            crate::dataset::fragment::FileFragment::new(reader_dataset, metadata);
                        let deleted = fragment.get_deletion_vector().await?;
                        Ok::<_, Error>((fragment_id, deleted))
                    }
                })
                .buffer_unordered(dataset.table_state.object_store.io_parallelism());
            let mut deleted_rows = RowAddrTreeMap::new();
            while let Some((fragment_id, deleted)) = deletions.try_next().await? {
                if let Some(deleted) = deleted
                    && !deleted.is_empty()
                {
                    deleted_rows.insert_bitmap(fragment_id, RoaringBitmap::from(deleted.as_ref()));
                }
            }
            if !deleted_rows.is_empty() {
                return Ok(Some(OldIndexDataFilter::RowAddresses {
                    to_keep: effective_old_frags.clone(),
                    to_remove: deleted_old_frags.clone(),
                    deleted_rows,
                }));
            }
        }
        Ok(Some(OldIndexDataFilter::Fragments {
            to_keep: effective_old_frags.clone(),
            to_remove: deleted_old_frags.clone(),
        }))
    }
}

/// On a table with a tagged fragment reuse history, the fragments each segment
/// ANSWERS FOR right now: its coverage as derived by the tagged reader (live
/// destinations reached through the ledger plus directly covered live
/// fragments). `None` on every other table.
///
/// A tagged segment's stored bitmap is provenance, not coverage: it names the
/// fragments the segment was built from, which a rewrite may have retired,
/// while the segment's addresses are translated to live fragments when it is
/// opened. Maintenance that reads a segment through the translating loader
/// therefore sees rows in these derived fragments, and must filter and account
/// for old data in this domain rather than in `stored ∩ live` (which is empty
/// for a fully rewritten segment and would drop every translated row).
///
/// `staged` supplies the plan of segments the manifest does not list (a staged
/// build being merged, see `plan_staged_segments`); their coverage comes from
/// that plan. A segment that is neither staged nor registered in the manifest
/// is an error: "not registered" is not "covers nothing". So is a segment whose
/// own logical index could not be verified: an unreadable index file is not a
/// verdict about coverage, and the caller replaces (removes) a segment it reads
/// as uncovered. Another logical index being unverifiable says nothing about
/// the segments asked about here.
pub async fn tagged_segment_coverage(
    dataset: &Dataset,
    segments: &[&IndexMetadata],
    staged: Option<&crate::index::frag_reuse::StagedRemappingPlans>,
) -> Result<Option<HashMap<Uuid, RoaringBitmap>>> {
    use crate::index::frag_reuse::SegmentRemappingPlan;

    let stored = crate::index::loading::load_all_indices(dataset).await?;
    if !stored
        .iter()
        .any(lance_table::system_index::frag_reuse::metadata::is_tagged)
    {
        return Ok(None);
    }
    // A segment the reader dropped because its format marker could not be
    // read is absent from the derived listing, and the empty coverage below
    // would make it dormant -- replaced, i.e. removed, on a fault that is
    // not a verdict about the segment. The listing carries that certainty per
    // logical index, and these coverage decisions are decided within one
    // logical index's sibling group, so only that group's uncertainty refuses.
    let listing = dataset.derive_index_listing(stored.clone()).await?;
    if let Some(unverified) = segments
        .iter()
        .find(|segment| listing.unverifiable.contains(&segment.name))
    {
        return Err(Error::index(format!(
            "could not verify the coverage of index {}: a segment's index file could not be read",
            unverified.name
        )));
    }
    let derived = listing.indices;
    let mut coverage = HashMap::with_capacity(segments.len());
    for segment in segments {
        if let Some(plan) = staged.and_then(|plans| plans.get(&segment.uuid)) {
            let bitmap = match plan {
                SegmentRemappingPlan::Identity => segment
                    .fragment_bitmap
                    .as_ref()
                    .map(|bitmap| bitmap & dataset.table_state.fragment_bitmap.as_ref())
                    .unwrap_or_default(),
                SegmentRemappingPlan::Translate { coverage, .. } => coverage.clone(),
                SegmentRemappingPlan::V0Merge(_) => {
                    return Err(Error::internal(
                        "Found a v0 merge plan in tagged index coverage",
                    ));
                }
                SegmentRemappingPlan::MissingCoverage(_) => {
                    return Err(Error::not_supported(format!(
                        "FRI query coverage is unavailable for staged segment {}",
                        segment.uuid
                    )));
                }
            };
            coverage.insert(segment.uuid, bitmap);
            continue;
        }
        if !stored.iter().any(|entry| entry.uuid == segment.uuid) {
            return Err(Error::invalid_input(format!(
                "segment {} is not registered in the manifest; a staged segment must be \
                 merged with its own translation plan",
                segment.uuid
            )));
        }
        // A registered segment the tagged reader excludes (no coverage it can
        // honor) has no old data reachable here; leave it empty rather than
        // fail, the loader reports the precise reason if it is actually opened.
        let Some(entry) = derived.iter().find(|entry| entry.uuid == segment.uuid) else {
            coverage.insert(segment.uuid, RoaringBitmap::new());
            continue;
        };
        let mut entry = entry.clone();
        dataset
            .verify_fts_coverage(std::slice::from_mut(&mut entry))
            .await?;
        coverage.insert(segment.uuid, entry.fragment_bitmap.unwrap_or_default());
    }
    Ok(Some(coverage))
}

/// Split the stored fragment coverage of `segments` into fragments still live in
/// `dataset` (`effective`) and fragments that compaction or deletion has already
/// retired (`deleted`).
pub fn split_segment_coverage<'a>(
    dataset: &Dataset,
    segments: impl IntoIterator<Item = &'a IndexMetadata>,
) -> (RoaringBitmap, RoaringBitmap) {
    let mut effective = RoaringBitmap::new();
    let mut deleted = RoaringBitmap::new();
    for segment in segments {
        if let Some(eff) = segment.effective_fragment_bitmap(&dataset.table_state.fragment_bitmap) {
            effective |= eff;
        }
        if let Some(del) = segment.deleted_fragment_bitmap(&dataset.table_state.fragment_bitmap) {
            deleted |= del;
        }
    }
    (effective, deleted)
}

pub fn fragment_reuse_affects_segments<'a>(
    frag_reuse_index: &CompactFragReuseIndex,
    segments: impl IntoIterator<Item = &'a IndexMetadata>,
) -> bool {
    segments.into_iter().any(|segment| {
        let Some(coverage) = segment.fragment_bitmap.as_ref() else {
            return false;
        };
        fragment_reuse_affects_segment(frag_reuse_index, coverage, segment.dataset_version)
    })
}

pub fn fragment_reuse_affects_segment(
    frag_reuse_index: &CompactFragReuseIndex,
    coverage: &RoaringBitmap,
    dataset_version: u64,
) -> bool {
    frag_reuse_index.details.versions.iter().any(|version| {
        version.groups.iter().any(|group| {
            if group.changed_row_addrs.is_empty() {
                return false;
            }
            let covers_old = group
                .old_frags
                .iter()
                .any(|fragment| coverage.contains(fragment.id as u32));
            let covers_new = group
                .new_frags
                .iter()
                .any(|fragment| coverage.contains(fragment.id as u32));
            // A segment built at or before `version.dataset_version` predates the
            // rewrite, even if its coverage already moved onto the new fragments.
            version.dataset_version >= dataset_version && (covers_old || covers_new)
        })
    })
}

/// Build one [`OldIndexDataFilter`] per segment and return their effective coverage.
///
/// `staged` carries the plans of segments the manifest does not list (see
/// [`tagged_segment_coverage`]); committed merges pass `None`.
///
/// See [`build_old_data_filter`] for the meaning of `address_domain`.
pub async fn build_per_segment_filters(
    dataset: &Dataset,
    segments: &[&IndexMetadata],
    staged: Option<&crate::index::frag_reuse::StagedRemappingPlans>,
    address_domain: bool,
) -> Result<(RoaringBitmap, Vec<Option<OldIndexDataFilter>>)> {
    if let Some(coverage) = tagged_segment_coverage(dataset, segments, staged).await? {
        // Translated addresses live in the derived coverage; retired source
        // fragments never appear in them, so there is nothing to remove.
        let mut effective_union = RoaringBitmap::new();
        let mut filters = Vec::with_capacity(segments.len());
        for segment in segments {
            let effective = coverage.get(&segment.uuid).cloned().ok_or_else(|| {
                Error::internal(format!(
                    "tagged coverage missing for segment {}",
                    segment.uuid
                ))
            })?;
            effective_union |= &effective;
            filters.push(
                build_old_data_filter(dataset, &effective, &RoaringBitmap::new(), address_domain)
                    .await?,
            );
        }
        return Ok((effective_union, filters));
    }
    if dataset.manifest.uses_stable_row_ids() && !address_domain {
        let mut effective_union = RoaringBitmap::new();
        let mut filters = Vec::with_capacity(segments.len());
        for segment in segments {
            let effective = segment
                .effective_fragment_bitmap(&dataset.table_state.fragment_bitmap)
                .ok_or_else(|| {
                    Error::invalid_input(format!(
                        "CreateIndex: segment {} is missing fragment coverage",
                        segment.uuid
                    ))
                })?;
            effective_union |= &effective;
            filters.push(
                build_old_data_filter(dataset, &effective, &RoaringBitmap::new(), address_domain)
                    .await?,
            );
        }
        return Ok((effective_union, filters));
    }

    let mut effective_union = RoaringBitmap::new();
    let mut filters = Vec::with_capacity(segments.len());
    for segment in segments {
        if segment.fragment_bitmap.is_none() {
            return Err(Error::invalid_input(format!(
                "CreateIndex: segment {} is missing fragment coverage",
                segment.uuid
            )));
        }
        let effective = segment
            .effective_fragment_bitmap(&dataset.table_state.fragment_bitmap)
            .unwrap_or_default();
        let deleted = segment
            .deleted_fragment_bitmap(&dataset.table_state.fragment_bitmap)
            .unwrap_or_default();
        effective_union |= &effective;
        filters.push(build_old_data_filter(dataset, &effective, &deleted, address_domain).await?);
    }
    Ok((effective_union, filters))
}

/// What a remapping merge re-reads. Returns the stale rows, those an overlay replaced after
/// the source segment covering them was built, which are dropped from each source's
/// carried-over entries, and the scan selection: those rows and every row of the unindexed
/// fragments, as one selection so the scan sorts them together.
///
/// The two are keyed differently. The stale rows are keyed like the old-data filter they are
/// subtracted from, so they follow `address_domain` exactly as [`build_old_data_filter`] does:
/// addresses for an address-domain index, row ids only when the dataset uses stable row ids
/// and the index does not. The selection is keyed by what the scanner takes, which is always
/// the `_rowid` domain (see [`Scanner::with_row_id_prefilter`]), whatever the index stores.
///
/// [`Scanner::with_row_id_prefilter`]: crate::dataset::scanner::Scanner::with_row_id_prefilter
async fn overlay_rescan(
    dataset: &Dataset,
    selected_old_indices: &[&IndexMetadata],
    tagged_coverage: Option<&HashMap<Uuid, RoaringBitmap>>,
    effective_old_frags: &RoaringBitmap,
    unindexed: &[Fragment],
    address_domain: bool,
) -> Result<(RowAddrTreeMap, TrainingRows)> {
    // The same per-row, field-aware, version-gated check the scanner masks by.
    let overlaid = overlaid_fragments(&dataset.manifest.fragments);
    let mut stale_offsets: HashMap<u32, RoaringBitmap> = HashMap::new();
    for segment in selected_old_indices {
        let mut segment = Cow::Borrowed(*segment);
        if let Some(coverage) = tagged_coverage {
            // Tagged bitmaps name retired sources. Match overlays against each
            // segment's live coverage, retaining its own fields and version gate.
            let bitmap = coverage.get(&segment.uuid).ok_or_else(|| {
                Error::internal(format!(
                    "tagged coverage missing for segment {}",
                    segment.uuid
                ))
            })?;
            segment.to_mut().fragment_bitmap = Some(bitmap.clone());
        }
        collect_overlay_stale_rows_for_segment(
            segment.as_ref(),
            &overlaid,
            &mut stale_offsets,
            dataset.schema(),
        )?;
    }
    let mut stale_rows = RowAddrTreeMap::new();
    for (fragment_id, offsets) in stale_offsets {
        if effective_old_frags.contains(fragment_id) {
            stale_rows.insert_bitmap(fragment_id, offsets);
        }
    }
    if stale_rows.is_empty() {
        return Ok((stale_rows, TrainingRows::Fragments(unindexed.to_vec())));
    }
    let mut selection = stale_rows.clone();
    for fragment in unindexed {
        selection.insert_fragment(fragment.id as u32);
    }
    if dataset.manifest.uses_stable_row_ids() {
        selection = translate_addr_treemap_to_row_ids(dataset, &selection).await?;
        if !address_domain {
            stale_rows = translate_addr_treemap_to_row_ids(dataset, &stale_rows).await?;
        }
    }
    Ok((stale_rows, TrainingRows::Rows(selection)))
}

/// Whether a merge's old-data filters, and so the stale rows subtracted from them, key rows by
/// physical address rather than by stable row id (see [`build_old_data_filter`] and
/// [`overlay_rescan`]). Delegated to [`ScalarIndexPlugin::old_data_address_domain`].
fn old_data_address_domain(
    reference_details: Option<&prost_types::Any>,
    reference_index: &dyn ScalarIndex,
) -> bool {
    reference_details
        .and_then(|details| {
            super::scalar::SCALAR_INDEX_PLUGIN_REGISTRY
                .get_plugin_by_details(details)
                .ok()
        })
        .map_or_else(
            || reference_index.results_are_row_addresses(),
            |plugin| plugin.old_data_address_domain(reference_index),
        )
}

/// Remove `stale_rows` from a segment's old-data filter ([`OldIndexDataFilter`]): the rows
/// an overlay replaced after the segment was built, keyed like the filter (see
/// [`overlay_rescan`]). The merge re-reads them.
fn block_stale_rows(
    dataset: &Dataset,
    filter: Option<OldIndexDataFilter>,
    stale_rows: &RowAddrTreeMap,
) -> Option<OldIndexDataFilter> {
    match filter {
        // `to_remove` is bookkeeping no scalar merge reads.
        Some(OldIndexDataFilter::Fragments {
            to_keep,
            to_remove: _,
        }) if stale_rows
            .iter()
            .any(|(fragment_id, _)| to_keep.contains(*fragment_id)) =>
        {
            // Every row of the kept fragments, one run each, minus the stale ones.
            let mut allow = RowAddrTreeMap::new();
            for fragment_id in to_keep.iter() {
                let physical_rows = dataset
                    .get_fragment(fragment_id as usize)
                    .and_then(|fragment| fragment.metadata().physical_rows);
                match physical_rows {
                    Some(physical_rows) => {
                        let start = u64::from(RowAddress::new_from_parts(fragment_id, 0));
                        allow.insert_range(start..start + physical_rows as u64);
                    }
                    None => allow.insert_fragment(fragment_id),
                }
            }
            allow -= stale_rows;
            Some(OldIndexDataFilter::RowIds(allow))
        }
        Some(OldIndexDataFilter::RowIds(valid)) => {
            Some(OldIndexDataFilter::RowIds(valid - stale_rows))
        }
        Some(OldIndexDataFilter::RowAddresses {
            to_keep,
            to_remove,
            mut deleted_rows,
        }) => {
            deleted_rows |= stale_rows;
            Some(OldIndexDataFilter::RowAddresses {
                to_keep,
                to_remove,
                deleted_rows,
            })
        }
        other @ (None | Some(OldIndexDataFilter::Fragments { .. })) => other,
    }
}

/// Reads one column's write seeds from fragments' current data files.
pub struct SeedHarvester<'a> {
    dataset: &'a Dataset,
    field: &'a lance_core::datatypes::Field,
    /// One scheduler per base store, shared by concurrent harvests.
    schedulers: std::sync::Mutex<HashMap<Option<u32>, Arc<ScanScheduler>>>,
}

impl<'a> SeedHarvester<'a> {
    /// A harvester for the top-level field with `field_id`. `SeedCollector`
    /// writes seeds only for top-level fields, and a nested leaf can share
    /// its name with a different, seeded top-level column, so any other
    /// field has no seeds to read.
    pub fn for_field_id(dataset: &'a Dataset, field_id: i32) -> Option<Self> {
        let field = dataset.schema().fields.iter().find(|f| f.id == field_id)?;
        Some(Self {
            dataset,
            field,
            schedulers: std::sync::Mutex::new(HashMap::new()),
        })
    }

    /// A harvester for the top-level column at field path `column`, which
    /// may be quoted. A nested path has no seed of its own and yields `None`;
    /// resolving the path keeps it apart from a top-level name that reads
    /// the same.
    pub fn for_column(dataset: &'a Dataset, column: &str) -> Option<Self> {
        let path = dataset.schema().resolve(column)?;
        let [field] = path.as_slice() else {
            return None;
        };
        Self::for_field_id(dataset, field.id)
    }

    /// The scan scheduler for `base_id`, created on first use. A concurrent
    /// first use may build one twice; the first one cached wins.
    async fn scheduler(&self, base_id: Option<u32>) -> Result<Arc<ScanScheduler>> {
        if let Some(scheduler) = self.schedulers.lock().unwrap().get(&base_id) {
            return Ok(scheduler.clone());
        }
        let store = self.dataset.object_store(base_id).await?;
        let config = SchedulerConfig::max_bandwidth(&store);
        let scheduler = ScanScheduler::new(store, config);
        Ok(self
            .schedulers
            .lock()
            .unwrap()
            .entry(base_id)
            .or_insert(scheduler)
            .clone())
    }

    /// The seed `fragment`'s current data file stores for the column.
    ///
    /// `None` if the fragment has no seed entry, its file cannot be opened,
    /// or the seed's field identity cannot be verified. Index-type-specific
    /// validation (e.g. `rows_per_zone` checks) is left to the caller via
    /// [`FragmentSeed::metadata_value`].
    pub async fn harvest(&self, fragment: &Fragment) -> Result<Option<FragmentSeed>> {
        let dataset = self.dataset;
        let field = self.field;
        // An overlay on the column (or a field it contains or is nested in)
        // changes values the base file's seed never saw, so that seed is no
        // bound on the fragment's current values.
        let indexed = [field.id];
        if fragment.overlays.iter().any(|overlay| {
            overlay
                .data_file
                .fields
                .iter()
                .any(|field_id| field_affects_index(*field_id, &indexed, dataset.schema()))
        }) {
            return Ok(None);
        }
        // A column replacement can retain an older file for other columns.
        // Its seed still describes the old values, even after the manifest
        // stops mapping this column to that file.
        let Some(data_file) = fragment.files.iter().rev().find(|file| {
            file.schema(dataset.schema())
                .field_by_id(field.id)
                .is_some()
        }) else {
            return Ok(None);
        };

        let (_, path) = dataset.resolve_data_file_location(data_file).await?;
        let scheduler = self.scheduler(data_file.base_id).await?;
        // The manifest's size for the serving file, when it has one; the
        // scheduler probes and caches it otherwise.
        let Ok(file_scheduler) = scheduler.open_file(&path, &data_file.file_size_bytes).await
        else {
            return Ok(None);
        };

        let Ok(reader) = lance_file::reader::FileReader::try_open(
            file_scheduler,
            None,
            Default::default(),
            &dataset
                .table_state
                .metadata_cache
                .file_metadata_cache(&path),
            FileReaderOptions::default(),
        )
        .await
        else {
            return Ok(None);
        };

        // Renames preserve the manifest's field IDs, but seed keys retain
        // the names used when writing the file. Resolve the stored field
        // through its physical column, since field IDs can also be remapped.
        let Some((_, column_index)) = data_file
            .fields
            .iter()
            .zip(data_file.column_indices.iter())
            .find(|(id, column_index)| **id == field.id && **column_index >= 0)
        else {
            return Ok(None);
        };
        let metadata = reader.metadata();
        let file_schema = &metadata.file_schema;
        let (stored_ids, stored_columns) = data_file_columns(metadata.version, file_schema);
        // Blob footers can retain descriptor fields without physical columns.
        // Their inferred positions must not select another column's seed.
        if stored_columns.len() != metadata.column_metadatas.len() {
            return Ok(None);
        }
        let Some((stored_id, _)) = stored_ids
            .iter()
            .zip(&stored_columns)
            .find(|(_, stored_column)| *stored_column == column_index)
        else {
            return Ok(None);
        };
        let Some(stored_field) = file_schema
            .fields
            .iter()
            .find(|stored| stored.id == *stored_id && stored.data_type() == field.data_type())
        else {
            return Ok(None);
        };
        let meta_key = format!("{}{}", SEED_META_KEY_PREFIX, stored_field.name);
        let Some(meta_value) = file_schema.metadata.get(&meta_key).cloned() else {
            return Ok(None);
        };

        // The buf_index is always the portion before the first ':'.
        let Some(buf_index_str) = meta_value.split(':').next() else {
            return Ok(None);
        };
        let Ok(buf_index) = buf_index_str.parse::<u32>() else {
            return Ok(None);
        };

        let Ok(bytes) = reader.read_global_buffer(buf_index).await else {
            return Ok(None);
        };

        let Some(physical_rows) = fragment.physical_rows else {
            return Ok(None);
        };
        Ok(Some(FragmentSeed {
            fragment_id: fragment.id,
            physical_rows: physical_rows as u64,
            bytes,
            metadata_value: meta_value,
        }))
    }
}

/// Attempt to read seed buffers for `index` from `fragments`' data files.
///
/// Returns `Some(vec)` only if every fragment has a seed entry whose field
/// identity can be verified; returns `None` if a seed is missing, its file
/// cannot be opened, or its physical column mapping cannot be verified.
async fn try_harvest_seeds(
    dataset: &Dataset,
    fragments: &[Fragment],
    index: &IndexMetadata,
) -> Result<Option<Vec<FragmentSeed>>> {
    if fragments.is_empty() {
        return Ok(Some(Vec::new()));
    }
    let Some(field_id) = index.keyed_field() else {
        return Ok(None);
    };
    let Some(harvester) = SeedHarvester::for_field_id(dataset, field_id) else {
        return Ok(None);
    };
    let mut seeds = Vec::with_capacity(fragments.len());
    for fragment in fragments {
        let Some(seed) = harvester.harvest(fragment).await? else {
            return Ok(None);
        };
        seeds.push(seed);
    }
    Ok(Some(seeds))
}

async fn load_unindexed_training_data(
    dataset: &Dataset,
    field_path: &str,
    update_criteria: &lance_index::scalar::UpdateCriteria,
    unindexed: TrainingRows,
) -> Result<datafusion::execution::SendableRecordBatchStream> {
    let selection = if update_criteria.requires_old_data {
        None
    } else {
        Some(unindexed)
    };
    scan_training_data(
        dataset,
        field_path,
        &update_criteria.data_criteria,
        selection,
        TrainingScanOptions::default(),
    )
    .await
}

/// Build a fresh, canonical (non-sharded) scalar index over `fragment_ids`,
/// reusing `reference_index`'s params and training criteria.
async fn rebuild_scalar_segment(
    dataset: &Dataset,
    reference_index: &Arc<dyn ScalarIndex>,
    field_path: &str,
    uuid: Uuid,
    fragment_ids: Vec<u32>,
    progress: Arc<dyn IndexBuildProgress>,
) -> Result<super::scalar::BuiltScalarIndex> {
    let params = reference_index.derive_index_params()?;
    let update_criteria = reference_index.update_criteria();
    // A zone map rebuild goes through the metadata-aware builder with the
    // same fragment ids: it scans exactly those fragments (less what their
    // seeds cover) and knows each fragment's physical row count, so its
    // zones are cut at the configured boundaries even past deleted tails.
    if let Some(zone_map) = reference_index.as_any().downcast_ref::<ZoneMapIndex>() {
        let zone_map_params = serde_json::from_str::<ZoneMapIndexBuilderParams>(
            params.params.as_deref().unwrap_or("{}"),
        )?;
        let index_store = LanceIndexStore::from_dataset_for_new(dataset, &uuid)?;
        let created = crate::index::scalar::zonemap::build_segment_with_seeds(
            dataset,
            field_path,
            zone_map_params,
            zone_map.value_type(),
            Some(fragment_ids),
            &update_criteria.data_criteria,
            &index_store,
            progress.as_ref(),
        )
        .await?;
        return Ok(super::scalar::BuiltScalarIndex::from_created(
            created,
            &index_store,
        ));
    }
    let training_data = load_training_data(
        dataset,
        field_path,
        &update_criteria.data_criteria,
        None,
        true,
        Some(fragment_ids),
        TrainingScanOptions::default(),
    )
    .await?;
    super::scalar::build_scalar_index(
        dataset,
        field_path,
        uuid,
        &params,
        true,
        None,
        Some((training_data, update_criteria.data_criteria.clone())),
        progress,
    )
    .await
}

/// Build a new segment of `reference`'s index over `fragment_ids` from their
/// rows alone, with its parameters and in the layout this build writes.
/// Nothing is read from the segments that cover those fragments now.
pub(super) async fn rebuild_scalar_segment_from_rows<'a>(
    dataset: &Dataset,
    reference: &IndexMetadata,
    fragment_ids: Vec<u32>,
    progress: Arc<dyn IndexBuildProgress>,
) -> Result<IndexMergeResults<'a>> {
    let (field_path, resolved_fts) = index_field_path(dataset, reference).await?;
    let index = dataset
        .open_scalar_index_for_maintenance(&field_path, &reference.uuid, &NoOpMetricsCollector)
        .await?;
    let uuid = Uuid::new_v4();
    let created = if let Some(resolved) = &resolved_fts {
        let inverted = index
            .as_any()
            .downcast_ref::<InvertedIndex>()
            .ok_or_else(|| Error::index("expected inverted index training parameters"))?;
        let criteria = index.update_criteria().data_criteria;
        let rows = load_fts_training_data(
            dataset,
            resolved,
            &criteria,
            None,
            true,
            Some(fragment_ids.clone()),
            inverted.params(),
        )
        .await?;
        super::scalar::build_scalar_index(
            dataset,
            &resolved.canonical_path,
            uuid,
            &index.derive_index_params()?,
            true,
            None,
            Some((rows, criteria)),
            progress,
        )
        .await?
    } else {
        rebuild_scalar_segment(
            dataset,
            &index,
            &field_path,
            uuid,
            fragment_ids.clone(),
            progress,
        )
        .await?
    };
    Ok(IndexMergeResults {
        new_uuid: uuid,
        removed_indices: Vec::new(),
        new_fragment_bitmap: fragment_ids.into_iter().collect(),
        new_dataset_version: dataset.manifest.version,
        new_index_version: created.index_version as i32,
        new_index_details: created.index_details,
        files: created.files,
        copied_minor_version: None,
    })
}

/// The index segments to rewrite in this optimize pass.
///
/// Normally the trailing `num_indices_to_merge` segments. Under stable row IDs,
/// older segments that need deletion cleanup also join the merge when a fragment
/// they cover has a deletion vector. The deletion check is conservative for
/// those segments because it cannot tell whether they were built after the
/// deletions.
pub fn select_segments_to_merge<'a>(
    dataset: &Dataset,
    old_indices: &[&'a IndexMetadata],
    options: &OptimizeOptions,
) -> Vec<&'a IndexMetadata> {
    let num_to_merge = options
        .num_indices_to_merge
        .unwrap_or(1)
        .min(old_indices.len());
    let tail_start = old_indices.len() - num_to_merge;

    // Append mode defers cleanup. Only an SRID table with segments outside
    // the requested tail can need any additional segments.
    if num_to_merge == 0 || tail_start == 0 || !dataset.manifest.uses_stable_row_ids() {
        return old_indices[tail_start..].to_vec();
    }

    let deleted_frags: RoaringBitmap = dataset
        .fragments()
        .iter()
        .filter(|f| f.deletion_file.is_some())
        .map(|f| f.id as u32)
        .collect();
    if deleted_frags.is_empty() {
        return old_indices[tail_start..].to_vec();
    }

    let mut selected = old_indices[..tail_start]
        .iter()
        .copied()
        .filter(|idx| {
            needs_deletion_cleanup(idx)
                && idx
                    .effective_fragment_bitmap(&dataset.table_state.fragment_bitmap)
                    .is_some_and(|eff| !eff.is_disjoint(&deleted_frags))
        })
        .collect::<Vec<_>>();
    selected.extend_from_slice(&old_indices[tail_start..]);
    selected
}

/// Select the old segments for scalar optimize. With no new fragments, at
/// least two old segments must be selected. An empty selection with new
/// fragments is an append-only build.
pub(super) fn select_scalar_segments_to_optimize<'a>(
    dataset: &Dataset,
    segments: &[&'a IndexMetadata],
    unindexed: &[Fragment],
    options: &OptimizeOptions,
) -> Option<Vec<&'a IndexMetadata>> {
    let selected = select_segments_to_merge(dataset, segments, options);
    (!unindexed.is_empty() || selected.len() > 1).then_some(selected)
}

/// Whether a scalar index can merge multiple segments without rescanning their data.
fn has_segment_merge_primitive(index_type: IndexType) -> bool {
    match index_type {
        IndexType::BTree
        | IndexType::Bitmap
        | IndexType::Fm
        | IndexType::LabelList
        | IndexType::NGram
        | IndexType::MinHashLsh => true,
        #[cfg(feature = "geo")]
        IndexType::RTree => true,
        _ => false,
    }
}

#[allow(clippy::too_many_arguments)]
async fn merge_scalar_indices<'a>(
    dataset: Arc<Dataset>,
    old_indices: &[&'a IndexMetadata],
    unindexed: &[Fragment],
    options: &OptimizeOptions,
    index_type: IndexType,
    field_path: &str,
    base_unindexed_bitmap: RoaringBitmap,
) -> Result<
    Option<(
        Uuid,
        Vec<&'a IndexMetadata>,
        RoaringBitmap,
        super::scalar::BuiltScalarIndex,
        u64,
        // Whether the segment was built from source rows rather than merged.
        bool,
    )>,
> {
    if old_indices.is_empty() {
        return Err(Error::index(
            "merge_scalar_indices: no previous index found".to_string(),
        ));
    }

    // An upgrade rebuilds every segment of the index from its rows.
    let upgrade = options.max_rows_to_upgrade.is_some();
    let selected = if upgrade {
        Some(old_indices.to_vec())
    } else {
        select_scalar_segments_to_optimize(&dataset, old_indices, unindexed, options)
    };
    let Some(mut selected_old_indices) = selected else {
        return Ok(None);
    };

    // Whether a segment's type moved to an address-domain format version, so
    // that it may predate that move: BTree, Bitmap, LabelList, NGram, RTree,
    // MinHashLsh, and a JSON index over a target that stores row addresses
    // today.
    let migrated_to_row_addrs = |segment: &IndexMetadata| {
        has_legacy_row_id_domain(index_type)
            || segment
                .index_details
                .as_deref()
                .is_some_and(json::wraps_row_addr_domain_target)
    };

    // `select_segments_to_merge` only looks at the trailing `num_indices_to_merge`
    // segments (plus any deletion-affected one); with `num_indices_to_merge: Some(0)`
    // (append mode) it selects none at all. A row-id-domain segment of such a
    // migrated type left outside that selection would otherwise survive
    // untouched beside the freshly built address-domain segment this call is
    // about to create. `LogicalScalarIndex` takes the whole named index's
    // result domain from its first segment alone, so that mix makes every
    // match the new segment finds look like a row id needing resolution, and
    // matching rows silently vanish when that resolution misses. Fold every
    // such segment into this rebuild, regardless of which ones the
    // trailing-window heuristic already picked, so the named index never
    // ends up straddling both domains.
    if dataset.manifest.uses_stable_row_ids() {
        for idx in old_indices {
            if migrated_to_row_addrs(idx)
                && !idx.results_are_row_addrs()
                && !selected_old_indices
                    .iter()
                    .any(|selected| selected.uuid == idx.uuid)
            {
                selected_old_indices.push(idx);
            }
        }
    }

    let mut learned_json_reference = None;
    let json_requires_rebuild = if index_type == IndexType::Scalar {
        let reference = selected_old_indices
            .first()
            .copied()
            .unwrap_or(old_indices[old_indices.len() - 1]);
        let learned = super::scalar::json::reference_with_learned_type(
            dataset.as_ref(),
            field_path,
            reference,
            old_indices,
        )
        .await?;
        if learned.uuid != reference.uuid {
            learned_json_reference = Some(learned);
        }
        let index = dataset
            .open_scalar_index_for_maintenance(field_path, &learned.uuid, &NoOpMetricsCollector)
            .await?;
        if index
            .as_any()
            .downcast_ref::<json::JsonIndex>()
            .is_some_and(json::JsonIndex::needs_type_inference)
        {
            // Include overlaid rows as well as appended fragments: an overlay
            // can establish the first non-null value of an indexed path.
            let coverage = tagged_segment_coverage(dataset.as_ref(), old_indices, None).await?;
            let effective = match &coverage {
                Some(coverage) => coverage
                    .values()
                    .fold(RoaringBitmap::new(), |acc, bitmap| acc | bitmap),
                None => split_segment_coverage(dataset.as_ref(), old_indices.iter().copied()).0,
            };
            let address_domain =
                old_data_address_domain(learned.index_details.as_deref(), index.as_ref());
            let (_, rows) = overlay_rescan(
                dataset.as_ref(),
                old_indices,
                coverage.as_ref(),
                &effective,
                unindexed,
                address_domain,
            )
            .await?;
            super::scalar::json::needs_type_rebuild(
                dataset.as_ref(),
                field_path,
                index.as_ref(),
                rows,
            )
            .await?
        } else {
            false
        }
    } else {
        false
    };
    if json_requires_rebuild {
        // Learning a type must replace every segment, even in append mode.
        // Retaining an empty segment's fallback type would leave incompatible
        // query domains and disable indexed queries for the whole named index.
        selected_old_indices = old_indices.to_vec();
    }

    // On a tagged history the merged segment commits the live coverage its
    // file is written for. A selection that cannot claim it as a whole is
    // left untouched and only the unindexed fragments are indexed, as in
    // append mode.
    let selected_uuids: Vec<Uuid> = selected_old_indices.iter().map(|idx| idx.uuid).collect();
    let live_claim = match tagged_merge_claim(
        dataset.as_ref(),
        &old_indices[0].name,
        &selected_uuids,
        &base_unindexed_bitmap,
    )
    .await?
    {
        None => None,
        Some(MergeClaim::Admitted(claim)) => Some(claim),
        Some(MergeClaim::Declined) => {
            if unindexed.is_empty() {
                return Ok(None);
            }
            selected_old_indices.clear();
            Some(RoaringBitmap::new())
        }
    };
    // The stable-row-id fold-in above must never meet a tagged history.
    if live_claim.is_some() && dataset.manifest.uses_stable_row_ids() {
        return Err(Error::internal(
            "merge_scalar_indices: a tagged fragment reuse history on a stable-row-id table"
                .to_string(),
        ));
    }

    // For the delta case (`selected` empty) the reference is purely
    // for reading params; fall back to the last old index then.
    let reference_idx = selected_old_indices
        .first()
        .copied()
        .unwrap_or(old_indices[old_indices.len() - 1]);

    // A list-element index whose key fields were dropped or changed type is no
    // longer queried. Leave it as it is rather than index new rows under keys
    // the column no longer has.
    if reference_idx
        .index_details
        .as_deref()
        .is_some_and(list_element::is_list_element)
        && !list_element::key_fields_resolve(dataset.schema(), reference_idx)?
    {
        log::warn!(
            "Not optimizing index '{}' on column '{field_path}': a key field was dropped or \
             changed type since it was built. Drop and recreate the index.",
            reference_idx.name
        );
        return Ok(None);
    }
    let reference_index = dataset
        .open_scalar_index_for_maintenance(field_path, &reference_idx.uuid, &NoOpMetricsCollector)
        .await?;
    // A sibling supplies learned parameters, never the data being merged:
    // coverage, filters and removal all refer to the selected source segment.
    let training_reference = if let Some(learned) = learned_json_reference {
        dataset
            .open_scalar_index_for_maintenance(field_path, &learned.uuid, &NoOpMetricsCollector)
            .await?
    } else {
        reference_index.clone()
    };

    let update_criteria = reference_index.update_criteria();

    // Effective = bitmap ∩ live fragments; deleted = bitmap \ live fragments.
    // On a tagged table the selected segments' old data is instead the coverage
    // the tagged reader derives for them (translated, live), and retired source
    // fragments are not something to remove from translated addresses.
    let tagged_coverage =
        tagged_segment_coverage(dataset.as_ref(), &selected_old_indices, None).await?;
    let (effective_old_frags, deleted_old_frags) = match &tagged_coverage {
        Some(coverage) => (
            selected_old_indices
                .iter()
                .filter_map(|index| coverage.get(&index.uuid))
                .fold(RoaringBitmap::new(), |acc, bitmap| acc | bitmap),
            RoaringBitmap::new(),
        ),
        None => split_segment_coverage(dataset.as_ref(), selected_old_indices.iter().copied()),
    };

    // Keep honoring the deprecated instance-level check for external plugins
    // that predate ScalarIndexPlugin::can_remap. Short-circuit so their `false`
    // never reaches the metadata check or a remap attempt.
    #[allow(deprecated)]
    let is_remappable = if reference_index.can_remap() {
        let reference_details =
            fetch_index_details(dataset.as_ref(), field_path, reference_idx).await?;
        IndexDetails(reference_details.clone())
            .get_plugin()?
            .can_remap(reference_details.as_ref())?
    } else {
        false
    };

    // A remapping merge is stamped with the manifest it read (below): its sources were
    // translated through the fragment-reuse index, so the trim may retire the versions they
    // predate, and overlay masking will trust it for every overlay up to that manifest.
    // Entries carried over from a source never incorporate overlays committed after it was
    // built, so those rows are dropped from the carried-over data and re-read instead.
    // The domain every old-data filter below keys rows by, which the stale rows
    // subtracted from them must share. `legacy_domain_mismatch` below forces a
    // rebuild instead of a merge for a row-id-domain segment of a migrated type
    // under stable row ids, so a merged BTree or Bitmap segment is
    // address-domain (or the dataset lacks stable row ids and the two domains
    // coincide).
    let address_domain = old_data_address_domain(
        reference_idx.index_details.as_deref(),
        reference_index.as_ref(),
    );
    let (stale_rows, scan_selection) = if is_remappable {
        overlay_rescan(
            dataset.as_ref(),
            &selected_old_indices,
            tagged_coverage.as_ref(),
            &effective_old_frags,
            unindexed,
            address_domain,
        )
        .await?
    } else {
        (
            RowAddrTreeMap::new(),
            TrainingRows::Fragments(unindexed.to_vec()),
        )
    };

    // Everything the merged segment will answer for, all of it live: the
    // fragments a from-scratch rebuild scans and the bitmap it commits.
    let mut rebuild_frags = base_unindexed_bitmap.clone();
    rebuild_frags |= live_claim.as_ref().unwrap_or(&effective_old_frags);
    let new_uuid = Uuid::new_v4();

    let json_merge_target = reference_idx
        .index_details
        .as_deref()
        .and_then(super::scalar::json::merge_target_type);
    let frag_reuse_index = dataset.open_frag_reuse_index(&NoOpMetricsCollector).await?;
    let ngram_requires_rebuild = (index_type == IndexType::NGram
        || json_merge_target == Some(IndexType::NGram))
        && frag_reuse_index.as_ref().is_some_and(|frag_reuse_index| {
            fragment_reuse_affects_segments(frag_reuse_index, selected_old_indices.iter().copied())
        });

    // A segment of a migrated type persisted before address-domain support
    // stores row ids directly. Merging it with newly scanned address-domain
    // data on a stable-row-id dataset would silently combine two different
    // domains in the same postings column, so such a segment must be rebuilt
    // from scratch (a full rescan, never touching its stale page data) rather
    // than merged. Harmless elsewhere: without stable row ids the two domains
    // coincide.
    let legacy_domain_mismatch = dataset.manifest.uses_stable_row_ids()
        && selected_old_indices
            .iter()
            .any(|segment| migrated_to_row_addrs(segment) && !segment.results_are_row_addrs());

    let zonemap_has_aliases = index_type == IndexType::ZoneMap
        && selected_old_indices
            .iter()
            .any(|segment| !segment.local_fragment_aliases.is_empty());

    // Leave tagged and pending-remap maintenance on the existing update/rebuild path.
    let zonemap_merges_by_zones = index_type == IndexType::ZoneMap
        && !is_remappable
        && !zonemap_has_aliases
        && tagged_coverage.is_none()
        && !effective_old_frags.is_empty()
        && selected_old_indices
            .iter()
            .all(|segment| segment.fragment_bitmap.is_some())
        && !frag_reuse_index.as_ref().is_some_and(|reuse| {
            fragment_reuse_affects_segments(reuse, selected_old_indices.iter().copied())
        });

    let zonemap_requires_rebuild = if zonemap_has_aliases {
        true
    } else if index_type == IndexType::ZoneMap
        && let [segment] = selected_old_indices.as_slice()
    {
        // An old file version lacks statistics required by the current writer.
        if segment.index_version < ZoneMapIndexVersion::CURRENT as i32 {
            true
        } else if let Some(reuse) = frag_reuse_index.as_deref() {
            zonemap::refresh_overlaps_remapped_zones(
                reference_index.as_ref(),
                reuse,
                &base_unindexed_bitmap,
            )?
        } else {
            false
        }
    } else if zonemap_merges_by_zones {
        zonemap::requires_rebuild_from_metadata(&dataset, reference_idx, &selected_old_indices)
            .await?
    } else {
        false
    };

    let bloomfilter_requires_rebuild = index_type == IndexType::BloomFilter
        && selected_old_indices
            .iter()
            .any(|segment| !segment.local_fragment_aliases.is_empty());

    // LabelList must rebuild if a nullable source predates list-null support
    // or the sources disagree on their row identifier domain.
    let label_list_requires_rebuild = index_type == IndexType::LabelList
        && !legacy_domain_mismatch
        && !effective_old_frags.is_empty()
        && !label_list::segments_support_merge(dataset.as_ref(), &selected_old_indices)?;

    // Two or more bloom filter segments merge by their zones unless only a
    // rebuild catches the index up (a pending compaction remap, since the
    // merge keeps the oldest source version, or a segment without null rows)
    // or the merge would refuse them (a tagged history, other parameters).
    let is_bloomfilter_mergeable = if index_type == IndexType::BloomFilter
        && !bloomfilter_requires_rebuild
        && selected_old_indices.len() >= 2
        && !is_remappable
        && tagged_coverage.is_none()
        && selected_old_indices
            .iter()
            .all(|segment| segment.fragment_bitmap.is_some())
        && !frag_reuse_index.as_ref().is_some_and(|frag_reuse_index| {
            fragment_reuse_affects_segments(frag_reuse_index, selected_old_indices.iter().copied())
        }) {
        let reference = selected_old_indices[0];
        crate::index::scalar::bloomfilter::segments_merge_by_zones(
            dataset.as_ref(),
            reference,
            &selected_old_indices,
        )
        .await
        .unwrap_or_else(|error| {
            log::warn!(
                "Rebuilding index '{}' instead of merging its bloom filter segments, \
                 whose metadata cannot be read: {error}",
                reference.name
            );
            false
        })
    } else {
        false
    };

    // Merge new data into the existing segment(s) without rebuilding from
    // scratch, when all hold:
    //   - `effective_old_frags`: the selected segments' coverage intersected
    //     with live fragments is non-empty, i.e. there is old data worth keeping.
    //   - `update_criteria` only requires the newly appended data. Indexes that
    //     need old data must rebuild over `frag_bitmap` so the scanned rows
    //     exactly match the segment coverage being committed.
    //   - An N:1 segment merge applies, or only one segment is selected
    //     and can be updated.
    // Otherwise (e.g. ≥2 selected segments of a type without an N:1 merge
    // primitive) the index is rebuilt from scratch over `frag_bitmap`.
    let can_merge_segments = !upgrade
        && !effective_old_frags.is_empty()
        && !update_criteria.requires_old_data
        && !json_requires_rebuild
        && !ngram_requires_rebuild
        && !legacy_domain_mismatch
        && !zonemap_requires_rebuild
        && !bloomfilter_requires_rebuild
        && !label_list_requires_rebuild
        && (has_segment_merge_primitive(index_type)
            || is_bloomfilter_mergeable
            || zonemap_merges_by_zones
            || json_merge_target.is_some()
            || selected_old_indices.len() == 1);

    // The committed bitmap names the fragments whose addresses the file
    // holds. A rebuild, and a merge whose pages were translated when their
    // segments were opened, hold live addresses in exactly these fragments.
    let mut frag_bitmap = rebuild_frags.clone();
    let (created_index, new_dataset_version) = if !can_merge_segments {
        (
            rebuild_scalar_segment(
                dataset.as_ref(),
                &training_reference,
                field_path,
                new_uuid,
                rebuild_frags.iter().collect(),
                options.progress.clone(),
            )
            .await?,
            dataset.manifest.version,
        )
    } else {
        // ZoneMap and BloomFilter updates carry their stored zones forward
        // keyed by the fragments they were built on, retired sources
        // included, so on a tagged history the bitmap stays that provenance
        // and keeps the transitions those zones need retained.
        if tagged_coverage.is_some()
            && matches!(index_type, IndexType::ZoneMap | IndexType::BloomFilter)
        {
            frag_bitmap = base_unindexed_bitmap.clone();
            for index in &selected_old_indices {
                if let Some(stored) = &index.fragment_bitmap {
                    frag_bitmap |= stored;
                }
            }
        }
        let new_store = LanceIndexStore::from_dataset_for_new(&dataset, &new_uuid)?;

        // Try a seed-based update before falling back to a full column scan.
        // Seeds are only available if every unindexed fragment had a seed buffer
        // written during its data file write, and the plugin validates that the
        // seeds are compatible with the current index configuration.
        let index_details =
            fetch_index_details(dataset.as_ref(), field_path, reference_idx).await?;
        let details = IndexDetails(index_details.clone());
        let plugin = details.get_plugin()?;
        // Only open data files looking for seeds when the plugin confirms this
        // index type and configuration can actually produce them, and never when
        // overlaid rows must be read: a seed predates any overlay.
        let maybe_created = if zonemap_merges_by_zones {
            Some(
                zonemap::open_and_merge_segments(
                    dataset.as_ref(),
                    &selected_old_indices,
                    reference_idx,
                    field_path,
                    unindexed,
                    &update_criteria.data_criteria,
                    plugin.might_use_seeds(&index_details),
                    &new_store,
                    options.progress.as_ref(),
                )
                .await?,
            )
        } else if index_type == IndexType::ZoneMap && stale_rows.is_empty() {
            // Zone maps go through the metadata-aware builder: zones are cut
            // at the configured physical boundaries, seeds (when the index
            // collects them) cover what they can, and the rest is scanned,
            // in one segment write. (`stale_rows` is empty for a zone map,
            // which does not remap; the guard keeps the generic rescan below
            // authoritative if that ever changes.)
            crate::index::scalar::zonemap::update_segment(
                dataset.as_ref(),
                &reference_index,
                reference_idx,
                field_path,
                unindexed,
                &update_criteria.data_criteria,
                plugin.might_use_seeds(&index_details),
                &new_store,
            )
            .await?
        } else if !plugin.might_use_seeds(&index_details) || !stale_rows.is_empty() {
            None
        } else {
            if let Some(seeds) =
                try_harvest_seeds(dataset.as_ref(), unindexed, reference_idx).await?
            {
                plugin
                    .update_from_seeds(seeds, reference_index.clone(), &index_details, &new_store)
                    .await?
            } else {
                None
            }
        };

        let mut created_index = if let Some(created) = maybe_created {
            created
        } else {
            let has_new_rows = !unindexed.is_empty() || !stale_rows.is_empty();
            let new_data_stream = load_unindexed_training_data(
                dataset.as_ref(),
                field_path,
                &update_criteria,
                scan_selection,
            )
            .await?;
            // These merges filter by physical address. Legacy row-ID segments
            // on stable-row-ID tables are rebuilt above. On other tables row
            // IDs equal addresses, so deletion vectors still identify the rows
            // to drop from partially deleted fragments.
            let merge_filters = if matches!(
                index_type,
                IndexType::BTree
                    | IndexType::Bitmap
                    | IndexType::Fm
                    | IndexType::LabelList
                    | IndexType::NGram
                    | IndexType::RTree
                    | IndexType::MinHashLsh
            ) || json_merge_target.is_some()
            {
                let (_, filters) =
                    build_per_segment_filters(dataset.as_ref(), &selected_old_indices, None, true)
                        .await?;
                Some(
                    filters
                        .into_iter()
                        .map(|filter| block_stale_rows(dataset.as_ref(), filter, &stale_rows))
                        .collect::<Vec<_>>(),
                )
            } else {
                None
            };

            match index_type {
                IndexType::Scalar if json_merge_target.is_some() => {
                    super::scalar::json::open_and_merge_segments(
                        dataset.as_ref(),
                        field_path,
                        &selected_old_indices,
                        has_new_rows.then_some(new_data_stream),
                        &new_store,
                        merge_filters.as_deref().unwrap_or_default(),
                        None,
                    )
                    .await?
                }
                IndexType::BloomFilter if is_bloomfilter_mergeable => {
                    let fragment_filters = crate::index::scalar::segment_merge::effective_coverage(
                        dataset.as_ref(),
                        &selected_old_indices,
                    )?;
                    crate::index::scalar::bloomfilter::open_and_merge_segments(
                        dataset.as_ref(),
                        field_path,
                        &selected_old_indices,
                        Some(new_data_stream),
                        &new_store,
                        &fragment_filters,
                        None,
                    )
                    .await?
                }
                IndexType::BTree => {
                    crate::index::scalar::btree::open_and_merge_segments(
                        dataset.as_ref(),
                        field_path,
                        &selected_old_indices,
                        new_data_stream,
                        &new_store,
                        merge_filters.as_deref().unwrap_or_default(),
                        None,
                    )
                    .await?
                }
                IndexType::Bitmap => {
                    crate::index::scalar::bitmap::open_and_merge_segments(
                        dataset.as_ref(),
                        field_path,
                        &selected_old_indices,
                        new_data_stream,
                        &new_store,
                        merge_filters.as_deref().unwrap_or_default(),
                        None,
                    )
                    .await?
                }
                IndexType::Fm => {
                    crate::index::scalar::fmindex::open_and_merge_segments(
                        dataset.as_ref(),
                        field_path,
                        &selected_old_indices,
                        Some(new_data_stream),
                        &new_store,
                        merge_filters.as_deref().unwrap_or_default(),
                        None,
                    )
                    .await?
                }
                IndexType::LabelList => {
                    label_list::open_and_merge_segments(
                        dataset.as_ref(),
                        field_path,
                        &selected_old_indices,
                        new_data_stream,
                        &new_store,
                        merge_filters.as_deref().unwrap_or_default(),
                    )
                    .await?
                }
                IndexType::NGram => {
                    crate::index::scalar::ngram::open_and_merge_segments(
                        dataset.as_ref(),
                        &selected_old_indices,
                        Some(new_data_stream),
                        &new_store,
                        merge_filters.as_deref().unwrap_or_default(),
                        None,
                    )
                    .await?
                }
                #[cfg(feature = "geo")]
                IndexType::RTree => {
                    crate::index::scalar::rtree::open_and_merge_segments(
                        dataset.as_ref(),
                        field_path,
                        &selected_old_indices,
                        Some(new_data_stream),
                        &new_store,
                        merge_filters.as_deref().unwrap_or_default(),
                        None,
                    )
                    .await?
                }
                IndexType::MinHashLsh => {
                    super::scalar::minhash_lsh::open_and_merge_segments(
                        dataset.as_ref(),
                        field_path,
                        &selected_old_indices,
                        Some(new_data_stream),
                        &new_store,
                        merge_filters.as_deref().unwrap_or_default(),
                        None,
                    )
                    .await?
                }
                _ => {
                    // Without an N:1 merge primitive (unlike BTree/Bitmap/NGram
                    // above), `can_merge_segments` only allows this arm with
                    // exactly one selected segment, which `update` updates in
                    // place. A BloomFilter, a JSON index over an address-domain
                    // target and a list-element index store row addresses, which
                    // a row-id filter would wrongly prune.
                    // That is harmless without stable row ids (the two domains
                    // coincide), and `legacy_domain_mismatch` above already
                    // forces a full rebuild instead of reaching here for a
                    // stale row-id-domain segment under stable row ids. So pass
                    // its own domain through, not a hardcoded one.
                    let old_data_filter = build_old_data_filter(
                        dataset.as_ref(),
                        &effective_old_frags,
                        &deleted_old_frags,
                        address_domain,
                    )
                    .await?;
                    let old_data_filter =
                        block_stale_rows(dataset.as_ref(), old_data_filter, &stale_rows);
                    reference_index
                        .update(new_data_stream, &new_store, old_data_filter)
                        .await?
                }
            }
        };
        if !dataset.manifest.uses_stable_row_ids()
            && reference_index.as_any().is::<json::JsonIndex>()
        {
            // Match freshly built JSON segments on tables where addresses and
            // row ids coincide, including targets that always store addresses.
            json::relabel_as_row_id_domain(&mut created_index)?;
        }
        let new_dataset_version = if is_remappable {
            dataset.manifest.version
        } else {
            selected_old_indices
                .iter()
                .map(|index| index.dataset_version)
                .min()
                .unwrap_or(dataset.manifest.version)
        };
        (
            super::scalar::BuiltScalarIndex::from_created(created_index, &new_store),
            new_dataset_version,
        )
    };

    Ok(Some((
        new_uuid,
        selected_old_indices.to_vec(),
        frag_bitmap,
        created_index,
        new_dataset_version,
        !can_merge_segments,
    )))
}

/// Index types whose segments persisted before their move to the row-address
/// domain store row ids, so a stable-row-id dataset must rebuild rather than
/// merge them with newly scanned (address-domain) data.
fn has_legacy_row_id_domain(index_type: IndexType) -> bool {
    // MinHash LSH and Inverted moved too, but neither has a single constant
    // `row_id_domain_version` to relabel a new segment with: MinHash LSH
    // never writes its row-id-domain layout at all, and Inverted's legacy
    // version depends on posting format and document granularity (see
    // `InvertedIndexPlugin::legacy_index_version`).
    matches!(index_type, IndexType::MinHashLsh | IndexType::Inverted)
        || super::scalar::row_id_domain_version(&index_type.to_string()).is_some()
}

async fn metadata_is_vector_index(dataset: &Dataset, index: &IndexMetadata) -> Result<bool> {
    // Declared type first: an index awaiting training declares itself a vector
    // index and has no file to find it by.
    if index.index_details.is_some() {
        return Ok(crate::index::segment::segment_has_vector_details(index));
    }

    if let Some(files) = &index.files {
        return Ok(files.iter().any(|file| file.path == INDEX_FILE_NAME));
    }

    let index_dir = dataset.indice_files_dir(index)?;
    let index_file = index_dir
        .clone()
        .join(index.uuid.to_string())
        .join(INDEX_FILE_NAME);
    let object_store = dataset.object_store_for_index(index).await?;
    object_store.exists(&index_file).await
}

/// Whether a rebuild of `params` should expect the definition alone, because
/// the column does not hold the vectors training needs.
pub async fn expects_definition_only(
    dataset: &Dataset,
    field_path: &str,
    params: &VectorIndexParams,
) -> Result<bool> {
    let minimum = super::vector::vector_training_minimum_rows(&params.stages);
    Ok(!super::vector::has_vectors_to_train(dataset, field_path, minimum).await?)
}

/// Retrain a whole segment over `fragment_bitmap` from index parameters alone.
async fn rebuild_vector_segment(
    dataset: &Dataset,
    name: &str,
    params: &VectorIndexParams,
    field_path: &str,
    fragment_bitmap: &RoaringBitmap,
    progress: Arc<dyn IndexBuildProgress>,
) -> Result<IndexMetadata> {
    let segment = IndexSegmentBuilder::new(dataset, &[field_path], IndexType::Vector, params)
        .name_hint(name.to_string())
        .fragments(fragment_bitmap.iter().collect())
        .progress(progress)
        .without_memory_observation()
        .execute()
        .await?;
    Ok(segment.into_metadata(name))
}

/// True when a segment carries only its definition: nothing to open, nothing
/// to append to, so training is what it is waiting for.
///
/// Happens when an index is created against an empty table, or one without
/// enough rows to justify training it.
pub fn is_definition_only_segment(metadata: &IndexMetadata) -> bool {
    let no_files_recorded = metadata.files.as_ref().is_none_or(|files| files.is_empty());
    let covers_nothing = metadata
        .fragment_bitmap
        .as_ref()
        .is_some_and(RoaringBitmap::is_empty);
    no_files_recorded && covers_nothing
}

/// Scan `fragments` for the rows a vector index segment is about to absorb.
///
/// `row_addr_domain` is the domain the segments being extended store: a
/// segment built before the row-address migration keeps taking row ids, so
/// appending to it must not start handing it addresses. On a dataset without
/// stable row ids the two columns hold the same numbers either way.
async fn scan_vector_fragments(
    dataset: &Dataset,
    field_path: &str,
    column_nullable: bool,
    fragments: &[Fragment],
    row_addr_domain: bool,
) -> Result<impl lance_io::stream::RecordBatchStream + Unpin + 'static> {
    let mut scanner = dataset.scan();
    scanner.with_fragments(fragments.to_vec());
    if row_addr_domain {
        scanner.with_row_address();
    } else {
        scanner.with_row_id();
    }
    scanner.project(&[field_path])?;
    if column_nullable {
        let column_expr = lance_datafusion::logical_expr::field_path_to_expr(field_path)?;
        scanner.filter_expr(column_expr.is_not_null());
    }
    if let Some(batch_bytes) = super::vector::builder::constrained_vector_batch_bytes() {
        super::vector::builder::configure_constrained_vector_scan(
            &mut scanner,
            dataset,
            field_path,
            batch_bytes,
        )?;
    }
    Ok(rename_identity_column_to_row_id(
        scanner.try_into_stream().await?,
    ))
}

/// Train a column whose index is still only a definition, from the parameters
/// that definition carries.
///
/// The result supersedes every segment the index had: they hold no data, and
/// what this writes covers the whole column.
async fn train_from_definition<'a>(
    dataset: &Arc<Dataset>,
    old_indices: &[&'a IndexMetadata],
    field_path: &str,
    options: &OptimizeOptions,
) -> Result<Option<IndexMergeResults<'a>>> {
    let params = old_indices
        .last()
        .and_then(|metadata| metadata.index_details.as_deref())
        .and_then(details::vector_params_from_details)
        .ok_or_else(|| {
            Error::index(format!(
                "Optimize vector index: index '{}' awaits training but carries no parameters",
                old_indices[0].name
            ))
        })?;
    // Still too few vectors: the definition stands as it is.
    if expects_definition_only(dataset.as_ref(), field_path, &params).await? {
        return Ok(None);
    }
    let fragment_bitmap = dataset.table_state.fragment_bitmap.as_ref().clone();
    let segment = rebuild_vector_segment(
        dataset.as_ref(),
        &old_indices[0].name,
        &params,
        field_path,
        &fragment_bitmap,
        options.progress.clone(),
    )
    .await?;
    fresh_vector_segment_result(segment, &fragment_bitmap, old_indices.to_vec(), false).map(Some)
}

fn fresh_vector_segment_result<'a>(
    segment: IndexMetadata,
    expected_fragment_bitmap: &RoaringBitmap,
    removed_indices: Vec<&'a IndexMetadata>,
    definition_expected: bool,
) -> Result<IndexMergeResults<'a>> {
    // Stamped when the segment was built.
    let copied_minor_version = Some(segment.minor_version);
    let fragment_bitmap = segment.fragment_bitmap.ok_or_else(|| {
        Error::index(
            "Optimize vector index: newly built segment has no fragment bitmap".to_string(),
        )
    })?;
    // A column with too few vectors to train the quantizer yields the
    // definition alone: its rows return to unindexed, which is the state a
    // table below the threshold belongs in. Accepted only when the caller
    // established that beforehand and the segment wrote no files to match, so
    // coverage lost for any other reason still fails below.
    let wrote_no_files = segment.files.as_ref().is_some_and(|files| files.is_empty());
    if definition_expected && wrote_no_files && fragment_bitmap.is_empty() {
        return Ok(IndexMergeResults {
            new_uuid: segment.uuid,
            removed_indices,
            new_fragment_bitmap: fragment_bitmap,
            new_dataset_version: segment.dataset_version,
            new_index_version: segment.index_version,
            new_index_details: segment
                .index_details
                .map(|details| details.as_ref().clone())
                .ok_or_else(|| {
                    Error::index(
                        "Optimize vector index: rebuilt definition has no index details"
                            .to_string(),
                    )
                })?,
            files: Vec::new(),
            copied_minor_version,
        });
    }
    if fragment_bitmap != *expected_fragment_bitmap {
        return Err(Error::index(format!(
            "Optimize vector index: newly built segment covers fragments {:?}, expected {:?}",
            fragment_bitmap, expected_fragment_bitmap
        )));
    }
    let index_details = segment.index_details.ok_or_else(|| {
        Error::index("Optimize vector index: newly built segment has no index details".to_string())
    })?;
    let files = segment.files.ok_or_else(|| {
        Error::index("Optimize vector index: newly built segment has no file metadata".to_string())
    })?;

    Ok(IndexMergeResults {
        new_uuid: segment.uuid,
        removed_indices,
        new_fragment_bitmap: fragment_bitmap,
        new_dataset_version: segment.dataset_version,
        new_index_version: segment.index_version,
        new_index_details: index_details.as_ref().clone(),
        files,
        copied_minor_version,
    })
}

/// The column path an index is maintained under: the keyed field's path, or
/// for a full-text index the canonical path its document granularity resolves
/// to (returned alongside, for the inverted merge).
pub async fn index_field_path(
    dataset: &Dataset,
    metadata: &IndexMetadata,
) -> Result<(
    String,
    Option<crate::index::scalar::inverted::ResolvedFtsField>,
)> {
    let field_id = *metadata.fields.first().ok_or_else(|| {
        Error::index(format!(
            "Append index: segment {} is missing field ids",
            metadata.uuid
        ))
    })?;
    let raw_field_path = dataset.schema().field_path(field_id)?;
    let details = super::scalar::fetch_index_details(dataset, &raw_field_path, metadata).await?;
    let resolved_fts = if is_inverted_details_type(&details.type_url) {
        let details = lance_index::pbold::InvertedIndexDetails::decode(details.value.as_slice())
            .map_err(|error| {
                Error::io(format!(
                    "failed to decode InvertedIndexDetails payload: {error}"
                ))
            })?;
        let granularity = lance_index::scalar::inverted::DocumentGranularity::try_from(
            details.document_granularity,
        )?;
        Some(crate::index::scalar::inverted::resolve_fts_field_by_id(
            dataset.schema(),
            field_id,
            granularity,
        )?)
    } else {
        None
    };
    let field_path = resolved_fts
        .as_ref()
        .map(|resolved| resolved.canonical_path.clone())
        .unwrap_or(raw_field_path);
    Ok((field_path, resolved_fts))
}

/// Validate per-segment maintenance metadata preconditions (no provisional
/// fragment aliases and valid FRI maintenance remapping plan) without opening
/// any physical vector index files.
async fn validate_maintenance_segment_metadata(
    dataset: &Dataset,
    segment: &IndexMetadata,
) -> Result<()> {
    if !segment.local_fragment_aliases.is_empty() {
        return Err(Error::not_supported(format!(
            "Vector segment {} stores provisional fragment ids",
            segment.uuid
        )));
    }
    open_row_id_remapping_with_plan(
        dataset,
        segment,
        None,
        OpenPurpose::Maintenance,
        &NoOpMetricsCollector,
    )
    .await?;
    Ok(())
}

fn record_legacy_readability(
    check_readability: bool,
    first_err: &mut Option<Error>,
    index: &dyn lance_index::vector::VectorIndex,
) {
    if check_readability
        && first_err.is_none()
        && let Err(err) = check_legacy_segment_readable(index)
    {
        *first_err = Some(err);
    }
}

enum VectorWritePlan {
    NoOp,
    Append {
        reference_metadata: Box<IndexMetadata>,
        reference_index: Option<Arc<dyn lance_index::vector::VectorIndex>>,
    },
    SingleSegmentRebalance {
        selected_segment_id: Uuid,
    },
    Merge {
        merge_start: usize,
        opened_suffix: Vec<(IndexMetadata, Arc<dyn lance_index::vector::VectorIndex>)>,
    },
}

/// Build one new vector segment over `fragments`, encoded against the model
/// (IVF centroids and quantizer) of `reference`, without touching any existing
/// segment. The reference is opened by the caller, so it need not be in the
/// manifest.
pub async fn append_vector_segment<'a>(
    dataset: &Dataset,
    field_path: &str,
    column_nullable: bool,
    reference_metadata: &IndexMetadata,
    reference_index: &Arc<dyn lance_index::vector::VectorIndex>,
    fragments: &[Fragment],
    options: &OptimizeOptions,
) -> Result<IndexMergeResults<'a>> {
    let reference_logical_index = LogicalVectorIndex::try_new(
        reference_metadata.name.clone(),
        field_path.to_string(),
        vec![(reference_metadata.clone(), reference_index.clone())],
    )?;
    let reference_ivf_view = reference_logical_index.as_ivf()?;
    let new_data_stream = scan_vector_fragments(
        dataset,
        field_path,
        column_nullable,
        fragments,
        reference_metadata.results_are_row_addrs(),
    )
    .await?;
    let mut append_options = options.clone();
    append_options.num_indices_to_merge = Some(0);
    append_options.enable_partition_rebalancing = false;
    append_options.retrain = false;
    let (new_uuid, indices_merged, files) = optimize_vector_indices(
        dataset.clone(),
        Some(new_data_stream),
        field_path,
        &reference_ivf_view,
        &append_options,
    )
    .boxed()
    .await?;
    if indices_merged != 0 {
        return Err(Error::index(format!(
            "Optimize vector index append unexpectedly merged {indices_merged} existing segments"
        )));
    }
    Ok(IndexMergeResults {
        new_uuid,
        removed_indices: Vec::new(),
        new_fragment_bitmap: fragments.iter().map(|frag| frag.id as u32).collect(),
        new_dataset_version: dataset.manifest.version,
        // The new segment joins `reference_metadata`'s index and stores what
        // that index stores, so it is labelled the same. Taking the index
        // type's current version instead would announce the row-address
        // domain for a segment appended to a row-id-domain index.
        new_index_version: reference_metadata.index_version,
        new_index_details: reference_metadata
            .index_details
            .as_deref()
            .cloned()
            .unwrap_or_else(vector_index_details_default),
        files,
        copied_minor_version: None,
    })
}

/// Split vector segments into the live ones and the dormant ones.
///
/// Segments with stored rows (raw coverage) but no live coverage (e.g. a
/// definition retained through a full rewrite) are dormant. With stable row
/// ids their stored postings still share ids with live rows, so merging them
/// would resurrect stale vectors; they may only be replaced. A born-empty
/// segment (deferred build) has no stored rows and stays mergeable.
///
/// Under a tagged history an empty bitmap does not mean empty pages: an
/// in-place rewrite withdraws a segment's whole coverage and leaves its files.
/// Such a segment is dormant too, rebuilt from the live fragments; only a
/// definition without files (the deferred build) stays mergeable there.
/// Elsewhere an index initialized on an empty table has files and no rows and
/// keeps merging as before.
///
/// On a tagged table a segment's stored bitmap is provenance: its rows
/// translate to the coverage the tagged reader derives for it, so THAT is its
/// live coverage. A segment the reader excludes (derived coverage empty) is
/// the dormant one.
///
/// `tagged_coverage` is [`tagged_segment_coverage`] of `segments`.
pub fn partition_dormant_vector_segments<'a>(
    dataset: &Dataset,
    segments: &[&'a IndexMetadata],
    tagged_coverage: Option<&HashMap<Uuid, RoaringBitmap>>,
) -> (Vec<&'a IndexMetadata>, Vec<&'a IndexMetadata>) {
    segments.iter().copied().partition(|idx| {
        let has_stored_rows = match tagged_coverage {
            Some(_) => !is_definition_only_segment(idx),
            None => idx
                .fragment_bitmap
                .as_ref()
                .is_some_and(|bitmap| !bitmap.is_empty()),
        };
        let has_live_coverage = match tagged_coverage {
            Some(coverage) => coverage
                .get(&idx.uuid)
                .is_some_and(|bitmap| !bitmap.is_empty()),
            None => idx
                .effective_fragment_bitmap(&dataset.table_state.fragment_bitmap)
                .is_none_or(|bitmap| !bitmap.is_empty()),
        };
        !has_stored_rows || has_live_coverage
    })
}

/// Merge a list of provided unindexed data, with a specific number of previous indices
/// into a new index, to improve the query performance.
pub fn merge_indices_with_unindexed_frags<'call, 'index: 'call>(
    dataset: Arc<Dataset>,
    old_indices: &'call [&'index IndexMetadata],
    unindexed: &'call [Fragment],
    options: &'call OptimizeOptions,
) -> futures::future::BoxFuture<'call, Result<Option<IndexMergeResults<'index>>>> {
    // The caller can drive this on a JVM thread. Keep the combined scalar and
    // vector merge state out of the enclosing optimize task's poll frame.
    merge_indices_impl(dataset, old_indices, unindexed, options).boxed()
}

async fn merge_indices_impl<'a>(
    dataset: Arc<Dataset>,
    old_indices: &[&'a IndexMetadata],
    unindexed: &[Fragment],
    options: &OptimizeOptions,
) -> Result<Option<IndexMergeResults<'a>>> {
    if old_indices.is_empty() {
        return Err(Error::index(
            "Append index: no previous index found".to_string(),
        ));
    };

    let column = dataset
        .schema()
        .field_by_id(old_indices[0].fields[0])
        .ok_or(Error::index(format!(
            "Append index: column {} does not exist",
            old_indices[0].fields[0]
        )))?;

    let (field_path, resolved_fts) = index_field_path(dataset.as_ref(), old_indices[0]).await?;
    let first_is_vector_index = metadata_is_vector_index(dataset.as_ref(), old_indices[0]).await?;
    for idx in old_indices.iter().skip(1) {
        let is_vector_index = metadata_is_vector_index(dataset.as_ref(), idx).await?;
        if is_vector_index != first_is_vector_index {
            return Err(Error::index(format!(
                "Append index: invalid mixed index deltas: {:?}",
                old_indices
            )));
        }
    }

    let upgrade = options.max_rows_to_upgrade.is_some();
    let plain_fts_coverage = if !first_is_vector_index && !upgrade && resolved_fts.is_some() {
        plain_fts_merge_source_coverage(&dataset, old_indices).await?
    } else {
        None
    };
    let (verified_fts_coverage, unindexed_rows, base_unindexed_bitmap) =
        if let Some(verified) = plain_fts_coverage {
            // Use the execution snapshot's proof for both paths. A distributed
            // worker may have access to less history than the planner did.
            let fragments = verified.missing_fragments(&dataset);
            (
                Some(verified.copyable),
                Cow::Owned(fragments),
                verified.missing,
            )
        } else {
            (
                None,
                Cow::Borrowed(unindexed),
                unindexed
                    .iter()
                    .map(|fragment| fragment.id as u32)
                    .collect(),
            )
        };
    let unindexed = unindexed_rows.as_ref();
    // Even append must replace an old segment that still claims a fragment
    // being rebuilt. Otherwise the two claims overlap in the commit.
    let mut fts_segments_to_replace: HashSet<_> = if verified_fts_coverage.is_some() {
        old_indices
            .iter()
            .filter(|index| {
                index
                    .fragment_bitmap
                    .as_ref()
                    .is_some_and(|bitmap| !bitmap.is_disjoint(&base_unindexed_bitmap))
            })
            .map(|index| index.uuid)
            .collect()
    } else {
        HashSet::new()
    };

    let mut built_from_rows = false;
    let (new_uuid, removed_indices, new_fragment_bitmap, created_index, new_dataset_version) =
        if first_is_vector_index {
            let tagged_coverage =
                tagged_segment_coverage(dataset.as_ref(), old_indices, None).await?;
            let (live_segments, dormant_segments) = partition_dormant_vector_segments(
                dataset.as_ref(),
                old_indices,
                tagged_coverage.as_ref(),
            );
            if !dormant_segments.is_empty() && !live_segments.is_empty() && !options.retrain {
                // Preserve provisional-alias and FRI maintenance validation
                // (`Unsupported`/`Unverifiable`/`Corrupt`) on dormant segments
                // being superseded, without opening their physical index files.
                for dormant in &dormant_segments {
                    validate_maintenance_segment_metadata(dataset.as_ref(), dormant).await?;
                }
                // Optimize the live segments as usual; the dormant segments
                // are superseded by whatever that produces.
                let mut merged = merge_indices_with_unindexed_frags(
                    dataset.clone(),
                    &live_segments,
                    unindexed,
                    options,
                )
                .await?;
                if let Some(results) = merged.as_mut() {
                    results.removed_indices.extend(dormant_segments);
                }
                return Ok(merged);
            }
            let rebuild_dormant = live_segments.is_empty() && !dormant_segments.is_empty();
            // A deferred build leaves a segment with no file to open, so the
            // column is trained from its definition rather than appended to.
            // Opening the index by name opens every segment, so any one of
            // them settles it.
            let awaits_training = old_indices
                .iter()
                .any(|idx| is_definition_only_segment(idx));

            // Rebuilding and first training both read the whole column, so
            // neither has anything to do until a fragment sits outside the
            // index.
            if unindexed.is_empty() && (rebuild_dormant || awaits_training) {
                return Ok(None);
            }

            if awaits_training {
                return train_from_definition(&dataset, old_indices, &field_path, options).await;
            }

            // Metadata-only maintenance visibility resolution: validates all
            // registered segments of the logical index (column ownership,
            // derived vs stored FRI coverage, identity domain) without opening
            // any unselected sibling segments.
            let logical_index_name = old_indices[0].name.clone();
            let selected_metadatas = {
                let mut registered_by_uuid = dataset
                    .load_logical_vector_segment_metadatas_for_maintenance(
                        &field_path,
                        &logical_index_name,
                    )
                    .await?
                    .into_iter()
                    .map(|metadata| (metadata.uuid, metadata))
                    .collect::<HashMap<_, _>>();
                let mut selected = Vec::with_capacity(old_indices.len());
                for metadata in old_indices {
                    let selected_metadata =
                        registered_by_uuid.remove(&metadata.uuid).ok_or_else(|| {
                            Error::index(format!(
                                "Append index: logical vector index '{}' does not contain requested segment {}",
                                logical_index_name, metadata.uuid
                            ))
                        })?;
                    selected.push(selected_metadata);
                }
                selected
            };

            if options.retrain || rebuild_dormant || options.max_rows_to_upgrade.is_some() {
                // Validate maintenance preconditions across every selected
                // segment before replacing them from source rows (metadata-only;
                // superseded physical payloads and auxiliary files are skipped
                // on the reference fast path because raw rows replace them).
                for metadata in &selected_metadatas {
                    validate_maintenance_segment_metadata(dataset.as_ref(), metadata).await?;
                }
                let reference_metadata = selected_metadatas.last().ok_or_else(|| {
                    Error::index(format!(
                        "Optimize vector index: logical index '{}' has no physical segments",
                        logical_index_name
                    ))
                })?;
                let params = {
                    let fast_path_params = if let Some(details_params) = reference_metadata
                        .index_details
                        .as_deref()
                        .and_then(details::vector_params_from_details)
                    {
                        match inspect_vector_segment_query_summary(
                            dataset.as_ref(),
                            &field_path,
                            reference_metadata,
                            false,
                        )
                        .await?
                        {
                            Some(summary)
                                if details_params.metric_type == summary.metric
                                    && details_params.index_type() == summary.index_type() =>
                            {
                                Some(details_params)
                            }
                            _ => None,
                        }
                    } else {
                        None
                    };
                    match fast_path_params {
                        Some(params) => params,
                        None => {
                            let reference_index = dataset
                                .index_cache
                                .without_admission(
                                    dataset.open_vector_index_from_metadata_with_purpose(
                                        &field_path,
                                        reference_metadata,
                                        &NoOpMetricsCollector,
                                        OpenPurpose::Maintenance,
                                    ),
                                )
                                .await?;
                            let params = fresh_vector_segment_params(
                                reference_metadata,
                                reference_index.as_ref(),
                            )?;
                            drop(reference_index);
                            params
                        }
                    }
                };
                // An upgrade rebuilds these segments over the fragments they
                // cover; the others read the whole column.
                let fragment_bitmap = if options.retrain || rebuild_dormant {
                    dataset.table_state.fragment_bitmap.as_ref().clone()
                } else {
                    old_indices
                        .iter()
                        .filter_map(|segment| match &tagged_coverage {
                            Some(coverage) => coverage.get(&segment.uuid).cloned(),
                            None => segment
                                .effective_fragment_bitmap(&dataset.table_state.fragment_bitmap),
                        })
                        .fold(base_unindexed_bitmap.clone(), |covered, coverage| {
                            covered | coverage
                        })
                };
                let segment = rebuild_vector_segment(
                    dataset.as_ref(),
                    &logical_index_name,
                    &params,
                    &field_path,
                    &fragment_bitmap,
                    options.progress.clone(),
                )
                .await?;
                // Only a result that looks degraded is worth confirming; a
                // rebuild that covered rows needs no count to justify it.
                let definition_expected = is_definition_only_segment(&segment)
                    && expects_definition_only(dataset.as_ref(), &field_path, &params).await?;
                return fresh_vector_segment_result(
                    segment,
                    &fragment_bitmap,
                    old_indices.to_vec(),
                    definition_expected,
                )
                .map(Some);
            }

            let num_selected = selected_metadatas.len();
            let results_are_row_addrs = selected_metadatas[0].results_are_row_addrs();
            let explicit_append = options.num_indices_to_merge == Some(0);
            let check_legacy_readability = !unindexed.is_empty();
            // Bound concurrent header-only metadata/footer inspection to match
            // object-store parallelism without accumulating heavy segment
            // handles (legacy fallbacks still open serially one at a time).
            let io_concurrency = dataset
                .table_state
                .object_store
                .io_parallelism()
                .clamp(1, 32);
            const COMPAT_OP: &str = "optimizing logical vector index";

            // Scoped planning block guarantees every compact model snapshot
            // (centroids/quantizers) and non-write segment handle is dropped
            // before any write `.await` begins.
            let write_plan = if explicit_append && !options.enable_partition_rebalancing {
                let mut first_summary: Option<VectorQuerySummary> = None;
                let mut first_legacy_unreadable: Option<Error> = None;
                let prefix_len = if unindexed.is_empty() {
                    num_selected
                } else {
                    num_selected.saturating_sub(1)
                };

                {
                    let mut prefix_stream = stream::iter((0..prefix_len).map(|idx| {
                        let ds = dataset.clone();
                        let fp = field_path.clone();
                        let metadata = selected_metadatas[idx].clone();
                        async move {
                            validate_maintenance_segment_metadata(ds.as_ref(), &metadata).await?;
                            let summary = inspect_vector_segment_query_summary(
                                ds.as_ref(),
                                &fp,
                                &metadata,
                                true,
                            )
                            .await?;
                            Ok::<_, Error>((idx, metadata, summary))
                        }
                    }))
                    .buffered(io_concurrency);

                    while let Some(item) = prefix_stream.next().await {
                        let (idx, metadata, summary) = item?;
                        if let Some(summary) = summary {
                            if let Some(first) = &first_summary {
                                validate_vector_query_summary_against_first(
                                    first, idx, &summary, COMPAT_OP,
                                )?;
                            } else {
                                first_summary = Some(summary);
                            }
                        } else {
                            let index = dataset
                                .index_cache
                                .without_admission(
                                    dataset.open_vector_index_from_metadata_with_purpose(
                                        &field_path,
                                        &metadata,
                                        &NoOpMetricsCollector,
                                        OpenPurpose::Maintenance,
                                    ),
                                )
                                .await?;
                            let summary = VectorQuerySummary::of_index(index.as_ref());
                            if let Some(first) = &first_summary {
                                validate_vector_query_summary_against_first(
                                    first, idx, &summary, COMPAT_OP,
                                )?;
                            } else {
                                first_summary = Some(summary);
                            }
                            record_legacy_readability(
                                check_legacy_readability,
                                &mut first_legacy_unreadable,
                                index.as_ref(),
                            );
                            drop(index);
                        }
                    }
                }

                let reference_handle = if !unindexed.is_empty() {
                    let idx = num_selected - 1;
                    let metadata = &selected_metadatas[idx];
                    let index = dataset
                        .open_vector_index_from_metadata_with_purpose(
                            &field_path,
                            metadata,
                            &NoOpMetricsCollector,
                            OpenPurpose::Maintenance,
                        )
                        .await?;
                    let summary = VectorQuerySummary::of_index(index.as_ref());
                    if let Some(first) = &first_summary {
                        validate_vector_query_summary_against_first(
                            first, idx, &summary, COMPAT_OP,
                        )?;
                    }
                    record_legacy_readability(
                        check_legacy_readability,
                        &mut first_legacy_unreadable,
                        index.as_ref(),
                    );
                    Some(index)
                } else {
                    None
                };

                if let Some(err) = first_legacy_unreadable {
                    return Err(err);
                }
                if unindexed.is_empty() {
                    VectorWritePlan::NoOp
                } else {
                    let reference_metadata =
                        selected_metadatas.last().cloned().ok_or_else(|| {
                            Error::index(format!(
                                "Optimize vector index: logical index '{}' has no physical segments",
                                logical_index_name
                            ))
                        })?;
                    let reference_index = reference_handle.ok_or_else(|| {
                        Error::index(format!(
                            "Optimize vector index: logical index '{}' has no physical segments",
                            logical_index_name
                        ))
                    })?;
                    VectorWritePlan::Append {
                        reference_metadata: Box::new(reference_metadata),
                        reference_index: Some(reference_index),
                    }
                }
            } else if let Some(num_to_merge) = options.num_indices_to_merge
                && num_to_merge > 0
            {
                let num_segments_to_merge = num_to_merge.min(num_selected);
                let merge_start = num_selected.saturating_sub(num_segments_to_merge);
                let mut first_summary: Option<VectorQuerySummary> = None;
                let mut first_legacy_unreadable: Option<Error> = None;
                let mut opened_suffix = Vec::with_capacity(num_segments_to_merge);

                {
                    let mut prefix_stream = stream::iter((0..merge_start).map(|idx| {
                        let ds = dataset.clone();
                        let fp = field_path.clone();
                        let metadata = selected_metadatas[idx].clone();
                        async move {
                            validate_maintenance_segment_metadata(ds.as_ref(), &metadata).await?;
                            let summary = inspect_vector_segment_query_summary(
                                ds.as_ref(),
                                &fp,
                                &metadata,
                                true,
                            )
                            .await?;
                            Ok::<_, Error>((idx, metadata, summary))
                        }
                    }))
                    .buffered(io_concurrency);

                    while let Some(item) = prefix_stream.next().await {
                        let (idx, metadata, summary) = item?;
                        if let Some(summary) = summary {
                            if let Some(first) = &first_summary {
                                validate_vector_query_summary_against_first(
                                    first, idx, &summary, COMPAT_OP,
                                )?;
                            } else {
                                first_summary = Some(summary);
                            }
                        } else {
                            let index = dataset
                                .index_cache
                                .without_admission(
                                    dataset.open_vector_index_from_metadata_with_purpose(
                                        &field_path,
                                        &metadata,
                                        &NoOpMetricsCollector,
                                        OpenPurpose::Maintenance,
                                    ),
                                )
                                .await?;
                            let summary = VectorQuerySummary::of_index(index.as_ref());
                            if let Some(first) = &first_summary {
                                validate_vector_query_summary_against_first(
                                    first, idx, &summary, COMPAT_OP,
                                )?;
                            } else {
                                first_summary = Some(summary);
                            }
                            record_legacy_readability(
                                check_legacy_readability,
                                &mut first_legacy_unreadable,
                                index.as_ref(),
                            );
                            drop(index);
                        }
                    }
                }

                {
                    let mut suffix_stream = stream::iter((merge_start..num_selected).map(|idx| {
                        let ds = dataset.clone();
                        let fp = field_path.clone();
                        let metadata = selected_metadatas[idx].clone();
                        async move {
                            let index = ds
                                .open_vector_index_from_metadata_with_purpose(
                                    &fp,
                                    &metadata,
                                    &NoOpMetricsCollector,
                                    OpenPurpose::Maintenance,
                                )
                                .await?;
                            Ok::<_, Error>((idx, metadata, index))
                        }
                    }))
                    .buffered(io_concurrency);

                    while let Some(item) = suffix_stream.next().await {
                        let (idx, metadata, index) = item?;
                        let summary = VectorQuerySummary::of_index(index.as_ref());
                        if let Some(first) = &first_summary {
                            validate_vector_query_summary_against_first(
                                first, idx, &summary, COMPAT_OP,
                            )?;
                        } else {
                            first_summary = Some(summary);
                        }
                        record_legacy_readability(
                            check_legacy_readability,
                            &mut first_legacy_unreadable,
                            index.as_ref(),
                        );
                        opened_suffix.push((metadata, index));
                    }
                }

                if let Some(err) = first_legacy_unreadable {
                    return Err(err);
                }
                VectorWritePlan::Merge {
                    merge_start,
                    opened_suffix,
                }
            } else if explicit_append && options.enable_partition_rebalancing {
                let mut first_summary: Option<VectorQuerySummary> = None;
                let mut prev_model: Option<VectorSegmentModelRef> = None;
                let mut current_run_len = 0usize;
                let mut first_legacy_unreadable: Option<Error> = None;

                {
                    let model_budget = Arc::new(PlanningModelByteBudget::default());
                    let mut plan_stream = stream::iter((0..num_selected).map(|idx| {
                        let ds = dataset.clone();
                        let fp = field_path.clone();
                        let metadata = selected_metadatas[idx].clone();
                        let budget = model_budget.clone();
                        async move {
                            validate_maintenance_segment_metadata(ds.as_ref(), &metadata).await?;
                            let info = inspect_vector_segment_planning_model(
                                ds.as_ref(),
                                &fp,
                                &metadata,
                                &budget,
                            )
                            .await?;
                            Ok::<_, Error>((idx, metadata, info))
                        }
                    }))
                    .buffered(io_concurrency);

                    while let Some(item) = plan_stream.next().await {
                        let (idx, metadata, info) = item?;
                        let model = if let Some(info) = info {
                            info.model
                        } else {
                            let index = dataset
                                .index_cache
                                .without_admission(
                                    dataset.open_vector_index_from_metadata_with_purpose(
                                        &field_path,
                                        &metadata,
                                        &NoOpMetricsCollector,
                                        OpenPurpose::Maintenance,
                                    ),
                                )
                                .await?;
                            record_legacy_readability(
                                check_legacy_readability,
                                &mut first_legacy_unreadable,
                                index.as_ref(),
                            );
                            let model = VectorSegmentModelRef::of_index(&metadata, index.as_ref());
                            drop(index);
                            model
                        };
                        if let Some(first) = &first_summary {
                            validate_vector_query_summary_against_first(
                                first,
                                idx,
                                &model.query,
                                COMPAT_OP,
                            )?;
                        } else {
                            first_summary = Some(model.query);
                        }
                        if model.is_legacy {
                            current_run_len = 0;
                            prev_model = Some(model);
                        } else if let Some(prev) = &prev_model
                            && !prev.is_legacy
                            && vector_models_share_merge_model(prev, &model)
                        {
                            current_run_len += 1;
                        } else {
                            current_run_len = 1;
                            prev_model = Some(model);
                        }
                    }
                }
                if let Some(err) = first_legacy_unreadable {
                    return Err(err);
                }
                if unindexed.is_empty() {
                    VectorWritePlan::NoOp
                } else if current_run_len == 0 {
                    let reference_metadata =
                        selected_metadatas.last().cloned().ok_or_else(|| {
                            Error::index(format!(
                                "Optimize vector index: logical index '{}' has no physical segments",
                                logical_index_name
                            ))
                        })?;
                    VectorWritePlan::Append {
                        reference_metadata: Box::new(reference_metadata),
                        reference_index: None,
                    }
                } else {
                    let num_segments_to_merge = current_run_len.min(num_selected);
                    let merge_start = num_selected.saturating_sub(num_segments_to_merge);
                    VectorWritePlan::Merge {
                        merge_start,
                        opened_suffix: Vec::new(),
                    }
                }
            } else {
                // Default optimize (`options.num_indices_to_merge.is_none()`):
                // inspect headers concurrently in deterministic segment order
                // with exact physical model comparison and streaming
                // steady-state rebalance accumulation, using header+IVF+quantizer
                // inspection on modern v2 segments to avoid loading resident
                // columns or double-opening merge sources under zero/bounded caches.
                let mut first_model: Option<VectorSegmentModelRef> = None;
                let mut compatibility = VectorSegmentCompatibility::SharedModel;
                let mut has_legacy_segment = false;
                let mut first_legacy_unreadable: Option<Error> = None;
                let mut rebalance_acc = unindexed
                    .is_empty()
                    .then(SteadyStateRebalanceAccumulator::new);

                {
                    let model_budget = Arc::new(PlanningModelByteBudget::default());
                    let mut plan_stream = stream::iter((0..num_selected).map(|idx| {
                        let ds = dataset.clone();
                        let fp = field_path.clone();
                        let metadata = selected_metadatas[idx].clone();
                        let budget = model_budget.clone();
                        async move {
                            validate_maintenance_segment_metadata(ds.as_ref(), &metadata).await?;
                            let info = inspect_vector_segment_planning_model(
                                ds.as_ref(),
                                &fp,
                                &metadata,
                                &budget,
                            )
                            .await?;
                            Ok::<_, Error>((idx, metadata, info))
                        }
                    }))
                    .buffered(io_concurrency);

                    while let Some(item) = plan_stream.next().await {
                        let (idx, metadata, info) = item?;
                        let model = if let Some(info) = info {
                            if let Some(acc) = rebalance_acc.as_mut() {
                                acc.observe_parts(
                                    &metadata,
                                    info.model.query.index_type(),
                                    info.num_partitions,
                                    &info.partition_lengths,
                                );
                            }
                            info.model
                        } else {
                            let index = dataset
                                .index_cache
                                .without_admission(
                                    dataset.open_vector_index_from_metadata_with_purpose(
                                        &field_path,
                                        &metadata,
                                        &NoOpMetricsCollector,
                                        OpenPurpose::Maintenance,
                                    ),
                                )
                                .await?;
                            record_legacy_readability(
                                check_legacy_readability,
                                &mut first_legacy_unreadable,
                                index.as_ref(),
                            );
                            has_legacy_segment |= index.as_any().is::<IVFIndex>();
                            if let Some(acc) = rebalance_acc.as_mut() {
                                acc.observe(&metadata, index.as_ref())?;
                            }
                            let model = VectorSegmentModelRef::of_index(&metadata, index.as_ref());
                            drop(index);
                            model
                        };
                        if let Some(first) = &first_model {
                            validate_vector_query_summary_against_first(
                                &first.query,
                                idx,
                                &model.query,
                                COMPAT_OP,
                            )?;
                            if compatibility == VectorSegmentCompatibility::SharedModel
                                && !vector_models_match(first, &model)
                            {
                                compatibility =
                                    VectorSegmentCompatibility::QueryCompatibleModelsDiffer;
                            }
                        } else {
                            first_model = Some(model);
                        }
                    }
                }
                if let Some(err) = first_legacy_unreadable {
                    return Err(err);
                }
                let default_append_for_heterogeneous_models =
                    compatibility == VectorSegmentCompatibility::QueryCompatibleModelsDiffer;
                // A legacy merge cannot drop the postings of rows an update moved
                // under their stable row ids (see `optimize_vector_indices`).
                let default_append_for_legacy_stable_row_ids =
                    dataset.manifest.uses_stable_row_ids() && has_legacy_segment;

                if !unindexed.is_empty()
                    && (default_append_for_heterogeneous_models
                        || default_append_for_legacy_stable_row_ids)
                {
                    let reference_metadata =
                        selected_metadatas.last().cloned().ok_or_else(|| {
                            Error::index(format!(
                                "Optimize vector index: logical index '{}' has no physical segments",
                                logical_index_name
                            ))
                        })?;
                    VectorWritePlan::Append {
                        reference_metadata: Box::new(reference_metadata),
                        reference_index: None,
                    }
                } else if unindexed.is_empty() {
                    let Some(rebalance) = rebalance_acc.and_then(|acc| acc.finish(compatibility))
                    else {
                        return Ok(None);
                    };
                    match rebalance {
                        SteadyStateRebalance::Segment(selected_segment_id) if num_selected > 1 => {
                            VectorWritePlan::SingleSegmentRebalance {
                                selected_segment_id,
                            }
                        }
                        SteadyStateRebalance::Segment(_) | SteadyStateRebalance::MergeAll => {
                            VectorWritePlan::Merge {
                                merge_start: 0,
                                opened_suffix: Vec::new(),
                            }
                        }
                    }
                } else {
                    VectorWritePlan::Merge {
                        merge_start: 0,
                        opened_suffix: Vec::new(),
                    }
                }
            };

            match write_plan {
                VectorWritePlan::NoOp => return Ok(None),
                VectorWritePlan::Append {
                    reference_metadata,
                    reference_index,
                } => {
                    let reference_index = match reference_index {
                        Some(index) => index,
                        None => {
                            dataset
                                .open_vector_index_from_metadata_with_purpose(
                                    &field_path,
                                    &reference_metadata,
                                    &NoOpMetricsCollector,
                                    OpenPurpose::Maintenance,
                                )
                                .await?
                        }
                    };
                    // CreateIndex commits append new segments at the end of the manifest's
                    // stable index order. Reusing the current suffix model keeps consecutive
                    // appends directly mergeable without requiring unrelated older segments
                    // to share that model.
                    return append_vector_segment(
                        dataset.as_ref(),
                        &field_path,
                        column.nullable,
                        &reference_metadata,
                        &reference_index,
                        unindexed,
                        options,
                    )
                    .await
                    .map(Some);
                }
                VectorWritePlan::SingleSegmentRebalance {
                    selected_segment_id,
                } => {
                    let removed_segment = old_indices
                        .iter()
                        .copied()
                        .find(|metadata| metadata.uuid == selected_segment_id)
                        .ok_or_else(|| {
                            Error::index(format!(
                                "Append index: logical vector index '{}' does not contain selected segment {}",
                                logical_index_name, selected_segment_id
                            ))
                        })?;
                    let selected_metadata = selected_metadatas
                        .into_iter()
                        .find(|metadata| metadata.uuid == selected_segment_id)
                        .ok_or_else(|| {
                            Error::index(format!(
                                "Append index: failed to materialize selected segment {} from logical vector index '{}'",
                                selected_segment_id, logical_index_name
                            ))
                        })?;
                    let selected_index = dataset
                        .open_vector_index_from_metadata_with_purpose(
                            &field_path,
                            &selected_metadata,
                            &NoOpMetricsCollector,
                            OpenPurpose::Maintenance,
                        )
                        .await?;
                    let selected_logical_index = LogicalVectorIndex::try_new(
                        logical_index_name,
                        field_path.clone(),
                        vec![(selected_metadata, selected_index)],
                    )?;
                    let selected_ivf_view = selected_logical_index.as_ivf()?;
                    let (new_uuid, indices_merged, files) = Box::pin(optimize_vector_indices(
                        dataset.as_ref().clone(),
                        Option::<
                            lance_io::stream::RecordBatchStreamAdapter<
                                futures::stream::Empty<
                                    lance_core::Result<arrow_array::RecordBatch>,
                                >,
                            >,
                        >::None,
                        &field_path,
                        &selected_ivf_view,
                        options,
                    ))
                    .await?;
                    drop(selected_logical_index);
                    if indices_merged == 0 {
                        return Ok(None);
                    }

                    // The rebalanced file was read through the translating
                    // loader, so on a tagged table it holds live addresses under
                    // the segment's stored provenance: publish that provenance,
                    // as a merge does, not stored ∩ live, which is empty for
                    // retired sources and would turn indexed rows into scans.
                    let new_fragment_bitmap = if tagged_coverage.is_some() {
                        removed_segment.fragment_bitmap.clone().unwrap_or_default()
                    } else {
                        removed_segment
                            .effective_fragment_bitmap(&dataset.table_state.fragment_bitmap)
                            .or_else(|| removed_segment.fragment_bitmap.clone())
                            .unwrap_or_default()
                    };

                    Ok((
                        new_uuid,
                        vec![removed_segment],
                        new_fragment_bitmap,
                        (
                            removed_segment
                                .index_details
                                .as_deref()
                                .cloned()
                                .unwrap_or_else(vector_index_details_default),
                            removed_segment.index_version as u32,
                            files,
                        ),
                        removed_segment.dataset_version,
                    ))
                }
                VectorWritePlan::Merge {
                    merge_start,
                    opened_suffix,
                } => {
                    let mut frag_bitmap = base_unindexed_bitmap.clone();
                    let merge_segments = if !opened_suffix.is_empty() {
                        opened_suffix
                    } else {
                        stream::iter((merge_start..num_selected).map(|idx| {
                            let ds = dataset.clone();
                            let fp = field_path.clone();
                            let metadata = selected_metadatas[idx].clone();
                            async move {
                                let index = ds
                                    .open_vector_index_from_metadata_with_purpose(
                                        &fp,
                                        &metadata,
                                        &NoOpMetricsCollector,
                                        OpenPurpose::Maintenance,
                                    )
                                    .await?;
                                Ok::<_, Error>((metadata, index))
                            }
                        }))
                        .buffered(io_concurrency)
                        .try_collect::<Vec<_>>()
                        .await?
                    };
                    let merge_logical_index = LogicalVectorIndex::try_new(
                        logical_index_name,
                        field_path.clone(),
                        merge_segments,
                    )?;
                    let merge_ivf_view = merge_logical_index.as_ivf()?;

                    let new_data_stream = if unindexed.is_empty() {
                        None
                    } else {
                        Some(
                            scan_vector_fragments(
                                dataset.as_ref(),
                                &field_path,
                                column.nullable,
                                unindexed,
                                results_are_row_addrs,
                            )
                            .await?,
                        )
                    };

                    let (new_uuid, indices_merged, files) = optimize_vector_indices(
                        dataset.as_ref().clone(),
                        new_data_stream,
                        &field_path,
                        &merge_ivf_view,
                        options,
                    )
                    .boxed()
                    .await?;

                    let removed_indices =
                        old_indices[old_indices.len() - indices_merged..].to_vec();
                    let new_dataset_version = removed_indices
                        .iter()
                        .map(|index| index.dataset_version)
                        .min()
                        .unwrap_or(dataset.manifest.version);
                    // Metadata must come from an actual merge source. Older incompatible
                    // segments outside the selected suffix may describe a different model.
                    let (reference_metadata, reference_is_legacy) = {
                        let (reference_metadata, reference_index) =
                            merge_logical_index.iter().last().ok_or_else(|| {
                                Error::index(
                                    "Optimize vector index merge did not select a reference segment"
                                        .to_string(),
                                )
                            })?;
                        (
                            reference_metadata.clone(),
                            reference_index.as_any().is::<IVFIndex>(),
                        )
                    };
                    drop(merge_logical_index);
                    for removed in &removed_indices {
                        let stored = removed.fragment_bitmap.as_ref().ok_or_else(|| {
                            Error::index(format!(
                                "Vector index merge: segment {} is missing fragment coverage",
                                removed.uuid
                            ))
                        })?;
                        frag_bitmap |= stored;
                    }
                    // Tagged histories need the source IDs for translation. Legacy IVF_PQ
                    // copies retired row addresses, so its bitmap must still reserve those IDs.
                    if tagged_coverage.is_none() && !reference_is_legacy {
                        frag_bitmap &= dataset.table_state.fragment_bitmap.as_ref();
                    }
                    let index_details = removed_indices
                        .iter()
                        .rev()
                        .filter_map(|idx| idx.index_details.as_ref())
                        .find(|d| !d.value.is_empty())
                        .map(|d| d.as_ref().clone())
                        .or_else(|| {
                            reference_metadata
                                .index_details
                                .as_deref()
                                .filter(|details| !details.value.is_empty())
                                .cloned()
                        })
                        .unwrap_or_else(vector_index_details_default);
                    // The merged segment replaces the sources it absorbed and
                    // stores what they stored, so it keeps their version -- which
                    // is also what records their identity domain.
                    let index_version = if let Some(metadata) = removed_indices.first() {
                        metadata.index_version as u32
                    } else {
                        reference_metadata.index_version as u32
                    };

                    Ok((
                        new_uuid,
                        removed_indices,
                        frag_bitmap,
                        (index_details, index_version, files),
                        new_dataset_version,
                    ))
                }
            }
        } else if options.num_indices_to_merge == Some(0)
            && fts_segments_to_replace.is_empty()
            && let Some(resolved) = &resolved_fts
            && old_indices
                .iter()
                .all(|idx| super::segment::segment_has_inverted_details(idx))
            // A segment persisted before `INVERTED_ROW_ADDR_DOMAIN_VERSION`
            // stores row ids. On a stable-row-id dataset those differ from the
            // addresses a fresh scan yields, so an appended delta would leave
            // one named index holding both domains. Leave such an index to the
            // `legacy_domain_mismatch` rebuild below instead.
            && !(dataset.manifest.uses_stable_row_ids()
                && old_indices
                    .iter()
                    .any(|idx| !idx.results_are_row_addrs()))
            && let Some(reference) = old_indices.last()
            && reference
                .files
                .as_ref()
                .is_some_and(|files| files.iter().any(|file| file.path == METADATA_FILE))
        {
            // A partitioned FTS segment trains a delta from new rows alone. Its
            // metadata has the tokenizer and posting format; opening its partitions
            // (or those of any sibling) would only populate the reader cache.
            // Legacy segments without partition metadata keep their rebuild path.
            if unindexed.is_empty() {
                return Ok(None);
            }
            let params = super::scalar::load_scalar_segment_params(&dataset, reference).await?;
            let fts_params = serde_json::from_str(params.params.as_deref().unwrap_or("{}"))?;
            // Every Inverted build trains on row addresses. Without stable
            // row ids the writer uses the legacy version and column name,
            // since row ids and addresses coincide.
            let criteria = TrainingCriteria::new(TrainingOrdering::None).with_row_addr();
            let data = load_fts_training_data(
                &dataset,
                resolved,
                &criteria,
                Some(unindexed_rows.into_owned()),
                true,
                None,
                &fts_params,
            )
            .await?;
            let new_uuid = Uuid::new_v4();
            let created_index = super::scalar::build_scalar_index(
                &dataset,
                &resolved.canonical_path,
                new_uuid,
                &params,
                true,
                None,
                Some((data, criteria)),
                options.progress.clone(),
            )
            .await?;
            Ok((
                new_uuid,
                Vec::new(),
                base_unindexed_bitmap,
                (
                    created_index.index_details,
                    created_index.index_version,
                    created_index.files,
                ),
                dataset.manifest.version,
            ))
        } else {
            let open_error = |segment: &IndexMetadata, err: Error| {
                Error::index(format!(
                    "Cannot open index '{}' (segment {}) on column '{}': {}",
                    segment.name, segment.uuid, field_path, err
                ))
            };
            let index_type = if old_indices
                .iter()
                .all(|idx| super::segment::segment_has_inverted_details(idx))
            {
                IndexType::Inverted
            } else {
                let mut kind = None;
                for idx in old_indices {
                    let index = dataset
                        .open_generic_index_for_maintenance(
                            &field_path,
                            &idx.uuid,
                            &NoOpMetricsCollector,
                        )
                        .await
                        .map_err(|err| open_error(idx, err))?;
                    if kind
                        .replace(index.index_type())
                        .is_some_and(|previous| previous != index.index_type())
                    {
                        return Err(Error::index(format!(
                            "Append index: invalid index deltas: {:?}",
                            old_indices
                        )));
                    }
                }
                kind.expect("old_indices is nonempty")
            };
            match index_type {
                IndexType::Inverted => {
                    let selected = if upgrade {
                        Some(select_segments_to_merge(
                            dataset.as_ref(),
                            old_indices,
                            options,
                        ))
                    } else {
                        select_scalar_segments_to_optimize(
                            &dataset,
                            old_indices,
                            unindexed,
                            options,
                        )
                    };
                    let Some(mut selected_old_indices) = selected else {
                        return Ok(None);
                    };
                    if !fts_segments_to_replace.is_empty() {
                        fts_segments_to_replace
                            .extend(selected_old_indices.iter().map(|index| index.uuid));
                        selected_old_indices = old_indices
                            .iter()
                            .copied()
                            .filter(|index| fts_segments_to_replace.contains(&index.uuid))
                            .collect();
                    }
                    let reference_idx = selected_old_indices
                        .first()
                        .copied()
                        .unwrap_or(old_indices[old_indices.len() - 1]);
                    // Extract owned params/criteria in a short scope so the
                    // single-partition reference handle (and its TokenSet) is
                    // dropped before any rebuild, declined-merge reopen, or
                    // streaming merge begins.
                    let (mut reference_params, mut derived_params, mut update_criteria) = {
                        let reference_index =
                            super::scalar::inverted::open_fts_segment_for_reference(
                                dataset.as_ref(),
                                &field_path,
                                reference_idx,
                                &NoOpMetricsCollector,
                            )
                            .await
                            .map_err(|err| open_error(reference_idx, err))?;
                        let update_criteria = reference_index.update_criteria();
                        let reference_params = reference_index
                            .as_any()
                            .downcast_ref::<InvertedIndex>()
                            .ok_or_else(|| {
                                Error::index("expected inverted index training parameters")
                            })?
                            .params()
                            .clone();
                        let derived_params = super::scalar::inverted::covering_training_params(
                            &dataset,
                            reference_index.derive_index_params()?,
                            &reference_idx.covering_fields,
                        )?;
                        (reference_params, derived_params, update_criteria)
                    };
                    // A segment persisted before `INVERTED_ROW_ADDR_DOMAIN_VERSION`
                    // stores row ids directly. On a stable-row-id dataset those
                    // differ from the row addresses a fresh scan now yields, so
                    // such a segment cannot be merged with (or sit alongside) one
                    // that stores addresses -- checked across every segment of
                    // this named index, not just the ones `select_segments_to_merge`
                    // selected, so a stray legacy segment outside that window still
                    // forces the full rebuild below instead of silently coexisting
                    // with the fresh segment it produces. Harmless without stable
                    // row ids, where the two domains coincide.
                    let legacy_domain_mismatch = dataset.manifest.uses_stable_row_ids()
                        && old_indices
                            .iter()
                            .any(|segment| !segment.results_are_row_addrs());
                    if update_criteria.requires_old_data || legacy_domain_mismatch || upgrade {
                        let resolved = resolved_fts.as_ref().ok_or_else(|| {
                            Error::internal(
                                "Inverted index metadata did not resolve an FTS field".to_string(),
                            )
                        })?;
                        // An upgrade rebuilds these segments over the
                        // fragments they cover; the others read the column.
                        let scope = if upgrade {
                            let derived =
                                tagged_segment_coverage(dataset.as_ref(), old_indices, None)
                                    .await?;
                            Some(
                                old_indices
                                    .iter()
                                    .filter_map(|segment| match &derived {
                                        Some(derived) => derived.get(&segment.uuid).cloned(),
                                        None => segment.effective_fragment_bitmap(
                                            &dataset.table_state.fragment_bitmap,
                                        ),
                                    })
                                    .fold(base_unindexed_bitmap.clone(), |covered, coverage| {
                                        covered | coverage
                                    }),
                            )
                        } else {
                            None
                        };
                        let new_data_stream = load_fts_training_data(
                            dataset.as_ref(),
                            resolved,
                            &update_criteria.data_criteria,
                            scope.as_ref().map(|scope| {
                                dataset
                                    .manifest
                                    .fragments
                                    .iter()
                                    .filter(|fragment| scope.contains(fragment.id as u32))
                                    .cloned()
                                    .collect()
                            }),
                            true,
                            None,
                            &reference_params,
                        )
                        .await?;
                        let new_uuid = Uuid::new_v4();
                        let created_index = super::scalar::build_scalar_index(
                            dataset.as_ref(),
                            &resolved.canonical_path,
                            new_uuid,
                            &derived_params,
                            true,
                            None,
                            Some((new_data_stream, update_criteria.data_criteria.clone())),
                            Arc::new(NoopIndexBuildProgress),
                        )
                        .await?;
                        return Ok(Some(IndexMergeResults {
                            new_uuid,
                            removed_indices: old_indices.to_vec(),
                            new_fragment_bitmap: scope.unwrap_or_else(|| {
                                dataset.table_state.fragment_bitmap.as_ref().clone()
                            }),
                            new_dataset_version: dataset.manifest.version,
                            new_index_version: created_index.index_version as i32,
                            new_index_details: created_index.index_details,
                            files: created_index.files,
                            copied_minor_version: None,
                        }));
                    }

                    // As in `merge_scalar_indices`: a selection that cannot
                    // claim its live coverage as a whole is left untouched.
                    let selected_uuids: Vec<Uuid> =
                        selected_old_indices.iter().map(|idx| idx.uuid).collect();
                    let live_claim = match tagged_merge_claim(
                        dataset.as_ref(),
                        &old_indices[0].name,
                        &selected_uuids,
                        &base_unindexed_bitmap,
                    )
                    .await?
                    {
                        None => None,
                        Some(MergeClaim::Admitted(claim)) => Some(claim),
                        Some(MergeClaim::Declined) => {
                            if unindexed.is_empty() {
                                return Ok(None);
                            }
                            selected_old_indices.clear();
                            Some(RoaringBitmap::new())
                        }
                    };
                    // A declined selection reads its params from the last old
                    // index, exactly as append mode does. The first reference
                    // handle was already dropped above, and this handle is
                    // dropped at the end of the block before indexing begins.
                    if selected_old_indices.is_empty()
                        && reference_idx.uuid != old_indices[old_indices.len() - 1].uuid
                    {
                        let last = old_indices[old_indices.len() - 1];
                        let index = super::scalar::inverted::open_fts_segment_for_reference(
                            dataset.as_ref(),
                            &field_path,
                            last,
                            &NoOpMetricsCollector,
                        )
                        .await
                        .map_err(|err| open_error(last, err))?;
                        update_criteria = index.update_criteria();
                        reference_params = index
                            .as_any()
                            .downcast_ref::<InvertedIndex>()
                            .ok_or_else(|| {
                                Error::index("expected inverted index training parameters")
                            })?
                            .params()
                            .clone();
                        derived_params = super::scalar::inverted::covering_training_params(
                            &dataset,
                            index.derive_index_params()?,
                            &last.covering_fields,
                        )?;
                    }

                    let fragments = Some(unindexed_rows.into_owned());
                    let resolved = resolved_fts.as_ref().ok_or_else(|| {
                        Error::internal(
                            "Inverted index metadata did not resolve an FTS field".to_string(),
                        )
                    })?;
                    let new_data_stream = load_fts_training_data(
                        dataset.as_ref(),
                        resolved,
                        &update_criteria.data_criteria,
                        fragments,
                        true,
                        None,
                        &reference_params,
                    )
                    .await?;

                    let mut frag_bitmap = RoaringBitmap::new();

                    // Each segment keeps only the live rows in its own coverage.
                    // A stable row id can move into a sibling's fragment, where
                    // an allow-list over all coverage would admit stale postings.
                    // For legacy address-domain claims, a fragment can also hold
                    // both valid old postings and rows that need indexing again.
                    let mut old_sources = Vec::with_capacity(selected_old_indices.len());
                    // On a tagged table a selected segment's old data is the
                    // coverage the reader derives for it (translated, live)
                    // and the merged segment commits the admitted live claim,
                    // exactly as the scalar merge does; stored ∩ live would
                    // be empty for retired sources and drop indexed rows.
                    let tagged_coverage =
                        tagged_segment_coverage(dataset.as_ref(), &selected_old_indices, None)
                            .await?;
                    if let Some(claim) = &live_claim {
                        frag_bitmap |= claim;
                    }
                    for idx in &selected_old_indices {
                        let effective_old_frags = if let Some(verified) = &verified_fts_coverage {
                            let copy = &verified[&idx.uuid] - &base_unindexed_bitmap;
                            if copy.is_empty() {
                                continue;
                            }
                            if !frag_bitmap.is_disjoint(&copy) {
                                return Err(Error::index(format!(
                                    "Cannot merge FTS segment {}: its verified coverage overlaps another input",
                                    idx.uuid
                                )));
                            }
                            frag_bitmap |= &copy;
                            copy
                        } else {
                            match &tagged_coverage {
                                Some(coverage) => {
                                    coverage.get(&idx.uuid).cloned().unwrap_or_default()
                                }
                                None => {
                                    let effective = idx
                                        .effective_fragment_bitmap(
                                            &dataset.table_state.fragment_bitmap,
                                        )
                                        .unwrap_or_default();
                                    frag_bitmap |= &effective;
                                    effective
                                }
                            }
                        };
                        let filter = build_old_data_filter(
                            dataset.as_ref(),
                            &effective_old_frags,
                            &RoaringBitmap::new(),
                            idx.results_are_row_addrs(),
                        )
                        .await?;
                        old_sources.push((*idx, filter));
                    }
                    frag_bitmap |= base_unindexed_bitmap;

                    let new_uuid = Uuid::new_v4();
                    let (created_index, new_dataset_version) = if old_sources.is_empty() {
                        built_from_rows = true;
                        (
                            super::scalar::build_scalar_index(
                                dataset.as_ref(),
                                &resolved.canonical_path,
                                new_uuid,
                                &derived_params,
                                true,
                                None,
                                Some((new_data_stream, update_criteria.data_criteria.clone())),
                                options.progress.clone(),
                            )
                            .await?,
                            dataset.manifest.version,
                        )
                    } else {
                        let new_store = LanceIndexStore::from_dataset_for_new(&dataset, &new_uuid)?;
                        let new_store = super::scalar::inverted::bind_document_columns(
                            &dataset,
                            new_store,
                            &reference_idx.covering_fields,
                        )
                        .await?;
                        let created = InvertedIndex::merge_source_stream(
                            super::scalar::inverted::stream_fts_source_partitions(
                                dataset.as_ref(),
                                &field_path,
                                old_sources,
                                None,
                                open_error,
                            ),
                            None,
                            new_data_stream,
                            &new_store,
                            options.progress.clone(),
                        )
                        .await?;
                        // The verified copy filters and the fresh scan together
                        // describe these files at the optimize snapshot.
                        let dataset_version = if verified_fts_coverage.is_some() {
                            dataset.manifest.version
                        } else {
                            selected_old_indices
                                .iter()
                                .map(|index| index.dataset_version)
                                .min()
                                .unwrap_or(dataset.manifest.version)
                        };
                        (
                            super::scalar::BuiltScalarIndex::from_created(created, &new_store),
                            dataset_version,
                        )
                    };

                    Ok((
                        new_uuid,
                        selected_old_indices.to_vec(),
                        frag_bitmap,
                        (
                            created_index.index_details,
                            created_index.index_version,
                            created_index.files,
                        ),
                        new_dataset_version,
                    ))
                }
                it if it.is_scalar() => {
                    let Some((
                        new_uuid,
                        removed_indices,
                        new_fragment_bitmap,
                        created_index,
                        new_dataset_version,
                        from_rows,
                    )) = merge_scalar_indices(
                        dataset.clone(),
                        old_indices,
                        unindexed,
                        options,
                        it,
                        &field_path,
                        base_unindexed_bitmap,
                    )
                    .await?
                    else {
                        return Ok(None);
                    };
                    built_from_rows = from_rows;
                    Ok((
                        new_uuid,
                        removed_indices,
                        new_fragment_bitmap,
                        (
                            created_index.index_details,
                            created_index.index_version,
                            created_index.files,
                        ),
                        new_dataset_version,
                    ))
                }
                _ => Err(Error::index(format!(
                    "Append index: invalid index type: {:?}",
                    index_type
                ))),
            }
        }?;

    let (new_index_details, new_index_version, files) = created_index;
    // Old segments are folded in by copying unless the arm rebuilt them; with
    // none, every row is new.
    let copied_minor_version = (!built_from_rows && !removed_indices.is_empty())
        .then(|| merged_minor_version(removed_indices.iter().copied()));
    Ok(Some(IndexMergeResults {
        new_uuid,
        removed_indices,
        new_fragment_bitmap,
        new_dataset_version,
        new_index_version: new_index_version as i32,
        new_index_details,
        files,
        copied_minor_version,
    }))
}

#[cfg(test)]
mod tests {
    use super::super::vector::ivf::select_steady_state_rebalance;
    use super::*;

    use crate::index::DatasetIndexExt;
    use crate::index::loading::DatasetIndexInternalExt;
    use crate::index::optimize::{
        OptimizeIndicesPlan, commit_optimize_indices, plan_optimize_indices,
    };
    use arrow::datatypes::{Float32Type, UInt32Type};
    use arrow_array::cast::AsArray;
    use arrow_array::{
        Array, ArrayRef, FixedSizeListArray, Float32Array, Int32Array, ListArray, RecordBatch,
        RecordBatchIterator, StringArray, StructArray, UInt32Array, UInt64Array,
    };
    use arrow_buffer::{BooleanBufferBuilder, NullBuffer, OffsetBuffer};
    use arrow_schema::{DataType, Field, Schema};
    use futures::TryStreamExt;
    use lance_arrow::FixedSizeListArrayExt;
    use lance_core::utils::tempfile::TempStrDir;
    use lance_datafusion::utils::reader_to_stream;
    use lance_datagen::{Dimension, RowCount, array};
    use lance_file::version::LanceFileVersion;
    use lance_index::pb::{JsonIndexDetails, JsonTargetDataType};
    use lance_index::scalar::json::JSON_ROW_ID_DOMAIN_VERSION;
    use lance_index::vector::hnsw::builder::HnswBuildParams;
    use lance_index::vector::sq::builder::SQBuildParams;
    use lance_index::{
        IndexType,
        scalar::{
            BuiltinIndexType, FullTextSearchQuery, InvertedIndexParams, ScalarIndexParams,
            SearchResult, TextQuery,
        },
        vector::{ivf::IvfBuildParams, pq::PQBuildParams},
    };
    use lance_linalg::distance::MetricType;
    use lance_testing::datagen::{generate_random_array, generate_random_array_with_seed};
    use rstest::rstest;

    use crate::dataset::builder::DatasetBuilder;
    use crate::dataset::optimize::{CompactionOptions, compact_files};
    use crate::dataset::transaction::{Operation, Transaction};
    use crate::dataset::{MergeInsertBuilder, WhenMatched, WhenNotMatched, WriteMode, WriteParams};
    use crate::index::CreateIndexBuilder;
    use crate::index::vector::VectorIndexParams;
    use crate::utils::test::{DatagenExt, FragmentCount, FragmentRowCount, copy_test_data_to_tmp};

    #[test]
    fn test_fragment_reuse_at_source_version_affects_segment() {
        use lance_index::frag_reuse::{
            FragDigest, FragReuseGroup, FragReuseIndexDetails, FragReuseVersion,
        };

        let segment = IndexMetadata {
            uuid: Uuid::new_v4(),
            name: "text_ngram".to_string(),
            fields: vec![0],
            covering_fields: vec![],
            dataset_version: 5,
            fragment_bitmap: Some(RoaringBitmap::from_iter([1u32])),
            index_details: None,
            index_version: 0,
            created_at: None,
            base_id: None,
            files: None,
            clustering_id: None,
            metadata: Default::default(),
            local_fragment_aliases: Default::default(),
            minor_version: 0,
        };
        let frag_reuse_index = CompactFragReuseIndex::from_row_id_maps(
            Uuid::new_v4(),
            vec![],
            FragReuseIndexDetails {
                versions: vec![FragReuseVersion {
                    dataset_version: 5,
                    groups: vec![FragReuseGroup {
                        changed_row_addrs: vec![1],
                        old_frags: vec![FragDigest {
                            id: 1,
                            physical_rows: 1,
                            num_deleted_rows: 0,
                        }],
                        new_frags: vec![FragDigest {
                            id: 2,
                            physical_rows: 1,
                            num_deleted_rows: 0,
                        }],
                    }],
                }],
            },
        );

        assert!(fragment_reuse_affects_segments(
            &frag_reuse_index,
            [&segment]
        ));

        let rebuilt_segment = IndexMetadata {
            dataset_version: 6,
            fragment_bitmap: Some(RoaringBitmap::from_iter([2u32])),
            ..segment
        };
        assert!(!fragment_reuse_affects_segments(
            &frag_reuse_index,
            [&rebuilt_segment]
        ));

        for stale_version in [4, 5] {
            let stale_remapped_segment = IndexMetadata {
                dataset_version: stale_version,
                ..rebuilt_segment.clone()
            };
            assert!(
                fragment_reuse_affects_segments(&frag_reuse_index, [&stale_remapped_segment]),
                "{stale_version}"
            );
        }
    }

    pub(super) fn clustered_vector_batch(
        schema: Arc<Schema>,
        start_id: i32,
        rows: usize,
        dimension: usize,
        center: f32,
    ) -> (RecordBatch, Arc<FixedSizeListArray>) {
        let values = (0..rows)
            .flat_map(|row| {
                (0..dimension)
                    .map(move |column| center + row as f32 * 0.01 + column as f32 * 0.0001)
            })
            .collect::<Vec<_>>();
        let vectors = Arc::new(
            FixedSizeListArray::try_new_from_values(
                arrow_array::Float32Array::from(values),
                dimension as i32,
            )
            .unwrap(),
        );
        let ids = Arc::new(Int32Array::from_iter_values(
            start_id..start_id + rows as i32,
        ));
        let batch = RecordBatch::try_new(schema, vec![ids, vectors.clone() as ArrayRef]).unwrap();
        (batch, vectors)
    }

    async fn nearest_id(
        dataset: &Dataset,
        query: &arrow_array::Float32Array,
        num_probes: usize,
    ) -> i32 {
        let result = dataset
            .scan()
            .project(&["id"])
            .unwrap()
            .nearest("vector", query, 1)
            .unwrap()
            .minimum_nprobes(num_probes)
            .maximum_nprobes(num_probes)
            .refine(1)
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(result.num_rows(), 1);
        result["id"]
            .as_primitive::<arrow::datatypes::Int32Type>()
            .value(0)
    }

    #[rstest]
    #[case::recorded_versions(false, false)]
    #[case::hnsw_new_data(true, false)]
    #[case::hnsw_steady_state(true, true)]
    #[tokio::test]
    async fn test_default_optimize_preserves_shared_model_policy(
        #[case] is_hnsw: bool,
        #[case] is_steady_state: bool,
    ) {
        const DIM: usize = 8;
        const ROWS: usize = 16;
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new(
                "vector",
                DataType::FixedSizeList(
                    Arc::new(Field::new("item", DataType::Float32, true)),
                    DIM as i32,
                ),
                false,
            ),
        ]));
        let (first, vectors) = clustered_vector_batch(schema.clone(), 0, ROWS, DIM, 0.0);
        let (second, _) = clustered_vector_batch(schema.clone(), ROWS as i32, ROWS, DIM, 1.0);
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(first), Ok(second)], schema.clone()),
            "memory://",
            Some(WriteParams {
                max_rows_per_file: ROWS,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let centroids = Arc::new(
            FixedSizeListArray::try_new_from_values(
                Float32Array::from(
                    vec![0.0; DIM]
                        .into_iter()
                        .chain(vec![100.0; DIM])
                        .collect::<Vec<_>>(),
                ),
                DIM as i32,
            )
            .unwrap(),
        );
        let params = |m| {
            let mut ivf = IvfBuildParams::try_with_centroids(2, centroids.clone()).unwrap();
            if !is_steady_state {
                // Keep the split threshold below the appended partition size,
                // so default optimization exercises consolidation each cycle.
                ivf.target_partition_size = Some(4);
            }
            if is_hnsw {
                VectorIndexParams::ivf_hnsw(
                    MetricType::L2,
                    ivf,
                    HnswBuildParams {
                        m,
                        max_level: 2,
                        ef_construction: 16,
                        ..Default::default()
                    },
                )
            } else {
                VectorIndexParams::with_ivf_flat_params(MetricType::L2, ivf)
            }
        };
        let first =
            CreateIndexBuilder::new(&mut dataset, &["vector"], IndexType::Vector, &params(4))
                .name("vector_idx".into())
                .fragments(vec![0])
                .execute_uncommitted()
                .await
                .unwrap();
        dataset
            .commit_existing_index_segments("vector_idx", "vector", vec![first])
            .await
            .unwrap();
        if is_hnsw {
            let second =
                CreateIndexBuilder::new(&mut dataset, &["vector"], IndexType::Vector, &params(8))
                    .name("vector_idx".into())
                    .replace(true)
                    .fragments(vec![1])
                    .execute_uncommitted()
                    .await
                    .unwrap();
            let mut segments = dataset.load_indices_by_name("vector_idx").await.unwrap();
            segments.push(second);
            let old_segment = segments[0].clone();
            let txn = Transaction::new(
                dataset.manifest.version,
                Operation::CreateIndex {
                    new_indices: segments,
                    removed_indices: vec![old_segment],
                },
                None,
            );
            dataset
                .apply_commit(txn, &Default::default(), &Default::default())
                .await
                .unwrap();
        } else {
            dataset
                .optimize_indices(&OptimizeOptions::append())
                .await
                .unwrap();
            let mut segments = dataset.load_indices_by_name("vector_idx").await.unwrap();
            assert_eq!(segments.len(), 2);
            let old_segments = segments.clone();
            assert_ne!(segments[0].index_version, 0);
            segments[0].index_version = 0;
            let txn = Transaction::new(
                dataset.manifest.version,
                Operation::CreateIndex {
                    new_indices: segments,
                    removed_indices: old_segments,
                },
                None,
            );
            dataset
                .apply_commit(txn, &Default::default(), &Default::default())
                .await
                .unwrap();
        }
        assert_eq!(
            dataset
                .load_indices_by_name("vector_idx")
                .await
                .unwrap()
                .len(),
            2
        );
        if is_steady_state {
            let logical = dataset
                .open_logical_vector_index("vector", "vector_idx")
                .await
                .unwrap();
            assert_eq!(
                select_steady_state_rebalance(
                    &logical.as_ivf().unwrap(),
                    VectorSegmentCompatibility::SharedModel
                )
                .unwrap(),
                Some(SteadyStateRebalance::MergeAll)
            );
            dataset
                .optimize_indices(&OptimizeOptions::default())
                .await
                .unwrap();
            assert_eq!(
                dataset
                    .load_indices_by_name("vector_idx")
                    .await
                    .unwrap()
                    .len(),
                1
            );
        }
        for cycle in 0..if is_steady_state { 1 } else { 2 } {
            if !is_steady_state {
                let (batch, _) = clustered_vector_batch(
                    schema.clone(),
                    ((2 + cycle) * ROWS) as i32,
                    ROWS,
                    DIM,
                    2.0 + cycle as f32,
                );
                dataset
                    .append(RecordBatchIterator::new([Ok(batch)], schema.clone()), None)
                    .await
                    .unwrap();
                dataset
                    .optimize_indices(&OptimizeOptions::default())
                    .await
                    .unwrap();
            }
            let segments = dataset.load_indices_by_name("vector_idx").await.unwrap();
            assert_eq!(
                segments.len(),
                1,
                "default optimize must consolidate shared models"
            );
            assert_eq!(
                segments[0].fragment_bitmap.as_ref().unwrap(),
                dataset.table_state.fragment_bitmap.as_ref()
            );
            let index = dataset
                .open_vector_index("vector", &segments[0].uuid, &NoOpMetricsCollector)
                .await
                .unwrap();
            let mut stored_rows = roaring::RoaringTreemap::new();
            for partition in 0..index.ivf_model().num_partitions() {
                let mut batches = index
                    .partition_reader(partition, false, &NoOpMetricsCollector)
                    .await
                    .unwrap();
                while let Some(batch) = batches.try_next().await.unwrap() {
                    for &row_id in batch[lance_core::ROW_ID]
                        .as_primitive::<arrow::datatypes::UInt64Type>()
                        .values()
                    {
                        assert!(stored_rows.insert(row_id), "duplicate row address {row_id}");
                    }
                }
            }
            let expected_rows = dataset
                .get_fragments()
                .iter()
                .flat_map(|fragment| {
                    (0..ROWS as u32).map(move |offset| {
                        u64::from(lance_core::utils::address::RowAddress::new_from_parts(
                            fragment.id() as u32,
                            offset,
                        ))
                    })
                })
                .collect::<roaring::RoaringTreemap>();
            assert_eq!(stored_rows, expected_rows);
            assert_eq!(
                stored_rows.len(),
                (dataset.get_fragments().len() * ROWS) as u64
            );
            let mut correct = 0;
            for offset in [0, 4, 8, 12] {
                let query = vectors.value(offset);
                correct += usize::from(
                    nearest_id(&dataset, query.as_primitive::<Float32Type>(), 2).await
                        == offset as i32,
                );
            }
            assert!(correct as f32 / 4.0 >= 0.5, "recall={}/4", correct);
        }
    }

    #[rstest]
    #[case::task_bound(OptimizeOptions::merge(1).with_partition_rebalancing().max_rows_per_task(Some(64)), "max_rows_per_task", "Some(64)")]
    #[case::segment_bound(OptimizeOptions::merge(1).with_partition_rebalancing().max_rows_per_segment(Some(64)), "max_rows_per_segment", "Some(64)")]
    #[tokio::test]
    async fn test_partition_rebalancing_rejects_incompatible_options(
        #[case] options: OptimizeOptions,
        #[case] parameter: &str,
        #[case] value: &str,
    ) {
        let mut dataset = lance_datagen::gen_batch()
            .col("id", array::step::<UInt32Type>())
            .into_dataset("memory://", FragmentCount(1), FragmentRowCount(1))
            .await
            .unwrap();
        let error = dataset.optimize_indices(&options).await.unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains(parameter));
        assert!(error.to_string().contains(value));
    }

    #[rstest]
    #[case::unchanged(1, 128, std::cmp::Ordering::Equal)]
    #[case::split(1, 8, std::cmp::Ordering::Greater)]
    #[case::join(8, 64, std::cmp::Ordering::Less)]
    #[tokio::test]
    async fn test_merge_latest_segment_with_partition_rebalancing(
        #[case] num_partitions: usize,
        #[case] target_partition_size: usize,
        #[case] expected_partition_change: std::cmp::Ordering,
        #[values(false, true)] enable_stable_row_ids: bool,
        #[values(false, true)] distributed: bool,
    ) {
        let test_dir = TempStrDir::default();
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new(
                "vector",
                DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), 2),
                false,
            ),
        ]));
        let (first, first_vectors) = clustered_vector_batch(schema.clone(), 0, 64, 2, 0.0);
        let (last, last_vectors) = clustered_vector_batch(schema.clone(), 64, 64, 2, 100.0);
        let mut dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(first), Ok(last)], schema.clone()),
            test_dir.as_str(),
            Some(WriteParams {
                max_rows_per_file: 64,
                enable_stable_row_ids,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let params = VectorIndexParams::with_ivf_flat_params(
            MetricType::L2,
            IvfBuildParams {
                num_partitions: Some(num_partitions),
                target_partition_size: Some(target_partition_size),
                max_iters: 2,
                sample_rate: 2,
                ..Default::default()
            },
        );
        let mut segments = Vec::with_capacity(2);
        for fragment in dataset.get_fragments() {
            segments.push(
                CreateIndexBuilder::new(&mut dataset, &["vector"], IndexType::Vector, &params)
                    .name("vector_idx".to_string())
                    .fragments(vec![fragment.id() as u32])
                    .execute_uncommitted()
                    .await
                    .unwrap(),
            );
        }
        let first_uuid = segments[0].uuid;
        dataset
            .commit_existing_index_segments("vector_idx", "vector", segments)
            .await
            .unwrap();

        for round in 0..3 {
            let (batch, vectors) = clustered_vector_batch(
                schema.clone(),
                128 + round * 16,
                16,
                2,
                101.0 + round as f32,
            );
            dataset
                .append(
                    RecordBatchIterator::new(vec![Ok(batch)], schema.clone()),
                    None,
                )
                .await
                .unwrap();
            let options = OptimizeOptions::merge(1).with_partition_rebalancing();
            if distributed {
                let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
                let plan: OptimizeIndicesPlan =
                    serde_json::from_str(&serde_json::to_string(&plan).unwrap()).unwrap();
                assert_eq!(plan.tasks.len(), 1);
                assert!(plan.tasks[0].enable_partition_rebalancing);
                let mut built = Vec::new();
                for task in &plan.tasks {
                    built.extend(task.execute(&dataset).await.unwrap());
                }
                let mut merged = Vec::new();
                for merge in &plan.merges {
                    merged.extend(merge.execute(&dataset, &built).await.unwrap());
                }
                commit_optimize_indices(&mut dataset, merged, &options)
                    .await
                    .unwrap();
            } else {
                dataset.optimize_indices(&options).await.unwrap();
            }
            let segments = dataset.load_indices_by_name("vector_idx").await.unwrap();
            assert_eq!(segments.len(), 2, "each append must replace only the tail");
            assert_eq!(
                segments[0].uuid, first_uuid,
                "earlier segments must not change"
            );
            assert!(
                dataset
                    .unindexed_fragments("vector_idx")
                    .await
                    .unwrap()
                    .is_empty()
            );
            let logical = dataset
                .open_logical_vector_index("vector", "vector_idx")
                .await
                .unwrap();
            let partitions = logical.as_ivf().unwrap().num_partitions_per_segment();
            assert_eq!(partitions[0].1, num_partitions);
            assert_eq!(
                partitions[1].1.cmp(&num_partitions),
                expected_partition_change
            );
            let nprobes = partitions.iter().map(|(_, count)| *count).max().unwrap();
            for (expected, query) in [
                (0, first_vectors.value(0)),
                (64, last_vectors.value(0)),
                (128 + round * 16, vectors.value(0)),
            ] {
                assert_eq!(
                    nearest_id(&dataset, query.as_primitive::<Float32Type>(), nprobes).await,
                    expected
                );
            }
        }
    }

    #[rstest]
    #[case::append(OptimizeOptions::append(), false)]
    #[case::default_with_rebalancing(OptimizeOptions::new().with_partition_rebalancing(), false)]
    #[case::default_with_stable_row_ids_and_delete(OptimizeOptions::default(), true)]
    #[tokio::test]
    async fn test_vector_append_is_segment_set_native_with_distinct_models(
        #[case] options: OptimizeOptions,
        #[case] use_stable_row_ids: bool,
    ) {
        const DIMENSION: usize = 8;
        const ROWS_PER_FRAGMENT: usize = 64;
        const INDEX_NAME: &str = "vector_idx";

        let test_dir = TempStrDir::default();
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new(
                "vector",
                DataType::FixedSizeList(
                    Arc::new(Field::new("item", DataType::Float32, true)),
                    DIMENSION as i32,
                ),
                false,
            ),
        ]));
        let (first_batch, first_vectors) =
            clustered_vector_batch(schema.clone(), 0, ROWS_PER_FRAGMENT, DIMENSION, 0.0);
        let (second_batch, _) = clustered_vector_batch(
            schema.clone(),
            ROWS_PER_FRAGMENT as i32,
            ROWS_PER_FRAGMENT,
            DIMENSION,
            100.0,
        );
        let reader =
            RecordBatchIterator::new(vec![Ok(first_batch), Ok(second_batch)], schema.clone());
        let mut dataset = Dataset::write(
            reader,
            test_dir.as_str(),
            Some(WriteParams {
                enable_stable_row_ids: use_stable_row_ids,
                max_rows_per_file: ROWS_PER_FRAGMENT,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        let initial_fragments = dataset.get_fragments();
        assert_eq!(initial_fragments.len(), 2);
        // Two partitions per segment: summed over the segments they are under
        // the join threshold, which must not tempt a steady-state merge of
        // segments whose centroids differ.
        let params = VectorIndexParams::ivf_flat(2, MetricType::L2);
        let mut initial_segments = Vec::with_capacity(initial_fragments.len());
        for fragment in &initial_fragments {
            initial_segments.push(
                CreateIndexBuilder::new(&mut dataset, &["vector"], IndexType::Vector, &params)
                    .name(INDEX_NAME.to_string())
                    .fragments(vec![fragment.id() as u32])
                    .execute_uncommitted()
                    .await
                    .unwrap(),
            );
        }
        dataset
            .commit_existing_index_segments(INDEX_NAME, "vector", initial_segments)
            .await
            .unwrap();
        dataset = DatasetBuilder::from_uri(test_dir.as_str())
            .load()
            .await
            .unwrap();

        let old_segments = dataset.load_indices_by_name(INDEX_NAME).await.unwrap();
        assert_eq!(old_segments.len(), 2);
        let logical_index = dataset
            .open_logical_vector_index("vector", INDEX_NAME)
            .await
            .unwrap();
        let centroids = logical_index
            .as_ivf()
            .unwrap()
            .segments()
            .map(|(_, index)| index.ivf_model().centroids_array().unwrap().to_data())
            .collect::<Vec<_>>();
        assert_ne!(
            centroids[0], centroids[1],
            "test setup must use distinct IVF centroid models"
        );
        let version_before_default_optimize = dataset.version().version;
        dataset
            .optimize_indices(&OptimizeOptions::default())
            .await
            .unwrap();
        assert_eq!(
            dataset.version().version,
            version_before_default_optimize,
            "default optimize must leave incompatible steady-state segments unmerged"
        );
        assert_eq!(
            dataset.load_indices_by_name(INDEX_NAME).await.unwrap(),
            old_segments,
            "default optimize changed incompatible steady-state segments"
        );

        let appended_start_id = (2 * ROWS_PER_FRAGMENT) as i32;
        let (appended_batch, appended_vectors) = clustered_vector_batch(
            schema.clone(),
            appended_start_id,
            ROWS_PER_FRAGMENT,
            DIMENSION,
            200.0,
        );
        dataset
            .append(
                RecordBatchIterator::new(vec![Ok(appended_batch)], schema),
                None,
            )
            .await
            .unwrap();
        let appended_fragment_id = dataset.get_fragments().last().unwrap().id() as u32;
        if use_stable_row_ids {
            dataset
                .delete(&format!("id = {appended_start_id}"))
                .await
                .unwrap();
        }

        dataset.optimize_indices(&options).await.unwrap();

        let mut dataset = DatasetBuilder::from_uri(test_dir.as_str())
            .load()
            .await
            .unwrap();
        let committed = dataset.load_indices_by_name(INDEX_NAME).await.unwrap();
        assert_eq!(
            committed.len(),
            3,
            "append must add one segment without rewriting existing segments"
        );
        for old in &old_segments {
            let retained = committed
                .iter()
                .find(|segment| segment.uuid == old.uuid)
                .expect("old physical segment UUID must remain committed");
            assert_eq!(retained, old, "old physical segment metadata changed");
        }

        let new_segment = committed
            .iter()
            .find(|segment| {
                old_segments
                    .iter()
                    .all(|old_segment| old_segment.uuid != segment.uuid)
            })
            .expect("one new physical segment must be committed");
        assert_eq!(
            new_segment.fragment_bitmap.as_ref().unwrap(),
            &RoaringBitmap::from_iter([appended_fragment_id]),
            "the appended segment must cover only the new fragment"
        );

        let logical_index = dataset
            .open_logical_vector_index("vector", INDEX_NAME)
            .await
            .unwrap();
        let latest_old_uuid = old_segments.last().unwrap().uuid;
        let latest_old_centroids = logical_index
            .iter()
            .find(|(metadata, _)| metadata.uuid == latest_old_uuid)
            .unwrap()
            .1
            .ivf_model()
            .centroids_array()
            .unwrap()
            .to_data();
        let new_centroids = logical_index
            .iter()
            .find(|(metadata, _)| metadata.uuid == new_segment.uuid)
            .unwrap()
            .1
            .ivf_model()
            .centroids_array()
            .unwrap()
            .to_data();
        assert_eq!(
            new_centroids, latest_old_centroids,
            "append must reuse the latest segment's complete IVF model"
        );

        let mut covered = RoaringBitmap::new();
        for segment in &committed {
            let segment_coverage = segment.fragment_bitmap.as_ref().unwrap();
            assert!(
                covered.is_disjoint(segment_coverage),
                "physical vector segment coverage must be pairwise disjoint"
            );
            covered |= segment_coverage;
        }
        assert_eq!(
            covered,
            dataset.table_state.fragment_bitmap.as_ref().clone(),
            "physical vector segments must exactly cover indexed fragments"
        );

        let old_query = first_vectors.value(1);
        assert_eq!(
            nearest_id(
                &dataset,
                old_query.as_primitive::<Float32Type>(),
                committed.len()
            )
            .await,
            1,
            "query must return a representative row from an old segment"
        );
        let appended_query_offset = usize::from(use_stable_row_ids);
        let appended_query = appended_vectors.value(appended_query_offset);
        assert_eq!(
            nearest_id(
                &dataset,
                appended_query.as_primitive::<Float32Type>(),
                committed.len()
            )
            .await,
            appended_start_id + appended_query_offset as i32,
            "query must return a representative row from the appended segment"
        );
        if use_stable_row_ids {
            assert_eq!(
                dataset
                    .scan()
                    .filter(&format!("id = {appended_start_id}"))
                    .unwrap()
                    .count_rows()
                    .await
                    .unwrap(),
                0,
                "deleted stable-row-id data must not reappear through the appended segment"
            );
        }

        dataset
            .optimize_indices(&OptimizeOptions::merge(2))
            .await
            .unwrap();
        let merged_suffix = dataset.load_indices_by_name(INDEX_NAME).await.unwrap();
        assert_eq!(
            merged_suffix.len(),
            2,
            "the reference-compatible suffix should merge without rewriting the incompatible base"
        );
        assert!(
            merged_suffix
                .iter()
                .any(|segment| segment.uuid == old_segments[0].uuid),
            "the incompatible base segment must remain unchanged"
        );
        assert!(
            merged_suffix
                .iter()
                .all(|segment| segment.uuid != latest_old_uuid && segment.uuid != new_segment.uuid),
            "the compatible suffix segments must be replaced"
        );

        dataset
            .optimize_indices(&OptimizeOptions::retrain())
            .await
            .unwrap();
        let retrained = dataset.load_indices_by_name(INDEX_NAME).await.unwrap();
        assert_eq!(retrained.len(), 1);
        assert_eq!(
            retrained[0].fragment_bitmap.as_ref().unwrap(),
            dataset.table_state.fragment_bitmap.as_ref(),
            "explicit retrain must source-rebuild one segment over all current fragments"
        );
        assert_eq!(
            nearest_id(
                &dataset,
                old_query.as_primitive::<Float32Type>(),
                retrained.len()
            )
            .await,
            1
        );
        assert_eq!(
            nearest_id(
                &dataset,
                appended_query.as_primitive::<Float32Type>(),
                retrained.len()
            )
            .await,
            appended_start_id + appended_query_offset as i32
        );
        if use_stable_row_ids {
            assert_eq!(
                dataset
                    .scan()
                    .filter(&format!("id = {appended_start_id}"))
                    .unwrap()
                    .count_rows()
                    .await
                    .unwrap(),
                0,
                "explicit retrain must not restore a deleted stable-row-id row"
            );
        }
    }

    #[rstest]
    #[case::metric(
        VectorIndexParams::ivf_flat(1, MetricType::L2),
        VectorIndexParams::ivf_flat(1, MetricType::Cosine),
        "has metric"
    )]
    #[case::index_family(
        VectorIndexParams::ivf_flat(1, MetricType::L2),
        VectorIndexParams::ivf_hnsw(
            MetricType::L2,
            IvfBuildParams::new(1),
            HnswBuildParams::default()
        ),
        "has type"
    )]
    #[tokio::test]
    async fn test_vector_append_validates_logical_query_compatibility(
        #[case] first_params: VectorIndexParams,
        #[case] second_params: VectorIndexParams,
        #[case] expected_error: &str,
    ) {
        const DIMENSION: usize = 8;
        const ROWS_PER_FRAGMENT: usize = 64;
        const INDEX_NAME: &str = "vector_idx";

        let test_dir = TempStrDir::default();
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new(
                "vector",
                DataType::FixedSizeList(
                    Arc::new(Field::new("item", DataType::Float32, true)),
                    DIMENSION as i32,
                ),
                false,
            ),
        ]));
        let (first_batch, _) =
            clustered_vector_batch(schema.clone(), 0, ROWS_PER_FRAGMENT, DIMENSION, 1.0);
        let (second_batch, _) = clustered_vector_batch(
            schema.clone(),
            ROWS_PER_FRAGMENT as i32,
            ROWS_PER_FRAGMENT,
            DIMENSION,
            100.0,
        );
        let reader =
            RecordBatchIterator::new(vec![Ok(first_batch), Ok(second_batch)], schema.clone());
        let mut dataset = Dataset::write(
            reader,
            test_dir.as_str(),
            Some(WriteParams {
                max_rows_per_file: ROWS_PER_FRAGMENT,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        let initial_fragments = dataset.get_fragments();
        let mut segments = Vec::with_capacity(initial_fragments.len());
        for (fragment, params) in initial_fragments.iter().zip([first_params, second_params]) {
            segments.push(
                CreateIndexBuilder::new(&mut dataset, &["vector"], IndexType::Vector, &params)
                    .name(INDEX_NAME.to_string())
                    .fragments(vec![fragment.id() as u32])
                    .execute_uncommitted()
                    .await
                    .unwrap(),
            );
        }
        let version_before = dataset.version().version;
        let error = dataset
            .commit_existing_index_segments(INDEX_NAME, "vector", segments.clone())
            .await
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains(expected_error), "{error}");
        assert_eq!(dataset.version().version, version_before);
        assert!(
            dataset
                .load_indices_by_name(INDEX_NAME)
                .await
                .unwrap()
                .is_empty()
        );

        // Bypass commit-time validation only to exercise append's independent guard
        // against an incompatible segment set already present in the manifest.
        crate::index::frag_reuse_reader::tests::persist_fixture(&mut dataset, segments).await;

        let (appended_batch, _) = clustered_vector_batch(
            schema.clone(),
            (2 * ROWS_PER_FRAGMENT) as i32,
            ROWS_PER_FRAGMENT,
            DIMENSION,
            200.0,
        );
        dataset
            .append(
                RecordBatchIterator::new(vec![Ok(appended_batch)], schema),
                None,
            )
            .await
            .unwrap();

        let version_before = dataset.version().version;
        let segments_before = dataset.load_indices_by_name(INDEX_NAME).await.unwrap();
        let object_store = dataset.table_state.object_store.clone();
        let directories_before = object_store
            .read_dir(dataset.indices_dir())
            .await
            .unwrap()
            .into_iter()
            .collect::<std::collections::HashSet<_>>();

        let error = dataset
            .optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap_err();
        assert!(
            error.to_string().contains(expected_error),
            "expected logical query compatibility error containing '{expected_error}', got {error}"
        );

        let latest = DatasetBuilder::from_uri(test_dir.as_str())
            .load()
            .await
            .unwrap();
        assert_eq!(
            latest.version().version,
            version_before,
            "incompatible logical segments must fail before committing"
        );
        let mut segments_after = latest.load_indices_by_name(INDEX_NAME).await.unwrap();
        let mut segments_before = segments_before;
        for segment in segments_after.iter_mut().chain(segments_before.iter_mut()) {
            segment.created_at = None;
        }
        assert_eq!(
            segments_after, segments_before,
            "incompatible logical segments must remain unchanged"
        );
        let directories_after = object_store
            .read_dir(latest.indices_dir())
            .await
            .unwrap()
            .into_iter()
            .collect::<std::collections::HashSet<_>>();
        assert_eq!(
            directories_after, directories_before,
            "query compatibility validation must run before staging a new segment"
        );
    }

    #[tokio::test]
    async fn test_vector_segment_native_append_preserves_commit_conflicts() {
        const DIMENSION: usize = 8;
        const ROWS_PER_FRAGMENT: usize = 64;
        const INDEX_NAME: &str = "vector_idx";

        let test_dir = TempStrDir::default();
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new(
                "vector",
                DataType::FixedSizeList(
                    Arc::new(Field::new("item", DataType::Float32, true)),
                    DIMENSION as i32,
                ),
                false,
            ),
        ]));
        let (initial_batch, _) =
            clustered_vector_batch(schema.clone(), 0, ROWS_PER_FRAGMENT, DIMENSION, 0.0);
        let mut dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(initial_batch)], schema.clone()),
            test_dir.as_str(),
            Some(WriteParams {
                max_rows_per_file: ROWS_PER_FRAGMENT,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        dataset
            .create_index(
                &["vector"],
                IndexType::Vector,
                Some(INDEX_NAME.to_string()),
                &VectorIndexParams::ivf_flat(1, MetricType::L2),
                true,
            )
            .await
            .unwrap();
        let old_uuid = dataset.load_indices_by_name(INDEX_NAME).await.unwrap()[0].uuid;

        let (first_append, _) = clustered_vector_batch(
            schema.clone(),
            ROWS_PER_FRAGMENT as i32,
            ROWS_PER_FRAGMENT,
            DIMENSION,
            100.0,
        );
        dataset
            .append(
                RecordBatchIterator::new(vec![Ok(first_append)], schema.clone()),
                None,
            )
            .await
            .unwrap();
        let stale_version = dataset.version().version;
        let mut first_optimizer = dataset.checkout_version(stale_version).await.unwrap();
        let mut stale_optimizer = dataset.checkout_version(stale_version).await.unwrap();
        first_optimizer
            .optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();

        let error = stale_optimizer
            .optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap_err();
        assert!(
            matches!(error, Error::RetryableCommitConflict { .. }),
            "stale vector append optimize must retain retryable conflict semantics: {error}"
        );

        let latest = DatasetBuilder::from_uri(test_dir.as_str())
            .load()
            .await
            .unwrap();
        let committed = latest.load_indices_by_name(INDEX_NAME).await.unwrap();
        assert_eq!(committed.len(), 2);
        assert!(
            committed.iter().any(|segment| segment.uuid == old_uuid),
            "the successful concurrent optimize must retain the old segment"
        );
        assert_eq!(
            latest.unindexed_fragments(INDEX_NAME).await.unwrap().len(),
            0,
            "a failed stale commit must not publish the staged vector segment"
        );
    }

    #[tokio::test]
    async fn test_append_index() {
        const DIM: usize = 64;
        const IVF_PARTITIONS: usize = 2;

        let test_dir = TempStrDir::default();
        let test_uri = test_dir.as_str();

        let vectors = generate_random_array(1000 * DIM);

        let schema = Arc::new(Schema::new(vec![Field::new(
            "vector",
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::Float32, true)),
                DIM as i32,
            ),
            true,
        )]));
        let array = Arc::new(FixedSizeListArray::try_new_from_values(vectors, DIM as i32).unwrap());
        let batch = RecordBatch::try_new(schema.clone(), vec![array.clone()]).unwrap();

        let batches = RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema.clone());
        let mut dataset = Dataset::write(batches, test_uri, None).await.unwrap();

        let ivf_params = IvfBuildParams::new(IVF_PARTITIONS);
        let pq_params = PQBuildParams {
            num_sub_vectors: 2,
            ..Default::default()
        };
        let params = VectorIndexParams::with_ivf_pq_params(MetricType::L2, ivf_params, pq_params);

        dataset
            .create_index(&["vector"], IndexType::Vector, None, &params, true)
            .await
            .unwrap();

        let vectors = generate_random_array(1000 * DIM);
        let array = Arc::new(FixedSizeListArray::try_new_from_values(vectors, DIM as i32).unwrap());
        let batch = RecordBatch::try_new(schema.clone(), vec![array.clone()]).unwrap();

        let batches = RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema.clone());
        dataset.append(batches, None).await.unwrap();

        let index = &dataset.load_indices().await.unwrap()[0];
        assert!(
            !dataset
                .unindexed_fragments(&index.name)
                .await
                .unwrap()
                .is_empty()
        );

        let q = array.value(5);
        let mut scanner = dataset.scan();
        scanner
            .nearest("vector", q.as_primitive::<Float32Type>(), 10)
            .unwrap();
        let results = scanner
            .try_into_stream()
            .await
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        assert_eq!(results[0].num_rows(), 10); // Flat search.

        dataset
            .optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();
        let dataset = DatasetBuilder::from_uri(test_uri).load().await.unwrap();
        let indices = dataset.load_indices().await.unwrap();

        assert!(
            dataset
                .unindexed_fragments(&index.name)
                .await
                .unwrap()
                .is_empty()
        );

        // There should be two indices directories existed.
        let object_store = dataset.table_state.object_store.as_ref();
        let index_dirs = object_store.read_dir(dataset.indices_dir()).await.unwrap();
        assert_eq!(index_dirs.len(), 2);

        let mut scanner = dataset.scan();
        scanner
            .nearest("vector", q.as_primitive::<Float32Type>(), 10)
            .unwrap();
        let results = scanner
            .try_into_stream()
            .await
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        let vectors = &results[0]["vector"];
        // Second batch of vectors should be in the index.
        let contained = vectors.as_fixed_size_list().iter().any(|v| {
            let vec = v.as_ref().unwrap();
            array.iter().any(|a| a.as_ref().unwrap() == vec)
        });
        assert!(contained);

        // Check that the index has all 2000 rows.
        let mut num_rows = 0;
        for index in indices.iter() {
            let index = dataset
                .open_vector_index("vector", &index.uuid, &NoOpMetricsCollector)
                .await
                .unwrap();
            num_rows += index.num_rows();
        }
        assert_eq!(num_rows, 2000);
    }

    #[tokio::test]
    async fn test_optimize_append_preserves_case_sensitive_nullable_vector_column() {
        const DIM: usize = 64;
        const ROWS: usize = 1000;

        fn make_vectors(rows: usize, dim: usize, include_null: bool) -> FixedSizeListArray {
            if include_null {
                let mut nulls_builder = BooleanBufferBuilder::new(rows);
                for row_idx in 0..rows {
                    nulls_builder.append(row_idx != 0);
                }
                let nulls = NullBuffer::new(nulls_builder.finish());
                FixedSizeListArray::try_new(
                    Arc::new(Field::new("item", DataType::Float32, true)),
                    dim as i32,
                    Arc::new(generate_random_array(rows * dim)),
                    Some(nulls),
                )
                .unwrap()
            } else {
                FixedSizeListArray::try_new_from_values(
                    generate_random_array(rows * dim),
                    dim as i32,
                )
                .unwrap()
            }
        }

        fn make_batch(
            schema: Arc<Schema>,
            start_id: u32,
            vectors: Arc<FixedSizeListArray>,
        ) -> RecordBatch {
            let columns: Vec<ArrayRef> = vec![
                Arc::new(UInt32Array::from_iter_values(
                    start_id..start_id + ROWS as u32,
                )) as ArrayRef,
                vectors as ArrayRef,
            ];
            RecordBatch::try_new(schema, columns).unwrap()
        }

        let test_dir = TempStrDir::default();
        let test_uri = test_dir.as_str();
        let vector_type = DataType::FixedSizeList(
            Arc::new(Field::new("item", DataType::Float32, true)),
            DIM as i32,
        );
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::UInt32, false),
            Field::new("VECTOR", vector_type, true),
        ]));

        let initial_vectors = Arc::new(make_vectors(ROWS, DIM, false));
        let initial_batch = make_batch(schema.clone(), 0, initial_vectors);
        let batches = RecordBatchIterator::new(std::iter::once(Ok(initial_batch)), schema.clone());
        let mut dataset = Dataset::write(batches, test_uri, None).await.unwrap();

        let params = VectorIndexParams::with_ivf_pq_params(
            MetricType::L2,
            IvfBuildParams::new(2),
            PQBuildParams {
                num_sub_vectors: 2,
                ..Default::default()
            },
        );
        dataset
            .create_index(&["VECTOR"], IndexType::Vector, None, &params, true)
            .await
            .unwrap();

        let appended_vectors = Arc::new(make_vectors(ROWS, DIM, true));
        let query = appended_vectors.value(5);
        let appended_batch = make_batch(schema.clone(), ROWS as u32, appended_vectors);
        let batches = RecordBatchIterator::new(std::iter::once(Ok(appended_batch)), schema);
        dataset.append(batches, None).await.unwrap();

        let index_name = dataset.load_indices().await.unwrap()[0].name.clone();
        assert!(
            !dataset
                .unindexed_fragments(&index_name)
                .await
                .unwrap()
                .is_empty()
        );

        dataset
            .optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();

        let dataset = DatasetBuilder::from_uri(test_uri).load().await.unwrap();
        assert!(
            dataset
                .unindexed_fragments(&index_name)
                .await
                .unwrap()
                .is_empty()
        );

        let mut scanner = dataset.scan();
        scanner
            .nearest("VECTOR", query.as_primitive::<Float32Type>(), 10)
            .unwrap();
        let results = scanner.try_into_batch().await.unwrap();
        assert_eq!(
            results.num_rows(),
            10,
            "expected the requested k=10 nearest-neighbor results"
        );
    }

    /// Regression: a second `OptimizeOptions::append()` call on a steady-state
    /// vector index used to fall through to `optimize_vector_indices` and write
    /// a new UUID directory + manifest even though nothing had changed. The
    /// no-op gate inside `merge_indices_with_unindexed_frags` should bail out
    /// once `select_steady_state_rebalance` returns `None`.
    #[tokio::test]
    async fn test_optimize_indices_append_is_noop_on_steady_state() {
        const DIM: usize = 64;

        let test_dir = TempStrDir::default();
        let test_uri = test_dir.as_str();

        let schema = Arc::new(Schema::new(vec![Field::new(
            "vector",
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::Float32, true)),
                DIM as i32,
            ),
            true,
        )]));
        let make_batch = || {
            let arr = Arc::new(
                FixedSizeListArray::try_new_from_values(
                    generate_random_array(1000 * DIM),
                    DIM as i32,
                )
                .unwrap(),
            );
            RecordBatch::try_new(schema.clone(), vec![arr]).unwrap()
        };

        let batches =
            RecordBatchIterator::new(vec![make_batch()].into_iter().map(Ok), schema.clone());
        let mut dataset = Dataset::write(batches, test_uri, None).await.unwrap();

        // num_partitions = 1 so the auto-rebalance heuristic has no join/split
        // candidate after the initial build — keeps this test focused on the
        // append-no-op behavior rather than the rebalance path.
        let params = VectorIndexParams::with_ivf_pq_params(
            MetricType::L2,
            IvfBuildParams::new(1),
            PQBuildParams {
                num_sub_vectors: 2,
                ..Default::default()
            },
        );
        dataset
            .create_index(&["vector"], IndexType::Vector, None, &params, true)
            .await
            .unwrap();

        let batches =
            RecordBatchIterator::new(vec![make_batch()].into_iter().map(Ok), schema.clone());
        dataset.append(batches, None).await.unwrap();

        // First append: writes the new fragment into a reference-compatible delta segment.
        dataset
            .optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();
        let dataset = DatasetBuilder::from_uri(test_uri).load().await.unwrap();
        let version_before = dataset.version().version;
        let object_store = dataset.table_state.object_store.as_ref();
        let dirs_before = object_store
            .read_dir(dataset.indices_dir())
            .await
            .unwrap()
            .into_iter()
            .collect::<std::collections::HashSet<_>>();

        // Second append: nothing changed since the previous call. Must not
        // bump the manifest version or add a new UUID directory.
        let mut dataset = DatasetBuilder::from_uri(test_uri).load().await.unwrap();
        dataset
            .optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();
        let dataset = DatasetBuilder::from_uri(test_uri).load().await.unwrap();
        let dirs_after = object_store
            .read_dir(dataset.indices_dir())
            .await
            .unwrap()
            .into_iter()
            .collect::<std::collections::HashSet<_>>();

        assert_eq!(
            dataset.version().version,
            version_before,
            "second optimize_indices(append()) bumped the dataset version"
        );
        assert_eq!(
            dirs_after, dirs_before,
            "second optimize_indices(append()) created a new index directory"
        );
    }

    #[rstest]
    #[tokio::test]
    async fn test_query_delta_indices(
        #[values(
            VectorIndexParams::ivf_pq(2, 4, 2, MetricType::L2, 2),
            VectorIndexParams::ivf_rq(2, 1, MetricType::L2),
            VectorIndexParams::ivf_hnsw(
                MetricType::L2,
                IvfBuildParams::new(2),
                HnswBuildParams {
                    max_level: 2,
                    m: 4,
                    ef_construction: 16,
                    prefetch_distance: Some(1),
                }
            ),
            VectorIndexParams::with_ivf_hnsw_pq_params(
                MetricType::L2,
                IvfBuildParams {
                    num_partitions: Some(2),
                    max_iters: 2,
                    sample_rate: 2,
                    ..Default::default()
                },
                HnswBuildParams {
                    max_level: 2,
                    m: 4,
                    ef_construction: 16,
                    prefetch_distance: Some(1),
                },
                PQBuildParams {
                    num_sub_vectors: 2,
                    num_bits: 4,
                    max_iters: 2,
                    sample_rate: 2,
                    ..Default::default()
                }
            ),
            VectorIndexParams::with_ivf_hnsw_sq_params(
                MetricType::L2,
                IvfBuildParams::new(2),
                HnswBuildParams {
                    max_level: 2,
                    m: 4,
                    ef_construction: 16,
                    prefetch_distance: Some(1),
                },
                SQBuildParams::default()
            )
        )]
        index_params: VectorIndexParams,
    ) {
        const DIM: usize = 8;
        const INITIAL_ROWS: usize = 64;
        const APPENDED_ROWS: usize = 16;

        let test_dir = TempStrDir::default();
        let test_uri = test_dir.as_str();

        let vectors = generate_random_array_with_seed::<Float32Type>(INITIAL_ROWS * DIM, [42; 32]);

        let schema = Arc::new(Schema::new(vec![
            Field::new(
                "vector",
                DataType::FixedSizeList(
                    Arc::new(Field::new("item", DataType::Float32, true)),
                    DIM as i32,
                ),
                true,
            ),
            Field::new("id", DataType::UInt32, false),
        ]));
        let array = Arc::new(FixedSizeListArray::try_new_from_values(vectors, DIM as i32).unwrap());
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                array.clone(),
                Arc::new(UInt32Array::from_iter_values(0..INITIAL_ROWS as u32)),
            ],
        )
        .unwrap();

        let batches = RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema.clone());
        let mut dataset = Dataset::write(batches, test_uri, None).await.unwrap();
        dataset
            .create_index(&["vector"], IndexType::Vector, None, &index_params, true)
            .await
            .unwrap();
        let stats: serde_json::Value =
            serde_json::from_str(&dataset.index_statistics("vector_idx").await.unwrap()).unwrap();
        assert_eq!(stats["num_indices"], 1);
        assert_eq!(stats["num_indexed_fragments"], 1);
        assert_eq!(stats["num_unindexed_fragments"], 0);

        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(array.slice(0, APPENDED_ROWS)),
                Arc::new(UInt32Array::from_iter_values(
                    INITIAL_ROWS as u32..(INITIAL_ROWS + APPENDED_ROWS) as u32,
                )),
            ],
        )
        .unwrap();

        let batches = RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema.clone());
        dataset.append(batches, None).await.unwrap();
        let appended_fragment_id = dataset.get_fragments().last().unwrap().id() as u32;
        let stats: serde_json::Value =
            serde_json::from_str(&dataset.index_statistics("vector_idx").await.unwrap()).unwrap();
        assert_eq!(stats["num_indices"], 1);
        assert_eq!(stats["num_indexed_fragments"], 1);
        assert_eq!(stats["num_unindexed_fragments"], 1);

        dataset
            .optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();
        let mut dataset = DatasetBuilder::from_uri(test_uri).load().await.unwrap();
        let stats: serde_json::Value =
            serde_json::from_str(&dataset.index_statistics("vector_idx").await.unwrap()).unwrap();
        assert_eq!(stats["num_indices"], 2);
        assert_eq!(stats["num_indexed_fragments"], 2);
        assert_eq!(stats["num_unindexed_fragments"], 0);
        let appended_segments = dataset.load_indices_by_name("vector_idx").await.unwrap();
        let expected_version = crate::index::vector::vector_index_version_for(
            &dataset,
            index_params.index_type(),
            &index_params,
        ) as i32;
        assert!(
            appended_segments
                .iter()
                .all(|segment| segment.index_version == expected_version),
            "append must preserve the storage type's index version"
        );
        let logical_index = dataset
            .open_logical_vector_index("vector", "vector_idx")
            .await
            .unwrap();
        assert_eq!(logical_index.num_segments(), 2);
        assert_eq!(
            logical_index
                .num_rows_per_segment()
                .into_iter()
                .map(|(_, num_rows)| num_rows)
                .sum::<u64>(),
            (INITIAL_ROWS + APPENDED_ROWS) as u64
        );
        if matches!(
            index_params.index_type(),
            IndexType::IvfHnswFlat | IndexType::IvfHnswPq | IndexType::IvfHnswSq
        ) {
            let hnsw_params = logical_index
                .iter()
                .map(|(_, index)| index.statistics().unwrap()["sub_index"]["params"].clone())
                .collect::<Vec<_>>();
            assert!(
                hnsw_params.iter().all(|params| params == &hnsw_params[0]),
                "append must preserve the reference segment's HNSW build parameters: {hnsw_params:?}"
            );
        }

        let mut fanout_scanner = dataset.scan();
        fanout_scanner
            .project(&["id"])
            .unwrap()
            .nearest("vector", array.value(0).as_primitive::<Float32Type>(), 2)
            .unwrap()
            .minimum_nprobes(2)
            .maximum_nprobes(2)
            .refine(1);
        let fanout_plan = fanout_scanner.explain_plan(true).await.unwrap();
        assert!(
            fanout_plan.contains("ANNSubIndex: name=vector_idx, k=2, deltas=2"),
            "logical vector query must fan out across both physical segments, plan was:\n{fanout_plan}"
        );
        let results = fanout_scanner.try_into_batch().await.unwrap();
        assert_eq!(results.num_rows(), 2);

        for segment in &appended_segments {
            let fragment_bitmap = segment
                .fragment_bitmap
                .as_ref()
                .expect("vector segment must record fragment coverage");
            let expected_appended_row = fragment_bitmap.contains(appended_fragment_id);
            let mut segment_scanner = dataset.scan();
            segment_scanner
                .project(&["id"])
                .unwrap()
                .nearest("vector", array.value(0).as_primitive::<Float32Type>(), 1)
                .unwrap()
                .minimum_nprobes(2)
                .maximum_nprobes(2)
                .refine(1)
                .with_index_segments(vec![segment.uuid])
                .unwrap();
            let segment_result = segment_scanner.try_into_batch().await.unwrap();
            assert_eq!(segment_result.num_rows(), 1);
            let id = segment_result["id"].as_primitive::<UInt32Type>().value(0);
            assert_eq!(
                id >= INITIAL_ROWS as u32,
                expected_appended_row,
                "segment {} returned row {id} outside its fragment coverage {:?}",
                segment.uuid,
                fragment_bitmap
            );
        }

        dataset
            .optimize_indices(&OptimizeOptions::merge(2))
            .await
            .unwrap();
        let merged = dataset.load_indices_by_name("vector_idx").await.unwrap();
        assert_eq!(
            merged.len(),
            1,
            "the reference-compatible append segment must merge with its source"
        );
        assert_eq!(
            merged[0].index_version, expected_version,
            "merge must preserve the storage type's index version"
        );
        assert_eq!(
            merged[0].fragment_bitmap.as_ref().unwrap(),
            dataset.table_state.fragment_bitmap.as_ref(),
            "the compatible merge must preserve exact fragment coverage"
        );
    }

    #[tokio::test]
    async fn test_merge_indices_after_merge_insert() {
        let test_dir = TempStrDir::default();
        let test_uri = test_dir.as_str();

        // Create initial dataset using lance_datagen
        let mut dataset = lance_datagen::gen_batch()
            .col("id", array::step::<UInt32Type>())
            .col("value", array::cycle_utf8_literals(&["a", "b", "c"]))
            .col(
                "vector",
                array::rand_vec::<Float32Type>(Dimension::from(64)),
            )
            .into_dataset_with_params(
                test_uri,
                FragmentCount(1),
                FragmentRowCount(1000),
                Some(WriteParams {
                    max_rows_per_file: 1000,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();

        // Create initial index
        let ivf_params = IvfBuildParams::new(2);
        let pq_params = PQBuildParams {
            num_sub_vectors: 2,
            ..Default::default()
        };
        let params = VectorIndexParams::with_ivf_pq_params(MetricType::L2, ivf_params, pq_params);

        dataset
            .create_index(&["vector"], IndexType::Vector, None, &params, true)
            .await
            .unwrap();

        // Load initial index metadata
        let initial_indices = dataset.load_indices().await.unwrap();
        assert_eq!(initial_indices.len(), 1);
        let index_name = initial_indices[0].name.clone();

        // Prepare new data for merge insert (updates to existing rows)
        let new_batch = lance_datagen::gen_batch()
            .col("id", array::step_custom::<UInt32Type>(500, 1)) // IDs 500-999
            .col("value", array::cycle_utf8_literals(&["d", "e", "f"])) // Different values
            .col(
                "vector",
                array::rand_vec::<Float32Type>(Dimension::from(64)),
            )
            .into_batch_rows(RowCount::from(500))
            .unwrap();

        // Record the maximum fragment ID before merge insert
        let max_fragment_id_before = dataset.manifest.max_fragment_id().unwrap_or(0);

        // Execute merge insert operation
        let merge_job =
            MergeInsertBuilder::try_new(Arc::new(dataset.clone()), vec!["id".to_string()])
                .unwrap()
                .when_matched(WhenMatched::UpdateAll)
                .when_not_matched(WhenNotMatched::InsertAll)
                .try_build()
                .unwrap();

        let schema = new_batch.schema();
        let new_reader = Box::new(RecordBatchIterator::new([Ok(new_batch)], schema.clone()));
        let new_stream = reader_to_stream(new_reader);
        let (updated_dataset, merge_stats) = merge_job.execute(new_stream).await.unwrap();

        // Check merge stats
        assert_eq!(merge_stats.num_updated_rows, 500); // Updates for rows 500-999
        assert_eq!(merge_stats.num_inserted_rows, 0); // No new inserts in this case

        // Get the newly added fragments by comparing fragment IDs
        let unindexed_fragments: Vec<Fragment> = updated_dataset
            .get_fragments()
            .into_iter()
            .filter(|f| f.id() as u64 > max_fragment_id_before)
            .map(|f| f.metadata().clone())
            .collect();

        // Now run merge with known unindexed fragments
        let old_indices = updated_dataset
            .load_indices_by_name(&index_name)
            .await
            .unwrap();
        let old_indices_refs: Vec<&IndexMetadata> = old_indices.iter().collect();

        let merge_result = merge_indices_with_unindexed_frags(
            updated_dataset.clone(),
            &old_indices_refs,
            &unindexed_fragments,
            &OptimizeOptions::merge(old_indices.len()),
        )
        .await
        .unwrap();

        assert!(merge_result.is_some());
        let merge_result = merge_result.unwrap();

        // Verify that the new index covers all fragments
        let new_fragment_bitmap = &merge_result.new_fragment_bitmap;

        // Check that unindexed fragments are now included
        for fragment in &unindexed_fragments {
            assert!(new_fragment_bitmap.contains(fragment.id as u32));
        }

        // Check that old indexed fragments are still included
        // All fragments with ID <= max_fragment_id_before should be included
        for frag_id in 0..=max_fragment_id_before as u32 {
            assert!(new_fragment_bitmap.contains(frag_id));
        }

        // Verify the index can be used for search
        let dataset = DatasetBuilder::from_uri(test_uri).load().await.unwrap();
        let indices = dataset.load_indices().await.unwrap();

        // There should still be indices (old one might be kept plus new one)
        assert!(!indices.is_empty());

        // Test that search works by querying for nearest neighbors
        let query_batch = lance_datagen::gen_batch()
            .col("query", array::rand_vec::<Float32Type>(Dimension::from(64)))
            .into_batch_rows(RowCount::from(1))
            .unwrap();

        let q = query_batch.column(0).as_fixed_size_list();
        let mut scanner = dataset.scan();
        scanner
            .nearest("vector", q.value(0).as_primitive::<Float32Type>(), 10)
            .unwrap();
        let results = scanner
            .try_into_stream()
            .await
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        assert_eq!(results[0].num_rows(), 10);
    }

    #[tokio::test]
    async fn test_vector_merge_drops_deleted_fragment_from_stored_coverage() {
        let fragment = |id| {
            lance_datagen::gen_batch()
                .col("id", array::fill::<UInt32Type>(id))
                .col(
                    "vector",
                    array::cycle_vec(array::fill::<Float32Type>(id as f32), 4.into()),
                )
                .into_reader_rows(1.into(), 1.into())
        };
        let mut dataset = Dataset::write(fragment(0), "memory://", None)
            .await
            .unwrap();
        dataset
            .create_index(
                &["vector"],
                IndexType::Vector,
                None,
                &VectorIndexParams::ivf_flat(1, MetricType::L2),
                true,
            )
            .await
            .unwrap();

        for id in [1, 2] {
            dataset.append(fragment(id), None).await.unwrap();
            dataset
                .optimize_indices(&OptimizeOptions::append())
                .await
                .unwrap();
            if id == 2 {
                // The first merge covered both 0 and 1, so its segment survives deletion.
                dataset.delete("id = 0").await.unwrap();
            }
            dataset
                .optimize_indices(&OptimizeOptions::merge(2))
                .await
                .unwrap();
        }

        let stored = crate::index::loading::load_all_indices(&dataset)
            .await
            .unwrap();
        assert_eq!(stored.len(), 1);
        assert_eq!(
            stored[0].fragment_bitmap.as_ref(),
            Some(&RoaringBitmap::from_iter([1, 2]))
        );
        let result = dataset
            .scan()
            .project(&["id"])
            .unwrap()
            .nearest("vector", &Float32Array::from(vec![0.0; 4]), 2)
            .unwrap()
            .fast_search()
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(result["id"].as_primitive::<UInt32Type>().values(), &[1, 2]);
    }

    #[tokio::test]
    async fn test_legacy_vector_merge_keeps_deleted_fragment_with_stored_postings() {
        let dir = copy_test_data_to_tmp("v0.21.0/bad_index_fragment_bitmap").unwrap();
        let mut dataset = Dataset::open(&dir.path_str()).await.unwrap();
        // Migrate the overlapping bitmaps written by 0.21 before merging the two deltas.
        dataset.index_statistics("vector_idx").await.unwrap();
        dataset.checkout_latest().await.unwrap();
        dataset
            .optimize_indices(&OptimizeOptions::merge(2))
            .await
            .unwrap();
        dataset
            .delete(&format!("_rowid < {}", RowAddress::FRAGMENT_SIZE))
            .await
            .unwrap();
        assert_eq!(
            dataset.table_state.fragment_bitmap.as_ref(),
            &RoaringBitmap::from_iter([1])
        );
        let before = dataset.load_indices_by_name("vector_idx").await.unwrap();
        dataset
            .optimize_indices(&OptimizeOptions::merge(1))
            .await
            .unwrap();
        let after = dataset.load_indices_by_name("vector_idx").await.unwrap();
        assert_eq!(after.len(), 1);
        assert_ne!(after[0].uuid, before[0].uuid);
        assert_eq!(
            after[0].fragment_bitmap.as_ref(),
            Some(&RoaringBitmap::from_iter([0, 1]))
        );
    }

    #[tokio::test]
    async fn test_vector_merge_filters_stable_row_id_replacements() {
        const DIMENSION: usize = 4;

        let test_dir = TempStrDir::default();
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new(
                "vector",
                DataType::FixedSizeList(
                    Arc::new(Field::new("item", DataType::Float32, true)),
                    DIMENSION as i32,
                ),
                false,
            ),
        ]));
        let initial_values = (0..40)
            .flat_map(|row| [if row < 20 { 1.0 } else { 0.0 }; DIMENSION])
            .collect::<Vec<_>>();
        let initial = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from_iter_values(0..40)),
                Arc::new(
                    FixedSizeListArray::try_new_from_values(
                        arrow_array::Float32Array::from(initial_values),
                        DIMENSION as i32,
                    )
                    .unwrap(),
                ),
            ],
        )
        .unwrap();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(initial)], schema.clone()),
            test_dir.as_str(),
            Some(WriteParams {
                enable_stable_row_ids: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        dataset
            .create_index(
                &["vector"],
                IndexType::Vector,
                Some("vector_idx".to_string()),
                &VectorIndexParams::ivf_flat(1, MetricType::L2),
                true,
            )
            .await
            .unwrap();

        let replacements = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from_iter_values(20..40)),
                Arc::new(
                    FixedSizeListArray::try_new_from_values(
                        arrow_array::Float32Array::from(vec![10.0; 20 * DIMENSION]),
                        DIMENSION as i32,
                    )
                    .unwrap(),
                ),
            ],
        )
        .unwrap();
        let merge_job = MergeInsertBuilder::try_new(Arc::new(dataset), vec!["id".to_string()])
            .unwrap()
            .when_matched(WhenMatched::UpdateAll)
            .try_build()
            .unwrap();
        let (dataset, stats) = merge_job
            .execute(reader_to_stream(Box::new(RecordBatchIterator::new(
                [Ok(replacements)],
                schema,
            ))))
            .await
            .unwrap();
        assert_eq!(stats.num_updated_rows, 20);

        let mut dataset = dataset.as_ref().clone();
        dataset
            .optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();
        assert_eq!(
            dataset
                .load_indices_by_name("vector_idx")
                .await
                .unwrap()
                .len(),
            2
        );
        dataset
            .optimize_indices(&OptimizeOptions::merge(2))
            .await
            .unwrap();

        let logical_index = dataset
            .open_logical_vector_index("vector", "vector_idx")
            .await
            .unwrap();
        assert_eq!(logical_index.num_segments(), 1);
        assert_eq!(
            logical_index
                .num_rows_per_segment()
                .into_iter()
                .map(|(_, rows)| rows)
                .sum::<u64>(),
            40,
            "the merged index must contain one current copy of every stable row id"
        );

        let query = arrow_array::Float32Array::from(vec![0.0; DIMENSION]);
        let result = dataset
            .scan()
            .project(&["id"])
            .unwrap()
            .nearest("vector", &query, 5)
            .unwrap()
            .minimum_nprobes(1)
            .maximum_nprobes(1)
            .try_into_batch()
            .await
            .unwrap();
        let ids = result["id"].as_primitive::<arrow::datatypes::Int32Type>();
        assert!(
            ids.values().iter().all(|id| *id < 20),
            "stale pre-update vectors must not survive the optimize merge: {ids:?}"
        );
    }

    #[tokio::test]
    async fn test_merge_indices_with_unindexed_frags_vector_subset() {
        const DIM: usize = 64;
        const TOTAL: usize = 1000;

        let test_dir = TempStrDir::default();
        let test_uri = test_dir.as_str();

        let vectors = generate_random_array(TOTAL * DIM);
        let schema = Arc::new(Schema::new(vec![
            Field::new(
                "vector",
                DataType::FixedSizeList(
                    Arc::new(Field::new("item", DataType::Float32, true)),
                    DIM as i32,
                ),
                true,
            ),
            Field::new("id", DataType::UInt32, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(FixedSizeListArray::try_new_from_values(vectors, DIM as i32).unwrap()),
                Arc::new(UInt32Array::from_iter_values(0..TOTAL as u32)),
            ],
        )
        .unwrap();
        let batches = RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema.clone());
        let mut dataset = Dataset::write(batches, test_uri, None).await.unwrap();
        let index_params = VectorIndexParams::ivf_pq(2, 8, 4, MetricType::L2, 2);
        dataset
            .create_index(&["vector"], IndexType::Vector, None, &index_params, true)
            .await
            .unwrap();

        let next_batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(
                    FixedSizeListArray::try_new_from_values(
                        generate_random_array(TOTAL * DIM),
                        DIM as i32,
                    )
                    .unwrap(),
                ),
                Arc::new(UInt32Array::from_iter_values(
                    TOTAL as u32..(TOTAL * 2) as u32,
                )),
            ],
        )
        .unwrap();
        let batches = RecordBatchIterator::new(vec![next_batch].into_iter().map(Ok), schema);
        dataset.append(batches, None).await.unwrap();
        dataset
            .optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();

        let indices = dataset.load_indices_by_name("vector_idx").await.unwrap();
        assert_eq!(indices.len(), 2);
        let subset = vec![&indices[1]];
        let merge_result = merge_indices_with_unindexed_frags(
            Arc::new(dataset),
            &subset,
            &[],
            &OptimizeOptions::merge(1),
        )
        .await
        .unwrap();

        assert!(
            merge_result.is_some(),
            "subset merges should respect the caller-provided indices"
        );
    }

    #[tokio::test]
    async fn test_optimize_btree_multi_segment_optimize_default() {
        async fn query_id_count(dataset: &Dataset, id: &str) -> usize {
            dataset
                .scan()
                .filter(&format!("id = '{}'", id))
                .unwrap()
                .project(&["id"])
                .unwrap()
                .try_into_batch()
                .await
                .unwrap()
                .num_rows()
        }

        let test_dir = TempStrDir::default();
        let test_uri = test_dir.as_str();

        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Utf8, false)]));
        let make_batch = |start: i32, end: i32| {
            let ids = StringArray::from_iter_values((start..end).map(|i| format!("song-{i}")));
            RecordBatch::try_new(schema.clone(), vec![Arc::new(ids)]).unwrap()
        };

        // Three fragments of 64 rows each; each commits as its own BTree
        // segment so optimize sees a multi-segment scalar logical index.
        let reader = RecordBatchIterator::new(
            vec![
                Ok(make_batch(0, 64)),
                Ok(make_batch(64, 128)),
                Ok(make_batch(128, 192)),
            ],
            schema.clone(),
        );
        let mut dataset = Dataset::write(
            reader,
            test_uri,
            Some(WriteParams {
                max_rows_per_file: 64,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        let params = ScalarIndexParams::for_builtin(lance_index::scalar::BuiltinIndexType::BTree);
        let fragments = dataset.get_fragments();
        assert_eq!(fragments.len(), 3);

        let mut staged_segments = Vec::new();
        for fragment in &fragments {
            let segment = crate::index::create::CreateIndexBuilder::new(
                &mut dataset,
                &["id"],
                IndexType::BTree,
                &params,
            )
            .name("id_idx".into())
            .fragments(vec![fragment.id() as u32])
            .execute_uncommitted()
            .await
            .unwrap();
            staged_segments.push(segment);
        }
        dataset
            .commit_existing_index_segments("id_idx", "id", staged_segments)
            .await
            .unwrap();
        assert_eq!(
            dataset.load_indices_by_name("id_idx").await.unwrap().len(),
            3
        );

        let appended = RecordBatchIterator::new(vec![Ok(make_batch(192, 256))], schema.clone());
        let mut dataset = Dataset::write(
            appended,
            test_uri,
            Some(WriteParams {
                max_rows_per_file: 64,
                mode: WriteMode::Append,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        assert_eq!(dataset.get_fragments().len(), 4);

        dataset
            .optimize_indices(&OptimizeOptions::default())
            .await
            .unwrap();

        // Reload from disk to ensure we're reading committed manifest state.
        let dataset = DatasetBuilder::from_uri(test_uri).load().await.unwrap();

        // Each of these IDs lives in a distinct old segment / fragment.
        // song-10 lives in fragment 0, song-80 in fragment 1, song-160 in
        // fragment 2, and song-200 in the appended fragment. After optimize
        // every row must still be reachable through the logical index,
        // regardless of which segment absorbed the new data.
        for id in ["song-10", "song-80", "song-160", "song-200"] {
            assert_eq!(
                query_id_count(&dataset, id).await,
                1,
                "expected exactly one row for {id} after multi-segment optimize"
            );
        }

        // `OptimizeOptions::default()` (= num_indices_to_merge: None) merges
        // the newest segment with the unindexed fragment, like the
        // inverted/vector default. The three old segments minus the merged one
        // plus the new delta means three segments remain, and together they
        // must still cover every dataset fragment without overlap.
        let segments_after = dataset.load_indices_by_name("id_idx").await.unwrap();
        assert_eq!(
            segments_after.len(),
            3,
            "default optimize must merge one delta, not all segments, got {segments_after:?}"
        );
        let mut covered = RoaringBitmap::new();
        for segment in &segments_after {
            let bitmap = segment
                .fragment_bitmap
                .as_ref()
                .expect("each segment should carry fragment coverage");
            assert!(
                covered.is_disjoint(bitmap),
                "post-optimize segments must not overlap, got {segments_after:?}"
            );
            covered |= bitmap;
        }
        let mut expected = RoaringBitmap::new();
        for frag in dataset.get_fragments() {
            expected.insert(frag.id() as u32);
        }
        assert_eq!(
            covered, expected,
            "post-optimize segments should cover every dataset fragment"
        );
    }

    #[tokio::test]
    async fn test_optimize_fmindex_default_merges_old_and_new_rows() {
        let test_dir = TempStrDir::default();
        let test_uri = test_dir.as_str();

        let schema = Arc::new(Schema::new(vec![Field::new("text", DataType::Utf8, false)]));
        let make_batch = |values: &[&str]| {
            RecordBatch::try_new(
                schema.clone(),
                vec![Arc::new(StringArray::from_iter_values(
                    values.iter().copied(),
                ))],
            )
            .unwrap()
        };

        let reader = RecordBatchIterator::new(
            vec![Ok(make_batch(&["old alpha needle", "old beta"]))],
            schema.clone(),
        );
        let mut dataset = Dataset::write(
            reader,
            test_uri,
            Some(WriteParams {
                enable_stable_row_ids: true,
                max_rows_per_file: 2,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        let params = ScalarIndexParams::for_builtin(BuiltinIndexType::Fm);
        dataset
            .create_index(
                &["text"],
                IndexType::Fm,
                Some("text_fmindex".to_string()),
                &params,
                true,
            )
            .await
            .unwrap();

        let appended = RecordBatchIterator::new(
            vec![Ok(make_batch(&["new gamma needle", "new delta"]))],
            schema.clone(),
        );
        dataset.append(appended, None).await.unwrap();

        assert!(
            !dataset
                .unindexed_fragments("text_fmindex")
                .await
                .unwrap()
                .is_empty()
        );

        let indexed_files = indexed_data_files(&dataset, "text_fmindex").await;
        dataset
            .optimize_indices(&OptimizeOptions::default())
            .await
            .unwrap();
        assert_merged_not_rebuilt(&dataset, "text_fmindex", &indexed_files).await;

        let dataset = DatasetBuilder::from_uri(test_uri).load().await.unwrap();
        assert!(
            dataset
                .unindexed_fragments("text_fmindex")
                .await
                .unwrap()
                .is_empty()
        );

        let committed = dataset.load_indices_by_name("text_fmindex").await.unwrap();
        assert_eq!(committed.len(), 1);
        assert_eq!(
            committed[0]
                .fragment_bitmap
                .as_ref()
                .expect("FMIndex segment should carry fragment coverage")
                .len(),
            2
        );

        let logical = crate::index::scalar_logical::open_named_scalar_index(
            &dataset,
            "text",
            "text_fmindex",
            &NoOpMetricsCollector,
        )
        .await
        .unwrap();

        for (pattern, expected) in [("old alpha", 1), ("new gamma", 1), ("needle", 2)] {
            let query = TextQuery::StringContains(pattern.to_string());
            let result = logical.search(&query, &NoOpMetricsCollector).await.unwrap();
            let row_addrs = match (pattern, result) {
                ("old alpha" | "new gamma", SearchResult::AtMost(row_addrs)) => row_addrs,
                ("needle", SearchResult::Exact(row_addrs)) => row_addrs,
                (_, other) => panic!("unexpected result for {pattern}: {other:?}"),
            };
            let count = row_addrs.true_rows().row_addrs().unwrap().count();
            assert_eq!(
                count, expected,
                "expected {expected} matches for {pattern}, got {count}"
            );
        }
    }

    #[tokio::test]
    async fn test_optimize_ngram_merge_remaps_deferred_compaction() {
        let test_dir = TempStrDir::default();
        let test_uri = test_dir.as_str();
        let schema = Arc::new(Schema::new(vec![Field::new("text", DataType::Utf8, true)]));
        let make_batch = |values: &[&str]| {
            RecordBatch::try_new(
                schema.clone(),
                vec![Arc::new(StringArray::from_iter_values(
                    values.iter().copied(),
                ))],
            )
            .unwrap()
        };
        let reader = RecordBatchIterator::new(
            vec![
                Ok(make_batch(&["alpha needle", "beta needle"])),
                Ok(make_batch(&["gamma needle", "delta needle"])),
            ],
            schema.clone(),
        );
        let mut dataset = Dataset::write(
            reader,
            test_uri,
            Some(WriteParams {
                max_rows_per_file: 2,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        dataset
            .create_index(
                &["text"],
                IndexType::NGram,
                Some("text_ngram".into()),
                &ScalarIndexParams::for_builtin(BuiltinIndexType::NGram),
                false,
            )
            .await
            .unwrap();

        let metrics = compact_files(
            &mut dataset,
            CompactionOptions {
                target_rows_per_fragment: 10,
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        assert!(metrics.fragments_removed > 0 && metrics.fragments_added > 0);

        let appended =
            RecordBatchIterator::new(vec![Ok(make_batch(&["epsilon needle"]))], schema.clone());
        let mut dataset = Dataset::write(
            appended,
            test_uri,
            Some(WriteParams {
                max_rows_per_file: 2,
                mode: WriteMode::Append,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        dataset
            .optimize_indices(&OptimizeOptions::merge(1))
            .await
            .unwrap();

        let dataset = DatasetBuilder::from_uri(test_uri).load().await.unwrap();
        let logical = crate::index::scalar_logical::open_named_scalar_index(
            &dataset,
            "text",
            "text_ngram",
            &NoOpMetricsCollector,
        )
        .await
        .unwrap();
        let result = logical
            .search(
                &TextQuery::StringContains("needle".to_string()),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap();
        let row_addrs = match result {
            SearchResult::AtMost(row_addrs) => row_addrs,
            other => panic!("expected AtMost result from ngram, got {other:?}"),
        };
        assert_eq!(row_addrs.true_rows().row_addrs().unwrap().count(), 5);
    }

    #[tokio::test]
    async fn test_optimize_btree_optimize_append() {
        async fn query_id_count(dataset: &Dataset, id: &str) -> usize {
            dataset
                .scan()
                .filter(&format!("id = '{}'", id))
                .unwrap()
                .project(&["id"])
                .unwrap()
                .try_into_batch()
                .await
                .unwrap()
                .num_rows()
        }

        let test_dir = TempStrDir::default();
        let test_uri = test_dir.as_str();

        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Utf8, false)]));
        let make_batch = |start: i32, end: i32| {
            let ids = StringArray::from_iter_values((start..end).map(|i| format!("song-{i}")));
            RecordBatch::try_new(schema.clone(), vec![Arc::new(ids)]).unwrap()
        };

        // Start with two fragments + two committed BTree segments.
        let reader = RecordBatchIterator::new(
            vec![Ok(make_batch(0, 64)), Ok(make_batch(64, 128))],
            schema.clone(),
        );
        let mut dataset = Dataset::write(
            reader,
            test_uri,
            Some(WriteParams {
                max_rows_per_file: 64,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        let params = ScalarIndexParams::for_builtin(lance_index::scalar::BuiltinIndexType::BTree);
        let original_segment_uuids: Vec<_> = {
            let mut staged = Vec::new();
            for fragment in dataset.get_fragments() {
                let segment = crate::index::create::CreateIndexBuilder::new(
                    &mut dataset,
                    &["id"],
                    IndexType::BTree,
                    &params,
                )
                .name("id_idx".into())
                .fragments(vec![fragment.id() as u32])
                .execute_uncommitted()
                .await
                .unwrap();
                staged.push(segment);
            }
            let uuids = staged.iter().map(|s| s.uuid).collect::<Vec<_>>();
            dataset
                .commit_existing_index_segments("id_idx", "id", staged)
                .await
                .unwrap();
            uuids
        };
        assert_eq!(original_segment_uuids.len(), 2);

        // Append a third fragment, leave it unindexed, then run append-mode optimize.
        let appended = RecordBatchIterator::new(vec![Ok(make_batch(128, 192))], schema.clone());
        let mut dataset = Dataset::write(
            appended,
            test_uri,
            Some(WriteParams {
                max_rows_per_file: 64,
                mode: WriteMode::Append,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        dataset
            .optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();

        // Read fresh from disk to make sure we're inspecting committed state.
        let dataset = DatasetBuilder::from_uri(test_uri).load().await.unwrap();

        // append() must preserve every original old segment unchanged and add
        // exactly one new segment covering only the newly appended fragments.
        let committed = dataset.load_indices_by_name("id_idx").await.unwrap();
        let committed_uuids: std::collections::HashSet<_> =
            committed.iter().map(|idx| idx.uuid).collect();
        for original in &original_segment_uuids {
            assert!(
                committed_uuids.contains(original),
                "append() must not remove pre-existing segment {original}, \
                 but the committed UUIDs are {committed_uuids:?}"
            );
        }
        assert_eq!(
            committed.len(),
            original_segment_uuids.len() + 1,
            "append() should add exactly one new delta segment, got {committed:?}"
        );
        let new_segment = committed
            .iter()
            .find(|idx| !original_segment_uuids.contains(&idx.uuid))
            .expect("append() must add a new delta segment");
        let new_segment_frags: Vec<_> = new_segment
            .fragment_bitmap
            .as_ref()
            .unwrap()
            .iter()
            .collect();
        // The appended fragment should be the only one covered by the new delta;
        // old segments retain their own coverage.
        assert_eq!(new_segment_frags.len(), 1);

        // Sanity check: queries across all fragments still return their rows.
        for id in ["song-10", "song-100", "song-160"] {
            assert_eq!(query_id_count(&dataset, id).await, 1, "missing row {id}");
        }
    }

    /// A stray row-id-domain segment left beside a freshly built address-domain
    /// one is not just imprecise, it is wrong: `LogicalScalarIndex` takes the
    /// whole named index's result domain from its first segment alone, so the
    /// new segment's real addresses get treated as row ids wherever they land
    /// outside the old segment's row-id numbering, and those rows vanish from
    /// every query. `select_segments_to_merge` selects nothing in append mode
    /// (`num_indices_to_merge: Some(0)`), so without folding every remaining
    /// legacy segment into the rebuild regardless of what it selected, this is
    /// exactly what append-mode optimize would do under stable row ids.
    #[rstest]
    #[case::btree(IndexType::BTree, "id = '{}'")]
    #[case::ngram(IndexType::NGram, "contains(id, '{}')")]
    #[tokio::test]
    async fn test_optimize_append_rebuilds_stray_legacy_segment_with_stable_row_ids(
        #[case] index_type: IndexType,
        #[case] filter_template: &str,
    ) {
        let query_id_count = async |dataset: &Dataset, id: &str| -> usize {
            dataset
                .scan()
                .filter(&filter_template.replace("{}", id))
                .unwrap()
                .project(&["id"])
                .unwrap()
                .try_into_batch()
                .await
                .unwrap()
                .num_rows()
        };

        let test_dir = TempStrDir::default();
        let test_uri = test_dir.as_str();

        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Utf8, false)]));
        let make_batch = |start: i32, end: i32| {
            let ids = StringArray::from_iter_values((start..end).map(|i| format!("song-{i}")));
            RecordBatch::try_new(schema.clone(), vec![Arc::new(ids)]).unwrap()
        };

        // One fragment, one segment, built under stable row ids so row
        // ids and row addresses are already two independent numbering schemes.
        let reader = RecordBatchIterator::new(vec![Ok(make_batch(0, 64))], schema.clone());
        let mut dataset = Dataset::write(
            reader,
            test_uri,
            Some(WriteParams {
                max_rows_per_file: 64,
                enable_stable_row_ids: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        let params = ScalarIndexParams::for_builtin(index_type.try_into().unwrap());
        let original_fragment_id = dataset.get_fragments()[0].id() as u32;
        let segment = crate::index::create::CreateIndexBuilder::new(
            &mut dataset,
            &["id"],
            index_type,
            &params,
        )
        .name("id_idx".into())
        .fragments(vec![original_fragment_id])
        .execute_uncommitted()
        .await
        .unwrap();
        assert!(
            segment.results_are_row_addrs(),
            "a segment built by the current code is always address-domain"
        );

        // Relabel it as a pre-migration (row-id-domain) segment: index_version
        // is exactly how `results_are_row_addrs` tells the two apart, and real
        // legacy segments on disk differ from a fresh one only in that label
        // (each plugin's `load_index` derives domain purely from the version
        // its caller passes in, never from the file itself).
        let legacy_segment = crate::utils::test::as_legacy_row_id_segment(segment);
        dataset
            .commit_existing_index_segments("id_idx", "id", vec![legacy_segment])
            .await
            .unwrap();

        // Append a second fragment and leave it unindexed, then optimize in
        // append mode -- the scenario that selects zero old segments to merge.
        let appended = RecordBatchIterator::new(vec![Ok(make_batch(64, 128))], schema.clone());
        let mut dataset = Dataset::write(
            appended,
            test_uri,
            Some(WriteParams {
                max_rows_per_file: 64,
                mode: WriteMode::Append,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        dataset
            .optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();

        let dataset = DatasetBuilder::from_uri(test_uri).load().await.unwrap();

        // The stray legacy segment must not survive append-mode optimize: it
        // has to be folded into one consolidated, address-domain segment
        // rather than left beside the new delta.
        let committed = dataset.load_indices_by_name("id_idx").await.unwrap();
        assert_eq!(
            committed.len(),
            1,
            "the legacy segment must be rebuilt together with the new data, \
             not left beside it: {committed:?}"
        );
        assert!(
            committed[0].results_are_row_addrs(),
            "the rebuilt segment must be address-domain"
        );

        // Rows from both the original and the newly appended fragment must be
        // findable -- in particular rows only the new segment's data covers,
        // which a stray legacy segment reporting the wrong domain would drop.
        // (Each id is no other id's substring, so `contains` matches one row.)
        for id in ["song-63", "song-99", "song-127"] {
            assert_eq!(query_id_count(&dataset, id).await, 1, "missing row {id}");
        }
    }

    /// The same stray-legacy-segment gap for FTS, which reaches the rebuild
    /// decision through the separate Inverted dispatch path rather than the
    /// `update_criteria.requires_old_data` one the types above use.
    ///
    /// `select_segments_to_merge` picks nothing in append mode, so without
    /// `legacy_domain_mismatch` folding every remaining row-id-domain segment
    /// into the rebuild, optimize would try to leave the legacy segment beside
    /// a freshly built address-domain delta -- an index whose two segments
    /// disagree about what their stored identifiers mean.
    #[tokio::test]
    async fn test_optimize_append_rebuilds_stray_legacy_fts_segment_with_stable_row_ids() {
        let test_dir = TempStrDir::default();
        let test_uri = test_dir.as_str();
        let batch = |start: i32, end: i32| {
            let ids = Int32Array::from_iter_values(start..end);
            let bodies =
                StringArray::from_iter_values((start..end).map(|i| format!("common song{i}")));
            RecordBatch::try_new(
                Arc::new(Schema::new(vec![
                    Field::new("id", DataType::Int32, false),
                    Field::new("body", DataType::Utf8, false),
                ])),
                vec![Arc::new(ids), Arc::new(bodies)],
            )
            .unwrap()
        };

        let initial = batch(0, 8);
        let mut dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(initial.clone())], initial.schema()),
            test_uri,
            Some(WriteParams {
                max_rows_per_file: 8,
                enable_stable_row_ids: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let params = InvertedIndexParams::default().num_workers(1);
        let segment = crate::index::create::CreateIndexBuilder::new(
            &mut dataset,
            &["body"],
            IndexType::Inverted,
            &params,
        )
        .name("body_idx".into())
        .index_uuid(Uuid::new_v4())
        .execute_uncommitted()
        .await
        .unwrap();
        assert!(
            segment.results_are_row_addrs(),
            "a segment built by the current code is always address-domain"
        );

        // Relabel below `INVERTED_ROW_ADDR_DOMAIN_VERSION` so the index reads
        // as a pre-migration one, rewriting its docs files to name that
        // domain's identity column: FTS is the one type whose stored layout
        // differs between the domains, and a segment whose file and version
        // disagree is rejected at load. Its postings are still addresses,
        // which is what a dataset that enabled stable row ids after the index
        // was built would hold.
        let legacy_segment = crate::utils::test::as_legacy_row_id_fts_segment(&dataset, segment)
            .await
            .unwrap();
        dataset
            .commit_existing_index_segments("body_idx", "body", vec![legacy_segment])
            .await
            .unwrap();
        let legacy = dataset.load_indices_by_name("body_idx").await.unwrap();
        assert_eq!(legacy.len(), 1);
        assert!(!legacy[0].results_are_row_addrs());

        // A second fragment, left unindexed, then append-mode optimize: the
        // case that selects zero old segments to merge.
        let appended = batch(8, 16);
        let mut dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(appended.clone())], appended.schema()),
            test_uri,
            Some(WriteParams {
                max_rows_per_file: 8,
                mode: WriteMode::Append,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        dataset
            .optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();

        let dataset = DatasetBuilder::from_uri(test_uri).load().await.unwrap();
        let committed = dataset.load_indices_by_name("body_idx").await.unwrap();
        assert_eq!(
            committed.len(),
            1,
            "the legacy segment must be rebuilt with the new data, not left \
             beside it: {committed:?}"
        );
        assert!(
            committed[0].results_are_row_addrs(),
            "the rebuilt segment must be address-domain"
        );

        // Every row must still be findable, from both the original fragment
        // and the appended one.
        let mut scan = dataset.scan();
        scan.full_text_search(FullTextSearchQuery::new("common".to_owned()))
            .unwrap();
        assert_eq!(scan.count_rows().await.unwrap(), 16);
        for term in ["song0", "song7", "song8", "song15"] {
            let mut scan = dataset.scan();
            scan.full_text_search(FullTextSearchQuery::new(term.to_owned()))
                .unwrap();
            assert_eq!(scan.count_rows().await.unwrap(), 1, "missing {term}");
        }
    }

    /// A trailing merge window must also rebuild legacy segments outside it.
    /// Use a real pre-migration index: committing a mixture of row domains is
    /// rejected before optimization can run.
    #[tokio::test]
    async fn test_optimize_btree_merge_rebuilds_legacy_segment_outside_merge_window() {
        let dir = copy_test_data_to_tmp("v14.0.0-beta.15/stable_row_id_btree.lance").unwrap();
        let uri = dir.path_str();
        let mut dataset = Dataset::open(&uri).await.unwrap();
        assert!(dataset.manifest.uses_stable_row_ids());
        let legacy = dataset.load_indices_by_name("value_idx").await.unwrap();
        assert_eq!(legacy.len(), 2);
        assert!(legacy.iter().all(|index| !index.results_are_row_addrs()));

        let batch = arrow_array::record_batch!(("value", Int32, [Some(20), None])).unwrap();
        let schema = batch.schema();
        dataset
            .append(RecordBatchIterator::new([Ok(batch)], schema), None)
            .await
            .unwrap();
        assert_eq!(dataset.get_fragments().len(), 3);

        // One of the two legacy segments is outside this trailing window.
        // Both must join the rebuild before its address-domain result commits.
        dataset
            .optimize_indices(&OptimizeOptions::merge(1))
            .await
            .unwrap();

        let dataset = Dataset::open(&uri).await.unwrap();
        let committed = dataset.load_indices_by_name("value_idx").await.unwrap();
        assert_eq!(
            committed.len(),
            1,
            "the legacy segment outside the merge window must join the rebuild: {committed:?}"
        );
        assert!(committed[0].results_are_row_addrs());
        assert_eq!(committed[0].fragment_bitmap.as_ref().unwrap().len(), 3);

        // Check both original fragments and the appended rows, including NULLs.
        for (filter, expected) in [
            ("value = 1", 1),
            ("value = 9", 1),
            ("value = 20", 1),
            ("value IS NULL", 3),
        ] {
            for indexed in [false, true] {
                let mut scan = dataset.scan();
                scan.use_scalar_index(indexed).filter(filter).unwrap();
                assert_eq!(
                    scan.try_into_batch().await.unwrap().num_rows(),
                    expected,
                    "{filter}, indexed={indexed}"
                );
            }
        }
    }

    /// A pre-migration Bitmap segment stores row ids directly (version 0); this
    /// test relabels a freshly built segment's version to simulate one, the
    /// same trick `test_optimize_btree_merge_rebuilds_legacy_segment_outside_merge_window`
    /// used before a checked-in legacy fixture replaced it -- there is no such
    /// fixture for Bitmap. A segment built afterward for an untouched fragment
    /// is genuinely address-domain. Publishing just the new segment keeps the
    /// relabeled one covering the original fragments, exercising the same
    /// staged-commit path as the BTree case above, but for Bitmap: the
    /// manifest build's row-domain check must reject the mixed result rather
    /// than let the named index silently combine the two domains.
    #[tokio::test]
    async fn test_staged_bitmap_row_domains_reject_mixed_commit() {
        let test_dir = TempStrDir::default();
        let test_uri = test_dir.as_str();

        let schema = Arc::new(Schema::new(vec![Field::new(
            "value",
            DataType::Int32,
            false,
        )]));
        let make_batch = |values: std::ops::Range<i32>| -> RecordBatch {
            RecordBatch::try_new(
                schema.clone(),
                vec![Arc::new(Int32Array::from_iter_values(values))],
            )
            .unwrap()
        };

        let reader = RecordBatchIterator::new(
            vec![Ok(make_batch(0..2)), Ok(make_batch(2..4))],
            schema.clone(),
        );
        let mut dataset = Dataset::write(
            reader,
            test_uri,
            Some(WriteParams {
                max_rows_per_file: 2,
                enable_stable_row_ids: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        let params = ScalarIndexParams::for_builtin(lance_index::scalar::BuiltinIndexType::Bitmap);
        let legacy_segment = crate::index::create::CreateIndexBuilder::new(
            &mut dataset,
            &["value"],
            IndexType::Bitmap,
            &params,
        )
        .name("value_idx".into())
        .execute_uncommitted()
        .await
        .unwrap();
        assert!(legacy_segment.results_are_row_addrs());
        // Relabel as pre-migration row-id domain, simulating a segment built
        // before stable row ids were enabled for this dataset.
        let legacy_segment = crate::utils::test::as_legacy_row_id_segment(legacy_segment);
        dataset
            .commit_existing_index_segments("value_idx", "value", vec![legacy_segment])
            .await
            .unwrap();
        let legacy = dataset.load_indices_by_name("value_idx").await.unwrap();
        assert_eq!(legacy.len(), 1);
        assert!(!legacy[0].results_are_row_addrs());

        let appended = RecordBatchIterator::new(vec![Ok(make_batch(4..6))], schema.clone());
        let mut dataset = Dataset::write(
            appended,
            test_uri,
            Some(WriteParams {
                max_rows_per_file: 2,
                mode: WriteMode::Append,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        let new_fragment_id = dataset.get_fragments().last().unwrap().id() as u32;
        let new_segment = crate::index::create::CreateIndexBuilder::new(
            &mut dataset,
            &["value"],
            IndexType::Bitmap,
            &params,
        )
        .name("value_idx".into())
        .replace(true)
        .fragments(vec![new_fragment_id])
        .execute_uncommitted()
        .await
        .unwrap();
        assert!(new_segment.results_are_row_addrs());

        let error = dataset
            .commit_existing_index_segments("value_idx", "value", vec![new_segment])
            .await
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(
            error.to_string().contains("mixes row-ID and row-address"),
            "{error}"
        );
        // The rejected commit must not have landed: the named index is left
        // exactly as it was before the attempt.
        assert_eq!(
            dataset
                .load_indices_by_name("value_idx")
                .await
                .unwrap()
                .len(),
            1
        );
    }

    fn json_btree_schema_and_batch(ids: std::ops::Range<i32>) -> (Arc<Schema>, RecordBatch) {
        // A plain Utf8 field tagged with the `arrow.json` extension is read as
        // JSON text (`JsonEncoding::of_field`) -- simpler to construct by hand
        // than genuine JSONB bytes, and exercised the same way by
        // `test_json_text_input_extracts_like_jsonb` in lance-index.
        let doc_field = Field::new("doc", DataType::Utf8, false).with_metadata(
            std::collections::HashMap::from([(
                lance_arrow::ARROW_EXT_NAME_KEY.to_string(),
                lance_arrow::json::ARROW_JSON_EXT_NAME.to_string(),
            )]),
        );
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            doc_field,
        ]));
        let doc_values: Vec<String> = ids.clone().map(|i| format!(r#"{{"x":{i}}}"#)).collect();
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from_iter_values(ids)),
                Arc::new(StringArray::from(doc_values)),
            ],
        )
        .unwrap();
        (schema, batch)
    }

    /// Like [`json_btree_schema_and_batch`], but with string values: NGram
    /// (unlike BTree) can only index a textual JSON value.
    fn json_ngram_schema_and_batch(ids: std::ops::Range<i32>) -> (Arc<Schema>, RecordBatch) {
        let doc_field = Field::new("doc", DataType::Utf8, false).with_metadata(
            std::collections::HashMap::from([(
                lance_arrow::ARROW_EXT_NAME_KEY.to_string(),
                lance_arrow::json::ARROW_JSON_EXT_NAME.to_string(),
            )]),
        );
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            doc_field,
        ]));
        let doc_values: Vec<String> = ids
            .clone()
            .map(|i| format!(r#"{{"x":"word{i}"}}"#))
            .collect();
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from_iter_values(ids)),
                Arc::new(StringArray::from(doc_values)),
            ],
        )
        .unwrap();
        (schema, batch)
    }

    fn json_wrapped_params(target_index_type: &str) -> ScalarIndexParams {
        ScalarIndexParams {
            index_type: "json".to_string(),
            params: Some(format!(
                r#"{{"target_index_type":"{target_index_type}","path":"x"}}"#
            )),
        }
    }

    #[rstest]
    #[case::empty(&[], true, (r#"{"x":5}"#, "json_get_int(doc, 'x') = 5", JsonTargetDataType::Int64))]
    #[case::untrained(&[Some(r#"{"x":5}"#)], false, (r#"{"x":5}"#, "json_get_int(doc, 'x') = 5", JsonTargetDataType::Int64))]
    #[case::missing(&[Some("{}")], true, (r#"{"x":true}"#, "json_extract(doc, 'x') = 'true'", JsonTargetDataType::Boolean))]
    #[case::json_null(&[Some(r#"{"x":null}"#)], true, (r#"{"x":1.5}"#, "json_get_float(doc, 'x') = 1.5", JsonTargetDataType::Float64))]
    #[case::null_column(&[None], true, (r#"{"x":"value"}"#, "json_get_string(doc, 'x') = 'value'", JsonTargetDataType::Utf8))]
    #[case::mixed_nulls(&[None, Some("{}"), Some(r#"{"x":null}"#)], true, (r#"{"x":5}"#, "json_get_int(doc, 'x') = 5", JsonTargetDataType::Int64))]
    #[tokio::test]
    #[serial_test::serial(LANCE_DF_SPILL_POOL)]
    async fn test_json_optimize_infers_type_for_all_null_target(
        #[case] initial_docs: &[Option<&str>],
        #[case] is_trained: bool,
        #[case] new_value: (&str, &str, JsonTargetDataType),
        #[values("btree", "bitmap", "zonemap", "bloomfilter")] target: &str,
        #[values(false, true)] is_retraining: bool,
        #[values(false, true)] has_stable_row_ids: bool,
    ) {
        let (new_doc, predicate, target_data_type) = new_value;
        let doc_field = Field::new("doc", DataType::Utf8, true).with_metadata(
            std::collections::HashMap::from([(
                lance_arrow::ARROW_EXT_NAME_KEY.to_string(),
                lance_arrow::json::ARROW_JSON_EXT_NAME.to_string(),
            )]),
        );
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            doc_field,
        ]));
        let make_batch = |docs: &[Option<&str>], first_id: i32| {
            RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int32Array::from_iter_values(
                        first_id..first_id + docs.len() as i32,
                    )),
                    Arc::new(StringArray::from(docs.to_vec())),
                ],
            )
            .unwrap()
        };
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(make_batch(initial_docs, 0))], schema.clone()),
            "memory://",
            Some(WriteParams {
                enable_stable_row_ids: has_stable_row_ids,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        dataset
            .create_index_builder(&["id"], IndexType::BTree, &ScalarIndexParams::default())
            .name("id_idx".into())
            .await
            .unwrap();
        let params = json_wrapped_params(target);
        dataset
            .create_index_builder(&["doc"], IndexType::Scalar, &params)
            .name("doc_idx".into())
            .train(is_trained)
            .await
            .unwrap();

        // Separate appends ensure optimization covers multiple fragments.
        for offset in 0..2 {
            let batch = make_batch(&[Some(new_doc)], initial_docs.len() as i32 + offset);
            dataset
                .append(RecordBatchIterator::new([Ok(batch)], schema.clone()), None)
                .await
                .unwrap();
        }
        let options = if is_retraining {
            OptimizeOptions::retrain()
        } else {
            OptimizeOptions::default()
        };
        let optimized = dataset.optimize_indices(&options).await;
        if target == "bloomfilter" && target_data_type == JsonTargetDataType::Boolean {
            let error = optimized.unwrap_err();
            assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
            assert!(
                error
                    .to_string()
                    .contains("Bloom filter index does not support data type: Boolean"),
                "{error}"
            );
            return;
        }
        optimized.unwrap();

        // Once values establish the type, an all-null delta must retain it.
        let batch = make_batch(&[None], initial_docs.len() as i32 + 2);
        dataset
            .append(RecordBatchIterator::new([Ok(batch)], schema), None)
            .await
            .unwrap();
        dataset
            .optimize_indices(&OptimizeOptions::default())
            .await
            .unwrap();
        let segments = dataset.load_indices_by_name("doc_idx").await.unwrap();
        let details =
            JsonIndexDetails::decode(segments[0].index_details.as_ref().unwrap().value.as_slice())
                .unwrap();
        assert_eq!(details.target_data_type, target_data_type as i32);
        for name in ["id_idx", "doc_idx"] {
            let stats: serde_json::Value =
                serde_json::from_str(&dataset.index_statistics(name).await.unwrap()).unwrap();
            assert_eq!(stats["num_unindexed_rows"], 0, "{name}: {stats}");
        }
        let mut scan = dataset.scan();
        scan.project(&["id"]).unwrap().filter(predicate).unwrap();
        assert!(
            scan.explain_plan(false)
                .await
                .unwrap()
                .contains("ScalarIndex")
        );
        let indexed = scan.try_into_batch().await.unwrap();
        let baseline = dataset
            .scan()
            .project(&["id"])
            .unwrap()
            .use_scalar_index(false)
            .filter(predicate)
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(indexed, baseline);
        assert_eq!(indexed.num_rows(), if is_trained { 2 } else { 3 });
        // Typed accessors test null postings even for serialized boolean equality.
        let null_predicate = format!(
            "{} IS NULL",
            predicate
                .split(" = ")
                .next()
                .unwrap()
                .replace("json_extract", "json_get_bool")
        );
        let mut null_scan = dataset.scan();
        null_scan.filter(&null_predicate).unwrap();
        assert!(
            null_scan
                .explain_plan(false)
                .await
                .unwrap()
                .contains("ScalarIndex")
        );
        let nulls = null_scan.try_into_batch().await.unwrap();
        assert_eq!(
            nulls.num_rows(),
            if is_trained {
                initial_docs.len() + 1
            } else {
                1
            }
        );
    }

    #[rstest]
    #[tokio::test]
    #[serial_test::serial(LANCE_DF_SPILL_POOL)]
    async fn test_json_optimize_infers_type_across_all_null_segments(
        #[values("btree", "bitmap", "zonemap", "bloomfilter")] target: &str,
        #[values(false, true)] is_append_only: bool,
    ) {
        let (schema, _) = json_btree_schema_and_batch(0..2);
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![0, 1])),
                Arc::new(StringArray::from(vec!["{}", "{}"])),
            ],
        )
        .unwrap();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch)], schema.clone()),
            "memory://",
            Some(WriteParams {
                max_rows_per_file: 1,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let params = json_wrapped_params(target);
        let mut segments = Vec::new();
        for fragment in dataset.get_fragments() {
            segments.push(
                dataset
                    .create_index_builder(&["doc"], IndexType::Scalar, &params)
                    .name("doc_idx".into())
                    .fragments(vec![fragment.id() as u32])
                    .execute_uncommitted()
                    .await
                    .unwrap(),
            );
        }
        assert_eq!(segments.len(), 2);
        dataset
            .commit_existing_index_segments("doc_idx", "doc", segments)
            .await
            .unwrap();
        let (_, batch) = json_btree_schema_and_batch(2..3);
        dataset
            .append(RecordBatchIterator::new([Ok(batch)], schema), None)
            .await
            .unwrap();
        let options = if is_append_only {
            OptimizeOptions::append()
        } else {
            OptimizeOptions::default()
        };
        dataset.optimize_indices(&options).await.unwrap();

        for (predicate, expected_rows) in [
            ("json_get_int(doc, 'x') = 2", 1),
            ("json_get_int(doc, 'x') IS NULL", 2),
        ] {
            let mut scan = dataset.scan();
            scan.filter(predicate).unwrap();
            let plan = scan.explain_plan(false).await.unwrap();
            assert!(plan.contains("ScalarIndex"), "{plan}");
            assert_eq!(
                scan.try_into_batch().await.unwrap().num_rows(),
                expected_rows
            );
        }
        dataset
            .optimize_indices(&OptimizeOptions::default().num_indices_to_merge(Some(usize::MAX)))
            .await
            .unwrap();
    }

    #[rstest]
    #[case::int64(r#"{"x":1}"#, JsonTargetDataType::Int64, "json_get_int(doc, 'x') = 1")]
    #[case::utf8(
        r#"{"x":"value"}"#,
        JsonTargetDataType::Utf8,
        "json_get_string(doc, 'x') = 'value'"
    )]
    #[tokio::test]
    #[serial_test::serial(LANCE_DF_SPILL_POOL)]
    async fn test_json_append_after_typed_null_delta(
        #[case] doc: &str,
        #[case] target_type: JsonTargetDataType,
        #[case] predicate: &str,
        #[values("btree", "bitmap", "zonemap", "bloomfilter")] target: &str,
        #[values(false, true)] merge_null_delta: bool,
        #[values(false, true)] has_stable_row_ids: bool,
    ) {
        let (schema, _) = json_btree_schema_and_batch(0..0);
        let make_batch = |id, doc: &str| {
            RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int32Array::from(vec![id])),
                    Arc::new(StringArray::from(vec![doc])),
                ],
            )
            .unwrap()
        };
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(make_batch(0, doc))], schema.clone()),
            "memory://",
            Some(WriteParams {
                enable_stable_row_ids: has_stable_row_ids,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        dataset
            .create_index_builder(&["doc"], IndexType::Scalar, &json_wrapped_params(target))
            .name("doc_idx".into())
            .await
            .unwrap();

        // Repeated sparse deltas must not turn append maintenance into a scan
        // of the growing history, even when a null-only delta is the reference.
        for (offset, value) in ["{}", doc, "{}", doc].into_iter().enumerate() {
            dataset
                .append(
                    RecordBatchIterator::new(
                        [Ok(make_batch(offset as i32 + 1, value))],
                        schema.clone(),
                    ),
                    None,
                )
                .await
                .unwrap();
            let old_files = indexed_data_files(&dataset, "doc_idx").await;
            let options = if merge_null_delta && offset % 2 == 1 {
                OptimizeOptions::default().num_indices_to_merge(Some(1))
            } else {
                OptimizeOptions::append()
            };
            dataset.optimize_indices(&options).await.unwrap();
            let reads = dataset
                .table_state
                .object_store
                .io_stats_incremental()
                .requests
                .into_iter()
                .filter(|request| {
                    old_files
                        .iter()
                        .any(|file| request.path.as_ref().ends_with(file.as_str()))
                })
                .collect::<Vec<_>>();
            assert!(
                reads.is_empty(),
                "append maintenance reread old JSON data for {target}: {reads:?}"
            );

            let segments = dataset.load_indices_by_name("doc_idx").await.unwrap();
            let expected_segments = if merge_null_delta {
                offset / 2 + 2
            } else {
                offset + 2
            };
            assert_eq!(segments.len(), expected_segments);
            for segment in segments {
                let details = JsonIndexDetails::decode(
                    segment.index_details.as_ref().unwrap().value.as_slice(),
                )
                .unwrap();
                assert_eq!(details.target_data_type, target_type as i32);
            }
        }
        let mut scan = dataset.scan();
        scan.filter(predicate).unwrap();
        assert!(
            scan.explain_plan(false)
                .await
                .unwrap()
                .contains("ScalarIndex")
        );
        assert_eq!(scan.try_into_batch().await.unwrap().num_rows(), 3);
        let accessor = predicate.split(" = ").next().unwrap();
        let mut scan = dataset.scan();
        scan.filter(&format!("{accessor} IS NULL")).unwrap();
        assert!(
            scan.explain_plan(false)
                .await
                .unwrap()
                .contains("ScalarIndex")
        );
        assert_eq!(scan.try_into_batch().await.unwrap().num_rows(), 2);
    }

    #[rstest]
    #[case::int64(r#"{"x":8}"#, JsonTargetDataType::Int64, "json_get_int(doc, 'x') = 8")]
    #[case::utf8(
        r#"{"x":"value"}"#,
        JsonTargetDataType::Utf8,
        "json_get_string(doc, 'x') = 'value'"
    )]
    #[tokio::test]
    #[serial_test::serial(LANCE_DF_SPILL_POOL)]
    async fn test_json_append_while_path_remains_null(
        #[case] value: &str,
        #[case] target_type: JsonTargetDataType,
        #[case] predicate: &str,
        #[values("btree", "bitmap", "zonemap", "bloomfilter")] target: &str,
        #[values("missing", "json_null", "null_column")] null_kind: &str,
        #[values(false, true)] has_stable_row_ids: bool,
    ) {
        let (schema, _) = json_btree_schema_and_batch(0..0);
        let schema = Arc::new(Schema::new(vec![
            schema.field(0).clone(),
            schema.field(1).clone().with_nullable(true),
        ]));
        let make_batch = |batch_id: i32| {
            let ids = vec![batch_id * 2, batch_id * 2 + 1];
            let docs = ids
                .iter()
                .map(|id| match null_kind {
                    "missing" => Some(format!(r#"{{"other":{id}}}"#)),
                    "json_null" => Some(format!(r#"{{"other":{id},"x":null}}"#)),
                    "null_column" => None,
                    _ => unreachable!(),
                })
                .collect::<Vec<_>>();
            RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int32Array::from(ids)),
                    Arc::new(StringArray::from(docs)),
                ],
            )
            .unwrap()
        };
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(make_batch(0))], schema.clone()),
            "memory://",
            Some(WriteParams {
                enable_stable_row_ids: has_stable_row_ids,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        dataset
            .create_index_builder(&["doc"], IndexType::Scalar, &json_wrapped_params(target))
            .name("doc_idx".into())
            .await
            .unwrap();

        for id in 1..=3 {
            dataset
                .append(
                    RecordBatchIterator::new([Ok(make_batch(id))], schema.clone()),
                    None,
                )
                .await
                .unwrap();
            let old_files = indexed_data_files(&dataset, "doc_idx").await;
            dataset
                .optimize_indices(&OptimizeOptions::append())
                .await
                .unwrap();
            let requests = dataset
                .table_state
                .object_store
                .io_stats_incremental()
                .requests;
            assert!(
                requests.iter().all(|request| old_files
                    .iter()
                    .all(|file| !request.path.as_ref().ends_with(file.as_str()))),
                "null-only append reread historical JSON data for {target}"
            );
            let segments = dataset.load_indices_by_name("doc_idx").await.unwrap();
            assert_eq!(segments.len(), id as usize + 1);
            for segment in segments {
                let details = JsonIndexDetails::decode(
                    segment.index_details.as_ref().unwrap().value.as_slice(),
                )
                .unwrap();
                assert_eq!(details.target_data_type, JsonTargetDataType::Utf8 as i32);
            }
        }

        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![8])),
                Arc::new(StringArray::from(vec![value])),
            ],
        )
        .unwrap();
        dataset
            .append(RecordBatchIterator::new([Ok(batch)], schema), None)
            .await
            .unwrap();
        let old_files = indexed_data_files(&dataset, "doc_idx").await;
        dataset
            .optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();
        let requests = dataset
            .table_state
            .object_store
            .io_stats_incremental()
            .requests;
        let reads_history = requests.iter().any(|request| {
            old_files
                .iter()
                .any(|file| request.path.as_ref().ends_with(file.as_str()))
        });
        if target_type == JsonTargetDataType::Utf8 {
            assert!(
                !reads_history,
                "a string value does not change the fallback type"
            );
        }
        let stats: serde_json::Value =
            serde_json::from_str(&dataset.index_statistics("doc_idx").await.unwrap()).unwrap();
        assert_eq!(stats["num_unindexed_rows"], 0);
        let segments = dataset.load_indices_by_name("doc_idx").await.unwrap();
        assert_eq!(
            segments.len(),
            if target_type == JsonTargetDataType::Utf8 {
                5
            } else {
                1
            }
        );
        for segment in segments {
            let details =
                JsonIndexDetails::decode(segment.index_details.as_ref().unwrap().value.as_slice())
                    .unwrap();
            assert_eq!(details.target_data_type, target_type as i32);
        }
        let accessor = predicate.split(" = ").next().unwrap();
        for (predicate, expected) in [
            (format!("{accessor} IS NULL"), 8),
            (predicate.to_string(), 1),
        ] {
            let mut scan = dataset.scan();
            scan.filter(&predicate).unwrap();
            let plan = scan.explain_plan(false).await.unwrap();
            assert!(plan.contains("ScalarIndex"), "{plan}");
            assert_eq!(scan.try_into_batch().await.unwrap().num_rows(), expected);
        }
    }

    #[rstest]
    #[tokio::test]
    #[serial_test::serial(LANCE_DF_SPILL_POOL)]
    async fn test_json_infers_type_with_deleted_zone_gaps(
        #[values("zonemap", "bloomfilter")] target: &str,
    ) {
        let (schema, _) = json_btree_schema_and_batch(0..0);
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![0, 1, 2])),
                Arc::new(StringArray::from(vec![
                    "{}",
                    r#"{"x":"deleted"}"#,
                    r#"{"x":null}"#,
                ])),
            ],
        )
        .unwrap();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch)], schema.clone()),
            "memory://",
            None,
        )
        .await
        .unwrap();
        dataset.delete("id = 1").await.unwrap();
        dataset
            .create_index_builder(&["doc"], IndexType::Scalar, &json_wrapped_params(target))
            .name("doc_idx".into())
            .await
            .unwrap();
        let (_, batch) = json_btree_schema_and_batch(3..4);
        dataset
            .append(RecordBatchIterator::new([Ok(batch)], schema), None)
            .await
            .unwrap();
        dataset
            .optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();

        let segments = dataset.load_indices_by_name("doc_idx").await.unwrap();
        assert_eq!(segments.len(), 1);
        let details =
            JsonIndexDetails::decode(segments[0].index_details.as_ref().unwrap().value.as_slice())
                .unwrap();
        assert_eq!(details.target_data_type, JsonTargetDataType::Int64 as i32);
        for (predicate, expected) in [
            ("json_get_int(doc, 'x') = 3", 1),
            ("json_get_int(doc, 'x') IS NULL", 2),
        ] {
            let mut scan = dataset.scan();
            scan.filter(predicate).unwrap();
            let plan = scan.explain_plan(false).await.unwrap();
            assert!(plan.contains("ScalarIndex"), "{plan}");
            assert_eq!(scan.try_into_batch().await.unwrap().num_rows(), expected);
        }
    }

    #[rstest]
    #[case::task_bound(OptimizeOptions::append().max_rows_per_task(Some(1)))]
    #[case::segment_bound(OptimizeOptions::append().max_rows_per_segment(Some(1)))]
    #[tokio::test]
    #[serial_test::serial(LANCE_DF_SPILL_POOL)]
    async fn test_json_split_after_typed_null_delta(
        #[case] mut options: OptimizeOptions,
        #[values(false, true)] is_named: bool,
        #[values(
            (r#"{"x":1}"#, "json_get_int(doc, 'x')", 2),
            (r#"{"x":"value"}"#, "json_get_string(doc, 'x')", 2),
            ("{}", "json_get_string(doc, 'x')", 0)
        )]
        value: (&str, &str, usize),
    ) {
        let (doc, accessor, non_null_rows) = value;
        let (schema, _) = json_btree_schema_and_batch(0..0);
        let make_batch = |id, doc: &str| {
            RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int32Array::from(vec![id])),
                    Arc::new(StringArray::from(vec![doc])),
                ],
            )
            .unwrap()
        };
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(make_batch(0, doc))], schema.clone()),
            "memory://",
            None,
        )
        .await
        .unwrap();
        dataset
            .create_index_builder(&["doc"], IndexType::Scalar, &json_wrapped_params("btree"))
            .name("doc_idx".into())
            .await
            .unwrap();
        dataset
            .append(
                RecordBatchIterator::new([Ok(make_batch(1, "{}"))], schema.clone()),
                None,
            )
            .await
            .unwrap();
        dataset
            .optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();
        assert_eq!(
            dataset.load_indices_by_name("doc_idx").await.unwrap().len(),
            2
        );
        dataset
            .append(
                RecordBatchIterator::new([Ok(make_batch(2, doc))], schema.clone()),
                None,
            )
            .await
            .unwrap();
        if is_named {
            options.index_names = Some(vec!["doc_idx".into()]);
        }
        dataset.optimize_indices(&options).await.unwrap();

        let stats: serde_json::Value =
            serde_json::from_str(&dataset.index_statistics("doc_idx").await.unwrap()).unwrap();
        assert_eq!(stats["num_unindexed_rows"], 0, "{stats}");
        for (predicate, expected) in [
            (
                format!("id = 2 AND {accessor} IS NOT NULL"),
                usize::from(non_null_rows > 0),
            ),
            (format!("{accessor} IS NOT NULL"), non_null_rows),
            (format!("{accessor} IS NULL"), 3 - non_null_rows),
        ] {
            let mut scan = dataset.scan();
            scan.filter(&predicate).unwrap();
            let plan = scan.explain_plan(false).await.unwrap();
            assert!(plan.contains("ScalarIndex"), "{plan}");
            assert_eq!(scan.try_into_batch().await.unwrap().num_rows(), expected);
        }
    }

    /// A JSON-wrapped BITMAP must keep working without stable row ids, where a
    /// row id and a row address are the same value.
    #[tokio::test]
    async fn test_json_wrapped_bitmap_create_without_stable_row_ids() {
        let test_dir = TempStrDir::default();
        let test_uri = test_dir.as_str();

        let (schema, batch) = json_btree_schema_and_batch(0..10);
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
        let mut dataset = Dataset::write(reader, test_uri, Some(WriteParams::default()))
            .await
            .unwrap();

        let params = json_wrapped_params("bitmap");
        dataset
            .create_index_builder(&["doc"], IndexType::Scalar, &params)
            .name("doc_idx".to_string())
            .await
            .unwrap();
        assert_eq!(
            dataset.load_indices_by_name("doc_idx").await.unwrap().len(),
            1
        );
    }

    /// The same combination is unaffected -- and must keep working exactly as
    /// before this guard was added -- on a dataset that does not use stable
    /// row ids, where a row id and a row address are the same value.
    #[tokio::test]
    async fn test_json_wrapped_btree_create_and_optimize_without_stable_row_ids() {
        let test_dir = TempStrDir::default();
        let test_uri = test_dir.as_str();

        let (schema, batch) = json_btree_schema_and_batch(0..10);
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema.clone());
        let mut dataset = Dataset::write(reader, test_uri, Some(WriteParams::default()))
            .await
            .unwrap();

        let params = json_wrapped_params("btree");
        dataset
            .create_index_builder(&["doc"], IndexType::Scalar, &params)
            .name("doc_idx".to_string())
            .await
            .unwrap();
        assert_eq!(
            dataset.load_indices_by_name("doc_idx").await.unwrap().len(),
            1
        );

        // Maintenance (insert + optimize) on the same, still-unaffected
        // combination must keep working too.
        let (_, more) = json_btree_schema_and_batch(10..20);
        let appended = RecordBatchIterator::new(vec![Ok(more)], schema);
        let mut dataset = Dataset::write(
            appended,
            test_uri,
            Some(WriteParams {
                mode: WriteMode::Append,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        dataset
            .optimize_indices(&OptimizeOptions::default())
            .await
            .unwrap();
        assert_eq!(
            dataset.load_indices_by_name("doc_idx").await.unwrap().len(),
            1,
            "optimize should merge into a single segment, not fail or leave extras"
        );
    }

    /// A JSON-wrapped NGram target now has the same row-id/row-address domain
    /// split as BTree: `legacy_target_index_version` and
    /// `wraps_row_addr_domain_target` must recognize NGram (and RTree) too,
    /// or a pre-migration JSON-wrapped-NGram segment is never folded into an
    /// `optimize_indices` rebuild on a stable-row-id dataset -- it survives
    /// alongside a freshly scanned address-domain segment, and the mismatched
    /// domains make the commit fail.
    #[tokio::test]
    async fn test_json_wrapped_ngram_optimize_folds_legacy_segment_with_stable_row_ids() {
        let test_dir = TempStrDir::default();
        let test_uri = test_dir.as_str();

        let (schema, batch) = json_ngram_schema_and_batch(0..10);
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema.clone());
        let mut dataset = Dataset::write(
            reader,
            test_uri,
            Some(WriteParams {
                enable_stable_row_ids: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        let params = json_wrapped_params("ngram");
        let segment = dataset
            .create_index_builder(&["doc"], IndexType::Scalar, &params)
            .name("doc_idx".to_string())
            .execute_uncommitted()
            .await
            .unwrap();

        // Relabel it as a pre-migration segment: an old build recorded no
        // `target_index_version` (the field did not exist yet) and stamped
        // the wrapper itself at its row-id-domain version -- exactly as
        // `JSON_ROW_ID_DOMAIN_VERSION` still does today for a dataset
        // without stable row ids (see `relabel_as_row_id_domain`).
        let mut details =
            JsonIndexDetails::decode(segment.index_details.as_ref().unwrap().value.as_slice())
                .unwrap();
        details.target_index_version = None;
        let legacy_segment = IndexMetadata {
            index_version: JSON_ROW_ID_DOMAIN_VERSION as i32,
            index_details: Some(Arc::new(prost_types::Any::from_msg(&details).unwrap())),
            ..segment
        };
        dataset
            .commit_existing_index_segments("doc_idx", "doc", vec![legacy_segment])
            .await
            .unwrap();

        // Append and let optimize fold the legacy segment into a fresh,
        // address-domain rebuild instead of leaving it stranded.
        let (_, more) = json_ngram_schema_and_batch(10..20);
        let appended = RecordBatchIterator::new(vec![Ok(more)], schema);
        let mut dataset = Dataset::write(
            appended,
            test_uri,
            Some(WriteParams {
                mode: WriteMode::Append,
                enable_stable_row_ids: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        dataset
            .optimize_indices(&OptimizeOptions::default())
            .await
            .unwrap();
        assert_eq!(
            dataset.load_indices_by_name("doc_idx").await.unwrap().len(),
            1,
            "optimize must fold the pre-migration segment into the rebuild, not leave it \
             stranded alongside a fresh address-domain one"
        );
    }

    #[tokio::test]
    async fn test_optimize_bitmap_index_append() {
        let test_dir = TempStrDir::default();
        let test_uri = test_dir.as_str();

        let schema = Arc::new(Schema::new(vec![Field::new(
            "category",
            DataType::Utf8,
            false,
        )]));
        let make_batch = |labels: &[&str]| {
            let arr = StringArray::from_iter_values(labels.iter().copied());
            RecordBatch::try_new(schema.clone(), vec![Arc::new(arr)]).unwrap()
        };

        // One fragment + one Bitmap segment.
        let reader =
            RecordBatchIterator::new(vec![Ok(make_batch(&["a", "b", "a", "c"]))], schema.clone());
        let mut dataset = Dataset::write(
            reader,
            test_uri,
            Some(WriteParams {
                max_rows_per_file: 4,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        let params = ScalarIndexParams::for_builtin(lance_index::scalar::BuiltinIndexType::Bitmap);
        dataset
            .create_index(
                &["category"],
                IndexType::Bitmap,
                Some("cat_idx".into()),
                &params,
                true,
            )
            .await
            .unwrap();
        let original_uuid = {
            let committed = dataset.load_indices_by_name("cat_idx").await.unwrap();
            assert_eq!(committed.len(), 1);
            committed[0].uuid
        };

        // Append a second fragment, leave it unindexed, then optimize with
        // `append()` (= num_indices_to_merge: Some(0)).
        let appended =
            RecordBatchIterator::new(vec![Ok(make_batch(&["b", "d", "d", "a"]))], schema.clone());
        let mut dataset = Dataset::write(
            appended,
            test_uri,
            Some(WriteParams {
                max_rows_per_file: 4,
                mode: WriteMode::Append,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        dataset
            .optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();
        let dataset = DatasetBuilder::from_uri(test_uri).load().await.unwrap();

        // append() (= num_indices_to_merge: Some(0)) is now honored uniformly:
        // Bitmap, like BTree, must keep the original segment untouched and add
        // exactly one delta segment covering only the appended fragment.
        let committed = dataset.load_indices_by_name("cat_idx").await.unwrap();
        assert_eq!(
            committed.len(),
            2,
            "Bitmap optimize append() must add a delta segment, not merge, got {committed:?}"
        );
        assert!(
            committed.iter().any(|idx| idx.uuid == original_uuid),
            "append() must preserve the pre-existing segment {original_uuid}, got {committed:?}"
        );
        let new_segment = committed
            .iter()
            .find(|idx| idx.uuid != original_uuid)
            .expect("append() must add a new delta segment");
        let new_segment_frags: std::collections::BTreeSet<u32> = new_segment
            .fragment_bitmap
            .as_ref()
            .expect("delta Bitmap should carry fragment coverage")
            .iter()
            .collect();
        assert_eq!(
            new_segment_frags,
            [1u32].into_iter().collect(),
            "the delta segment must cover only the appended fragment"
        );

        // Data correctness: a value that lives only in the appended fragment
        // is queryable through the (now multi-segment) index.
        let rows = dataset
            .scan()
            .filter("category = 'd'")
            .unwrap()
            .project(&["category"])
            .unwrap()
            .try_into_batch()
            .await
            .unwrap()
            .num_rows();
        assert_eq!(rows, 2, "value 'd' lives in appended fragment");
    }

    #[tokio::test]
    async fn test_optimize_append_with_backpressured_multichunk_read() {
        const WIDE_DIMENSION: usize = 140_000;
        const NARROW_DIMENSION: usize = 4_096;
        const SHORT_ROWS: usize = 68;
        const LONG_ROWS: usize = 128;

        fn make_batch(schema: Arc<Schema>, rows: usize, base: usize) -> RecordBatch {
            let docs_field = schema.field(1);
            let DataType::List(item_field) = docs_field.data_type() else {
                unreachable!("docs must be a list");
            };
            let DataType::Struct(doc_fields) = item_field.data_type() else {
                unreachable!("docs items must be structs");
            };
            let wide_values = Float32Array::from_iter_values(
                (0..rows * WIDE_DIMENSION).map(|index| ((index + base) % 1009) as f32),
            );
            let narrow_values = Float32Array::from_iter_values(
                (0..rows * NARROW_DIMENSION).map(|index| ((index + base) % 251) as f32),
            );
            let docs = StructArray::new(
                doc_fields.clone(),
                vec![
                    Arc::new(
                        FixedSizeListArray::try_new_from_values(wide_values, WIDE_DIMENSION as i32)
                            .unwrap(),
                    ),
                    Arc::new(
                        FixedSizeListArray::try_new_from_values(
                            narrow_values,
                            NARROW_DIMENSION as i32,
                        )
                        .unwrap(),
                    ),
                    Arc::new(StringArray::from_iter_values(
                        (0..rows).map(|index| format!("document-{}", index + base)),
                    )),
                ],
                None,
            );
            let docs = ListArray::new(
                item_field.clone(),
                OffsetBuffer::from_lengths(std::iter::repeat_n(1, rows)),
                Arc::new(docs),
                None,
            );
            let ids = UInt64Array::from_iter_values(base as u64..(base + rows) as u64);
            RecordBatch::try_new(schema, vec![Arc::new(ids), Arc::new(docs)]).unwrap()
        }

        let vector_item = Arc::new(Field::new("item", DataType::Float32, true));
        let doc_fields = vec![
            Field::new(
                "wide",
                DataType::FixedSizeList(vector_item.clone(), WIDE_DIMENSION as i32),
                true,
            ),
            Field::new(
                "narrow",
                DataType::FixedSizeList(vector_item, NARROW_DIMENSION as i32),
                true,
            ),
            Field::new("text", DataType::Utf8, true),
        ]
        .into();
        let docs_item = Arc::new(Field::new("item", DataType::Struct(doc_fields), true));
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::UInt64, false),
            Field::new("docs", DataType::List(docs_item), true),
        ]));

        let initial_batch = make_batch(schema.clone(), 1, 1_000);
        let initial_reader = RecordBatchIterator::new(vec![Ok(initial_batch)], schema.clone());
        let mut dataset = Dataset::write(
            initial_reader,
            "memory://",
            Some(WriteParams {
                data_storage_version: Some(LanceFileVersion::V2_1),
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        dataset
            .create_index(
                &["docs.text"],
                IndexType::Inverted,
                Some("docs_text".to_string()),
                &InvertedIndexParams::default(),
                true,
            )
            .await
            .unwrap();

        let appended_batches = vec![
            Ok(make_batch(schema.clone(), SHORT_ROWS, 0)),
            Ok(make_batch(schema.clone(), LONG_ROWS, SHORT_ROWS)),
        ];
        let appended_reader = RecordBatchIterator::new(appended_batches, schema);
        dataset
            .append(
                appended_reader,
                Some(WriteParams {
                    data_storage_version: Some(LanceFileVersion::V2_1),
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
        // The deleted first batch makes the live delta start exactly at the
        // second write-batch boundary, matching a merge-insert style update.
        dataset.delete("id < 68").await.unwrap();

        let optimize_options = OptimizeOptions::append();
        // Nested FTS reads the entire `docs` root. Under this budget the wide
        // sibling is split into same-priority chunks, then the narrow sibling's
        // higher-priority I/O consumes the remaining budget while the wide read
        // is awaited. Admitted chunks must continue despite that backpressure.
        let optimize = crate::index::scalar::TEST_TRAINING_IO_BUFFER_SIZE.scope(
            70 * 1024 * 1024,
            dataset.optimize_indices(&optimize_options),
        );
        tokio::time::timeout(std::time::Duration::from_secs(20), optimize)
            .await
            .expect("incremental nested FTS optimization timed out")
            .unwrap();

        let segments = dataset
            .load_indices()
            .await
            .unwrap()
            .iter()
            .filter(|index| index.name == "docs_text")
            .count();
        assert_eq!(segments, 2, "optimization should add one FTS delta segment");
    }

    /// BTree stores row addresses (`BTREE_ROW_ADDR_DOMAIN_VERSION`), so a plain
    /// eager compaction on a stable-row-id dataset needs explicit repair, unlike
    /// a row-id-domain index whose ids survive the rewrite for free. An eager
    /// commit remaps the btree in place -- the same way it would on a
    /// non-stable-row-id table -- and writes no fragment reuse index.
    /// `defer_index_remap` instead leaves the btree untouched and writes an FRI
    /// that lets it follow its data to the new fragment at read time; draining
    /// that FRI via `optimize_indices` (a segment merge, not a rescan) must not
    /// change any answer either.
    #[rstest]
    #[case::eager(false)]
    #[case::deferred(true)]
    #[tokio::test]
    async fn test_optimize_btree_keeps_rows_with_stable_row_ids_after_compaction(
        #[case] defer_index_remap: bool,
    ) {
        async fn query_id_count(dataset: &Dataset, id: &str) -> usize {
            dataset
                .scan()
                .filter(&format!("id = '{}'", id))
                .unwrap()
                .project(&["id"])
                .unwrap()
                .try_into_batch()
                .await
                .unwrap()
                .num_rows()
        }

        let test_dir = TempStrDir::default();
        let test_uri = test_dir.as_str();

        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Utf8, false)]));
        let ids = StringArray::from_iter_values((0..256).map(|i| format!("song-{i}")));
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(ids)]).unwrap();
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema.clone());
        let mut dataset = Dataset::write(
            reader,
            test_uri,
            Some(WriteParams {
                max_rows_per_file: 64,
                enable_stable_row_ids: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        dataset
            .create_index(
                &["id"],
                IndexType::BTree,
                Some("id_idx".into()),
                &ScalarIndexParams::default(),
                true,
            )
            .await
            .unwrap();

        assert_eq!(query_id_count(&dataset, "song-42").await, 1);

        compact_files(
            &mut dataset,
            crate::dataset::optimize::CompactionOptions {
                target_rows_per_fragment: 512,
                defer_index_remap,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();

        let has_fri = dataset
            .load_index_by_name(lance_index::frag_reuse::FRAG_REUSE_INDEX_NAME)
            .await
            .unwrap()
            .is_some();
        assert_eq!(
            has_fri, defer_index_remap,
            "only a deferred compaction over an address-domain index writes an FRI; an \
             eager one remaps the btree in place instead"
        );

        let frags = dataset.get_fragments();
        assert!(!frags.is_empty());
        assert!(frags.iter().all(|frag| frag.id() > 0));
        assert!(
            dataset
                .unindexed_fragments("id_idx")
                .await
                .unwrap()
                .is_empty(),
            "the btree must cover the rewritten fragment, either because the FRI lets it \
             follow its data (deferred) or because the eager commit remapped it in place"
        );
        assert_eq!(query_id_count(&dataset, "song-42").await, 1);

        // Draining the FRI into the index (a segment merge, not a rescan), or
        // simply reopening an eagerly-remapped index, must not change any answer.
        dataset
            .optimize_indices(&OptimizeOptions::default())
            .await
            .unwrap();

        let dataset = DatasetBuilder::from_uri(test_uri).load().await.unwrap();
        assert_eq!(query_id_count(&dataset, "song-42").await, 1);
        for i in [0, 42, 128, 255] {
            assert_eq!(query_id_count(&dataset, &format!("song-{i}")).await, 1);
        }
    }

    /// Updating an indexed vector column in place (`update_columns` +
    /// `Operation::Update`) keeps the fragment id and the row address, so after the
    /// fragment is pruned from the old segment's bitmap that segment still physically
    /// holds the pre-update vector. Merging the segment must drop those rows: the merge
    /// concatenates its physical rows with the freshly scanned ones and commits the
    /// union of both coverages, so a surviving stale row is authorized by the same
    /// bitmap as its fresh copy and no read-time filter can separate them.
    #[rstest]
    // IVF_FLAT keeps the vector verbatim, so the query distance tells which of the two
    // copies survived. IVF_PQ re-uses the codebook trained before the update, which
    // cannot represent the new value, so it only pins the row count and covers the
    // transposed-code path in `take_partition_batches`.
    #[case::ivf_flat(VectorIndexParams::ivf_flat(1, MetricType::L2), true)]
    #[case::ivf_pq(VectorIndexParams::ivf_pq(1, 8, 16, MetricType::L2, 2), false)]
    #[tokio::test]
    async fn test_optimize_vector_index_drops_stale_rows_on_merge(
        #[case] index_params: VectorIndexParams,
        #[case] distance_is_exact: bool,
        // The two row-id schemes take different filter branches: an address carries its
        // fragment, a stable row id needs the fragments' persisted row-id sequences.
        #[values(false, true)] enable_stable_row_ids: bool,
    ) {
        use crate::dataset::transaction::{Operation, UpdateMode, UpdatedFragmentOffsets};
        use arrow::datatypes::UInt64Type;
        use arrow_array::{Float32Array, RecordBatchReader, UInt64Array};
        use lance_core::ROW_ID;
        use lance_index::vector::DIST_COL;
        use std::collections::HashMap;

        // Must match the sub-vector count in the IVF_PQ case above.
        const DIM: usize = 16;
        const BULK_ROWS: usize = 1000;
        const UPDATED_ID: u32 = 10_000;
        const STALE_VALUE: f32 = 2.0;
        const FRESH_VALUE: f32 = 10.8;

        let test_dir = TempStrDir::default();
        let test_uri = test_dir.as_str();

        let vector_type = DataType::FixedSizeList(
            Arc::new(Field::new("item", DataType::Float32, true)),
            DIM as i32,
        );
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::UInt32, false),
            Field::new("vector", vector_type.clone(), true),
        ]));
        let constant_vector = |value: f32| {
            FixedSizeListArray::try_new_from_values(
                Float32Array::from_iter_values(std::iter::repeat_n(value, DIM)),
                DIM as i32,
            )
            .unwrap()
        };

        // Fragment 0: bulk vectors in [0, 1). None of them is near the query, so a
        // surviving stale copy of the updated row ranks well inside top-k.
        let bulk = generate_random_array_with_seed::<Float32Type>(BULK_ROWS * DIM, [42; 32]);
        let bulk_batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(UInt32Array::from_iter_values(0..BULK_ROWS as u32)),
                Arc::new(FixedSizeListArray::try_new_from_values(bulk, DIM as i32).unwrap()),
            ],
        )
        .unwrap();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(bulk_batch)], schema.clone()),
            test_uri,
            Some(WriteParams {
                enable_stable_row_ids,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        // Fragment 1: the single row that gets updated in place.
        let stale_batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(UInt32Array::from_iter_values([UPDATED_ID])),
                Arc::new(constant_vector(STALE_VALUE)),
            ],
        )
        .unwrap();
        dataset
            .append(
                RecordBatchIterator::new(vec![Ok(stale_batch)], schema.clone()),
                None,
            )
            .await
            .unwrap();
        assert_eq!(dataset.get_fragments().len(), 2);

        // One segment covering both fragments.
        dataset
            .create_index(&["vector"], IndexType::Vector, None, &index_params, true)
            .await
            .unwrap();

        let mut fragment = dataset.get_fragment(1).unwrap();
        let mut fragment_scan = fragment.scan();
        fragment_scan.with_row_id();
        let updated_row_id = fragment_scan.try_into_batch().await.unwrap()[ROW_ID]
            .as_primitive::<UInt64Type>()
            .value(0);

        let update_schema = Arc::new(Schema::new(vec![
            Field::new(ROW_ID, DataType::UInt64, false),
            Field::new("vector", vector_type, true),
        ]));
        let update_batch = RecordBatch::try_new(
            update_schema.clone(),
            vec![
                Arc::new(UInt64Array::from_iter_values([updated_row_id])),
                Arc::new(constant_vector(FRESH_VALUE)),
            ],
        )
        .unwrap();
        let right_stream: Box<dyn RecordBatchReader + Send> = Box::new(RecordBatchIterator::new(
            vec![Ok(update_batch)],
            update_schema,
        ));
        let updated = fragment
            .update_columns_with_offsets(right_stream, ROW_ID, ROW_ID)
            .await
            .unwrap();
        let updated_fragment_id = updated.fragment.id;
        let dataset = Dataset::commit(
            test_uri,
            Operation::Update {
                removed_fragment_ids: vec![],
                updated_fragments: vec![updated.fragment],
                new_fragments: vec![],
                fields_modified: updated.fields_modified,
                mem_wal_dir_id: None,
                compacted_sstables: Vec::new(),
                fields_for_preserving_frag_bitmap: vec![],
                update_mode: Some(UpdateMode::RewriteColumns),
                inserted_rows_filter: None,
                updated_fragment_offsets: Some(UpdatedFragmentOffsets(HashMap::from([(
                    updated_fragment_id,
                    updated.matched_offsets,
                )]))),
            },
            Some(dataset.version().version),
            None,
            None,
            Default::default(),
            true,
        )
        .await
        .unwrap();

        let mut dataset = dataset;
        dataset
            .optimize_indices(&OptimizeOptions::merge(1))
            .await
            .unwrap();

        let dataset = DatasetBuilder::from_uri(test_uri).load().await.unwrap();
        let segments = dataset.load_indices_by_name("vector_idx").await.unwrap();
        assert_eq!(segments.len(), 1, "merge must leave a single segment");

        let mut scanner = dataset.scan();
        scanner
            .nearest("vector", &constant_vector(FRESH_VALUE).value(0), 10)
            .unwrap()
            .with_row_id()
            .project(&["id"])
            .unwrap();
        let results = scanner.try_into_batch().await.unwrap();
        let hits = results["id"]
            .as_primitive::<UInt32Type>()
            .values()
            .iter()
            .zip(results[DIST_COL].as_primitive::<Float32Type>().values())
            .filter(|(id, _)| **id == UPDATED_ID)
            .map(|(_, distance)| *distance)
            .collect::<Vec<_>>();
        assert_eq!(
            hits.len(),
            1,
            "updated row returned {} times after merge; row ids = {:?}",
            hits.len(),
            results[ROW_ID].as_primitive::<UInt64Type>().values()
        );
        if distance_is_exact {
            // The pre-update vector would sit at (FRESH - STALE)^2 * DIM from the query,
            // so anything but ~0 means the stale copy is the one that survived.
            assert!(
                hits[0] < 1.0,
                "surviving copy is the pre-update one: distance {} to the updated vector",
                hits[0]
            );
        }
    }

    /// The ordinary update path (`UpdateBuilder`, `UpdateMode::RewriteRows`) commits
    /// `fields_modified: vec![]`, so the old fragment keeps its place in the segment's
    /// bitmap while its physical row is only deletion-marked. Under stable row ids the
    /// rewritten copy reuses the same row id, so a merge that keeps every covered row
    /// emits that id twice and the read-time filter admits both: the id is live again
    /// at its new address. Coverage alone is therefore not a sufficient merge filter.
    #[rstest]
    // The two optimize modes read existing rows through different code, and both must
    // filter: an explicit merge through `take_partition_batches`, and the default
    // options over under-sized partitions through `partition_row_ids`, which feeds the
    // join that rebuilds them.
    #[case::merge(1, OptimizeOptions::merge(1))]
    #[case::join(4, OptimizeOptions::new())]
    #[tokio::test]
    async fn test_optimize_vector_index_drops_rewritten_rows_on_merge(
        #[case] num_partitions: usize,
        #[case] optimize_options: OptimizeOptions,
        // Only the stable-row-id scheme can duplicate: an address-domain rewrite lands
        // at a new address, so the stale posting is masked at query time.
        #[values(false, true)] enable_stable_row_ids: bool,
    ) {
        use crate::dataset::UpdateBuilder;
        use arrow::datatypes::UInt64Type;
        use arrow_array::Float32Array;
        use lance_core::ROW_ID;
        use lance_index::vector::DIST_COL;

        const DIM: usize = 4;
        const BULK_ROWS: usize = 1000;
        const UPDATED_ID: u32 = 10_000;
        const STALE_VALUE: f32 = 2.0;
        const FRESH_VALUE: f32 = 10.8;

        let test_dir = TempStrDir::default();
        let test_uri = test_dir.as_str();

        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::UInt32, false),
            Field::new(
                "vector",
                DataType::FixedSizeList(
                    Arc::new(Field::new("item", DataType::Float32, true)),
                    DIM as i32,
                ),
                true,
            ),
        ]));
        let constant_vector = |value: f32| {
            FixedSizeListArray::try_new_from_values(
                Float32Array::from_iter_values(std::iter::repeat_n(value, DIM)),
                DIM as i32,
            )
            .unwrap()
        };

        // The updated row shares its fragment with the bulk rows, so the update leaves
        // that fragment covered by the segment with one row deletion-marked instead of
        // retiring it. The bulk vectors sit in [0, 1), far from the query, so a
        // surviving stale copy of the updated row ranks well inside top-k.
        let bulk = generate_random_array_with_seed::<Float32Type>(BULK_ROWS * DIM, [42; 32]);
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(UInt32Array::from_iter_values(
                    (0..BULK_ROWS as u32).chain(std::iter::once(UPDATED_ID)),
                )),
                Arc::new(
                    FixedSizeListArray::try_new_from_values(
                        Float32Array::from_iter_values(
                            bulk.values()
                                .iter()
                                .copied()
                                .chain(std::iter::repeat_n(STALE_VALUE, DIM)),
                        ),
                        DIM as i32,
                    )
                    .unwrap(),
                ),
            ],
        )
        .unwrap();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema.clone()),
            test_uri,
            Some(WriteParams {
                enable_stable_row_ids,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        dataset
            .create_index(
                &["vector"],
                IndexType::Vector,
                None,
                // Pin the type default target: the join case needs its partitions
                // under a quarter of it, and a build from a partition count would
                // record its own.
                &VectorIndexParams::with_ivf_flat_params(
                    MetricType::L2,
                    IvfBuildParams {
                        target_partition_size: Some(IndexType::IvfFlat.target_partition_size()),
                        ..IvfBuildParams::new(num_partitions)
                    },
                ),
                true,
            )
            .await
            .unwrap();

        let fresh_literal = format!(
            "array[{}]",
            std::iter::repeat_n(FRESH_VALUE.to_string(), DIM)
                .collect::<Vec<_>>()
                .join(", ")
        );
        let mut dataset = UpdateBuilder::new(Arc::new(dataset))
            .update_where(&format!("id = {UPDATED_ID}"))
            .unwrap()
            .set("vector", &fresh_literal)
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap()
            .new_dataset
            .as_ref()
            .clone();
        dataset.optimize_indices(&optimize_options).await.unwrap();

        let dataset = DatasetBuilder::from_uri(test_uri).load().await.unwrap();
        let segments = dataset.load_indices_by_name("vector_idx").await.unwrap();
        assert_eq!(segments.len(), 1, "merge must leave a single segment");
        let partitions_after = dataset
            .open_vector_index("vector", &segments[0].uuid, &NoOpMetricsCollector)
            .await
            .unwrap()
            .ivf_model()
            .num_partitions();
        // A join is what routes existing rows through `partition_row_ids`; without it
        // this case would silently degrade into a second copy of the merge case.
        assert!(
            num_partitions == 1 || partitions_after < num_partitions,
            "expected a join, but the index still has {partitions_after} partitions"
        );

        let mut scanner = dataset.scan();
        scanner
            .nearest("vector", &constant_vector(FRESH_VALUE).value(0), 10)
            .unwrap()
            .with_row_id()
            .project(&["id"])
            .unwrap();
        let results = scanner.try_into_batch().await.unwrap();
        let hits = results["id"]
            .as_primitive::<UInt32Type>()
            .values()
            .iter()
            .zip(results[DIST_COL].as_primitive::<Float32Type>().values())
            .filter(|(id, _)| **id == UPDATED_ID)
            .map(|(_, distance)| *distance)
            .collect::<Vec<_>>();
        assert_eq!(
            hits.len(),
            1,
            "rewritten row returned {} times after optimize; row ids = {:?}",
            hits.len(),
            results[ROW_ID].as_primitive::<UInt64Type>().values()
        );
        // The pre-update vector would sit at (FRESH - STALE)^2 * DIM from the query, so
        // anything but ~0 means the stale copy is the one that survived.
        assert!(
            hits[0] < 1.0,
            "surviving copy is the pre-update one: distance {} to the updated vector",
            hits[0]
        );
    }

    /// Under stable row ids, updating an indexed column and then calling
    /// `optimize_indices` must not leave stale entries (old value -> updated row)
    /// in the scalar index. An update deletes the old copy of each row and
    /// rewrites it under the same stable row id, so the old index entry is stale
    /// and must be dropped on merge. Covers BTree, Bitmap, and Inverted (FTS),
    /// which take three different merge paths.
    #[tokio::test]
    async fn test_optimize_scalar_index_drops_stale_rows_after_update() {
        use crate::dataset::UpdateBuilder;
        use arrow_array::Int32Array;
        use lance_index::scalar::FullTextSearchQuery;
        use lance_index::scalar::inverted::InvertedIndexParams;

        let test_dir = TempStrDir::default();
        let test_uri = test_dir.as_str();

        // 100 rows: num == id; cat = "A" for id<50 else "B"; body = "alpha" for
        // id<50 else "beta".
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("num", DataType::Int32, false),
            Field::new("cat", DataType::Utf8, false),
            Field::new("body", DataType::Utf8, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from_iter_values(0..100)),
                Arc::new(Int32Array::from_iter_values(0..100)),
                Arc::new(StringArray::from_iter_values(
                    (0..100).map(|i| if i < 50 { "A" } else { "B" }),
                )),
                Arc::new(StringArray::from_iter_values(
                    (0..100).map(|i| if i < 50 { "alpha" } else { "beta" }),
                )),
            ],
        )
        .unwrap();
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema.clone());
        let mut dataset = Dataset::write(
            reader,
            test_uri,
            Some(WriteParams {
                enable_stable_row_ids: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        dataset
            .create_index(
                &["num"],
                IndexType::BTree,
                None,
                &ScalarIndexParams::default(),
                true,
            )
            .await
            .unwrap();
        dataset
            .create_index(
                &["cat"],
                IndexType::Bitmap,
                None,
                &ScalarIndexParams::default(),
                true,
            )
            .await
            .unwrap();
        dataset
            .create_index(
                &["body"],
                IndexType::Inverted,
                None,
                &InvertedIndexParams::default(),
                true,
            )
            .await
            .unwrap();

        // Update the first 25 rows (id < 25): num -> -1, cat -> 'B', body -> 'beta'.
        let res = UpdateBuilder::new(Arc::new(dataset.clone()))
            .update_where("id < 25")
            .unwrap()
            .set("num", "-1")
            .unwrap()
            .set("cat", "'B'")
            .unwrap()
            .set("body", "'beta'")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap();
        dataset = res.new_dataset.as_ref().clone();

        dataset
            .optimize_indices(&OptimizeOptions::default())
            .await
            .unwrap();
        let dataset = DatasetBuilder::from_uri(test_uri).load().await.unwrap();

        // BTree: `num >= 0` matches ids 25..99 (75 rows); the 25 updated rows
        // hold num = -1 and must not appear.
        let btree_count = dataset
            .scan()
            .filter("num >= 0")
            .unwrap()
            .count_rows()
            .await
            .unwrap();
        assert_eq!(btree_count, 75, "btree returned stale/incorrect rows");

        // Bitmap: only the 25 rows (ids 25..49) that still carry cat = 'A' match;
        // the 25 rows updated to 'B' must not.
        let bitmap_count = dataset
            .scan()
            .filter("cat = 'A'")
            .unwrap()
            .count_rows()
            .await
            .unwrap();
        assert_eq!(bitmap_count, 25, "bitmap returned stale rows");

        // FTS: only the 25 rows (ids 25..49) whose body still reads "alpha" match;
        // the 25 rows updated to "beta" must not.
        let mut scan = dataset.scan();
        scan.full_text_search(FullTextSearchQuery::new("alpha".to_owned()))
            .unwrap();
        let fts_count = scan.count_rows().await.unwrap();
        assert_eq!(fts_count, 25, "FTS index returned stale rows");
    }

    /// A stable-row-ID update to a row covered by an older BTree segment
    /// must mask the old value even when default optimize merges only the tail.
    #[tokio::test]
    async fn test_optimize_btree_drops_stale_rows_across_segments_after_update() {
        use crate::dataset::UpdateBuilder;
        use crate::index::CreateIndexBuilder;
        use arrow_array::Int32Array;

        let test_dir = TempStrDir::default();
        let test_uri = test_dir.as_str();

        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("num", DataType::Int32, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from_iter_values(0..100)),
                Arc::new(Int32Array::from_iter_values(0..100)),
            ],
        )
        .unwrap();
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema.clone());
        // Two fragments (0..49, 50..99) -> one BTree segment each.
        let mut dataset = Dataset::write(
            reader,
            test_uri,
            Some(WriteParams {
                enable_stable_row_ids: true,
                max_rows_per_file: 50,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        let params = ScalarIndexParams::for_builtin(BuiltinIndexType::BTree);
        let fragments = dataset.get_fragments();
        let mut segments = Vec::new();
        for fragment in &fragments {
            segments.push(
                CreateIndexBuilder::new(&mut dataset, &["num"], IndexType::BTree, &params)
                    .name("num_idx".to_string())
                    .fragments(vec![fragment.id() as u32])
                    .execute_uncommitted()
                    .await
                    .unwrap(),
            );
        }
        dataset
            .commit_existing_index_segments("num_idx", "num", segments)
            .await
            .unwrap();

        // Update the first 25 rows (in the first/older segment's fragment).
        let res = UpdateBuilder::new(Arc::new(dataset.clone()))
            .update_where("id < 25")
            .unwrap()
            .set("num", "-1")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap();
        dataset = res.new_dataset.as_ref().clone();

        dataset
            .optimize_indices(&OptimizeOptions::default())
            .await
            .unwrap();
        let dataset = DatasetBuilder::from_uri(test_uri).load().await.unwrap();

        assert_eq!(
            dataset
                .scan()
                .filter("num = 0")
                .unwrap()
                .count_rows()
                .await
                .unwrap(),
            0,
            "stale entry leaked from the older, unmerged segment"
        );
        assert_eq!(
            dataset
                .scan()
                .filter("num >= 0")
                .unwrap()
                .count_rows()
                .await
                .unwrap(),
            75
        );
    }

    #[rstest::rstest]
    #[case::addresses(false)]
    #[case::stable_ids(true)]
    #[tokio::test]
    async fn test_optimize_fts_consolidates_single_row_appends(#[case] stable_ids: bool) {
        let batch = |id| {
            arrow_array::record_batch!(("id", Int32, [id]), ("body", Utf8, ["common text"]))
                .unwrap()
        };
        let initial = batch(0);
        let mut dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(initial.clone())], initial.schema()),
            "memory://",
            Some(WriteParams {
                enable_stable_row_ids: stable_ids,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        dataset
            .create_index(
                &["body"],
                IndexType::Inverted,
                Some("body_idx".to_owned()),
                &InvertedIndexParams::default().num_workers(1),
                false,
            )
            .await
            .unwrap();
        for step in 1..6 {
            let batch = batch(step);
            dataset
                .append(
                    RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
                    None,
                )
                .await
                .unwrap();
            if step == 3 {
                dataset.delete("id = 1").await.unwrap();
            }
            dataset
                .optimize_indices(&OptimizeOptions::default().num_indices_to_merge(Some(1)))
                .await
                .unwrap();
            let metadata = dataset
                .load_index_by_name("body_idx")
                .await
                .unwrap()
                .unwrap();
            let index = dataset
                .open_scalar_index_for_maintenance("body", &metadata.uuid, &NoOpMetricsCollector)
                .await
                .unwrap();
            assert_eq!(
                index
                    .as_any()
                    .downcast_ref::<InvertedIndex>()
                    .unwrap()
                    .partition_count(),
                1
            );
            let mut scan = dataset.scan();
            scan.full_text_search(FullTextSearchQuery::new("common".to_owned()))
                .unwrap();
            let expected = if step < 3 { step + 1 } else { step };
            assert_eq!(scan.count_rows().await.unwrap(), expected as u64);
        }
    }

    /// Same multi-segment gap for FTS, which takes the separate Inverted dispatch
    /// path. One Inverted segment per fragment; an update to the older segment's
    /// fragment must not leave its old-token postings searchable.
    #[tokio::test]
    async fn test_optimize_fts_drops_stale_rows_across_segments_after_update() {
        use crate::dataset::UpdateBuilder;
        use crate::index::CreateIndexBuilder;
        use arrow_array::Int32Array;
        use lance_index::scalar::FullTextSearchQuery;
        use lance_index::scalar::inverted::InvertedIndexParams;

        let test_dir = TempStrDir::default();
        let test_uri = test_dir.as_str();

        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("body", DataType::Utf8, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from_iter_values(0..100)),
                Arc::new(StringArray::from_iter_values(
                    (0..100).map(|i| if i < 50 { "alpha" } else { "beta" }),
                )),
            ],
        )
        .unwrap();
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema.clone());
        let mut dataset = Dataset::write(
            reader,
            test_uri,
            Some(WriteParams {
                enable_stable_row_ids: true,
                max_rows_per_file: 50,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        let params = InvertedIndexParams::default();
        let fragments = dataset.get_fragments();
        let mut segments = Vec::new();
        for fragment in &fragments {
            segments.push(
                CreateIndexBuilder::new(&mut dataset, &["body"], IndexType::Inverted, &params)
                    .name("body_idx".to_string())
                    .fragments(vec![fragment.id() as u32])
                    .execute_uncommitted()
                    .await
                    .unwrap(),
            );
        }
        dataset
            .commit_existing_index_segments("body_idx", "body", segments)
            .await
            .unwrap();

        // Update the first 25 rows (older segment's fragment): body -> "beta".
        let res = UpdateBuilder::new(Arc::new(dataset.clone()))
            .update_where("id < 25")
            .unwrap()
            .set("body", "'beta'")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap();
        dataset = res.new_dataset.as_ref().clone();

        dataset
            .optimize_indices(&OptimizeOptions::default())
            .await
            .unwrap();
        let dataset = DatasetBuilder::from_uri(test_uri).load().await.unwrap();

        let mut scan = dataset.scan();
        scan.full_text_search(FullTextSearchQuery::new("alpha".to_owned()))
            .unwrap();
        assert_eq!(
            scan.count_rows().await.unwrap(),
            25,
            "FTS stale rows leaked from the older, unmerged segment"
        );
    }

    /// `optimize_indices` builds the stable-row-id allow-list by subtracting each
    /// fragment's deletion vector. If a deletion vector cannot be read, the merge
    /// must fail loudly: swallowing the error (treating the load as "no
    /// deletions") would put every deleted row back into the allow-list and
    /// silently reintroduce the stale entries this fix removes. Simulate an
    /// unreadable deletion vector by deleting the file the manifest still
    /// references, then assert optimize errors instead of succeeding.
    #[rstest::rstest]
    #[case::row_id_inverted(IndexType::Inverted, BuiltinIndexType::Inverted)]
    #[case::address_btree(IndexType::BTree, BuiltinIndexType::BTree)]
    #[tokio::test]
    async fn test_optimize_errors_when_deletion_vector_unreadable(
        #[case] index_type: IndexType,
        #[case] builtin: BuiltinIndexType,
    ) {
        use crate::dataset::UpdateBuilder;
        use arrow_array::Int32Array;
        use lance_table::io::deletion::deletion_file_path;

        let test_dir = TempStrDir::default();
        let test_uri = test_dir.as_str();

        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("num", DataType::Int32, false),
            Field::new("cat", DataType::Utf8, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from_iter_values(0..100)),
                Arc::new(Int32Array::from_iter_values(0..100)),
                Arc::new(arrow_array::StringArray::from_iter_values(
                    (0..100).map(|i| format!("cat-{i}")),
                )),
            ],
        )
        .unwrap();
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema.clone());
        let mut dataset = Dataset::write(
            reader,
            test_uri,
            Some(WriteParams {
                enable_stable_row_ids: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        // Exercise the stable-row-id allow-list and address-domain deletion
        // filtering paths. Both must propagate unreadable deletion vectors.
        if index_type == IndexType::Inverted {
            let segment = CreateIndexBuilder::new(
                &mut dataset,
                &["cat"],
                index_type,
                &ScalarIndexParams::for_builtin(builtin),
            )
            .index_uuid(Uuid::new_v4())
            .execute_uncommitted()
            .await
            .unwrap();
            // FTS stores its identities under a column named for its domain,
            // so a legacy FTS segment needs its files rewritten, not just its
            // version relabelled (see `as_legacy_row_id_fts_segment`).
            let legacy_segment = if index_type == IndexType::Inverted {
                crate::utils::test::as_legacy_row_id_fts_segment(&dataset, segment)
                    .await
                    .unwrap()
            } else {
                crate::utils::test::as_legacy_row_id_segment(segment)
            };
            let name = legacy_segment.name.clone();
            dataset
                .commit_existing_index_segments(&name, "cat", vec![legacy_segment])
                .await
                .unwrap();
        } else {
            dataset
                .create_index(
                    &["cat"],
                    index_type,
                    None,
                    &ScalarIndexParams::for_builtin(builtin),
                    true,
                )
                .await
                .unwrap();
        }

        // Update rewrites the first 25 rows under the same stable row ids,
        // leaving a deletion vector on the original fragment. Changes the
        // indexed column itself (`cat`), so the rewritten rows are unindexed
        // and `optimize_indices` below has something to merge.
        UpdateBuilder::new(Arc::new(dataset.clone()))
            .update_where("id < 25")
            .unwrap()
            .set("cat", "'updated'")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap();

        // Reload cold (nothing has cached the deletion vector), then remove the
        // deletion file the manifest still references so the next read fails.
        let mut dataset = DatasetBuilder::from_uri(test_uri).load().await.unwrap();
        let mut removed = 0;
        for fragment in dataset.get_fragments() {
            if let Some(deletion_file) = fragment.metadata().deletion_file.clone() {
                let path = deletion_file_path(
                    &dataset.table_state.base,
                    fragment.metadata().id,
                    &deletion_file,
                );
                dataset
                    .table_state
                    .object_store
                    .delete(&path)
                    .await
                    .unwrap();
                removed += 1;
            }
        }
        assert_eq!(
            removed, 1,
            "update should have left exactly one deletion file"
        );

        let error = dataset
            .optimize_indices(&OptimizeOptions::default())
            .await
            .unwrap_err();
        assert!(
            matches!(error, Error::IO { .. } | Error::NotFound { .. }),
            "optimize must fail when a deletion vector cannot be read, not \
             silently keep the deleted rows in the index: {error}"
        );
        assert!(error.to_string().contains("_deletions"), "{error}");
    }

    #[tokio::test]
    async fn test_optimize_scalar_no_unindexed_fragments() {
        let test_dir = TempStrDir::default();
        let test_uri = test_dir.as_str();

        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Utf8, false)]));
        let ids = StringArray::from_iter_values((0..32).map(|i| format!("song-{i}")));
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(ids)]).unwrap();
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema.clone());
        let mut dataset = Dataset::write(reader, test_uri, None).await.unwrap();

        dataset
            .create_index(
                &["id"],
                IndexType::BTree,
                Some("id_idx".into()),
                &ScalarIndexParams::default(),
                true,
            )
            .await
            .unwrap();

        let before = dataset.load_indices_by_name("id_idx").await.unwrap();
        assert_eq!(before.len(), 1);
        let original_uuid = before[0].uuid;
        let original_version = dataset.manifest.version;

        // `merge(1)` would historically rebuild the single existing segment
        // (steady state, nothing unindexed) and replace its UUID; with the
        // short-circuit it must skip work entirely.
        dataset
            .optimize_indices(&OptimizeOptions::merge(1))
            .await
            .unwrap();

        let after = dataset.load_indices_by_name("id_idx").await.unwrap();
        assert_eq!(after.len(), 1, "no new segment should be produced");
        assert_eq!(
            after[0].uuid, original_uuid,
            "no-op optimize must not churn the index UUID"
        );
        assert_eq!(
            dataset.manifest.version, original_version,
            "no-op optimize must not advance the dataset version"
        );

        // The default options also short-circuit (num_to_merge defaults to 1
        // when there is a single old segment).
        dataset
            .optimize_indices(&OptimizeOptions::default())
            .await
            .unwrap();
        let after_default = dataset.load_indices_by_name("id_idx").await.unwrap();
        assert_eq!(after_default[0].uuid, original_uuid);
        assert_eq!(dataset.manifest.version, original_version);
    }

    #[tokio::test]
    async fn test_optimize_empty_nested_scalar_index() {
        let test_dir = TempStrDir::default();
        let child_field = Arc::new(Field::new("child", DataType::Int32, false));
        let schema = Arc::new(Schema::new(vec![Field::new(
            "st",
            DataType::Struct(vec![child_field.clone()].into()),
            false,
        )]));
        let empty_batch = RecordBatch::new_empty(schema.clone());
        let reader = RecordBatchIterator::new(vec![Ok(empty_batch)], schema.clone());
        let mut dataset = Dataset::write(reader, test_dir.as_str(), None)
            .await
            .unwrap();

        dataset
            .create_index(
                &["st.child"],
                IndexType::BTree,
                Some("child_idx".to_string()),
                &ScalarIndexParams::default(),
                true,
            )
            .await
            .unwrap();

        let child_values = Arc::new(Int32Array::from(vec![0, 1, 2, 3]));
        let st_values = StructArray::from(vec![(
            child_field,
            child_values as Arc<dyn arrow_array::Array>,
        )]);
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(st_values)]).unwrap();
        dataset
            .append(
                RecordBatchIterator::new(vec![Ok(batch)], schema),
                Some(WriteParams {
                    max_rows_per_file: 2,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
        assert_eq!(dataset.get_fragments().len(), 2);

        dataset
            .optimize_indices(&OptimizeOptions::default())
            .await
            .unwrap();

        let stats = dataset.index_statistics("child_idx").await.unwrap();
        let stats: serde_json::Value = serde_json::from_str(&stats).unwrap();
        assert_eq!(stats["num_unindexed_rows"], 0);
        let result = dataset
            .scan()
            .filter("st.child = 3")
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(result.num_rows(), 1);
    }

    #[rstest]
    #[case::address_row_ids(false)]
    #[case::stable_row_ids(true)]
    #[tokio::test]
    async fn test_optimize_btree_no_duplicate_row_addr(#[case] use_stable_row_ids: bool) {
        let test_dir = TempStrDir::default();
        let test_uri = test_dir.as_str();

        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("payload", DataType::Int32, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![1])),
                Arc::new(Int32Array::from(vec![10])),
            ],
        )
        .unwrap();
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema.clone());
        let write_params = WriteParams {
            enable_stable_row_ids: use_stable_row_ids,
            ..Default::default()
        };
        let mut dataset = Dataset::write(reader, test_uri, Some(write_params))
            .await
            .unwrap();

        let params = ScalarIndexParams::for_builtin(BuiltinIndexType::BTree);
        dataset
            .create_index(
                &["id"],
                IndexType::BTree,
                Some("id_idx".into()),
                &params,
                true,
            )
            .await
            .unwrap();

        // Reordered source columns (payload, id) force the partial-schema
        // RewriteColumns path instead of a full row rewrite.
        let source_schema = Arc::new(Schema::new(vec![
            Field::new("payload", DataType::Int32, false),
            Field::new("id", DataType::Int32, false),
        ]));
        let source_batch = RecordBatch::try_new(
            source_schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![100])),
                Arc::new(Int32Array::from(vec![1])),
            ],
        )
        .unwrap();
        let merge_job =
            MergeInsertBuilder::try_new(Arc::new(dataset.clone()), vec!["id".to_string()])
                .unwrap()
                .when_matched(WhenMatched::UpdateAll)
                .try_build()
                .unwrap();
        let source_reader = Box::new(RecordBatchIterator::new(
            [Ok(source_batch)],
            source_schema.clone(),
        ));
        merge_job
            .execute(reader_to_stream(source_reader))
            .await
            .unwrap();

        // Build a delta BTree segment over the now-unindexed fragment.
        let mut dataset = DatasetBuilder::from_uri(test_uri).load().await.unwrap();
        dataset
            .optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();
        assert_eq!(
            dataset.load_indices_by_name("id_idx").await.unwrap().len(),
            2,
            "append must create a delta segment over the rewritten fragment"
        );

        // Force the old segment + delta segment to merge.
        dataset
            .optimize_indices(&OptimizeOptions::merge(2))
            .await
            .unwrap();

        let dataset = DatasetBuilder::from_uri(test_uri).load().await.unwrap();
        let rows = dataset
            .scan()
            .filter("id = 1")
            .unwrap()
            .project(&["id"])
            .unwrap()
            .try_into_batch()
            .await
            .unwrap()
            .num_rows();
        assert_eq!(rows, 1, "id = 1 must return exactly one row after merge");
    }

    async fn sorted_ids(dataset: &Dataset, filter: &str, use_index: bool) -> Vec<i32> {
        let mut scan = dataset.scan();
        scan.use_scalar_index(use_index)
            .filter(filter)
            .unwrap()
            .project(&["id"])
            .unwrap();
        let batch = scan.try_into_batch().await.unwrap();
        let mut ids = batch["id"]
            .as_primitive::<arrow::datatypes::Int32Type>()
            .values()
            .to_vec();
        ids.sort_unstable();
        ids
    }

    /// An in-place column rewrite takes fragment 1 out of the bloom filter
    /// segment, whose file keeps the fragment's zones and null rows; the
    /// default optimize indexes the fragment into the same segment again,
    /// and `IS NULL`, which the index answers exactly, must not return the
    /// rewritten row. With stable row ids the old data is still filtered by
    /// address, and after a deferred compaction it is judged at the addresses
    /// the compaction moved it to.
    #[rstest]
    #[case::address_row_ids(false, false)]
    #[case::stable_row_ids(true, false)]
    #[case::deferred_compaction(false, true)]
    #[case::stable_row_ids_deferred_compaction(true, true)]
    #[tokio::test]
    async fn test_optimize_bloomfilter_drops_null_rows_of_a_rewritten_fragment(
        #[case] enable_stable_row_ids: bool,
        #[case] compact_after_rewrite: bool,
    ) {
        let test_dir = TempStrDir::default();
        let test_uri = test_dir.as_str();

        // Four fragments of 50 rows; `value` is null where `id % 7 == 3`.
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("value", DataType::Int32, true),
            Field::new("tag", DataType::Int32, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from_iter_values(0..200)),
                Arc::new(Int32Array::from_iter(
                    (0..200).map(|id| (id % 7 != 3).then_some(id)),
                )),
                Arc::new(Int32Array::from_iter_values(0..200)),
            ],
        )
        .unwrap();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            test_uri,
            Some(WriteParams {
                max_rows_per_file: 50,
                enable_stable_row_ids,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        dataset
            .create_index(
                &["value"],
                IndexType::BloomFilter,
                Some("value_idx".into()),
                &ScalarIndexParams::for_builtin(BuiltinIndexType::BloomFilter),
                false,
            )
            .await
            .unwrap();

        // Row 52, a null in fragment 1, gets a value in place: the source
        // omits `tag`, so the merge patches the column.
        let source_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("value", DataType::Int32, true),
        ]));
        let source = RecordBatch::try_new(
            source_schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![52])),
                Arc::new(Int32Array::from(vec![5200])),
            ],
        )
        .unwrap();
        let (dataset, _) = MergeInsertBuilder::try_new(Arc::new(dataset), vec!["id".to_string()])
            .unwrap()
            .when_matched(WhenMatched::UpdateAll)
            .when_not_matched(WhenNotMatched::DoNothing)
            .write_mode(crate::dataset::MergeInsertWriteMode::RewriteColumns)
            .try_build()
            .unwrap()
            .execute_reader(RecordBatchIterator::new(vec![Ok(source)], source_schema))
            .await
            .unwrap();
        let mut dataset = dataset.as_ref().clone();
        assert_eq!(dataset.get_fragments().len(), 4, "the rewrite is in place");
        let segment = &dataset.load_indices_by_name("value_idx").await.unwrap()[0];
        assert_eq!(
            segment.fragment_bitmap.as_ref().unwrap(),
            &RoaringBitmap::from_iter([0, 2, 3])
        );

        let deleted = |id: &i32| compact_after_rewrite && ((90..100).contains(id) || *id >= 190);
        if compact_after_rewrite {
            // Deleting a fifth of fragments 1 and 3 makes them the compaction
            // candidates, in two groups since fragment 2 lies between them.
            // The deferred remap moves fragment 1's rows, row 52 among them,
            // to a fragment the segment does not cover, and fragment 3's to
            // one it does, which its file still addresses as fragment 3.
            dataset
                .delete("(id >= 90 AND id < 100) OR id >= 190")
                .await
                .unwrap();
            compact_files(
                &mut dataset,
                CompactionOptions {
                    target_rows_per_fragment: 50,
                    defer_index_remap: true,
                    ..Default::default()
                },
                None,
            )
            .await
            .unwrap();
            assert!(
                dataset
                    .load_index_by_name(lance_index::frag_reuse::FRAG_REUSE_INDEX_NAME)
                    .await
                    .unwrap()
                    .is_some()
            );
            assert!(dataset.get_fragment(1).is_none());
            assert!(dataset.get_fragment(3).is_none());
            let mut scan = dataset.scan();
            scan.with_row_address().filter("id = 180").unwrap();
            let batch = scan.try_into_batch().await.unwrap();
            let fragment_3_moved_to = (batch[lance_core::ROW_ADDR]
                .as_primitive::<arrow::datatypes::UInt64Type>()
                .value(0)
                >> 32) as u32;
            let segment = &dataset.load_indices_by_name("value_idx").await.unwrap()[0];
            assert_eq!(
                segment.fragment_bitmap.as_ref().unwrap(),
                &RoaringBitmap::from_iter([0, 2, fragment_3_moved_to])
            );
        }

        let nulls: Vec<i32> = (0..200)
            .filter(|id| id % 7 == 3 && *id != 52 && !deleted(id))
            .collect();
        assert_eq!(sorted_ids(&dataset, "value IS NULL", true).await, nulls);

        let indexed_files = indexed_data_files(&dataset, "value_idx").await;
        dataset
            .optimize_indices(&OptimizeOptions::default())
            .await
            .unwrap();
        assert_merged_not_rebuilt(&dataset, "value_idx", &indexed_files).await;
        let plan = dataset
            .scan()
            .filter("value IS NULL")
            .unwrap()
            .explain_plan(false)
            .await
            .unwrap();
        assert!(plan.contains("@value_idx(BloomFilter)"), "{plan}");

        assert_eq!(sorted_ids(&dataset, "value IS NULL", false).await, nulls);
        assert_eq!(sorted_ids(&dataset, "value IS NULL", true).await, nulls);
        assert_eq!(sorted_ids(&dataset, "value = 5200", true).await, vec![52]);
        // A value from every fragment: a filter keyed by the wrong domain, or
        // applied to the stored addresses of moved rows, drops live zones, and
        // the index then rules their rows out.
        for id in [0, 60, 120, 180] {
            assert_eq!(
                sorted_ids(&dataset, &format!("value = {id}"), true).await,
                vec![id]
            );
        }
    }

    #[tokio::test]
    async fn test_optimize_btree_merge_remaps_deferred_compaction() {
        let test_dir = TempStrDir::default();
        let test_uri = test_dir.as_str();

        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
        let make = |range: std::ops::Range<i32>| {
            RecordBatch::try_new(
                schema.clone(),
                vec![Arc::new(Int32Array::from_iter_values(range))],
            )
            .unwrap()
        };

        // Two fragments: [0, 50) and [50, 100).
        let reader =
            RecordBatchIterator::new(vec![Ok(make(0..50)), Ok(make(50..100))], schema.clone());
        let mut dataset = Dataset::write(
            reader,
            test_uri,
            Some(WriteParams {
                max_rows_per_file: 50,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        assert_eq!(dataset.get_fragments().len(), 2);

        let params = ScalarIndexParams::for_builtin(BuiltinIndexType::BTree);
        dataset
            .create_index(
                &["id"],
                IndexType::BTree,
                Some("id_idx".into()),
                &params,
                true,
            )
            .await
            .unwrap();

        // Deferred-remap compaction fuses the two fragments into one and leaves a
        // pending FragReuseIndex; the index segment is not eagerly remapped.
        compact_files(
            &mut dataset,
            CompactionOptions {
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();

        // Append a third fragment, left unindexed.
        let mut dataset = DatasetBuilder::from_uri(test_uri).load().await.unwrap();
        dataset
            .append(
                RecordBatchIterator::new(vec![Ok(make(100..150))], schema.clone()),
                None,
            )
            .await
            .unwrap();

        // Merge the deferred-remapped old segment with the new delta.
        dataset
            .optimize_indices(&OptimizeOptions::merge(2))
            .await
            .unwrap();

        let dataset = DatasetBuilder::from_uri(test_uri).load().await.unwrap();
        // A value from the compacted fragments must still be found via the index.
        let hit = dataset
            .scan()
            .filter("id = 25")
            .unwrap()
            .project(&["id"])
            .unwrap()
            .try_into_batch()
            .await
            .unwrap()
            .num_rows();
        assert_eq!(
            hit, 1,
            "compacted-then-merged row must remain queryable via the index"
        );
        let total = dataset
            .scan()
            .filter("id >= 0")
            .unwrap()
            .project(&["id"])
            .unwrap()
            .try_into_batch()
            .await
            .unwrap()
            .num_rows();
        assert_eq!(total, 150, "no rows may be lost across compaction + merge");
    }

    /// Build one Bitmap segment per fragment of `dataset` under `index_name`.
    async fn commit_bitmap_segment_per_fragment(dataset: &mut Dataset, index_name: &str) {
        let groups = dataset
            .get_fragments()
            .iter()
            .map(|frag| vec![frag.id() as u32])
            .collect::<Vec<_>>();
        commit_bitmap_segments(dataset, index_name, &groups).await;
    }

    /// One committed Bitmap segment per fragment group.
    async fn commit_bitmap_segments(dataset: &mut Dataset, index_name: &str, groups: &[Vec<u32>]) {
        let params = ScalarIndexParams::for_builtin(BuiltinIndexType::Bitmap);
        let mut staged = Vec::with_capacity(groups.len());
        for group in groups {
            staged.push(
                CreateIndexBuilder::new(dataset, &["cat"], IndexType::Bitmap, &params)
                    .name(index_name.into())
                    .fragments(group.clone())
                    .execute_uncommitted()
                    .await
                    .unwrap(),
            );
        }
        dataset
            .commit_existing_index_segments(index_name, "cat", staged)
            .await
            .unwrap();
    }

    /// Helper to determine whether `optimize_indices` merged the segments rather
    /// than rebuilding the index from scratch. Call it right before the optimize
    /// and pass the result to [`assert_merged_not_rebuilt`] after.
    ///
    /// Returns the base data files of every fragment the index's segments
    /// already cover. A rebuild re-reads them to index every row; a merge copies
    /// the segment entries and reads none of them. Also resets the object
    /// store's IO counters so the assertion sees only the optimize's reads.
    async fn indexed_data_files(dataset: &Dataset, index_name: &str) -> Vec<String> {
        let covered = dataset
            .load_indices_by_name(index_name)
            .await
            .unwrap()
            .iter()
            .filter_map(|segment| segment.fragment_bitmap.clone())
            .fold(RoaringBitmap::new(), |covered, bitmap| covered | bitmap);
        let files = dataset
            .get_fragments()
            .iter()
            .filter(|fragment| covered.contains(fragment.id() as u32))
            .flat_map(|fragment| {
                fragment
                    .metadata()
                    .files
                    .iter()
                    .map(|file| file.path.clone())
            })
            .collect::<Vec<_>>();
        assert!(
            !files.is_empty(),
            "the index must cover at least one fragment with data"
        );
        dataset
            .table_state
            .object_store
            .as_ref()
            .io_stats_incremental(); // Reset
        files
    }

    /// Pins that `optimize_indices` merged rather than rebuilt. Both produce the
    /// same rows and stamp; only a rebuild reads the already-indexed data files.
    /// `dataset` must be the handle that ran the optimize: the IO counters
    /// belong to its object store.
    async fn assert_merged_not_rebuilt(
        dataset: &Dataset,
        index_name: &str,
        indexed_files: &[String],
    ) {
        let rescanned = dataset
            .table_state
            .object_store
            .as_ref()
            .io_stats_incremental()
            .requests
            .into_iter()
            .filter(|request| {
                indexed_files
                    .iter()
                    .any(|file| request.path.as_ref().ends_with(file.as_str()))
            })
            .collect::<Vec<_>>();
        assert!(
            rescanned.is_empty(),
            "the optimize rebuilt the index instead of merging the segments: it read \
             already-indexed data files {rescanned:?}"
        );
        let segments = dataset.load_indices_by_name(index_name).await.unwrap();
        assert_eq!(
            segments.len(),
            1,
            "the optimize must consolidate every bitmap segment, got {segments:?}"
        );
    }

    fn id_cat_schema() -> Arc<Schema> {
        Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("cat", DataType::Utf8, false),
        ]))
    }

    /// `id` ascending, `cat` cycling through A/B/C.
    fn id_cat_batch(schema: &Arc<Schema>, range: std::ops::Range<i32>) -> RecordBatch {
        RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from_iter_values(range.clone())),
                Arc::new(StringArray::from_iter_values(
                    range.map(|i| ["A", "B", "C"][(i % 3) as usize]),
                )),
            ],
        )
        .unwrap()
    }

    async fn count_cat(dataset: &Dataset, cat: &str) -> usize {
        count_rows_where(dataset, &format!("cat = '{cat}'")).await
    }

    async fn count_rows_where(dataset: &Dataset, predicate: &str) -> usize {
        dataset
            .scan()
            .filter(predicate)
            .unwrap()
            .count_rows()
            .await
            .unwrap() as usize
    }

    /// `id` ascending, `cat` cycling through A/B/C/NULL.
    fn id_cat_nullable_batch(schema: &Arc<Schema>, range: std::ops::Range<i32>) -> RecordBatch {
        RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from_iter_values(range.clone())),
                Arc::new(StringArray::from_iter(
                    range.map(|i| ["A", "B", "C"].get((i % 4) as usize).copied()),
                )),
            ],
        )
        .unwrap()
    }

    /// The K-way merge over a nullable column: nulls must survive consolidation of
    /// several segments plus an unindexed tail, and `IS NULL` is served from
    /// `null_map`, which is filled separately from the value row sets.
    #[tokio::test]
    async fn test_optimize_bitmap_multi_segment_merge_keeps_nulls() {
        let test_dir = TempStrDir::default();
        let test_uri = test_dir.as_str();
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("cat", DataType::Utf8, true),
        ]));

        // 36 rows over three 12-row fragments; every fourth row is null.
        let reader = RecordBatchIterator::new(
            vec![
                Ok(id_cat_nullable_batch(&schema, 0..12)),
                Ok(id_cat_nullable_batch(&schema, 12..24)),
                Ok(id_cat_nullable_batch(&schema, 24..36)),
            ],
            schema.clone(),
        );
        let mut dataset = Dataset::write(
            reader,
            test_uri,
            Some(WriteParams {
                max_rows_per_file: 12,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        assert_eq!(dataset.get_fragments().len(), 3);

        commit_bitmap_segment_per_fragment(&mut dataset, "cat_idx").await;
        dataset
            .append(
                RecordBatchIterator::new(
                    vec![Ok(id_cat_nullable_batch(&schema, 36..48))],
                    schema.clone(),
                ),
                None,
            )
            .await
            .unwrap();

        let indexed_files = indexed_data_files(&dataset, "cat_idx").await;
        dataset
            .optimize_indices(&OptimizeOptions::merge(200))
            .await
            .unwrap();
        assert_merged_not_rebuilt(&dataset, "cat_idx", &indexed_files).await;

        let dataset = DatasetBuilder::from_uri(test_uri).load().await.unwrap();

        // 48 rows cycling A/B/C/NULL: 12 of each.
        for cat in ["A", "B", "C"] {
            assert_eq!(
                count_cat(&dataset, cat).await,
                12,
                "wrong row count for cat = {cat} after merging a nullable column"
            );
        }
        assert_eq!(
            count_rows_where(&dataset, "cat IS NULL").await,
            12,
            "nulls lost across the bitmap merge"
        );
        assert_eq!(
            count_rows_where(&dataset, "cat IS NOT NULL").await,
            36,
            "IS NOT NULL disagrees with the value row sets"
        );
        assert_eq!(dataset.scan().count_rows().await.unwrap(), 48);
    }

    /// A 200-way merge over three Bitmap segments plus an unindexed fragment must
    /// consolidate into one segment (via the N:1 segment-merge primitive) and keep
    /// every posting.
    #[tokio::test]
    async fn test_optimize_bitmap_multi_segment_merge_consolidates() {
        let test_dir = TempStrDir::default();
        let test_uri = test_dir.as_str();
        let schema = id_cat_schema();

        let reader = RecordBatchIterator::new(
            vec![
                Ok(id_cat_batch(&schema, 0..50)),
                Ok(id_cat_batch(&schema, 50..100)),
                Ok(id_cat_batch(&schema, 100..150)),
            ],
            schema.clone(),
        );
        let mut dataset = Dataset::write(
            reader,
            test_uri,
            Some(WriteParams {
                max_rows_per_file: 50,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        assert_eq!(dataset.get_fragments().len(), 3);

        commit_bitmap_segment_per_fragment(&mut dataset, "cat_idx").await;
        assert_eq!(
            dataset.load_indices_by_name("cat_idx").await.unwrap().len(),
            3
        );

        dataset
            .append(
                RecordBatchIterator::new(vec![Ok(id_cat_batch(&schema, 150..200))], schema.clone()),
                None,
            )
            .await
            .unwrap();

        let indexed_files = indexed_data_files(&dataset, "cat_idx").await;
        dataset
            .optimize_indices(&OptimizeOptions::merge(200))
            .await
            .unwrap();
        assert_merged_not_rebuilt(&dataset, "cat_idx", &indexed_files).await;

        let dataset = DatasetBuilder::from_uri(test_uri).load().await.unwrap();
        let segments = dataset.load_indices_by_name("cat_idx").await.unwrap();
        let expected_coverage = dataset
            .get_fragments()
            .iter()
            .map(|frag| frag.id() as u32)
            .collect::<RoaringBitmap>();
        assert_eq!(
            segments[0].fragment_bitmap.as_ref(),
            Some(&expected_coverage),
            "merged bitmap segment must cover every dataset fragment"
        );

        for (cat, expected) in [("A", 67), ("B", 67), ("C", 66)] {
            assert_eq!(
                count_cat(&dataset, cat).await,
                expected,
                "wrong row count for cat = {cat} after multi-segment bitmap merge"
            );
        }
    }

    /// A wide consolidation: 26 Bitmap delta segments merged into one by a single
    /// `optimize_indices` call, with no unindexed data on top.
    #[tokio::test]
    async fn test_optimize_bitmap_wide_consolidation() {
        let test_dir = TempStrDir::default();
        let test_uri = test_dir.as_str();
        let schema = id_cat_schema();

        let num_segments = 26;
        let rows_per_fragment = 12;
        let total_rows = num_segments * rows_per_fragment;
        let batches = (0..num_segments)
            .map(|i| {
                Ok(id_cat_batch(
                    &schema,
                    i * rows_per_fragment..(i + 1) * rows_per_fragment,
                ))
            })
            .collect::<Vec<_>>();
        let reader = RecordBatchIterator::new(batches, schema.clone());
        let mut dataset = Dataset::write(
            reader,
            test_uri,
            Some(WriteParams {
                max_rows_per_file: rows_per_fragment as usize,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        assert_eq!(dataset.get_fragments().len(), num_segments as usize);

        commit_bitmap_segment_per_fragment(&mut dataset, "cat_idx").await;
        assert_eq!(
            dataset.load_indices_by_name("cat_idx").await.unwrap().len(),
            num_segments as usize
        );

        let indexed_files = indexed_data_files(&dataset, "cat_idx").await;
        dataset
            .optimize_indices(&OptimizeOptions::merge(num_segments as usize))
            .await
            .unwrap();
        assert_merged_not_rebuilt(&dataset, "cat_idx", &indexed_files).await;

        let dataset = DatasetBuilder::from_uri(test_uri).load().await.unwrap();
        let segments = dataset.load_indices_by_name("cat_idx").await.unwrap();
        let expected_coverage = dataset
            .get_fragments()
            .iter()
            .map(|frag| frag.id() as u32)
            .collect::<RoaringBitmap>();
        assert_eq!(
            segments[0].fragment_bitmap.as_ref(),
            Some(&expected_coverage)
        );

        let per_cat = (total_rows / 3) as usize;
        for cat in ["A", "B", "C"] {
            assert_eq!(
                count_cat(&dataset, cat).await,
                per_cat,
                "wrong row count for cat = {cat} after wide bitmap consolidation"
            );
        }
    }

    /// Deferred-remap compaction leaves the bitmap segments pointing at retired
    /// fragment ids; a K-way segment merge must remap them through the
    /// FragReuseIndex instead of dropping or misattributing the rows.
    ///
    /// Null rows ride in `null_map`, which the merge fills separately from the
    /// value row sets, so they need remapping of their own and the nullable
    /// case is not covered by the other one.
    #[rstest]
    #[case::non_null(false)]
    #[case::nullable(true)]
    #[tokio::test]
    async fn test_optimize_bitmap_merge_remaps_deferred_compaction(#[case] nullable: bool) {
        let test_dir = TempStrDir::default();
        let test_uri = test_dir.as_str();
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("cat", DataType::Utf8, nullable),
        ]));
        // A/B/C cycling, with every fourth row null in the nullable case.
        let batch = |range: std::ops::Range<i32>| {
            if nullable {
                id_cat_nullable_batch(&schema, range)
            } else {
                id_cat_batch(&schema, range)
            }
        };

        let reader = RecordBatchIterator::new(
            vec![
                Ok(batch(0..50)),
                Ok(batch(50..100)),
                Ok(batch(100..150)),
                Ok(batch(150..200)),
            ],
            schema.clone(),
        );
        let mut dataset = Dataset::write(
            reader,
            test_uri,
            Some(WriteParams {
                max_rows_per_file: 50,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        // Two fragments per segment: compaction only ever bins fragments that
        // carry the same set of index segments, so one segment per fragment
        // would leave every bin a single fragment and plan no work at all.
        commit_bitmap_segments(&mut dataset, "cat_idx", &[vec![0, 1], vec![2, 3]]).await;

        compact_files(
            &mut dataset,
            CompactionOptions {
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();

        let mut dataset = DatasetBuilder::from_uri(test_uri).load().await.unwrap();
        // Every original fragment was retired, so each segment's postings now
        // need the FragReuseIndex to reach a live row.
        assert!(
            dataset.get_fragments().iter().all(|frag| frag.id() >= 4),
            "compaction must have retired every indexed fragment"
        );
        dataset
            .append(
                RecordBatchIterator::new(vec![Ok(batch(200..240))], schema.clone()),
                None,
            )
            .await
            .unwrap();

        let indexed_files = indexed_data_files(&dataset, "cat_idx").await;
        dataset
            .optimize_indices(&OptimizeOptions::merge(200))
            .await
            .unwrap();
        assert_merged_not_rebuilt(&dataset, "cat_idx", &indexed_files).await;

        let dataset = DatasetBuilder::from_uri(test_uri).load().await.unwrap();
        // 240 rows: A/B/C/NULL evenly when nullable, A/B/C otherwise.
        let (expected_per_cat, expected_nulls) = if nullable {
            ([60, 60, 60], 60)
        } else {
            ([80, 80, 80], 0)
        };
        for (cat, expected) in ["A", "B", "C"].into_iter().zip(expected_per_cat) {
            assert_eq!(
                count_cat(&dataset, cat).await,
                expected,
                "cat = {cat} lost or gained rows across deferred compaction + bitmap merge"
            );
        }
        assert_eq!(
            count_rows_where(&dataset, "cat IS NULL").await,
            expected_nulls,
            "null rows were not remapped across deferred compaction + bitmap merge"
        );
        assert_eq!(
            count_rows_where(&dataset, "cat IS NOT NULL").await,
            240 - expected_nulls,
            "IS NOT NULL disagrees with the value row sets after the remap"
        );
        assert_eq!(
            dataset.scan().count_rows().await.unwrap(),
            240,
            "no rows may be lost across compaction + bitmap merge"
        );
    }

    /// Stable-row-id update against an older Bitmap segment's fragment: the K-way
    /// merge must drop that segment's stale postings, not just the tail segment's.
    #[tokio::test]
    async fn test_optimize_bitmap_drops_stale_rows_across_segments_after_update() {
        use crate::dataset::UpdateBuilder;

        let test_dir = TempStrDir::default();
        let test_uri = test_dir.as_str();
        let schema = id_cat_schema();

        let reader = RecordBatchIterator::new(
            vec![
                Ok(id_cat_batch(&schema, 0..50)),
                Ok(id_cat_batch(&schema, 50..100)),
            ],
            schema.clone(),
        );
        let mut dataset = Dataset::write(
            reader,
            test_uri,
            Some(WriteParams {
                max_rows_per_file: 50,
                enable_stable_row_ids: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        commit_bitmap_segment_per_fragment(&mut dataset, "cat_idx").await;

        // Rows 0..25 live in the *older* segment's fragment; rewrite their cat.
        let res = UpdateBuilder::new(Arc::new(dataset.clone()))
            .update_where("id < 25")
            .unwrap()
            .set("cat", "'Z'")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap();
        let mut dataset = res.new_dataset.as_ref().clone();

        let indexed_files = indexed_data_files(&dataset, "cat_idx").await;
        // Explicitly select both segments to exercise the K-way merge.
        dataset
            .optimize_indices(&OptimizeOptions::merge(2))
            .await
            .unwrap();
        assert_merged_not_rebuilt(&dataset, "cat_idx", &indexed_files).await;

        let dataset = DatasetBuilder::from_uri(test_uri).load().await.unwrap();
        // ids 0..25 are now 'Z'; the remaining A/B/C counts come from ids 25..100.
        assert_eq!(count_cat(&dataset, "Z").await, 25, "updated rows missing");
        for (cat, expected) in [("A", 25), ("B", 25), ("C", 25)] {
            assert_eq!(
                count_cat(&dataset, cat).await,
                expected,
                "bitmap merge returned stale rows for cat = {cat}"
            );
        }
    }

    /// A column repack writes an indexed column's seed into the new file it
    /// moves the column to, which need not be the fragment's first file; the
    /// harvest has to find it there.
    #[tokio::test]
    async fn test_harvest_seeds_from_repacked_file() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int32, false),
            Field::new("b", DataType::Int32, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from_iter_values(0..20)),
                Arc::new(Int32Array::from_iter_values(0..20)),
            ],
        )
        .unwrap();
        let reader = RecordBatchIterator::new([Ok(batch)], schema);
        let mut dataset = Dataset::write(
            reader,
            "memory://",
            Some(WriteParams {
                max_rows_per_file: 10,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        for (name, expr) in [("c", "a + 1"), ("d", "a + 2")] {
            dataset
                .add_columns(
                    crate::dataset::NewColumnTransform::SqlExpressions(vec![(
                        name.into(),
                        expr.into(),
                    )]),
                    None,
                    None,
                )
                .await
                .unwrap();
        }
        let params = ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap)
            .with_params(&serde_json::json!({"use_seeds": true}));
        dataset
            .create_index(&["c"], IndexType::ZoneMap, None, &params, false)
            .await
            .unwrap();
        // [a, b] stays first; c and d move into one new file after it.
        let options = CompactionOptions {
            max_data_files_per_fragment: Some(2),
            scope: crate::dataset::optimize::CompactionScope::RepackColumns,
            ..Default::default()
        };
        compact_files(&mut dataset, options, None).await.unwrap();

        let fragments: Vec<Fragment> = dataset
            .get_fragments()
            .iter()
            .map(|fragment| fragment.metadata().clone())
            .collect();
        let c_id = dataset.schema().field("c").unwrap().id;
        assert!(
            !fragments[0].files[0].fields.contains(&c_id),
            "the indexed column is not in the first file: {:?}",
            fragments[0].files
        );
        let index = dataset
            .load_indices()
            .await
            .unwrap()
            .iter()
            .find(|index| index.fields == [c_id])
            .unwrap()
            .clone();
        let seeds = try_harvest_seeds(&dataset, &fragments, &index)
            .await
            .unwrap();
        assert!(seeds.is_some(), "the seed in the repacked file is found");
    }

    #[rstest]
    #[case::ivf_pq(VectorIndexParams::ivf_pq(4, 8, 8, MetricType::Dot, 10))]
    #[case::ivf_pq_legacy(VectorIndexParams::ivf_pq(4, 8, 8, MetricType::Dot, 10)
        .version(crate::index::vector::IndexFileVersion::Legacy)
        .clone())]
    #[case::ivf_hnsw_pq(VectorIndexParams::with_ivf_hnsw_pq_params(
        MetricType::Dot,
        IvfBuildParams::new(4),
        HnswBuildParams::default(),
        PQBuildParams::new(8, 8),
    ))]
    #[case::control_l2(VectorIndexParams::ivf_pq(4, 8, 8, MetricType::L2, 10))]
    #[case::control_cosine(VectorIndexParams::ivf_pq(4, 8, 8, MetricType::Cosine, 10))]
    #[tokio::test]
    async fn test_optimize_dot_pq_encodes_appended_rows_like_the_build(
        #[case] params: VectorIndexParams,
    ) {
        use lance_index::vector::DIST_COL;

        const NUM_ROWS: usize = 1000;
        const DIM: usize = 32;
        let vectors = Arc::new(
            FixedSizeListArray::try_new_from_values(
                generate_random_array_with_seed::<Float32Type>(NUM_ROWS * DIM, [7; 32]),
                DIM as i32,
            )
            .unwrap(),
        );
        let schema = Arc::new(Schema::new(vec![
            Field::new("i", DataType::Int32, false),
            Field::new(
                "vector",
                DataType::FixedSizeList(
                    Arc::new(Field::new("item", DataType::Float32, true)),
                    DIM as i32,
                ),
                true,
            ),
        ]));
        let batch = |offset: i32| {
            RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int32Array::from_iter_values(
                        offset..offset + NUM_ROWS as i32,
                    )),
                    vectors.clone(),
                ],
            )
            .unwrap()
        };

        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch(0))], schema.clone()),
            "memory://",
            None,
        )
        .await
        .unwrap();
        dataset
            .create_index(&["vector"], IndexType::Vector, None, &params, true)
            .await
            .unwrap();
        // The same vectors again, indexed by optimize as a delta segment.
        dataset
            .append(
                RecordBatchIterator::new([Ok(batch(NUM_ROWS as i32))], schema.clone()),
                None,
            )
            .await
            .unwrap();
        dataset
            .optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();
        assert_eq!(dataset.load_indices().await.unwrap().len(), 2);

        let query = Float32Array::from_iter_values((0..DIM).map(|d| (d % 5) as f32 / 5.0 - 0.4));
        let mut scanner = dataset.scan();
        scanner
            .nearest("vector", &query, 2 * NUM_ROWS)
            .unwrap()
            .nprobes(4)
            .project(&["i"])
            .unwrap();
        let results = scanner.try_into_batch().await.unwrap();
        assert_eq!(results.num_rows(), 2 * NUM_ROWS);
        let mut distances = vec![f32::NAN; 2 * NUM_ROWS];
        for (id, distance) in results["i"]
            .as_primitive::<arrow::datatypes::Int32Type>()
            .values()
            .iter()
            .zip(results[DIST_COL].as_primitive::<Float32Type>().values())
        {
            distances[*id as usize] = *distance;
        }
        // Row i and row i + NUM_ROWS hold the same vector in the same
        // partition, so with one codebook they must get the same codes.
        let differing = (0..NUM_ROWS)
            .filter(|&i| distances[i] != distances[i + NUM_ROWS])
            .count();
        assert_eq!(
            differing, 0,
            "{differing} of {NUM_ROWS} appended rows score unlike the identical built row"
        );
    }
}

#[cfg(test)]
mod vector_retention_tests;
