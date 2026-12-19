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
    IVFIndex, SteadyStateRebalance, VectorSegmentCompatibility, check_legacy_segment_readable,
    optimize_vector_indices, select_steady_state_rebalance, trailing_shared_model_segments,
    vector_segment_compatibility,
};
use super::vector::{LogicalVectorIndex, VectorIndexParams, details, fresh_vector_segment_params};
use super::{IndexSegmentBuilder, loading::DatasetIndexInternalExt};
use crate::dataset::Dataset;
use crate::dataset::index::LanceIndexStoreExt;
use crate::dataset::overlay::{collect_overlay_stale_rows_for_segment, overlaid_fragments};
use crate::dataset::rowids::{load_row_id_sequences, translate_addr_treemap_to_row_ids};
use crate::index::frag_reuse::{MergeClaim, tagged_merge_claim};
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
            )
            .await?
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
                &reference_index,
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

        let created_index = if let Some(created) = maybe_created {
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

            // The maintenance opener: a segment the tagged reader excludes
            // from the listing (its coverage was withdrawn) is still here,
            // opened as contributing nothing, so it can be replaced.
            let full_logical_index = dataset
                .open_logical_vector_index_for_maintenance(&field_path, &old_indices[0].name)
                .await?;
            let mut opened_indices_by_uuid = full_logical_index
                .iter()
                .map(|(metadata, index)| (metadata.uuid, (metadata.clone(), index.clone())))
                .collect::<std::collections::HashMap<_, _>>();
            let mut selected_metadatas = Vec::with_capacity(old_indices.len());
            let mut selected_indices = Vec::with_capacity(old_indices.len());
            for metadata in old_indices {
                let (selected_metadata, selected_index) = opened_indices_by_uuid.remove(&metadata.uuid).ok_or_else(|| {
                Error::index(format!(
                    "Append index: logical vector index '{}' does not contain requested segment {}",
                    old_indices[0].name, metadata.uuid
                ))
            })?;
                selected_metadatas.push(selected_metadata);
                selected_indices.push(selected_index);
            }
            let logical_index = LogicalVectorIndex::try_new(
                old_indices[0].name.clone(),
                field_path.clone(),
                selected_metadatas
                    .into_iter()
                    .zip(selected_indices)
                    .collect(),
            )?;

            if options.retrain || rebuild_dormant || options.max_rows_to_upgrade.is_some() {
                let (reference_metadata, reference_index) =
                    logical_index.iter().last().ok_or_else(|| {
                        Error::index(format!(
                            "Optimize vector index: logical index '{}' has no physical segments",
                            logical_index.name()
                        ))
                    })?;
                let params =
                    fresh_vector_segment_params(reference_metadata, reference_index.as_ref())?;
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
                    logical_index.name(),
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

            let ivf_view = logical_index.as_ivf()?;
            let compatibility =
                vector_segment_compatibility(&ivf_view, "optimizing logical vector index")?;
            // New rows would be indexed next to every segment, and the index
            // cannot be searched while one of them is unreadable.
            if !unindexed.is_empty() {
                for (_, index) in logical_index.iter() {
                    check_legacy_segment_readable(index.as_ref())?;
                }
            }
            let explicit_append = options.num_indices_to_merge == Some(0);
            // A rebalancing append weighs the newest segments that share a
            // model; if their partitions need no adjustment it still appends.
            let rebalancing_append_window = (explicit_append
                && options.enable_partition_rebalancing)
                .then(|| trailing_shared_model_segments(&ivf_view))
                .filter(|&num_segments| num_segments > 0);
            let default_append_for_heterogeneous_models = options.num_indices_to_merge.is_none()
                && compatibility == VectorSegmentCompatibility::QueryCompatibleModelsDiffer;
            // A legacy merge cannot drop the postings of rows an update moved
            // under their stable row ids (see `optimize_vector_indices`).
            let default_append_for_legacy_stable_row_ids = options.num_indices_to_merge.is_none()
                && dataset.manifest.uses_stable_row_ids()
                && logical_index
                    .iter()
                    .any(|(_, index)| index.as_any().is::<IVFIndex>());

            if !unindexed.is_empty()
                && ((explicit_append && rebalancing_append_window.is_none())
                    || default_append_for_heterogeneous_models
                    || default_append_for_legacy_stable_row_ids)
            {
                // CreateIndex commits append new segments at the end of the manifest's
                // stable index order. Reusing the current suffix model keeps consecutive
                // appends directly mergeable without requiring unrelated older segments
                // to share that model.
                let (reference_metadata, reference_index) =
                    logical_index.iter().last().ok_or_else(|| {
                        Error::index(format!(
                            "Optimize vector index: logical index '{}' has no physical segments",
                            logical_index.name()
                        ))
                    })?;
                return append_vector_segment(
                    dataset.as_ref(),
                    &field_path,
                    column.nullable,
                    reference_metadata,
                    reference_index,
                    unindexed,
                    options,
                )
                .await
                .map(Some);
            }

            // Append is a steady-state no-op when every fragment is already
            // indexed. Default optimize may still rebalance one segment.
            if unindexed.is_empty() && options.num_indices_to_merge == Some(0) {
                return Ok(None);
            }
            let steady_state_rebalance =
                if unindexed.is_empty() && options.num_indices_to_merge.is_none() {
                    let Some(rebalance) = select_steady_state_rebalance(&ivf_view, compatibility)?
                    else {
                        return Ok(None);
                    };
                    Some(rebalance)
                } else {
                    None
                };

            if let Some(SteadyStateRebalance::Segment(selected_segment_id)) = steady_state_rebalance
                && logical_index.num_segments() > 1
            {
                let removed_segment = old_indices
                .iter()
                .copied()
                .find(|metadata| metadata.uuid == selected_segment_id)
                .ok_or_else(|| {
                    Error::index(format!(
                        "Append index: logical vector index '{}' does not contain selected segment {}",
                        old_indices[0].name, selected_segment_id
                    ))
                })?;
                let (selected_metadata, selected_index) = logical_index
                .iter()
                .find(|(metadata, _)| metadata.uuid == selected_segment_id)
                .map(|(metadata, index)| (metadata.clone(), index.clone()))
                .ok_or_else(|| {
                    Error::index(format!(
                        "Append index: failed to materialize selected segment {} from logical vector index '{}'",
                        selected_segment_id, old_indices[0].name
                    ))
                })?;
                let selected_logical_index = LogicalVectorIndex::try_new(
                    old_indices[0].name.clone(),
                    field_path.clone(),
                    vec![(selected_metadata, selected_index)],
                )?;
                let selected_ivf_view = selected_logical_index.as_ivf()?;
                let (new_uuid, indices_merged, files) = Box::pin(optimize_vector_indices(
                    dataset.as_ref().clone(),
                    Option::<
                        lance_io::stream::RecordBatchStreamAdapter<
                            futures::stream::Empty<lance_core::Result<arrow_array::RecordBatch>>,
                        >,
                    >::None,
                    &field_path,
                    &selected_ivf_view,
                    options,
                ))
                .await?;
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
            } else {
                let mut frag_bitmap = base_unindexed_bitmap.clone();
                let num_segments_to_merge = rebalancing_append_window
                    .or(options.num_indices_to_merge)
                    .unwrap_or(logical_index.num_segments())
                    .min(logical_index.num_segments());
                let merge_start = logical_index
                    .num_segments()
                    .saturating_sub(num_segments_to_merge);
                let merge_logical_index = LogicalVectorIndex::try_new(
                    old_indices[0].name.clone(),
                    field_path.clone(),
                    logical_index
                        .iter()
                        .skip(merge_start)
                        .map(|(metadata, index)| (metadata.clone(), index.clone()))
                        .collect(),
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
                            merge_logical_index.results_are_row_addrs(),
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

                let removed_indices = old_indices[old_indices.len() - indices_merged..].to_vec();
                let new_dataset_version = removed_indices
                    .iter()
                    .map(|index| index.dataset_version)
                    .min()
                    .unwrap_or(dataset.manifest.version);
                // Metadata must come from an actual merge source. Older incompatible
                // segments outside the selected suffix may describe a different model.
                let (reference_metadata, reference_index) =
                    merge_logical_index.iter().last().ok_or_else(|| {
                        Error::index(
                            "Optimize vector index merge did not select a reference segment"
                                .to_string(),
                        )
                    })?;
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
                if tagged_coverage.is_none() && !reference_index.as_any().is::<IVFIndex>() {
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
    use super::*;
    use crate::index::test_util::append::{clustered_vector_batch, nearest_id};

    use crate::index::DatasetIndexExt;
    use crate::index::loading::DatasetIndexInternalExt;

    use arrow::datatypes::Float32Type;
    use arrow_array::cast::AsArray;
    use arrow_array::{
        Array, FixedSizeListArray, Float32Array, Int32Array, ListArray, RecordBatch,
        RecordBatchIterator, StringArray, StructArray, UInt64Array,
    };
    use arrow_buffer::OffsetBuffer;
    use arrow_schema::{DataType, Field, Schema};
    use futures::TryStreamExt;
    use lance_arrow::FixedSizeListArrayExt;

    use lance_file::version::LanceFileVersion;

    use lance_index::vector::hnsw::builder::HnswBuildParams;

    use lance_index::{
        IndexType,
        scalar::{BuiltinIndexType, InvertedIndexParams, ScalarIndexParams},
        vector::ivf::IvfBuildParams,
    };
    use lance_linalg::distance::MetricType;

    use rstest::rstest;

    use crate::dataset::WriteParams;
    use crate::dataset::optimize::{CompactionOptions, compact_files};
    use crate::dataset::transaction::{Operation, Transaction};
    use crate::index::CreateIndexBuilder;
    use crate::index::vector::VectorIndexParams;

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
}
