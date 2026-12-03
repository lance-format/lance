// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};

use arrow_schema::DataType;
use futures::future::BoxFuture;
use futures::stream::BoxStream;
use futures::{FutureExt, StreamExt, TryStreamExt};
use itertools::Itertools;
use lance_index::frag_reuse::CompactFragReuseIndex;
use lance_index::progress::{IndexBuildProgress, NoopIndexBuildProgress};
use lance_index::scalar::lance_format::LanceIndexStore;
use lance_index::scalar::zonemap::{
    HarvestedZoneSeed, ReusedZones, ScannedZones, SeedOutcome, ZoneMapIndex, ZoneMapIndexBuilder,
    ZoneMapIndexBuilderParams, ZoneMapIndexVersion, ZoneMapSegmentBase, train_zonemap_scan,
    write_zonemap_segment,
};
use lance_index::scalar::{CreatedIndex, IndexStore, TrainingCriteria};
use lance_select::RowAddrTreeMap;
use lance_table::format::{Fragment, IndexMetadata};
use roaring::RoaringBitmap;

use super::segment_merge::{SegmentMerge, downcast_sources, effective_coverage, open_dyn_sources};
use crate::index::append::{SeedHarvester, fragment_reuse_affects_segments};
use crate::index::scalar::{
    IndexDetails, TrainingRows, TrainingScanOptions, fetch_index_details, scan_training_data,
};
use crate::{Dataset, Error, Result, dataset::index::LanceIndexStoreExt};

/// Whether the format, build settings or a pending legacy remap require
/// rebuilding the selected zones. A legacy remap may split a zone without
/// enough information to recover exact v1 NULL/NaN counts.
pub(in crate::index) async fn requires_rebuild(
    dataset: &Dataset,
    segments: &[&IndexMetadata],
    frag_reuse_index: Option<&CompactFragReuseIndex>,
) -> Result<bool> {
    if let Some(reuse) = frag_reuse_index
        && fragment_reuse_affects_segments(reuse, segments.iter().copied())
    {
        return Ok(true);
    }
    let Some(&reference) = segments.first() else {
        return Ok(false);
    };
    requires_rebuild_from_metadata(dataset, reference, segments).await
}

/// Whether the sources need rebuilding to match the current format and reference settings.
pub(in crate::index) async fn requires_rebuild_from_metadata(
    dataset: &Dataset,
    reference: &IndexMetadata,
    segments: &[&IndexMetadata],
) -> Result<bool> {
    if segments
        .iter()
        .any(|segment| segment.index_version != ZoneMapIndexVersion::CURRENT as i32)
    {
        return Ok(true);
    }
    if segments
        .iter()
        .all(|segment| segment.uuid == reference.uuid)
    {
        return Ok(false);
    }
    let expected = stored_merge_parameters(dataset, reference).await?;
    for &segment in segments {
        if segment.uuid != reference.uuid
            && stored_merge_parameters(dataset, segment).await? != expected
        {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Merge one caller-defined group of source ZoneMap segments into a single segment.
pub(in crate::index) async fn merge_segments(
    dataset: &Dataset,
    segments: Vec<IndexMetadata>,
    staged: Option<&crate::index::frag_reuse::StagedRemappingPlans>,
) -> Result<IndexMetadata> {
    let merge = SegmentMerge::new(dataset, "ZoneMap", &segments)?;
    let source_coverages = effective_coverage(dataset, merge.segments())?;
    let mut fragment_bitmap = RoaringBitmap::new();
    for coverage in &source_coverages {
        fragment_bitmap |= coverage;
    }

    let opened = open_dyn_sources(dataset, merge.field_path(), merge.segments(), staged).await?;
    let source_indices = downcast_sources::<ZoneMapIndex>(&opened, merge.segments(), "ZoneMap")?;
    let sources: Vec<_> = source_indices.into_iter().zip(&source_coverages).collect();

    let (new_uuid, new_store) = merge.new_store(dataset)?;
    let created_index = ZoneMapIndexBuilder::from_segments(&sources, &RoaringBitmap::new())?
        .write_segment(ReusedZones::default(), ScannedZones::default(), &new_store)
        .await?;

    Ok(merge.build_metadata(
        new_uuid,
        dataset.manifest.version,
        fragment_bitmap,
        created_index,
    ))
}

/// What a seed-aware segment build reused and scanned, recorded for tests.
#[cfg(test)]
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SeedReuseReport {
    /// Fragments whose every zone came from whole seed records.
    pub reused_fragments: Vec<u64>,
    /// Fragments with some zones from seeds and scanned intervals.
    pub partial_fragments: Vec<u64>,
    pub reused_records: usize,
    pub zones_from_seeds: usize,
    /// Fragments scanned whole.
    pub scanned_fragments: Vec<u64>,
    /// Physical rows selected for the scan (whole fragments plus intervals).
    pub scanned_rows: u64,
    /// Scans issued: batches of decided fragments with rows left to read.
    pub scans: usize,
    /// Most raw seed bytes owned by the build at any one moment (live
    /// ownership, decremented when a fragment's buffer is dropped).
    pub max_live_seed_bytes: usize,
    /// Most fragment harvests in flight at once (the task bound; one
    /// harvest may issue several storage reads).
    pub max_concurrent_harvests: usize,
    /// The harvest concurrency the build ran with.
    pub harvest_concurrency: usize,
    /// Raw seed bytes harvested over the whole build.
    pub total_seed_bytes: usize,
    /// Whether a physical row mask was given to the scan.
    pub masked: bool,
}

#[cfg(test)]
tokio::task_local! {
    /// Collects one [`SeedReuseReport`] per seed-aware segment build.
    pub static SEED_REUSE_REPORTS: std::sync::Mutex<Vec<SeedReuseReport>>;
}

/// The physical row count of `fragment`, established before any seed
/// decision so every zone's length is known. Resolved through
/// [`FileFragment::physical_rows`], which serves the manifest's count
/// without I/O only when the manifest's writer version makes it
/// trustworthy and otherwise reads a data file's footer.
async fn physical_rows(dataset: &Dataset, fragment: &Fragment) -> Result<u64> {
    let file_fragment = dataset.get_fragment(fragment.id as usize).ok_or_else(|| {
        Error::invalid_input(format!("fragment {} is not in the dataset", fragment.id))
    })?;
    Ok(file_fragment.physical_rows().await? as u64)
}

/// Most seed footers read at once by [`collect_segment_zones`]. The store's
/// parallelism bounds it below this; the cap keeps the window of raw seed
/// buffers small on stores that report hundreds of parallel slots.
const ZONEMAP_HARVEST_CONCURRENCY_CAP: usize = 16;

pub fn harvest_concurrency(dataset: &Dataset) -> usize {
    dataset
        .table_state
        .object_store
        .io_parallelism()
        .clamp(1, ZONEMAP_HARVEST_CONCURRENCY_CAP)
}

/// Live counts of a bounded harvest: fragments in flight and raw seed bytes
/// held (read and not yet folded), each with its peak.
#[derive(Default)]
struct HarvestCounters {
    in_flight: AtomicUsize,
    max_in_flight: AtomicUsize,
    live_seed_bytes: AtomicUsize,
    max_live_seed_bytes: AtomicUsize,
}

impl HarvestCounters {
    fn enter(&self) -> InFlightHarvest<'_> {
        let live = self.in_flight.fetch_add(1, Ordering::Relaxed) + 1;
        self.max_in_flight.fetch_max(live, Ordering::Relaxed);
        InFlightHarvest(self)
    }

    fn hold(&self, bytes: usize) {
        let live = self.live_seed_bytes.fetch_add(bytes, Ordering::Relaxed) + bytes;
        self.max_live_seed_bytes.fetch_max(live, Ordering::Relaxed);
    }

    fn release(&self, bytes: usize) {
        self.live_seed_bytes.fetch_sub(bytes, Ordering::Relaxed);
    }
}

struct InFlightHarvest<'a>(&'a HarvestCounters);

impl Drop for InFlightHarvest<'_> {
    fn drop(&mut self) {
        self.0.in_flight.fetch_sub(1, Ordering::Relaxed);
    }
}

/// Decided fragments per scan in [`collect_segment_zones`]. One scanner
/// pipelines its fragments' reads and is planned once, so fragments are
/// scanned in batches of this many rather than one scanner per fragment.
const ZONEMAP_SCAN_BATCH_FRAGMENTS: usize = 16;

/// Most batches scanned at once. Each scan already reads at the store's
/// parallelism; a second one in flight only covers the gap between batches.
const ZONEMAP_SCAN_CONCURRENCY_CAP: usize = 2;

fn scan_concurrency(dataset: &Dataset) -> usize {
    (dataset.table_state.object_store.io_parallelism() / 16).clamp(1, ZONEMAP_SCAN_CONCURRENCY_CAP)
}

/// How a fragment's rows are read once its seed is decided.
enum FragmentScan {
    /// Every target zone came from the seed.
    None,
    /// The fragment is read whole.
    Whole,
    /// Only these physical rows are read: the seed records that cross a
    /// target boundary.
    Intervals(RowAddrTreeMap),
}

/// One fragment's seed decision, made before any of its rows are read.
struct FragmentPlan<'a> {
    fragment: &'a Fragment,
    physical_rows: u64,
    /// Zones this fragment's seed supplied, if any.
    reused: ReusedZones,
    scan: FragmentScan,
    scanned_rows: u64,
    seed_bytes: usize,
}

/// A batch of decided fragments with the zone pieces their scan produced.
struct BatchResult<'a> {
    plans: Vec<FragmentPlan<'a>>,
    scanned: Option<ScannedZones>,
}

/// Decide one fragment: read its seed, fold the records that fit the
/// target zones, and leave the rest to a scan of this fragment alone. The
/// raw seed buffer is released before the plan is returned.
#[allow(clippy::too_many_arguments)]
fn plan_fragment<'a>(
    dataset: &'a Dataset,
    harvester: Option<&'a SeedHarvester<'a>>,
    fragment: &'a Fragment,
    counters: &'a HarvestCounters,
    rows_per_zone: u64,
    data_type: &'a DataType,
    keep_positions: bool,
    legacy_storage: bool,
) -> BoxFuture<'a, Result<FragmentPlan<'a>>> {
    async move {
        let _in_flight = counters.enter();
        let physical_rows = physical_rows(dataset, fragment).await?;
        let mut reused = ReusedZones::new(keep_positions);
        let mut seed_bytes = 0;
        let seed = match harvester {
            Some(harvester) => harvester.harvest(fragment).await?,
            None => None,
        };
        let outcome = match seed {
            Some(seed) => {
                seed_bytes = seed.bytes.len();
                counters.hold(seed_bytes);
                // A deletion file would mix physical and live populations in one
                // zone, and V1 storage cannot take a physical mask: those
                // fragments are reused whole or scanned whole.
                let allow_partial = !legacy_storage && fragment.deletion_file.is_none();
                let harvested = HarvestedZoneSeed {
                    seed,
                    physical_rows,
                };
                let outcome = reused.reuse(&harvested, rows_per_zone, data_type, allow_partial);
                drop(harvested);
                counters.release(seed_bytes);
                outcome?
            }
            None => SeedOutcome::Rejected,
        };
        let base_addr = fragment.id << 32;
        let (scan, scanned_rows) = match outcome {
            SeedOutcome::Complete => (FragmentScan::None, 0),
            SeedOutcome::Partial(intervals) => {
                let mut mask = RowAddrTreeMap::new();
                let mut rows = 0;
                for interval in intervals {
                    rows += interval.end - interval.start;
                    mask.insert_range(base_addr + interval.start..base_addr + interval.end);
                }
                (FragmentScan::Intervals(mask), rows)
            }
            SeedOutcome::Rejected => (FragmentScan::Whole, physical_rows),
        };
        Ok(FragmentPlan {
            fragment,
            physical_rows,
            reused,
            scan,
            scanned_rows,
            seed_bytes,
        })
    }
    .boxed()
}

/// Read, in one scan, the rows the `plans` of a batch left to it and cut
/// them into their fragments' target zones. Whole fragments and interval
/// fragments share the scan through one physical mask; a batch with
/// nothing to scan reads nothing.
fn scan_batch<'a>(
    dataset: &'a Dataset,
    column: &'a str,
    criteria: &'a TrainingCriteria,
    data_type: &'a DataType,
    rows_per_zone: u64,
    keep_positions: bool,
    plans: Result<Vec<FragmentPlan<'a>>>,
) -> BoxFuture<'a, Result<BatchResult<'a>>> {
    async move {
        let plans = plans?;
        let mut fragments = Vec::new();
        let mut physical_rows = HashMap::new();
        let mut mask = RowAddrTreeMap::new();
        let mut masked = false;
        let mut batch_rows = 0u64;
        for plan in &plans {
            match &plan.scan {
                FragmentScan::None => continue,
                FragmentScan::Whole => {
                    let base_addr = plan.fragment.id << 32;
                    mask.insert_range(base_addr..base_addr + plan.physical_rows);
                }
                FragmentScan::Intervals(intervals) => {
                    mask |= intervals;
                    masked = true;
                }
            }
            fragments.push(plan.fragment.clone());
            physical_rows.insert(plan.fragment.id, plan.physical_rows);
            batch_rows += plan.scanned_rows;
        }
        if fragments.is_empty() {
            return Ok(BatchResult {
                plans,
                scanned: None,
            });
        }
        // Only interval fragments need the mask; without one the whole
        // fragments are read as such, which V1 storage also accepts. The
        // batch's own row count is the progress total: nothing counts the
        // dataset per batch.
        let scan = scan_training_data(
            dataset,
            column,
            criteria,
            Some(TrainingRows::Fragments(fragments)),
            TrainingScanOptions {
                physical_rows: masked.then_some(mask),
                expected_rows: Some(batch_rows),
                ..Default::default()
            },
        )
        .await?;
        let scanned = train_zonemap_scan(
            data_type,
            rows_per_zone,
            keep_positions,
            physical_rows,
            scan,
        )
        .await?;
        Ok(BatchResult {
            plans,
            scanned: Some(scanned),
        })
    }
    .boxed()
}

/// Collect new zone statistics over `fragments`, fragment by fragment: each reads
/// its seed, folds the records that fit the target zones, and leaves only
/// what the seed did not cover to a scan. Decided fragments are scanned in
/// batches of [`ZONEMAP_SCAN_BATCH_FRAGMENTS`], each batch as soon as it is
/// decided, so scanning overlaps the seed reads of later fragments. Up to
/// [`harvest_concurrency`] seeds are read at once and [`scan_concurrency`]
/// batches scanned at once; results fold in fragment order, and a raw seed
/// buffer is held only until its fragment is decided.
#[allow(clippy::too_many_arguments)]
async fn collect_segment_zones(
    dataset: &Dataset,
    column: &str,
    rows_per_zone: u64,
    keep_positions: bool,
    data_type: &DataType,
    fragments: &[Fragment],
    harvester: Option<SeedHarvester<'_>>,
    criteria: &TrainingCriteria,
    progress: &dyn IndexBuildProgress,
) -> Result<(ReusedZones, ScannedZones)> {
    let legacy_storage = dataset.manifest.data_storage_format.lance_file_format()
        == lance_file::version::ConcreteFileVersion::V1;
    let counters = HarvestCounters::default();
    let harvester = harvester.as_ref();
    let concurrency = harvest_concurrency(dataset);
    let scans = scan_concurrency(dataset);
    // Type-erased so the enclosing future's `Send` bound does not depend
    // on the stages' borrowed lifetimes.
    let mut results: BoxStream<'_, Result<BatchResult<'_>>> =
        futures::stream::iter(fragments.iter())
            .map(|fragment| {
                plan_fragment(
                    dataset,
                    harvester,
                    fragment,
                    &counters,
                    rows_per_zone,
                    data_type,
                    keep_positions,
                    legacy_storage,
                )
            })
            .buffered(concurrency)
            .try_chunks(ZONEMAP_SCAN_BATCH_FRAGMENTS)
            .map(|plans| {
                scan_batch(
                    dataset,
                    column,
                    criteria,
                    data_type,
                    rows_per_zone,
                    keep_positions,
                    plans.map_err(|err| err.1),
                )
            })
            .buffered(scans)
            .boxed();

    let mut reused = ReusedZones::new(keep_positions);
    let mut scanned = ScannedZones::default();
    let mut scanned_fragments: Vec<u64> = Vec::new();
    let mut scanned_rows = 0u64;
    let mut total_seed_bytes = 0usize;
    let mut scan_count = 0usize;
    progress.stage_start("train_zones", None, "rows").await?;
    while let Some(BatchResult {
        plans,
        scanned: pieces,
    }) = results.try_next().await?
    {
        for plan in plans {
            total_seed_bytes += plan.seed_bytes;
            scanned_rows += plan.scanned_rows;
            if !matches!(plan.scan, FragmentScan::None) {
                scanned_fragments.push(plan.fragment.id);
            }
            reused.merge(plan.reused);
        }
        if let Some(pieces) = pieces {
            scan_count += 1;
            scanned.merge(pieces);
        }
    }
    // The pipeline is drained; release its borrow of the counters.
    drop(results);
    progress.stage_complete("train_zones").await?;
    #[cfg(test)]
    let masked = !legacy_storage && !scanned_fragments.is_empty();
    let max_live_seed_bytes = counters.max_live_seed_bytes.into_inner();
    let max_concurrent_harvests = counters.max_in_flight.into_inner();
    log::info!(
        "zone map segment for {column}: {} fragments from seeds, {} partly, {} scanned in {scan_count} scans ({scanned_rows} rows, {} seed records, {total_seed_bytes} seed bytes, at most {max_live_seed_bytes} held at once over {max_concurrent_harvests} concurrent harvests)",
        reused.reused_fragments.len(),
        reused.partial_fragments.len(),
        scanned_fragments.len(),
        reused.reused_records
    );
    #[cfg(test)]
    let _ = SEED_REUSE_REPORTS.try_with(|reports| {
        reports.lock().unwrap().push(SeedReuseReport {
            reused_fragments: reused.reused_fragments.clone(),
            partial_fragments: reused.partial_fragments.clone(),
            reused_records: reused.reused_records,
            zones_from_seeds: reused.num_zones(),
            scanned_fragments: scanned_fragments.clone(),
            scanned_rows,
            scans: scan_count,
            max_live_seed_bytes,
            max_concurrent_harvests,
            harvest_concurrency: concurrency,
            total_seed_bytes,
            masked,
        })
    });
    Ok((reused, scanned))
}

/// The fragments with these ids, in id order, erroring on an unknown id.
fn fragments_by_id(dataset: &Dataset, ids: Vec<u32>) -> Result<Vec<Fragment>> {
    let ids: Vec<u32> = ids.into_iter().sorted().dedup().collect();
    ids.iter()
        .zip(dataset.get_frags_from_ordered_ids(&ids))
        .map(|(id, fragment)| {
            fragment.map(|f| f.metadata().clone()).ok_or_else(|| {
                Error::invalid_input_source(format!("No fragment with id {}", id).into())
            })
        })
        .collect()
}

/// Train a new ZoneMap segment over `fragment_ids` (all fragments when
/// `None`), reusing the write seeds those fragments already carry and
/// scanning only the rows they do not cover.
#[allow(clippy::too_many_arguments)]
pub(in crate::index) async fn build_segment_with_seeds(
    dataset: &Dataset,
    column: &str,
    params: ZoneMapIndexBuilderParams,
    data_type: &DataType,
    fragment_ids: Option<Vec<u32>>,
    criteria: &TrainingCriteria,
    store: &dyn IndexStore,
    progress: &dyn IndexBuildProgress,
) -> Result<CreatedIndex> {
    progress.stage_start("load_data", None, "rows").await?;
    let fragments = match fragment_ids {
        Some(ids) => fragments_by_id(dataset, ids)?,
        None => dataset.fragments().as_ref().clone(),
    };
    // An index that does not request seeds reads none, as on update.
    let harvester = params
        .use_seeds_for(data_type)
        .then(|| SeedHarvester::for_column(dataset, column))
        .flatten();
    progress.stage_complete("load_data").await?;
    let (reused, scanned) = collect_segment_zones(
        dataset,
        column,
        params.rows_per_zone(),
        params.store_null_bitmap(),
        data_type,
        &fragments,
        harvester,
        criteria,
        progress,
    )
    .await?;
    progress
        .stage_start("write_zonemap_index", None, "files")
        .await?;
    let created = write_zonemap_segment(
        ZoneMapSegmentBase::New(params),
        data_type,
        reused,
        scanned,
        &[],
        store,
    )
    .await?;
    progress.stage_complete("write_zonemap_index").await?;
    Ok(created)
}

pub(in crate::index) enum ZoneMapOptimizeSources<'a> {
    /// Combine zones using each segment's live coverage.
    Merge(&'a [&'a IndexMetadata]),
    /// Append to a single segment whose stored zones still use the addresses
    /// in its provenance. Query-time translation continues to use that history.
    CarryTagged(&'a IndexMetadata),
}

/// Merge existing segments and append `unindexed` fragments in one segment write.
/// Existing zones are combined in memory; new zones reuse seeds where available.
/// Every source must be a ZoneMap index; a mismatched type is an error.
pub(in crate::index) async fn open_and_merge_segments(
    dataset: &Dataset,
    sources: ZoneMapOptimizeSources<'_>,
    column: &str,
    unindexed: &[Fragment],
    criteria: &TrainingCriteria,
    harvest: bool,
    store: &dyn IndexStore,
) -> Result<CreatedIndex> {
    let segments = match &sources {
        ZoneMapOptimizeSources::Merge(segments) => *segments,
        ZoneMapOptimizeSources::CarryTagged(segment) => std::slice::from_ref(segment),
    };
    let reference = segments.first().ok_or_else(|| {
        Error::invalid_input("ZoneMap update requires at least one source segment")
    })?;
    let opened = open_dyn_sources(dataset, column, segments, None).await?;
    let indices = downcast_sources::<ZoneMapIndex>(&opened, segments, "ZoneMap")?;
    let first = indices[0];
    let data_type = first.value_type();
    let harvester = if harvest {
        reference
            .keyed_field()
            .and_then(|field_id| SeedHarvester::for_field_id(dataset, field_id))
    } else {
        None
    };
    let refreshed: Vec<u64> = unindexed.iter().map(|fragment| fragment.id).collect();
    let builder = match sources {
        ZoneMapOptimizeSources::Merge(segments) => {
            if first.version() != ZoneMapIndexVersion::CURRENT {
                return Err(Error::not_supported(
                    "cannot append data to a legacy ZoneMap segment; rebuild it first",
                ));
            }
            let coverages = effective_coverage(dataset, segments)?;
            let sources: Vec<_> = indices.into_iter().zip(&coverages).collect();
            let refreshed = refreshed
                .iter()
                .filter_map(|&fragment| u32::try_from(fragment).ok())
                .collect();
            Some(ZoneMapIndexBuilder::from_segments(&sources, &refreshed)?)
        }
        ZoneMapOptimizeSources::CarryTagged(_) => None,
    };
    let keep_positions = builder.as_ref().map_or_else(
        || first.has_null_bitmap(),
        ZoneMapIndexBuilder::keeps_null_positions,
    );
    let (reused, scanned) = collect_segment_zones(
        dataset,
        column,
        first.rows_per_zone(),
        keep_positions,
        data_type,
        unindexed,
        harvester,
        criteria,
        &NoopIndexBuildProgress,
    )
    .await?;
    if let Some(builder) = builder {
        builder.write_segment(reused, scanned, store).await
    } else {
        write_zonemap_segment(
            ZoneMapSegmentBase::Update(first),
            data_type,
            reused,
            scanned,
            &refreshed,
            store,
        )
        .await
    }
}

/// Read the physical parameters the merger uses, without reading the zones.
pub(in crate::index) async fn stored_merge_parameters(
    dataset: &Dataset,
    index: &IndexMetadata,
) -> Result<(u64, bool)> {
    let store = LanceIndexStore::from_dataset_for_existing(dataset, index).await?;
    ZoneMapIndex::load_merge_parameters(&store).await
}

/// Restore the reference settings without opening the stored zones.
pub(in crate::index) async fn load_build_parameters(
    dataset: &Dataset,
    column: &str,
    reference: &IndexMetadata,
) -> Result<ZoneMapIndexBuilderParams> {
    let (rows_per_zone, store_null_bitmap) = stored_merge_parameters(dataset, reference).await?;
    let details = fetch_index_details(dataset, column, reference).await?;
    let use_seeds = IndexDetails(details.clone())
        .get_plugin()?
        .might_use_seeds(&details);
    Ok(ZoneMapIndexBuilderParams::new(rows_per_zone)
        .with_null_bitmap(store_null_bitmap)
        .with_use_seeds(use_seeds))
}

/// The zone values match the scan output, including descriptors for blob columns.
pub(in crate::index) fn training_value_type(field: &lance_core::datatypes::Field) -> DataType {
    lance_core::datatypes::BlobHandling::default()
        .unload_if_needed(field.clone())
        .data_type()
}

/// The persisted null-position policy of a ZoneMap segment, read from its
/// index file's schema metadata (one footer read, served from the file
/// metadata cache afterwards). `true` unless the index was created with
/// `store_null_bitmap: false`; an index without the key (legacy or default)
/// keeps the default.
pub async fn stored_null_bitmap_policy(dataset: &Dataset, index: &IndexMetadata) -> Result<bool> {
    let (_, store_null_bitmap) = stored_merge_parameters(dataset, index).await?;
    Ok(store_null_bitmap)
}
