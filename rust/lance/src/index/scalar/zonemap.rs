// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use arrow_array::{BooleanArray, cast::AsArray, types::UInt64Type};
use arrow_schema::DataType;
use arrow_select::filter::filter_record_batch;
use futures::future::BoxFuture;
use futures::stream::BoxStream;
use futures::{FutureExt, StreamExt, TryStreamExt};
use lance_core::cache::LanceCache;
use lance_index::frag_reuse::CompactFragReuseIndex;
use lance_index::metrics::NoOpMetricsCollector;
use lance_index::progress::{IndexBuildProgress, NoopIndexBuildProgress};
use lance_index::scalar::lance_format::LanceIndexStore;
use lance_index::scalar::zonemap::{
    HarvestedZoneSeed, ReusedZones, ScannedZones, SeedOutcome, ZoneMapIndex, ZoneMapIndexBuilder,
    ZoneMapIndexBuilderParams, ZoneMapIndexVersion, ZoneMapSegmentBase, build_zonemap_segment,
    collect_zonemap_sources_with_remapping, merge_zonemap_indices_with_filters, train_zonemap_scan,
};
use lance_index::scalar::{
    CreatedIndex, IndexStore, SargableQuery, ScalarIndex, TrainingCriteria, TrainingOrdering,
};
use lance_io::storage::Path;
use lance_io::storage::Storage;
use lance_select::RowAddrTreeMap;
use lance_table::format::{Fragment, IndexMetadata};
use roaring::RoaringBitmap;

use super::merge::{SummaryMergePlan, SummaryTraining};
use super::segment_merge::{downcast_sources, open_dyn_sources};
use crate::index::append::SeedHarvester;
use crate::index::frag_reuse::StagedRemappingPlans;
use crate::index::scalar::{
    SCALAR_INDEX_PLUGIN_REGISTRY, TrainingRows, TrainingScanOptions, fragments_by_id,
    scan_training_data,
};
use crate::{
    Dataset, Error, Result,
    dataset::index::{
        IndexReadSchedulers, LanceIndexStoreExt, dataset_format_version, open_index_store,
    },
};

/// Recheck only the live fragments whose older staged metadata cannot prove
/// freshness. Reuse the writer's statistics and null tracking, and compare to
/// the raw file so that no FRI projection can be mistaken for physical coverage.
pub(in crate::index) async fn verify_staged_coverage(
    dataset: &Dataset,
    segment: &IndexMetadata,
    fragments: &RoaringBitmap,
) -> Result<RoaringBitmap> {
    let Some(details) = segment.index_details.as_ref() else {
        return Ok(RoaringBitmap::new());
    };
    let Some(field) = segment
        .keyed_field()
        .and_then(|id| dataset.schema().field_by_id(id))
    else {
        return Ok(RoaringBitmap::new());
    };
    let index_version = ZoneMapIndexVersion::from_metadata(segment.index_version as u32)?;
    let store = Arc::new(LanceIndexStore::from_dataset_for_existing(dataset, segment).await?);
    let (rows_per_zone, stores_null_bitmap) =
        ZoneMapIndex::load_merge_parameters(store.as_ref()).await?;
    let actual = ZoneMapIndex::load_zone_statistics(
        store.as_ref(),
        index_version,
        &std::collections::BTreeMap::new(),
    )
    .await?;
    let plugin = SCALAR_INDEX_PLUGIN_REGISTRY.get_plugin_by_details(details)?;
    let cache = LanceCache::no_cache();
    let actual_nulls = if stores_null_bitmap {
        let index = plugin
            .load_index(store, details, segment.index_version as u32, None, &cache)
            .await?;
        Some(
            index
                .search(&SargableQuery::IsNull(), &NoOpMetricsCollector)
                .await?,
        )
    } else {
        None
    };
    let column = dataset.schema().field_path(field.id)?;
    let criteria = TrainingCriteria::new(TrainingOrdering::Addresses).with_row_addr();
    let mut verified = RoaringBitmap::new();
    for id in fragments {
        let Some(fragment) = dataset.get_fragment(id as usize) else {
            continue;
        };
        let selected =
            BooleanArray::from_unary(actual["fragment_id"].as_primitive::<UInt64Type>(), |frag| {
                frag == u64::from(id)
            });
        let actual = filter_record_batch(&actual, &selected)?;
        let physical_rows = fragment.physical_rows().await? as u64;
        let scan = scan_training_data(
            dataset,
            &column,
            &criteria,
            Some(TrainingRows::Fragments(vec![fragment.metadata().clone()])),
            TrainingScanOptions {
                expected_rows: Some(physical_rows),
                ..Default::default()
            },
        )
        .await?;
        let expected = Arc::new(LanceIndexStore::with_format_version(
            Arc::new(Storage::memory()),
            Path::from("zonemap"),
            Arc::new(LanceCache::no_cache()),
            dataset_format_version(dataset),
        ));
        let created = build_zonemap_segment(
            ZoneMapSegmentBase::New(
                ZoneMapIndexBuilderParams::new(rows_per_zone).with_null_bitmap(stores_null_bitmap),
            ),
            &field.data_type(),
            ReusedZones::new(stores_null_bitmap),
            Some(scan),
            &HashMap::from([(u64::from(id), physical_rows)]),
            &[u64::from(id)],
            expected.as_ref(),
        )
        .await?;
        let rebuilt_version = ZoneMapIndexVersion::from_metadata(created.index_version)?;
        let rebuilt = ZoneMapIndex::load_zone_statistics(
            expected.as_ref(),
            rebuilt_version,
            &std::collections::BTreeMap::new(),
        )
        .await?;
        if actual.columns() != rebuilt.columns() {
            continue;
        }
        if let Some(actual_nulls) = &actual_nulls {
            let rebuilt = plugin
                .load_index(
                    expected,
                    &created.index_details,
                    created.index_version,
                    None,
                    &cache,
                )
                .await?;
            let rebuilt_nulls = rebuilt
                .search(&SargableQuery::IsNull(), &NoOpMetricsCollector)
                .await?;
            let deleted = fragment.get_deletion_vector().await?;
            let mut stored = actual_nulls.row_addrs().selected_rows().clone();
            stored.retain_fragments([id]);
            let Some(addresses) = stored.row_addrs() else {
                continue;
            };
            let visible = RowAddrTreeMap::from_iter(
                addresses
                    .filter(|addr| {
                        !deleted
                            .as_ref()
                            .is_some_and(|deleted| deleted.contains(addr.row_offset()))
                    })
                    .map(u64::from),
            );
            if &visible != rebuilt_nulls.row_addrs().selected_rows() {
                continue;
            }
        }
        verified.insert(id);
    }
    Ok(verified)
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
    // A legacy reference outside the sources only supplies append settings.
    if reference.index_version != ZoneMapIndexVersion::CURRENT as i32 {
        return Ok(false);
    }
    Ok(!same_merge_parameters(dataset, reference, segments).await?)
}

pub(super) async fn same_merge_parameters(
    dataset: &Dataset,
    reference: &IndexMetadata,
    segments: &[&IndexMetadata],
) -> Result<bool> {
    if segments
        .iter()
        .all(|segment| segment.uuid == reference.uuid)
    {
        return Ok(true);
    }
    let expected = stored_merge_parameters(dataset, reference).await?;
    for &segment in segments {
        if segment.uuid != reference.uuid
            && stored_merge_parameters(dataset, segment).await? != expected
        {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Combine only the retained zones with zones computed from the merge snapshot.
pub(super) async fn open_and_merge_segments(
    dataset: &Dataset,
    segments: &[&IndexMetadata],
    column: &str,
    plan: &SummaryMergePlan,
    staged: Option<&StagedRemappingPlans>,
    store: &dyn IndexStore,
    progress: &dyn IndexBuildProgress,
) -> Result<CreatedIndex> {
    let opened = open_dyn_sources(dataset, column, segments, staged).await?;
    let source_indices = downcast_sources::<ZoneMapIndex>(&opened, segments, "ZoneMap")?;
    let sources: Vec<_> = source_indices
        .into_iter()
        .zip(&plan.retained_fragments)
        .collect();
    let training = SummaryTraining {
        criteria: &opened[0].update_criteria().data_criteria,
        json: opened[0].as_any().downcast_ref(),
    };
    if plan.training_fragments.is_empty() {
        return training.wrap(merge_zonemap_indices_with_filters(&sources, store).await?);
    }
    let builder = collect_zonemap_sources_with_remapping(&sources, store).await?;
    let reference = segments[0];
    // Column seeds describe the raw JSON document, not the indexed path.
    let harvester = reference
        .index_details
        .as_deref()
        .filter(|_| training.json.is_none())
        .filter(|details| {
            SCALAR_INDEX_PLUGIN_REGISTRY
                .get_plugin_by_details(details)
                .is_ok_and(|plugin| plugin.might_use_seeds(details))
        })
        .and_then(|_| reference.keyed_field())
        .and_then(|id| SeedHarvester::for_field_id(dataset, id));
    assemble_segment(
        dataset,
        column,
        builder,
        &plan.training_fragments,
        harvester,
        training,
        store,
        progress,
    )
    .await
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

/// Most seed footers read at once by [`assemble_segment`]. The store's
/// parallelism bounds it below this; the cap keeps the window of raw seed
/// buffers small on stores that report hundreds of parallel slots.
const ZONEMAP_HARVEST_CONCURRENCY_CAP: usize = 16;

pub fn harvest_concurrency(dataset: &Dataset) -> usize {
    dataset
        .table_state
        .storage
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

/// Decided fragments per scan in [`assemble_segment`]. One scanner
/// pipelines its fragments' reads and is planned once, so fragments are
/// scanned in batches of this many rather than one scanner per fragment.
const ZONEMAP_SCAN_BATCH_FRAGMENTS: usize = 16;

/// Most batches scanned at once. Each scan already reads at the store's
/// parallelism; a second one in flight only covers the gap between batches.
const ZONEMAP_SCAN_CONCURRENCY_CAP: usize = 2;

fn scan_concurrency(dataset: &Dataset) -> usize {
    (dataset.table_state.storage.io_parallelism() / 16).clamp(1, ZONEMAP_SCAN_CONCURRENCY_CAP)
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
    training: SummaryTraining<'a>,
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
            fragments.push(plan.fragment);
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
        let scan = training
            .scan(
                dataset,
                column,
                if masked {
                    TrainingRows::RowAddrs(mask)
                } else {
                    TrainingRows::Fragments(fragments.into_iter().cloned().collect())
                },
                TrainingScanOptions {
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

/// Assemble one segment over `fragments`, fragment by fragment: each reads
/// its seed, folds the records that fit the target zones, and leaves only
/// what the seed did not cover to a scan. Decided fragments are scanned in
/// batches of [`ZONEMAP_SCAN_BATCH_FRAGMENTS`], each batch as soon as it is
/// decided, so scanning overlaps the seed reads of later fragments. Up to
/// [`harvest_concurrency`] seeds are read at once and [`scan_concurrency`]
/// batches scanned at once; results fold in fragment order, and a raw seed
/// buffer is held only until its fragment is decided.
#[allow(clippy::too_many_arguments)]
async fn assemble_segment(
    dataset: &Dataset,
    column: &str,
    builder: ZoneMapIndexBuilder,
    fragments: &[Fragment],
    harvester: Option<SeedHarvester<'_>>,
    training: SummaryTraining<'_>,
    store: &dyn IndexStore,
    progress: &dyn IndexBuildProgress,
) -> Result<CreatedIndex> {
    let rows_per_zone = builder.rows_per_zone();
    let keep_positions = builder.keeps_null_positions();
    let data_type = builder.value_type();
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
                    training,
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
    progress
        .stage_start("write_zonemap_index", None, "files")
        .await?;
    let created = builder.write_with_new_zones(reused, scanned, store).await?;
    progress.stage_complete("write_zonemap_index").await?;
    training.wrap(created)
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
    assemble_segment(
        dataset,
        column,
        ZoneMapSegmentBase::New(params).into_builder(data_type, &[])?,
        &fragments,
        harvester,
        SummaryTraining {
            criteria,
            json: None,
        },
        store,
        progress,
    )
    .await
}

/// A single-segment update drops refreshed zones by their stored fragment IDs.
/// Rebuild if older addresses still in the file can translate into the newly
/// scanned fragments. The manifest coverage may already have withdrawn those
/// old fragments after a column rewrite.
pub(in crate::index) fn refresh_overlaps_remapped_zones(
    index: &dyn ScalarIndex,
    reuse: &CompactFragReuseIndex,
    refreshed: &RoaringBitmap,
) -> Result<bool> {
    let index = index
        .as_any()
        .downcast_ref::<ZoneMapIndex>()
        .ok_or_else(|| Error::internal("ZoneMap refresh requires a ZoneMap segment"))?;
    let mut sources = refreshed.clone();
    // Walk backwards through compaction so this also finds sources that
    // reached a refreshed fragment through more than one rewrite.
    for version in reuse.details.versions.iter().rev() {
        for group in &version.groups {
            if !group.changed_row_addrs.is_empty()
                && group
                    .new_frags
                    .iter()
                    .any(|fragment| sources.contains(fragment.id as u32))
            {
                sources.extend(group.old_frags.iter().map(|fragment| fragment.id as u32));
            }
        }
    }
    sources -= refreshed;
    // Both sets must stay in the stored address domain. Included fragments
    // are already translated through FRI and would miss these old sources.
    Ok(!sources.is_empty() && !index.stored_fragment_ids()?.is_disjoint(&sources))
}

/// Append `unindexed` fragments to the ZoneMap segment `reference_index`,
/// reusing their write seeds where usable when `harvest` is set. `None`
/// when the reference is not a ZoneMap segment, in which case the generic
/// update path applies.
#[allow(clippy::too_many_arguments)]
pub(in crate::index) async fn update_segment(
    dataset: &Dataset,
    reference_index: &Arc<dyn ScalarIndex>,
    reference: &IndexMetadata,
    column: &str,
    unindexed: &[Fragment],
    criteria: &TrainingCriteria,
    harvest: bool,
    store: &dyn IndexStore,
) -> Result<Option<CreatedIndex>> {
    let Some(zone_map) = reference_index.as_any().downcast_ref::<ZoneMapIndex>() else {
        return Ok(None);
    };
    let harvester = if harvest {
        reference
            .keyed_field()
            .and_then(|field_id| SeedHarvester::for_field_id(dataset, field_id))
    } else {
        None
    };
    let refreshed: Vec<u64> = unindexed.iter().map(|fragment| fragment.id).collect();
    let builder =
        ZoneMapSegmentBase::Update(zone_map).into_builder(zone_map.value_type(), &refreshed)?;
    assemble_segment(
        dataset,
        column,
        builder,
        unindexed,
        harvester,
        SummaryTraining {
            criteria,
            json: None,
        },
        store,
        &NoopIndexBuildProgress,
    )
    .await
    .map(Some)
}

/// Read the physical parameters the merger uses, without reading the zones.
pub(in crate::index) async fn stored_merge_parameters(
    dataset: &Dataset,
    index: &IndexMetadata,
) -> Result<(u64, bool)> {
    let store = LanceIndexStore::from_dataset_for_existing(dataset, index).await?;
    ZoneMapIndex::load_merge_parameters(&store).await
}

/// The persisted null-position policy of a ZoneMap segment, read from its
/// index file's schema metadata (one footer read, served from the file
/// metadata cache afterwards). `true` unless the index was created with
/// `store_null_bitmap: false`; an index without the key (legacy or default)
/// keeps the default.
#[cfg(test)]
pub async fn stored_null_bitmap_policy(dataset: &Dataset, index: &IndexMetadata) -> Result<bool> {
    let (_, store_null_bitmap) = stored_merge_parameters(dataset, index).await?;
    Ok(store_null_bitmap)
}

/// Like `stored_null_bitmap_policy`, but reuses `shared` so concurrent
/// lookups against the same backing store respect that store's `io_parallelism`.
pub async fn stored_null_bitmap_policy_with_schedulers(
    dataset: &Dataset,
    index: &IndexMetadata,
    shared: &IndexReadSchedulers,
) -> Result<bool> {
    let store = open_index_store(dataset, index, Some(shared)).await?;
    let (_, store_null_bitmap) = ZoneMapIndex::load_merge_parameters(&store).await?;
    Ok(store_null_bitmap)
}

#[cfg(test)]
mod tests {
    use super::verify_staged_coverage;
    use crate::{Dataset, dataset::WriteParams, index::DatasetIndexExt};
    use arrow::buffer::NullBuffer;
    use arrow_array::cast::AsArray;
    use arrow_array::types::{Int32Type, UInt32Type};
    use arrow_array::{
        ArrayRef, Int32Array, RecordBatch, RecordBatchIterator, StructArray, UInt64Array,
        new_null_array,
    };
    use arrow_schema::{DataType, Field};
    use lance_file::version::LanceFileVersion;
    use lance_index::IndexType;
    use lance_index::scalar::{BuiltinIndexType, ScalarIndexParams};
    use rstest::rstest;
    use std::sync::Arc;

    #[rstest]
    #[case::vector(Field::new(
        "vector",
        DataType::new_fixed_size_list(DataType::Float32, 2, true),
        true
    ))]
    #[case::map(Field::new_map(
        "tags",
        "entries",
        Field::new("key", DataType::Utf8, false),
        Field::new("value", DataType::Int32, true),
        false,
        true,
    ))]
    #[tokio::test]
    async fn test_zonemap_on_struct_with_nested_child(
        #[case] child: Field,
        #[values(false, true)] store_null_bitmap: bool,
    ) {
        let values = new_null_array(child.data_type(), 4);
        let payload = StructArray::new(
            vec![child].into(),
            vec![values],
            Some(NullBuffer::from(vec![false, true, true, true])),
        );
        let ids: ArrayRef = Arc::new(Int32Array::from(vec![0, 1, 2, 3]));
        let batch =
            RecordBatch::try_from_iter([("id", ids), ("payload", Arc::new(payload))]).unwrap();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            "memory://",
            Some(WriteParams {
                data_storage_version: Some(LanceFileVersion::V2_2),
                max_rows_per_file: 2,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let params = ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap).with_params(
            &serde_json::json!({"rows_per_zone": 2, "store_null_bitmap": store_null_bitmap}),
        );
        let segment = dataset
            .create_index(&["payload"], IndexType::ZoneMap, None, &params, false)
            .await
            .unwrap();
        let zones = dataset
            .statistics()
            .zone_statistics(&segment.name)
            .await
            .unwrap();
        assert_eq!(
            zones["null_count"].as_primitive::<UInt32Type>().values(),
            &[1, 0]
        );
        for bound in ["min", "max"] {
            assert_eq!(zones[bound].data_type(), batch["payload"].data_type());
            assert_eq!(zones[bound].null_count(), 2);
        }
        let null_rows = dataset
            .statistics()
            .zone_null_rows(&segment.name)
            .await
            .unwrap();
        assert_eq!(
            null_rows,
            store_null_bitmap.then(|| UInt64Array::from(vec![0]))
        );
        for (filter, expected) in [
            ("payload IS NULL", vec![0]),
            ("payload IS NOT NULL", vec![1, 2, 3]),
        ] {
            let mut scan = dataset.scan();
            scan.project(&["id"]).unwrap().filter(filter).unwrap();
            if store_null_bitmap || filter == "payload IS NULL" {
                let plan = scan.explain_plan(false).await.unwrap();
                assert!(
                    plan.contains("ScalarIndexQuery") && plan.contains("ZoneMap"),
                    "{filter}: {plan}"
                );
            }
            let result = scan.try_into_batch().await.unwrap();
            assert_eq!(result["id"].as_primitive::<Int32Type>().values(), &expected);
        }
        let fragments = dataset.fragment_bitmap();
        let verified = verify_staged_coverage(&dataset, &segment, fragments)
            .await
            .unwrap();
        assert_eq!(&verified, fragments.as_ref());
    }
}
