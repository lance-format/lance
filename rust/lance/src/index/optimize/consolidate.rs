// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Bounded vector consolidation using the existing optimize execution stages.

use super::*;
use crate::dataset::fragment::FileFragment;
use crate::index::vector::StageParams;
use arrow_array::cast::AsArray;
use arrow_array::{Array, FixedSizeListArray, RecordBatch, UInt32Array};
use arrow_schema::DataType;
use arrow_select::concat::concat;
use futures::TryStreamExt;
use lance_arrow::list::ListArrayExt;
use lance_arrow::{FixedSizeListArrayExt, RecordBatchExt};
use lance_index::vector::VectorIndex;
use lance_index::vector::bq::builder::RabitQuantizer;
use lance_index::vector::kmeans::{KMeans, KMeansParams, compute_partitions_arrow_array};
use lance_index::vector::pq::ProductQuantizer;
use lance_index::vector::quantizer::Quantization;
use lance_index::vector::sq::ScalarQuantizer;
use lance_index::vector::sq::builder::{SqInputSpace, SqModel};
use lance_linalg::distance::DistanceType;
use lance_linalg::kernels::normalize_fsl;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::seq::index as rand_index;

/// Maximum rows allowed in any single consolidated Flat sub-index output
/// partition (`400k` rows = `500.49 MiB` RQ payload, safely below PE's
/// `800 MiB` default read limit).
pub const MAX_CONSOLIDATED_PARTITION_ROWS: usize = 400_000;
/// Target child partition size when selectively sub-splitting an oversized Flat
/// sub-index partition.
pub const TARGET_SPLIT_PARTITION_ROWS: usize = 300_000;
/// Maximum rows allowed in any single consolidated HNSW sub-index output
/// partition (`2 * 1,048,576 = 2,097,152` rows, matching the full `K_ref = 1`
/// range of `recommended_num_partitions` for HNSW's `1 << 20` default target).
pub(super) const HNSW_MAX_CONSOLIDATED_PARTITION_ROWS: usize = 2 * (1 << 20);
/// Target child partition size when selectively sub-splitting an oversized HNSW
/// sub-index partition (`1,048,576` rows, matching HNSW's default
/// `target_partition_size()`).
pub(super) const HNSW_TARGET_SPLIT_PARTITION_ROWS: usize = 1 << 20;
/// Global hard partition growth ceiling enforced when selectively sub-splitting
/// skew-capped consolidations. Existing shared models that already have
/// `K_ref > 8_000` are preserved unchanged when no partition needs splitting,
/// but never grown past `K_ref`.
pub const MAX_CONSOLIDATED_PARTITIONS_CEILING: usize = 8_000;
/// Maximum recursive sub-split depth before failing closed on unsplittable skew.
pub const MAX_SPLIT_DEPTH: usize = 4;
/// Maximum vectors materialized in memory when running local k-means on one
/// oversized partition (`32,768` × `2048`-D Float16 = `128 MiB` ceiling).
pub const MAX_SPLIT_SAMPLE_VECTORS: usize = 32_768;
/// Maximum vectors emitted per flattened chunk during streaming multivector
/// skew verification so a single wide `List<FixedSizeList>` batch cannot blow
/// memory.
const MAX_FLATTENED_BATCH_VECTORS: usize = 8_192;

/// Unified partition-count bound: `K_max = max(K_ref, min(2 * K_ref, 8_000))`.
///
/// Allows shared models that already exceed `8,000` centroids to consolidate
/// unchanged when no partition exceeds `P_max`, while preventing selective
/// sub-splits from growing `K` beyond `8,000` (or beyond `K_ref` if already
/// above `8,000`).
pub fn consolidated_partition_cap(k_ref: usize) -> usize {
    k_ref.max(
        k_ref
            .saturating_mul(2)
            .min(MAX_CONSOLIDATED_PARTITIONS_CEILING),
    )
}

/// Per-sub-index `(p_max, target_split)` skew limits.
///
/// Flat IVF sub-indices target `4,096`–`8,192` rows/partition and use the
/// `400,000`-row ceiling (`300,000`-row split target). HNSW sub-indices target
/// `1,048,576` (`1 << 20`) rows/partition by default and use `2,097,152`
/// (`2 * (1 << 20)`) as their skew ceiling (`1,048,576` split target) so
/// normally sized HNSW indexes consolidate cleanly.
pub(super) fn consolidation_skew_limits(
    sub_index_type: lance_index::vector::v3::subindex::SubIndexType,
) -> (usize, usize) {
    match sub_index_type {
        lance_index::vector::v3::subindex::SubIndexType::Flat => {
            (MAX_CONSOLIDATED_PARTITION_ROWS, TARGET_SPLIT_PARTITION_ROWS)
        }
        lance_index::vector::v3::subindex::SubIndexType::Hnsw => (
            HNSW_MAX_CONSOLIDATED_PARTITION_ROWS,
            HNSW_TARGET_SPLIT_PARTITION_ROWS,
        ),
    }
}

/// Whether `options` ask for a consolidation: bounded, of selected segments,
/// or of each segment behind the current minor version.
pub fn is_consolidation(options: &OptimizeOptions) -> bool {
    options.max_rows_to_consolidate.is_some()
        || options.segments_to_consolidate.is_some()
        || options.max_rows_to_upgrade.is_some()
}

pub(super) fn validate_options(options: &OptimizeOptions) -> Result<()> {
    if let Some(selected) = &options.segments_to_consolidate
        && (selected.is_empty()
            || selected.iter().collect::<HashSet<_>>().len() != selected.len()
            || options
                .index_names
                .as_ref()
                .is_none_or(|names| names.len() != 1)
            || options.max_rows_to_consolidate.is_some())
    {
        return Err(Error::invalid_input(
            "a segment selection needs distinct segments and exactly one index name, and takes no row budget",
        ));
    }
    if options.max_rows_to_upgrade.is_some()
        && (options.max_rows_to_upgrade == Some(0)
            || options.max_rows_to_consolidate.is_some()
            || options.segments_to_consolidate.is_some()
            || options.max_rows_per_segment.is_some())
    {
        return Err(Error::invalid_input(
            "an upgrade needs a positive row budget, and takes no consolidation budget, segment selection or max_rows_per_segment",
        ));
    }
    if !is_consolidation(options) {
        return Ok(());
    }
    // Only a selection packs its output into several segments.
    let segment_limit_allowed = options.segments_to_consolidate.is_some();
    if options.max_rows_to_consolidate == Some(0)
        || options.max_rows_per_task == Some(0)
        || options.max_rows_per_segment == Some(0)
        || options.retrain
        || options.enable_partition_rebalancing
        || options.num_indices_to_merge.is_some()
        || (options.max_rows_per_segment.is_some() && !segment_limit_allowed)
    {
        return Err(Error::invalid_input(
            "consolidation requires positive row limits, cannot be combined with retrain, partition rebalancing or num_indices_to_merge, and takes max_rows_per_segment only with a segment selection",
        ));
    }
    Ok(())
}

pub(super) async fn plan_index(
    plan: &mut OptimizeIndicesPlan,
    dataset: &Dataset,
    segments: &[&IndexMetadata],
    options: &OptimizeOptions,
    tagged: bool,
) -> Result<()> {
    let named = options.index_names.is_some();
    let reference = segments.last().expect("nonempty index");
    if let Some(budget) = options.max_rows_to_upgrade {
        return plan_upgrades(plan, dataset, segments, budget, options, tagged).await;
    }
    if !segment_has_vector_details(reference) || tagged {
        if named {
            return Err(Error::not_supported(
                "consolidation requires a vector index without tagged fragment reuse",
            ));
        }
        return Ok(());
    }
    let (field_path, _) = index_field_path(dataset, reference).await?;
    let explicit = options.segments_to_consolidate.as_ref();
    let candidates = match explicit {
        Some(uuids) => {
            let found = segments
                .iter()
                .copied()
                .filter(|segment| uuids.contains(&segment.uuid))
                .collect::<Vec<_>>();
            if found.len() < uuids.len() {
                log::warn!(
                    "Consolidation of index '{}' skips {} selected segments it no longer has",
                    reference.name,
                    uuids.len() - found.len()
                );
            }
            found
        }
        None => segments.to_vec(),
    };
    // A selection is not bounded: the caller chose the work.
    let budget = options.max_rows_to_consolidate.unwrap_or(u64::MAX);
    plan_selection(
        plan,
        dataset,
        &field_path,
        candidates,
        budget,
        if explicit.is_some() {
            Selection::Explicit
        } else {
            Selection::Budgeted
        },
        options,
    )
    .await?;
    Ok(())
}

/// One output of an upgrade: the segments it replaces and the live fragments
/// their rows are in.
pub(super) struct UpgradeUnit<'a> {
    pub segments: Vec<&'a IndexMetadata>,
    coverage: RoaringBitmap,
    /// Fragments no segment of the index covers, taken by a segment that does
    /// not record its coverage.
    unclaimed: Vec<u32>,
    /// Whether the unit is one segment whose recorded coverage is current, so
    /// that it is rebuilt and committed as a consolidation is. Any other unit
    /// is the single-process optimize of its segments.
    pub alone: bool,
}

/// The outputs an upgrade of one index writes, oldest first: one for each
/// segment it rebuilds. Segments whose rows a compaction put in the same
/// fragment cannot be rebuilt apart, and share an output.
pub(super) async fn upgrade_units<'a>(
    dataset: &Dataset,
    segments: &[&'a IndexMetadata],
    tagged: bool,
) -> Result<Vec<UpgradeUnit<'a>>> {
    if !segments
        .iter()
        .any(|segment| segment_is_behind(&dataset.manifest, segment))
    {
        return Ok(Vec::new());
    }
    let live = dataset.load_fragment_bitmap().await?;
    // A stored bitmap is not coverage under a tagged history.
    let derived = if tagged {
        tagged_segment_coverage(dataset, segments, None).await?
    } else {
        None
    };
    let reuse = dataset.open_frag_reuse_index(&NoOpMetricsCollector).await?;
    let recorded = segments
        .iter()
        .map(|segment| match &derived {
            Some(derived) => Some(derived.get(&segment.uuid).cloned().unwrap_or_default()),
            None => segment.effective_fragment_bitmap(&live),
        })
        .collect::<Vec<_>>();
    let mut unclaimed = live.into_owned();
    for coverage in recorded.iter().flatten() {
        unclaimed -= coverage;
    }

    // Group the segments that share a fragment.
    let mut group = (0..segments.len()).collect::<Vec<_>>();
    fn root(group: &mut [usize], mut index: usize) -> usize {
        while group[index] != index {
            group[index] = group[group[index]];
            index = group[index];
        }
        index
    }
    let mut owner: HashMap<u32, usize> = HashMap::new();
    for (index, coverage) in recorded.iter().enumerate() {
        for fragment in coverage.as_ref().unwrap_or(&unclaimed) {
            if let Some(other) = owner.insert(fragment, index) {
                let (first, second) = (root(&mut group, other), root(&mut group, index));
                group[second.max(first)] = second.min(first);
            }
        }
    }

    let mut units: BTreeMap<usize, UpgradeUnit<'a>> = BTreeMap::new();
    for (index, segment) in segments.iter().enumerate() {
        let unit = units
            .entry(root(&mut group, index))
            .or_insert_with(|| UpgradeUnit {
                segments: Vec::new(),
                coverage: RoaringBitmap::new(),
                unclaimed: Vec::new(),
                alone: !tagged,
            });
        match &recorded[index] {
            Some(coverage) => unit.coverage |= coverage,
            None => {
                unit.coverage |= &unclaimed;
                unit.unclaimed = unclaimed.iter().collect();
                unit.alone = false;
            }
        }
        unit.alone &= unit.segments.is_empty()
            && !reuse
                .as_ref()
                .is_some_and(|reuse| fragment_reuse_affects_segments(reuse, [*segment]));
        unit.segments.push(segment);
    }
    Ok(units
        .into_values()
        .filter(|unit| {
            // Its segments are rebuilt into one output, so an upgrade takes
            // the unit only if that keeps every segment's index version.
            !unit.coverage.is_empty()
                && unit.segments.iter().all(|segment| {
                    segment.index_version == unit.segments[0].index_version
                        && !rebuild_changes_index_version(&dataset.manifest, segment)
                })
                && unit
                    .segments
                    .iter()
                    .any(|segment| segment_is_behind(&dataset.manifest, segment))
        })
        .collect())
}

/// Plan the rebuild of each segment of one index that is behind the current
/// minor version, oldest first, while `budget` physical rows last; a segment
/// that does not fit waits. An upgrade keeps the index's segments as they
/// are: see [`upgrade_units`].
async fn plan_upgrades(
    plan: &mut OptimizeIndicesPlan,
    dataset: &Dataset,
    segments: &[&IndexMetadata],
    mut budget: u64,
    options: &OptimizeOptions,
    tagged: bool,
) -> Result<()> {
    let named = options.index_names.is_some();
    let units = upgrade_units(dataset, segments, tagged).await?;
    let Some(first) = units.first().map(|unit| unit.segments[0]) else {
        return Ok(());
    };
    let (field_path, _) = index_field_path(dataset, first).await?;
    for unit in &units {
        let segment = unit.segments[0];
        let allowance = budget;
        let planned = if !unit.alone {
            plan_unit_rebuild(plan, dataset, unit, allowance).await
        } else if segment_has_vector_details(segment) {
            plan_selection(
                plan,
                dataset,
                &field_path,
                unit.segments.clone(),
                allowance,
                Selection::Upgrade,
                options,
            )
            .await
        } else {
            plan_scalar_upgrade(plan, dataset, &unit.segments, allowance, options).await
        };
        match planned {
            Ok(0) => {
                log::warn!(
                    "Upgrade of index '{}' leaves segment {} for a later pass: it does not fit the remaining budget of {budget} rows",
                    segment.name,
                    segment.uuid
                );
            }
            Ok(rows) => {
                budget = budget.saturating_sub(rows);
            }
            Err(error @ Error::NotSupported { .. }) if !named => {
                log::warn!(
                    "Skipping upgrade of segment {} of index '{}': {error}",
                    segment.uuid,
                    segment.name
                );
            }
            Err(error) => return Err(error),
        }
    }
    Ok(())
}

/// Plan the rebuild of a unit by the single-process optimize of its segments,
/// which reads coverage the stored bitmaps do not give. Returns the physical
/// rows charged, zero when they do not fit `budget`.
async fn plan_unit_rebuild(
    plan: &mut OptimizeIndicesPlan,
    dataset: &Dataset,
    unit: &UpgradeUnit<'_>,
    budget: u64,
) -> Result<u64> {
    let mut rows = 0u64;
    let ids: Vec<u32> = unit.coverage.iter().collect();
    for fragment in dataset.load_file_fragments_by_ids(&ids, true).await? {
        rows = rows
            .checked_add(fragment.physical_rows().await? as u64)
            .ok_or_else(|| Error::invalid_input("upgrade physical row count overflow"))?;
        if rows > budget {
            return Ok(0);
        }
    }
    let group = plan.merges.len() as u32;
    plan.tasks.push(OptimizeIndexTask {
        plan_id: plan.plan_id,
        read_version: plan.read_version,
        group,
        fragments: unit.unclaimed.clone(),
        reference: (*unit.segments.last().expect("a nonempty unit")).clone(),
        old_segments: unit
            .segments
            .iter()
            .map(|segment| (*segment).clone())
            .collect(),
        num_indices_to_merge: None,
        segment_size_ratio: None,
        enable_partition_rebalancing: false,
        retrain: false,
        rebuild: true,
    });
    plan.merges.push(OptimizeIndexMerge {
        plan_id: plan.plan_id,
        read_version: plan.read_version,
        group,
        old_segments: Vec::new(),
        replaces: Vec::new(),
    });
    Ok(rows)
}

/// Plan the rebuild of scalar `segments` of one index into one segment over
/// the fragments they cover, from those fragments' rows. Returns the physical
/// rows charged, zero when they do not fit `budget` or cover nothing.
async fn plan_scalar_upgrade(
    plan: &mut OptimizeIndicesPlan,
    dataset: &Dataset,
    segments: &[&IndexMetadata],
    budget: u64,
    options: &OptimizeOptions,
) -> Result<u64> {
    let reference = *segments.last().expect("a nonempty unit");
    // A unit rebuilt alone records its coverage.
    let live = dataset.load_fragment_bitmap().await?;
    let coverage = segments
        .iter()
        .filter_map(|segment| segment.effective_fragment_bitmap(&live))
        .fold(RoaringBitmap::new(), |covered, coverage| covered | coverage);
    if coverage.is_empty() {
        return Ok(0);
    }
    let mut rows = 0u64;
    let mut inputs = Vec::new();
    let ids: Vec<u32> = coverage.iter().collect();
    for fragment in dataset.load_file_fragments_by_ids(&ids, true).await? {
        let count = fragment.physical_rows().await? as u64;
        rows = rows
            .checked_add(count)
            .ok_or_else(|| Error::invalid_input("upgrade physical row count overflow"))?;
        if rows > budget {
            return Ok(0);
        }
        inputs.push((fragment.id() as u32, count));
    }
    // As in an ordinary optimize, a fragment over the task bound is a task of
    // its own, and a type that cannot merge task outputs is built in one task.
    let task_limit = options
        .max_rows_per_task
        .filter(|_| segment_has_merge_primitive(reference));
    let group = plan.merges.len() as u32;
    for fragments in pack_next_fit(inputs, task_limit) {
        plan.tasks.push(OptimizeIndexTask {
            plan_id: plan.plan_id,
            read_version: plan.read_version,
            group,
            fragments,
            reference: reference.clone(),
            old_segments: Vec::new(),
            num_indices_to_merge: Some(0),
            segment_size_ratio: None,
            enable_partition_rebalancing: false,
            retrain: false,
            rebuild: true,
        });
    }
    plan.merges.push(OptimizeIndexMerge {
        plan_id: plan.plan_id,
        read_version: plan.read_version,
        group,
        old_segments: Vec::new(),
        replaces: segments.iter().map(|segment| segment.uuid).collect(),
    });
    Ok(rows)
}

#[derive(Clone, Copy, PartialEq)]
enum Selection {
    /// The newest segments that fit the budget, two at least.
    Budgeted,
    /// The caller's segments, unbounded; a large fragment gets its own task.
    Explicit,
    /// One behind segment, re-encoded within the budget; a large fragment gets
    /// its own task.
    Upgrade,
}

/// Plan the consolidation of `candidates` as `selection` describes. Returns
/// the rows charged, zero when nothing was planned.
async fn plan_selection(
    plan: &mut OptimizeIndicesPlan,
    dataset: &Dataset,
    field_path: &str,
    candidates: Vec<&IndexMetadata>,
    budget: u64,
    selection: Selection,
    options: &OptimizeOptions,
) -> Result<u64> {
    let mut selected = Vec::new();
    let mut pairs = Vec::new();
    let mut coverage = RoaringBitmap::new();
    let mut rows = 0u64;
    let mut fragment_rows = BTreeMap::new();
    // Whether a segment is in the v1 file format, which only a rebuild reads.
    let mut legacy = false;
    let live_fragments = dataset.load_fragment_bitmap().await?;
    for segment in candidates.iter().rev() {
        let effective = segment
            .effective_fragment_bitmap(&live_fragments)
            .ok_or_else(|| {
                Error::not_supported("consolidation requires known fragment coverage")
            })?;
        if effective.is_empty() {
            continue;
        }
        let mut segment_rows = 0u64;
        let ids: Vec<u32> = effective.iter().collect();
        for fragment in dataset.load_file_fragments_by_ids(&ids, true).await? {
            let count = fragment.physical_rows().await? as u64;
            segment_rows = segment_rows
                .checked_add(count)
                .ok_or_else(|| Error::invalid_input("consolidation physical row count overflow"))?;
            let live = count.saturating_sub(fragment.count_deletions().await? as u64);
            fragment_rows.insert(fragment.id() as u32, (count, live));
            if segment_rows > budget - rows {
                break;
            }
        }
        if segment_rows > budget - rows {
            break;
        }
        let desc = probe_vector_segment_descriptor(
            dataset,
            field_path,
            segment,
            Some(&SegmentRemappingPlan::Identity),
            OpenPurpose::Maintenance,
        )
        .await?;
        // Direct merges also read retired postings, whereas re-encoding reads
        // the raw fragments (including rows with null/unindexable vectors).
        let segment_rows = segment_rows.max(desc.num_rows);
        if segment_rows > budget - rows {
            break;
        }
        legacy |= desc.is_legacy();
        if legacy && selection != Selection::Upgrade {
            return Err(Error::not_supported(
                "consolidation requires the current vector index format",
            ));
        }
        if !coverage.is_disjoint(&effective) {
            return Err(Error::not_supported(
                "consolidation requires disjoint source coverage",
            ));
        }
        rows += segment_rows;
        coverage |= effective;
        pairs.push(((*segment).clone(), desc));
        selected.push((*segment).clone());
    }
    if selected.len()
        < if selection == Selection::Budgeted {
            2
        } else {
            1
        }
    {
        return Ok(0);
    }
    selected.reverse();
    pairs.reverse();
    let newest = selected.last().expect("a nonempty selection").clone();
    // An upgrade reads source rows, so it takes any segment it can open.
    if selection != Selection::Upgrade
        && selected
            .iter()
            .any(|segment| segment.index_version != newest.index_version)
    {
        return Err(Error::not_supported(
            "consolidation requires matching on-disk versions",
        ));
    }
    if let Some(reuse) = dataset.open_frag_reuse_index(&NoOpMetricsCollector).await?
        && fragment_reuse_affects_segments(&reuse, selected.iter())
    {
        return Err(Error::not_supported(
            "consolidation requires pending compaction remaps to be applied first",
        ));
    }
    // Exact combined per-partition histogram and total postings across selected
    // segments using storage-backed entry counts (`desc.partition_lengths`
    // sourced from `aux_ivf.lengths` — never `ivf_model().lengths`, which is
    // all-zero for `IVF_RQ` / `FlatIndex`).
    let combined_max_partition = combined_max_partition_rows(&pairs)?;
    let combined_postings = combined_total_postings(&pairs)?;
    let is_multivector = dataset
        .schema()
        .field(field_path)
        .is_some_and(|f| matches!(f.data_type(), DataType::List(_)));
    // A v1 segment's model is not reused: it is trained again on its rows.
    let shared = !legacy && {
        vector_segments_are_address_domain(selected.iter())?;
        let descs: Vec<&PhysicalVectorSegmentDescriptor> =
            pairs.iter().map(|(_, desc)| desc).collect();
        check_vector_descriptors_compatibility(dataset, &descs, "planning consolidation").await?
            == VectorSegmentCompatibility::SharedModel
    };
    let inputs = coverage
        .iter()
        .map(|id| (id, fragment_rows[&id]))
        .collect::<Vec<_>>();
    let has_partial_deletions = inputs.iter().any(|(_, (physical, live))| live < physical);
    // An output is sized by the live rows it holds, a task by the physical
    // rows it reads.
    let outputs: Vec<((u32, u64), u64)> = inputs
        .iter()
        .map(|&(id, (physical, live))| ((id, physical), live))
        .collect();
    let packed_outputs = pack_next_fit(outputs, options.max_rows_per_segment);

    // Minor-version upgrades preserve their existing model untouched.
    // Shared models that already exceed `MAX_CONSOLIDATED_PARTITIONS_CEILING`
    // are allowed to consolidate unchanged when no partition exceeds `p_max`
    // (`consolidated_partition_cap(K_ref) == K_ref`), while any attempt to
    // grow `K` via selective sub-split fails closed during M2 verification.
    let will_retrain = legacy || (!shared && selection != Selection::Budgeted);
    let enforce_skew_cap = selection != Selection::Upgrade;
    let newest_sub_index_type = pairs
        .last()
        .map(|(_, desc)| desc.sub_index_type)
        .unwrap_or(lance_index::vector::v3::subindex::SubIndexType::Flat);
    let newest_desc_partitions = pairs
        .last()
        .map(|(_, desc)| desc.num_partitions.max(desc.partition_lengths.len()))
        .unwrap_or(0);
    let (p_max, target_split) = consolidation_skew_limits(newest_sub_index_type);
    let mut cached_newest_index: Option<Arc<dyn VectorIndex>> = None;

    // M1 posting-preserving fast path: enabled for BOTH `Budgeted` and `Explicit`
    // selections when models match, there are no partial deletions or overlays to
    // refresh, output fits in one segment, and the combined partition histogram
    // satisfies `max_p <= p_max` (`400,000` for Flat, `2,097,152` for HNSW).
    // `FlatIndex` merges stream oversized partitions in bounded chunks on the
    // execution worker (`pipeline::write_partitions`), while non-streamable
    // (`HNSW`) merges are gated by decoded peak bytes here (bounded by actual
    // partition count) and re-verified on the execution worker.
    let needs_overlay_refresh =
        crate::index::vector::merge::needs_overlay_refresh(dataset, &selected, &coverage).await?;
    let m1_fits_memory = combined_max_partition.is_some_and(|max_p| {
        max_p <= p_max
            && pairs.last().is_some_and(|(_, desc)| {
                if matches!(
                    desc.sub_index_type,
                    lance_index::vector::v3::subindex::SubIndexType::Flat
                ) {
                    true
                } else {
                    let extra_per_row_bytes = if matches!(
                        desc.sub_index_type,
                        lance_index::vector::v3::subindex::SubIndexType::Hnsw
                    ) {
                        let m = desc.hnsw_params.as_ref().map(|p| p.m).unwrap_or_else(|| {
                            lance_index::vector::hnsw::builder::HnswBuildParams::default().m
                        });
                        crate::index::vector::builder::pipeline::hnsw_merge_per_row_overhead_bytes(
                            m,
                        ) as u64
                    } else {
                        0
                    };
                    let effective_cpus = lance_core::utils::tokio::get_num_compute_intensive_cpus()
                        .min(newest_desc_partitions.max(1));
                    m1_direct_merge_fits_memory(
                        max_p,
                        desc.storage_row_bytes as u64,
                        extra_per_row_bytes,
                        lance_core::memory::cgroup_memory_limit_bytes(),
                        effective_cpus,
                    )
                }
            })
    });
    if shared
        && selection != Selection::Upgrade
        && selected.len() >= 2
        && !has_partial_deletions
        && !needs_overlay_refresh
        && packed_outputs.len() == 1
        && m1_fits_memory
    {
        drop(pairs);
        plan.merges.push(OptimizeIndexMerge {
            plan_id: plan.plan_id,
            read_version: plan.read_version,
            group: plan.merges.len() as u32,
            old_segments: selected,
            replaces: Vec::new(),
        });
        return Ok(rows);
    }
    // An explicit selection gives a fragment larger than a limit a task, or an
    // output, of its own.
    if selection == Selection::Budgeted
        && let Some(limit) = options.max_rows_per_task
        && inputs.iter().any(|(_, (physical, _))| *physical > limit)
    {
        return Err(Error::invalid_input(
            "a selected fragment exceeds max_rows_per_task; consolidation cannot split a fragment",
        ));
    }
    // Bounded skew-capped M2 single-reference re-encoding for shared-model /
    // budgeted consolidations: reuse `newest`'s reference model (centroids +
    // quantizer, no full k-means retrain) while enforcing per-output
    // `K_out <= K_max = min(2 * K_ref, 8_000)` and `max_p <= 400,000` via
    // iterative verified selective sub-split (fail-closed on unsplittable or
    // zero-variance skew). Legacy v1 upgrades and explicit selections whose
    // models differ preserve the documented contract of retraining a fresh
    // model on the selected rows.
    let shared_retrain_reference = if will_retrain {
        let params = {
            let newest_desc = &pairs.last().expect("one descriptor per selected segment").1;
            selection_params_from_descriptor(dataset, &newest, newest_desc).await?
        };
        drop(pairs);
        let fragments = coverage.iter().collect::<Vec<_>>();
        Some(
            train_model_segment(
                dataset,
                field_path,
                &newest,
                &params,
                Some(&fragments),
                newest.results_are_row_addrs(),
                options.progress.clone(),
            )
            .await?,
        )
    } else {
        drop(pairs);
        None
    };
    let replaces = selected
        .iter()
        .map(|segment| segment.uuid)
        .collect::<Vec<_>>();
    let task_limit = [options.max_rows_per_task, options.max_rows_per_segment]
        .into_iter()
        .flatten()
        .min();
    for output in packed_outputs {
        let reference = if let Some(retrained) = &shared_retrain_reference {
            retrained.clone()
        } else if enforce_skew_cap {
            // Verify skew per packed output segment rather than across the entire
            // multi-output selection so valid split outputs each fitting the
            // partition ceiling are never falsely rejected. For multivector
            // columns, overlays can expand live postings beyond stored posting
            // counts, so force verification whenever overlays affect the selection.
            let output_live_rows: u64 = output.iter().map(|&(id, _)| fragment_rows[&id].1).sum();
            let output_needs_skew_check = output_requires_skew_check(
                output_live_rows,
                is_multivector,
                needs_overlay_refresh,
                combined_postings,
                p_max,
            );
            if output_needs_skew_check {
                let newest_index = match &cached_newest_index {
                    Some(index) => Arc::clone(index),
                    None => {
                        let opened = dataset
                            .open_vector_index_for_maintenance(
                                field_path,
                                &newest.uuid,
                                &NoOpMetricsCollector,
                            )
                            .await?;
                        cached_newest_index = Some(Arc::clone(&opened));
                        opened
                    }
                };
                let output_fragments: Vec<u32> = output.iter().map(|&(id, _)| id).collect();
                skew_capped_reference_model(
                    dataset,
                    field_path,
                    &newest,
                    newest_index.as_ref(),
                    &output_fragments,
                    p_max,
                    target_split,
                    options.progress.clone(),
                )
                .await?
            } else {
                newest.clone()
            }
        } else {
            newest.clone()
        };
        let group = plan.merges.len() as u32;
        for fragments in pack_next_fit(output, task_limit) {
            plan.tasks.push(OptimizeIndexTask {
                plan_id: plan.plan_id,
                read_version: plan.read_version,
                group,
                fragments,
                reference: reference.clone(),
                old_segments: Vec::new(),
                num_indices_to_merge: Some(0),
                segment_size_ratio: None,
                enable_partition_rebalancing: false,
                retrain: false,
                rebuild: false,
            });
        }
        // Every output lists every source: together they replace them.
        plan.merges.push(OptimizeIndexMerge {
            plan_id: plan.plan_id,
            read_version: plan.read_version,
            group,
            old_segments: Vec::new(),
            replaces: replaces.clone(),
        });
    }
    Ok(rows)
}

/// Exact maximum combined per-partition posting count across `pairs` from
/// storage-backed entry counts (`PhysicalVectorSegmentDescriptor::partition_lengths`,
/// sourced from `aux_ivf.lengths`).
///
/// Never relies on `ivf_model().lengths`, because `IVF_RQ` / `FlatIndex`
/// sub-indices store zero lengths in the IVF model metadata while keeping true
/// posting counts in `storage.ivf().lengths`. Returns `Ok(None)` if storage
/// entry counts are unavailable, empty, or mismatched across segments (failing
/// closed out of M1 into bounded M2).
pub fn combined_max_partition_rows(
    pairs: &[(IndexMetadata, PhysicalVectorSegmentDescriptor)],
) -> Result<Option<usize>> {
    let Some((_, first)) = pairs.first() else {
        return Ok(None);
    };
    let first_counts = &first.partition_lengths;
    let first_len = first_counts.len();
    if first_len == 0 {
        return Ok(None);
    }
    let mut combined: Vec<usize> = first_counts.iter().map(|&c| c as usize).collect();
    for (_, desc) in pairs.iter().skip(1) {
        let counts = &desc.partition_lengths;
        if counts.len() != first_len {
            return Ok(None);
        }
        for (dst, &count) in combined.iter_mut().zip(counts) {
            *dst = dst.saturating_add(count as usize);
        }
    }
    Ok(combined.into_iter().max())
}

/// Exact total stored posting count across `pairs` from storage-backed entry
/// counts (`PhysicalVectorSegmentDescriptor::partition_lengths`). Returns
/// `Ok(None)` when any segment lacks counts so callers fail closed into posting
/// verification.
pub fn combined_total_postings(
    pairs: &[(IndexMetadata, PhysicalVectorSegmentDescriptor)],
) -> Result<Option<u64>> {
    if pairs.is_empty() {
        return Ok(None);
    }
    let mut total: u64 = 0;
    for (_, desc) in pairs {
        if desc.partition_lengths.is_empty() {
            return Ok(None);
        }
        for &count in &desc.partition_lengths {
            total = total.saturating_add(u64::from(count));
        }
    }
    Ok(Some(total))
}

/// Extract bounded `FixedSizeListArray` chunks (at most `max_chunk_vectors`
/// postings each) from either a single-vector (`FixedSizeList`) or multivector
/// (`List<FixedSizeList>`) column, matching `lance_index::vector::transform::Flatten`
/// by filtering null-parent garbage child entries before trimming values.
pub fn flatten_vector_column_bounded(
    col: &dyn Array,
    field_name: &str,
    max_chunk_vectors: usize,
) -> Result<Vec<FixedSizeListArray>> {
    let chunk_limit = max_chunk_vectors.max(1);
    let mut chunks = Vec::new();
    let push_sliced = |fsl: &FixedSizeListArray, out: &mut Vec<FixedSizeListArray>| {
        let mut offset = 0usize;
        while offset < fsl.len() {
            let len = (fsl.len() - offset).min(chunk_limit);
            out.push(fsl.slice(offset, len));
            offset += len;
        }
    };
    match col.data_type() {
        DataType::FixedSizeList(_, _) => {
            let fsl = col.as_fixed_size_list();
            push_sliced(fsl, &mut chunks);
        }
        DataType::List(_) => {
            let list = col.as_list::<i32>();
            let offsets = list.value_offsets();
            let mut row_start = 0usize;
            while row_start < list.len() {
                let base_offset = offsets[row_start] as usize;
                let mut row_end = row_start + 1;
                while row_end < list.len() {
                    let span = (offsets[row_end + 1] as usize).saturating_sub(base_offset);
                    if span > chunk_limit {
                        break;
                    }
                    row_end += 1;
                }
                let slice = list.slice(row_start, row_end - row_start);
                let cleaned = slice.filter_garbage_nulls();
                let trimmed = cleaned.trimmed_values();
                let fsl = trimmed
                    .as_any()
                    .downcast_ref::<FixedSizeListArray>()
                    .ok_or_else(|| {
                        Error::invalid_input(format!(
                            "multivector column '{field_name}' list elements are not FixedSizeList"
                        ))
                    })?;
                push_sliced(fsl, &mut chunks);
                row_start = row_end;
            }
        }
        other => {
            return Err(Error::invalid_input(format!(
                "vector column '{field_name}' has unsupported data type {other}"
            )));
        }
    }
    Ok(chunks)
}

/// Validate storage-backed partition bounds (`K <= k_max`, `max_p <= p_max`)
/// before publishing a staged consolidated vector segment.
fn validate_output_partition_bounds(
    partition_lengths: &[u32],
    k_max: usize,
    p_max: usize,
) -> Result<()> {
    if partition_lengths.len() > k_max {
        return Err(Error::not_supported(format!(
            "consolidation output rejected fail-closed: partition count {} exceeds K_max={k_max}",
            partition_lengths.len()
        )));
    }
    if let Some(&max_rows) = partition_lengths.iter().max()
        && max_rows as usize > p_max
    {
        return Err(Error::not_supported(format!(
            "consolidation output rejected fail-closed: partition posting count {max_rows} exceeds P_max={p_max}"
        )));
    }
    Ok(())
}

/// Gather rows from a `FixedSizeListArray` through `RecordBatchExt::take`
/// (`MutableArrayData` gather path), avoiding Arrow's `take_fixed_size_list`
/// `u32` child-offset overflow and `4 * indices.len() * dim` temporary `UInt32`
/// child-index allocation.
pub(super) fn take_fsl_rows(
    vectors: &FixedSizeListArray,
    indices: &UInt32Array,
) -> Result<FixedSizeListArray> {
    let field = Arc::new(arrow_schema::Field::new(
        "vectors",
        vectors.data_type().clone(),
        true,
    ));
    let batch = RecordBatch::try_new(
        Arc::new(arrow_schema::Schema::new(vec![field])),
        vec![Arc::new(vectors.clone()) as arrow_array::ArrayRef],
    )?;
    let taken = batch.take(indices)?;
    Ok(taken
        .column(0)
        .as_any()
        .downcast_ref::<FixedSizeListArray>()
        .ok_or_else(|| Error::internal("gathered vectors are not FixedSizeList"))?
        .clone())
}

/// Deterministically select `k` well-separated initial centroids via
/// farthest-first traversal (seeded at row 0) so local k-means sub-splitting
/// never flakes into random k-means++ local minima.
fn deterministic_farthest_first_centroids(
    vectors: &FixedSizeListArray,
    k: usize,
    distance_type: DistanceType,
) -> Result<FixedSizeListArray> {
    let n = vectors.len();
    if n == 0 || k == 0 {
        return Err(Error::invalid_input(
            "cannot initialize k-means centroids from empty sample",
        ));
    }
    let k = k.min(n);
    let mut chosen = Vec::with_capacity(k);
    let mut selected = vec![false; n];
    chosen.push(0u32);
    selected[0] = true;
    let mut min_dists = vec![f32::INFINITY; n];

    while chosen.len() < k {
        let last_idx = *chosen.last().expect("non-empty chosen seeds") as usize;
        let last_vec = vectors.value(last_idx);
        let dists = distance_type.batch(last_vec.as_ref(), vectors)?;
        let mut best_idx: Option<usize> = None;
        let mut best_dist = f32::NEG_INFINITY;
        for (i, is_selected) in selected.iter().enumerate() {
            if *is_selected {
                continue;
            }
            let d = if dists.is_valid(i) {
                let v = dists.value(i);
                if v.is_nan() { f32::NEG_INFINITY } else { v }
            } else {
                f32::NEG_INFINITY
            };
            if d < min_dists[i] {
                min_dists[i] = d;
            }
            if min_dists[i] > best_dist {
                best_dist = min_dists[i];
                best_idx = Some(i);
            }
        }
        let Some(next) = best_idx else {
            break;
        };
        selected[next] = true;
        chosen.push(next as u32);
    }

    let indices = UInt32Array::from(chosen);
    take_fsl_rows(vectors, &indices)
}

/// Match `Ivf`'s exact `NormalizeTransformer` -> `KeepFiniteVectors` build
/// pipeline (`ivf.rs:180-188`): normalize for `Cosine` FIRST (so null
/// components become zeros and zero-norm rows become `NaN`, matching
/// `NormalizeTransformer`), then filter non-finite / null vectors SECOND
/// (`KeepFiniteVectors`).
fn preprocess_for_partitioning(
    vectors: &FixedSizeListArray,
    distance_type: DistanceType,
) -> Result<(FixedSizeListArray, DistanceType)> {
    let (prepared, assign_distance_type) = if distance_type == DistanceType::Cosine {
        let float_vectors = if vectors.value_type() == DataType::Int8 {
            vectors.convert_to_floating_point()?
        } else {
            vectors.clone()
        };
        (normalize_fsl(&float_vectors)?, DistanceType::L2)
    } else {
        (vectors.clone(), distance_type)
    };
    let finite = crate::index::vector::utils::filter_finite_training_data(prepared)?;
    Ok((finite, assign_distance_type))
}

/// Compute byte-bounded vector chunk size for streaming verification, reusing
/// `builder::constrained_vector_batch_bytes()` / `RAW_VECTOR_FETCH_BYTES`
/// (matching `builder/pipeline.rs:1440-1465`) while reserving half the chunk
/// budget for Cosine normalization output.
pub(super) fn skew_verification_chunk_vectors(
    dim: usize,
    value_type: &DataType,
    batch_bytes_limit: Option<usize>,
) -> usize {
    let elem_bytes = match value_type {
        DataType::Int8 => size_of::<f32>(),
        other => other.primitive_width().unwrap_or(size_of::<f32>()),
    };
    let row_bytes = dim.saturating_mul(elem_bytes).max(1);
    let budget = batch_bytes_limit.unwrap_or(crate::index::vector::builder::RAW_VECTOR_FETCH_BYTES);
    ((budget / 2).max(row_bytes) / row_bytes).clamp(1, MAX_FLATTENED_BATCH_VECTORS)
}

/// Total byte budget across simultaneous split-training sample buffers on this
/// worker (`Some(limit)` -> `limit / 16`, also honoring constrained cgroup
/// bounds below 2 GiB; `None` -> uncapped).
///
/// Applies to all finite worker memory limits (including `>= 2 GiB` workers
/// where constrained scanning is inactive) so wide high-dim samples cannot
/// exceed worker memory.
pub(super) fn split_sample_budget_bytes_for_limit(memory_limit: Option<u64>) -> Option<usize> {
    let limit = memory_limit?;
    let base = usize::try_from((limit / 16).max(1)).unwrap_or(usize::MAX);
    match crate::index::vector::builder::constrained_split_sample_bytes_for_limit(Some(limit)) {
        Some(constrained) => Some(constrained.min(base)),
        None => Some(base),
    }
}

/// Cap the per-split KMeans sample row count under finite worker memory limits,
/// accounting for at most two simultaneous full sample buffers (`sampled_chunks`
/// and `sample_concat` during `concat`, then `sample_concat` and `shuffled_vectors`
/// during `take_fsl_rows`, plus the `UInt32` row-order vector, with each prior
/// buffer dropped immediately). Fails closed if even the minimum training sample
/// (`k_need.max(2)`) cannot fit the budget.
pub(super) fn skew_split_sample_cap(
    part_rows: usize,
    k_need: usize,
    dim: usize,
    value_type: &DataType,
    max_sample_vectors: usize,
    sample_budget_bytes: Option<usize>,
) -> Result<usize> {
    let elem_bytes = match value_type {
        DataType::Int8 => size_of::<f32>(),
        other => other.primitive_width().unwrap_or(size_of::<f32>()),
    };
    let row_bytes = dim.saturating_mul(elem_bytes).max(1);
    const SIMULTANEOUS_SAMPLE_COPIES: usize = 2;
    let per_row_peak_bytes = row_bytes
        .saturating_mul(SIMULTANEOUS_SAMPLE_COPIES)
        .saturating_add(size_of::<u32>())
        .max(1);
    let min_training_rows = k_need.max(2).min(part_rows);
    let effective_max = match sample_budget_bytes {
        Some(budget) => {
            let budget_rows = budget / per_row_peak_bytes;
            if budget_rows < min_training_rows {
                return Err(Error::not_supported(format!(
                    "consolidation skew-cap rejected fail-closed: minimum training sample ({min_training_rows} rows x {row_bytes} B x {SIMULTANEOUS_SAMPLE_COPIES} copies) exceeds constrained sample budget ({budget} B)"
                )));
            }
            max_sample_vectors.min(budget_rows)
        }
        None => max_sample_vectors,
    };
    if effective_max < min_training_rows {
        return Err(Error::not_supported(format!(
            "consolidation skew-cap rejected fail-closed: minimum training sample ({min_training_rows} rows) exceeds max_sample_vectors ({effective_max})"
        )));
    }
    Ok(k_need
        .saturating_mul(256)
        .max(4_096)
        .min(effective_max)
        .min(part_rows)
        .max(min_training_rows))
}

/// Verify and, if any partition exceeds `p_max`, selectively sub-split
/// `newest`'s centroids under `K_out <= consolidated_partition_cap(K_ref)` and
/// `max_p <= p_max` using strictly streaming passes (`O(K)` histogram + bounded
/// `<= MAX_SPLIT_SAMPLE_VECTORS` local-kmeans sample per oversized partition).
/// Fails closed on unsplittable/zero-variance skew or `K_max` overflow.
#[allow(clippy::too_many_arguments)]
async fn skew_capped_reference_model(
    dataset: &Dataset,
    field_path: &str,
    newest: &IndexMetadata,
    newest_index: &dyn VectorIndex,
    fragments: &[u32],
    p_max: usize,
    target_split: usize,
    progress: Arc<dyn IndexBuildProgress>,
) -> Result<IndexMetadata> {
    let Some(initial_centroids) = newest_index.ivf_model().centroids_array() else {
        return Ok(newest.clone());
    };
    let k_ref = initial_centroids.len();
    let k_max = consolidated_partition_cap(k_ref);
    let field = dataset.schema().field(field_path).ok_or_else(|| {
        Error::invalid_input(format!(
            "consolidation vector field '{field_path}' not found in schema"
        ))
    })?;
    let fragment_metas: Vec<_> = dataset
        .get_fragments_from_ids(fragments)?
        .into_iter()
        .map(|f| f.metadata().clone())
        .collect();
    if fragment_metas.is_empty() {
        return Ok(newest.clone());
    }

    let row_addr_domain = newest.results_are_row_addrs();
    let max_chunk_vectors = skew_verification_chunk_vectors(
        initial_centroids.value_length().max(1) as usize,
        &initial_centroids.value_type(),
        crate::index::vector::builder::constrained_vector_batch_bytes(),
    );
    let refined = refine_skew_capped_centroids_streaming(
        initial_centroids,
        newest_index.metric_type(),
        p_max,
        target_split,
        k_max,
        MAX_SPLIT_DEPTH,
        MAX_SPLIT_SAMPLE_VECTORS,
        || {
            let dataset = dataset.clone();
            let field_path = field_path.to_string();
            let nullable = field.nullable;
            let fragment_metas = fragment_metas.clone();
            async move {
                let stream = super::super::append::scan_vector_fragments(
                    &dataset,
                    &field_path,
                    nullable,
                    &fragment_metas,
                    row_addr_domain,
                )
                .await?;
                let field_name = field_path;
                Ok(Box::pin(
                    stream
                        .map_ok(move |batch| {
                            let field_name = field_name.clone();
                            let chunks = if batch.num_rows() == 0 {
                                Ok(Vec::new())
                            } else {
                                batch
                                    .column_by_name(&field_name)
                                    .ok_or_else(|| {
                                        Error::index(format!("missing column '{field_name}'"))
                                    })
                                    .and_then(|col| {
                                        flatten_vector_column_bounded(
                                            col.as_ref(),
                                            &field_name,
                                            max_chunk_vectors,
                                        )
                                    })
                            };
                            let items: Vec<Result<FixedSizeListArray>> = match chunks {
                                Ok(vec) => vec.into_iter().map(Ok).collect(),
                                Err(err) => vec![Err(err)],
                            };
                            futures::stream::iter(items)
                        })
                        .try_flatten(),
                )
                    as futures::stream::BoxStream<
                        'static,
                        Result<FixedSizeListArray>,
                    >)
            }
        },
    )
    .await?;

    if refined.len() == k_ref {
        return Ok(newest.clone());
    }
    let params = skew_split_params(newest, newest_index, Arc::new(refined))?;
    train_model_segment(
        dataset,
        field_path,
        newest,
        &params,
        Some(fragments),
        row_addr_domain,
        progress,
    )
    .await
}

/// Streaming iterative verified selective sub-split enforcing:
/// - `K_out <= k_max` (`min(2 * K_ref, 8_000)`)
/// - `max_p count[p] <= p_max` (`400,000`) verified exactly over every streamed vector
/// - peak memory bounded to one streamed batch + `<= max_sample_vectors` sampled rows
///   from one oversized partition (never materializing the whole selection)
/// - identical Cosine preprocessing (`normalize_fsl` + `L2`) as IVF build transforms
/// - fail-closed rejection on `K_max` overflow, `max_depth` exhaustion, or
///   zero-variance duplicate-vector skew.
#[allow(clippy::too_many_arguments)]
async fn refine_skew_capped_centroids_streaming<F, Fut>(
    initial_centroids: &FixedSizeListArray,
    distance_type: DistanceType,
    p_max: usize,
    target_split: usize,
    k_max: usize,
    max_depth: usize,
    max_sample_vectors: usize,
    mut open_stream: F,
) -> Result<FixedSizeListArray>
where
    F: FnMut() -> Fut,
    Fut: std::future::Future<
            Output = Result<futures::stream::BoxStream<'static, Result<FixedSizeListArray>>>,
        >,
{
    // Match the IVF writer's exact assignment semantics: normalize input
    // vectors for Cosine (`L2` against stored centroids) without mutating
    // stored centroids ahead of verification, so unsplit reuse observes the
    // exact partition counts the writer will emit.
    let mut centroids = initial_centroids.clone();
    let assign_distance_type = if distance_type == DistanceType::Cosine {
        DistanceType::L2
    } else {
        distance_type
    };
    if centroids.len() > k_max {
        return Err(Error::not_supported(format!(
            "consolidation skew-cap rejected fail-closed: initial K={} exceeds K_max={}",
            centroids.len(),
            k_max
        )));
    }
    let dim = centroids.value_length() as usize;
    let target_split = target_split.max(1).min(p_max.max(1));
    let max_sample_vectors = max_sample_vectors.max(2);
    let mut depths = vec![0usize; centroids.len()];
    let mut iter: u64 = 0;

    loop {
        let k_cur = centroids.len();
        // Pass 1: streaming exact global histogram (`O(K)` memory + 1 batch).
        let mut counts = vec![0usize; k_cur];
        let mut total_rows = 0usize;
        {
            let mut stream = open_stream().await?;
            while let Some(batch_fsl) = stream.try_next().await? {
                if batch_fsl.is_empty() {
                    continue;
                }
                let (norm_batch, _) = preprocess_for_partitioning(&batch_fsl, distance_type)?;
                if norm_batch.is_empty() {
                    continue;
                }
                let (assignments, _) =
                    compute_partitions_arrow_array(&centroids, &norm_batch, assign_distance_type)?;
                for part_opt in assignments.iter() {
                    if let Some(p) = *part_opt
                        && (p as usize) < k_cur
                    {
                        counts[p as usize] = counts[p as usize].saturating_add(1);
                        total_rows = total_rows.saturating_add(1);
                    }
                }
            }
        }
        if total_rows == 0 {
            return Ok(centroids);
        }

        let oversized = counts
            .iter()
            .enumerate()
            .filter(|(_, count)| **count > p_max)
            .max_by_key(|(_, count)| **count)
            .map(|(idx, count)| (idx, *count));
        let Some((part_idx, part_rows)) = oversized else {
            return Ok(centroids);
        };
        if depths[part_idx] >= max_depth {
            return Err(Error::not_supported(format!(
                "consolidation skew-cap rejected fail-closed: partition {part_idx} still has {part_rows} > {p_max} rows after max_depth={max_depth}"
            )));
        }
        let k_max_headroom = k_max.saturating_sub(k_cur).saturating_add(1);
        if k_max_headroom < 2 {
            return Err(Error::not_supported(format!(
                "consolidation skew-cap rejected fail-closed: splitting partition {part_idx} ({part_rows} rows) from K={k_cur} exceeds K_max={k_max}"
            )));
        }
        // Reserve minimum split headroom (`ceil(c / p_max) - 1`) for every
        // other oversized partition, clamped into `[2, k_max_headroom]`:
        // - Whenever at least one partition slot remains (`k_max_headroom >= 2`),
        //   attempt a split and recompute the exact global Voronoi histogram
        //   before failing closed, since global reassignment can move boundary
        //   rows either into or out of neighboring centroids.
        // - Never let one oversized partition consume headroom reserved for
        //   other oversized partitions when a smaller split (`>= 2`) preserves
        //   that headroom; subsequent passes continue splitting any child that
        //   remains oversized after global reassignment.
        let other_min_extra: usize = counts
            .iter()
            .enumerate()
            .filter(|&(idx, &c)| idx != part_idx && c > p_max)
            .map(|(_, &c)| c.div_ceil(p_max).max(2).saturating_sub(1))
            .fold(0usize, usize::saturating_add);
        let k_cap = k_max
            .saturating_sub(k_cur)
            .saturating_sub(other_min_extra)
            .saturating_add(1)
            .clamp(2, k_max_headroom);
        let k_need = part_rows.div_ceil(target_split).max(2).min(k_cap);

        // Pass 2: stream batches once to collect a bounded uniform sample of
        // `part_idx` (at most `sample_cap <= max_sample_vectors` rows, bounded
        // by `split_sample_budget_bytes_for_limit` on all finite-memory workers)
        // while checking exact zero-variance across ALL `part_rows` rows in `part_idx`.
        let sample_cap = skew_split_sample_cap(
            part_rows,
            k_need,
            dim,
            &centroids.value_type(),
            max_sample_vectors,
            split_sample_budget_bytes_for_limit(
                crate::index::vector::builder::effective_memory_limit_bytes(),
            ),
        )?;
        let mut selected_positions: Vec<usize> = if sample_cap >= part_rows {
            (0..part_rows).collect()
        } else {
            let mut rng = StdRng::seed_from_u64(0x5EED_1163u64.wrapping_add(iter));
            let mut picked = rand_index::sample(&mut rng, part_rows, sample_cap).into_vec();
            picked.sort_unstable();
            picked
        };
        let mut pos_cursor = 0usize;
        let mut seen_in_part = 0usize;
        let mut first_vec_data = None;
        let mut has_variance = false;
        let mut sampled_chunks: Vec<FixedSizeListArray> = Vec::new();
        {
            let mut stream = open_stream().await?;
            while let Some(batch_fsl) = stream.try_next().await? {
                if batch_fsl.is_empty() {
                    continue;
                }
                let (norm_batch, _) = preprocess_for_partitioning(&batch_fsl, distance_type)?;
                if norm_batch.is_empty() {
                    continue;
                }
                let (assignments, _) =
                    compute_partitions_arrow_array(&centroids, &norm_batch, assign_distance_type)?;
                let mut take_indices: Vec<u32> = Vec::new();
                for (row_idx, part_opt) in assignments.iter().enumerate() {
                    if *part_opt != Some(part_idx as u32) {
                        continue;
                    }
                    if !has_variance {
                        let row_data = norm_batch.value(row_idx).to_data();
                        match &first_vec_data {
                            None => first_vec_data = Some(row_data),
                            Some(first) if *first != row_data => has_variance = true,
                            Some(_) => {}
                        }
                    }
                    if pos_cursor < selected_positions.len()
                        && selected_positions[pos_cursor] == seen_in_part
                    {
                        take_indices.push(row_idx as u32);
                        pos_cursor += 1;
                    }
                    seen_in_part += 1;
                }
                if !take_indices.is_empty() {
                    let indices = UInt32Array::from(take_indices);
                    let sub_fsl = take_fsl_rows(&norm_batch, &indices)?;
                    sampled_chunks.push(sub_fsl);
                }
            }
        }
        selected_positions.clear();

        if !has_variance {
            return Err(Error::not_supported(format!(
                "consolidation skew-cap rejected fail-closed: partition {part_idx} ({part_rows} rows) has unsplittable zero-variance duplicate vectors"
            )));
        }
        let sample_concat = {
            let sample_refs: Vec<&dyn Array> =
                sampled_chunks.iter().map(|a| a as &dyn Array).collect();
            concat(&sample_refs)?
        };
        // Drop sampled chunks immediately so at most two full sample copies
        // coexist during concatenation and shuffling.
        drop(sampled_chunks);
        // Deterministically shuffle the stream-ordered sample before KMeans
        // because `KMeans::new_with_params` truncates training to its first
        // `k * 512` vectors.
        let shuffled_vectors = {
            let sub_vectors = sample_concat
                .as_any()
                .downcast_ref::<FixedSizeListArray>()
                .ok_or_else(|| {
                    Error::internal("concatenated sample vectors are not FixedSizeList")
                })?;
            if sub_vectors.len() > 1 {
                let mut order: Vec<u32> = (0..sub_vectors.len() as u32).collect();
                let mut shuffle_rng = StdRng::seed_from_u64(0x5EED_5A01u64.wrapping_add(iter));
                order.shuffle(&mut shuffle_rng);
                take_fsl_rows(sub_vectors, &UInt32Array::from(order))?
            } else {
                sub_vectors.clone()
            }
        };
        drop(sample_concat);
        let kmeans_vectors: std::borrow::Cow<'_, FixedSizeListArray> =
            if shuffled_vectors.value_type() == DataType::Int8 {
                std::borrow::Cow::Owned(shuffled_vectors.convert_to_floating_point()?)
            } else {
                std::borrow::Cow::Borrowed(&shuffled_vectors)
            };
        let init_centroids =
            deterministic_farthest_first_centroids(&kmeans_vectors, k_need, assign_distance_type)?;
        let kmeans_params =
            KMeansParams::new(Some(Arc::new(init_centroids)), 25, 1, assign_distance_type);
        let kmeans = KMeans::new_with_params(&kmeans_vectors, k_need, &kmeans_params)?;
        let raw_child = FixedSizeListArray::try_new_from_values(kmeans.centroids, dim as i32)?;
        let child_centroids = if distance_type == DistanceType::Cosine {
            normalize_fsl(&raw_child)?
        } else {
            raw_child
        };
        if child_centroids.len() < 2 {
            return Err(Error::not_supported(format!(
                "consolidation skew-cap rejected fail-closed: local k-means produced {} centroids for partition {part_idx}",
                child_centroids.len()
            )));
        }
        let next_depth = depths[part_idx] + 1;
        let mut pieces: Vec<FixedSizeListArray> = Vec::with_capacity(3);
        let mut next_depths = Vec::with_capacity(k_cur + child_centroids.len() - 1);
        if part_idx > 0 {
            pieces.push(centroids.slice(0, part_idx));
            next_depths.extend_from_slice(&depths[..part_idx]);
        }
        next_depths.extend(std::iter::repeat_n(next_depth, child_centroids.len()));
        pieces.push(child_centroids);
        if part_idx + 1 < k_cur {
            pieces.push(centroids.slice(part_idx + 1, k_cur - part_idx - 1));
            next_depths.extend_from_slice(&depths[part_idx + 1..]);
        }
        let piece_refs: Vec<&dyn Array> = pieces.iter().map(|a| a as &dyn Array).collect();
        let merged = concat(&piece_refs)?;
        centroids = merged
            .as_any()
            .downcast_ref::<FixedSizeListArray>()
            .ok_or_else(|| Error::internal("rebuilt centroids are not FixedSizeList"))?
            .clone();
        depths = next_depths;
        iter = iter.wrapping_add(1);
    }
}

/// Pure, unit-testable entry point wrapping `refine_skew_capped_centroids_streaming`
/// over a single in-memory batch (also supports testing multi-batch chunking via
/// `refine_skew_capped_centroids_streaming` directly).
#[cfg(test)]
async fn refine_skew_capped_centroids(
    initial_centroids: &FixedSizeListArray,
    vectors: &FixedSizeListArray,
    distance_type: DistanceType,
    p_max: usize,
    target_split: usize,
    k_max: usize,
    max_depth: usize,
) -> Result<FixedSizeListArray> {
    let chunk_size = 64.max(vectors.len() / 4);
    let vectors = vectors.clone();
    refine_skew_capped_centroids_streaming(
        initial_centroids,
        distance_type,
        p_max,
        target_split,
        k_max,
        max_depth,
        MAX_SPLIT_SAMPLE_VECTORS,
        move || {
            let vectors = vectors.clone();
            async move {
                let mut chunks = Vec::new();
                let mut offset = 0;
                while offset < vectors.len() {
                    let len = (vectors.len() - offset).min(chunk_size);
                    chunks.push(Ok(vectors.slice(offset, len)));
                    offset += len;
                }
                Ok(Box::pin(futures::stream::iter(chunks))
                    as futures::stream::BoxStream<
                        'static,
                        Result<FixedSizeListArray>,
                    >)
            }
        },
    )
    .await
}

/// Build parameters preserving `newest`'s exact quantizer (`RQ` rotation,
/// `PQ` codebook, or `SQ` bounds/input space) while installing the selectively
/// sub-split centroids.
fn skew_split_params(
    newest: &IndexMetadata,
    index: &dyn VectorIndex,
    centroids: Arc<FixedSizeListArray>,
) -> Result<VectorIndexParams> {
    let mut params = crate::index::vector::fresh_vector_segment_params(newest, index)?;
    let metric_type = params.metric_type;
    let k_out = centroids.len();
    for stage in &mut params.stages {
        match stage {
            StageParams::Ivf(ivf) => {
                ivf.num_partitions = Some(k_out);
                ivf.centroids = Some(Arc::clone(&centroids));
            }
            StageParams::RQ(rq) => {
                let quantizer: RabitQuantizer = index.quantizer().try_into()?;
                rq.rotation = Some(quantizer.metadata_ref().clone());
            }
            StageParams::PQ(pq) => {
                let quantizer: ProductQuantizer = index.quantizer().try_into()?;
                pq.codebook = Some(Arc::new(quantizer.codebook.values().clone()));
            }
            StageParams::SQ(sq) => {
                let quantizer: ScalarQuantizer = index.quantizer().try_into()?;
                let input_space = SqInputSpace::try_from(metric_type)?;
                sq.model = Some(SqModel::try_new(quantizer.metadata(None), input_space)?);
            }
            _ => {}
        }
    }
    Ok(params)
}
/// Reanchor only when the same sources still own the surviving coverage. A
/// concurrent append is disjoint; a delete may reduce coverage without making
/// the staged files unusable. A source replaced by another merge needs replanning.
///
/// The outputs of one index jointly replace its sources: together they must
/// cover every surviving source fragment exactly once.
pub(super) async fn validate_commit(
    dataset: &Dataset,
    planned: &Dataset,
    results: &mut Vec<IndexSegmentResult>,
    enforce_partition_bounds: bool,
) -> Result<()> {
    let original = load_all_indices(planned).await?;
    let current = load_all_indices(dataset).await?;
    if current
        .iter()
        .any(lance_table::system_index::frag_reuse::metadata::is_tagged)
    {
        return Err(Error::not_supported(
            "consolidation cannot commit across tagged fragment reuse; replan",
        ));
    }
    let reuse = dataset.open_frag_reuse_index(&NoOpMetricsCollector).await?;
    let incomplete = || {
        Error::invalid_input(
            "consolidation result must cover every surviving source fragment exactly",
        )
    };
    let live_fragments = dataset.load_fragment_bitmap().await?;
    let mut checked = HashSet::new();
    let mut expected: HashMap<String, RoaringBitmap> = HashMap::new();
    for result in results.iter() {
        if result.replaces.is_empty() {
            return Err(incomplete());
        }
        for uuid in &result.replaces {
            if !checked.insert(*uuid) {
                continue;
            }
            let source = original
                .iter()
                .find(|source| source.uuid == *uuid && source.name == result.segment.name)
                .ok_or_else(|| {
                    Error::invalid_input("consolidation result references an unknown source")
                })?;
            if reuse
                .as_ref()
                .is_some_and(|reuse| fragment_reuse_affects_segments(reuse, [source]))
            {
                return Err(Error::not_supported(
                    "consolidation source has a pending compaction remap; replan",
                ));
            }
            let live = source
                .effective_fragment_bitmap(&live_fragments)
                .ok_or_else(|| {
                    Error::not_supported("consolidation requires known source coverage")
                })?;
            let Some(now) = current.iter().find(|now| now.uuid == *uuid) else {
                // Append maintenance can remove a fully deleted source. It no
                // longer owns any live rows and needs no replacement at commit.
                if live.is_empty() {
                    continue;
                }
                return Err(Error::invalid_input(format!(
                    "consolidation source {uuid} was replaced; replan before committing"
                )));
            };
            // A commit can cache the original timestamp, while a manifest read
            // only recovers milliseconds. Compare at the persisted precision.
            let same_created_at = source.created_at.map(|time| time.timestamp_millis())
                == now.created_at.map(|time| time.timestamp_millis());
            let mut expected_metadata = source.clone();
            expected_metadata.fragment_bitmap = now.fragment_bitmap.clone();
            expected_metadata.created_at = now.created_at;
            if !same_created_at
                || &expected_metadata != now
                || now.effective_fragment_bitmap(&live_fragments) != Some(live.clone())
            {
                return Err(Error::invalid_input(format!(
                    "consolidation source {uuid} changed; replan before committing"
                )));
            }
            // Reanchoring must not skip conflicts from updates/overlays that
            // keep fragment IDs but change the vectors encoded by this output.
            let ids: Vec<u64> = live.iter().map(u64::from).collect();
            let before = planned.load_fragments(&ids).await?;
            let after = dataset.load_fragments(&ids).await?;
            for ((id, before), after) in live.iter().zip(before).zip(after) {
                let before = before.ok_or_else(|| {
                    Error::invalid_input(
                        "consolidation source fragment was not present when planned",
                    )
                })?;
                let after = after.expect("live fragment is in the manifest");
                let mut unchanged = before.as_ref().clone();
                unchanged.deletion_file = after.deletion_file.clone();
                if unchanged != *after {
                    return Err(Error::invalid_input(format!(
                        "consolidation source fragment {id} changed; replan before committing"
                    )));
                }
                // Re-encoding omits deleted rows. A restore may make them live
                // again without changing the source UUID or its data files.
                if before.deletion_file.is_some() && before.deletion_file != after.deletion_file {
                    let deleted_before =
                        FileFragment::new(Arc::new(planned.clone()), before.into_owned())
                            .get_deletion_vector()
                            .await?;
                    let deleted_after =
                        FileFragment::new(Arc::new(dataset.clone()), after.into_owned())
                            .get_deletion_vector()
                            .await?;
                    if deleted_before.is_some_and(|before| {
                        before.iter().any(|offset| {
                            !deleted_after
                                .as_ref()
                                .is_some_and(|after| after.contains(offset))
                        })
                    }) {
                        return Err(Error::invalid_input(format!(
                            "consolidation source fragment {id} has restored rows; replan before committing"
                        )));
                    }
                }
            }
            *expected.entry(result.segment.name.clone()).or_default() |= live;
        }
    }
    let mut actual: HashMap<String, RoaringBitmap> = HashMap::new();
    for result in results.iter_mut() {
        let coverage = result
            .segment
            .effective_fragment_bitmap(&live_fragments)
            .ok_or_else(|| Error::invalid_input("consolidation result has unknown coverage"))?;
        let covered = actual.entry(result.segment.name.clone()).or_default();
        if !covered.is_disjoint(&coverage) {
            return Err(Error::invalid_input(
                "consolidation results replace a source twice",
            ));
        }
        *covered |= &coverage;
        result.segment.fragment_bitmap = Some(coverage);
        result
            .replaces
            .retain(|uuid| current.iter().any(|source| source.uuid == *uuid));
    }
    let none = RoaringBitmap::new();
    if expected
        .keys()
        .chain(actual.keys())
        .any(|name| expected.get(name).unwrap_or(&none) != actual.get(name).unwrap_or(&none))
    {
        return Err(incomplete());
    }
    // Fully retired outputs have no work left to publish.
    results.retain(|result| {
        result
            .segment
            .fragment_bitmap
            .as_ref()
            .is_some_and(|coverage| !coverage.is_empty())
    });
    // Validate storage-backed output partition bounds before publication so
    // approximate HNSW assignment during IVF write (`K * dim >= 1_000_000`)
    // can never publish a segment violating `P_max` or `K_max`. Minor-version
    // upgrades preserve their existing model and skip consolidation bounds.
    if enforce_partition_bounds {
        for result in results.iter() {
            let is_vector = result
                .segment
                .index_details
                .as_deref()
                .and_then(|d| lance_table::format::IndexDetailsType::from_url(&d.type_url))
                == Some(lance_table::format::IndexDetailsType::Vector);
            if !is_vector {
                continue;
            }
            let (field_path, _) = index_field_path(dataset, &result.segment).await?;
            let desc = probe_vector_segment_descriptor(
                dataset,
                &field_path,
                &result.segment,
                Some(&SegmentRemappingPlan::Identity),
                OpenPurpose::Maintenance,
            )
            .await?;
            let (p_max, _) = consolidation_skew_limits(desc.sub_index_type);
            let k_max = if desc.partition_lengths.len() <= MAX_CONSOLIDATED_PARTITIONS_CEILING {
                MAX_CONSOLIDATED_PARTITIONS_CEILING
            } else {
                let mut max_source_k = 0usize;
                for source in current
                    .iter()
                    .filter(|seg| result.replaces.contains(&seg.uuid))
                {
                    let src_desc = probe_vector_segment_descriptor(
                        dataset,
                        &field_path,
                        source,
                        Some(&SegmentRemappingPlan::Identity),
                        OpenPurpose::Maintenance,
                    )
                    .await?;
                    let mut src_k = src_desc
                        .num_partitions
                        .max(src_desc.partition_lengths.len());
                    if src_k == 0 {
                        let opened = dataset
                            .open_vector_index_for_maintenance(
                                &field_path,
                                &source.uuid,
                                &NoOpMetricsCollector,
                            )
                            .await?;
                        if let Some(centroids) = opened.ivf_model().centroids_array() {
                            src_k = centroids.len();
                        }
                    }
                    max_source_k = max_source_k.max(src_k);
                }
                consolidated_partition_cap(max_source_k)
            };
            validate_output_partition_bounds(&desc.partition_lengths, k_max, p_max)?;
        }
    }
    Ok(())
}

/// Default per-partition decoded peak byte ceiling for non-streamable (`HNSW`)
/// M1 direct merges when no cgroup memory limit is configured (256 MiB).
const MAX_UNCONSTRAINED_M1_PARTITION_PEAK_BYTES: u64 = 256 * 1024 * 1024;

/// Whether a non-streamable (`HNSW`) M1 direct partition merge fits within
/// safe decoded peak memory.
///
/// Under a finite memory limit, delegates directly to the execution worker's
/// [`non_streamed_merge_concurrency`](crate::index::vector::builder::pipeline::non_streamed_merge_concurrency)
/// admission check, which dynamically caps partition concurrency to fit within
/// `limit / 4` (and `write_partitions` further bounds HNSW concurrency by
/// `MAX_UNCAPPED_HNSW_PARTITION_CONCURRENCY`), rejecting only when even a single
/// partition exceeds the worker's safe budget. When no cgroup limit is set,
/// enforces the 256 MiB single-partition decoded peak ceiling.
fn m1_direct_merge_fits_memory(
    max_partition_postings: usize,
    storage_row_bytes: u64,
    extra_per_row_bytes: u64,
    memory_limit: Option<u64>,
    cpus: usize,
) -> bool {
    match memory_limit {
        Some(limit) => crate::index::vector::builder::pipeline::non_streamed_merge_concurrency(
            max_partition_postings,
            usize::try_from(storage_row_bytes).unwrap_or(usize::MAX),
            usize::try_from(extra_per_row_bytes).unwrap_or(usize::MAX),
            Some(limit),
            cpus,
        )
        .is_ok(),
        None => {
            let per_row_peak = storage_row_bytes
                .max(1)
                .saturating_mul(3)
                .saturating_add(extra_per_row_bytes);
            let per_partition_peak = (max_partition_postings as u64).saturating_mul(per_row_peak);
            per_partition_peak <= MAX_UNCONSTRAINED_M1_PARTITION_PEAK_BYTES
        }
    }
}

fn output_requires_skew_check(
    output_live_rows: u64,
    is_multivector: bool,
    needs_overlay_refresh: bool,
    combined_postings: Option<u64>,
    p_max: usize,
) -> bool {
    output_live_rows > p_max as u64
        || (is_multivector
            && (needs_overlay_refresh
                || combined_postings.is_none_or(|postings| postings > p_max as u64)))
}

#[cfg(test)]
mod tests;
