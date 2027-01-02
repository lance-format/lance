// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Bounded vector consolidation using the existing optimize execution stages.

use super::*;
use crate::dataset::fragment::FileFragment;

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
    if super::super::scalar::inverted::index_has_legacy_pre_frostem_stemmed_segments(
        dataset, segments,
    )
    .await?
        && (units.len() > 1 || units[0].segments.len() != segments.len())
    {
        let message = format!(
            "FTS index '{}' contains pre-Lance-11 (rust-stemmers) stemmed segments and cannot \
             be partially upgraded without mixing Snowball 2 and Snowball 3 (frostem) postings; \
             run ordinary optimize_indices() or create_index(..., replace=True)",
            first.name
        );
        if named {
            return Err(Error::not_supported(message));
        }
        log::warn!("Skipping upgrade of index '{}': {message}", first.name);
        return Ok(());
    }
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
    // A v1 segment's model is not reused: it is trained again on its rows.
    let shared = !legacy && {
        vector_segments_are_address_domain(selected.iter())?;
        let descs: Vec<&PhysicalVectorSegmentDescriptor> =
            pairs.iter().map(|(_, desc)| desc).collect();
        check_vector_descriptors_compatibility(dataset, &descs, "planning consolidation").await?
            == VectorSegmentCompatibility::SharedModel
    };
    if shared && selection == Selection::Budgeted {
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
    let inputs = coverage
        .iter()
        .map(|id| (id, fragment_rows[&id]))
        .collect::<Vec<_>>();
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
    // Encoding rows under a model trained on other data loses recall, so a
    // selection whose models differ is retrained on its own rows. A shared
    // model is reused; re-encoding under it still drops deleted rows.
    let reference = if shared || selection == Selection::Budgeted {
        drop(pairs);
        newest
    } else {
        let params = {
            let newest_desc = &pairs.last().expect("one descriptor per selected segment").1;
            selection_params_from_descriptor(dataset, &newest, newest_desc).await?
        };
        drop(pairs);
        let fragments = coverage.iter().collect::<Vec<_>>();
        train_model_segment(
            dataset,
            field_path,
            &newest,
            &params,
            Some(&fragments),
            newest.results_are_row_addrs(),
            options.progress.clone(),
        )
        .await?
    };
    let replaces = selected
        .iter()
        .map(|segment| segment.uuid)
        .collect::<Vec<_>>();
    // An output is sized by the live rows it holds, a task by the physical
    // rows it reads.
    let outputs = inputs
        .iter()
        .map(|&(id, (physical, live))| ((id, physical), live))
        .collect();
    let task_limit = [options.max_rows_per_task, options.max_rows_per_segment]
        .into_iter()
        .flatten()
        .min();
    for output in pack_next_fit(outputs, options.max_rows_per_segment) {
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
    Ok(())
}

#[cfg(test)]
mod tests;
