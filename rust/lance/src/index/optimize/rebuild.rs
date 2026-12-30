// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Source-row rebuilds share the build and merge stages of incremental optimize.

use super::*;
use crate::index::fts_covering;
use maintenance::TrainingPlan;

/// One decision for an index at the pinned snapshot. The merge window has
/// already been selected. Neither worker placement nor row limits enter here.
pub(super) enum LogicalPlan<'a> {
    Merge {
        reference: &'a IndexMetadata,
        /// Live owners whose contents can be folded into an output.
        sources: Vec<&'a IndexMetadata>,
        /// Selected owners to retire even if no new rows are indexed.
        replaces: Vec<Uuid>,
        training: Training,
        /// Owners that still need work if packing leaves them alone.
        must_rewrite: HashSet<Uuid>,
    },
    Rebuild {
        reference: Box<IndexMetadata>,
        coverage: RoaringBitmap,
        replaces: Vec<Uuid>,
    },
    /// Keep remapped sources together. Covering FTS can also refresh the
    /// same owners in parallel by reading their live rows.
    Fold {
        reference: &'a IndexMetadata,
        sources: Vec<&'a IndexMetadata>,
        rescan: Option<RoaringBitmap>,
    },
}

impl LogicalPlan<'_> {
    /// The template whose training resources an executor must have.
    pub(super) fn reference(&self) -> &IndexMetadata {
        match self {
            Self::Merge { reference, .. } | Self::Fold { reference, .. } => reference,
            Self::Rebuild { reference, .. } => reference,
        }
    }
}

/// A deferred remap is usable while folding postings, but cannot be
/// distributed across independent physical merges. Retain both legal
/// implementations of exactly the same replacement.
fn fold_or_rescan<'a>(
    dataset: &Dataset,
    reference: &'a IndexMetadata,
    sources: Vec<&'a IndexMetadata>,
    unindexed: &[Fragment],
) -> Result<LogicalPlan<'a>> {
    let coverage = source_coverage(dataset, &sources, unindexed.iter().map(|f| f.id as u32))?;
    Ok(LogicalPlan::Fold {
        reference,
        sources,
        rescan: Some(coverage),
    })
}

/// Plugins without a physical segment merger and background ZoneMap
/// maintenance emit a single output. Resolve both the index-wide selection
/// and that output's compatibility here, just as for a packed output.
pub(super) async fn plan_single_scalar(
    plan: &mut OptimizeIndicesPlan,
    dataset: &Dataset,
    segments: &[&IndexMetadata],
    selected: Vec<&IndexMetadata>,
    unindexed: &[Fragment],
) -> Result<()> {
    let (path, _) = index_field_path(dataset, segments.last().expect("nonempty index")).await?;
    let selection =
        maintenance::select(dataset, &path, segments, unindexed, selected, false).await?;
    let sources = selection.sources;
    let rebuild = !sources.is_empty()
        && (matches!(selection.training, TrainingPlan::Rebuild(_))
            || group_action(dataset, &sources, unindexed.iter().map(|f| f.id as u32)).await?
                == maintenance::Action::Rebuild);
    push_single_task(
        plan,
        selection.training.reference(),
        &sources,
        unindexed,
        &OptimizeOptions::merge(sources.len()),
        rebuild,
    );
    Ok(())
}

pub(super) async fn logical_plan<'a>(
    dataset: &Dataset,
    segments: &[&'a IndexMetadata],
    unindexed: &[Fragment],
    selected: Vec<&'a IndexMetadata>,
    overlay_owners: &[&IndexMetadata],
    repair_fts: bool,
) -> Result<LogicalPlan<'a>> {
    let last = *segments.last().expect("nonempty index");
    let rebuild = |reference: Cow<'a, IndexMetadata>, sources: &[&IndexMetadata]| {
        let coverage = source_coverage(dataset, sources, unindexed.iter().map(|f| f.id as u32))?;
        Ok(LogicalPlan::Rebuild {
            reference: Box::new(reference.into_owned()),
            coverage,
            replaces: sources.iter().map(|s| s.uuid).collect(),
        })
    };
    let inverted = segment_has_inverted_details(last);
    let (reference, selected, training) = if inverted {
        if fts_covering::stored_fields(last).is_some() {
            let refresh_window = if overlay_owners.is_empty() {
                &[]
            } else {
                selected.as_slice()
            };
            if let Some(sources) =
                fts_covering::rescan_sources(dataset, segments, &selected, refresh_window)
            {
                let template = scalar::inverted::plan_covering_rebuild(dataset, &sources).await?;
                if !sources
                    .iter()
                    .any(|s| fts_covering::needs_rescan(dataset, s))
                    && !(dataset.manifest.uses_stable_row_ids()
                        && sources.iter().any(|s| !s.results_are_row_addrs()))
                {
                    return fold_or_rescan(dataset, template.reference, sources, unindexed);
                }
                return rebuild(Cow::Borrowed(template.reference), &sources);
            }
        }
        let reference = selected.first().copied().unwrap_or(last);
        let (path, _) = index_field_path(dataset, reference).await?;
        let full =
            scalar::inverted::requires_full_rebuild(dataset, &path, reference, segments).await?;
        // A full rebuild rewrites every owner. An incremental pass must
        // ignore siblings outside its window, even when they use filters
        // absent from the manifest. Validate before any owner can be packed
        // away from the others.
        let owners = if full { segments } else { selected.as_slice() };
        if owners.len() > 1 {
            scalar::inverted::training_definition(dataset, owners).await?;
        }
        if full {
            // Old FTS coverage can be incomplete. Read the pinned snapshot.
            return Ok(LogicalPlan::Rebuild {
                reference: Box::new(reference.clone()),
                coverage: dataset.fragment_bitmap().as_ref().clone(),
                replaces: segments.iter().map(|s| s.uuid).collect(),
            });
        }
        if repair_fts {
            // Keep the verified posting filters and replacement rows together.
            return Ok(LogicalPlan::Fold {
                reference,
                sources: selected,
                rescan: None,
            });
        }
        if split_maintenance_blocker(dataset, selected.iter().copied())
            .await?
            .is_some()
        {
            return fold_or_rescan(dataset, reference, selected, unindexed);
        }
        (reference, selected, Training::Incremental)
    } else {
        let (path, _) = index_field_path(dataset, last).await?;
        let selection =
            maintenance::select(dataset, &path, segments, unindexed, selected, false).await?;
        let selected = selection.sources;
        let reference = match selection.training {
            TrainingPlan::Incremental(reference) => reference,
            TrainingPlan::Rebuild(template) => return rebuild(*template, &selected),
        };
        // Row mergers support incremental ingestion. Do not open their postings
        // on the driver. Summary compatibility is checked for each output below.
        let training = if segment_has_zonemap_details(reference)
            || segment_has_bloomfilter_details(reference)
        {
            Training::Summary
        } else if reference
            .index_details
            .as_deref()
            .and_then(scalar::json::merge_target_type)
            .is_some()
        {
            Training::Json
        } else {
            Training::Incremental
        };
        // A plugin without a built-in row merger may require the old rows for
        // training. Resolve that constraint before the sources can be separated.
        if matches!(training, Training::Incremental)
            && scalar::segment_merge::RowMergeKind::for_segment(reference).is_none()
            && dataset
                .open_scalar_index_for_maintenance(&path, &reference.uuid, &NoOpMetricsCollector)
                .await?
                .update_criteria()
                .requires_old_data
        {
            return rebuild(Cow::Borrowed(reference), &selected);
        }
        (reference, selected, training)
    };
    let mut live = Vec::with_capacity(selected.len());
    let mut replaces = Vec::new();
    for &source in &selected {
        if has_live_coverage(dataset, source) {
            live.push(source);
        } else {
            replaces.push(source.uuid);
        }
    }
    if !inverted && let Some(&first) = live.first() {
        let reuse = dataset.open_frag_reuse_index(&NoOpMetricsCollector).await?;
        let pending = reuse
            .as_ref()
            .is_some_and(|fri| fragment_reuse_affects_segments(fri, live.iter().copied()));
        let rewritten = !pending
            && segment_has_bloomfilter_details(first)
            && scalar::bloomfilter::segments_hold_rewritten_fragments(
                dataset,
                reuse.as_deref(),
                &live,
            )
            .await?;
        // A remap or withdrawn BloomFilter zone can span output bins.
        // Decide whether the worker can reuse the original sources before
        // keeping them together in one incremental task.
        if pending || rewritten {
            match group_action(dataset, &selected, unindexed.iter().map(|f| f.id as u32)).await? {
                maintenance::Action::Rebuild => {
                    return rebuild(Cow::Borrowed(reference), &selected);
                }
                maintenance::Action::Update | maintenance::Action::MergeZones => {
                    return Ok(LogicalPlan::Fold {
                        reference,
                        sources: selected,
                        rescan: None,
                    });
                }
                maintenance::Action::MergeRows(_) => {
                    return fold_or_rescan(dataset, reference, selected, unindexed);
                }
            }
        }
    }
    // Physical segment merges require one on-disk version. A mismatch
    // cannot turn a requested merge into an append-only pass.
    if !inverted
        && live
            .iter()
            .any(|s| s.index_version != reference.index_version)
    {
        return rebuild(Cow::Borrowed(reference), &selected);
    }
    // A standalone append takes its zone settings from the newest definition,
    // even if it is dormant. Bins absorbing sources use their own settings.
    let append_reference = match training {
        Training::Summary => last,
        _ => reference,
    };
    // Isolated owners must still refresh overlays. Deletion files persist
    // after a rewrite, so clean up stale postings only with new rows.
    let mut must_rewrite: HashSet<_> = overlay_owners.iter().map(|s| s.uuid).collect();
    if !unindexed.is_empty() {
        must_rewrite.extend(
            live.iter()
                .filter(|s| may_hold_stale_postings(dataset, s))
                .map(|s| s.uuid),
        );
    }
    Ok(LogicalPlan::Merge {
        reference: append_reference,
        sources: live,
        replaces,
        training,
        must_rewrite,
    })
}

/// How a worker builds the new fragments in a merge group.
pub(super) enum Build {
    FoldSources,
    Append,
    FromRows,
}

impl Build {
    /// Existing segments belong to exactly one stage. A single build may
    /// fold them directly, otherwise the merge consumes them.
    pub(super) fn push_group(
        self,
        plan: &mut OptimizeIndicesPlan,
        reference: &IndexMetadata,
        builds: Vec<Vec<u32>>,
        sources: &[&IndexMetadata],
        replaces: &[Uuid],
    ) {
        let (task, merge): (&[_], &[_]) = match self {
            Self::FoldSources => (sources, &[]),
            Self::Append | Self::FromRows => (&[], sources),
        };
        let group = plan.merges.len() as u32;
        for fragments in builds {
            plan.tasks.push(OptimizeIndexTask {
                plan_id: plan.plan_id,
                read_version: plan.read_version,
                group,
                fragments,
                reference: reference.clone(),
                old_segments: task.iter().copied().cloned().collect(),
                num_indices_to_merge: Some(task.len()),
                segment_size_ratio: None,
                enable_partition_rebalancing: false,
                retrain: false,
                rebuild: matches!(self, Self::FromRows),
            });
        }
        plan.merges.push(OptimizeIndexMerge {
            plan_id: plan.plan_id,
            read_version: plan.read_version,
            group,
            old_segments: merge.iter().copied().cloned().collect(),
            replaces: replaces.to_vec(),
        });
    }
}

/// The actions a packed output can take without changing its logical settings.
pub(super) enum Output<'a> {
    Merge {
        reference: &'a IndexMetadata,
        build: Build,
    },
    Rebuild {
        reference: &'a IndexMetadata,
        sources: Vec<&'a IndexMetadata>,
        retained: Vec<&'a IndexMetadata>,
    },
}

/// Sources arrive in selection order, independently of the fragment order
/// used for packing. Only sources in this output can supply its zone settings.
pub(super) async fn output<'a>(
    dataset: &Dataset,
    training: Training,
    reference: &'a IndexMetadata,
    sources: &[&'a IndexMetadata],
    builds: &[Vec<u32>],
) -> Result<Output<'a>> {
    // Partial summaries must match the settings of the bin that absorbs them.
    let reference = match training {
        Training::Summary => sources.first().copied().unwrap_or(reference),
        _ => reference,
    };
    if matches!(training, Training::Summary)
        && !sources.is_empty()
        && group_action(dataset, sources, builds.iter().flatten().copied()).await?
            == maintenance::Action::Rebuild
    {
        return Ok(Output::Rebuild {
            reference,
            sources: sources.to_vec(),
            retained: Vec::new(),
        });
    }
    if builds.len() == 1 && (!sources.is_empty() || !matches!(training, Training::Json)) {
        return Ok(Output::Merge {
            reference,
            build: Build::FoldSources,
        });
    }
    if sources
        .iter()
        .any(|s| maintenance::requires_rebuild_for_merge(dataset, s))
    {
        let (sources, retained) = sources
            .iter()
            .copied()
            .partition(|s| maintenance::requires_rebuild_for_merge(dataset, s));
        return Ok(Output::Rebuild {
            reference,
            sources,
            retained,
        });
    }
    // A standalone build cannot infer JSON types from a fragment subset.
    let build = match training {
        Training::Json => Build::FromRows,
        _ => Build::Append,
    };
    Ok(Output::Merge { reference, build })
}

/// Apply the same decision as a one-task merge, before handing a worker
/// old segments that could expand its source-row scan beyond the bound.
async fn group_action(
    dataset: &Dataset,
    sources: &[&IndexMetadata],
    extra: impl IntoIterator<Item = u32>,
) -> Result<maintenance::Action> {
    let reference = sources[0];
    let effective = source_coverage(dataset, sources, [])?;
    let overlay =
        scalar::merge::RefreshScope::from_segments(dataset, sources, None, RoaringBitmap::new())?;
    let output = maintenance::Group {
        reference,
        sources,
        effective: &effective,
        unindexed: &extra.into_iter().collect(),
        overlay: &overlay,
        tagged: false,
    }
    .decide(dataset, None)
    .await?;
    Ok(output.action)
}

/// Read the union once, even if compaction moved rows from several sources
/// to the same live fragment.
pub(super) fn source_coverage(
    dataset: &Dataset,
    sources: &[&IndexMetadata],
    extra: impl IntoIterator<Item = u32>,
) -> Result<RoaringBitmap> {
    let mut coverage: RoaringBitmap = extra.into_iter().collect();
    for source in sources {
        let live = source
            .effective_fragment_bitmap(dataset.fragment_bitmap())
            .ok_or_else(|| {
                Error::index(format!(
                    "Missing coverage for rebuild source {}",
                    source.uuid
                ))
            })?;
        coverage |= live;
    }
    Ok(coverage)
}

pub(super) async fn inputs(
    dataset: &Dataset,
    coverage: RoaringBitmap,
    options: &OptimizeOptions,
) -> Result<Vec<(u32, u64)>> {
    if task_row_limit(options).is_none() {
        return Ok(coverage.iter().map(|id| (id, 0)).collect());
    }
    let mut inputs = Vec::with_capacity(coverage.len() as usize);
    for id in coverage {
        let fragment = dataset.find_fragment(u64::from(id)).ok_or_else(|| {
            Error::internal(format!("Missing live fragment {id} in scalar rebuild"))
        })?;
        inputs.push((id, fragment_row_count(dataset, fragment).await?));
    }
    Ok(inputs)
}

/// Ordinary optimize counts live rows, upgrades charge physical rows and
/// preserve one output per upgrade unit. Neither splits a fragment.
pub(super) fn pack(
    plan: &mut OptimizeIndicesPlan,
    reference: &IndexMetadata,
    replaces: Vec<Uuid>,
    retained: &[&IndexMetadata],
    inputs: Vec<(u32, u64)>,
    options: &OptimizeOptions,
) {
    let task_limit = task_row_limit(options).filter(|_| segment_has_merge_primitive(reference));
    // A withdrawn population can leave an empty definition. Its owners
    // still have to be replaced, even though there are no fragments to pack.
    let tasks = if inputs.is_empty() {
        vec![(Vec::new(), 0)]
    } else {
        pack_next_fit_with_rows(inputs, task_limit)
    };
    let outputs = pack_next_fit(tasks, options.max_rows_per_segment);
    // A bin with retained sources already fits the segment bound. Only
    // a single oversized source or a full rebuild can span outputs.
    debug_assert!(retained.is_empty() || outputs.len() == 1);
    for output in outputs {
        Build::FromRows.push_group(plan, reference, output, retained, &replaces);
    }
}
