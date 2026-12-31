// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Carry concurrent source deletions through a rewrite's physical row mapping.

use super::finish::{read_fragment_deletion_bitmap, write_cached_deletion_file};
use super::*;
use crate::frag_reuse::{FOLDING_BATCH_ROWS, build_transition_mapping_reader};
use futures::stream::FuturesOrdered;
use lance_core::utils::address::RowAddress;
use lance_core::utils::fragment_reuse::{MappingReader, OrderedCompactionMapping};
use lance_core::utils::row_addr_remap::{GroupInputWithLayout, RowAddrRemap};
use lance_table::format::DeletionFile;
use roaring::RoaringTreemap;

/// The writer's guarantee about row movement in groups without a tagged transition.
#[derive(Debug, Clone)]
pub enum RewriteRowMapping {
    /// Each group preserves the scan-time live row order across its output fragments.
    OrderedCompaction,
    /// The writer supplied an authoritative old-to-new physical row-address map.
    #[cfg_attr(not(test), allow(dead_code))]
    Explicit(Arc<RowAddrRemap>),
}

fn group_transition<'a>(
    group: &RewriteGroup,
    transitions: &'a [Transition],
) -> Option<&'a Transition> {
    transitions.iter().find(|transition| {
        transition
            .sources
            .iter()
            .map(|source| source.id)
            .eq(group.old_fragments.iter().map(|fragment| fragment.id))
    })
}

impl TransactionRebase<'_> {
    pub(super) fn can_fold_rewrite_deletions_for(&self, overlapping: &HashSet<u64>) -> bool {
        let Operation::Rewrite { groups, .. } = &self.transaction.operation else {
            return false;
        };
        if self.reuse.rewrite_had_initial_dest_deletions
            || (self.reuse.rewrite_row_mapping.is_none() && self.reuse.added_transitions.is_none())
        {
            return false;
        }
        let transitions = self.reuse.added_transitions.as_deref().unwrap_or_default();
        groups.iter().all(|group| {
            if !group
                .old_fragments
                .iter()
                .any(|f| overlapping.contains(&f.id))
            {
                return true;
            }
            let mapped = self.reuse.rewrite_row_mapping.is_some()
                || group_transition(group, transitions).is_some_and(|t| t.mapping.is_some());
            mapped
                && group
                    .old_fragments
                    .iter()
                    .all(|f| f.physical_rows.is_some())
                && group
                    .new_fragments
                    .iter()
                    .all(|f| f.id != 0 && f.physical_rows.is_some())
        })
    }
}

fn conflict(dataset: &Table, reason: impl std::fmt::Display) -> Error {
    Error::retryable_commit_conflict_source(
        dataset.manifest.version,
        format!("Cannot rebase Rewrite: {reason}. Please retry.").into(),
    )
}

fn mapping_error(dataset: &Table, error: Error) -> Error {
    match error {
        Error::InvalidInput { .. } => conflict(dataset, error),
        _ => error,
    }
}

fn translation_error(dataset: &Table, explicit: bool, reason: impl std::fmt::Display) -> Error {
    if explicit {
        Error::invalid_input(format!("Invalid rewrite row-address mapping: {reason}"))
    } else {
        conflict(dataset, reason)
    }
}

fn layout(dataset: &Table, fragment: &Fragment) -> Result<(u32, u32)> {
    let id = u32::try_from(fragment.id)
        .map_err(|_| conflict(dataset, format!("invalid fragment id {}", fragment.id)))?;
    let rows = fragment
        .physical_rows
        .and_then(|rows| u32::try_from(rows).ok())
        .ok_or_else(|| {
            conflict(
                dataset,
                format!(
                    "fragment {id} has invalid physical_rows {:?}",
                    fragment.physical_rows
                ),
            )
        })?;
    Ok((id, rows))
}

pub(super) struct SourceDeletions {
    pub(super) id: u32,
    pub(super) physical_rows: u32,
    pub(super) scan: RoaringBitmap,
    pub(super) delta: RoaringBitmap,
}

impl RewriteReuseState {
    /// Recompute a touched group's entire delta from the original scan, even
    /// when a lost commit attempt already wrote some destination deletions.
    pub(super) async fn fold_concurrent_source_deletions(
        &self,
        dataset: &Table,
        groups: &mut [RewriteGroup],
    ) -> Result<()> {
        let mut seen_sources = HashSet::new();
        for group in groups.iter() {
            for old in &group.old_fragments {
                if !seen_sources.insert(old.id) {
                    return Err(conflict(
                        dataset,
                        format!("duplicate source fragment id {}", old.id),
                    ));
                }
            }
        }
        let concurrency = dataset.state.storage.io_parallelism().max(1);
        let transitions = self.added_transitions.as_deref().unwrap_or_default();
        for group in groups {
            if !group.old_fragments.iter().any(|fragment| {
                self.concurrent_source_deletion_fragments
                    .contains(&fragment.id)
            }) {
                continue;
            }

            let mut source_inputs = Vec::with_capacity(group.old_fragments.len());
            for old in &group.old_fragments {
                let id = old.id;
                let scan = self.rewrite_scan_fragments.get(&id).ok_or_else(|| {
                    conflict(
                        dataset,
                        format!("source fragment {id} missing at scan time"),
                    )
                })?;
                let current = dataset.manifest.find_present_fragment(id).ok_or_else(|| {
                    conflict(dataset, format!("source fragment {id} no longer present"))
                })?;
                if old.physical_rows != scan.physical_rows
                    || !staged_update::same_row_layout(scan, current)
                    || scan.overlays != current.overlays
                {
                    return Err(conflict(
                        dataset,
                        format!("source fragment {id} changed row layout or overlays"),
                    ));
                }
                let (frag_id, physical_rows) = layout(dataset, scan)?;
                source_inputs.push((frag_id, physical_rows, scan, current));
            }
            let mut source_iter = source_inputs.into_iter();
            let mut pending_sources = FuturesOrdered::new();
            for (frag_id, physical_rows, scan, current) in source_iter.by_ref().take(concurrency) {
                pending_sources.push_back(load_source_deletions(
                    dataset,
                    frag_id,
                    physical_rows,
                    scan,
                    current,
                ));
            }
            let mut sources = Vec::with_capacity(group.old_fragments.len());
            let mut current_deletions = Vec::with_capacity(group.old_fragments.len());
            while let Some(item) = pending_sources.next().await {
                let (source, current_file) = item?;
                if let Some((frag_id, physical_rows, scan, current)) = source_iter.next() {
                    pending_sources.push_back(load_source_deletions(
                        dataset,
                        frag_id,
                        physical_rows,
                        scan,
                        current,
                    ));
                }
                sources.push(source);
                current_deletions.push(current_file);
            }
            for (old, current_file) in group.old_fragments.iter_mut().zip(current_deletions) {
                // Tagged assembly binds the group to current metadata. Its transition
                // digests continue to describe the scan that produced the data files.
                old.deletion_file = current_file;
            }

            let new_frags = group
                .new_fragments
                .iter()
                .map(|fragment| layout(dataset, fragment))
                .collect::<Result<Vec<_>>>()?;
            let destinations: HashMap<_, _> = new_frags
                .iter()
                .enumerate()
                .map(|(slot, &(id, rows))| (id, (slot, rows)))
                .collect();
            if destinations.len() != new_frags.len() || destinations.contains_key(&0) {
                return Err(conflict(
                    dataset,
                    "duplicate or unassigned destination fragment id",
                ));
            }
            let transition = group_transition(group, transitions);
            let (mapping, verify_scan_deletions, explicit_mapping): (
                Arc<dyn MappingReader>,
                bool,
                bool,
            ) = if let Some(transition) = transition {
                (
                    build_transition_mapping_reader(dataset, transition)
                        .await
                        .map_err(|err| mapping_error(dataset, err))?,
                    true,
                    false,
                )
            } else {
                let (remap, verify_scan, explicit) = match &self.rewrite_row_mapping {
                    Some(RewriteRowMapping::Explicit(remap)) => (remap.clone(), true, true),
                    Some(RewriteRowMapping::OrderedCompaction) => (
                        Arc::new(ordered_remap(dataset, &sources, new_frags)?),
                        false,
                        false,
                    ),
                    None => return Err(conflict(dataset, "missing row-address mapping")),
                };
                (
                    Arc::new(OrderedCompactionMapping::new(remap)),
                    verify_scan,
                    explicit,
                )
            };
            let expected = translate_deletions(
                dataset,
                mapping.as_ref(),
                &sources,
                &destinations,
                verify_scan_deletions,
                explicit_mapping,
            )
            .await?;

            let write_tasks: Vec<_> = group
                .new_fragments
                .iter()
                .enumerate()
                .zip(expected)
                .filter_map(|((slot, fragment), offsets)| {
                    (!offsets.is_empty()).then_some((slot, fragment.id, offsets))
                })
                .collect();
            for fragment in &mut group.new_fragments {
                fragment.deletion_file = None;
            }
            let mut write_iter = write_tasks.into_iter();
            let mut pending_writes = FuturesOrdered::new();
            for (slot, fragment_id, offsets) in write_iter.by_ref().take(concurrency) {
                pending_writes.push_back(write_destination_deletion(
                    dataset,
                    slot,
                    fragment_id,
                    offsets,
                ));
            }
            while let Some(written) = pending_writes.next().await {
                let (slot, file) = written?;
                if let Some((next_slot, next_id, next_offsets)) = write_iter.next() {
                    pending_writes.push_back(write_destination_deletion(
                        dataset,
                        next_slot,
                        next_id,
                        next_offsets,
                    ));
                }
                group.new_fragments[slot].deletion_file = file;
            }
        }
        Ok(())
    }
}

async fn write_destination_deletion(
    dataset: &Table,
    slot: usize,
    fragment_id: u64,
    offsets: RoaringBitmap,
) -> Result<(usize, Option<DeletionFile>)> {
    let file =
        write_cached_deletion_file(dataset, fragment_id, DeletionVector::from(offsets)).await?;
    Ok((slot, file))
}

async fn load_source_deletions(
    dataset: &Table,
    id: u32,
    physical_rows: u32,
    scan: &Fragment,
    current: &Fragment,
) -> Result<(SourceDeletions, Option<DeletionFile>)> {
    let (scan_bitmap, current_len, current_max, delta) =
        if scan.deletion_file == current.deletion_file {
            let scan_bitmap = read_fragment_deletion_bitmap(dataset, scan).await?;
            let len = scan_bitmap.len();
            let max = scan_bitmap.max();
            (scan_bitmap, len, max, RoaringBitmap::new())
        } else {
            let (scan_bitmap, current_deleted) = futures::try_join!(
                read_fragment_deletion_bitmap(dataset, scan),
                read_fragment_deletion_bitmap(dataset, current),
            )?;
            if !scan_bitmap.is_subset(&current_deleted) {
                return Err(conflict(
                    dataset,
                    format!("source fragment {id} deletion vector shrank"),
                ));
            }
            let len = current_deleted.len();
            let max = current_deleted.max();
            let delta = &current_deleted - &scan_bitmap;
            (scan_bitmap, len, max, delta)
        };
    if let Some(offset) = current_max
        && offset >= physical_rows
    {
        return Err(conflict(
            dataset,
            format!(
                "source fragment {id} deletion offset {offset} exceeds {physical_rows} physical rows"
            ),
        ));
    }
    let mut deletion_file = current.deletion_file.clone();
    if let Some(file) = &mut deletion_file {
        file.num_deleted_rows = Some(current_len as usize);
    }
    Ok((
        SourceDeletions {
            id,
            physical_rows,
            scan: scan_bitmap,
            delta,
        },
        deletion_file,
    ))
}

pub(super) fn ordered_remap(
    dataset: &Table,
    sources: &[SourceDeletions],
    new_frags: Vec<(u32, u32)>,
) -> Result<RowAddrRemap> {
    let mut live = RoaringTreemap::new();
    let mut old_frags = Vec::with_capacity(sources.len());
    for source in sources {
        old_frags.push((source.id, source.physical_rows));
        let start = u64::from(RowAddress::first_row(source.id));
        live.insert_range(start..start + u64::from(source.physical_rows));
        for offset in &source.scan {
            live.remove(u64::from(RowAddress::new_from_parts(source.id, offset)));
        }
    }
    // compact_with_layout checks conservation and ranks survivors in old_frags
    // order, which can differ from the numerical order of fragment IDs.
    RowAddrRemap::compact_with_layout([GroupInputWithLayout {
        rewritten_old_row_addrs: live,
        old_frags,
        new_frags,
    }])
    .map_err(|err| conflict(dataset, err))
}

pub(super) async fn translate_deletions(
    dataset: &Table,
    mapping: &dyn MappingReader,
    sources: &[SourceDeletions],
    destinations: &HashMap<u32, (usize, u32)>,
    verify_scan_deletions: bool,
    explicit_mapping: bool,
) -> Result<Vec<RoaringBitmap>> {
    let mut expected = vec![RoaringBitmap::new(); destinations.len()];
    let mut addresses = Vec::with_capacity(FOLDING_BATCH_ROWS);
    for source in sources {
        let passes: &[(bool, &RoaringBitmap)] = if verify_scan_deletions {
            &[(true, &source.scan), (false, &source.delta)]
        } else {
            &[(false, &source.delta)]
        };
        for &(deleted_at_scan, offsets) in passes {
            let mut offsets = offsets.iter();
            loop {
                addresses.clear();
                for offset in offsets.by_ref().take(FOLDING_BATCH_ROWS) {
                    addresses.push(u64::from(RowAddress::new_from_parts(source.id, offset)));
                }
                if addresses.is_empty() {
                    break;
                }
                let translated = mapping.remap_row_ids(&addresses).await.map_err(|err| {
                    if explicit_mapping {
                        err
                    } else {
                        mapping_error(dataset, err)
                    }
                })?;
                if translated.len() != addresses.len() {
                    return Err(translation_error(
                        dataset,
                        explicit_mapping,
                        "incomplete row-address translation",
                    ));
                }
                for (&address, target) in addresses.iter().zip(translated) {
                    let target = match (deleted_at_scan, target) {
                        (true, None) => continue,
                        (false, Some(target)) => RowAddress::from(target),
                        _ => {
                            return Err(translation_error(
                                dataset,
                                explicit_mapping,
                                format!(
                                    "mapping disagrees with scan-time deletion state for row {address}"
                                ),
                            ));
                        }
                    };
                    let Some(&(slot, rows)) = destinations.get(&target.fragment_id()) else {
                        return Err(translation_error(
                            dataset,
                            explicit_mapping,
                            format!("row {address} maps outside its rewrite group to {target}"),
                        ));
                    };
                    if target.row_offset() >= rows || !expected[slot].insert(target.row_offset()) {
                        return Err(translation_error(
                            dataset,
                            explicit_mapping,
                            format!(
                                "row {address} maps to an invalid or duplicate destination {target}"
                            ),
                        ));
                    }
                }
            }
        }
    }
    Ok(expected)
}
