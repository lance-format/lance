// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::{FragmentReuseIndex, corrupt};
use lance_core::Result;
use lance_core::utils::stable_partition::DEFAULT_BLOCK_ROWS;
use lance_table::system_index::frag_reuse::ledger::Mapping;
use roaring::RoaringBitmap;

enum Owner {
    Selected,
    Sibling,
    Inherited,
}

/// Historical segment bitmaps could overlap even before a rewrite; neither
/// claim then proves membership.
fn direct_owner(
    fragment: u32,
    selected: &RoaringBitmap,
    siblings: &RoaringBitmap,
) -> Result<Owner> {
    match (selected.contains(fragment), siblings.contains(fragment)) {
        (true, true) => Err(lance_core::Error::not_supported(format!(
            "Cannot replay vector overlay rows from fragment {fragment}: selected and unselected \
             segments both claim direct coverage"
        ))),
        (true, false) => Ok(Owner::Selected),
        (false, true) => Ok(Owner::Sibling),
        (false, false) => Ok(Owner::Inherited),
    }
}

impl FragmentReuseIndex {
    /// Trace current physical offsets back to their nearest directly indexed
    /// source. Unlike a forward index hit, an overlay row at a shared destination
    /// carries no information about the segment that contributed it.
    pub(crate) async fn selected_source_offsets(
        &self,
        destination: u32,
        offsets: &RoaringBitmap,
        selected: &RoaringBitmap,
        siblings: &RoaringBitmap,
    ) -> Result<RoaringBitmap> {
        if offsets.is_empty() {
            return Ok(RoaringBitmap::new());
        }
        match direct_owner(destination, selected, siblings)? {
            Owner::Selected => return Ok(offsets.clone()),
            Owner::Sibling => return Ok(RoaringBitmap::new()),
            Owner::Inherited => {}
        }
        let mut owned = RoaringBitmap::new();
        // Keep dense overlays in bitmap form. Expand at most one row-map block's
        // worth of offsets at a time, so dense blocks need not be read repeatedly.
        let mut offsets = offsets.iter();
        loop {
            let rows: Vec<_> = offsets
                .by_ref()
                .take(DEFAULT_BLOCK_ROWS as usize)
                .map(|off| (off, off))
                .collect();
            if rows.is_empty() {
                return Ok(owned);
            }
            self.trace_replay_sources(destination, rows, selected, siblings, &mut owned)
                .await?;
        }
    }

    async fn trace_replay_sources(
        &self,
        destination: u32,
        rows: Vec<(u32, u32)>,
        selected: &RoaringBitmap,
        siblings: &RoaringBitmap,
        owned: &mut RoaringBitmap,
    ) -> Result<()> {
        // (current offset, original overlay offset). Both supported rewrites
        // preserve source order within each destination, including across hops.
        let mut pending = vec![(destination, rows)];
        while let Some((fragment, rows)) = pending.pop() {
            let index = self.ledger.producer(fragment).ok_or_else(|| {
                corrupt(format!(
                    "no indexed source for replay on fragment {fragment}"
                ))
            })?;
            let transition = &self.ledger.transitions()[index];
            let ordinals: Vec<u64> = match transition.mapping() {
                Mapping::OrderedCompaction(_) => {
                    let destinations = transition.destinations();
                    let i = destinations
                        .iter()
                        .position(|d| d.id == u64::from(fragment))
                        .ok_or_else(|| {
                            corrupt(format!("unknown compaction destination {fragment}"))
                        })?;
                    if rows.last().is_some_and(|&(offset, _)| {
                        u64::from(offset) >= destinations[i].physical_rows
                    }) {
                        return Err(corrupt(format!(
                            "replay offset outside destination {fragment}"
                        )));
                    }
                    let start = destinations[..i]
                        .iter()
                        .map(|d| d.physical_rows)
                        .sum::<u64>();
                    rows.iter()
                        .map(|&(offset, _)| start + u64::from(offset))
                        .collect()
                }
                Mapping::StablePartition(_) => {
                    let offsets = rows.iter().map(|&(offset, _)| offset).collect::<Vec<_>>();
                    self.readers[index]
                        .partition_source_positions(fragment, &offsets)
                        .await?
                }
            };
            let mut start = 0;
            let mut consumed = 0;
            for source in transition.sources() {
                let fragment = source.id as u32;
                let count = match transition.mapping() {
                    Mapping::OrderedCompaction(_) => source.physical_rows - source.num_deleted_rows,
                    Mapping::StablePartition(_) => source.physical_rows,
                };
                let end = start + count;
                let n = ordinals[consumed..].partition_point(|&ordinal| ordinal < end);
                if n == 0 {
                    start = end;
                    continue;
                }
                let group = &rows[consumed..consumed + n];
                match direct_owner(fragment, selected, siblings)? {
                    Owner::Selected => owned.extend(group.iter().map(|&(_, original)| original)),
                    Owner::Sibling => {}
                    Owner::Inherited => {
                        let mut previous = Vec::with_capacity(n);
                        for (&ordinal, &(_, original)) in ordinals[consumed..].iter().zip(group) {
                            let rank = (ordinal - start) as u32;
                            let offset = match transition.mapping() {
                                Mapping::OrderedCompaction(remap) if source.num_deleted_rows != 0 => remap
                                    .compaction_source_offset(fragment, rank)
                                    .ok_or_else(|| {
                                        corrupt(format!(
                                            "missing survivor {rank} of source fragment {fragment}"
                                        ))
                                    })?,
                                _ => rank,
                            };
                            previous.push((offset, original));
                        }
                        pending.push((fragment, previous));
                    }
                }
                consumed += n;
                if consumed == rows.len() {
                    break;
                }
                start = end;
            }
            if consumed != rows.len() {
                return Err(corrupt(format!(
                    "replay offset has no source in transition {index}"
                )));
            }
        }
        Ok(())
    }
}
