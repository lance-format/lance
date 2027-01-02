// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! One row-ID lookup merged from many fragments with overlapping row IDs.
//!
//! Probing each fragment costs O(fragments) per requested ID when their row-ID ranges overlap. A
//! [`MergedSourceGroup`] answers in O(1) instead. It leaves out deletions, so that every snapshot
//! containing its fragments can share it and apply its own.
//!
//! Nothing here reads storage or a cache. [`GroupPlan`] decides from the manifest and row-ID
//! ranges whether merging is worthwhile, and the caller loads the sequences and passes them to a
//! [`GroupBuilder`].

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use lance_core::cache::InternalCacheKey;
use lance_core::deepsize::{Context, DeepSizeOf};
use lance_core::utils::address::RowAddress;
use lance_core::{Error, Result};
use rayon::prelude::*;

use super::RowIdSequence;
use super::prepared::{RowIdBatch, RowIdMatches, duplicate_live_row_id};
use super::range_map::{FragmentRanges, RowIdRangeMap};
use crate::format::{Fragment, RowIdMeta};

/// Overlap depth above which a shared source-merged lookup beats probing
/// individual fragments (matches `rowids::index::MAX_PROBE_DEPTH`).
#[doc(hidden)]
pub const GROUP_OVERLAP_THRESHOLD: usize = 64;
/// Number of evenly spaced candidate fragments sampled to confirm high overlap
/// before allocating a merged group.
const SAMPLE_STRIDE_COUNT: usize = 64;
/// Fewest sampled fragments that must overlap before a sample counts as crowded. Fewer could be
/// chance, in a sample much smaller than the table.
const MIN_SAMPLE_DEPTH: usize = 8;
/// Encoded value in [`GroupLookup::Dense`] indicating an unpopulated row ID.
const EMPTY_SLOT: u64 = 0;
/// Encoded value in [`GroupLookup::Dense`] indicating multiple candidate
/// physical addresses stored in `overflow`.
const MULTI_SLOT: u64 = u64::MAX;

type Overflow = HashMap<u64, Vec<RowAddress>>;

/// Immutable, deletion-free lookup shared across snapshots that contain the
/// same underlying fragment sources.
#[doc(hidden)]
#[derive(Debug)]
pub struct MergedSourceGroup {
    /// Sorted unique immutable source identities covered by this group.
    sources: Vec<InternalCacheKey>,
    lookup: GroupLookup,
}

#[derive(Debug)]
enum GroupLookup {
    /// Direct `addrs[row_id]` table when row IDs are dense (`next_row_id <= 2 * rows`).
    /// Each slot stores `0` for absent, `u64::MAX` for overflow/multi-candidate,
    /// or `u64::from(RowAddress) + 1` for a single candidate.
    Dense {
        addrs: Vec<AtomicU64>,
        overflow: Overflow,
    },
    /// Sorted `(ids, addrs)` table when overlapping row IDs have wide gaps.
    Sparse {
        ids: Vec<u64>,
        addrs: Vec<u64>,
        overflow: Overflow,
    },
}

fn overflow_deep_size(overflow: &Overflow) -> usize {
    overflow.capacity() * std::mem::size_of::<(u64, Vec<RowAddress>)>()
        + overflow
            .values()
            .map(|addrs| addrs.capacity() * std::mem::size_of::<RowAddress>())
            .sum::<usize>()
}

impl DeepSizeOf for MergedSourceGroup {
    fn deep_size_of_children(&self, _context: &mut Context) -> usize {
        let sources_bytes = self.sources.capacity() * std::mem::size_of::<InternalCacheKey>();
        let lookup_bytes = match &self.lookup {
            GroupLookup::Dense { addrs, overflow } => {
                addrs.capacity() * std::mem::size_of::<AtomicU64>() + overflow_deep_size(overflow)
            }
            GroupLookup::Sparse {
                ids,
                addrs,
                overflow,
            } => {
                ids.capacity() * std::mem::size_of::<u64>()
                    + addrs.capacity() * std::mem::size_of::<u64>()
                    + overflow_deep_size(overflow)
            }
        };
        sources_bytes + lookup_bytes
    }
}

/// Every copy of one row, live or deleted.
#[derive(Debug, Clone, Copy)]
enum Candidates<'a> {
    None,
    Single(RowAddress),
    Multi(&'a [RowAddress]),
}

impl MergedSourceGroup {
    /// Identities of the fragment sources in this group, sorted and unique.
    pub fn sources(&self) -> &[InternalCacheKey] {
        &self.sources
    }

    fn candidates(&self, id: u64) -> Candidates<'_> {
        let (stored, overflow) = match &self.lookup {
            GroupLookup::Dense { addrs, overflow } => {
                let stored = usize::try_from(id)
                    .ok()
                    .and_then(|i| addrs.get(i))
                    .map_or(MULTI_SLOT, |slot| slot.load(Ordering::Relaxed));
                match stored {
                    EMPTY_SLOT => return Candidates::None,
                    MULTI_SLOT => (MULTI_SLOT, overflow),
                    encoded => (encoded - 1, overflow),
                }
            }
            GroupLookup::Sparse {
                ids,
                addrs,
                overflow,
            } => match ids.binary_search(&id) {
                Ok(position) => (addrs[position], overflow),
                Err(_) => return Candidates::None,
            },
        };
        if stored != MULTI_SLOT {
            return Candidates::Single(RowAddress::from(stored));
        }
        overflow
            .get(&id)
            .map_or(Candidates::None, |addrs| Candidates::Multi(addrs))
    }

    /// Resolve `row_ids` for a snapshot where no fragment in this group has deletions.
    ///
    /// Answers are in request order. IDs at or above `next_row_id` were never allocated.
    pub fn get_many_undeleted(
        &self,
        row_ids: &[u64],
        next_row_id: u64,
    ) -> Result<Vec<Option<RowAddress>>> {
        row_ids
            .iter()
            .map(|&id| {
                if id >= next_row_id {
                    return Ok(None);
                }
                match self.candidates(id) {
                    Candidates::None => Ok(None),
                    Candidates::Single(address) => Ok(Some(address)),
                    Candidates::Multi([address]) => Ok(Some(*address)),
                    Candidates::Multi(_) => Err(duplicate_live_row_id(id)),
                }
            })
            .collect()
    }

    /// Find every copy of the requested rows, before their deletions are loaded.
    pub fn probe(&self, batch: &RowIdBatch) -> GroupProbe<'_> {
        GroupProbe {
            candidates: batch.ids().iter().map(|&id| self.candidates(id)).collect(),
        }
    }
}

/// Copies of the requested rows, live or deleted, from [`MergedSourceGroup::probe`].
///
/// Load the deletions of [`Self::fragment_ids`], then call [`Self::record_live`].
#[doc(hidden)]
#[derive(Debug)]
pub struct GroupProbe<'a> {
    candidates: Vec<Candidates<'a>>,
}

impl GroupProbe<'_> {
    /// Fragments holding a copy of a requested row. May repeat.
    pub fn fragment_ids(&self) -> impl Iterator<Item = u32> + '_ {
        self.addresses().map(|(_, address)| address.fragment_id())
    }

    /// Record the copies that `is_visible` accepts, for the batch that was probed.
    pub fn record_live(
        &self,
        matches: &mut RowIdMatches<'_>,
        is_visible: impl Fn(RowAddress) -> bool,
    ) -> Result<()> {
        self.addresses()
            .filter(|&(_, address)| is_visible(address))
            .try_for_each(|(index, address)| matches.record(index, address))
    }

    fn addresses(&self) -> impl Iterator<Item = (usize, RowAddress)> + '_ {
        self.candidates
            .iter()
            .enumerate()
            .flat_map(|(index, candidates)| {
                match candidates {
                    Candidates::None => &[],
                    Candidates::Single(address) => std::slice::from_ref(address),
                    Candidates::Multi(addresses) => *addresses,
                }
                .iter()
                .map(move |&address| (index, address))
            })
    }
}

/// Fragments to merge, and the size of the merged lookup.
#[doc(hidden)]
#[derive(Debug)]
pub struct GroupPlan {
    candidates: Vec<usize>,
    total_rows: usize,
    /// Length of a direct table over all allocated row IDs, if one is compact and fits.
    dense_len: Option<usize>,
}

impl GroupPlan {
    /// Returns `None` if too few fragments qualify, most of their rows are deleted, or the merged
    /// lookup would exceed `max_bytes`.
    pub fn new(fragments: &[Fragment], next_row_id: u64, max_bytes: usize) -> Option<Self> {
        let mut candidates: Vec<usize> = Vec::new();
        for (idx, fragment) in fragments.iter().enumerate() {
            let Some(rows) = fragment.physical_rows else {
                continue;
            };
            if rows == 0 {
                continue;
            }
            // Compact Range-only inline fragments are already O(1) and tiny; never
            // fold them into an 8-bytes/row merged table. Uses the memoized zero-alloc
            // exact wire classifier instead of decoding the full sequence per query.
            if let Some(RowIdMeta::Inline(inline)) = &fragment.row_id_meta
                && inline.is_range_only()
            {
                continue;
            }
            candidates.push(idx);
        }
        if candidates.len() <= GROUP_OVERLAP_THRESHOLD {
            return None;
        }
        Self::for_fragments(fragments, candidates, next_row_id, max_bytes)
    }

    /// Plan to merge exactly the fragments at `candidates`, which are positions in the manifest.
    ///
    /// Returns `None` if most of their rows are deleted, or the merged lookup would exceed
    /// `max_bytes`.
    pub fn for_fragments(
        fragments: &[Fragment],
        candidates: Vec<usize>,
        next_row_id: u64,
        max_bytes: usize,
    ) -> Option<Self> {
        let mut total_physical_rows: u64 = 0;
        let mut total_deleted_rows: u64 = 0;
        for &idx in &candidates {
            let fragment = &fragments[idx];
            // Without a row count there is no way to bound the size.
            total_physical_rows =
                total_physical_rows.saturating_add(fragment.physical_rows? as u64);
            if let Some(del) = &fragment.deletion_file
                && let Some(deleted) = del.num_deleted_rows
            {
                total_deleted_rows = total_deleted_rows.saturating_add(deleted as u64);
            }
        }
        if total_physical_rows == 0 {
            return None;
        }

        // Preserve pruned per-fragment lookup for cold heavily-deleted snapshots.
        let total_live_rows = total_physical_rows.saturating_sub(total_deleted_rows);
        if total_live_rows.saturating_mul(2) < total_physical_rows {
            return None;
        }

        let dense_len = usize::try_from(next_row_id).ok().filter(|&len| {
            len > 0
                && (len as u64) <= total_physical_rows.saturating_mul(2)
                && len.saturating_mul(std::mem::size_of::<AtomicU64>()) <= max_bytes
        });
        let sparse_fits = usize::try_from(total_physical_rows)
            .ok()
            .is_some_and(|rows| rows.saturating_mul(16) <= max_bytes);
        if dense_len.is_none() && !sparse_fits {
            return None;
        }
        Some(Self {
            candidates,
            total_rows: total_physical_rows as usize,
            dense_len,
        })
    }

    /// Positions in the manifest of the fragments to merge.
    pub fn candidates(&self) -> &[usize] {
        &self.candidates
    }

    /// Evenly spaced candidates whose ranges show whether the fragments overlap enough.
    pub fn sample(&self) -> Vec<usize> {
        let sample_count = SAMPLE_STRIDE_COUNT.min(self.candidates.len());
        (0..sample_count)
            .map(|sample| self.candidates[sample * self.candidates.len() / sample_count])
            .collect()
    }

    /// Whether the candidates are likely to be crowded, given the ranges of [`Self::sample`].
    pub fn is_sample_crowded(&self, sample: &[FragmentRanges]) -> bool {
        // An ID that is covered by this many of the sample is likely covered by more than the
        // threshold among all candidates.
        let depth = GROUP_OVERLAP_THRESHOLD * sample.len() / self.candidates.len() + 1;
        !RowIdRangeMap::new((0..).zip(sample))
            .covered_by_at_least(depth.max(MIN_SAMPLE_DEPTH))
            .is_empty()
    }

    /// Start building. Allocates the whole table, so call this on a CPU thread.
    pub fn builder(&self) -> GroupBuilder {
        match self.dense_len {
            Some(len) => GroupBuilder::dense(len),
            None => GroupBuilder::sparse(self.total_rows),
        }
    }
}

/// Builds a [`MergedSourceGroup`] from batches of sequences, so that a caller never has to hold
/// all of them in memory.
#[doc(hidden)]
pub struct GroupBuilder {
    table: BuildTable,
}

enum BuildTable {
    Dense {
        addrs: Vec<AtomicU64>,
        overflow: Mutex<Overflow>,
    },
    /// Unsorted `(row ID, address)` pairs.
    Sparse(Vec<(u64, u64)>),
}

impl GroupBuilder {
    /// A direct table over IDs below `len`. Larger IDs are still found, but less compactly.
    fn dense(len: usize) -> Self {
        Self {
            table: BuildTable::Dense {
                addrs: std::iter::repeat_with(|| AtomicU64::new(EMPTY_SLOT))
                    .take(len)
                    .collect(),
                overflow: Mutex::default(),
            },
        }
    }

    /// A sorted table, for IDs with wide gaps between them.
    pub fn sparse(expected_rows: usize) -> Self {
        Self {
            table: BuildTable::Sparse(Vec::with_capacity(expected_rows)),
        }
    }

    /// Add fragments, given as `(fragment ID, row IDs)`. Uses the rayon pool.
    pub fn add(&mut self, batch: Vec<(u64, Arc<RowIdSequence>)>) -> Result<()> {
        match &mut self.table {
            BuildTable::Dense { addrs, overflow } => {
                let (addrs, overflow) = (addrs.as_slice(), &*overflow);
                batch.into_par_iter().try_for_each(|(fragment_id, seq)| {
                    for_each_row(fragment_id, &seq, |id, addr| {
                        insert_dense_slot(addrs, overflow, id, addr)
                    })
                })
            }
            BuildTable::Sparse(pairs) => batch.into_iter().try_for_each(|(fragment_id, seq)| {
                for_each_row(fragment_id, &seq, |id, addr| {
                    pairs.push((id, u64::from(addr)));
                    Ok(())
                })
            }),
        }
    }

    /// Finish the lookup over `sources`, the sorted identities of the added fragments.
    ///
    /// Sorts a sparse table, so call this on a CPU thread.
    pub fn finish(self, sources: Vec<InternalCacheKey>) -> Result<MergedSourceGroup> {
        let lookup = match self.table {
            BuildTable::Dense { addrs, overflow } => GroupLookup::Dense {
                addrs,
                overflow: overflow.into_inner().map_err(|error| {
                    Error::internal(format!("dense group overflow poisoned: {error}"))
                })?,
            },
            BuildTable::Sparse(pairs) => sparse_lookup(pairs)?,
        };
        Ok(MergedSourceGroup { sources, lookup })
    }
}

fn for_each_row(
    fragment_id: u64,
    seq: &RowIdSequence,
    mut visit: impl FnMut(u64, RowAddress) -> Result<()>,
) -> Result<()> {
    let frag_id = u32::try_from(fragment_id)
        .map_err(|_| Error::invalid_input(format!("fragment id {fragment_id} exceeds u32")))?;
    for (offset, id) in seq.iter().enumerate() {
        let offset = u32::try_from(offset).map_err(|_| {
            Error::invalid_input(format!(
                "fragment {frag_id} row offset {offset} exceeds u32 for row ID {id}"
            ))
        })?;
        visit(id, RowAddress::new_from_parts(frag_id, offset))?;
    }
    Ok(())
}

fn duplicate_position(id: u64) -> Error {
    Error::internal(format!(
        "row id index corrupt: stable row id {id} has multiple physical positions"
    ))
}

fn insert_dense_slot(
    addrs: &[AtomicU64],
    overflow: &Mutex<Overflow>,
    id: u64,
    addr: RowAddress,
) -> Result<()> {
    let raw = u64::from(addr);
    let idx = usize::try_from(id).ok().filter(|&i| i < addrs.len());
    if let Some(idx) = idx
        && raw < MULTI_SLOT - 1
    {
        let encoded = raw + 1;
        if addrs[idx]
            .compare_exchange(EMPTY_SLOT, encoded, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            return Ok(());
        }
    }
    let mut map = overflow
        .lock()
        .map_err(|error| Error::internal(format!("dense group overflow poisoned: {error}")))?;
    let entry = map.entry(id).or_default();
    if let Some(idx) = idx {
        let previous = addrs[idx].swap(MULTI_SLOT, Ordering::AcqRel);
        if previous != EMPTY_SLOT && previous != MULTI_SLOT {
            let prev_addr = RowAddress::from(previous - 1);
            if prev_addr.fragment_id() == addr.fragment_id() {
                return Err(duplicate_position(id));
            }
            entry.push(prev_addr);
        }
    }
    if entry
        .iter()
        .any(|existing| existing.fragment_id() == addr.fragment_id())
    {
        return Err(duplicate_position(id));
    }
    entry.push(addr);
    Ok(())
}

fn sparse_lookup(mut pairs: Vec<(u64, u64)>) -> Result<GroupLookup> {
    pairs.par_sort_unstable_by_key(|&(id, _)| id);
    let mut ids = Vec::with_capacity(pairs.len());
    let mut addrs = Vec::with_capacity(pairs.len());
    let mut overflow = Overflow::new();
    let mut i = 0;
    while i < pairs.len() {
        let id = pairs[i].0;
        let mut j = i + 1;
        while j < pairs.len() && pairs[j].0 == id {
            j += 1;
        }
        if j - i == 1 {
            ids.push(id);
            addrs.push(pairs[i].1);
        } else {
            let mut seen_frags = HashSet::with_capacity(j - i);
            let mut group_addrs = Vec::with_capacity(j - i);
            for &(_, raw) in &pairs[i..j] {
                let addr = RowAddress::from(raw);
                if !seen_frags.insert(addr.fragment_id()) {
                    return Err(duplicate_position(id));
                }
                group_addrs.push(addr);
            }
            ids.push(id);
            addrs.push(MULTI_SLOT);
            overflow.insert(id, group_addrs);
        }
        i = j;
    }
    ids.shrink_to_fit();
    addrs.shrink_to_fit();
    Ok(GroupLookup::Sparse {
        ids,
        addrs,
        overflow,
    })
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;
    use crate::format::{DeletionFile, DeletionFileType, InlineRowIds};
    use crate::rowids::write_row_ids;

    const ROWS: usize = 10;
    const FRAGMENTS: usize = 80;
    const PLENTY: usize = 1 << 20;

    fn address(fragment_id: u32, offset: u32) -> RowAddress {
        RowAddress::new_from_parts(fragment_id, offset)
    }

    /// Fragments that store their row IDs in a data file, which the planner does not look into.
    fn fragments(count: usize) -> Vec<Fragment> {
        (0..count as u64)
            .map(|id| {
                let mut fragment = Fragment::new(id);
                fragment.physical_rows = Some(ROWS);
                fragment.row_id_meta = Some(RowIdMeta::Column);
                fragment
            })
            .collect()
    }

    fn deleted(rows: usize) -> Option<DeletionFile> {
        Some(DeletionFile {
            read_version: 1,
            id: 1,
            file_type: DeletionFileType::Bitmap,
            num_deleted_rows: Some(rows),
            base_id: None,
            path: None,
            inline: None,
        })
    }

    fn plan(fragments: &[Fragment], next_row_id: u64) -> Option<GroupPlan> {
        GroupPlan::new(fragments, next_row_id, PLENTY)
    }

    fn sequence(ids: impl IntoIterator<Item = u64>) -> Arc<RowIdSequence> {
        Arc::new(RowIdSequence::try_from_iter(ids).unwrap())
    }

    fn is_dense(builder: &GroupBuilder) -> bool {
        matches!(builder.table, BuildTable::Dense { .. })
    }

    /// `spread` separates the IDs, so that a large one makes the planner pick the sparse table.
    #[rstest]
    #[case::dense(1)]
    #[case::sparse(1000)]
    fn group_finds_every_copy_and_the_caller_picks_the_live_one(#[case] spread: u64) {
        let total = (FRAGMENTS * ROWS) as u64;
        let id_at = |row: u64| (row * 37 % total) * spread;
        let next_row_id = total * spread;
        let plan = plan(&fragments(FRAGMENTS), next_row_id).unwrap();
        let mut builder = plan.builder();
        assert_eq!(is_dense(&builder), spread == 1);

        // Fragments 0..80 hold every row. Fragment 90 has newer copies of rows 5 and 6.
        let sequences: Vec<_> = (0..FRAGMENTS as u64)
            .map(|fragment| {
                let rows = fragment * ROWS as u64..(fragment + 1) * ROWS as u64;
                (fragment, sequence(rows.map(id_at)))
            })
            .chain([(90, sequence([id_at(5), id_at(6)]))])
            .collect();
        for batch in sequences.chunks(7) {
            builder.add(batch.to_vec()).unwrap();
        }
        let group = builder.finish(Vec::new()).unwrap();

        let requested = [id_at(799), id_at(5), id_at(13), next_row_id, id_at(5)];
        let batch = RowIdBatch::new(&requested, next_row_id);
        let probe = group.probe(&batch);
        let mut hit: Vec<_> = probe.fragment_ids().collect();
        hit.sort_unstable();
        assert_eq!(hit, vec![0, 1, 79, 90]);

        let mut matches = RowIdMatches::new(&batch);
        probe
            .record_live(&mut matches, |found| found != address(0, 5))
            .unwrap();
        assert_eq!(
            matches.finish(),
            vec![
                Some(address(79, 9)),
                Some(address(90, 0)),
                Some(address(1, 3)),
                None,
                Some(address(90, 0)),
            ]
        );

        assert_eq!(
            group
                .get_many_undeleted(&[id_at(13), next_row_id, id_at(799)], next_row_id)
                .unwrap(),
            vec![Some(address(1, 3)), None, Some(address(79, 9))]
        );
        let mut matches = RowIdMatches::new(&batch);
        for error in [
            probe.record_live(&mut matches, |_| true).unwrap_err(),
            group
                .get_many_undeleted(&[id_at(5)], next_row_id)
                .unwrap_err(),
        ] {
            assert!(matches!(error, Error::Internal { .. }), "{error:?}");
            let expected = format!("row id {} is live in multiple fragments", id_at(5));
            assert!(error.to_string().contains(&expected), "{error}");
        }
    }

    #[rstest]
    #[case::unassigned_id(8)]
    #[case::id_past_the_dense_table(1_000_000)]
    fn unknown_ids_have_no_address(#[case] id: u64) {
        for mut builder in [GroupBuilder::dense(10), GroupBuilder::sparse(2)] {
            builder.add(vec![(0, sequence([1, 7]))]).unwrap();
            let group = builder.finish(Vec::new()).unwrap();
            assert_eq!(
                group.get_many_undeleted(&[7, id], u64::MAX).unwrap(),
                vec![Some(address(0, 1)), None]
            );
        }
    }

    #[test]
    fn dense_table_keeps_ids_past_its_end() {
        let mut builder = GroupBuilder::dense(2);
        builder.add(vec![(0, sequence([1, 7]))]).unwrap();
        let group = builder.finish(Vec::new()).unwrap();
        assert_eq!(
            group.get_many_undeleted(&[7], 8).unwrap(),
            vec![Some(address(0, 1))]
        );
    }

    #[test]
    fn one_row_id_twice_in_a_fragment_is_corruption() {
        let repeated = || {
            let mut sequence = RowIdSequence::from(3..5);
            sequence.extend(RowIdSequence::from(4..6));
            vec![(0, Arc::new(sequence))]
        };
        let dense = GroupBuilder::dense(10).add(repeated()).unwrap_err();
        let mut sparse = GroupBuilder::sparse(4);
        sparse.add(repeated()).unwrap();
        for error in [dense, sparse.finish(Vec::new()).unwrap_err()] {
            assert!(matches!(error, Error::Internal { .. }), "{error:?}");
            assert!(
                error
                    .to_string()
                    .contains("stable row id 4 has multiple physical positions"),
                "{error}"
            );
        }
    }

    #[test]
    fn plan_needs_more_fragments_than_the_threshold() {
        assert!(plan(&fragments(GROUP_OVERLAP_THRESHOLD), 640).is_none());
        let plan = plan(&fragments(GROUP_OVERLAP_THRESHOLD + 1), 650).unwrap();
        assert_eq!(plan.candidates().len(), GROUP_OVERLAP_THRESHOLD + 1);
        let sample = plan.sample();
        assert_eq!(sample.len(), SAMPLE_STRIDE_COUNT);
        assert!(sample.is_sorted_by(|a, b| a < b), "{sample:?}");
    }

    #[test]
    fn plan_skips_fragments_that_are_already_compact() {
        let mut fragments = fragments(FRAGMENTS);
        let range = InlineRowIds::from(write_row_ids(&RowIdSequence::from(0..10)));
        fragments[0].row_id_meta = Some(RowIdMeta::Inline(range));
        fragments[1].physical_rows = Some(0);
        fragments[2].physical_rows = None;
        let plan = plan(&fragments, 800).unwrap();
        assert_eq!(plan.candidates(), (3..FRAGMENTS).collect::<Vec<_>>());
    }

    #[rstest]
    #[case::half_deleted(5, true)]
    #[case::mostly_deleted(6, false)]
    fn plan_rejects_mostly_deleted_fragments(#[case] rows: usize, #[case] accepted: bool) {
        let mut fragments = fragments(FRAGMENTS);
        for fragment in &mut fragments {
            fragment.deletion_file = deleted(rows);
        }
        assert_eq!(plan(&fragments, 800).is_some(), accepted);
    }

    /// 800 rows: 8 bytes per allocated ID if dense, 16 bytes per row if sparse.
    #[rstest]
    #[case::dense_fits(800, 6_400, Some(true))]
    #[case::nothing_fits(800, 6_399, None)]
    #[case::too_many_gaps_for_dense(1_601, 12_808, Some(false))]
    #[case::sparse_too_large(1_601, 12_799, None)]
    fn plan_respects_the_byte_budget(
        #[case] next_row_id: u64,
        #[case] max_bytes: usize,
        #[case] dense: Option<bool>,
    ) {
        let plan = GroupPlan::new(&fragments(FRAGMENTS), next_row_id, max_bytes);
        assert_eq!(plan.map(|plan| is_dense(&plan.builder())), dense);
    }

    /// `depth` of 64 sampled fragments overlap, in a table of `total`.
    #[rstest]
    #[case::small_table_all_overlap(64, 65, true)]
    #[case::small_table_some_overlap(32, 65, false)]
    #[case::same_depth_in_a_larger_table(32, 200, true)]
    #[case::too_few_to_tell(7, 100_000, false)]
    fn sampled_depth_is_scaled_to_the_table(
        #[case] depth: u64,
        #[case] total: usize,
        #[case] expected: bool,
    ) {
        let far_apart = 1 << 20;
        let sample: Vec<_> = (0..64)
            .map(|fragment| {
                let start = if fragment < depth {
                    fragment
                } else {
                    fragment * far_apart
                };
                let row_ids = (0..100).map(|row| start + 3 * row);
                FragmentRanges::new(&RowIdSequence::try_from_iter(row_ids).unwrap())
            })
            .collect();
        let plan = GroupPlan::new(&fragments(total), 1, usize::MAX).unwrap();
        assert_eq!(plan.is_sample_crowded(&sample), expected);
    }
}
