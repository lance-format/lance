// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Rules for resolving stable row IDs one fragment at a time.
//!
//! Nothing here reads storage or a cache: callers load row-ID sequences and deletion vectors, then
//! pass them in. A [`RowIdBatch`] holds the requested IDs, a [`PreparedFragment`] maps one
//! fragment's IDs to addresses, and [`RowIdMatches`] combines the answers of several fragments.

use std::ops::{Deref, Range, RangeInclusive};
use std::sync::Arc;

use lance_core::cache::InternalCacheKey;
use lance_core::deepsize::{Context, DeepSizeOf};
use lance_core::utils::address::RowAddress;
use lance_core::utils::deletion::DeletionVector;
use lance_core::{Error, Result};
use roaring::RoaringBitmap;

use super::segment::U64Segment;
use super::{FragmentRowIdIndex, InlineRangeWireIndex, RowIdIndex, RowIdSequence};
use crate::format::InlineRowIds;

/// The error for a stable row ID with two live rows, which means the table is corrupt.
#[doc(hidden)]
pub fn duplicate_live_row_id(row_id: u64) -> Error {
    Error::internal(format!(
        "row id index corrupt: stable row id {row_id} is live in multiple fragments"
    ))
}

/// Requested row IDs, sorted and deduplicated once so that each fragment can be probed with a
/// contiguous slice of them.
#[doc(hidden)]
#[derive(Debug)]
pub struct RowIdBatch {
    /// Unique IDs in ascending order.
    ids: Vec<u64>,
    /// Each requested ID, in ascending order, with its position in the request.
    positions: Vec<(u64, usize)>,
    requested: usize,
}

impl RowIdBatch {
    /// `next_row_id` is an exclusive bound on allocated IDs: larger IDs resolve to `None`
    /// without being looked up.
    pub fn new(row_ids: &[u64], next_row_id: u64) -> Self {
        let mut positions: Vec<_> = row_ids
            .iter()
            .copied()
            .enumerate()
            .filter(|(_, id)| *id < next_row_id)
            .map(|(position, id)| (id, position))
            .collect();
        positions.sort_unstable_by_key(|&(id, _)| id);
        let mut ids: Vec<_> = positions.iter().map(|&(id, _)| id).collect();
        ids.dedup();
        Self {
            ids,
            positions,
            requested: row_ids.len(),
        }
    }

    /// The IDs to look up.
    pub fn ids(&self) -> SortedRowIds<'_> {
        SortedRowIds(&self.ids)
    }

    /// Undo the sorting and deduplication: one entry per requested ID, in request order.
    fn scatter(&self, found: &[Option<RowAddress>]) -> Vec<Option<RowAddress>> {
        let mut result = vec![None; self.requested];
        let mut unique_position = 0;
        for &(id, original_position) in &self.positions {
            if self.ids[unique_position] != id {
                unique_position += 1;
            }
            result[original_position] = found[unique_position];
        }
        result
    }
}

/// Unique row IDs in ascending order, borrowed from a [`RowIdBatch`].
///
/// Lookups that search by position would silently miss rows if the IDs were in any other order,
/// so only a batch can create one.
#[doc(hidden)]
#[derive(Clone, Copy, Debug)]
pub struct SortedRowIds<'a>(&'a [u64]);

impl SortedRowIds<'_> {
    /// The IDs at the positions in `range`, such as those from [`FragmentSpan::candidates`].
    pub fn slice(self, range: Range<usize>) -> Self {
        Self(&self.0[range])
    }
}

impl Deref for SortedRowIds<'_> {
    type Target = [u64];

    fn deref(&self) -> &Self::Target {
        self.0
    }
}

/// The live rows found so far for a [`RowIdBatch`].
///
/// An updated row is in several fragments and live in only one of them, so a match does not end
/// the search: a second live match is reported as corruption.
#[doc(hidden)]
#[derive(Debug)]
pub struct RowIdMatches<'a> {
    batch: &'a RowIdBatch,
    found: Vec<Option<RowAddress>>,
}

impl<'a> RowIdMatches<'a> {
    pub fn new(batch: &'a RowIdBatch) -> Self {
        Self {
            batch,
            found: vec![None; batch.ids.len()],
        }
    }

    /// Record the live address of `batch.ids()[index]` in one fragment.
    pub fn record(&mut self, index: usize, address: RowAddress) -> Result<()> {
        if self.found[index].replace(address).is_some() {
            return Err(duplicate_live_row_id(self.batch.ids[index]));
        }
        Ok(())
    }

    /// Record one fragment's answers for `batch.ids()[range]`.
    pub fn record_range(
        &mut self,
        range: Range<usize>,
        addresses: Vec<Option<RowAddress>>,
    ) -> Result<()> {
        debug_assert_eq!(range.len(), addresses.len(), "fragment lookup length");
        for (index, address) in range.zip(addresses) {
            if let Some(address) = address {
                self.record(index, address)?;
            }
        }
        Ok(())
    }

    /// The answers, one per requested ID, in request order.
    pub fn finish(self) -> Vec<Option<RowAddress>> {
        self.batch.scatter(&self.found)
    }
}

/// Smallest and largest row ID in a fragment, or `None` when it has no rows.
///
/// The bounds can only rule a fragment out, because the IDs between them may have gaps.
#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct FragmentSpan(pub Option<RangeInclusive<u64>>);

impl FragmentSpan {
    /// The positions in `ids` that this fragment could hold.
    pub fn candidates(&self, ids: SortedRowIds<'_>) -> Range<usize> {
        let Some(span) = &self.0 else {
            return 0..0;
        };
        let start = ids.partition_point(|id| *id < *span.start());
        let end = ids.partition_point(|id| *id <= *span.end());
        start..end
    }
}

impl DeepSizeOf for FragmentSpan {
    fn deep_size_of_children(&self, _context: &mut Context) -> usize {
        0
    }
}

/// A fragment's row-ID sequence, before deciding whether and how to index it.
#[doc(hidden)]
pub struct FragmentRowIdSource {
    fragment_id: u32,
    sequence: Arc<RowIdSequence>,
    span: FragmentSpan,
    is_range_only: bool,
}

impl FragmentRowIdSource {
    pub fn new(fragment_id: u32, sequence: Arc<RowIdSequence>) -> Self {
        let is_range_only = sequence
            .segments()
            .iter()
            .all(|segment| matches!(segment, U64Segment::Range(_)));
        Self {
            fragment_id,
            span: FragmentSpan(sequence.row_id_range()),
            is_range_only,
            sequence,
        }
    }

    pub fn span(&self) -> &FragmentSpan {
        &self.span
    }

    /// Whether leaving out deleted rows could make the lookup smaller. Ranges are already compact.
    pub fn can_prune(&self) -> bool {
        !self.is_range_only
    }

    /// Remember only the span, for a request that cannot match this fragment.
    pub fn without_lookup(self) -> PreparedFragment {
        PreparedFragment {
            lookup: None,
            source_rows: self.sequence.len(),
            span: self.span,
            deletion: None,
            is_range_only: self.is_range_only,
            retained: None,
        }
    }

    /// Index the fragment, leaving out deleted rows if they are at least half of it.
    ///
    /// `deletions` are the snapshot's, with the identity that callers compare them by.
    pub fn prepare(
        self,
        deletions: Option<(InternalCacheKey, Arc<DeletionVector>)>,
    ) -> Result<PreparedFragment> {
        let source_rows = self.sequence.len();
        let pruned = deletions.filter(|(_, deleted)| {
            self.can_prune() && deleted.len() as u64 >= source_rows.div_ceil(2)
        });
        // Writers move updated rows into a new fragment; they do not append a
        // second copy to an existing fragment's sequence. Do not hide corrupt
        // source mappings by retrying with snapshot deletions.
        let index = RowIdIndex::new(&[FragmentRowIdIndex {
            fragment_id: self.fragment_id,
            row_id_sequence: self.sequence,
            deletion_vector: pruned
                .as_ref()
                .map(|(_, deleted)| deleted.clone())
                .unwrap_or_default(),
        }])?;
        let retained = pruned
            .as_ref()
            .map(|(_, deleted)| retained_offsets(self.fragment_id, source_rows, deleted))
            .transpose()?;
        Ok(PreparedFragment {
            lookup: Some(PreparedLookup::Index(Arc::new(index))),
            span: self.span,
            deletion: pruned.map(|(identity, _)| identity),
            source_rows,
            is_range_only: self.is_range_only,
            retained,
        })
    }
}

fn retained_offsets(
    fragment_id: u32,
    source_rows: u64,
    deleted: &DeletionVector,
) -> Result<RoaringBitmap> {
    let mut retained = RoaringBitmap::new();
    if let Some(last) = source_rows.checked_sub(1) {
        let last = u32::try_from(last).map_err(|_| {
            Error::corrupt_file_named(
                &fragment_id.to_string(),
                "row-ID source exceeds the physical offset domain".to_owned(),
            )
        })?;
        retained.insert_range(..=last);
    }
    match deleted {
        DeletionVector::Bitmap(bitmap) => retained -= bitmap,
        DeletionVector::Set(set) => {
            for &offset in set {
                retained.remove(offset);
            }
        }
        DeletionVector::NoDeletions => {}
    }
    Ok(retained)
}

#[derive(Debug)]
enum PreparedLookup {
    Index(Arc<RowIdIndex>),
    /// A block directory over a large, range-only inline sequence. It borrows
    /// the encoded bytes at query time, so a cached entry never pins a manifest.
    InlineWire(Arc<InlineRangeWireIndex>),
}

impl DeepSizeOf for PreparedLookup {
    fn deep_size_of_children(&self, context: &mut Context) -> usize {
        match self {
            Self::Index(index) => index.deep_size_of_children(context),
            Self::InlineWire(wire) => wire.deep_size_of_children(context),
        }
    }
}

/// Maps one fragment's stable row IDs to addresses.
///
/// Row IDs never change after a fragment is written, but its deletions do. So a lookup is shared
/// between snapshots, and each request applies its own snapshot's deletions. A lookup prepared
/// without deletions serves any snapshot that contains the fragment. One that left deleted rows
/// out serves only snapshots that also delete them: check [`Self::usable_without_validation`] or
/// [`Self::covers_snapshot`] first.
#[doc(hidden)]
#[derive(Debug)]
pub struct PreparedFragment {
    lookup: Option<PreparedLookup>,
    span: FragmentSpan,
    /// Deletions already applied to the lookup, not necessarily the current snapshot.
    deletion: Option<InternalCacheKey>,
    source_rows: u64,
    is_range_only: bool,
    /// Physical offsets retained by a pruned lookup. This proves whether a later
    /// snapshot can reuse it without retaining the original row-ID sequence.
    retained: Option<RoaringBitmap>,
}

impl DeepSizeOf for PreparedFragment {
    fn deep_size_of_children(&self, context: &mut Context) -> usize {
        self.lookup.deep_size_of_children(context)
            + self
                .retained
                .as_ref()
                .map_or(0, RoaringBitmap::serialized_size)
    }
}

impl PreparedFragment {
    /// Index a large inline sequence without decoding it.
    ///
    /// Returns `None` if the sequence holds anything but ranges, or is not worth indexing this way.
    pub fn try_from_inline_ranges(inline: &InlineRowIds) -> Result<Option<Self>> {
        Ok(
            InlineRangeWireIndex::try_build(inline)?.map(|wire_index| Self {
                span: FragmentSpan(wire_index.span()),
                source_rows: wire_index.total_rows(),
                lookup: Some(PreparedLookup::InlineWire(Arc::new(wire_index))),
                deletion: None,
                is_range_only: true,
                retained: None,
            }),
        )
    }

    /// Drop the lookup and remember only the span.
    pub fn without_lookup(self) -> Self {
        Self {
            lookup: None,
            ..self
        }
    }

    pub fn has_lookup(&self) -> bool {
        self.lookup.is_some()
    }

    pub fn span(&self) -> &FragmentSpan {
        &self.span
    }

    /// Identity of the deletions already applied to this lookup.
    pub fn deletion(&self) -> Option<InternalCacheKey> {
        self.deletion
    }

    /// Whether so many rows were deleted since this was built that rebuilding pays for itself.
    pub fn should_rebuild(&self, deleted_rows: usize) -> bool {
        let retained = self
            .retained
            .as_ref()
            .map_or(self.source_rows, RoaringBitmap::len);
        let live = self.source_rows.saturating_sub(deleted_rows as u64);
        // Reclaim at least half the remaining entries before paying another
        // source read/build. Range lookups are already compact without pruning.
        !self.is_range_only && live < retained && live <= retained / 2
    }

    /// Whether this can serve a snapshot whose deletion vector has not been read.
    ///
    /// `deletion` identifies that snapshot's deletions and `deleted_rows` is the count recorded
    /// in its manifest. `false` means [`Self::covers_snapshot`] has to decide.
    pub fn usable_without_validation(
        &self,
        deletion: Option<InternalCacheKey>,
        deleted_rows: Option<usize>,
    ) -> bool {
        if self.deletion == deletion {
            return true;
        }
        self.deletion.is_none()
            && (self.is_range_only || deleted_rows.is_some_and(|count| !self.should_rebuild(count)))
    }

    /// Whether every row that this lookup leaves out is also deleted in `deleted`.
    pub fn covers_snapshot(&self, deleted: &DeletionVector) -> bool {
        let Some(retained) = &self.retained else {
            return true;
        };
        let removed = self.source_rows - retained.len();
        if removed == 0 {
            return true;
        }
        let outside_retained = match deleted {
            DeletionVector::NoDeletions => 0,
            DeletionVector::Set(set) => set
                .iter()
                .filter(|offset| {
                    u64::from(**offset) < self.source_rows && !retained.contains(**offset)
                })
                .count() as u64,
            DeletionVector::Bitmap(bitmap) => {
                // Retained offsets are in the source domain; ignore any invalid
                // out-of-domain deletions rather than using them as reuse proof.
                let Some(last) = self
                    .source_rows
                    .checked_sub(1)
                    .and_then(|n| u32::try_from(n).ok())
                else {
                    return false;
                };
                bitmap.range_cardinality(..=last) - bitmap.intersection_len(retained)
            }
        };
        outside_retained == removed
    }

    /// Resolve `row_ids`, skipping rows in `deleted`.
    ///
    /// `inline` is the fragment's inline sequence, which a lookup from
    /// [`Self::try_from_inline_ranges`] needs. Without a lookup the result is empty.
    /// Rows that the lookup left out are reported as missing, even if `deleted` lacks them.
    pub fn get_many(
        &self,
        fragment_id: u64,
        inline: Option<&InlineRowIds>,
        row_ids: SortedRowIds<'_>,
        deleted: Option<&DeletionVector>,
    ) -> Result<Vec<Option<RowAddress>>> {
        // The filter runs inside the probe, before duplicate validation. An old
        // deleted copy and a new live copy may occur in different source segments.
        let is_visible = |address: RowAddress| {
            deleted.is_none_or(|deleted| !deleted.contains(address.row_offset()))
        };
        match &self.lookup {
            None => Ok(Vec::new()),
            Some(PreparedLookup::Index(index)) => index.get_many_with_filter(&row_ids, is_visible),
            Some(PreparedLookup::InlineWire(wire_index)) => {
                let inline = inline.ok_or_else(|| {
                    Error::internal(format!(
                        "fragment {fragment_id} inline wire lookup missing inline row id metadata"
                    ))
                })?;
                wire_index.lookup_sorted_unique_with_filter(
                    inline,
                    fragment_id as u32,
                    &row_ids,
                    is_visible,
                )
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use rstest::rstest;

    use super::*;
    use crate::rowids::write_row_ids;

    fn address(fragment_id: u32, offset: u32) -> Option<RowAddress> {
        Some(RowAddress::new_from_parts(fragment_id, offset))
    }

    fn identity(id: u8) -> InternalCacheKey {
        InternalCacheKey::from_bytes([id; 16])
    }

    fn set(offsets: impl IntoIterator<Item = u32>) -> DeletionVector {
        DeletionVector::Set(offsets.into_iter().collect::<HashSet<_>>())
    }

    fn bitmap(offsets: impl IntoIterator<Item = u32>) -> DeletionVector {
        DeletionVector::Bitmap(offsets.into_iter().collect())
    }

    /// Fragment 3 with 100 rows whose IDs are out of order.
    fn shuffled() -> FragmentRowIdSource {
        let ids = (0..100u64).map(|offset| 1000 + offset * 37 % 100);
        FragmentRowIdSource::new(3, Arc::new(RowIdSequence::try_from_iter(ids).unwrap()))
    }

    fn shuffled_id(offset: u64) -> u64 {
        1000 + offset * 37 % 100
    }

    fn batch(ids: &[u64]) -> RowIdBatch {
        RowIdBatch::new(ids, u64::MAX)
    }

    #[test]
    fn batch_answers_in_request_order_with_duplicates_and_unallocated_ids() {
        let batch = RowIdBatch::new(&[7, 90, 3, 7, 5], 90);
        assert_eq!(*batch.ids(), [3, 5, 7]);
        assert_eq!(*batch.ids().slice(1..3), [5, 7]);

        let mut matches = RowIdMatches::new(&batch);
        matches.record(2, RowAddress::new_from_parts(1, 0)).unwrap();
        matches
            .record_range(0..2, vec![address(2, 4), None])
            .unwrap();
        assert_eq!(
            matches.finish(),
            vec![address(1, 0), None, address(2, 4), address(1, 0), None]
        );
    }

    #[test]
    fn second_live_match_is_corruption() {
        let batch = RowIdBatch::new(&[8, 9], 10);
        let mut matches = RowIdMatches::new(&batch);
        matches
            .record_range(0..2, vec![None, address(0, 1)])
            .unwrap();
        let error = matches.record_range(1..2, vec![address(1, 1)]).unwrap_err();
        assert!(matches!(error, Error::Internal { .. }), "{error:?}");
        assert!(
            error
                .to_string()
                .contains("stable row id 9 is live in multiple fragments"),
            "{error}"
        );
    }

    #[rstest]
    #[case::empty_fragment(None, 0..0)]
    #[case::inclusive_bounds(Some(5..=9), 1..3)]
    #[case::between_ids(Some(6..=8), 2..2)]
    #[case::everything(Some(0..=u64::MAX), 0..4)]
    fn span_selects_candidate_ids(
        #[case] span: Option<RangeInclusive<u64>>,
        #[case] expected: Range<usize>,
    ) {
        assert_eq!(
            FragmentSpan(span).candidates(batch(&[1, 5, 9, 12]).ids()),
            expected
        );
    }

    #[test]
    fn lookup_filters_by_the_callers_deletions() {
        let prepared = shuffled().prepare(None).unwrap();
        let mut ids = [shuffled_id(4), shuffled_id(5)];
        ids.sort_unstable();
        let expected = |live: u32| {
            ids.map(|id| {
                (id == shuffled_id(u64::from(live)))
                    .then(|| address(3, live))
                    .flatten()
            })
        };
        let deleted = bitmap([4]);
        assert_eq!(
            prepared
                .get_many(3, None, batch(&ids).ids(), Some(&deleted))
                .unwrap(),
            expected(5)
        );
        let deleted = set([5]);
        assert_eq!(
            prepared
                .get_many(3, None, batch(&ids).ids(), Some(&deleted))
                .unwrap(),
            expected(4)
        );
    }

    #[rstest]
    #[case::under_half(49, false)]
    #[case::half(50, true)]
    fn preparing_prunes_only_a_mostly_deleted_fragment(
        #[case] deleted_rows: u32,
        #[case] pruned: bool,
    ) {
        let deletions = Arc::new(bitmap(0..deleted_rows));
        let prepared = shuffled().prepare(Some((identity(1), deletions))).unwrap();
        assert_eq!(prepared.deletion(), pruned.then(|| identity(1)));
        // Without a filter, a deleted row is found only if it was not pruned.
        assert_eq!(
            prepared
                .get_many(3, None, batch(&[shuffled_id(0)]).ids(), None)
                .unwrap(),
            vec![(!pruned).then(|| address(3, 0)).flatten()]
        );
    }

    #[test]
    fn pruning_releases_the_deleted_mappings() {
        let ids = (0..4096u64).map(|offset| offset * 2053 % 4096);
        let sequence = Arc::new(RowIdSequence::try_from_iter(ids).unwrap());
        let source = || FragmentRowIdSource::new(3, sequence.clone());
        let deletions = set((0..4096).filter(|offset| offset % 16 != 0));

        let full = source().prepare(None).unwrap();
        let pruned = source()
            .prepare(Some((identity(1), Arc::new(deletions))))
            .unwrap();
        let bytes = |fragment: &PreparedFragment| fragment.lookup.deep_size_of();
        assert!(bytes(&pruned) * 4 < bytes(&full));
    }

    #[test]
    fn range_only_fragments_are_never_pruned_or_rebuilt() {
        let source = FragmentRowIdSource::new(3, Arc::new(RowIdSequence::from(50..60)));
        assert!(!source.can_prune());
        let prepared = source
            .prepare(Some((identity(1), Arc::new(bitmap(0..9)))))
            .unwrap();
        assert_eq!(prepared.deletion(), None);
        assert!(!prepared.should_rebuild(9));
        assert!(prepared.usable_without_validation(Some(identity(2)), None));
    }

    #[test]
    fn rebuild_is_due_when_half_of_the_retained_rows_are_deleted() {
        let full = shuffled().prepare(None).unwrap();
        assert!(!full.should_rebuild(49));
        assert!(full.should_rebuild(50));

        let pruned = shuffled()
            .prepare(Some((identity(1), Arc::new(bitmap(0..60)))))
            .unwrap();
        assert!(!pruned.should_rebuild(60));
        assert!(!pruned.should_rebuild(79));
        assert!(pruned.should_rebuild(80));
    }

    #[test]
    fn snapshots_reuse_a_lookup_only_if_it_has_every_live_row() {
        let full = shuffled().prepare(None).unwrap();
        assert!(full.covers_snapshot(&DeletionVector::NoDeletions));
        assert!(full.usable_without_validation(None, None));
        assert!(full.usable_without_validation(Some(identity(2)), Some(49)));
        assert!(!full.usable_without_validation(Some(identity(2)), Some(50)));
        // The manifest does not have to record a count.
        assert!(!full.usable_without_validation(Some(identity(2)), None));

        let pruned = shuffled()
            .prepare(Some((identity(1), Arc::new(set(0..60)))))
            .unwrap();
        assert!(pruned.usable_without_validation(Some(identity(1)), None));
        assert!(!pruned.usable_without_validation(Some(identity(2)), Some(61)));
        assert!(!pruned.usable_without_validation(None, None));

        assert!(!pruned.covers_snapshot(&DeletionVector::NoDeletions));
        for deletions in [set, bitmap] as [fn(Vec<u32>) -> DeletionVector; 2] {
            assert!(pruned.covers_snapshot(&deletions((0..60).collect())));
            assert!(pruned.covers_snapshot(&deletions((0..70).collect())));
            // Row 0 is live in this snapshot, but the lookup left it out.
            assert!(!pruned.covers_snapshot(&deletions((1..70).collect())));
            // Offsets past the end of the fragment are no evidence for row 0.
            assert!(!pruned.covers_snapshot(&deletions((1..60).chain([100]).collect())));
        }
    }

    #[test]
    fn inline_ranges_are_resolved_from_the_encoded_sequence() {
        // Even IDs, so that every row is a range of its own.
        let mut sequence = RowIdSequence::new();
        for id in 0..4096u64 {
            sequence.extend(RowIdSequence::from(id * 2..id * 2 + 1));
        }
        let inline = InlineRowIds::from(write_row_ids(&sequence));
        let prepared = PreparedFragment::try_from_inline_ranges(&inline)
            .unwrap()
            .unwrap();
        assert_eq!(prepared.span().0, Some(0..=8190));
        let deleted = bitmap([2]);
        // Requested out of order, which the encoded lookup could not search by itself.
        assert_eq!(
            prepared
                .get_many(3, Some(&inline), batch(&[4, 2, 3]).ids(), Some(&deleted))
                .unwrap(),
            vec![address(3, 1), None, None]
        );
        let error = prepared
            .get_many(3, None, batch(&[2]).ids(), None)
            .unwrap_err();
        assert!(matches!(error, Error::Internal { .. }), "{error:?}");
        assert!(error.to_string().contains("fragment 3"), "{error}");

        let prepared = prepared.without_lookup();
        assert!(!prepared.has_lookup());
        assert_eq!(prepared.span().0, Some(0..=8190));
    }
}
