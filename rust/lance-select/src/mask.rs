// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::ops::{Range, RangeBounds, RangeInclusive};
use std::sync::Arc;
use std::{collections::BTreeMap, io::Read};

use arrow_array::{Array, BinaryArray, GenericBinaryArray};
use arrow_buffer::{Buffer, NullBuffer, OffsetBuffer};
use byteorder::{ReadBytesExt, WriteBytesExt};
use itertools::Itertools;
use lance_core::deepsize::DeepSizeOf;
use roaring::{MultiOps, RoaringBitmap, RoaringTreemap};
use tracing::warn;

use lance_core::cache::{CacheCodecImpl, CacheEntryReader, CacheEntryWriter};
use lance_core::utils::address::RowAddress;
use lance_core::{Error, Result};

mod nullable;
mod prepared;
mod runs;

pub use nullable::{NullableRowAddrMask, NullableRowAddrSet};
pub use prepared::PreparedRowAddrMask;
pub use runs::MaskRangeRuns;

/// A mask that selects or deselects rows based on an allow-list or block-list.
#[derive(Clone, Debug, DeepSizeOf, PartialEq)]
pub enum RowAddrMask {
    AllowList(RowAddrTreeMap),
    BlockList(RowAddrTreeMap),
}

impl Default for RowAddrMask {
    fn default() -> Self {
        // Empty block list means all rows are allowed
        Self::BlockList(RowAddrTreeMap::new())
    }
}

impl RowAddrMask {
    // Create a mask allowing all rows, this is an alias for [default]
    pub fn all_rows() -> Self {
        Self::default()
    }

    // Create a mask that doesn't allow anything
    pub fn allow_nothing() -> Self {
        Self::AllowList(RowAddrTreeMap::new())
    }

    // Create a mask from an allow list
    pub fn from_allowed(allow_list: RowAddrTreeMap) -> Self {
        Self::AllowList(allow_list)
    }

    // Create a mask from a block list
    pub fn from_block(block_list: RowAddrTreeMap) -> Self {
        Self::BlockList(block_list)
    }

    /// Share the backing row map for O(1) cloning with copy-on-write on mutation.
    pub fn into_shared(self) -> Self {
        match self {
            Self::AllowList(allow_list) => Self::AllowList(allow_list.into_shared()),
            Self::BlockList(block_list) => Self::BlockList(block_list.into_shared()),
        }
    }

    pub fn block_list(&self) -> Option<&RowAddrTreeMap> {
        match self {
            Self::BlockList(block_list) => Some(block_list),
            _ => None,
        }
    }

    pub fn allow_list(&self) -> Option<&RowAddrTreeMap> {
        match self {
            Self::AllowList(allow_list) => Some(allow_list),
            _ => None,
        }
    }

    /// True if the row_id is selected by the mask, false otherwise
    pub fn selected(&self, row_id: u64) -> bool {
        match self {
            Self::AllowList(allow_list) => allow_list.contains(row_id),
            Self::BlockList(block_list) => !block_list.contains(row_id),
        }
    }

    /// True if every row_id is selected. Lets callers (e.g. the FTS wand
    /// loop) skip per-row mask checks entirely, which in turn lets the
    /// deferred-row_id scoring path skip loading the row_id column.
    pub fn is_select_all(&self) -> bool {
        matches!(self, Self::BlockList(b) if b.is_empty())
    }

    /// Returns whether this mask selects every row in `rows`.
    ///
    /// Vector search asks this for every probed partition, so it compares the
    /// maps in place instead of building their difference or intersection.
    pub fn selects_all(&self, rows: &RowAddrTreeMap) -> bool {
        match self {
            Self::AllowList(allow_list) => rows.is_subset(allow_list),
            Self::BlockList(block_list) => rows.is_disjoint(block_list),
        }
    }

    /// Return the indices of the input row ids that were valid
    ///
    /// Rows are grouped by fragment so the fragment's selection is looked up
    /// once per run instead of once per row. `None` and `Full` runs emit
    /// directly without buffering. Strictly ascending `Partial` runs of at
    /// least 64 rows scan the bitmap range directly in lockstep when the
    /// range cardinality is small relative to the run, avoiding temporary
    /// `RoaringBitmap` allocations, and fall back to per-row probes otherwise.
    pub fn selected_indices<'a>(&self, row_ids: impl Iterator<Item = &'a u64> + 'a) -> Vec<u64> {
        let mut out = Vec::new();
        self.for_each_selected(row_ids, |offset| out.push(offset as u64));
        out
    }

    /// [`Self::selected_indices`] as `u32` offsets into `out`, cleared first,
    /// so a scan over many partitions reuses one buffer.
    ///
    /// Callers must pass fewer than `u32::MAX` rows; an index partition always
    /// does. Use [`Self::selected_indices`] when the row count is unbounded.
    pub fn selected_offsets_into<'a>(
        &self,
        row_ids: impl Iterator<Item = &'a u64> + 'a,
        out: &mut Vec<u32>,
    ) {
        out.clear();
        self.for_each_selected(row_ids, |offset| out.push(offset as u32));
    }

    /// Calls `emit` with the position of every selected row id. Positions stay
    /// `usize` here, so no caller's offset goes through `u32` and then back out.
    fn for_each_selected<'a>(
        &self,
        row_ids: impl Iterator<Item = &'a u64> + 'a,
        mut emit: impl FnMut(usize),
    ) {
        // Scanning a sparse bitmap range beats per-row probes only once a run
        // is long enough and the matching range is sparse relative to the run.
        const BULK_RUN_MIN: usize = 64;
        let (tree, allow) = match self {
            Self::AllowList(tree) => (tree, true),
            Self::BlockList(tree) => (tree, false),
        };
        #[derive(Clone, Copy)]
        enum RunState<'b> {
            Uninit,
            All,
            Nothing,
            PartialAsc(&'b RoaringBitmap),
            PartialDirect(&'b RoaringBitmap),
        }
        fn flush_partial_asc(
            bitmap: &RoaringBitmap,
            allow: bool,
            start: usize,
            run: &mut Vec<u32>,
            emit: &mut impl FnMut(usize),
        ) {
            if run.is_empty() {
                return;
            }
            if run.len() >= BULK_RUN_MIN {
                let first = run[0];
                let last = run[run.len() - 1];
                // RoaringBitmap cardinality is at most 2^32, so `* 2` cannot overflow u64.
                if bitmap.range_cardinality(first..=last) * 2 <= run.len() as u64 {
                    let mut iter = bitmap.range(first..=last);
                    let mut next = iter.next();
                    for (offset, &row) in run.iter().enumerate() {
                        while next.is_some_and(|hit| hit < row) {
                            next = iter.next();
                        }
                        if (next == Some(row)) == allow {
                            emit(start + offset);
                        }
                    }
                    run.clear();
                    return;
                }
            }
            for (offset, &row) in run.iter().enumerate() {
                if bitmap.contains(row) == allow {
                    emit(start + offset);
                }
            }
            run.clear();
        }
        let tree_map = tree.as_map();
        if tree_map.is_empty() {
            if !allow {
                for (idx, _) in row_ids.enumerate() {
                    emit(idx);
                }
            }
            return;
        }
        let mut cur_fragment: u32 = 0;
        let mut state = RunState::Uninit;
        let mut run: Vec<u32> = Vec::new();
        let mut run_start = 0usize;
        for (idx, &row_id) in row_ids.enumerate() {
            let fragment = (row_id >> 32) as u32;
            if matches!(state, RunState::Uninit) || cur_fragment != fragment {
                if let RunState::PartialAsc(bitmap) = state {
                    flush_partial_asc(bitmap, allow, run_start, &mut run, &mut emit);
                }
                cur_fragment = fragment;
                state = match tree_map.get(&fragment) {
                    None => {
                        if allow {
                            RunState::Nothing
                        } else {
                            RunState::All
                        }
                    }
                    Some(RowAddrSelection::Full) => {
                        if allow {
                            RunState::All
                        } else {
                            RunState::Nothing
                        }
                    }
                    Some(RowAddrSelection::Partial(bitmap)) => {
                        run_start = idx;
                        RunState::PartialAsc(bitmap)
                    }
                };
            }
            match state {
                RunState::All => emit(idx),
                RunState::Nothing => {}
                RunState::PartialDirect(bitmap) => {
                    if bitmap.contains(row_id as u32) == allow {
                        emit(idx);
                    }
                }
                RunState::PartialAsc(bitmap) => {
                    let row = row_id as u32;
                    if run.last().is_some_and(|&last| last >= row) {
                        for (offset, &prev) in run.iter().enumerate() {
                            if bitmap.contains(prev) == allow {
                                emit(run_start + offset);
                            }
                        }
                        run.clear();
                        if bitmap.contains(row) == allow {
                            emit(idx);
                        }
                        state = RunState::PartialDirect(bitmap);
                    } else {
                        run.push(row);
                    }
                }
                RunState::Uninit => unreachable!(),
            }
        }
        if let RunState::PartialAsc(bitmap) = state {
            flush_partial_asc(bitmap, allow, run_start, &mut run, &mut emit);
        }
    }

    /// Also block the given addrs
    pub fn also_block(self, block_list: RowAddrTreeMap) -> Self {
        match self {
            Self::AllowList(allow_list) => Self::AllowList(allow_list - block_list),
            Self::BlockList(existing) => Self::BlockList(existing | block_list),
        }
    }

    /// Build a mask from serialized [`RowAddrTreeMap`] payloads.
    ///
    /// `allow` selects rows, `block` excludes them; each is the output of
    /// [`RowAddrTreeMap::serialize_into`]. Returns `None` when neither is given,
    /// which callers read as "no mask" rather than "select nothing".
    ///
    /// Bytes rather than treemaps on purpose: a caller living in a different
    /// dynamically-linked extension module has its own copy of these Rust types
    /// and cannot hand one over, but both sides agree on this encoding.
    pub fn from_serialized_parts(
        allow: Option<&[u8]>,
        block: Option<&[u8]>,
    ) -> Result<Option<Self>> {
        // Name the offending side: the underlying failure is a bare "failed to
        // fill whole buffer", which tells a caller holding two blobs nothing.
        fn decode(bytes: &[u8], which: &str) -> Result<RowAddrTreeMap> {
            RowAddrTreeMap::deserialize_from(bytes).map_err(|e| {
                Error::invalid_input(format!(
                    "row address {which} is not a serialized RowAddrTreeMap: {e}"
                ))
            })
        }
        let allow = allow.map(|b| decode(b, "allowlist")).transpose()?;
        let block = block.map(|b| decode(b, "blocklist")).transpose()?;
        Ok(match (allow, block) {
            (Some(allow), Some(block)) => Some(Self::from_allowed(allow).also_block(block)),
            (Some(allow), None) => Some(Self::from_allowed(allow)),
            (None, Some(block)) => Some(Self::from_block(block)),
            (None, None) => None,
        })
    }

    /// [`Self::intersect`] without consuming either side: only the result is
    /// allocated, so masks shared from caches are combined without a copy.
    pub fn intersect_ref(&self, other: &Self) -> Self {
        match (self, other) {
            (Self::AllowList(a), Self::AllowList(b)) => Self::AllowList(a.intersection(b)),
            (Self::AllowList(allow), Self::BlockList(block))
            | (Self::BlockList(block), Self::AllowList(allow)) => {
                Self::AllowList(allow.difference(block))
            }
            (Self::BlockList(a), Self::BlockList(b)) => {
                Self::BlockList(RowAddrTreeMap::union_all(&[a, b]))
            }
        }
    }

    /// Intersect two masks: a row survives only if both select it.
    ///
    /// Lets a planner apply a caller-supplied mask at one boundary rather than
    /// at every branch that produces rows, which is how branches get missed.
    pub fn intersect(self, other: Self) -> Self {
        match (self, other) {
            // Owning both block lists lets the union move fragments over.
            (Self::BlockList(a), Self::BlockList(b)) => Self::BlockList(a | b),
            // Narrow the allow list, whichever side it is on.
            (block @ Self::BlockList(_), allow) => allow.intersect_with(&block),
            (lhs, rhs) => lhs.intersect_with(&rhs),
        }
    }

    /// [`Self::intersect`] with `other` borrowed: `self` is narrowed in place
    /// where it can be, so folding shared masks into an owned one allocates
    /// nothing per step.
    pub fn intersect_with(self, other: &Self) -> Self {
        match (self, other) {
            (Self::AllowList(a), Self::AllowList(b)) => Self::AllowList(a & b),
            (Self::AllowList(a), Self::BlockList(b)) => Self::AllowList(a - b),
            (Self::BlockList(a), Self::AllowList(b)) => Self::AllowList(b.difference(&a)),
            (Self::BlockList(a), Self::BlockList(b)) => Self::BlockList(a | b),
        }
    }

    /// Whether this mask can select a row of any of `fragments`, judged by
    /// fragment key alone: an allow list must hold rows under one of the
    /// keys, a block list must leave one of them less than whole. Addresses
    /// name their fragment in the high 32 bits; row ids do not, so this is
    /// only meaningful for address-domain masks.
    pub fn may_select_fragments(&self, fragments: &RoaringBitmap) -> bool {
        match self {
            Self::AllowList(allow) => fragments.iter().any(|fragment| match allow.get(&fragment) {
                None => false,
                Some(RowAddrSelection::Full) => true,
                Some(RowAddrSelection::Partial(rows)) => !rows.is_empty(),
            }),
            Self::BlockList(block) => fragments
                .iter()
                .any(|fragment| !matches!(block.get(&fragment), Some(RowAddrSelection::Full))),
        }
    }

    /// Whether this mask can select any of `rows`, without building the
    /// intersection. A whole fragment of `rows` against a partial block is
    /// taken as selectable: the block would have to name every offset of
    /// the fragment to rule it out, which the map cannot tell.
    pub fn may_select_any(&self, rows: &RowAddrTreeMap) -> bool {
        match self {
            Self::AllowList(allow) => {
                rows.iter().any(
                    |(fragment, selection)| match (allow.get(fragment), selection) {
                        (None, _) => false,
                        (Some(RowAddrSelection::Full), RowAddrSelection::Full) => true,
                        (Some(RowAddrSelection::Full), RowAddrSelection::Partial(rows))
                        | (Some(RowAddrSelection::Partial(rows)), RowAddrSelection::Full) => {
                            !rows.is_empty()
                        }
                        (
                            Some(RowAddrSelection::Partial(allowed)),
                            RowAddrSelection::Partial(rows),
                        ) => !allowed.is_disjoint(rows),
                    },
                )
            }
            Self::BlockList(block) => {
                rows.iter().any(
                    |(fragment, selection)| match (block.get(fragment), selection) {
                        (None, RowAddrSelection::Full) => true,
                        (None, RowAddrSelection::Partial(rows)) => !rows.is_empty(),
                        (Some(RowAddrSelection::Full), _) => false,
                        (Some(RowAddrSelection::Partial(_)), RowAddrSelection::Full) => true,
                        (
                            Some(RowAddrSelection::Partial(blocked)),
                            RowAddrSelection::Partial(rows),
                        ) => !rows.is_subset(blocked),
                    },
                )
            }
        }
    }

    /// Also allow the given addrs
    pub fn also_allow(self, allow_list: RowAddrTreeMap) -> Self {
        match self {
            Self::AllowList(existing) => Self::AllowList(existing | allow_list),
            Self::BlockList(block_list) => Self::BlockList(block_list - allow_list),
        }
    }

    /// Convert a mask into an arrow array
    ///
    /// A row addr mask is not very arrow-compatible.  We can't make it a batch with
    /// two columns because the block list and allow list will have different lengths.  Also,
    /// there is no Arrow type for compressed bitmaps.
    ///
    /// However, we need to shove it into some kind of Arrow container to pass it along the
    /// datafusion stream.  Perhaps, in the future, we can add row addr masks as first class
    /// types in datafusion, and this can be passed along as a mask / selection vector.
    ///
    /// We serialize this as a variable length binary array with two items.  The first item
    /// is the block list and the second item is the allow list.
    pub fn into_arrow(&self) -> Result<BinaryArray> {
        // NOTE: This serialization format must be stable as it is used in IPC.
        let (block_list, allow_list) = match self {
            Self::AllowList(allow_list) => (None, Some(allow_list)),
            Self::BlockList(block_list) => (Some(block_list), None),
        };

        let block_list_length = block_list
            .as_ref()
            .map(|bl| bl.serialized_size())
            .unwrap_or(0);
        let allow_list_length = allow_list
            .as_ref()
            .map(|al| al.serialized_size())
            .unwrap_or(0);
        let lengths = vec![block_list_length, allow_list_length];
        let offsets = OffsetBuffer::from_lengths(lengths);
        let mut value_bytes = vec![0; block_list_length + allow_list_length];
        let mut validity = vec![false, false];
        if let Some(block_list) = &block_list {
            validity[0] = true;
            block_list.serialize_into(&mut value_bytes[0..])?;
        }
        if let Some(allow_list) = &allow_list {
            validity[1] = true;
            allow_list.serialize_into(&mut value_bytes[block_list_length..])?;
        }
        let values = Buffer::from(value_bytes);
        let nulls = NullBuffer::from(validity);
        Ok(BinaryArray::try_new(offsets, values, Some(nulls))?)
    }

    /// Deserialize a row address mask from Arrow
    pub fn from_arrow(array: &GenericBinaryArray<i32>) -> Result<Self> {
        let block_list = if array.is_null(0) {
            None
        } else {
            Some(RowAddrTreeMap::deserialize_from(array.value(0)))
        }
        .transpose()?;

        let allow_list = if array.is_null(1) {
            None
        } else {
            Some(RowAddrTreeMap::deserialize_from(array.value(1)))
        }
        .transpose()?;

        let res = match (block_list, allow_list) {
            (Some(bl), None) => Self::BlockList(bl),
            (None, Some(al)) => Self::AllowList(al),
            (Some(block), Some(allow)) => Self::AllowList(allow).also_block(block),
            (None, None) => Self::all_rows(),
        };
        Ok(res)
    }

    /// Return the maximum number of row addresses that could be selected by this mask
    ///
    /// Will be None if this is a BlockList (unbounded)
    pub fn max_len(&self) -> Option<u64> {
        match self {
            Self::AllowList(selection) => selection.len(),
            Self::BlockList(_) => None,
        }
    }

    /// Iterate over the row addresses that are selected by the mask
    ///
    /// This is only possible if this is an AllowList and the maps don't contain
    /// any "full fragment" blocks.
    pub fn iter_addrs(&self) -> Option<Box<dyn Iterator<Item = RowAddress> + '_>> {
        match self {
            Self::AllowList(allow_list) => {
                if let Some(allow_iter) = allow_list.row_addrs() {
                    Some(Box::new(allow_iter))
                } else {
                    None
                }
            }
            Self::BlockList(_) => None, // Can't iterate over block list
        }
    }
}

impl std::ops::Not for RowAddrMask {
    type Output = Self;

    fn not(self) -> Self::Output {
        match self {
            Self::AllowList(allow_list) => Self::BlockList(allow_list),
            Self::BlockList(block_list) => Self::AllowList(block_list),
        }
    }
}

impl std::ops::BitAnd for RowAddrMask {
    type Output = Self;

    fn bitand(self, rhs: Self) -> Self::Output {
        self.intersect(rhs)
    }
}

impl std::ops::BitOr for RowAddrMask {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self::Output {
        match (self, rhs) {
            (Self::AllowList(a), Self::AllowList(b)) => Self::AllowList(a | b),
            (Self::AllowList(allow), Self::BlockList(block))
            | (Self::BlockList(block), Self::AllowList(allow)) => Self::BlockList(block - allow),
            (Self::BlockList(a), Self::BlockList(b)) => Self::BlockList(a & b),
        }
    }
}

/// Common operations over a set of rows (either row ids or row addresses).
///
/// The concrete representation can be address-based (`RowAddrTreeMap`) or
/// id-based (for example a future `RowIdSet`), but the semantics are the same:
/// a set of unique rows.
pub trait RowSetOps: Clone + Sized {
    /// Logical row handle (`u64` for both row ids and row addresses).
    type Row;

    /// Returns true if the set is empty.
    fn is_empty(&self) -> bool;

    /// Returns the number of rows in the set, if it is known.
    ///
    /// Implementations that cannot always compute an exact size (for example
    /// because of "full fragment" markers) should return `None`.
    fn len(&self) -> Option<u64>;

    /// Remove a value from the row set.
    fn remove(&mut self, row: Self::Row) -> bool;

    /// Returns whether this set contains the given row.
    fn contains(&self, row: Self::Row) -> bool;

    /// Returns the union of `other` and init self.
    fn union_all(other: &[&Self]) -> Self;

    /// Builds a row set from an iterator of rows.
    fn from_sorted_iter<I>(iter: I) -> Result<Self>
    where
        I: IntoIterator<Item = Self::Row>;
}

/// A collection of row addresses.
///
/// Note: For stable row id mode, this may be split into a separate structure in the future.
///
/// These row ids may either be stable-style (where they can be an incrementing
/// u64 sequence) or address style, where they are a fragment id and a row offset.
#[derive(Clone, Debug, DeepSizeOf)]
enum TreeMapStorage {
    Owned(BTreeMap<u32, RowAddrSelection>),
    Shared(Arc<BTreeMap<u32, RowAddrSelection>>),
}

impl Default for TreeMapStorage {
    fn default() -> Self {
        Self::Owned(BTreeMap::new())
    }
}

/// When address style, this supports setting entire fragments as selected,
/// without needing to enumerate all the ids in the fragment.
///
/// This is similar to a [RoaringTreemap] but it is optimized for the case where
/// entire fragments are selected or deselected.
#[derive(Clone, Debug, Default, DeepSizeOf)]
pub struct RowAddrTreeMap {
    /// The contents of the set. If there is a pair (k, Full) then the entire
    /// fragment k is selected. If there is a pair (k, Partial(v)) then the
    /// fragment k has the selected rows in v.
    ///
    /// Newly constructed maps stay `Owned` with zero `Arc` or atomic overhead.
    /// Calling [`Self::into_shared`] promotes a non-empty map to `Shared` for
    /// O(1) cloning (for example on scalar-index cache hits or exact mask
    /// bounds) with copy-on-write back to `Owned` on mutation.
    inner: TreeMapStorage,
}

impl PartialEq for RowAddrTreeMap {
    fn eq(&self, other: &Self) -> bool {
        if self.ptr_eq(other) {
            return true;
        }
        self.as_map() == other.as_map()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum RowAddrSelection {
    Full,
    Partial(RoaringBitmap),
}

impl DeepSizeOf for RowAddrSelection {
    fn deep_size_of_children(&self, _context: &mut lance_core::deepsize::Context) -> usize {
        match self {
            Self::Full => 0,
            Self::Partial(bitmap) => bitmap.serialized_size(),
        }
    }
}

impl RowAddrSelection {
    fn union_all(selections: &[&Self]) -> Self {
        let mut is_full = false;

        let res = Self::Partial(
            selections
                .iter()
                .filter_map(|selection| match selection {
                    Self::Full => {
                        is_full = true;
                        None
                    }
                    Self::Partial(bitmap) => Some(bitmap),
                })
                .union(),
        );

        if is_full { Self::Full } else { res }
    }
}

impl RowAddrSelection {
    /// Stands in for a selection taken out of a map by value; allocates nothing.
    fn take(&mut self) -> Self {
        std::mem::replace(self, Self::Partial(RoaringBitmap::new()))
    }

    /// Whether this selection is covered by the corresponding fragment in another map.
    fn is_subset_of(&self, other: Option<&Self>) -> bool {
        match (self, other) {
            (_, Some(Self::Full)) => true,
            // roaring 0.11's `is_subset` checks a bitmap container against a run
            // container one value at a time. That is the pairing a vector
            // partition's stored rows (collected into bitmap containers) meet in
            // a restricted deletion mask, whose fragments are inserted as ranges
            // (run containers), so every probe walked the whole partition.
            // Counting the intersection compares each pairing run- or word-wise.
            (Self::Partial(lhs), Some(Self::Partial(rhs))) => {
                let len = lhs.len();
                len <= rhs.len() && lhs.intersection_len(rhs) == len
            }
            (Self::Partial(lhs), None) => lhs.is_empty(),
            (Self::Full, Some(Self::Partial(rhs))) => rhs.is_full(),
            (Self::Full, None) => false,
        }
    }

    /// The rows of one fragment held by both sides, or `None` if there are
    /// none. An owned `lhs` is narrowed in place, a borrowed one is not copied
    /// first. The one definition behind `&=` and
    /// [`RowAddrTreeMap::intersection`].
    fn intersection(lhs: Cow<'_, Self>, rhs: &Self) -> Option<Self> {
        let selection = match (lhs, rhs) {
            (lhs, Self::Full) => lhs.into_owned(),
            (Cow::Borrowed(Self::Full) | Cow::Owned(Self::Full), rhs) => rhs.clone(),
            (Cow::Borrowed(Self::Partial(lhs)), Self::Partial(rhs)) => Self::Partial(lhs & rhs),
            (Cow::Owned(Self::Partial(mut lhs)), Self::Partial(rhs)) => {
                lhs &= rhs;
                Self::Partial(lhs)
            }
        };
        let is_empty = matches!(&selection, Self::Partial(set) if set.is_empty());
        (!is_empty).then_some(selection)
    }

    /// The rows of one fragment that `lhs` holds and `rhs` does not, or `None`
    /// if there are none. An owned `lhs` is narrowed in place, a borrowed one
    /// is not copied first. The one definition behind `-=` and
    /// [`RowAddrTreeMap::difference`].
    fn difference(lhs: Cow<'_, Self>, rhs: &Self) -> Option<Self> {
        let set = match (lhs, rhs) {
            (_, Self::Full) => return None,
            (Cow::Borrowed(Self::Full) | Cow::Owned(Self::Full), Self::Partial(rhs)) => {
                // This generally won't be hit.
                if rhs.is_empty() {
                    return Some(Self::Full);
                }
                let mut set = RoaringBitmap::full();
                set -= rhs;
                return Some(Self::Partial(set));
            }
            (Cow::Borrowed(Self::Partial(lhs)), Self::Partial(rhs)) => lhs - rhs,
            (Cow::Owned(Self::Partial(mut lhs)), Self::Partial(rhs)) => {
                lhs -= rhs;
                lhs
            }
        };
        (!set.is_empty()).then_some(Self::Partial(set))
    }
}

impl RowAddrTreeMap {
    #[inline]
    fn from_inner(inner: BTreeMap<u32, RowAddrSelection>) -> Self {
        Self {
            inner: TreeMapStorage::Owned(inner),
        }
    }

    /// Promote a non-empty map to copy-on-write shared storage so subsequent
    /// clones are O(1) reference-count increments instead of deep bitmap copies.
    ///
    /// Empty maps remain owned and allocate nothing.
    pub fn into_shared(self) -> Self {
        match self.inner {
            TreeMapStorage::Owned(map) if map.is_empty() => Self::from_inner(map),
            TreeMapStorage::Owned(map) => Self {
                inner: TreeMapStorage::Shared(Arc::new(map)),
            },
            shared @ TreeMapStorage::Shared(_) => Self { inner: shared },
        }
    }

    /// Whether this map currently uses copy-on-write shared storage.
    #[inline]
    pub fn is_shared(&self) -> bool {
        matches!(self.inner, TreeMapStorage::Shared(_))
    }

    #[inline]
    pub(super) fn as_map(&self) -> &BTreeMap<u32, RowAddrSelection> {
        match &self.inner {
            TreeMapStorage::Owned(map) => map,
            TreeMapStorage::Shared(arc) => arc,
        }
    }

    #[inline]
    pub(super) fn ptr_eq(&self, other: &Self) -> bool {
        match (&self.inner, &other.inner) {
            (TreeMapStorage::Shared(lhs), TreeMapStorage::Shared(rhs)) => Arc::ptr_eq(lhs, rhs),
            _ => false,
        }
    }

    #[inline]
    fn inner_mut(&mut self) -> &mut BTreeMap<u32, RowAddrSelection> {
        if let TreeMapStorage::Owned(ref mut map) = self.inner {
            return map;
        }
        self.make_owned()
    }

    #[cold]
    #[inline(never)]
    fn make_owned(&mut self) -> &mut BTreeMap<u32, RowAddrSelection> {
        let TreeMapStorage::Shared(arc) =
            std::mem::replace(&mut self.inner, TreeMapStorage::Owned(BTreeMap::new()))
        else {
            unreachable!()
        };
        self.inner = TreeMapStorage::Owned(Arc::unwrap_or_clone(arc));
        match &mut self.inner {
            TreeMapStorage::Owned(map) => map,
            TreeMapStorage::Shared(_) => unreachable!(),
        }
    }

    fn has_no_empty_partial(map: &BTreeMap<u32, RowAddrSelection>) -> bool {
        map.values()
            .all(|sel| !matches!(sel, RowAddrSelection::Partial(bm) if bm.is_empty()))
    }

    /// Whether every row of `self` is also in `other`, without allocating.
    ///
    /// A full fragment in `self` is only covered by a full fragment (or a
    /// full bitmap) in `other`.
    pub fn is_subset(&self, other: &Self) -> bool {
        if self.ptr_eq(other) {
            return true;
        }
        let lhs = self.as_map();
        let rhs = other.as_map();
        // A dense probe can walk the sorted keys with at most two mask
        // entries per probe fragment on average. Sparse probes use lookups.
        if lhs.len() < rhs.len().div_ceil(2) {
            return lhs
                .iter()
                .all(|(fragment, lhs)| lhs.is_subset_of(rhs.get(fragment)));
        }

        let Some((&first_fragment, _)) = lhs.first_key_value() else {
            return true;
        };
        // Stop at the first rejected row even when the probe begins far into the mask.
        let mut allowed = rhs.range(first_fragment..);
        let mut next_allowed = allowed.next();
        lhs.iter().all(|(fragment, lhs)| {
            while next_allowed.is_some_and(|(id, _)| id < fragment) {
                next_allowed = allowed.next();
            }
            let rhs = next_allowed
                .filter(|(id, _)| *id == fragment)
                .map(|(_, selection)| selection);
            lhs.is_subset_of(rhs)
        })
    }

    /// Whether `self` and `other` hold no row in common, without allocating.
    pub fn is_disjoint(&self, other: &Self) -> bool {
        let lhs = self.as_map();
        let rhs = other.as_map();
        if lhs.is_empty() || rhs.is_empty() {
            return true;
        }
        let (smaller, larger) = if lhs.len() <= rhs.len() {
            (lhs, rhs)
        } else {
            (rhs, lhs)
        };
        smaller
            .iter()
            .all(|(fragment, s)| match (s, larger.get(fragment)) {
                (_, None) => true,
                (RowAddrSelection::Partial(s), Some(RowAddrSelection::Partial(l))) => {
                    s.is_disjoint(l)
                }
                (RowAddrSelection::Partial(s), Some(RowAddrSelection::Full)) => s.is_empty(),
                (RowAddrSelection::Full, Some(RowAddrSelection::Partial(l))) => l.is_empty(),
                (RowAddrSelection::Full, Some(RowAddrSelection::Full)) => false,
            })
    }

    /// Rows held by both maps, allocating only the result.
    pub fn intersection(&self, other: &Self) -> Self {
        let lhs = self.as_map();
        let rhs = other.as_map();
        if lhs.is_empty() || rhs.is_empty() {
            return Self::new();
        }
        if self.ptr_eq(other) && Self::has_no_empty_partial(lhs) {
            return self.clone();
        }
        let (smaller, larger) = if lhs.len() <= rhs.len() {
            (lhs, rhs)
        } else {
            (rhs, lhs)
        };
        let inner = smaller
            .iter()
            .filter_map(|(fragment, s)| {
                let l = larger.get(fragment)?;
                Some((
                    *fragment,
                    RowAddrSelection::intersection(Cow::Borrowed(s), l)?,
                ))
            })
            .collect();
        Self::from_inner(inner)
    }

    /// Rows of `self` that `other` does not hold, allocating only the result.
    pub fn difference(&self, other: &Self) -> Self {
        let lhs = self.as_map();
        if lhs.is_empty() {
            return Self::new();
        }
        let rhs = other.as_map();
        if rhs.is_empty() {
            return self.clone();
        }
        if self.ptr_eq(other) {
            return Self::new();
        }
        if self.is_shared() {
            let has_no_effect = rhs
                .iter()
                .all(|(fragment, rhs_sel)| match lhs.get(fragment) {
                    None => true,
                    Some(RowAddrSelection::Partial(lhs_bm)) if !lhs_bm.is_empty() => {
                        match rhs_sel {
                            RowAddrSelection::Full => false,
                            RowAddrSelection::Partial(rhs_bm) => lhs_bm.is_disjoint(rhs_bm),
                        }
                    }
                    _ => false,
                });
            if has_no_effect {
                return self.clone();
            }
        }
        let inner = lhs
            .iter()
            .filter_map(|(fragment, lhs_sel)| {
                let selection = match rhs.get(fragment) {
                    Some(rhs_sel) => RowAddrSelection::difference(Cow::Borrowed(lhs_sel), rhs_sel)?,
                    None => lhs_sel.clone(),
                };
                Some((*fragment, selection))
            })
            .collect();
        Self::from_inner(inner)
    }
}

impl RowSetOps for RowAddrTreeMap {
    type Row = u64;

    fn is_empty(&self) -> bool {
        self.as_map().is_empty()
    }

    fn len(&self) -> Option<u64> {
        self.as_map()
            .values()
            .map(|row_addr_selection| match row_addr_selection {
                RowAddrSelection::Full => None,
                RowAddrSelection::Partial(indices) => Some(indices.len()),
            })
            .try_fold(0_u64, |acc, next| next.map(|next| next + acc))
    }

    fn remove(&mut self, row: Self::Row) -> bool {
        let upper = (row >> 32) as u32;
        let lower = row as u32;
        // Avoid cloning a shared map when the row is not present.
        if self.is_shared() && !self.contains(row) {
            return false;
        }
        let inner = self.inner_mut();
        match inner.get_mut(&upper) {
            None => false,
            Some(RowAddrSelection::Full) => {
                let mut set = RoaringBitmap::full();
                set.remove(lower);
                inner.insert(upper, RowAddrSelection::Partial(set));
                true
            }
            Some(RowAddrSelection::Partial(lower_set)) => {
                let removed = lower_set.remove(lower);
                if lower_set.is_empty() {
                    inner.remove(&upper);
                }
                removed
            }
        }
    }

    fn contains(&self, row: Self::Row) -> bool {
        let upper = (row >> 32) as u32;
        let lower = row as u32;
        match self.as_map().get(&upper) {
            None => false,
            Some(RowAddrSelection::Full) => true,
            Some(RowAddrSelection::Partial(fragment_set)) => fragment_set.contains(lower),
        }
    }

    fn union_all(other: &[&Self]) -> Self {
        let mut non_empty = other.iter().copied().filter(|map| !map.is_empty());
        let Some(first) = non_empty.next() else {
            return Self::new();
        };
        if non_empty.next().is_none() {
            return first.clone();
        }

        let mut new_map = BTreeMap::new();

        for map in other {
            for (fragment, selection) in map.as_map() {
                new_map
                    .entry(fragment)
                    // I hate this allocation, but I can't think of a better way
                    .or_insert_with(|| Vec::with_capacity(other.len()))
                    .push(selection);
            }
        }

        let new_map = new_map
            .into_iter()
            .map(|(&fragment, selections)| (fragment, RowAddrSelection::union_all(&selections)))
            .collect();

        Self::from_inner(new_map)
    }

    #[track_caller]
    fn from_sorted_iter<I>(iter: I) -> Result<Self>
    where
        I: IntoIterator<Item = Self::Row>,
    {
        let mut iter = iter.into_iter().peekable();
        let mut inner = BTreeMap::new();

        while let Some(row_id) = iter.peek() {
            let fragment_id = (row_id >> 32) as u32;
            let next_bitmap_iter = iter
                .peeking_take_while(|row_id| (row_id >> 32) as u32 == fragment_id)
                .map(|row_id| row_id as u32);
            let Ok(bitmap) = RoaringBitmap::from_sorted_iter(next_bitmap_iter) else {
                return Err(Error::internal(
                    "RowAddrTreeMap::from_sorted_iter called with non-sorted input",
                ));
            };
            inner.insert(fragment_id, RowAddrSelection::Partial(bitmap));
        }

        Ok(Self::from_inner(inner))
    }
}

impl RowAddrTreeMap {
    /// Create an empty set
    pub fn new() -> Self {
        Self::default()
    }

    /// An iterator of row addrs
    ///
    /// If there are any "full fragment" items then this can't be calculated and None
    /// is returned
    pub fn row_addrs(&self) -> Option<impl Iterator<Item = RowAddress> + '_> {
        let inner = self.as_map();
        let inner_iters = inner
            .iter()
            .filter_map(|(frag_id, row_addr_selection)| match row_addr_selection {
                RowAddrSelection::Full => None,
                RowAddrSelection::Partial(bitmap) => Some(
                    bitmap
                        .iter()
                        .map(|row_offset| RowAddress::new_from_parts(*frag_id, row_offset)),
                ),
            })
            .collect::<Vec<_>>();
        if inner_iters.len() != inner.len() {
            None
        } else {
            Some(inner_iters.into_iter().flatten())
        }
    }

    /// Insert a single value into the set
    ///
    /// Returns true if the value was not already in the set.
    ///
    /// ```rust
    /// use lance_select::{RowAddrTreeMap, RowSetOps};
    ///
    /// let mut set = RowAddrTreeMap::new();
    /// assert_eq!(set.insert(10), true);
    /// assert_eq!(set.insert(10), false);
    /// assert_eq!(set.contains(10), true);
    /// ```
    pub fn insert(&mut self, value: u64) -> bool {
        let fragment = (value >> 32) as u32;
        let row_addr = value as u32;
        if self.is_shared() && self.contains(value) {
            return false;
        }
        let inner = self.inner_mut();
        match inner.get_mut(&fragment) {
            None => {
                let mut set = RoaringBitmap::new();
                set.insert(row_addr);
                inner.insert(fragment, RowAddrSelection::Partial(set));
                true
            }
            Some(RowAddrSelection::Full) => false,
            Some(RowAddrSelection::Partial(set)) => set.insert(row_addr),
        }
    }

    /// Insert a range of values into the set, returning the number of new values.
    /// Empty ranges leave the set unchanged.
    pub fn insert_range<R: RangeBounds<u64>>(&mut self, range: R) -> u64 {
        let start = match range.start_bound() {
            std::ops::Bound::Included(&start) => start,
            std::ops::Bound::Excluded(&start) => match start.checked_add(1) {
                Some(start) => start,
                None => return 0,
            },
            std::ops::Bound::Unbounded => 0,
        };

        let end = match range.end_bound() {
            std::ops::Bound::Included(&end) => end,
            std::ops::Bound::Excluded(&end) => match end.checked_sub(1) {
                Some(end) => end,
                None => return 0,
            },
            std::ops::Bound::Unbounded => u64::MAX,
        };
        if start > end {
            return 0;
        }

        let (start_high, start_low) = ((start >> 32) as u32, start as u32);
        let (end_high, end_low) = ((end >> 32) as u32, end as u32);
        let mut count = 0;
        let inner = self.inner_mut();

        for fragment in start_high..=end_high {
            let start = if fragment == start_high { start_low } else { 0 };
            let end = if fragment == end_high {
                end_low
            } else {
                u32::MAX
            };
            match inner.get_mut(&fragment) {
                None => {
                    let mut set = RoaringBitmap::new();
                    count += set.insert_range(start..=end);
                    inner.insert(fragment, RowAddrSelection::Partial(set));
                }
                Some(RowAddrSelection::Full) => {}
                Some(RowAddrSelection::Partial(set)) => {
                    count += set.insert_range(start..=end);
                }
            }
        }

        count
    }

    /// Build a set from many independently sorted runs of row addresses.
    ///
    /// Each run must be sorted ascending; the runs may interleave arbitrarily
    /// and may repeat addresses (the result is a set). This is the cheap way
    /// to assemble the output of a scan that produced one sorted chunk per
    /// page or partition: building one map per run and unioning them costs
    /// O(runs x fragments) tiny bitmaps, whereas here every address is
    /// bucketed by fragment in a single pass, a bucket is sorted only if the
    /// runs that fed it actually interleaved, and exactly one bitmap is built
    /// per fragment.
    ///
    /// Cost is O(N) plus O(n log n) for each bucket whose runs interleaved,
    /// where N is the total number of addresses and n the bucket size.
    pub fn from_sorted_runs<'a, I>(runs: I) -> Self
    where
        I: IntoIterator<Item = &'a [u64]>,
    {
        // fragment -> (low 32 bits of every address seen, still sorted?)
        let mut buckets: HashMap<u32, (Vec<u32>, bool)> = HashMap::new();
        for run in runs {
            let mut rest = run;
            while let Some(&first) = rest.first() {
                let fragment = (first >> 32) as u32;
                // A sorted run keeps each fragment's addresses contiguous, so
                // the segment for `fragment` is a prefix of `rest`.
                let end = rest
                    .iter()
                    .position(|addr| (addr >> 32) as u32 != fragment)
                    .unwrap_or(rest.len());
                let (segment, tail) = rest.split_at(end);
                let (offsets, sorted) = buckets
                    .entry(fragment)
                    .or_insert_with(|| (Vec::new(), true));
                if *sorted && offsets.last().is_some_and(|&last| last > first as u32) {
                    *sorted = false;
                }
                offsets.extend(segment.iter().map(|addr| *addr as u32));
                rest = tail;
            }
        }

        let inner = buckets
            .into_iter()
            .map(|(fragment, (offsets, sorted))| {
                let bitmap = if offsets.len() <= SMALL_BUCKET_ROWS {
                    bitmap_from_array_offsets(offsets, sorted)
                } else {
                    bitmap_from_offsets(offsets, sorted)
                };
                (fragment, RowAddrSelection::Partial(bitmap))
            })
            .collect();
        Self::from_inner(inner)
    }

    /// Add a bitmap for a single fragment
    pub fn insert_bitmap(&mut self, fragment: u32, bitmap: RoaringBitmap) {
        self.inner_mut()
            .insert(fragment, RowAddrSelection::Partial(bitmap));
    }

    /// Add a whole fragment to the set
    pub fn insert_fragment(&mut self, fragment_id: u32) {
        self.inner_mut().insert(fragment_id, RowAddrSelection::Full);
    }

    pub fn get_fragment_bitmap(&self, fragment_id: u32) -> Option<&RoaringBitmap> {
        match self.as_map().get(&fragment_id) {
            None => None,
            Some(RowAddrSelection::Full) => None,
            Some(RowAddrSelection::Partial(set)) => Some(set),
        }
    }

    /// Get the selection for a fragment
    pub fn get(&self, fragment_id: &u32) -> Option<&RowAddrSelection> {
        self.as_map().get(fragment_id)
    }

    /// Iterate over (fragment_id, selection) pairs
    pub fn iter(&self) -> impl Iterator<Item = (&u32, &RowAddrSelection)> {
        self.as_map().iter()
    }

    pub fn retain_fragments(&mut self, frag_ids: impl IntoIterator<Item = u32>) {
        if self.is_empty() {
            return;
        }
        let frag_id_set = frag_ids.into_iter().collect::<HashSet<_>>();
        match &mut self.inner {
            TreeMapStorage::Owned(inner) => {
                inner.retain(|frag_id, _| frag_id_set.contains(frag_id));
            }
            TreeMapStorage::Shared(arc) => {
                if !arc.keys().all(|frag_id| frag_id_set.contains(frag_id)) {
                    let filtered: BTreeMap<u32, RowAddrSelection> = arc
                        .iter()
                        .filter(|(frag_id, _)| frag_id_set.contains(frag_id))
                        .map(|(&frag_id, selection)| (frag_id, selection.clone()))
                        .collect();
                    self.inner = TreeMapStorage::Owned(filtered);
                }
            }
        }
    }

    /// Optimize partial fragment selections for compact serialization.
    ///
    /// ```
    /// use lance_select::RowAddrTreeMap;
    ///
    /// let mut rows = RowAddrTreeMap::from_iter(0..1_000_000);
    /// let unoptimized_size = rows.serialized_size();
    /// rows.optimize();
    /// assert!(rows.serialized_size() < unoptimized_size);
    /// ```
    pub fn optimize(&mut self) {
        if self.is_empty() {
            return;
        }
        for selection in self.inner_mut().values_mut() {
            if let RowAddrSelection::Partial(bitmap) = selection {
                bitmap.optimize();
            }
        }
    }

    /// Prefer array or bitmap containers for repeated point lookups, limiting
    /// the run-container expansion to four times their current allocation.
    ///
    /// ```
    /// use lance_select::RowAddrTreeMap;
    ///
    /// let mut rows = RowAddrTreeMap::from_iter((0..32768).filter(|row| row % 64 < 32));
    /// rows.optimize();
    /// let expected = rows.clone();
    /// rows.optimize_for_lookup();
    /// assert_eq!(rows, expected);
    /// ```
    pub fn optimize_for_lookup(&mut self) {
        if self.is_empty() {
            return;
        }
        for selection in self.inner_mut().values_mut() {
            if let RowAddrSelection::Partial(bitmap) = selection {
                if bitmap.is_full() {
                    continue;
                }
                let stats = bitmap.statistics();
                let expanded_bytes = (u64::from(stats.n_run_containers) * 8192)
                    .min(u64::from(stats.n_values_run_containers) * 2);
                if expanded_bytes <= stats.n_bytes_run_containers * 4 {
                    bitmap.remove_run_compression();
                }
            }
        }
    }

    /// Compute the serialized size of the set.
    pub fn serialized_size(&self) -> usize {
        // Starts at 4 because of the u32 num_entries
        let mut size = 4;
        for set in self.as_map().values() {
            // Each entry is 8 bytes for the fragment id and the bitmap size
            size += 8;
            if let RowAddrSelection::Partial(set) = set {
                size += set.serialized_size();
            }
        }
        size
    }

    /// Serialize the set into the given buffer
    ///
    /// The serialization format is stable and used for index serialization
    ///
    /// The serialization format is:
    /// * u32: num_entries
    ///
    /// for each entry:
    ///   * u32: fragment_id
    ///   * u32: bitmap size
    ///   * \[u8\]: bitmap
    ///
    /// If bitmap size is zero then the entire fragment is selected.
    pub fn serialize_into<W: Write>(&self, mut writer: W) -> Result<()> {
        let inner = self.as_map();
        writer.write_u32::<byteorder::LittleEndian>(inner.len() as u32)?;
        for (fragment, set) in inner {
            writer.write_u32::<byteorder::LittleEndian>(*fragment)?;
            if let RowAddrSelection::Partial(set) = set {
                writer.write_u32::<byteorder::LittleEndian>(set.serialized_size() as u32)?;
                set.serialize_into(&mut writer)?;
            } else {
                writer.write_u32::<byteorder::LittleEndian>(0)?;
            }
        }
        Ok(())
    }

    /// Deserialize the set from the given buffer
    pub fn deserialize_from<R: Read>(mut reader: R) -> Result<Self> {
        let num_entries = reader.read_u32::<byteorder::LittleEndian>()?;
        let mut inner = BTreeMap::new();
        for _ in 0..num_entries {
            let fragment = reader.read_u32::<byteorder::LittleEndian>()?;
            let bitmap_size = reader.read_u32::<byteorder::LittleEndian>()?;
            if bitmap_size == 0 {
                inner.insert(fragment, RowAddrSelection::Full);
            } else {
                // Grow with the bytes that actually arrive instead of trusting the
                // declared size. This is reachable from a public byte boundary, so
                // a 12-byte payload could otherwise declare 4 GiB and abort the
                // process on the allocation before any read fails.
                let mut buffer = Vec::new();
                let read = reader
                    .by_ref()
                    .take(u64::from(bitmap_size))
                    .read_to_end(&mut buffer)?;
                if read != bitmap_size as usize {
                    return Err(Error::invalid_input(format!(
                        "row addr treemap declares a {bitmap_size} byte bitmap for \
                         fragment {fragment} but only {read} bytes remain"
                    )));
                }
                let set = RoaringBitmap::deserialize_from(&buffer[..])?;
                inner.insert(fragment, RowAddrSelection::Partial(set));
            }
        }
        Ok(Self::from_inner(inner))
    }

    /// Apply a mask to the row addrs
    ///
    /// For AllowList: only keep rows that are in the selection and not null
    /// For BlockList: remove rows that are blocked (not null) and remove nulls
    pub fn mask(&mut self, mask: &RowAddrMask) {
        match mask {
            RowAddrMask::AllowList(allow_list) => {
                *self &= allow_list;
            }
            RowAddrMask::BlockList(block_list) => {
                *self -= block_list;
            }
        }
    }

    /// Convert the set into an iterator of row addrs
    ///
    /// # Panics
    ///
    /// Panics if any selection is `Full` because the fragment size is unknown.
    pub fn into_addr_iter(self) -> impl Iterator<Item = u64> {
        let inner = match self.inner {
            TreeMapStorage::Owned(map) => map,
            TreeMapStorage::Shared(arc) => Arc::unwrap_or_clone(arc),
        };
        inner
            .into_iter()
            .flat_map(|(fragment, selection)| match selection {
                RowAddrSelection::Full => panic!("Size of full fragment is unknown"),
                RowAddrSelection::Partial(bitmap) => bitmap.into_iter().map(move |val| {
                    let fragment = fragment as u64;
                    let row_offset = val as u64;
                    (fragment << 32) | row_offset
                }),
            })
    }

    /// Iterate the selected row addresses as `(fragment_id, run)` pairs.
    ///
    /// Range-shaped counterpart to [`Self::into_addr_iter`]. A contiguous
    /// run of N selected rows yields one item, not N. Uses roaring's
    /// `Iter::next_range`, which walks each underlying container's runs
    /// rather than its individual bits, so dense ranges cost
    /// O(num_containers) (roughly num_rows / 65536) instead of O(num_rows).
    ///
    /// # Panics
    ///
    /// Panics if any selection is `Full` because the fragment size is unknown.
    pub fn iter_runs(&self) -> impl Iterator<Item = (u32, RangeInclusive<u32>)> + '_ {
        self.iter()
            .flat_map(|(&fragment, selection)| match selection {
                RowAddrSelection::Full => panic!("Size of full fragment is unknown"),
                RowAddrSelection::Partial(bitmap) => {
                    let mut iter = bitmap.iter();
                    std::iter::from_fn(move || iter.next_range().map(|r| (fragment, r)))
                }
            })
    }
}

impl CacheCodecImpl for RowAddrTreeMap {
    const TYPE_ID: &'static str = "lance.RowAddrTreeMap";
    const CURRENT_VERSION: u32 = 1;

    fn serialize(&self, w: &mut CacheEntryWriter<'_>) -> Result<()> {
        // A roaring bitmap has its own stable, portable serialization; it is
        // the whole body, so write it raw rather than length-prefixed.
        self.serialize_into(w.raw_writer())
    }

    fn deserialize(r: &mut CacheEntryReader<'_>) -> Result<Self> {
        Ok(Self::deserialize_from(r.body().as_ref())?.into_shared())
    }
}

impl std::ops::BitOr<Self> for RowAddrTreeMap {
    type Output = Self;

    fn bitor(mut self, rhs: Self) -> Self::Output {
        self |= rhs;
        self
    }
}

impl std::ops::BitOr<&Self> for RowAddrTreeMap {
    type Output = Self;

    fn bitor(mut self, rhs: &Self) -> Self::Output {
        self |= rhs;
        self
    }
}

impl std::ops::BitOrAssign<Self> for RowAddrTreeMap {
    fn bitor_assign(&mut self, mut rhs: Self) {
        if rhs.is_empty() {
            return;
        }
        if self.is_empty() {
            *self = rhs;
            return;
        }
        if self.ptr_eq(&rhs) {
            return;
        }
        // If `self` is shared and `rhs` is owned, swap so we mutate `rhs` in place
        // instead of cloning `self`.
        if self.is_shared() && !rhs.is_shared() {
            std::mem::swap(self, &mut rhs);
        }
        let lhs = self.inner_mut();
        match rhs.inner {
            TreeMapStorage::Owned(rhs_map) => {
                for (fragment, rhs_set) in rhs_map {
                    match (lhs.get_mut(&fragment), rhs_set) {
                        (None, rhs_set) => {
                            lhs.insert(fragment, rhs_set);
                        }
                        (Some(RowAddrSelection::Full), _) => {}
                        (Some(lhs_set), RowAddrSelection::Full) => {
                            *lhs_set = RowAddrSelection::Full
                        }
                        (
                            Some(RowAddrSelection::Partial(lhs_bitmap)),
                            RowAddrSelection::Partial(rhs_bitmap),
                        ) => {
                            // Keep Roaring's borrowed merge path for occupied fragments.
                            *lhs_bitmap |= &rhs_bitmap;
                        }
                    }
                }
            }
            TreeMapStorage::Shared(rhs_arc) => {
                for (fragment, rhs_set) in rhs_arc.iter() {
                    match lhs.get_mut(fragment) {
                        None => {
                            lhs.insert(*fragment, rhs_set.clone());
                        }
                        Some(RowAddrSelection::Full) => {}
                        Some(lhs_set) => match rhs_set {
                            RowAddrSelection::Full => *lhs_set = RowAddrSelection::Full,
                            RowAddrSelection::Partial(rhs_bitmap) => {
                                if let RowAddrSelection::Partial(lhs_bitmap) = lhs_set {
                                    *lhs_bitmap |= rhs_bitmap;
                                }
                            }
                        },
                    }
                }
            }
        }
    }
}

impl std::ops::BitOrAssign<&Self> for RowAddrTreeMap {
    fn bitor_assign(&mut self, rhs: &Self) {
        if rhs.is_empty() {
            return;
        }
        if self.is_empty() {
            *self = rhs.clone();
            return;
        }
        if self.ptr_eq(rhs) {
            return;
        }
        let lhs = self.inner_mut();
        for (fragment, rhs_set) in rhs.as_map() {
            let lhs_set = lhs.get_mut(fragment);
            if let Some(lhs_set) = lhs_set {
                match lhs_set {
                    RowAddrSelection::Full => {
                        // If the fragment is already selected then there is nothing to do
                    }
                    RowAddrSelection::Partial(lhs_bitmap) => match rhs_set {
                        RowAddrSelection::Full => {
                            *lhs_set = RowAddrSelection::Full;
                        }
                        RowAddrSelection::Partial(rhs_set) => {
                            *lhs_bitmap |= rhs_set;
                        }
                    },
                }
            } else {
                lhs.insert(*fragment, rhs_set.clone());
            }
        }
    }
}

impl std::ops::BitAnd<Self> for RowAddrTreeMap {
    type Output = Self;

    fn bitand(mut self, rhs: Self) -> Self::Output {
        self &= rhs;
        self
    }
}

impl std::ops::BitAnd<&Self> for RowAddrTreeMap {
    type Output = Self;

    fn bitand(mut self, rhs: &Self) -> Self::Output {
        self &= rhs;
        self
    }
}

impl std::ops::BitAndAssign<Self> for RowAddrTreeMap {
    fn bitand_assign(&mut self, mut rhs: Self) {
        if self.is_empty() {
            return;
        }
        if rhs.is_empty() {
            *self = Self::new();
            return;
        }
        // If `self` is shared (or much larger than `rhs`) while `rhs` is owned,
        // swap so we narrow `rhs` in place without copying `self`.
        if !rhs.is_shared() && (self.is_shared() || rhs.as_map().len() < self.as_map().len() / 2) {
            std::mem::swap(self, &mut rhs);
        }
        *self &= &rhs;
    }
}

impl std::ops::BitAndAssign<&Self> for RowAddrTreeMap {
    fn bitand_assign(&mut self, rhs: &Self) {
        if self.is_empty() {
            return;
        }
        let rhs_map = rhs.as_map();
        if rhs_map.is_empty() {
            *self = Self::new();
            return;
        }
        if self.ptr_eq(rhs) && Self::has_no_empty_partial(rhs_map) {
            return;
        }
        if let TreeMapStorage::Owned(lhs) = &mut self.inner
            && lhs.len() <= rhs_map.len().saturating_mul(2)
        {
            lhs.retain(|fragment, lhs_sel| {
                let kept = rhs_map.get(fragment).and_then(|rhs_sel| {
                    RowAddrSelection::intersection(Cow::Owned(lhs_sel.take()), rhs_sel)
                });
                kept.is_some_and(|kept| {
                    *lhs_sel = kept;
                    true
                })
            });
        } else {
            *self = self.intersection(rhs);
        }
    }
}

impl std::ops::Sub<Self> for RowAddrTreeMap {
    type Output = Self;

    fn sub(mut self, rhs: Self) -> Self {
        self -= &rhs;
        self
    }
}

impl std::ops::Sub<&Self> for RowAddrTreeMap {
    type Output = Self;

    fn sub(mut self, rhs: &Self) -> Self {
        self -= rhs;
        self
    }
}

impl std::ops::SubAssign<&Self> for RowAddrTreeMap {
    fn sub_assign(&mut self, rhs: &Self) {
        if self.is_empty() || rhs.is_empty() {
            return;
        }
        if self.ptr_eq(rhs) {
            *self = Self::new();
            return;
        }
        if let TreeMapStorage::Owned(lhs) = &mut self.inner {
            for (fragment, rhs_sel) in rhs.as_map() {
                let Some(lhs_sel) = lhs.get_mut(fragment) else {
                    continue;
                };
                match RowAddrSelection::difference(Cow::Owned(lhs_sel.take()), rhs_sel) {
                    Some(kept) => *lhs_sel = kept,
                    None => {
                        lhs.remove(fragment);
                    }
                }
            }
        } else {
            *self = self.difference(rhs);
        }
    }
}

impl FromIterator<u64> for RowAddrTreeMap {
    fn from_iter<T: IntoIterator<Item = u64>>(iter: T) -> Self {
        let mut inner = BTreeMap::new();
        for row_addr in iter {
            let upper = (row_addr >> 32) as u32;
            let lower = row_addr as u32;
            match inner.get_mut(&upper) {
                None => {
                    let mut set = RoaringBitmap::new();
                    set.insert(lower);
                    inner.insert(upper, RowAddrSelection::Partial(set));
                }
                Some(RowAddrSelection::Full) => {
                    // If the fragment is already selected then there is nothing to do
                }
                Some(RowAddrSelection::Partial(set)) => {
                    set.insert(lower);
                }
            }
        }
        Self::from_inner(inner)
    }
}

impl<'a> FromIterator<&'a u64> for RowAddrTreeMap {
    fn from_iter<T: IntoIterator<Item = &'a u64>>(iter: T) -> Self {
        Self::from_iter(iter.into_iter().copied())
    }
}

impl From<Range<u64>> for RowAddrTreeMap {
    fn from(range: Range<u64>) -> Self {
        let mut map = Self::default();
        map.insert_range(range);
        map
    }
}

impl From<RangeInclusive<u64>> for RowAddrTreeMap {
    fn from(range: RangeInclusive<u64>) -> Self {
        let mut map = Self::default();
        map.insert_range(range);
        map
    }
}

impl From<RoaringTreemap> for RowAddrTreeMap {
    fn from(roaring: RoaringTreemap) -> Self {
        let mut inner = BTreeMap::new();
        for (fragment, set) in roaring.bitmaps() {
            inner.insert(fragment, RowAddrSelection::Partial(set.clone()));
        }
        Self::from_inner(inner)
    }
}

impl Extend<u64> for RowAddrTreeMap {
    fn extend<T: IntoIterator<Item = u64>>(&mut self, iter: T) {
        let mut iter = iter.into_iter().peekable();
        if iter.peek().is_none() {
            return;
        }
        let inner = self.inner_mut();
        for row_addr in iter {
            let upper = (row_addr >> 32) as u32;
            let lower = row_addr as u32;
            match inner.get_mut(&upper) {
                None => {
                    let mut set = RoaringBitmap::new();
                    set.insert(lower);
                    inner.insert(upper, RowAddrSelection::Partial(set));
                }
                Some(RowAddrSelection::Full) => {
                    // If the fragment is already selected then there is nothing to do
                }
                Some(RowAddrSelection::Partial(set)) => {
                    set.insert(lower);
                }
            }
        }
    }
}

impl<'a> Extend<&'a u64> for RowAddrTreeMap {
    fn extend<T: IntoIterator<Item = &'a u64>>(&mut self, iter: T) {
        self.extend(iter.into_iter().copied())
    }
}

// Extending with RowAddrTreeMap is basically a cumulative set union
impl Extend<Self> for RowAddrTreeMap {
    fn extend<T: IntoIterator<Item = Self>>(&mut self, iter: T) {
        for mut other in iter {
            if other.is_empty() {
                continue;
            }
            if self.is_empty() {
                *self = other;
                continue;
            }
            if self.ptr_eq(&other) {
                continue;
            }
            if self.is_shared() && !other.is_shared() {
                std::mem::swap(self, &mut other);
            }
            let lhs = self.inner_mut();
            match other.inner {
                TreeMapStorage::Owned(rhs_map) => {
                    for (fragment, set) in rhs_map {
                        match lhs.get_mut(&fragment) {
                            None => {
                                lhs.insert(fragment, set);
                            }
                            Some(RowAddrSelection::Full) => {
                                // If the fragment is already selected then there is nothing to do
                            }
                            Some(RowAddrSelection::Partial(lhs_set)) => match set {
                                RowAddrSelection::Full => {
                                    lhs.insert(fragment, RowAddrSelection::Full);
                                }
                                RowAddrSelection::Partial(rhs_set) => {
                                    *lhs_set |= rhs_set;
                                }
                            },
                        }
                    }
                }
                TreeMapStorage::Shared(rhs_arc) => {
                    for (fragment, set) in rhs_arc.iter() {
                        match lhs.get_mut(fragment) {
                            None => {
                                lhs.insert(*fragment, set.clone());
                            }
                            Some(RowAddrSelection::Full) => {}
                            Some(RowAddrSelection::Partial(lhs_set)) => match set {
                                RowAddrSelection::Full => {
                                    lhs.insert(*fragment, RowAddrSelection::Full);
                                }
                                RowAddrSelection::Partial(rhs_set) => {
                                    *lhs_set |= rhs_set;
                                }
                            },
                        }
                    }
                }
            }
        }
    }
}

/// Bytes occupied by one 65,536-offset Roaring bitset container.
const CONTAINER_BYTES: usize = 1 << 13;
/// Roaring's canonical array representation includes exactly 4,096 offsets.
const ARRAY_LIMIT: u32 = 4096;
/// Preserve the draft's small-bucket path without bitset setup or a maximum scan.
const SMALL_BUCKET_ROWS: usize = 256;

fn use_sorted_offsets(max: u32, count: usize) -> bool {
    // from_lsb0_bytes validates byte_length * 8 in u32, including word padding.
    // Its last u64 word therefore cannot represent offsets near u32::MAX.
    max > u32::MAX - 64 || usize::try_from(max / 64).map_or(true, |words| words >= count)
}

#[inline(never)]
fn bitmap_from_offsets(offsets: Vec<u32>, is_sorted: bool) -> RoaringBitmap {
    let Some(&last) = offsets.last() else {
        return RoaringBitmap::new();
    };
    let max = if is_sorted || use_sorted_offsets(last, offsets.len()) {
        last
    } else {
        offsets.iter().copied().fold(last, u32::max)
    };
    if use_sorted_offsets(max, offsets.len()) {
        return bitmap_from_array_offsets(offsets, is_sorted);
    }
    // Sorting remains the correctness-preserving path when a dense temporary
    // cannot be represented on the current platform.
    if let Some(bitmap) = bitmap_from_dense_offsets(&offsets, max) {
        bitmap
    } else {
        bitmap_from_array_offsets(offsets, is_sorted)
    }
}

#[inline(always)]
fn bitmap_from_array_offsets(mut offsets: Vec<u32>, is_sorted: bool) -> RoaringBitmap {
    if !is_sorted {
        offsets.sort_unstable();
    }
    offsets.dedup();
    match RoaringBitmap::from_sorted_iter(offsets.iter().copied()) {
        Ok(bitmap) => bitmap,
        Err(error) => {
            // This can only occur if a caller violates from_sorted_runs' sorted
            // input contract. Preserve set semantics without a library panic.
            warn!(
                ?error,
                "Sorted row-offset construction failed; collecting offsets as a set"
            );
            offsets.into_iter().collect()
        }
    }
}

fn bitmap_from_dense_offsets(offsets: &[u32], max: u32) -> Option<RoaringBitmap> {
    let word_count = usize::try_from(u64::from(max) / 64 + 1).ok()?;
    let byte_count = word_count.checked_mul(8)?;
    u32::try_from(byte_count).ok()?.checked_mul(8)?;
    let mut words = vec![0_u64; word_count];
    let mut index = usize::try_from(*offsets.first()? / 64).ok()?;
    let mut word = 0_u64;
    for &offset in offsets {
        let next = usize::try_from(offset / 64).ok()?;
        if next != index {
            *words.get_mut(index)? |= word;
            (index, word) = (next, 0);
        }
        word |= 1_u64 << (offset % 64);
    }
    *words.get_mut(index)? |= word;
    let mut bits = Vec::with_capacity(byte_count);
    for word in words {
        bits.extend_from_slice(&word.to_le_bytes());
    }
    // Roaring's byte constructor leaves exactly-4096 containers as bitsets;
    // equality/serialization use arrays at this boundary. Rebuild those few
    // containers as ordered offsets, retaining canonical serialized bytes.
    let mut exact = RoaringBitmap::new();
    for (key, chunk) in bits.chunks_mut(CONTAINER_BYTES).enumerate() {
        if chunk.iter().map(|byte| byte.count_ones()).sum::<u32>() == ARRAY_LIMIT {
            let base = u32::try_from(key.checked_mul(CONTAINER_BYTES)?.checked_mul(8)?).ok()?;
            let mut array = Vec::with_capacity(usize::try_from(ARRAY_LIMIT).ok()?);
            for (index, &byte) in chunk.iter().enumerate() {
                let offset = u32::try_from(index).ok()?.checked_mul(8)?;
                for bit in 0..8 {
                    if byte & (1_u8 << bit) != 0 {
                        array.push(base.checked_add(offset)?.checked_add(bit)?);
                    }
                }
            }
            if let Err(error) = exact.append(array) {
                warn!(
                    ?error,
                    "Ordered Roaring container append failed; using sorted-offset path"
                );
                return None;
            }
            chunk.fill(0);
        }
    }
    let mut bitmap = RoaringBitmap::from_lsb0_bytes(0, &bits);
    bitmap |= exact;
    Some(bitmap)
}

pub fn bitmap_to_ranges(bitmap: &RoaringBitmap) -> Vec<Range<u64>> {
    let mut ranges = Vec::new();
    let mut iter = bitmap.iter();
    while let Some(r) = iter.next_range() {
        ranges.push(*r.start() as u64..(*r.end() as u64 + 1));
    }
    ranges
}

pub fn ranges_to_bitmap(ranges: &[Range<u64>], sorted: bool) -> RoaringBitmap {
    if ranges.is_empty() {
        return RoaringBitmap::new();
    }
    if sorted {
        let sample_size = ranges.len().min(10);
        let avg_len: u64 = ranges
            .iter()
            .take(sample_size)
            .map(|r| r.end - r.start)
            .sum::<u64>()
            / sample_size as u64;
        // from_sorted_iter appends each value in O(1) but must visit every u32.
        // insert_range bulk-fills containers but does a binary search per call.
        // Crossover is ~6: below that, iterating all values is cheaper.
        if avg_len <= 6 {
            return RoaringBitmap::from_sorted_iter(
                ranges.iter().flat_map(|r| r.start as u32..r.end as u32),
            )
            .unwrap();
        }
    }
    let mut bm = RoaringBitmap::new();
    for r in ranges {
        bm.insert_range(r.start as u32..r.end as u32);
    }
    bm
}

/// A set of stable row ids backed by a 64-bit Roaring bitmap.
///
/// This is a thin wrapper around [`RoaringTreemap`]. It represents a
/// collection of unique row ids and provides the common row-set
/// operations defined by [`RowSetOps`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RowIdSet {
    inner: RoaringTreemap,
}

impl RowIdSet {
    /// Creates an empty set of row ids.
    pub fn new() -> Self {
        Self::default()
    }
    /// Returns an iterator over the contained row ids in ascending order.
    pub fn iter(&self) -> impl Iterator<Item = u64> + '_ {
        self.inner.iter()
    }
    /// Returns the union of `self` and `other`.
    pub fn union(mut self, other: &Self) -> Self {
        self.inner |= &other.inner;
        self
    }
    /// Returns the set difference `self \\ other`.
    pub fn difference(mut self, other: &Self) -> Self {
        self.inner -= &other.inner;
        self
    }
}

impl RowSetOps for RowIdSet {
    type Row = u64;
    fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }
    fn len(&self) -> Option<u64> {
        Some(self.inner.len())
    }
    fn remove(&mut self, row: Self::Row) -> bool {
        self.inner.remove(row)
    }
    fn contains(&self, row: Self::Row) -> bool {
        self.inner.contains(row)
    }
    fn union_all(other: &[&Self]) -> Self {
        let mut result = other
            .first()
            .map_or(Self::default(), |&first| first.clone());
        for set in other {
            result.inner |= &set.inner;
        }
        result
    }
    #[track_caller]
    fn from_sorted_iter<I>(iter: I) -> Result<Self>
    where
        I: IntoIterator<Item = Self::Row>,
    {
        let mut inner = RoaringTreemap::new();
        let mut last: Option<u64> = None;
        for value in iter {
            if let Some(prev) = last
                && value < prev
            {
                return Err(Error::internal(
                    "RowIdSet::from_sorted_iter called with non-sorted input",
                ));
            }
            inner.insert(value);
            last = Some(value);
        }
        Ok(Self { inner })
    }
}

/// A mask over stable row ids based on an allow-list or block-list.
///
/// The semantics mirror [`RowAddrMask`], but operate on stable
/// row ids instead of physical row addresses.
#[derive(Clone, Debug, PartialEq)]
pub enum RowIdMask {
    /// Only the ids in the set are selected.
    AllowList(RowIdSet),
    /// All ids are selected except those in the set.
    BlockList(RowIdSet),
}

impl Default for RowIdMask {
    fn default() -> Self {
        // Empty block list means all rows are allowed
        Self::BlockList(RowIdSet::default())
    }
}
impl RowIdMask {
    /// Create a mask allowing all rows, this is an alias for [`Default`].
    pub fn all_rows() -> Self {
        Self::default()
    }
    /// Create a mask that doesn't allow any row id.
    pub fn allow_nothing() -> Self {
        Self::AllowList(RowIdSet::default())
    }
    /// Create a mask from an allow list.
    pub fn from_allowed(allow_list: RowIdSet) -> Self {
        Self::AllowList(allow_list)
    }
    /// Create a mask from a block list.
    pub fn from_block(block_list: RowIdSet) -> Self {
        Self::BlockList(block_list)
    }
    /// True if the row id is selected by the mask, false otherwise.
    pub fn selected(&self, row_id: u64) -> bool {
        match self {
            Self::AllowList(allow_list) => allow_list.contains(row_id),
            Self::BlockList(block_list) => !block_list.contains(row_id),
        }
    }
    /// Return the indices of the input row ids that are selected by the mask.
    pub fn selected_indices<'a>(&self, row_ids: impl Iterator<Item = &'a u64> + 'a) -> Vec<u64> {
        row_ids
            .enumerate()
            .filter_map(|(idx, row_id)| {
                if self.selected(*row_id) {
                    Some(idx as u64)
                } else {
                    None
                }
            })
            .collect()
    }
    /// Also block the given ids.
    ///
    /// * `AllowList(a)` -> `AllowList(a \\ block_list)`
    /// * `BlockList(b)` -> `BlockList(b union block_list)`
    pub fn also_block(self, block_list: RowIdSet) -> Self {
        match self {
            Self::AllowList(allow_list) => Self::AllowList(allow_list.difference(&block_list)),
            Self::BlockList(existing) => Self::BlockList(existing.union(&block_list)),
        }
    }
    /// Also allow the given ids.
    ///
    /// * `AllowList(a)` -> `AllowList(a union allow_list)`
    /// * `BlockList(b)` -> `BlockList(b \\ allow_list)`
    pub fn also_allow(self, allow_list: RowIdSet) -> Self {
        match self {
            Self::AllowList(existing) => Self::AllowList(existing.union(&allow_list)),
            Self::BlockList(block_list) => Self::BlockList(block_list.difference(&allow_list)),
        }
    }
    /// Return the maximum number of row ids that could be selected by this mask.
    ///
    /// Will be `None` if this is a `BlockList` (unbounded).
    pub fn max_len(&self) -> Option<u64> {
        match self {
            Self::AllowList(selection) => selection.len(),
            Self::BlockList(_) => None,
        }
    }
    /// Iterate over the row ids that are selected by the mask.
    ///
    /// This is only possible if this is an `AllowList`. For a `BlockList`
    /// the domain of possible row ids is unbounded.
    pub fn iter_ids(&self) -> Option<Box<dyn Iterator<Item = u64> + '_>> {
        match self {
            Self::AllowList(allow_list) => Some(Box::new(allow_list.iter())),
            Self::BlockList(_) => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::ops::Bound::{self, Excluded, Included, Unbounded};

    use super::*;
    use proptest::{prop_assert, prop_assert_eq};
    use rstest::rstest;

    fn rows(ids: &[u64]) -> RowAddrTreeMap {
        RowAddrTreeMap::from_iter(ids)
    }

    fn assert_mask_selects(mask: &RowAddrMask, selected: &[u64], not_selected: &[u64]) {
        for &id in selected {
            assert!(mask.selected(id), "Expected row {} to be selected", id);
        }
        for &id in not_selected {
            assert!(!mask.selected(id), "Expected row {} to NOT be selected", id);
        }
    }

    fn selected_in_range(mask: &RowAddrMask, range: std::ops::Range<u64>) -> Vec<u64> {
        range.filter(|val| mask.selected(*val)).collect()
    }

    /// `intersect_ref` builds the same mask as the consuming `intersect`, for
    /// every pairing of whole, partial, empty and absent fragments.
    #[test]
    fn test_intersect_ref_matches_intersect() {
        let whole = || RowAddrSelection::Full;
        let partial =
            |offsets: &[u32]| RowAddrSelection::Partial(offsets.iter().copied().collect());
        let tree = |fragments: Vec<(u32, RowAddrSelection)>| {
            RowAddrTreeMap::from_inner(fragments.into_iter().collect())
        };
        // What the comment after each fragment names is its pairing with the
        // same fragment of `lhs`, as `intersection` and then `difference` see it.
        let lhs = tree(vec![
            (0, whole()),
            (1, partial(&[5, 6])),
            (2, partial(&[0])),
            (3, whole()),
            (4, whole()),
            (5, partial(&[1])),
            (7, whole()),
            (9, partial(&[3])),
        ]);
        let rhs = tree(vec![
            (0, whole()),          // whole and whole; whole minus whole
            (1, whole()),          // partial and whole; partial minus whole
            (2, partial(&[1])),    // partial and partial, no rows left; rows left
            (3, partial(&[7])),    // whole and partial; whole minus partial
            (5, partial(&[1, 2])), // partial and partial, rows left; no rows left
            (7, partial(&[])),     // whole and an empty partial
            (8, whole()),          // absent from `lhs`
                                   // 4 and 9: whole and partial absent from `rhs`
        ]);
        let block_rows = tree(vec![(1, partial(&[6])), (6, whole())]);

        let allow = RowAddrMask::from_allowed(lhs);
        let other_allow = RowAddrMask::from_allowed(rhs.clone());
        let block = RowAddrMask::from_block(rhs);
        let other_block = RowAddrMask::from_block(block_rows);
        for (a, b) in [
            (&allow, &other_allow),
            (&other_allow, &allow),
            (&allow, &block),
            (&block, &allow),
            (&block, &other_block),
        ] {
            assert_eq!(a.intersect_ref(b), a.clone().intersect(b.clone()));
            assert_eq!(a.intersect_ref(b), a.clone().intersect_with(b));
        }

        // The expected masks spelled out, so that the two implementations
        // cannot agree on a wrong answer.
        assert_eq!(
            allow.intersect_ref(&other_allow),
            RowAddrMask::from_allowed(tree(vec![
                (0, whole()),
                (1, partial(&[5, 6])),
                (3, partial(&[7])),
                (5, partial(&[1])),
            ]))
        );
        let mut all_but_seven = RoaringBitmap::full();
        all_but_seven.remove(7);
        assert_eq!(
            allow.intersect_ref(&block),
            RowAddrMask::from_allowed(tree(vec![
                (2, partial(&[0])),
                (3, RowAddrSelection::Partial(all_but_seven)),
                (4, whole()),
                (7, whole()),
                (9, partial(&[3])),
            ]))
        );
    }

    /// `selected_indices` intersects ascending runs of at least 64 rows in
    /// bulk and probes shorter, unsorted or duplicated runs row by row; every
    /// path must agree with `selected`, for allow and block lists alike.
    #[test]
    fn test_selected_indices_bulk_matches_per_row() {
        let mut tree = RowAddrTreeMap::new();
        tree.insert_fragment(2);
        for row in (0..20_000u64).step_by(2) {
            tree.insert(1 << 32 | row);
        }
        let frag1 = |row: u64| 1_u64 << 32 | row;
        let mut ids: Vec<u64> = (0..5_000).map(|r| frag1(r * 3)).collect();
        ids.extend((0..5).map(|r| 2_u64 << 32 | r));
        ids.extend((0..10).map(|r| frag1(100 + r)));
        ids.extend((0..5).map(|r| 3_u64 << 32 | r));
        ids.extend((0..200).rev().map(frag1));
        ids.extend((0..100).map(|r| frag1(r / 2)));
        for mask in [
            RowAddrMask::from_allowed(tree.clone()),
            RowAddrMask::from_block(tree.clone()),
        ] {
            let expected: Vec<u64> = ids
                .iter()
                .enumerate()
                .filter(|(_, id)| mask.selected(**id))
                .map(|(idx, _)| idx as u64)
                .collect();
            assert!(expected.len() > 1_000 && expected.len() < ids.len());
            assert_eq!(mask.selected_indices(ids.iter()), expected);
            let mut reused = vec![u32::MAX; 3];
            mask.selected_offsets_into(ids.iter(), &mut reused);
            assert_eq!(
                reused.iter().map(|&i| u64::from(i)).collect::<Vec<_>>(),
                expected
            );
        }
        assert!(
            RowAddrMask::from_allowed(tree)
                .selected_indices([].iter())
                .is_empty()
        );
    }

    #[test]
    fn test_for_each_selected_differential() {
        let addr = |frag: u32, off: u32| (u64::from(frag) << 32) | u64::from(off);

        let mut allow_tree = RowAddrTreeMap::new();
        allow_tree.insert_fragment(2); // Full
        // Fragment 1: sparse (triggers range-scan fast path on ascending runs >= 64)
        for row in (0..5_000u32).step_by(100) {
            allow_tree.insert(addr(1, row));
        }
        allow_tree.insert(addr(1, u32::MAX));
        // Fragment 3: dense (triggers per-row contains fallback)
        for row in 0..2_000u32 {
            if row % 5 != 0 {
                allow_tree.insert(addr(3, row));
            }
        }
        allow_tree.insert(addr(3, u32::MAX - 1));

        let mut block_tree = RowAddrTreeMap::new();
        block_tree.insert_fragment(4); // Full
        for row in (0..2_000u32).step_by(3) {
            block_tree.insert(addr(3, row));
        }
        block_tree.insert(addr(1, u32::MAX));

        let combined = RowAddrMask::from_allowed(allow_tree.clone()).also_block(block_tree.clone());
        let masks = [
            RowAddrMask::from_allowed(allow_tree),
            RowAddrMask::from_block(block_tree),
            combined,
        ];

        // Diverse input shapes: empty, 1-elem, u32::MAX boundary, contiguous runs,
        // strided ascending, duplicates inside ascending runs, unsorted/descending,
        // and multi-fragment switching across None/Full/Partial (including revisiting).
        let empty: Vec<u64> = vec![];
        let single_max = vec![addr(1, u32::MAX)];
        let single_none = vec![addr(9, 42)];
        let contig_sparse: Vec<u64> = (0..512u32).map(|r| addr(1, r)).collect();
        let contig_with_max: Vec<u64> = (0..70u32)
            .map(|r| addr(1, r))
            .chain(std::iter::once(addr(1, u32::MAX)))
            .collect();
        let strided_sparse: Vec<u64> = (0..256u32).map(|r| addr(1, r * 3)).collect();
        let dups_asc: Vec<u64> = (0..160u32).map(|r| addr(1, r / 2)).collect();
        let dups_after_prefix: Vec<u64> = (0..80u32)
            .chain(std::iter::once(79))
            .chain(80..120u32)
            .map(|r| addr(3, r))
            .collect();
        let descending: Vec<u64> = (0..200u32).rev().map(|r| addr(3, r)).collect();
        let mut mixed: Vec<u64> = Vec::new();
        mixed.extend((0..100u32).map(|r| addr(0, r))); // None
        mixed.extend((0..100u32).map(|r| addr(2, r))); // Full in allow
        mixed.extend((0..100u32).map(|r| addr(4, r))); // Full in block
        mixed.extend((0..200u32).map(|r| addr(1, r))); // Sparse Partial ascending
        mixed.extend((0..100u32).map(|r| addr(1, r / 2))); // Sparse Partial dups (revisit)
        mixed.extend((0..200u32).map(|r| addr(3, r))); // Dense Partial ascending
        mixed.extend((0..100u32).rev().map(|r| addr(3, r))); // Dense Partial descending
        mixed.push(addr(1, u32::MAX));
        mixed.push(addr(3, u32::MAX - 1));
        mixed.push(addr(3, u32::MAX));

        for mask in &masks {
            for ids in [
                &empty,
                &single_max,
                &single_none,
                &contig_sparse,
                &contig_with_max,
                &strided_sparse,
                &dups_asc,
                &dups_after_prefix,
                &descending,
                &mixed,
            ] {
                let expected: Vec<u64> = ids
                    .iter()
                    .enumerate()
                    .filter(|(_, id)| mask.selected(**id))
                    .map(|(idx, _)| idx as u64)
                    .collect();
                assert_eq!(mask.selected_indices(ids.iter()), expected);
                let mut reused = vec![u32::MAX; 5];
                mask.selected_offsets_into(ids.iter(), &mut reused);
                assert_eq!(
                    reused.iter().map(|&i| u64::from(i)).collect::<Vec<_>>(),
                    expected
                );
            }
        }
    }

    #[test]
    fn test_from_sorted_runs() {
        let addr = |frag: u64, off: u64| frag << 32 | off;

        // No runs, and runs that are all empty, give an empty set.
        assert_eq!(RowAddrTreeMap::from_sorted_runs([]), RowAddrTreeMap::new());
        assert_eq!(
            RowAddrTreeMap::from_sorted_runs([&[][..], &[][..]]),
            RowAddrTreeMap::new()
        );

        // A single run is taken as-is (no sort needed) and spans fragments.
        let single = [addr(0, 3), addr(0, 9), addr(2, 1), addr(7, 0)];
        assert_eq!(
            RowAddrTreeMap::from_sorted_runs([&single[..]]),
            rows(&single)
        );

        // Interleaved runs whose fragments overlap: every bucket must be
        // re-sorted and the union must match the naive construction.
        let run_a = [addr(0, 5), addr(1, 2), addr(1, 8), addr(3, 4)];
        let run_b = [addr(0, 1), addr(0, 6), addr(1, 3), addr(2, 0)];
        let run_c = [addr(1, 0), addr(3, 4), addr(3, 5)]; // repeats addr(3, 4)
        let expected: Vec<u64> = run_a
            .iter()
            .chain(run_b.iter())
            .chain(run_c.iter())
            .copied()
            .collect();
        let actual = RowAddrTreeMap::from_sorted_runs([&run_a[..], &run_b[..], &run_c[..]]);
        assert_eq!(actual, rows(&expected));
        assert_eq!(actual.len(), Some(10));

        // Runs that touch disjoint fragment ranges never need a sort, and a
        // later run that continues a bucket in order keeps it sorted too.
        let lo = [addr(0, 0), addr(0, 1)];
        let hi = [addr(0, 2), addr(5, 0)];
        assert_eq!(
            RowAddrTreeMap::from_sorted_runs([&lo[..], &hi[..]]),
            rows(&[addr(0, 0), addr(0, 1), addr(0, 2), addr(5, 0)])
        );

        // Bare stable row ids (no fragment bits) all land in bucket 0.
        let ids_a = [1_u64, 4, 9];
        let ids_b = [2_u64, 4, 10];
        assert_eq!(
            RowAddrTreeMap::from_sorted_runs([&ids_a[..], &ids_b[..]]),
            rows(&[1, 2, 4, 9, 10])
        );
    }

    #[test]
    fn may_select_checks_fragments_and_rows_without_intersecting() {
        let addr = |fragment: u32, offset: u32| (u64::from(fragment) << 32) | u64::from(offset);
        let frags = |ids: &[u32]| ids.iter().copied().collect::<RoaringBitmap>();

        let mut allow = RowAddrTreeMap::new();
        allow.insert(addr(1, 3));
        allow.insert_fragment(2);
        let allow = RowAddrMask::from_allowed(allow);
        assert!(allow.may_select_fragments(&frags(&[1])));
        assert!(allow.may_select_fragments(&frags(&[2, 9])));
        assert!(!allow.may_select_fragments(&frags(&[0, 9])));
        assert!(!allow.may_select_fragments(&frags(&[])));

        let mut block = RowAddrTreeMap::new();
        block.insert(addr(1, 3));
        block.insert_fragment(2);
        let block = RowAddrMask::from_block(block);
        assert!(block.may_select_fragments(&frags(&[1])));
        assert!(!block.may_select_fragments(&frags(&[2])));
        assert!(block.may_select_fragments(&frags(&[2, 7])));
        assert!(!RowAddrMask::allow_nothing().may_select_fragments(&frags(&[0])));
        assert!(RowAddrMask::all_rows().may_select_fragments(&frags(&[0])));

        let mut rows = RowAddrTreeMap::new();
        rows.insert(addr(1, 4));
        rows.insert(addr(1, 5));
        assert!(!allow.may_select_any(&rows));
        assert!(block.may_select_any(&rows));
        rows.insert(addr(1, 3));
        assert!(allow.may_select_any(&rows));
        let mut whole = RowAddrTreeMap::new();
        whole.insert_fragment(2);
        assert!(allow.may_select_any(&whole));
        assert!(!block.may_select_any(&whole));
        let mut only_blocked = RowAddrTreeMap::new();
        only_blocked.insert(addr(1, 3));
        assert!(!block.may_select_any(&only_blocked));
        assert!(!RowAddrMask::allow_nothing().may_select_any(&whole));
        assert!(RowAddrMask::all_rows().may_select_any(&only_blocked));
    }

    #[test]
    fn test_row_addr_mask_construction() {
        let full_mask = RowAddrMask::all_rows();
        assert_eq!(full_mask.max_len(), None);
        assert_mask_selects(&full_mask, &[0, 1, 4 << 32 | 3], &[]);
        assert_eq!(full_mask.allow_list(), None);
        assert_eq!(full_mask.block_list(), Some(&RowAddrTreeMap::default()));
        assert!(full_mask.iter_addrs().is_none());

        let empty_mask = RowAddrMask::allow_nothing();
        assert_eq!(empty_mask.max_len(), Some(0));
        assert_mask_selects(&empty_mask, &[], &[0, 1, 4 << 32 | 3]);
        assert_eq!(empty_mask.allow_list(), Some(&RowAddrTreeMap::default()));
        assert_eq!(empty_mask.block_list(), None);
        let iter = empty_mask.iter_addrs();
        assert!(iter.is_some());
        assert_eq!(iter.unwrap().count(), 0);

        let allow_list = RowAddrMask::from_allowed(rows(&[10, 20, 30]));
        assert_eq!(allow_list.max_len(), Some(3));
        assert_mask_selects(&allow_list, &[10, 20, 30], &[0, 15, 25, 40]);
        assert_eq!(allow_list.allow_list(), Some(&rows(&[10, 20, 30])));
        assert_eq!(allow_list.block_list(), None);
        let iter = allow_list.iter_addrs();
        assert!(iter.is_some());
        let ids: Vec<u64> = iter.unwrap().map(|addr| addr.into()).collect();
        assert_eq!(ids, vec![10, 20, 30]);

        let mut full_frag = RowAddrTreeMap::default();
        full_frag.insert_fragment(2);
        let allow_list = RowAddrMask::from_allowed(full_frag);
        assert_eq!(allow_list.max_len(), None);
        assert_mask_selects(&allow_list, &[(2 << 32) + 5], &[(3 << 32) + 5]);
        assert!(allow_list.iter_addrs().is_none());
    }

    #[test]
    fn test_row_addr_mask_selects_all_known_rows() {
        let partition_rows = rows(&[10, 20, 2_u64 << 32 | 3]);

        assert!(RowAddrMask::all_rows().selects_all(&partition_rows));
        assert!(
            RowAddrMask::from_allowed(rows(&[10, 20, 30, 2_u64 << 32 | 3]))
                .selects_all(&partition_rows)
        );
        assert!(
            !RowAddrMask::from_allowed(rows(&[10, 2_u64 << 32 | 3])).selects_all(&partition_rows)
        );
        assert!(RowAddrMask::from_block(rows(&[30])).selects_all(&partition_rows));
        assert!(!RowAddrMask::from_block(rows(&[20, 30])).selects_all(&partition_rows));
        assert!(RowAddrMask::allow_nothing().selects_all(&RowAddrTreeMap::new()));

        // Whole fragments: a full fragment is only covered by a full fragment.
        let mut full_fragment = RowAddrTreeMap::new();
        full_fragment.insert_fragment(2);
        assert!(!RowAddrMask::from_allowed(full_fragment.clone()).selects_all(&partition_rows));
        let mut allow_full = rows(&[10, 20]);
        allow_full.insert_fragment(2);
        assert!(RowAddrMask::from_allowed(allow_full.clone()).selects_all(&partition_rows));
        assert!(!RowAddrMask::from_allowed(partition_rows.clone()).selects_all(&full_fragment));
        assert!(RowAddrMask::from_allowed(allow_full).selects_all(&full_fragment));
        assert!(!RowAddrMask::from_block(full_fragment.clone()).selects_all(&partition_rows));
        assert!(RowAddrMask::from_block(rows(&[10])).selects_all(&full_fragment));
        assert!(!RowAddrMask::from_block(rows(&[2_u64 << 32 | 9])).selects_all(&full_fragment));

        // Restricted deletion masks bound even undeleted fragments by their
        // current physical row count. An address outside that prefix is stale.
        let mut allowed = RowAddrTreeMap::new();
        allowed.insert_bitmap(9, (0..20).collect());
        allowed.insert_fragment(12);
        let allow = RowAddrMask::from_allowed(allowed);
        let valid = [9_u64 << 32 | 19, 12_u64 << 32 | 53];
        assert!(allow.selects_all(&rows(&valid)));
        assert!(!allow.selects_all(&rows(&[valid[0], 9_u64 << 32 | 20])));
        assert!(!allow.selects_all(&rows(&[valid[0], 13_u64 << 32])));

        let mut sparse_allow = RowAddrTreeMap::new();
        for fragment in [2, 4, 6, 8, 10] {
            sparse_allow.insert_bitmap(fragment, (0..20).collect());
        }
        let allow = RowAddrMask::from_allowed(sparse_allow);
        assert!(allow.selects_all(&rows(&[10_u64 << 32 | 19])));
        assert!(!allow.selects_all(&rows(&[10_u64 << 32 | 20])));

        // A large partition's stored rows collect into bitmap containers, while
        // a restricted deletion mask inserts each fragment as a range (run
        // containers), with deleted rows removed from it.
        const PARTITION_ROWS: u64 = 3 << 16;
        let stored = (0..PARTITION_ROWS)
            .map(|offset| 40_u64 << 32 | offset)
            .collect::<RowAddrTreeMap>();
        let mut live = RoaringBitmap::new();
        live.insert_range(0..PARTITION_ROWS as u32);
        let mut ranged = RowAddrTreeMap::new();
        ranged.insert_bitmap(40, live.clone());
        let allow = RowAddrMask::from_allowed(ranged);
        assert!(allow.selects_all(&stored));
        let mut past_fragment_end = stored.clone();
        past_fragment_end.insert(40_u64 << 32 | PARTITION_ROWS);
        assert!(!allow.selects_all(&past_fragment_end));
        let mut retired_entry = stored.clone();
        retired_entry.insert(39_u64 << 32);
        assert!(!allow.selects_all(&retired_entry));
        live.remove(70_000);
        let mut with_deletion = RowAddrTreeMap::new();
        with_deletion.insert_bitmap(40, live);
        let allow = RowAddrMask::from_allowed(with_deletion);
        assert!(!allow.selects_all(&stored));
        let mut stored_live = stored;
        stored_live.remove(40_u64 << 32 | 70_000);
        assert!(allow.selects_all(&stored_live));
    }

    /// The in-place predicates agree with the allocating set operations.
    #[test]
    fn test_is_subset_and_is_disjoint_match_set_operations() {
        let mut full_two = RowAddrTreeMap::new();
        full_two.insert_fragment(2);
        let mut mixed = rows(&[1, 5, 1_u64 << 32 | 7]);
        mixed.insert_fragment(2);
        let mut empty_then_last = rows(&[u64::from(u32::MAX) << 32 | 7]);
        let last_fragment = empty_then_last.clone();
        empty_then_last.insert_bitmap(2, RoaringBitmap::new());
        let mut empty_two = RowAddrTreeMap::new();
        empty_two.insert_bitmap(2, RoaringBitmap::new());
        let mut another_two = RowAddrTreeMap::new();
        another_two.insert_bitmap(2, (2..7).collect());
        let mut mixed_last = rows(&[2_u64 << 32 | 8]);
        mixed_last.insert_fragment(u32::MAX);
        let maps = [
            RowAddrTreeMap::new(),
            rows(&[1, 5]),
            rows(&[5, 9]),
            rows(&[1, 5, 9, 1_u64 << 32 | 7]),
            rows(&[2_u64 << 32 | 3]),
            full_two,
            mixed,
            empty_then_last,
            last_fragment,
            empty_two,
            another_two,
            mixed_last,
        ];
        for lhs in &maps {
            for rhs in &maps {
                // An empty fragment can remain in the map after subtraction.
                let residual = lhs.difference(rhs);
                assert_eq!(
                    lhs.is_subset(rhs),
                    residual.len() == Some(0),
                    "is_subset({lhs:?}, {rhs:?})"
                );
                assert_eq!(
                    lhs.is_disjoint(rhs),
                    lhs.intersection(rhs).is_empty(),
                    "is_disjoint({lhs:?}, {rhs:?})"
                );
            }
        }
    }

    #[test]
    fn test_selected_indices() {
        // Allow list
        let mask = RowAddrMask::from_allowed(rows(&[10, 20, 40]));
        assert!(mask.selected_indices(std::iter::empty()).is_empty());
        assert_eq!(mask.selected_indices([25, 20, 14, 10].iter()), &[1, 3]);

        // Block list
        let mask = RowAddrMask::from_block(rows(&[10, 20, 40]));
        assert!(mask.selected_indices(std::iter::empty()).is_empty());
        assert_eq!(mask.selected_indices([25, 20, 14, 10].iter()), &[0, 2]);
    }

    #[test]
    fn test_also_allow() {
        // Allow list
        let mask = RowAddrMask::from_allowed(rows(&[10, 20]));
        let new_mask = mask.also_allow(rows(&[20, 30, 40]));
        assert_eq!(new_mask, RowAddrMask::from_allowed(rows(&[10, 20, 30, 40])));

        // Block list
        let mask = RowAddrMask::from_block(rows(&[10, 20, 30]));
        let new_mask = mask.also_allow(rows(&[20, 40]));
        assert_eq!(new_mask, RowAddrMask::from_block(rows(&[10, 30])));
    }

    #[test]
    fn test_also_block() {
        // Allow list
        let mask = RowAddrMask::from_allowed(rows(&[10, 20, 30]));
        let new_mask = mask.also_block(rows(&[20, 40]));
        assert_eq!(new_mask, RowAddrMask::from_allowed(rows(&[10, 30])));

        // Block list
        let mask = RowAddrMask::from_block(rows(&[10, 20]));
        let new_mask = mask.also_block(rows(&[20, 30, 40]));
        assert_eq!(new_mask, RowAddrMask::from_block(rows(&[10, 20, 30, 40])));
    }

    #[test]
    fn test_iter_ids() {
        // Allow list
        let mask = RowAddrMask::from_allowed(rows(&[10, 20, 30]));
        let expected: Vec<_> = [10, 20, 30].into_iter().map(RowAddress::from).collect();
        assert_eq!(mask.iter_addrs().unwrap().collect::<Vec<_>>(), expected);

        // Allow list with full fragment
        let mut inner = RowAddrTreeMap::default();
        inner.insert_fragment(10);
        let mask = RowAddrMask::from_allowed(inner);
        assert!(mask.iter_addrs().is_none());

        // Block list
        let mask = RowAddrMask::from_block(rows(&[10, 20, 30]));
        assert!(mask.iter_addrs().is_none());
    }

    #[test]
    fn test_row_addr_mask_intersect() {
        let a = rows(&[1, 2, 3]);
        let b = rows(&[3, 4]);

        // allow & allow -> only rows in both
        assert_mask_selects(
            &RowAddrMask::from_allowed(a.clone()).intersect(RowAddrMask::from_allowed(b.clone())),
            &[3],
            &[1, 2, 4, 100],
        );
        // allow & block -> allowed minus blocked
        assert_mask_selects(
            &RowAddrMask::from_allowed(a.clone()).intersect(RowAddrMask::from_block(b.clone())),
            &[1, 2],
            &[3, 4, 100],
        );
        // block & allow -> same, order independent
        assert_mask_selects(
            &RowAddrMask::from_block(b.clone()).intersect(RowAddrMask::from_allowed(a.clone())),
            &[1, 2],
            &[3, 4, 100],
        );
        // block & block -> both exclusions apply
        assert_mask_selects(
            &RowAddrMask::from_block(a.clone()).intersect(RowAddrMask::from_block(b)),
            &[100],
            &[1, 2, 3, 4],
        );
        // all_rows is the identity, and intersecting with itself changes nothing
        let allow_a = RowAddrMask::from_allowed(a.clone());
        assert_eq!(allow_a.clone().intersect(RowAddrMask::all_rows()), allow_a);
        assert_eq!(allow_a.clone().intersect(allow_a.clone()), allow_a);
        // allow_nothing absorbs
        assert_mask_selects(
            &RowAddrMask::allow_nothing().intersect(RowAddrMask::from_allowed(a)),
            &[],
            &[1, 2, 3, 100],
        );
    }

    #[test]
    fn test_row_addr_mask_from_serialized_parts() {
        fn ser(tm: &RowAddrTreeMap) -> Vec<u8> {
            let mut buf = Vec::new();
            tm.serialize_into(&mut buf).unwrap();
            buf
        }
        let allow = ser(&rows(&[1, 2, 3]));
        let block = ser(&rows(&[3, 4]));

        // Neither part means "no mask", which is not the same as "select nothing".
        assert!(
            RowAddrMask::from_serialized_parts(None, None)
                .unwrap()
                .is_none()
        );

        let m = RowAddrMask::from_serialized_parts(Some(&allow), None)
            .unwrap()
            .unwrap();
        assert_mask_selects(&m, &[1, 2, 3], &[4, 100]);

        let m = RowAddrMask::from_serialized_parts(None, Some(&block))
            .unwrap()
            .unwrap();
        assert_mask_selects(&m, &[1, 2, 100], &[3, 4]);

        // Block wins on the overlap.
        let m = RowAddrMask::from_serialized_parts(Some(&allow), Some(&block))
            .unwrap()
            .unwrap();
        assert_mask_selects(&m, &[1, 2], &[3, 4, 100]);

        // Round trips through the same encoding the caller used.
        let again = RowAddrMask::from_serialized_parts(Some(&ser(m.allow_list().unwrap())), None)
            .unwrap()
            .unwrap();
        assert_mask_selects(&again, &[1, 2], &[3, 4]);

        assert!(RowAddrMask::from_serialized_parts(Some(b"not a treemap"), None).is_err());

        // A declared bitmap size must not be allocated before the bytes are
        // known to exist: this 12-byte payload claims ~4 GiB.
        let bomb = [
            1u8, 0, 0, 0, // one entry
            0, 0, 0, 0, // fragment zero
            0xff, 0xff, 0xff, 0xff, // declared bitmap size
        ];
        let err = RowAddrMask::from_serialized_parts(Some(&bomb), None).unwrap_err();
        assert!(
            err.to_string().contains("only 0 bytes remain"),
            "expected a length complaint, got: {err}"
        );
    }

    #[test]
    fn test_row_addr_tree_map_optimize_for_lookup() {
        let mut bitmap = RoaringBitmap::from_iter((0..32768).filter(|row| row % 64 < 32));
        bitmap.optimize();
        assert!(bitmap.statistics().n_run_containers > 0);
        let mut rows = RowAddrTreeMap::new();
        rows.insert_bitmap(7, bitmap);
        rows.insert_fragment(8);
        rows.insert_bitmap(11, RoaringBitmap::full());
        rows.insert_bitmap(9, RoaringBitmap::from_iter([1, 3, 5]));
        let expected = rows.clone();
        rows.optimize_for_lookup();
        assert_eq!(rows, expected);
        assert_eq!(
            rows.get_fragment_bitmap(7)
                .unwrap()
                .statistics()
                .n_run_containers,
            0
        );

        let mut long_range = RoaringBitmap::new();
        long_range.insert_range(0..10_000_000);
        long_range.optimize();
        let size = long_range.serialized_size();
        rows.insert_bitmap(10, long_range);
        rows.optimize_for_lookup();
        assert_eq!(
            rows.get_fragment_bitmap(10).unwrap().serialized_size(),
            size
        );
    }

    #[test]
    fn test_row_addr_tree_map_optimize_compacts_dense_ranges() {
        let mut rows = RowAddrTreeMap::from_iter(0..1_000_000);
        let unoptimized_size = rows.serialized_size();

        rows.optimize();

        assert!(rows.serialized_size() < unoptimized_size);
        let mut serialized = Vec::with_capacity(rows.serialized_size());
        rows.serialize_into(&mut serialized).unwrap();
        assert_eq!(
            RowAddrTreeMap::deserialize_from(serialized.as_slice()).unwrap(),
            rows
        );
    }

    #[test]
    fn test_row_addr_mask_not() {
        let allow_list = RowAddrMask::from_allowed(rows(&[1, 2, 3]));
        let block_list = !allow_list.clone();
        assert_eq!(block_list, RowAddrMask::from_block(rows(&[1, 2, 3])));
        // Can roundtrip by negating again
        assert_eq!(!block_list, allow_list);
    }

    #[test]
    fn test_ops() {
        let mask = RowAddrMask::default();
        assert_mask_selects(&mask, &[1, 5], &[]);

        let block_list = mask.also_block(rows(&[0, 5, 15]));
        assert_mask_selects(&block_list, &[1], &[5]);

        let allow_list = RowAddrMask::from_allowed(rows(&[0, 2, 5]));
        assert_mask_selects(&allow_list, &[5], &[1]);

        let combined = block_list & allow_list;
        assert_mask_selects(&combined, &[2], &[0, 5]);

        let other = RowAddrMask::from_allowed(rows(&[3]));
        let combined = combined | other;
        assert_mask_selects(&combined, &[2, 3], &[0, 5]);

        let block_list = RowAddrMask::from_block(rows(&[0]));
        let allow_list = RowAddrMask::from_allowed(rows(&[3]));

        let combined = block_list | allow_list;
        assert_mask_selects(&combined, &[1], &[]);
    }

    #[test]
    fn test_logical_and() {
        let allow1 = RowAddrMask::from_allowed(rows(&[0, 1]));
        let block1 = RowAddrMask::from_block(rows(&[1, 2]));
        let allow2 = RowAddrMask::from_allowed(rows(&[1, 2, 3, 4]));
        let block2 = RowAddrMask::from_block(rows(&[3, 4]));

        fn check(lhs: &RowAddrMask, rhs: &RowAddrMask, expected: &[u64]) {
            for mask in [lhs.clone() & rhs.clone(), rhs.clone() & lhs.clone()] {
                assert_eq!(selected_in_range(&mask, 0..10), expected);
            }
        }

        // Allow & Allow
        check(&allow1, &allow1, &[0, 1]);
        check(&allow1, &allow2, &[1]);

        // Block & Block
        check(&block1, &block1, &[0, 3, 4, 5, 6, 7, 8, 9]);
        check(&block1, &block2, &[0, 5, 6, 7, 8, 9]);

        // Allow & Block
        check(&allow1, &block1, &[0]);
        check(&allow1, &block2, &[0, 1]);
        check(&allow2, &block1, &[3, 4]);
        check(&allow2, &block2, &[1, 2]);
    }

    #[test]
    fn test_logical_or() {
        let allow1 = RowAddrMask::from_allowed(rows(&[5, 6, 7, 8, 9]));
        let block1 = RowAddrMask::from_block(rows(&[5, 6]));
        let mixed1 = allow1.clone().also_block(rows(&[5, 6]));
        let allow2 = RowAddrMask::from_allowed(rows(&[2, 3, 4, 5, 6, 7, 8]));
        let block2 = RowAddrMask::from_block(rows(&[4, 5]));
        let mixed2 = allow2.clone().also_block(rows(&[4, 5]));

        fn check(lhs: &RowAddrMask, rhs: &RowAddrMask, expected: &[u64]) {
            for mask in [lhs.clone() | rhs.clone(), rhs.clone() | lhs.clone()] {
                assert_eq!(selected_in_range(&mask, 0..10), expected);
            }
        }

        check(&allow1, &allow1, &[5, 6, 7, 8, 9]);
        check(&block1, &block1, &[0, 1, 2, 3, 4, 7, 8, 9]);
        check(&mixed1, &mixed1, &[7, 8, 9]);
        check(&allow2, &allow2, &[2, 3, 4, 5, 6, 7, 8]);
        check(&block2, &block2, &[0, 1, 2, 3, 6, 7, 8, 9]);
        check(&mixed2, &mixed2, &[2, 3, 6, 7, 8]);

        check(&allow1, &block1, &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
        check(&allow1, &mixed1, &[5, 6, 7, 8, 9]);
        check(&allow1, &allow2, &[2, 3, 4, 5, 6, 7, 8, 9]);
        check(&allow1, &block2, &[0, 1, 2, 3, 5, 6, 7, 8, 9]);
        check(&allow1, &mixed2, &[2, 3, 5, 6, 7, 8, 9]);
        check(&block1, &mixed1, &[0, 1, 2, 3, 4, 7, 8, 9]);
        check(&block1, &allow2, &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
        check(&block1, &block2, &[0, 1, 2, 3, 4, 6, 7, 8, 9]);
        check(&block1, &mixed2, &[0, 1, 2, 3, 4, 6, 7, 8, 9]);
        check(&mixed1, &allow2, &[2, 3, 4, 5, 6, 7, 8, 9]);
        check(&mixed1, &block2, &[0, 1, 2, 3, 6, 7, 8, 9]);
        check(&mixed1, &mixed2, &[2, 3, 6, 7, 8, 9]);
        check(&allow2, &block2, &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
        check(&allow2, &mixed2, &[2, 3, 4, 5, 6, 7, 8]);
        check(&block2, &mixed2, &[0, 1, 2, 3, 6, 7, 8, 9]);
    }

    #[test]
    fn test_deserialize_legacy_format() {
        // Test that we can deserialize the old format where both allow_list
        // and block_list could be present in the serialized form.
        //
        // The old format (before this PR) used a struct with both allow_list and block_list
        // fields. The new format uses an enum. The deserialization code should handle
        // the case where both lists are present by converting to AllowList(allow - block).

        // Create the RowIdTreeMaps and serialize them directly
        let allow = rows(&[1, 2, 3, 4, 5, 10, 15]);
        let block = rows(&[2, 4, 15]);

        // Serialize using the stable RowIdTreeMap serialization format
        let block_bytes = {
            let mut buf = Vec::with_capacity(block.serialized_size());
            block.serialize_into(&mut buf).unwrap();
            buf
        };
        let allow_bytes = {
            let mut buf = Vec::with_capacity(allow.serialized_size());
            allow.serialize_into(&mut buf).unwrap();
            buf
        };

        // Construct a binary array with both values present (simulating old format)
        let old_format_array =
            BinaryArray::from_opt_vec(vec![Some(&block_bytes), Some(&allow_bytes)]);

        // Deserialize - should handle this by creating AllowList(allow - block)
        let deserialized = RowAddrMask::from_arrow(&old_format_array).unwrap();

        // The expected result: AllowList([1, 2, 3, 4, 5, 10, 15] - [2, 4, 15]) = [1, 3, 5, 10]
        assert_mask_selects(&deserialized, &[1, 3, 5, 10], &[2, 4, 15]);
        assert!(
            deserialized.allow_list().is_some(),
            "Should deserialize to AllowList variant"
        );
    }

    #[test]
    fn test_roundtrip_arrow() {
        let row_addrs = rows(&[1, 2, 3, 100, 2000]);

        // Allow list
        let original = RowAddrMask::from_allowed(row_addrs.clone());
        let array = original.into_arrow().unwrap();
        assert_eq!(RowAddrMask::from_arrow(&array).unwrap(), original);

        // Block list
        let original = RowAddrMask::from_block(row_addrs);
        let array = original.into_arrow().unwrap();
        assert_eq!(RowAddrMask::from_arrow(&array).unwrap(), original);
    }

    #[test]
    fn test_deserialize_legacy_empty_lists() {
        // Case 1: Both None (should become all_rows)
        let array = BinaryArray::from_opt_vec(vec![None, None]);
        let mask = RowAddrMask::from_arrow(&array).unwrap();
        assert_mask_selects(&mask, &[0, 100, u64::MAX], &[]);

        // Case 2: Only block list (no allow list)
        let block = rows(&[5, 10]);
        let block_bytes = {
            let mut buf = Vec::with_capacity(block.serialized_size());
            block.serialize_into(&mut buf).unwrap();
            buf
        };
        let array = BinaryArray::from_opt_vec(vec![Some(&block_bytes[..]), None]);
        let mask = RowAddrMask::from_arrow(&array).unwrap();
        assert_mask_selects(&mask, &[0, 15], &[5, 10]);

        // Case 3: Only allow list (no block list)
        let allow = rows(&[5, 10]);
        let allow_bytes = {
            let mut buf = Vec::with_capacity(allow.serialized_size());
            allow.serialize_into(&mut buf).unwrap();
            buf
        };
        let array = BinaryArray::from_opt_vec(vec![None, Some(&allow_bytes[..])]);
        let mask = RowAddrMask::from_arrow(&array).unwrap();
        assert_mask_selects(&mask, &[5, 10], &[0, 15]);
    }

    #[test]
    fn test_map_insert() {
        let mut map = RowAddrTreeMap::default();

        assert!(!map.contains(20));
        assert!(map.insert(20));
        assert!(map.contains(20));
        assert!(!map.insert(20)); // Inserting again should be no-op

        let bitmap = map.get_fragment_bitmap(0);
        assert!(bitmap.is_some());
        let bitmap = bitmap.unwrap();
        assert_eq!(bitmap.len(), 1);

        assert!(map.get_fragment_bitmap(1).is_none());

        map.insert_fragment(0);
        assert!(map.contains(0));
        assert!(!map.insert(0)); // Inserting into full fragment should be no-op
        assert!(map.get_fragment_bitmap(0).is_none());
    }

    #[test]
    fn test_map_insert_range() {
        let ranges = &[
            (0..10),
            (40..500),
            ((u32::MAX as u64 - 10)..(u32::MAX as u64 + 20)),
        ];

        for range in ranges {
            let mut mask = RowAddrTreeMap::default();

            let count = mask.insert_range(range.clone());
            let expected = range.end - range.start;
            assert_eq!(count, expected);

            let count = mask.insert_range(range.clone());
            assert_eq!(count, 0);

            let new_range = range.start + 5..range.end + 5;
            let count = mask.insert_range(new_range.clone());
            assert_eq!(count, 5);
        }

        let mut mask = RowAddrTreeMap::default();
        let count = mask.insert_range(..10);
        assert_eq!(count, 10);
        assert!(mask.contains(0));

        let count = mask.insert_range(20..=24);
        assert_eq!(count, 5);

        mask.insert_fragment(0);
        let count = mask.insert_range(100..200);
        assert_eq!(count, 0);
    }

    #[rstest]
    #[case::zero(Included(0), Excluded(0))]
    #[case::before_zero(Unbounded, Excluded(0))]
    #[case::equal(Included(5), Excluded(5))]
    #[case::reversed(Included(7), Included(3))]
    #[case::fragment_boundary(Included(1 << 32), Excluded(1 << 32))]
    #[case::after_max(Excluded(u64::MAX), Unbounded)]
    #[case::excluded_max(Excluded(u64::MAX), Included(u64::MAX))]
    fn test_map_insert_range_empty(#[case] start: Bound<u64>, #[case] end: Bound<u64>) {
        let mut map = RowAddrTreeMap::new();
        assert_eq!(map.insert_range((start, end)), 0);
        assert!(map.is_empty());
        assert_eq!(map.len(), Some(0));

        map.insert(1);
        map.insert(1 << 32);
        let original = map.clone();
        assert_eq!(map.insert_range((start, end)), 0);
        assert_eq!(map, original);
    }

    #[rstest]
    #[case::inclusive(Included(u64::MAX))]
    #[case::unbounded(Unbounded)]
    fn test_map_insert_range_terminal(#[case] end: Bound<u64>) {
        let mut map = RowAddrTreeMap::new();
        assert_eq!(map.insert_range((Included(u64::MAX - 2), end)), 3);
        assert_eq!(map, RowAddrTreeMap::from_iter(u64::MAX - 2..=u64::MAX));
        assert_eq!(map.insert_range((Included(u64::MAX - 2), end)), 0);
    }

    #[test]
    fn test_map_remove() {
        let mut mask = RowAddrTreeMap::default();

        assert!(!mask.remove(20));

        mask.insert(20);
        assert!(mask.contains(20));
        assert!(mask.remove(20));
        assert!(!mask.contains(20));

        mask.insert_range(10..=20);
        assert!(mask.contains(15));
        assert!(mask.remove(15));
        assert!(!mask.contains(15));

        // We don't test removing from a full fragment, because that would take
        // a lot of memory.
    }

    #[test]
    fn test_map_mask() {
        let mask = rows(&[0, 1, 2]);
        let mask2 = rows(&[0, 2, 3]);

        let allow_list = RowAddrMask::AllowList(mask2.clone());
        let mut actual = mask.clone();
        actual.mask(&allow_list);
        assert_eq!(actual, rows(&[0, 2]));

        let block_list = RowAddrMask::BlockList(mask2);
        let mut actual = mask;
        actual.mask(&block_list);
        assert_eq!(actual, rows(&[1]));
    }

    #[test]
    #[should_panic(expected = "Size of full fragment is unknown")]
    fn test_map_insert_full_fragment_row() {
        let mut mask = RowAddrTreeMap::default();
        mask.insert_fragment(0);

        let _ = mask.into_addr_iter().collect::<Vec<u64>>();
    }

    #[test]
    fn test_map_into_addr_iter() {
        let mut mask = RowAddrTreeMap::default();
        mask.insert(0);
        mask.insert(1);
        mask.insert(1 << 32 | 5);
        mask.insert(2 << 32 | 10);

        let expected = vec![0u64, 1, 1 << 32 | 5, 2 << 32 | 10];
        let actual: Vec<u64> = mask.into_addr_iter().collect();
        assert_eq!(actual, expected);
    }

    #[test]
    fn test_map_iter_runs() {
        // Three contiguous regions across two fragments.
        let mut mask = RowAddrTreeMap::default();
        mask.insert_range(0..3);
        mask.insert_range(10..15);
        mask.insert_range((1u64 << 32) + 100..(1u64 << 32) + 103);

        let runs: Vec<(u32, RangeInclusive<u32>)> = mask.iter_runs().collect();
        assert_eq!(runs, vec![(0, 0..=2), (0, 10..=14), (1, 100..=102)]);
    }

    #[test]
    fn test_map_iter_runs_matches_into_addr_iter() {
        // Confirm iter_runs and into_addr_iter agree on a non-trivial shape.
        let mut mask = RowAddrTreeMap::default();
        mask.insert_range(5..7);
        mask.insert_range(11..12);
        mask.insert_range(20..25);
        mask.insert_range((1u64 << 32)..(1u64 << 32) + 3);

        let from_runs: Vec<u64> = mask
            .iter_runs()
            .flat_map(|(frag, run)| {
                let frag = u64::from(frag);
                (*run.start()..=*run.end()).map(move |v| (frag << 32) | u64::from(v))
            })
            .collect();
        let from_bits: Vec<u64> = mask.clone().into_addr_iter().collect();
        assert_eq!(from_runs, from_bits);
    }

    #[test]
    fn test_map_from() {
        let map = RowAddrTreeMap::from(10..12);
        assert!(map.contains(10));
        assert!(map.contains(11));
        assert!(!map.contains(12));
        assert!(!map.contains(3));

        let map = RowAddrTreeMap::from(10..=12);
        assert!(map.contains(10));
        assert!(map.contains(11));
        assert!(map.contains(12));
        assert!(!map.contains(3));
    }

    #[test]
    fn test_map_from_roaring() {
        let bitmap = RoaringTreemap::from_iter(&[0, 1, 1 << 32]);
        let map = RowAddrTreeMap::from(bitmap);
        assert!(map.contains(0) && map.contains(1) && map.contains(1 << 32));
        assert!(!map.contains(2));
    }

    #[test]
    fn test_map_extend() {
        let mut map = RowAddrTreeMap::default();
        map.insert(0);
        map.insert_fragment(1);

        let other_rows = [0, 2, 1 << 32 | 10, 3 << 32 | 5];
        map.extend(other_rows.iter().copied());

        assert!(map.contains(0));
        assert!(map.contains(2));
        assert!(map.contains(1 << 32 | 5));
        assert!(map.contains(1 << 32 | 10));
        assert!(map.contains(3 << 32 | 5));
        assert!(!map.contains(3));
    }

    #[test]
    fn test_map_extend_other_maps() {
        let mut map = RowAddrTreeMap::default();
        map.insert(0);
        map.insert_fragment(1);
        map.insert(4 << 32);

        let mut other_map = rows(&[0, 2, 1 << 32 | 10, 3 << 32 | 5]);
        other_map.insert_fragment(4);
        map.extend(std::iter::once(other_map));

        for id in [
            0,
            2,
            1 << 32 | 5,
            1 << 32 | 10,
            3 << 32 | 5,
            4 << 32,
            4 << 32 | 7,
        ] {
            assert!(map.contains(id), "Expected {} to be contained", id);
        }
        assert!(!map.contains(3));
    }

    proptest::proptest! {
        #[test]
        fn test_map_serialization_roundtrip(
            values in proptest::collection::vec(
                (0..u32::MAX, proptest::option::of(proptest::collection::vec(0..u32::MAX, 0..1000))),
                0..10
            )
        ) {
            let mut mask = RowAddrTreeMap::default();
            for (fragment, rows) in values {
                if let Some(rows) = rows {
                    let bitmap = RoaringBitmap::from_iter(rows);
                    mask.insert_bitmap(fragment, bitmap);
                } else {
                    mask.insert_fragment(fragment);
                }
            }

            let mut data = Vec::new();
            mask.serialize_into(&mut data).unwrap();
            let deserialized = RowAddrTreeMap::deserialize_from(data.as_slice()).unwrap();
            prop_assert_eq!(mask, deserialized);
        }

        #[test]
        fn test_map_intersect(
            left_full_fragments in proptest::collection::vec(0..u32::MAX, 0..10),
            left_rows in proptest::collection::vec(0..u64::MAX, 0..1000),
            right_full_fragments in proptest::collection::vec(0..u32::MAX, 0..10),
            right_rows in proptest::collection::vec(0..u64::MAX, 0..1000),
        ) {
            let mut left = RowAddrTreeMap::default();
            for fragment in left_full_fragments.clone() {
                left.insert_fragment(fragment);
            }
            left.extend(left_rows.iter().copied());

            let mut right = RowAddrTreeMap::default();
            for fragment in right_full_fragments.clone() {
                right.insert_fragment(fragment);
            }
            right.extend(right_rows.iter().copied());

            let mut expected = RowAddrTreeMap::default();
            for fragment in &left_full_fragments {
                if right_full_fragments.contains(fragment) {
                    expected.insert_fragment(*fragment);
                }
            }

            let left_in_right = left_rows.iter().filter(|row| {
                right_rows.contains(row)
                    || right_full_fragments.contains(&((*row >> 32) as u32))
            });
            expected.extend(left_in_right);
            let right_in_left = right_rows.iter().filter(|row| {
                left_rows.contains(row)
                    || left_full_fragments.contains(&((*row >> 32) as u32))
            });
            expected.extend(right_in_left);

            let actual = left & right;
            prop_assert_eq!(expected, actual);
        }

        #[test]
        fn test_map_union(
            left_full_fragments in proptest::collection::vec(0..u32::MAX, 0..10),
            left_rows in proptest::collection::vec(0..u64::MAX, 0..1000),
            right_full_fragments in proptest::collection::vec(0..u32::MAX, 0..10),
            right_rows in proptest::collection::vec(0..u64::MAX, 0..1000),
        ) {
            let mut left = RowAddrTreeMap::default();
            for fragment in left_full_fragments.clone() {
                left.insert_fragment(fragment);
            }
            left.extend(left_rows.iter().copied());

            let mut right = RowAddrTreeMap::default();
            for fragment in right_full_fragments.clone() {
                right.insert_fragment(fragment);
            }
            right.extend(right_rows.iter().copied());

            let mut expected = RowAddrTreeMap::default();
            for fragment in left_full_fragments {
                expected.insert_fragment(fragment);
            }
            for fragment in right_full_fragments {
                expected.insert_fragment(fragment);
            }

            let combined_rows = left_rows.iter().chain(right_rows.iter());
            expected.extend(combined_rows);

            let actual = left | right;
            for actual_key_val in actual.as_map() {
                proptest::prop_assert!(expected.as_map().contains_key(actual_key_val.0));
                let expected_val = expected.as_map().get(actual_key_val.0).unwrap();
                prop_assert_eq!(
                    actual_key_val.1,
                    expected_val,
                    "error on key {}",
                    actual_key_val.0
                );
            }
            prop_assert_eq!(expected, actual);
        }

        #[test]
        fn test_map_subassign_rows(
            left_full_fragments in proptest::collection::vec(0..u32::MAX, 0..10),
            left_rows in proptest::collection::vec(0..u64::MAX, 0..1000),
            right_rows in proptest::collection::vec(0..u64::MAX, 0..1000),
        ) {
            let mut left = RowAddrTreeMap::default();
            for fragment in left_full_fragments {
                left.insert_fragment(fragment);
            }
            left.extend(left_rows.iter().copied());

            let mut right = RowAddrTreeMap::default();
            right.extend(right_rows.iter().copied());

            let mut expected = left.clone();
            for row in right_rows {
                expected.remove(row);
            }

            left -= &right;
            prop_assert_eq!(expected, left);
        }

        #[test]
        fn test_map_subassign_frags(
            left_full_fragments in proptest::collection::vec(0..u32::MAX, 0..10),
            right_full_fragments in proptest::collection::vec(0..u32::MAX, 0..10),
            left_rows in proptest::collection::vec(0..u64::MAX, 0..1000),
        ) {
            let mut left = RowAddrTreeMap::default();
            for fragment in left_full_fragments {
                left.insert_fragment(fragment);
            }
            left.extend(left_rows.iter().copied());

            let mut right = RowAddrTreeMap::default();
            for fragment in right_full_fragments.clone() {
                right.insert_fragment(fragment);
            }

            let mut expected = left.clone();
            for fragment in right_full_fragments {
                expected.inner_mut().remove(&fragment);
            }

            left -= &right;
            prop_assert_eq!(expected, left);
        }

        #[test]
        fn test_from_sorted_iter(
            mut rows in proptest::collection::vec(0..u64::MAX, 0..1000)
        ) {
            rows.sort();
            let num_rows = rows.len();
            let mask = RowAddrTreeMap::from_sorted_iter(rows).unwrap();
            prop_assert_eq!(mask.len(), Some(num_rows as u64));
        }


    }

    #[test]
    fn test_row_addr_selection_deep_size_of() {
        use lance_core::deepsize::DeepSizeOf;

        // Test Full variant - should have minimal size (just the enum discriminant)
        let full = RowAddrSelection::Full;
        let full_size = full.deep_size_of();
        // Full variant has no heap allocations beyond the enum itself
        assert!(full_size < 100); // Small sanity check

        // Test Partial variant - should include bitmap size
        let mut bitmap = RoaringBitmap::new();
        bitmap.insert_range(0..100);
        let partial = RowAddrSelection::Partial(bitmap.clone());
        let partial_size = partial.deep_size_of();
        // Partial variant should be larger due to bitmap
        assert!(partial_size >= bitmap.serialized_size());
    }

    #[test]
    fn test_row_addr_selection_union_all_with_full() {
        let full = RowAddrSelection::Full;
        let partial = RowAddrSelection::Partial(RoaringBitmap::from_iter(&[1, 2, 3]));

        assert!(matches!(
            RowAddrSelection::union_all(&[&full, &partial]),
            RowAddrSelection::Full
        ));

        let partial2 = RowAddrSelection::Partial(RoaringBitmap::from_iter(&[4, 5, 6]));
        let RowAddrSelection::Partial(bitmap) = RowAddrSelection::union_all(&[&partial, &partial2])
        else {
            panic!("Expected Partial");
        };
        assert!(bitmap.contains(1) && bitmap.contains(4));
    }

    #[test]
    fn test_insert_range_unbounded_start() {
        let mut map = RowAddrTreeMap::default();

        // Test exclusive start bound
        let count = map.insert_range((std::ops::Bound::Excluded(5), std::ops::Bound::Included(10)));
        assert_eq!(count, 5); // 6, 7, 8, 9, 10
        assert!(!map.contains(5));
        assert!(map.contains(6));
        assert!(map.contains(10));

        // Test unbounded end
        let mut map2 = RowAddrTreeMap::default();
        let count = map2.insert_range(0..5);
        assert_eq!(count, 5);
        assert!(map2.contains(0));
        assert!(map2.contains(4));
        assert!(!map2.contains(5));
    }

    #[test]
    fn test_remove_from_full_fragment() {
        let mut map = RowAddrTreeMap::default();
        map.insert_fragment(0);

        // Verify it's a full fragment - get_fragment_bitmap returns None for Full
        for id in [0, 100, u32::MAX as u64] {
            assert!(map.contains(id));
        }
        assert!(map.get_fragment_bitmap(0).is_none());

        // Remove a value from the full fragment
        assert!(map.remove(50));

        // Now it should be partial (a full RoaringBitmap minus one value)
        assert!(map.contains(0) && !map.contains(50) && map.contains(100));
        assert!(map.get_fragment_bitmap(0).is_some());
    }

    #[test]
    fn test_retain_fragments() {
        let mut map = RowAddrTreeMap::default();
        map.insert(0); // fragment 0
        map.insert(1 << 32 | 5); // fragment 1
        map.insert(2 << 32 | 10); // fragment 2
        map.insert_fragment(3); // fragment 3

        map.retain_fragments([0, 2]);

        assert!(map.contains(0) && map.contains(2 << 32 | 10));
        assert!(!map.contains(1 << 32 | 5) && !map.contains(3 << 32));
    }

    #[test]
    fn test_bitor_assign_full_fragment() {
        let addr = |fragment, offset| u64::from(RowAddress::new_from_parts(fragment, offset));
        let mut left = rows(&[addr(1, 1), addr(2, 1)]);
        left.insert_fragment(0);
        left.insert_fragment(3);
        left.insert_bitmap(6, RoaringBitmap::new());

        let mut right = rows(&[addr(0, 5), addr(2, 1), addr(2, 2), addr(4, 1)]);
        right.insert_fragment(1);
        right.insert_fragment(3);
        right.insert_fragment(5);
        right.insert_bitmap(7, RoaringBitmap::new());

        // Cover Full/Partial in both directions, Full/Full, overlapping
        // partials, disjoint fragments, and empty partial bitmaps.
        let mut expected = rows(&[addr(2, 1), addr(2, 2), addr(4, 1)]);
        for fragment in [0, 1, 3, 5] {
            expected.insert_fragment(fragment);
        }
        for fragment in [6, 7] {
            expected.insert_bitmap(fragment, RoaringBitmap::new());
        }

        let mut borrowed = left.clone();
        borrowed |= &right;
        assert_eq!(borrowed, expected);

        let mut owned = left.clone();
        owned |= right.clone();
        assert_eq!(owned, expected);
        assert_eq!(left.clone() | &right, expected);
        assert_eq!(left.clone() | right.clone(), expected);

        assert_eq!(left.clone() | RowAddrTreeMap::new(), left);
        assert_eq!(RowAddrTreeMap::new() | right.clone(), right);
        assert_eq!(left.clone() | left.clone(), left);
    }

    #[test]
    fn test_bitand_assign_full_fragments() {
        // Test BitAndAssign when both have Full for same fragment
        let mut map1 = RowAddrTreeMap::default();
        map1.insert_fragment(0);
        let mut map2 = RowAddrTreeMap::default();
        map2.insert_fragment(0);

        map1 &= &map2;
        // Full & Full = Full
        assert!(map1.contains(0) && map1.contains(100));

        // Test BitAndAssign when LHS Full, RHS Partial
        let mut map3 = RowAddrTreeMap::default();
        map3.insert_fragment(0);
        let mut map4 = RowAddrTreeMap::default();
        map4.insert(5);
        map4.insert(10);

        map3 &= &map4;
        // Full & Partial([5,10]) = Partial([5,10])
        assert!(map3.contains(5) && map3.contains(10));
        assert!(!map3.contains(0) && !map3.contains(100));

        // Test that empty intersection results in removal
        let mut map5 = RowAddrTreeMap::default();
        map5.insert(5);
        let mut map6 = RowAddrTreeMap::default();
        map6.insert(10);

        map5 &= &map6;
        assert!(map5.is_empty());
    }

    #[test]
    fn test_sub_assign_with_full_fragments() {
        // Test SubAssign when LHS is Full and RHS is Partial
        let mut map1 = RowAddrTreeMap::default();
        map1.insert_fragment(0);
        let mut map2 = RowAddrTreeMap::default();
        map2.insert(5);
        map2.insert(10);

        map1 -= &map2;
        // Full - Partial([5,10]) = Full minus those values
        assert!(map1.contains(0) && map1.contains(100));
        assert!(!map1.contains(5) && !map1.contains(10));

        // Test SubAssign when both are Full for same fragment
        let mut map3 = RowAddrTreeMap::default();
        map3.insert_fragment(0);
        let mut map4 = RowAddrTreeMap::default();
        map4.insert_fragment(0);

        map3 -= &map4;
        // Full - Full = empty
        assert!(map3.is_empty());

        // Test SubAssign when LHS is Partial and RHS is Full
        let mut map5 = RowAddrTreeMap::default();
        map5.insert(5);
        map5.insert(10);
        let mut map6 = RowAddrTreeMap::default();
        map6.insert_fragment(0);

        map5 -= &map6;
        // Partial - Full = empty
        assert!(map5.is_empty());
    }

    #[test]
    fn test_from_iterator_with_full_fragment() {
        // Test that inserting into a full fragment is a no-op
        let mut map = RowAddrTreeMap::default();
        map.insert_fragment(0);

        // Extend with values that would go into fragment 0
        map.extend([5u64, 10, 100].iter());

        // Should still be full fragment
        for id in [0, 5, 10, 100, u32::MAX as u64] {
            assert!(map.contains(id));
        }
    }

    #[test]
    fn test_insert_range_excluded_end() {
        // Test excluded end bound (line 391-393)
        let mut map = RowAddrTreeMap::default();
        // Using RangeFrom with small range won't hit the unbounded case
        // Instead test Bound::Excluded for end
        let count = map.insert_range((std::ops::Bound::Included(5), std::ops::Bound::Excluded(10)));
        assert_eq!(count, 5); // 5, 6, 7, 8, 9
        assert!(map.contains(5));
        assert!(map.contains(9));
        assert!(!map.contains(10));
    }

    #[test]
    fn test_bitand_assign_owned() {
        // Test BitAndAssign<Self> (owned, not reference)
        let mut map1 = RowAddrTreeMap::default();
        map1.insert(5);
        map1.insert(10);

        // Using owned rhs (not reference)
        map1 &= rows(&[5, 15]);

        assert!(map1.contains(5));
        assert!(!map1.contains(10) && !map1.contains(15));
    }

    #[test]
    fn test_from_iter_with_full_fragment() {
        // When we collect into RowAddrTreeMap, it should handle duplicates
        let map: RowAddrTreeMap = vec![5u64, 10, 100].into_iter().collect();
        assert!(map.contains(5) && map.contains(10));

        // Test that extending a map with full fragment ignores new values
        let mut map = RowAddrTreeMap::default();
        map.insert_fragment(0);
        for val in [5, 10, 100] {
            map.insert(val); // This should be no-op since fragment is full
        }
        // Still full fragment
        for id in [0, 5, u32::MAX as u64] {
            assert!(map.contains(id));
        }
    }

    // ============================================================================
    // Tests for bitmap_to_ranges / ranges_to_bitmap
    // ============================================================================

    #[test]
    fn test_bitmap_to_ranges_empty() {
        let bm = RoaringBitmap::new();
        assert!(bitmap_to_ranges(&bm).is_empty());
    }

    #[test]
    fn test_bitmap_to_ranges_single() {
        let bm = RoaringBitmap::from_iter([5]);
        assert_eq!(bitmap_to_ranges(&bm), vec![5..6]);
    }

    #[test]
    fn test_bitmap_to_ranges_contiguous() {
        let mut bm = RoaringBitmap::new();
        bm.insert_range(10..20);
        assert_eq!(bitmap_to_ranges(&bm), vec![10..20]);
    }

    #[test]
    fn test_bitmap_to_ranges_multiple() {
        let mut bm = RoaringBitmap::new();
        bm.insert_range(0..3);
        bm.insert_range(10..15);
        bm.insert(100);
        assert_eq!(bitmap_to_ranges(&bm), vec![0..3, 10..15, 100..101]);
    }

    #[test]
    fn test_ranges_to_bitmap_empty() {
        let bm = ranges_to_bitmap(&[], true);
        assert!(bm.is_empty());
    }

    #[test]
    fn test_ranges_to_bitmap_sorted_short_ranges() {
        // avg len = 1, uses from_sorted_iter path
        let ranges = vec![0..1, 5..6, 10..11];
        let bm = ranges_to_bitmap(&ranges, true);
        assert!(bm.contains(0) && bm.contains(5) && bm.contains(10));
        assert_eq!(bm.len(), 3);
    }

    #[test]
    fn test_ranges_to_bitmap_sorted_long_ranges() {
        // avg len = 100, uses insert_range path
        let ranges = vec![0..100, 200..300];
        let bm = ranges_to_bitmap(&ranges, true);
        assert_eq!(bm.len(), 200);
        assert!(bm.contains(0) && bm.contains(99));
        assert!(!bm.contains(100));
        assert!(bm.contains(200) && bm.contains(299));
    }

    #[test]
    fn test_ranges_to_bitmap_unsorted() {
        let ranges = vec![200..300, 0..100];
        let bm = ranges_to_bitmap(&ranges, false);
        assert_eq!(bm.len(), 200);
        assert!(bm.contains(0) && bm.contains(250));
    }

    #[test]
    fn test_bitmap_ranges_roundtrip() {
        let mut original = RoaringBitmap::new();
        original.insert_range(0..50);
        original.insert_range(100..200);
        original.insert(500);
        original.insert_range(1000..1010);

        let ranges = bitmap_to_ranges(&original);
        let reconstructed = ranges_to_bitmap(&ranges, true);
        assert_eq!(original, reconstructed);
    }

    // ============================================================================
    // Tests for RowIdSet
    // ============================================================================

    fn row_ids(ids: &[u64]) -> RowIdSet {
        let mut set = RowIdSet::new();
        for &id in ids {
            set.inner.insert(id);
        }
        set
    }

    #[test]
    fn test_row_id_set_construction() {
        let set = RowIdSet::new();
        assert!(set.is_empty());
        assert_eq!(set.len(), Some(0));

        let set = row_ids(&[10, 20, 30]);
        assert!(!set.is_empty());
        assert_eq!(set.len(), Some(3));
        assert!(set.contains(10));
        assert!(set.contains(20));
        assert!(set.contains(30));
        assert!(!set.contains(15));
    }

    #[test]
    fn test_row_id_set_remove() {
        let mut set = row_ids(&[10, 20, 30]);

        assert!(!set.remove(15)); // Not present
        assert_eq!(set.len(), Some(3));

        assert!(set.remove(20)); // Present
        assert_eq!(set.len(), Some(2));
        assert!(!set.contains(20));
        assert!(set.contains(10));
        assert!(set.contains(30));

        assert!(!set.remove(20)); // Already removed
    }

    #[test]
    fn test_row_id_set_union() {
        let set1 = row_ids(&[10, 20, 30]);
        let set2 = row_ids(&[20, 30, 40]);

        let result = set1.union(&set2);
        assert_eq!(result.len(), Some(4));
        for id in [10, 20, 30, 40] {
            assert!(result.contains(id));
        }
    }

    #[test]
    fn test_row_id_set_difference() {
        let set1 = row_ids(&[10, 20, 30, 40]);
        let set2 = row_ids(&[20, 40]);

        let result = set1.difference(&set2);
        assert_eq!(result.len(), Some(2));
        assert!(result.contains(10));
        assert!(result.contains(30));
        assert!(!result.contains(20));
        assert!(!result.contains(40));
    }

    #[test]
    fn test_row_id_set_union_all() {
        let set1 = row_ids(&[10, 20]);
        let set2 = row_ids(&[20, 30]);
        let set3 = row_ids(&[30, 40]);

        let result = RowIdSet::union_all(&[&set1, &set2, &set3]);
        assert_eq!(result.len(), Some(4));
        for id in [10, 20, 30, 40] {
            assert!(result.contains(id));
        }

        // Empty slice should return empty set
        let result = RowIdSet::union_all(&[]);
        assert!(result.is_empty());
    }

    #[test]
    fn test_row_id_set_iter() {
        let set = row_ids(&[10, 20, 30]);
        let collected: Vec<u64> = set.iter().collect();
        assert_eq!(collected, vec![10, 20, 30]);

        let empty = RowIdSet::new();
        assert_eq!(empty.iter().count(), 0);
    }

    #[test]
    fn test_row_id_set_from_sorted_iter() {
        // Valid sorted input
        let set = RowIdSet::from_sorted_iter([10, 20, 30, 40]).unwrap();
        assert_eq!(set.len(), Some(4));
        for id in [10, 20, 30, 40] {
            assert!(set.contains(id));
        }

        // Empty iterator
        let set = RowIdSet::from_sorted_iter(std::iter::empty()).unwrap();
        assert!(set.is_empty());

        // Single element
        let set = RowIdSet::from_sorted_iter([42]).unwrap();
        assert_eq!(set.len(), Some(1));
        assert!(set.contains(42));
    }

    #[test]
    fn test_row_id_set_from_sorted_iter_unsorted() {
        // Non-sorted input should return error
        let result = RowIdSet::from_sorted_iter([30, 10, 20]);
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("non-sorted"));
    }

    #[test]
    fn test_row_id_set_large_values() {
        // Test with large u64 values
        let large_ids = [u64::MAX - 10, u64::MAX - 5, u64::MAX - 1];
        let set = row_ids(&large_ids);

        for &id in &large_ids {
            assert!(set.contains(id));
        }
        assert!(!set.contains(u64::MAX));
        assert_eq!(set.len(), Some(3));
    }

    // ============================================================================
    // Tests for RowIdMask
    // ============================================================================

    fn assert_row_id_mask_selects(mask: &RowIdMask, selected: &[u64], not_selected: &[u64]) {
        for &id in selected {
            assert!(mask.selected(id), "Expected row id {} to be selected", id);
        }
        for &id in not_selected {
            assert!(
                !mask.selected(id),
                "Expected row id {} to NOT be selected",
                id
            );
        }
    }

    #[test]
    fn test_row_id_mask_construction() {
        let full_mask = RowIdMask::all_rows();
        assert_eq!(full_mask.max_len(), None);
        assert_row_id_mask_selects(&full_mask, &[0, 1, 100, u64::MAX - 1], &[]);

        let empty_mask = RowIdMask::allow_nothing();
        assert_eq!(empty_mask.max_len(), Some(0));
        assert_row_id_mask_selects(&empty_mask, &[], &[0, 1, 100]);

        let allow_list = RowIdMask::from_allowed(row_ids(&[10, 20, 30]));
        assert_eq!(allow_list.max_len(), Some(3));
        assert_row_id_mask_selects(&allow_list, &[10, 20, 30], &[0, 15, 25, 40]);

        let block_list = RowIdMask::from_block(row_ids(&[10, 20, 30]));
        assert_eq!(block_list.max_len(), None);
        assert_row_id_mask_selects(&block_list, &[0, 15, 25, 40], &[10, 20, 30]);
    }

    #[test]
    fn test_row_id_mask_selected_indices() {
        // Allow list
        let mask = RowIdMask::from_allowed(row_ids(&[10, 20, 40]));
        assert!(mask.selected_indices(std::iter::empty()).is_empty());
        assert_eq!(mask.selected_indices([25, 20, 14, 10].iter()), &[1, 3]);

        // Block list
        let mask = RowIdMask::from_block(row_ids(&[10, 20, 40]));
        assert!(mask.selected_indices(std::iter::empty()).is_empty());
        assert_eq!(mask.selected_indices([25, 20, 14, 10].iter()), &[0, 2]);
    }

    #[test]
    fn test_row_id_mask_also_allow() {
        // Allow list
        let mask = RowIdMask::from_allowed(row_ids(&[10, 20]));
        let new_mask = mask.also_allow(row_ids(&[20, 30, 40]));
        assert_eq!(
            new_mask,
            RowIdMask::from_allowed(row_ids(&[10, 20, 30, 40]))
        );

        // Block list
        let mask = RowIdMask::from_block(row_ids(&[10, 20, 30]));
        let new_mask = mask.also_allow(row_ids(&[20, 40]));
        assert_eq!(new_mask, RowIdMask::from_block(row_ids(&[10, 30])));
    }

    #[test]
    fn test_row_id_mask_also_block() {
        // Allow list
        let mask = RowIdMask::from_allowed(row_ids(&[10, 20, 30]));
        let new_mask = mask.also_block(row_ids(&[20, 40]));
        assert_eq!(new_mask, RowIdMask::from_allowed(row_ids(&[10, 30])));

        // Block list
        let mask = RowIdMask::from_block(row_ids(&[10, 20]));
        let new_mask = mask.also_block(row_ids(&[20, 30, 40]));
        assert_eq!(new_mask, RowIdMask::from_block(row_ids(&[10, 20, 30, 40])));
    }

    #[test]
    fn test_row_id_mask_iter_ids() {
        // Allow list
        let mask = RowIdMask::from_allowed(row_ids(&[10, 20, 30]));
        let ids: Vec<u64> = mask.iter_ids().unwrap().collect();
        assert_eq!(ids, vec![10, 20, 30]);

        // Empty allow list
        let mask = RowIdMask::allow_nothing();
        let iter = mask.iter_ids();
        assert!(iter.is_some());
        assert_eq!(iter.unwrap().count(), 0);

        // Block list
        let mask = RowIdMask::from_block(row_ids(&[10, 20, 30]));
        assert!(mask.iter_ids().is_none());
    }

    #[test]
    fn test_row_id_mask_default() {
        let mask = RowIdMask::default();
        // Default should be BlockList with empty set (all rows allowed)
        assert_row_id_mask_selects(&mask, &[0, 1, 100, 1000], &[]);
        assert_eq!(mask.max_len(), None);
    }

    #[test]
    fn test_row_id_mask_ops() {
        let mask = RowIdMask::default();
        assert_row_id_mask_selects(&mask, &[1, 5, 100], &[]);

        let block_list = mask.also_block(row_ids(&[0, 5, 15]));
        assert_row_id_mask_selects(&block_list, &[1, 100], &[5]);

        let allow_list = RowIdMask::from_allowed(row_ids(&[0, 2, 5]));
        assert_row_id_mask_selects(&allow_list, &[5], &[1, 100]);
    }

    #[test]
    fn test_row_id_mask_combined_ops() {
        // Test combining allow and block operations
        let mask = RowIdMask::from_allowed(row_ids(&[10, 20, 30, 40, 50]));
        let mask = mask.also_block(row_ids(&[20, 40]));
        assert_row_id_mask_selects(&mask, &[10, 30, 50], &[20, 40]);

        let mask = mask.also_allow(row_ids(&[20, 60]));
        assert_row_id_mask_selects(&mask, &[10, 20, 30, 50, 60], &[40]);
    }

    #[test]
    fn test_row_id_mask_with_large_values() {
        let large_ids = [u64::MAX - 10, u64::MAX - 5, u64::MAX - 1];

        // Allow list with large values
        let mask = RowIdMask::from_allowed(row_ids(&large_ids));
        for &id in &large_ids {
            assert!(mask.selected(id));
        }
        assert!(!mask.selected(u64::MAX));
        assert!(!mask.selected(0));

        // Block list with large values
        let mask = RowIdMask::from_block(row_ids(&large_ids));
        for &id in &large_ids {
            assert!(!mask.selected(id));
        }
        assert!(mask.selected(u64::MAX));
        assert!(mask.selected(0));
    }

    proptest::proptest! {
        #[test]
        fn test_row_id_set_from_sorted_iter_proptest(
            mut row_ids in proptest::collection::vec(0..u64::MAX, 0..1000)
        ) {
            row_ids.sort();
            row_ids.dedup();
            let num_rows = row_ids.len();
            let set = RowIdSet::from_sorted_iter(row_ids.clone()).unwrap();
            prop_assert_eq!(set.len(), Some(num_rows as u64));
            for id in row_ids {
                prop_assert!(set.contains(id));
            }
        }

        #[test]
        fn test_row_id_set_union_proptest(
            ids1 in proptest::collection::vec(0..u64::MAX, 0..500),
            ids2 in proptest::collection::vec(0..u64::MAX, 0..500),
        ) {
            let set1 = row_ids(&ids1);
            let set2 = row_ids(&ids2);

            let result = set1.union(&set2);

            // All ids from both sets should be in result
            for id in ids1.iter().chain(ids2.iter()) {
                prop_assert!(result.contains(*id));
            }

            // Result size should be union size
            let expected_size = ids1.iter().chain(ids2.iter()).collect::<std::collections::HashSet<_>>().len();
            prop_assert_eq!(result.len(), Some(expected_size as u64));
        }

        #[test]
        fn test_row_id_set_difference_proptest(
            ids1 in proptest::collection::vec(0..u64::MAX, 0..500),
            ids2 in proptest::collection::vec(0..u64::MAX, 0..500),
        ) {
            let set1 = row_ids(&ids1);
            let set2 = row_ids(&ids2);

            let result = set1.difference(&set2);

            // Items in ids1 but not in ids2 should be in result
            for id in &ids1 {
                if !ids2.contains(id) {
                    prop_assert!(result.contains(*id));
                } else {
                    prop_assert!(!result.contains(*id));
                }
            }
        }

        #[test]
        fn test_row_id_mask_allow_block_proptest(
            allow_ids in proptest::collection::vec(0..10000u64, 0..100),
            block_ids in proptest::collection::vec(0..10000u64, 0..100),
            test_ids in proptest::collection::vec(0..10000u64, 0..50),
        ) {
            let mask = RowIdMask::from_allowed(row_ids(&allow_ids))
                .also_block(row_ids(&block_ids));

            for id in test_ids {
                let expected = allow_ids.contains(&id) && !block_ids.contains(&id);
                prop_assert_eq!(mask.selected(id), expected);
            }
        }
    }

    fn assert_producer_bitmap_matches_insert(offsets: Vec<u32>) {
        let expected: RoaringBitmap = offsets.iter().copied().collect();
        let actual = bitmap_from_offsets(offsets.clone(), offsets.is_sorted());
        assert_eq!(actual, expected);
        let mut actual_bytes = Vec::new();
        let mut expected_bytes = Vec::new();
        actual.serialize_into(&mut actual_bytes).unwrap();
        expected.serialize_into(&mut expected_bytes).unwrap();
        assert_eq!(actual_bytes, expected_bytes);
        assert_eq!(
            RoaringBitmap::deserialize_from(actual_bytes.as_slice()).unwrap(),
            expected
        );
    }

    #[test]
    fn producer_word_padding_boundary() {
        for max in [
            u32::MAX - 128,
            u32::MAX - 64,
            u32::MAX - 63,
            u32::MAX - 1,
            u32::MAX,
        ] {
            let words = u64::from(max) / 64 + 1;
            let length_fits = u32::try_from(words * 8).unwrap().checked_mul(8).is_some();
            assert_eq!(
                use_sorted_offsets(max, usize::try_from(words).unwrap()),
                !length_fits
            );
        }
    }

    #[test]
    fn producer_sparse_and_edge_offsets() {
        for offsets in [
            vec![],
            vec![3_000_000_000, 7, 1_000_000, 7],
            vec![9_000_000, 3, 1_000_000],
            vec![64, 0],
            (u32::MAX - 100..=u32::MAX).rev().collect(),
        ] {
            assert_producer_bitmap_matches_insert(offsets);
        }
    }

    #[test]
    fn producer_array_bitset_serialization() {
        for count in [255_u32, 256, 257, 4095, 4096, 4097, 65536] {
            for is_reversed in [false, true] {
                for has_duplicates in [false, true] {
                    let mut offsets = (0..count).collect::<Vec<u32>>();
                    if is_reversed {
                        offsets.reverse();
                    }
                    if has_duplicates {
                        offsets.extend(offsets.clone());
                    }
                    assert_producer_bitmap_matches_insert(offsets);
                }
            }
        }
    }

    #[test]
    fn producer_mixed_containers_serialization() {
        let mut offsets = (0..4095_u32)
            .map(|i| i * 16)
            .chain((0..4096_u32).map(|i| 65536 + i * 16))
            .chain((0..4097_u32).map(|i| 2 * 65536 + i * 15))
            .chain((0..65536_u32).map(|i| 3 * 65536 + i))
            .chain((0..4096_u32).map(|i| 5 * 65536 + i))
            .collect::<Vec<_>>();
        offsets.reverse();
        assert_producer_bitmap_matches_insert(offsets);
    }

    #[test]
    fn producer_sorted_runs_interleaved_dense_fragments() {
        let address = |fragment, offset| u64::from(RowAddress::new_from_parts(fragment, offset));
        let mut runs = (0..7_u32)
            .map(|page| {
                [0, 3, u32::MAX]
                    .into_iter()
                    .flat_map(|fragment| {
                        (page..12000)
                            .step_by(7)
                            .map(move |offset| address(fragment, offset))
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        runs.push(vec![address(3, 7), address(u32::MAX, u32::MAX)]);
        runs.push(vec![]);
        let actual = RowAddrTreeMap::from_sorted_runs(runs.iter().map(Vec::as_slice));
        let expected: RowAddrTreeMap = runs.iter().flatten().copied().collect();
        assert_eq!(actual, expected);
    }

    #[test]
    fn test_cow_clone_isolation_and_no_op_sharing() {
        let mut original = RowAddrTreeMap::new();
        assert!(!original.is_shared());
        assert!(!original.clone().into_shared().is_shared());
        for frag in 0..4u32 {
            let base = (u64::from(frag)) << 32;
            original.insert_range(base..base + 100);
        }
        original.insert_fragment(10);
        assert!(!original.is_shared());
        let original = original.into_shared();
        assert!(original.is_shared());
        let snapshot = RowAddrTreeMap::deserialize_from(
            {
                let mut buf = Vec::new();
                original.serialize_into(&mut buf).unwrap();
                buf
            }
            .as_slice(),
        )
        .unwrap();

        // Clone shares storage in O(1).
        let shared = original.clone();
        assert!(original.ptr_eq(&shared));

        // Read-only / no-op mutations must not trigger a copy.
        let mut noop = original.clone();
        assert!(!noop.insert(5));
        assert!(noop.ptr_eq(&original));
        assert!(!noop.remove((5u64 << 32) | 1));
        assert!(noop.ptr_eq(&original));
        noop.retain_fragments([0, 1, 2, 3, 10, 99]);
        assert!(noop.ptr_eq(&original));
        noop -= &RowAddrTreeMap::new();
        assert!(noop.ptr_eq(&original));
        let disjoint = RowAddrTreeMap::from_iter([(99u64 << 32) | 1, (100u64 << 32) | 2]);
        noop -= &disjoint;
        assert!(noop.ptr_eq(&original));
        let diff_disjoint = original.difference(&disjoint);
        assert!(diff_disjoint.ptr_eq(&original));
        let mut empty_or = RowAddrTreeMap::new();
        empty_or |= &original;
        assert!(empty_or.ptr_eq(&original));
        empty_or |= &original;
        assert!(empty_or.ptr_eq(&original));
        let empty = RowAddrTreeMap::new();
        let single_union = RowAddrTreeMap::union_all(&[&empty, &original, &empty]);
        assert!(single_union.ptr_eq(&original));
        let self_inter = original.intersection(&shared);
        assert!(self_inter.ptr_eq(&original));
        let mut self_and = original.clone();
        self_and &= &shared;
        assert!(self_and.ptr_eq(&original));

        // Every mutating operation must leave `original` untouched.
        let mut m1 = original.clone();
        assert!(m1.insert((20u64 << 32) | 7));
        assert!(!m1.ptr_eq(&original));
        assert!(!original.contains((20u64 << 32) | 7));

        let mut m2 = original.clone();
        assert!(m2.remove(42));
        assert!(original.contains(42));
        assert!(!m2.contains(42));

        let mut m3 = original.clone();
        m3.insert_range((30u64 << 32)..((30u64 << 32) + 10));
        assert!(!original.contains(30u64 << 32));

        let mut m4 = original.clone();
        m4.insert_bitmap(40, RoaringBitmap::from_iter([1, 2, 3]));
        assert!(original.get(&40).is_none());

        let mut m5 = original.clone();
        m5.insert_fragment(41);
        assert!(original.get(&41).is_none());

        let mut m6 = original.clone();
        m6.retain_fragments([1, 3]);
        assert_eq!(m6.as_map().len(), 2);
        assert_eq!(original.as_map().len(), 5);

        let mut m7 = original.clone();
        m7.optimize();
        m7.optimize_for_lookup();
        assert_eq!(m7, original);

        let mut m8 = original.clone();
        m8 |= RowAddrTreeMap::from_iter([(50u64 << 32) | 9]);
        assert!(m8.contains((50u64 << 32) | 9));
        assert!(!original.contains((50u64 << 32) | 9));

        let small = RowAddrTreeMap::from_iter([10u64, 20, (10u64 << 32) | 3, (99u64 << 32) | 1]);
        let inter_owned = original.clone() & small.clone();
        let inter_ref = original.intersection(&small);
        assert_eq!(inter_owned, inter_ref);
        assert_eq!(inter_owned.len(), Some(3));

        let mut m9 = original.clone();
        m9 -= &small;
        assert!(!m9.contains(10));
        assert!(original.contains(10));

        let mut m10 = original.clone();
        m10.extend([(60u64 << 32) | 1]);
        assert!(!original.contains((60u64 << 32) | 1));

        let mut m11 = original.clone();
        m11.extend([RowAddrTreeMap::from_iter([(61u64 << 32) | 1])]);
        assert!(!original.contains((61u64 << 32) | 1));

        assert_eq!(original, snapshot);
    }

    #[test]
    fn test_cow_empty_partial_and_deepsize_semantics() {
        use lance_core::deepsize::{Context, DeepSizeOf};

        // Empty partial entries still obey existing intersection / subset / difference contracts.
        let mut with_empty = RowAddrTreeMap::new();
        with_empty.insert_bitmap(2, RoaringBitmap::new());
        with_empty.insert(5);
        let with_empty = with_empty.into_shared();
        let shared = with_empty.clone();

        let inter = with_empty.intersection(&shared);
        assert!(inter.get(&2).is_none());
        assert!(inter.contains(5));

        let mut only_empty = RowAddrTreeMap::new();
        only_empty.insert_bitmap(2, RoaringBitmap::new());
        let only_empty = only_empty.into_shared();
        assert!(only_empty.is_subset(&RowAddrTreeMap::new()));

        let mut sub_self = with_empty;
        sub_self -= &shared;
        assert!(sub_self.is_empty());
        assert!(!sub_self.is_shared());
        assert!(shared.contains(5));

        // DeepSizeOf accounts full heap bytes for an independent entry and
        // deduplicates aliased shared clones within the same traversal context.
        let map = RowAddrTreeMap::from_iter(0..10_000u64).into_shared();
        let standalone = map.deep_size_of();
        assert!(standalone > 100);
        let pair = (map.clone(), map);
        let mut ctx = Context::default();
        let combined = pair.deep_size_of_children(&mut ctx);
        assert_eq!(combined, standalone - std::mem::size_of::<RowAddrTreeMap>());
    }
}
