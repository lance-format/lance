// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Member split of a same-position group: in one conjunction window the group
//! stands only on documents of its essential members.

#[cfg(test)]
use std::sync::Arc;
#[cfg(test)]
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::scalar::inverted::scorer::Scorer;
use crate::scalar::inverted::wand::bounds::{
    next_up_f32, outward_f32_upper_bound, score_sum_upper_bound_factor,
};

use super::PostingIterator;

/// A group's member split for one conjunction window, as MaxScore splits
/// clauses (`maxscore.rs`): the group steps only over its essential members.
pub(in crate::scalar::inverted) struct MemberSplit {
    /// Last document of the conjunction window the split in force was taken for.
    up_to: u64,
    /// The essential members in the window, in member order.
    essential: Vec<usize>,
    /// The non-essential members, in member order.
    non_essential: Vec<usize>,
    /// Bounds and indices of the members in the window, sorted by the split.
    by_bound: Vec<(f32, usize)>,
    /// Whether the conjunction ruled the split out for the search.
    is_ruled_out: bool,
    /// Counts `Wand::seek` calls that find the group split.
    #[cfg(test)]
    seek_probe: Option<Arc<AtomicUsize>>,
}

impl MemberSplit {
    /// Each list holds at most one entry per member, so none grows and
    /// `retained_bytes` stays exact.
    pub(super) fn new(num_members: usize) -> Self {
        Self {
            up_to: 0,
            essential: Vec::with_capacity(num_members),
            non_essential: Vec::with_capacity(num_members),
            by_bound: Vec::with_capacity(num_members),
            is_ruled_out: false,
            #[cfg(test)]
            seek_probe: None,
        }
    }

    /// Heap bytes a group's boxed split holds while the group lives, charged
    /// to the group's reservation in `PostingIterator::with_memory`.
    pub(super) fn retained_bytes(&self) -> usize {
        size_of::<Self>()
            + (self.essential.capacity() + self.non_essential.capacity()) * size_of::<usize>()
            + self.by_bound.capacity() * size_of::<(f32, usize)>()
    }
}

impl PostingIterator {
    /// Rule the split out for the search unless `may_shorten` accepts the cost
    /// of the shortest member. Returns whether the group may be split.
    pub(in crate::scalar::inverted::wand) fn allow_member_split(
        &mut self,
        may_shorten: impl Fn(usize) -> bool,
    ) -> bool {
        let (Some(members), Some(split)) =
            (self.members.as_deref(), self.member_split.as_deref_mut())
        else {
            return false;
        };
        split.is_ruled_out = !members
            .iter()
            .map(Self::cost)
            .min()
            .is_some_and(may_shorten);
        !split.is_ruled_out
    }

    /// Whether this posting is a group the conjunction allows to split.
    #[inline]
    pub(in crate::scalar::inverted::wand) fn may_split_members(&self) -> bool {
        self.member_split
            .as_deref()
            .is_some_and(|split| !split.is_ruled_out)
    }

    /// Split a group's members for the window ending at `up_to`: the members
    /// of least bound become non-essential while `cannot_compete` rejects their
    /// summed bound. One member in the window stays essential. Returns whether
    /// the group is split.
    pub(in crate::scalar::inverted::wand) fn split_members<S: Scorer + ?Sized>(
        &mut self,
        scorer: &S,
        up_to: u64,
        cannot_compete: impl Fn(f32) -> bool,
    ) -> bool {
        debug_assert!(
            !self.has_non_essential_members,
            "a window's split ends before the next window is entered"
        );
        let is_in_window = |member: &Self| {
            member
                .current_doc_id()
                .is_some_and(|doc_id| doc_id <= up_to)
        };
        self.has_non_essential_members =
            self.split_members_in_window(scorer, up_to, is_in_window, cannot_compete);
        self.has_non_essential_members
    }

    /// The split of the members `is_in_window` counts, without putting it in
    /// force: the doc-at-a-time loop counts a member by its current document
    /// (`split_members`); the bulk AND path, which does not move the members'
    /// cursors, counts both and reads `split_essential_members`.
    pub(in crate::scalar::inverted::wand) fn split_members_in_window<S: Scorer + ?Sized>(
        &mut self,
        scorer: &S,
        up_to: u64,
        is_in_window: impl Fn(&Self) -> bool,
        cannot_compete: impl Fn(f32) -> bool,
    ) -> bool {
        let (Some(members), Some(split)) =
            (self.members.as_deref(), self.member_split.as_deref_mut())
        else {
            debug_assert!(false, "only a group holds a member split");
            return false;
        };
        debug_assert!(
            !split.is_ruled_out,
            "the conjunction splits only a group it allows to split"
        );
        debug_assert!(
            split.by_bound.capacity() >= members.len()
                && split.essential.capacity() >= members.len()
                && split.non_essential.capacity() >= members.len(),
            "a member split's lists hold one entry per member without growing"
        );
        split.by_bound.clear();
        for (index, member) in members.iter().enumerate() {
            if is_in_window(member) {
                split.by_bound.push((member.block_max_score(scorer), index));
            }
        }
        // One member in the window stays essential.
        if split.by_bound.len() < 2 {
            return false;
        }
        split
            .by_bound
            .sort_unstable_by(|lhs, rhs| lhs.0.total_cmp(&rhs.0).then(lhs.1.cmp(&rhs.1)));
        // `doc_max_score` sums the bounds of the members on a document in
        // member order, not in this one; one step up covers the difference.
        let non_essential_bound = |sum: f64, num_non_essential: usize| {
            next_up_f32(outward_f32_upper_bound(
                sum * score_sum_upper_bound_factor(num_non_essential),
            ))
        };
        // Stop at the first sum the rule lets compete and at the first bound
        // that is not finite and non-negative (`total_cmp` sorts `-NaN` first
        // and `NaN` last).
        let num_candidates = split.by_bound.len() - 1;
        let mut exact_sum = 0.0_f64;
        let mut num_non_essential = 0;
        for (bound, _) in &split.by_bound[..num_candidates] {
            if !(0.0..f32::INFINITY).contains(bound) {
                break;
            }
            let sum = exact_sum + f64::from(*bound);
            if !cannot_compete(non_essential_bound(sum, num_non_essential + 1)) {
                break;
            }
            exact_sum = sum;
            num_non_essential += 1;
        }
        if num_non_essential == 0 {
            return false;
        }
        // A member's bound holds only to the end of its block, and the split
        // rests on the non-essential members' bounds, so the window must end
        // within each of their blocks.
        if split.by_bound[..num_non_essential]
            .iter()
            .any(|&(_, index)| members[index].block_end_doc() < up_to)
        {
            return false;
        }
        let (non_essential, essential) = split.by_bound.split_at_mut(num_non_essential);
        non_essential.sort_unstable_by_key(|(_, index)| *index);
        essential.sort_unstable_by_key(|(_, index)| *index);
        split.non_essential.clear();
        split
            .non_essential
            .extend(non_essential.iter().map(|(_, index)| *index));
        split.essential.clear();
        split
            .essential
            .extend(essential.iter().map(|(_, index)| *index));
        split.up_to = up_to;
        true
    }

    /// The essential members of the last split taken, in member order.
    pub(in crate::scalar::inverted::wand) fn split_essential_members(&self) -> &[usize] {
        self.member_split
            .as_deref()
            .map_or(&[], |split| split.essential.as_slice())
    }

    /// `next_doc_id` of a split group: only the essential members move. Out of
    /// line, see `group_score`.
    #[inline(never)]
    pub(super) fn next_essential_doc_id(
        members: &mut [Self],
        split: &MemberSplit,
        has_non_essential_members: &mut bool,
        least_id: u64,
        is_vectorized_search_enabled: bool,
    ) -> Option<u64> {
        let up_to = split.up_to;
        let mut essential_doc_id: Option<u64> = None;
        for &index in &split.essential {
            let member = &mut members[index];
            if member
                .current_doc_id()
                .is_some_and(|doc_id| doc_id < least_id)
            {
                member.next_doc_id(least_id, is_vectorized_search_enabled);
            }
            if let Some(doc_id) = member.current_doc_id() {
                essential_doc_id = Some(essential_doc_id.map_or(doc_id, |least| least.min(doc_id)));
            }
        }
        if let Some(doc_id) = essential_doc_id
            && doc_id <= up_to
        {
            return Some(doc_id);
        }
        // No essential member is left in the window: the split ends and every
        // member moves past it, since any may be essential in the next window.
        *has_non_essential_members = false;
        let target = up_to
            .checked_add(1)
            .filter(|target| *target <= u64::from(u32::MAX))
            .map_or(least_id, |target| target.max(least_id));
        for member in members.iter_mut() {
            if member
                .current_doc_id()
                .is_some_and(|doc_id| doc_id < target)
            {
                member.next_doc_id(target, is_vectorized_search_enabled);
            }
        }
        members.iter().filter_map(Self::current_doc_id).min()
    }

    /// Bring a split group's non-essential members up to its current document,
    /// so every reader of the group sees each member on it.
    #[inline]
    pub(in crate::scalar::inverted::wand) fn catch_up_members(
        &mut self,
        is_vectorized_search_enabled: bool,
    ) {
        if self.has_non_essential_members {
            self.catch_up_non_essential_members(is_vectorized_search_enabled);
        }
    }

    /// End a group's split: its non-essential members come up to its current
    /// document and every member is essential again.
    #[inline]
    pub(in crate::scalar::inverted::wand) fn end_member_split(
        &mut self,
        is_vectorized_search_enabled: bool,
    ) {
        if self.has_non_essential_members {
            self.catch_up_non_essential_members(is_vectorized_search_enabled);
            self.has_non_essential_members = false;
        }
    }

    // Out of line, see `group_score`.
    #[inline(never)]
    fn catch_up_non_essential_members(&mut self, is_vectorized_search_enabled: bool) {
        let (Some(doc_id), Some(members), Some(split)) = (
            self.current_doc_id(),
            self.members.as_deref_mut(),
            self.member_split.as_deref(),
        ) else {
            debug_assert!(
                false,
                "only a split group on a document has members to bring up"
            );
            return;
        };
        for &index in &split.non_essential {
            let member = &mut members[index];
            if member
                .current_doc_id()
                .is_some_and(|member_doc_id| member_doc_id < doc_id)
            {
                member.next_doc_id(doc_id, is_vectorized_search_enabled);
            }
        }
    }

    /// The group without its split state, as if the conjunction ruled its
    /// split out: the oracle the member split is compared with.
    #[cfg(test)]
    pub(in crate::scalar::inverted) fn without_member_split(mut self) -> Self {
        self.member_split = None;
        self
    }

    /// Count in `probe` each `Wand::seek` that finds this group split.
    #[cfg(test)]
    pub(in crate::scalar::inverted) fn with_seek_probe(
        mut self,
        probe: Option<Arc<AtomicUsize>>,
    ) -> Self {
        if let Some(split) = self.member_split.as_deref_mut() {
            split.seek_probe = probe;
        }
        self
    }

    #[cfg(test)]
    pub(in crate::scalar::inverted::wand) fn count_seek_with_a_split(&self) {
        if let Some(probe) = self
            .member_split
            .as_deref()
            .filter(|_| self.has_non_essential_members)
            .and_then(|split| split.seek_probe.as_ref())
        {
            probe.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// The current document of each member of a group.
    #[cfg(test)]
    pub(in crate::scalar::inverted::wand) fn member_doc_ids(&self) -> Vec<Option<u64>> {
        self.members
            .as_deref()
            .unwrap_or_default()
            .iter()
            .map(Self::current_doc_id)
            .collect()
    }

    /// The essential and the non-essential members of a group split now.
    #[cfg(test)]
    pub(in crate::scalar::inverted::wand) fn member_split_lists(
        &self,
    ) -> Option<(&[usize], &[usize])> {
        self.member_split
            .as_deref()
            .filter(|_| self.has_non_essential_members)
            .map(|split| (split.essential.as_slice(), split.non_essential.as_slice()))
    }
}
