// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Physical posting sharing for a pure bulk conjunction.
//!
//! Logical `lead` slots stay in place for bounds, shallow positioning,
//! `score_order`, `term_index` and scoring. Deep decode and intersection run
//! only on one representative per proven posting source.

use smallvec::SmallVec;

use crate::scalar::inverted::PostingList;

use super::posting::PostingIterator;

/// Maps every logical clause onto a physical representative.
///
/// Built once per query. Queries whose clauses are already unique keep
/// `None` and stay on the original hot loops.
#[derive(Clone, Debug)]
pub(super) struct PostingReuse {
    logical_to_physical: SmallVec<[usize; 8]>,
    physical_rep: SmallVec<[usize; 8]>,
}

impl PostingReuse {
    /// Share clauses that come from the same partition posting source.
    ///
    /// Production loads one compressed list per `(token_id, position)`, so a
    /// repeated query token arrives as distinct iterators over cloned views of
    /// that list. Identity checks the partition `token_id`, the token text, the
    /// query-weight bits, and a constant-time payload view. Token id alone is
    /// not enough: tests can build two iterators with one id and two different
    /// lists. Distinct token ids return immediately.
    pub(super) fn detect(lead: &[Box<PostingIterator>]) -> Option<Self> {
        if lead.len() < 2 {
            return None;
        }
        if lead
            .iter()
            .any(|posting| !posting.is_compressed() || posting.has_grouped_terms())
        {
            return None;
        }
        if lead.iter().enumerate().all(|(index, posting)| {
            lead[..index]
                .iter()
                .all(|prior| prior.token_id != posting.token_id)
        }) {
            return None;
        }

        let mut logical_to_physical = SmallVec::with_capacity(lead.len());
        let mut physical_rep: SmallVec<[usize; 8]> = SmallVec::new();
        for (logical, posting) in lead.iter().enumerate() {
            let physical = physical_rep
                .iter()
                .position(|&rep| same_physical_source(posting, lead[rep].as_ref()));
            match physical {
                Some(physical) => logical_to_physical.push(physical),
                None => {
                    physical_rep.push(logical);
                    logical_to_physical.push(physical_rep.len() - 1);
                }
            }
        }
        if physical_rep.len() == lead.len() {
            None
        } else {
            Some(Self {
                logical_to_physical,
                physical_rep,
            })
        }
    }

    #[inline]
    pub(super) fn physical_count(&self) -> usize {
        self.physical_rep.len()
    }

    #[inline]
    pub(super) fn physical_of(&self, logical: usize) -> usize {
        self.logical_to_physical[logical]
    }

    #[inline]
    pub(super) fn representative(&self, logical: usize) -> usize {
        self.physical_rep[self.physical_of(logical)]
    }

    #[inline]
    pub(super) fn physical_rep(&self, physical: usize) -> usize {
        self.physical_rep[physical]
    }

    #[inline]
    pub(super) fn is_representative(&self, logical: usize) -> bool {
        self.representative(logical) == logical
    }
}

fn same_physical_source(left: &PostingIterator, right: &PostingIterator) -> bool {
    left.token_id == right.token_id
        && left.token() == right.token()
        && left.query_weight.to_bits() == right.query_weight.to_bits()
        && match (&left.list, &right.list) {
            (PostingList::Compressed(left), PostingList::Compressed(right)) => {
                left.shares_immutable_payload_with(right)
            }
            _ => false,
        }
}

/// Expand physical merge offsets to one offset per logical clause.
pub(super) fn replay_logical_offsets(
    physical_offs: &[u8],
    physical_count: usize,
    reuse: &PostingReuse,
    logical_count: usize,
    logical_offs: &mut Vec<u8>,
) {
    debug_assert!(physical_count > 0);
    debug_assert_eq!(physical_offs.len() % physical_count, 0);
    let rows = physical_offs.len() / physical_count;
    logical_offs.clear();
    logical_offs.reserve(rows * logical_count);
    for row in 0..rows {
        let physical = &physical_offs[row * physical_count..(row + 1) * physical_count];
        for logical in 0..logical_count {
            logical_offs.push(physical[reuse.physical_of(logical)]);
        }
    }
}
