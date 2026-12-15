// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use lance_select::{RowAddrSelection, RowAddrTreeMap, RowSetOps};

pub(super) const MAX_UNION_SCRATCH_BYTES: u64 = 32 * 1024 * 1024;
const MAX_GROUP_POSTINGS: usize = 32;
const CONTAINER_BYTES: u64 = 32 * 1024;
const FRAGMENT_BYTES: u64 = 1024;

/// Fold small groups with Roaring's multiway union. The range loader owns the
/// allowance and can always fold a posting without retaining it in a group.
pub(super) struct PostingUnion {
    postings: Vec<Arc<RowAddrTreeMap>>,
    charge: u64,
    allowance: u64,
}

impl PostingUnion {
    pub(super) fn new(allowance: u64) -> Self {
        Self {
            postings: Vec::new(),
            charge: 0,
            allowance,
        }
    }

    pub(super) fn push(&mut self, posting: Arc<RowAddrTreeMap>, result: &mut RowAddrTreeMap) {
        if self.allowance == 0 {
            *result |= posting.as_ref();
            return;
        }
        let charge = posting_charge(&posting);
        if self.postings.len() == MAX_GROUP_POSTINGS
            || self.charge.saturating_add(charge) > self.allowance
        {
            self.flush(result);
        }
        if charge > self.allowance {
            *result |= posting.as_ref();
            return;
        }
        self.charge = self.charge.saturating_add(charge);
        self.postings.push(posting);
    }

    pub(super) fn flush(&mut self, result: &mut RowAddrTreeMap) {
        match self.postings.as_slice() {
            [] => return,
            [posting] => *result |= posting.as_ref(),
            postings => {
                tracing::trace!(target: "lance::bitmap::posting_union", postings = postings.len(), bytes = self.charge);
                let maps: Vec<_> = postings.iter().map(Arc::as_ref).collect();
                *result |= RowAddrTreeMap::union_all(&maps);
            }
        }
        self.postings.clear();
        self.charge = 0;
    }
}

fn posting_charge(posting: &RowAddrTreeMap) -> u64 {
    // Allow for retained arrays and runs, dense-container promotion, and the
    // per-fragment maps and lists of references built by union_all.
    posting.iter().fold(
        (posting.serialized_size() as u64).saturating_mul(4),
        |bytes, (_, selection)| {
            let containers = match selection {
                RowAddrSelection::Partial(bitmap) => u64::from(bitmap.statistics().n_containers),
                RowAddrSelection::Full => 0,
            };
            bytes
                .saturating_add(FRAGMENT_BYTES)
                .saturating_add(CONTAINER_BYTES.saturating_mul(containers))
        },
    )
}

#[cfg(test)]
mod tests {
    use roaring::RoaringBitmap;

    use super::*;

    #[test]
    fn bounded_unions_flush_and_release_postings() {
        let mut run = RoaringBitmap::new();
        run.insert_range(10..5000);
        run.optimize();
        assert!(run.statistics().n_run_containers > 0);
        let mut run_posting = RowAddrTreeMap::default();
        run_posting.insert_bitmap(1, run);
        let run_posting = Arc::new(run_posting);

        let mut array_posting = RowAddrTreeMap::default();
        array_posting.insert((1u64 << 32) + 1);
        array_posting.insert(2);
        let array_posting = Arc::new(array_posting);
        let allowance = posting_charge(&run_posting) + posting_charge(&array_posting);

        let mut large = RowAddrTreeMap::default();
        for fragment in 10..100u64 {
            large.insert((fragment << 32) + 10);
        }
        let large = Arc::new(large);
        assert!(posting_charge(&large) > allowance);

        let mut union = PostingUnion::new(allowance);
        let mut result = RowAddrTreeMap::default();
        union.push(run_posting.clone(), &mut result);
        union.push(array_posting.clone(), &mut result);
        assert_eq!(union.postings.len(), 2);
        assert!(result.is_empty());
        union.push(large.clone(), &mut result);
        assert!(union.postings.is_empty());
        assert_eq!(Arc::strong_count(&run_posting), 1);
        assert_eq!(Arc::strong_count(&large), 1);

        let mut expected = (*run_posting).clone();
        expected |= array_posting.as_ref();
        expected |= large.as_ref();
        assert_eq!(result, expected);

        union.push(run_posting.clone(), &mut result);
        assert_eq!(Arc::strong_count(&run_posting), 2);
        drop(union);
        assert_eq!(Arc::strong_count(&run_posting), 1);
    }

    #[test]
    fn posting_count_caps_each_group() {
        let mut union = PostingUnion::new(MAX_UNION_SCRATCH_BYTES);
        let mut result = RowAddrTreeMap::default();
        let mut expected = RowAddrTreeMap::default();
        for row in 0..=MAX_GROUP_POSTINGS as u64 {
            let mut posting = RowAddrTreeMap::default();
            posting.insert(row);
            expected.insert(row);
            union.push(Arc::new(posting), &mut result);
        }
        assert_eq!(result.len(), Some(MAX_GROUP_POSTINGS as u64));
        assert_eq!(union.postings.len(), 1);
        union.flush(&mut result);
        assert_eq!(result, expected);
    }
}
