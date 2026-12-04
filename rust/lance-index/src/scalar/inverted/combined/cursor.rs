// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Per-term cross-column cursors for `combined_fields` and the posting sources
//! they are built from.

use hashbrown::HashMap as FastHashMap;
use std::sync::Arc;

use lance_select::RowAddrMask;

use super::super::documents::AddressKeyedDocuments;
use super::super::index::{PostingList, live_posting_rows};
use super::super::scorer::CombinedFieldsBM25Scorer;
use super::maxscore::term_upper_bound;

/// One query term's postings, merged across every target column/partition into
/// the shared row-id space.
///
/// Entries are unique row ids sorted ascending, each carrying the blended term
/// frequency `tf'(t, d) = Σ_f w_f · freq_f(t, d)`.
pub(super) struct CombinedTermPostings {
    pub(super) idf: f32,
    pub(super) postings: Vec<(u64, f32)>,
}

#[cfg(test)]
impl CombinedTermPostings {
    /// `tf'` for `row_id`, or 0 when the term does not occur in the document.
    #[inline]
    pub(super) fn tf_prime(&self, row_id: u64) -> f32 {
        match self.postings.binary_search_by_key(&row_id, |(id, _)| *id) {
            Ok(idx) => self.postings[idx].1,
            Err(_) => 0.0,
        }
    }
}

/// One query term as seen by
/// [`combined_maxscore`](super::maxscore::combined_maxscore): fully read
/// [`CombinedTermPostings`] plus a cursor. Essential terms are walked with
/// [`head`](Self::head) and [`consume`](Self::consume); non-essential ones are
/// read with [`probe`](Self::probe).
pub(super) struct MaterializedTerm {
    pub(super) postings: CombinedTermPostings,
    cursor: usize,
}

impl MaterializedTerm {
    pub(super) fn new(postings: CombinedTermPostings) -> Self {
        Self {
            postings,
            cursor: 0,
        }
    }

    /// See [`term_upper_bound`].
    #[inline]
    pub(super) fn upper_bound(&self) -> f32 {
        term_upper_bound(self.postings.idf)
    }

    /// The blended IDF `idf'(t)`.
    #[inline]
    pub(super) fn idf(&self) -> f32 {
        self.postings.idf
    }

    /// The smallest unconsumed row id, or `None` when exhausted.
    #[inline]
    pub(super) fn head(&self) -> Option<u64> {
        self.postings.postings.get(self.cursor).map(|(id, _)| *id)
    }

    /// `tf'` at [`head`](Self::head).
    #[inline]
    pub(super) fn head_tf(&self) -> f32 {
        self.postings
            .postings
            .get(self.cursor)
            .map(|(_, tf)| *tf)
            .unwrap_or(0.0)
    }

    /// Advance past `row_id`, which must be `head()`.
    #[inline]
    pub(super) fn consume(&mut self, row_id: u64) {
        if self.head() == Some(row_id) {
            self.cursor += 1;
        }
    }

    /// `tf'` at `target`, or 0 when absent.
    ///
    /// Monotonic callers (`combined_maxscore`) probe targets in strictly
    /// ascending order, so advancing `self.cursor` forward shrinks each
    /// subsequent binary search to the remaining suffix instead of scanning
    /// from index 0 every time.
    #[inline]
    pub(super) fn probe(&mut self, target: u64) -> f32 {
        let slice = &self.postings.postings[self.cursor..];
        if slice.is_empty() || target < slice[0].0 {
            return 0.0;
        }
        // Exponential gallop from `self.cursor` before binary searching the
        // small bracket, which is much faster than a full-slice binary search
        // when consecutive probes are nearby.
        let mut bound = 1usize;
        while bound < slice.len() && slice[bound].0 < target {
            bound <<= 1;
        }
        let lo = bound >> 1;
        let hi = (bound + 1).min(slice.len());
        match slice[lo..hi].binary_search_by_key(&target, |(id, _)| *id) {
            Ok(off) => {
                let idx = self.cursor + lo + off;
                self.cursor = idx + 1;
                self.postings.postings[idx].1
            }
            Err(off) => {
                self.cursor += lo + off;
                0.0
            }
        }
    }

    /// Advance `self.cursor` to the first entry `>= target`.
    #[inline]
    pub(super) fn advance(&mut self, target: u64) {
        let slice = &self.postings.postings[self.cursor..];
        if slice.is_empty() || slice[0].0 >= target {
            return;
        }
        let mut bound = 1usize;
        while bound < slice.len() && slice[bound].0 < target {
            bound <<= 1;
        }
        let lo = bound >> 1;
        let hi = (bound + 1).min(slice.len());
        let off = slice[lo..hi].partition_point(|(id, _)| *id < target);
        self.cursor += lo + off;
    }
}

/// A `(column, index, partition)` posting source loaded for one term.
pub(super) struct LoadedSource {
    pub(super) weight: f32,
    pub(super) docs: AddressKeyedDocuments,
    pub(super) is_legacy: bool,
    pub(super) posting: PostingList,
    /// The query mask restricted to the rows the segment may report.
    pub(super) mask: Arc<RowAddrMask>,
}

/// Merge every source's postings for `term` into the shared row-id space,
/// accumulating `tf'` in the canonical order.
pub(super) fn build_materialized_term(
    term: &str,
    sources: Vec<LoadedSource>,
    scorer: &CombinedFieldsBM25Scorer,
) -> MaterializedTerm {
    let estimated_cap: usize = sources.iter().map(|s| s.posting.len()).sum();
    let mut acc: FastHashMap<u64, f32> = FastHashMap::with_capacity(estimated_cap);
    for source in &sources {
        for (row_id, freq) in live_posting_rows(&source.posting, &source.docs, source.is_legacy) {
            if !source.mask.selected(row_id) {
                continue;
            }
            *acc.entry(row_id).or_insert(0.0) += source.weight * freq as f32;
        }
    }
    let idf = scorer.query_weight(term);
    let mut postings: Vec<(u64, f32)> = acc.into_iter().collect();
    postings.sort_unstable_by_key(|(row_id, _)| *row_id);
    MaterializedTerm::new(CombinedTermPostings { idf, postings })
}

#[cfg(test)]
mod tests {
    use super::super::super::query::Operator;
    use super::super::maxscore::combined_maxscore;
    use super::super::testing::{compressed_list, modern_identity_docs};
    use super::*;
    use lance_core::utils::address::RowAddress;
    use lance_select::RowAddrTreeMap;
    use std::cmp::Reverse;
    use std::collections::HashMap;

    #[tokio::test]
    async fn test_build_materialized_term_merges_legacy_and_compressed() {
        // A legacy (Plain, row-id-keyed, list-multiplicity)
        // source and a compressed source merge into one ordered `tf'` stream,
        // masked rows dropped and contributions summed in column order.
        use super::super::super::index::PlainPostingList;
        use arrow::buffer::ScalarBuffer;

        let scorer = CombinedFieldsBM25Scorer::new(1000, 12.0, HashMap::new());
        // Legacy column (weight 2): the posting keys directly on row ids; row 20
        // appears twice (list multiplicity), so its contributions sum.
        let legacy = PostingList::Plain(PlainPostingList::new(
            ScalarBuffer::from(vec![10u64, 20, 20, 30]),
            ScalarBuffer::from(vec![1.0f32, 2.0, 3.0, 1.0]),
            Some(0.0),
            None,
        ));
        // Compressed column (weight 1): doc id 20 maps through the modern
        // projection (the only representation a compressed posting is loaded
        // alongside) to row 20; row 42 is blocked by the mask below.
        let compressed = PostingList::Compressed(compressed_list(&[(20, 5), (42, 7)]));
        let mask = Arc::new(RowAddrMask::all_rows().also_block(RowAddrTreeMap::from_iter([42u64])));
        let docs = modern_identity_docs(&vec![1u32; 64], &[]).await;
        let sources = vec![
            LoadedSource {
                weight: 2.0,
                docs: docs.clone(),
                is_legacy: true,
                posting: legacy,
                mask: mask.clone(),
            },
            LoadedSource {
                weight: 1.0,
                docs,
                is_legacy: false,
                posting: compressed,
                mask: mask.clone(),
            },
        ];
        let term = build_materialized_term("t", sources, &scorer);

        // row 10: 2*1 = 2; row 20: 2*2 + 2*3 + 1*5 = 15; row 30: 2*1 = 2.
        // Row 42 is masked out entirely.
        assert_eq!(
            term.postings.postings,
            vec![(10, 2.0), (20, 15.0), (30, 2.0)]
        );
    }

    #[tokio::test]
    async fn test_build_materialized_term_skips_tombstoned_addresses() {
        // A remapped partition keeps a deleted document's DocId slot so the
        // posting lists stay aligned and answers `TOMBSTONE_ROW` for its address.
        // Nothing else stops that address: a default mask is an empty block list,
        // which selects it, and `doc_length_at(TOMBSTONE_ROW) == 0` would give it
        // the largest `doc_weight` there is, so it must be dropped at the source.
        const DEAD_ROW: u64 = 20;
        let scorer = CombinedFieldsBM25Scorer::new(1000, 12.0, HashMap::new());
        let docs = modern_identity_docs(&[4u32; 40], &[DEAD_ROW]).await;
        assert_eq!(
            docs.row_address(DEAD_ROW as u32),
            RowAddress::TOMBSTONE_ROW,
            "the deleted document must keep its slot as a tombstone"
        );
        assert_eq!(docs.doc_length_at(RowAddress::TOMBSTONE_ROW), 0);
        let sources = vec![LoadedSource {
            weight: 2.0,
            docs: docs.clone(),
            is_legacy: false,
            posting: PostingList::Compressed(compressed_list(&[
                (10, 1),
                (DEAD_ROW as u32, 7),
                (30, 3),
            ])),
            mask: Arc::new(RowAddrMask::default()),
        }];
        let term = build_materialized_term("t", sources, &scorer);
        assert_eq!(
            term.postings.postings,
            vec![(10, 2.0), (30, 6.0)],
            "the tombstoned address must never be accumulated, and the live rows \
             must keep their exact contributions"
        );

        // The live rows are the whole top-k, scored as if the dead slot's posting
        // did not exist.
        let mut cursors = vec![term];
        let dl_prime = |row_id: u64| -> f32 { 2.0 * docs.doc_length_at(row_id) as f32 };
        let (top, _) =
            combined_maxscore(&mut cursors, dl_prime, 10, Operator::Or.into(), &scorer).unwrap();
        let hits: Vec<(u64, u32)> = top
            .into_sorted_vec()
            .into_iter()
            .map(|Reverse(doc)| (doc.row_id.0, doc.score.0.to_bits()))
            .collect();
        let expected = |tf: f32| (scorer.query_weight("t") * scorer.doc_weight(tf, 8.0)).to_bits();
        assert_eq!(hits, vec![(10, expected(2.0)), (30, expected(6.0))]);
    }
}
