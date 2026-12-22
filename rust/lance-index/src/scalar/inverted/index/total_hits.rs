// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use crate::scalar::inverted::documents::CachedRowAddressOrder;

struct PostingDocIds(CompressedPostingListIterator);

impl Iterator for PostingDocIds {
    type Item = u32;

    fn next(&mut self) -> Option<u32> {
        self.0.next().map(|(doc_id, _, _)| doc_id)
    }
}

impl InvertedIndex {
    /// Probe already-resident posting lengths for a single-term witness. The
    /// caller supplies an upper bound on every snapshot exclusion between the
    /// two inclusive physical row addresses, or declines the proof.
    pub fn certifies_term_rows(
        &self,
        terms: &BTreeSet<String>,
        threshold: u64,
        exclusions: impl Fn(u64, u64) -> Option<u64>,
    ) -> bool {
        self.partitions.iter().any(|part| {
            let PartitionDocumentStore::Modern(docs) = &part.docs else {
                return false;
            };
            let Some(addresses) = docs.resident_address_projection() else {
                return false;
            };
            if addresses.cached_row_address_order() != CachedRowAddressOrder::Ordered
                || addresses.live_len() != docs.len()
                || docs.len() == 0
            {
                return false;
            }
            let first = addresses.address(DocId::new(0));
            let last = addresses.address(DocId::new((docs.len() - 1) as u32));
            let Some(excluded) = first.zip(last).and_then(|(lo, hi)| exclusions(lo, hi)) else {
                return false;
            };
            terms.iter().any(|term| {
                part.tokens
                    .get(term)
                    .and_then(|id| part.inverted_list.loaded_posting_len(id))
                    .is_some_and(|len| (len as u64).saturating_sub(excluded) >= threshold)
            })
        })
    }

    /// Count an OR over scalar text documents in one disjoint owned segment.
    /// The mask must describe current visible rows of that segment. The caller
    /// guarantees row granularity, and passes the *remaining* global budget.
    /// Returns None if the merged postings cannot be certified as distinct
    /// visible rows using bounded state. The caller can then read that segment's
    /// visible source rows.
    pub async fn try_count_term_rows(
        &self,
        terms: &BTreeSet<String>,
        mask: &RowAddrMask,
        budget: u64,
    ) -> Result<Option<u64>> {
        let mut count = 0u64;
        let mut previous_row = None;
        for part in &self.partitions {
            let mut postings = Vec::new();
            for term in terms {
                if let Some(id) = part.tokens.get(term) {
                    postings.push(
                        part.inverted_list
                            .posting_list(id, false, &NoOpMetricsCollector)
                            .await?,
                    );
                }
            }
            if postings.is_empty() {
                continue;
            }
            let PartitionDocumentStore::Modern(docs) = &part.docs else {
                return Ok(None);
            };
            let addresses = docs.address_projection().await?;
            // Compressed posting keys are ordered local DocIds even when stable
            // row IDs or compaction make the projected row addresses unordered.
            let cursors = postings
                .iter()
                .map(|posting| -> Result<_> {
                    let PostingList::Compressed(compressed) = posting else {
                        return Err(Error::index(
                            "unexpected plain posting in partitioned index",
                        ));
                    };
                    Ok(PostingDocIds(compressed.iter()))
                })
                .collect::<Result<Vec<_>>>()?;
            for (advanced, doc) in cursors.into_iter().kmerge().dedup().enumerate() {
                if let Some(row) = addresses.address(DocId::new(doc))
                    && mask.selected(row)
                {
                    // A local DocId union alone cannot deduplicate across
                    // reordered, reused, or consolidated partitions.
                    if previous_row.is_some_and(|previous| previous >= row) {
                        return Ok(None);
                    }
                    previous_row = Some(row);
                    count += 1;
                    if count == budget {
                        return Ok(Some(count));
                    }
                }
                if advanced % 4096 == 4095 {
                    tokio::task::yield_now().await;
                }
            }
        }
        Ok(Some(count))
    }
}
