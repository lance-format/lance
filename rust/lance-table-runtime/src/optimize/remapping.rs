// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Index remapping contracts and physical row-address translation.

use std::collections::HashMap;

use lance_core::Result;
use lance_core::utils::address::RowAddress;
use lance_core::utils::row_addr_remap::RowAddrRemap;
use lance_derive::async_trait;
use lance_table::format::{Fragment, IndexFile};
use lance_table::system_index::frag_reuse::FragDigest;
use lance_table::transaction::RewriteGroup;
use roaring::RoaringTreemap;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

/// The result of remapping an index
#[derive(Debug, Clone, PartialEq)]
pub enum RemapResult {
    // Index could not be remapped, drop it
    Drop,
    // No remapping is needed, keep the index as-is
    Keep(Uuid),
    // Index was remapped, return the new index
    Remapped(RemappedIndex),
}

/// A remapped index
#[derive(Debug, Clone, PartialEq)]
pub struct RemappedIndex {
    pub old_id: Uuid,
    pub new_id: Uuid,
    pub index_details: prost_types::Any,
    pub index_version: u32,
    /// List of files in the index with their sizes.
    pub files: Option<Vec<IndexFile>>,
    /// Minor version of the remapped segment's layout: the old segment's, and
    /// no more than the remapper's current one for the index type.
    pub minor_version: u32,
}

/// When compaction runs the row ids will change.  This typically means that
/// indices will need to be remapped.  The details of how this happens are not
/// a part of the compaction process and so a trait is defined here to allow
/// for inversion of control.
#[async_trait]
pub trait IndexRemapper: Send + Sync {
    async fn remap_indices(
        &self,
        index_map: RowAddrRemap,
        affected_fragment_ids: &[u64],
    ) -> Result<Vec<RemappedIndex>>;

    /// Remap with the completed rewrite groups that determine which source
    /// segments must be published as one atomic replacement. Existing remappers
    /// retain their independent-segment behavior through the default method.
    async fn remap_indices_with_context(
        &self,
        index_map: RowAddrRemap,
        affected_fragment_ids: &[u64],
        _rewrite_groups: &[RewriteGroup],
    ) -> Result<Vec<RemappedIndex>> {
        self.remap_indices(index_map, affected_fragment_ids).await
    }
    /// Whether every ID in the [`RemappedIndex`]es this remapper reports is
    /// generated inside the call that reports them. When true, compaction
    /// removes those index directories once its commit is verified not to
    /// have landed, so return true only if a retry never reuses an ID.
    fn creates_fresh_index_ids(&self) -> bool {
        false
    }
}

#[derive(Debug, Default, Clone, PartialEq, Serialize, Deserialize)]
pub struct IgnoreRemap {}

#[async_trait]
impl IndexRemapper for IgnoreRemap {
    async fn remap_indices(&self, _: RowAddrRemap, _: &[u64]) -> Result<Vec<RemappedIndex>> {
        Ok(Vec::new())
    }
}

/// Iterator that yields row_addrs that are in the given fragments but not in
/// the given row_addrs iterator.
struct MissingAddrs<'a, I: Iterator<Item = u64>> {
    row_addrs: I,
    expected_row_addr: u64,
    current_fragment_idx: usize,
    last: Option<u64>,
    fragments: &'a [FragDigest],
}

impl<'a, I: Iterator<Item = u64>> MissingAddrs<'a, I> {
    /// row_addrs must be sorted in the same order in which the rows would be
    /// found by scanning fragments in the order they are presented in.
    /// fragments is not guaranteed to be sorted by id.
    fn new(row_addrs: I, fragments: &'a [FragDigest]) -> Self {
        assert!(!fragments.is_empty());
        let first_frag = &fragments[0];
        Self {
            row_addrs,
            expected_row_addr: first_frag.id * RowAddress::FRAGMENT_SIZE,
            current_fragment_idx: 0,
            last: None,
            fragments,
        }
    }
}

impl<I: Iterator<Item = u64>> Iterator for MissingAddrs<'_, I> {
    type Item = u64;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if self.current_fragment_idx >= self.fragments.len() {
                return None;
            }
            let val = if let Some(last) = self.last {
                self.last = None;
                last
            } else {
                // The tombstone fragment id cannot match a real fragment, so all
                // remaining expected addresses are reported as missing.
                self.row_addrs.next().unwrap_or(RowAddress::TOMBSTONE_ROW)
            };

            let current_fragment = &self.fragments[self.current_fragment_idx];
            let frag = val / RowAddress::FRAGMENT_SIZE;
            let expected_row_addr = self.expected_row_addr;
            self.expected_row_addr += 1;

            let current_physical_rows = current_fragment.physical_rows;
            if (self.expected_row_addr % RowAddress::FRAGMENT_SIZE) == current_physical_rows as u64
            {
                self.current_fragment_idx += 1;
                if self.current_fragment_idx < self.fragments.len() {
                    self.expected_row_addr =
                        self.fragments[self.current_fragment_idx].id * RowAddress::FRAGMENT_SIZE;
                }
            }
            if frag != current_fragment.id {
                self.last = Some(val);
                return Some(expected_row_addr);
            }
            if val != expected_row_addr {
                self.last = Some(val);
                return Some(expected_row_addr);
            }
        }
    }
}

/// Map captured rows from the source fragments in read order to the output
/// fragments in write order. See [`transpose_row_ids_from_digest`] for an example.
pub fn transpose_row_addrs(
    row_addrs: RoaringTreemap,
    old_fragments: &[Fragment],
    new_fragments: &[Fragment],
) -> HashMap<u64, Option<u64>> {
    let old_frag_digests: Vec<FragDigest> = old_fragments.iter().map(|frag| frag.into()).collect();
    let new_frag_digests: Vec<FragDigest> = new_fragments.iter().map(|frag| frag.into()).collect();
    transpose_row_ids_from_digest(row_addrs, &old_frag_digests, &new_frag_digests)
}

/// Map rewritten rows using fragment digests in read and write order.
///
/// A deleted row maps to `None`. The fragment lists preserve read and write
/// order even when their IDs are not ascending.
///
/// ```
/// use lance_core::utils::address::RowAddress;
/// use lance_table::system_index::frag_reuse::FragDigest;
/// use lance_table_runtime::optimize::remapping::transpose_row_ids_from_digest;
///
/// let old = [1, 0].map(|id| FragDigest { id, physical_rows: 1, num_deleted_rows: 0 }).to_vec();
/// let new = [FragDigest { id: 2, physical_rows: 2, num_deleted_rows: 0 }];
/// let address = |id, offset| u64::from(RowAddress::new_from_parts(id, offset));
/// let captured = [address(0, 0), address(1, 0)].into_iter().collect();
/// let mapping = transpose_row_ids_from_digest(captured, &old, &new);
/// assert_eq!(mapping[&address(1, 0)], Some(address(2, 0)));
/// assert_eq!(mapping[&address(0, 0)], Some(address(2, 1)));
/// ```
#[allow(clippy::ptr_arg, reason = "preserve the public signature")]
pub fn transpose_row_ids_from_digest(
    row_addrs: RoaringTreemap,
    old_fragments: &Vec<FragDigest>,
    new_fragments: &[FragDigest],
) -> HashMap<u64, Option<u64>> {
    let new_addrs = new_fragments.iter().flat_map(|frag| {
        (0..frag.physical_rows as u32).map(|offset| {
            Some(u64::from(RowAddress::new_from_parts(
                frag.id as u32,
                offset,
            )))
        })
    });
    // The hashmap will have an entry for each row addr to map plus all rows that
    // were deleted.
    let expected_size = row_addrs.len() as usize
        + old_fragments
            .iter()
            .map(|frag| frag.num_deleted_rows)
            .sum::<usize>();
    // We expect row addrs to be unique, so we should already not get many collisions.
    // The default hasher is designed to be resistance to DoS attacks, which is
    // more than we need for this use case.
    let mut mapping: HashMap<u64, Option<u64>> = HashMap::with_capacity(expected_size);
    if old_fragments.windows(2).all(|pair| pair[0].id < pair[1].id) {
        extend_ordered_mapping(&mut mapping, old_fragments, row_addrs.iter(), new_addrs);
    } else {
        // A binary copy can read fragments in caller-supplied order. Roaring
        // groups addresses by numeric ID, so borrow each bitmap in read order.
        let bitmaps = row_addrs.bitmaps().collect::<HashMap<_, _>>();
        let old_addrs = old_fragments.iter().flat_map(|fragment| {
            let fragment_id = fragment.id as u32;
            bitmaps
                .get(&fragment_id)
                .into_iter()
                .flat_map(move |bitmap| {
                    bitmap.iter().map(move |offset| {
                        u64::from(RowAddress::new_from_parts(fragment_id, offset))
                    })
                })
        });
        extend_ordered_mapping(&mut mapping, old_fragments, old_addrs, new_addrs);
    }
    mapping
}

fn extend_ordered_mapping(
    mapping: &mut HashMap<u64, Option<u64>>,
    old_fragments: &[FragDigest],
    old_addrs: impl Iterator<Item = u64> + Clone,
    new_addrs: impl Iterator<Item = Option<u64>>,
) {
    mapping.extend(old_addrs.clone().zip(new_addrs));
    mapping.extend(MissingAddrs::new(old_addrs, old_fragments).map(|addr| (addr, None)));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_missing_indices() {
        // Sanity test to make sure MissingIds works.  Does not test actual functionality so
        // feel free to remove if it becomes inconvenient
        let frags = vec![
            FragDigest {
                id: 0,
                physical_rows: 5,
                num_deleted_rows: 0,
            },
            FragDigest {
                id: 3,
                physical_rows: 3,
                num_deleted_rows: 0,
            },
        ];
        let rows = [(0, 1), (0, 3), (0, 4), (3, 0), (3, 2)]
            .into_iter()
            .map(|(frag, offset)| RowAddress::new_from_parts(frag, offset).into());

        let missing = MissingAddrs::new(rows, &frags).collect::<Vec<_>>();
        let expected_missing = [(0, 0), (0, 2), (3, 1)]
            .into_iter()
            .map(|(frag, offset)| RowAddress::new_from_parts(frag, offset).into())
            .collect::<Vec<u64>>();
        assert_eq!(missing, expected_missing);
    }

    #[test]
    fn test_missing_ids() {
        // test with missing first row
        // test with missing last row
        // test fragment ids out of order

        let fragments = vec![
            FragDigest {
                id: 0,
                physical_rows: 5,
                num_deleted_rows: 0,
            },
            FragDigest {
                id: 3,
                physical_rows: 3,
                num_deleted_rows: 0,
            },
            FragDigest {
                id: 1,
                physical_rows: 3,
                num_deleted_rows: 0,
            },
        ];

        // Written as pairs of (fragment_id, offset)
        let row_addrs = vec![
            (0, 1),
            (0, 3),
            (0, 4),
            (3, 0),
            (3, 2),
            (1, 0),
            (1, 1),
            (1, 2),
        ];
        let row_addrs = row_addrs
            .into_iter()
            .map(|(frag, offset)| RowAddress::new_from_parts(frag, offset).into());
        let result = MissingAddrs::new(row_addrs, &fragments).collect::<Vec<_>>();

        let expected = vec![(0, 0), (0, 2), (3, 1)];
        let expected = expected
            .into_iter()
            .map(|(frag, offset)| RowAddress::new_from_parts(frag, offset).into())
            .collect::<Vec<u64>>();
        assert_eq!(result, expected);
    }

    #[test]
    fn test_transpose_keeps_fragment_order_and_marks_deleted_rows() {
        let old_fragments = [3, 1]
            .map(|id| FragDigest {
                id,
                physical_rows: 2,
                num_deleted_rows: 1,
            })
            .to_vec();
        let new_fragments = [8, 7].map(|id| FragDigest {
            id,
            physical_rows: 1,
            num_deleted_rows: 0,
        });
        let address = |id, offset| u64::from(RowAddress::new_from_parts(id, offset));
        let row_addrs = [address(3, 1), address(1, 0)].into_iter().collect();
        let expected = HashMap::from([
            (address(3, 0), None),
            (address(3, 1), Some(address(8, 0))),
            (address(1, 0), Some(address(7, 0))),
            (address(1, 1), None),
        ]);
        assert_eq!(
            transpose_row_ids_from_digest(row_addrs, &old_fragments, &new_fragments),
            expected
        );
    }
}
