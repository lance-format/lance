// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Index remapping contracts and physical row-address translation.

use std::collections::HashMap;

use lance_core::utils::address::RowAddress;
use lance_core::utils::row_addr_remap::RowAddrRemap;
use lance_core::{Error, Result};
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

/// Maps each old row address in `row_addrs` to its new address after a
/// rewrite of `old_fragments` into `new_fragments`; deleted rows are mapped
/// to `None`.
///
/// The k-th address yielded by `row_addrs` (a `RoaringTreemap` yields
/// ascending numeric order) is paired with the k-th live row slot of
/// `new_fragments` in scan order. That pairing is only correct when both
/// fragment lists are ascending by fragment id, i.e. in the order in which
/// the rewrite scanned rows. Violating lists trigger a panic in debug builds;
/// use [`try_transpose_row_addrs`] to reject them with an error instead.
pub fn transpose_row_addrs(
    row_addrs: RoaringTreemap,
    old_fragments: &[Fragment],
    new_fragments: &[Fragment],
) -> HashMap<u64, Option<u64>> {
    let old_frag_digests: Vec<FragDigest> = old_fragments.iter().map(|frag| frag.into()).collect();
    let new_frag_digests: Vec<FragDigest> = new_fragments.iter().map(|frag| frag.into()).collect();
    transpose_row_ids_from_digest(row_addrs, &old_frag_digests, &new_frag_digests)
}

/// Like [`transpose_row_addrs`], but returns [`Error::InvalidInput`] when
/// either fragment list is not ascending by fragment id.
pub fn try_transpose_row_addrs(
    row_addrs: RoaringTreemap,
    old_fragments: &[Fragment],
    new_fragments: &[Fragment],
) -> Result<HashMap<u64, Option<u64>>> {
    let old_frag_digests: Vec<FragDigest> = old_fragments.iter().map(|frag| frag.into()).collect();
    let new_frag_digests: Vec<FragDigest> = new_fragments.iter().map(|frag| frag.into()).collect();
    try_transpose_row_ids_from_digest(row_addrs, &old_frag_digests, &new_frag_digests)
}

/// Digest-based variant of [`transpose_row_addrs`].
///
/// Both fragment lists must be ascending by fragment id (the scan order of
/// the rewrite); see [`transpose_row_addrs`] for why. Violating lists trigger
/// a panic in debug builds; use [`try_transpose_row_ids_from_digest`] to
/// reject them with an error instead.
#[allow(
    clippy::ptr_arg,
    reason = "public signature kept for compatibility; `try_transpose_row_ids_from_digest` takes a slice"
)]
pub fn transpose_row_ids_from_digest(
    row_addrs: RoaringTreemap,
    old_fragments: &Vec<FragDigest>,
    new_fragments: &[FragDigest],
) -> HashMap<u64, Option<u64>> {
    let old_order = ascending_order_violation("old_fragments", old_fragments);
    debug_assert!(old_order.is_none(), "{}", old_order.unwrap_or_default());
    let new_order = ascending_order_violation("new_fragments", new_fragments);
    debug_assert!(new_order.is_none(), "{}", new_order.unwrap_or_default());
    transpose_row_ids(row_addrs, old_fragments, new_fragments)
}

/// Like [`transpose_row_ids_from_digest`], but returns [`Error::InvalidInput`]
/// naming the offending ids when either fragment list is not ascending by
/// fragment id.
///
/// # Examples
///
/// ```
/// use lance_core::utils::address::RowAddress;
/// use lance_table::system_index::frag_reuse::FragDigest;
/// use lance_table_runtime::optimize::remapping::try_transpose_row_ids_from_digest;
/// use roaring::RoaringTreemap;
///
/// let old = vec![FragDigest {
///     id: 0,
///     physical_rows: 2,
///     num_deleted_rows: 0,
/// }];
/// let new = vec![FragDigest {
///     id: 7,
///     physical_rows: 2,
///     num_deleted_rows: 0,
/// }];
/// let old_addr = u64::from(RowAddress::new_from_parts(0, 1));
/// let row_addrs = RoaringTreemap::from_iter([
///     u64::from(RowAddress::new_from_parts(0, 0)),
///     old_addr,
/// ]);
/// let map = try_transpose_row_ids_from_digest(row_addrs, &old, &new).unwrap();
/// let new_addr = u64::from(RowAddress::new_from_parts(7, 1));
/// assert_eq!(map.get(&old_addr), Some(&Some(new_addr)));
/// ```
pub fn try_transpose_row_ids_from_digest(
    row_addrs: RoaringTreemap,
    old_fragments: &[FragDigest],
    new_fragments: &[FragDigest],
) -> Result<HashMap<u64, Option<u64>>> {
    if let Some(violation) = ascending_order_violation("old_fragments", old_fragments) {
        return Err(Error::invalid_input(violation));
    }
    if let Some(violation) = ascending_order_violation("new_fragments", new_fragments) {
        return Err(Error::invalid_input(violation));
    }
    Ok(transpose_row_ids(row_addrs, old_fragments, new_fragments))
}

/// Returns a message describing the first adjacent pair of fragment ids that
/// is not strictly ascending, or `None` if the order holds.
///
/// The positional pairing in `transpose_row_ids_*` requires scan order: the
/// k-th live old address must be paired with the k-th new slot, which only
/// holds when the fragment lists are ascending by id.
fn ascending_order_violation(list_name: &str, fragments: &[FragDigest]) -> Option<String> {
    for pair in fragments.windows(2) {
        let (prev_id, next_id) = (pair[0].id, pair[1].id);
        if next_id <= prev_id {
            return Some(format!(
                "{list_name} must be ascending by fragment id (the order in which the rewrite scanned rows), but fragment id {next_id} follows fragment id {prev_id}"
            ));
        }
    }
    None
}

fn transpose_row_ids(
    row_addrs: RoaringTreemap,
    old_fragments: &[FragDigest],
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
    mapping.extend(row_addrs.iter().zip(new_addrs));
    MissingAddrs::new(row_addrs.into_iter(), old_fragments).for_each(|addr| {
        mapping.insert(addr, None);
    });
    mapping
}

#[cfg(test)]
mod tests {
    use super::*;
    use rstest::rstest;

    #[test]
    #[should_panic(expected = "old_fragments must be ascending by fragment id")]
    fn test_transpose_unsorted_old_fragments_violate_precondition() {
        // Fragment 3 is presented before fragment 0, so the scan order in
        // which the rewrite wrote rows disagrees with the treemap's numeric
        // order: without an ascending-id precondition, fragment 0's addresses
        // would silently be paired with fragment 3's new slots.
        let old_fragments = vec![
            FragDigest {
                id: 3,
                physical_rows: 2,
                num_deleted_rows: 0,
            },
            FragDigest {
                id: 0,
                physical_rows: 2,
                num_deleted_rows: 0,
            },
        ];
        let new_fragments = vec![
            FragDigest {
                id: 7,
                physical_rows: 2,
                num_deleted_rows: 0,
            },
            FragDigest {
                id: 8,
                physical_rows: 2,
                num_deleted_rows: 0,
            },
        ];
        // All four addresses, in the numeric order a RoaringTreemap yields:
        // fragment 0's addresses first.
        let row_addrs = [(3u32, 0u32), (3, 1), (0, 0), (0, 1)]
            .into_iter()
            .map(|(frag, offset)| u64::from(RowAddress::new_from_parts(frag, offset)))
            .collect::<RoaringTreemap>();
        let _ = transpose_row_ids_from_digest(row_addrs, &old_fragments, &new_fragments);
    }

    fn digest(id: u64, physical_rows: usize) -> FragDigest {
        FragDigest {
            id,
            physical_rows,
            num_deleted_rows: 0,
        }
    }

    // All addresses of a [fragment 0 (2 rows), fragment 3 (2 rows)] pair of
    // old fragments, in the numeric order a RoaringTreemap yields.
    fn old_addr_treemap() -> RoaringTreemap {
        [(0u32, 0u32), (0, 1), (3, 0), (3, 1)]
            .into_iter()
            .map(|(frag, offset)| u64::from(RowAddress::new_from_parts(frag, offset)))
            .collect::<RoaringTreemap>()
    }

    #[rstest]
    #[case::unsorted_old(
        vec![digest(3, 2), digest(0, 2)],
        vec![digest(7, 2), digest(8, 2)],
        "old_fragments",
        "fragment id 0 follows fragment id 3"
    )]
    #[case::unsorted_new(
        vec![digest(0, 2), digest(3, 2)],
        vec![digest(8, 2), digest(7, 2)],
        "new_fragments",
        "fragment id 7 follows fragment id 8"
    )]
    fn test_try_transpose_rejects_unsorted_fragments(
        #[case] old_fragments: Vec<FragDigest>,
        #[case] new_fragments: Vec<FragDigest>,
        #[case] list_name: &str,
        #[case] expected_ids: &str,
    ) {
        let err =
            try_transpose_row_ids_from_digest(old_addr_treemap(), &old_fragments, &new_fragments)
                .expect_err("unsorted fragment lists must be rejected");
        assert!(matches!(err, Error::InvalidInput { .. }), "got: {err:?}");
        let message = err.to_string();
        assert!(
            message.contains(expected_ids),
            "error message '{message}' does not name the offending pair '{expected_ids}'"
        );
        assert!(
            message.contains(list_name),
            "error message '{message}' does not name the offending list '{list_name}'"
        );
    }

    #[test]
    fn test_try_transpose_row_addrs_rejects_unsorted_fragments() {
        let fragment = |id: u64| Fragment {
            id,
            physical_rows: Some(2),
            ..Fragment::new(id)
        };
        let old_fragments = vec![fragment(3), fragment(0)];
        let new_fragments = vec![fragment(7), fragment(8)];
        let err = try_transpose_row_addrs(old_addr_treemap(), &old_fragments, &new_fragments)
            .expect_err("unsorted fragment lists must be rejected");
        assert!(matches!(err, Error::InvalidInput { .. }), "got: {err:?}");
        let message = err.to_string();
        assert!(message.contains("old_fragments"));
        assert!(message.contains("fragment id 0 follows fragment id 3"));
    }

    #[test]
    fn test_try_transpose_pairs_addresses_in_scan_order() {
        // With ascending fragment lists the scan order matches the treemap's
        // numeric order, so the k-th old address pairs with the k-th new slot.
        let old_fragments = vec![digest(0, 2), digest(3, 2)];
        let new_fragments = vec![digest(7, 2), digest(8, 2)];
        let mapping =
            try_transpose_row_ids_from_digest(old_addr_treemap(), &old_fragments, &new_fragments)
                .expect("ascending fragment lists must be accepted");
        let addr = |frag: u32, offset: u32| u64::from(RowAddress::new_from_parts(frag, offset));
        let expected: HashMap<u64, Option<u64>> = [
            (addr(0, 0), Some(addr(7, 0))),
            (addr(0, 1), Some(addr(7, 1))),
            (addr(3, 0), Some(addr(8, 0))),
            (addr(3, 1), Some(addr(8, 1))),
        ]
        .into_iter()
        .collect();
        assert_eq!(mapping, expected);
    }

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
}
