// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Utilities shared between index implementations.
//!
//! `lance` itself does not depend on this crate.

use lance_index_core::scalar::OldIndexDataFilter;
use lance_select::RowSetOps;

/// True if `filter` would keep no rows at all (its keep-set is empty), letting
/// the merge skip reading the segment entirely.
pub fn filter_keeps_nothing(filter: &Option<OldIndexDataFilter>) -> bool {
    match filter {
        Some(
            OldIndexDataFilter::Fragments { to_keep, .. }
            | OldIndexDataFilter::RowAddresses { to_keep, .. },
        ) => to_keep.is_empty(),
        Some(OldIndexDataFilter::RowIds(valid)) => valid.is_empty(),
        None => false,
    }
}

#[cfg(test)]
mod tests {
    use lance_select::RowAddrTreeMap;
    use roaring::RoaringBitmap;
    use rstest::rstest;

    use super::*;

    fn fragments(to_keep: &[u32]) -> OldIndexDataFilter {
        OldIndexDataFilter::Fragments {
            to_keep: to_keep.iter().copied().collect(),
            to_remove: RoaringBitmap::from_iter([7]),
        }
    }

    fn row_addresses(to_keep: &[u32]) -> OldIndexDataFilter {
        OldIndexDataFilter::RowAddresses {
            to_keep: to_keep.iter().copied().collect(),
            to_remove: RoaringBitmap::new(),
            deleted_rows: RowAddrTreeMap::new(),
        }
    }

    #[rstest]
    #[case::no_filter(None, false)]
    #[case::fragments_empty(Some(fragments(&[])), true)]
    #[case::fragments_non_empty(Some(fragments(&[1])), false)]
    #[case::row_addresses_empty(Some(row_addresses(&[])), true)]
    #[case::row_addresses_non_empty(Some(row_addresses(&[1])), false)]
    #[case::row_ids_empty(Some(OldIndexDataFilter::RowIds(RowAddrTreeMap::new())), true)]
    #[case::row_ids_non_empty(
        Some(OldIndexDataFilter::RowIds(RowAddrTreeMap::from_iter([42]))),
        false
    )]
    fn test_filter_keeps_nothing(
        #[case] filter: Option<OldIndexDataFilter>,
        #[case] expected: bool,
    ) {
        assert_eq!(filter_keeps_nothing(&filter), expected);
    }
}
