// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::{collections::HashMap, sync::Arc};

use arrow_array::{Array, UInt64Array};
use arrow_buffer::NullBuffer;
use lance_core::utils::{address::RowAddress, deletion::DeletionVector};
use lance_core::{Error, Result};

/// The logical starting offset and physical deletions of one table fragment.
#[derive(Debug)]
pub struct FragmentRowOffset {
    /// Number of live rows in all preceding fragments in table order.
    pub row_offset: u64,
    /// Deleted physical row offsets within this fragment, if it has deletions.
    pub deletion_vector: Option<Arc<DeletionVector>>,
}

/// Translate addresses of live rows into zero-based table offsets.
///
/// A null address, as a scan reports for a deleted row, has a null offset.
/// The fragment offsets must come from the same snapshot as the addresses.
/// The result preserves input order and duplicates. An address in a fragment
/// missing from the supplied offsets returns an error.
///
/// ```
/// use std::collections::HashMap;
/// use arrow_array::UInt64Array;
/// use lance_core::utils::address::RowAddress;
/// use lance_table::rowids::{FragmentRowOffset, compute_row_offset_array};
///
/// let addresses = UInt64Array::from(vec![u64::from(RowAddress::new_from_parts(7, 2))]);
/// let fragments = HashMap::from([(
///     7,
///     FragmentRowOffset { row_offset: 10, deletion_vector: None },
/// )]);
/// assert_eq!(compute_row_offset_array(&addresses, &fragments)?.value(0), 12);
/// # Ok::<(), lance_core::Error>(())
/// ```
pub fn compute_row_offset_array(
    row_addrs: &UInt64Array,
    frag_id_to_offset: &HashMap<u32, FragmentRowOffset>,
) -> Result<UInt64Array> {
    let row_addr_values = row_addrs.values();
    let len = row_addr_values.len();
    let mut row_offsets = vec![0; len];

    if len == 0 || row_addrs.null_count() == len {
        return Ok(UInt64Array::new(
            row_offsets.into(),
            row_addrs.nulls().cloned(),
        ));
    }

    match row_addrs.nulls() {
        None => {
            if !try_fill_without_deletions_slice(
                row_addr_values,
                &mut row_offsets,
                frag_id_to_offset,
            )? {
                if row_addr_values.windows(2).all(|w| w[0] <= w[1]) {
                    fill_with_deletions(
                        row_addr_values,
                        0..len,
                        &mut row_offsets,
                        frag_id_to_offset,
                    )?;
                } else {
                    // The deletion iterator moves only forward. Visit addresses in order
                    // and scatter the offsets back into the input order.
                    let mut sorted_row_indices: Vec<usize> = (0..len).collect();
                    sorted_row_indices.sort_unstable_by_key(|index| row_addr_values[*index]);
                    fill_with_deletions(
                        row_addr_values,
                        sorted_row_indices.into_iter(),
                        &mut row_offsets,
                        frag_id_to_offset,
                    )?;
                }
            }
        }
        Some(nulls) => {
            if !try_fill_without_deletions_nulls(
                row_addr_values,
                nulls,
                &mut row_offsets,
                frag_id_to_offset,
            )? {
                if valid_addresses_sorted(row_addr_values, nulls) {
                    fill_with_deletions(
                        row_addr_values,
                        nulls.valid_indices(),
                        &mut row_offsets,
                        frag_id_to_offset,
                    )?;
                } else {
                    // The deletion iterator moves only forward. Visit valid addresses in
                    // order and scatter the offsets back into the input order.
                    let mut sorted_row_indices: Vec<usize> = nulls.valid_indices().collect();
                    sorted_row_indices.sort_unstable_by_key(|index| row_addr_values[*index]);
                    fill_with_deletions(
                        row_addr_values,
                        sorted_row_indices.into_iter(),
                        &mut row_offsets,
                        frag_id_to_offset,
                    )?;
                }
            }
        }
    }

    Ok(UInt64Array::new(
        row_offsets.into(),
        row_addrs.nulls().cloned(),
    ))
}

#[inline]
fn lookup_fragment(
    frag_id_to_offset: &HashMap<u32, FragmentRowOffset>,
    frag_id: u32,
) -> Result<&FragmentRowOffset> {
    frag_id_to_offset.get(&frag_id).ok_or_else(|| {
        Error::internal(format!(
            "A row address referred to a fragment {frag_id} that wasn't in the frag_id_to_offset map"
        ))
    })
}

/// Computes offsets in input order without allocating or sorting.
/// Returns `Ok(false)` as soon as a referenced fragment has a deletion vector.
fn try_fill_without_deletions_slice(
    row_addr_values: &[u64],
    row_offsets: &mut [u64],
    frag_id_to_offset: &HashMap<u32, FragmentRowOffset>,
) -> Result<bool> {
    let mut last_frag_id = None;
    let mut frag_offset = 0_u64;
    for (dst, &raw_addr) in row_offsets.iter_mut().zip(row_addr_values.iter()) {
        let address = RowAddress::new_from_u64(raw_addr);
        let frag_id = address.fragment_id();
        if last_frag_id != Some(frag_id) {
            let frag_info = lookup_fragment(frag_id_to_offset, frag_id)?;
            if frag_info.deletion_vector.is_some() {
                return Ok(false);
            }
            frag_offset = frag_info.row_offset;
            last_frag_id = Some(frag_id);
        }
        *dst = frag_offset + u64::from(address.row_offset());
    }
    Ok(true)
}

/// Computes offsets for valid indices in input order without allocating or sorting.
/// Returns `Ok(false)` as soon as a referenced fragment has a deletion vector.
fn try_fill_without_deletions_nulls(
    row_addr_values: &[u64],
    nulls: &NullBuffer,
    row_offsets: &mut [u64],
    frag_id_to_offset: &HashMap<u32, FragmentRowOffset>,
) -> Result<bool> {
    let mut last_frag_id = None;
    let mut frag_offset = 0_u64;
    for row_index in nulls.valid_indices() {
        let address = RowAddress::new_from_u64(row_addr_values[row_index]);
        let frag_id = address.fragment_id();
        if last_frag_id != Some(frag_id) {
            let frag_info = lookup_fragment(frag_id_to_offset, frag_id)?;
            if frag_info.deletion_vector.is_some() {
                return Ok(false);
            }
            frag_offset = frag_info.row_offset;
            last_frag_id = Some(frag_id);
        }
        row_offsets[row_index] = frag_offset + u64::from(address.row_offset());
    }
    Ok(true)
}

fn fill_with_deletions(
    row_addr_values: &[u64],
    indices: impl Iterator<Item = usize>,
    row_offsets: &mut [u64],
    frag_id_to_offset: &HashMap<u32, FragmentRowOffset>,
) -> Result<()> {
    let mut last_frag_id = None;
    let mut frag_offset = 0_u64;
    let mut deleted_before_row = 0_u64;
    let mut deletions = None;

    for row_index in indices {
        let address = RowAddress::new_from_u64(row_addr_values[row_index]);
        let frag_id = address.fragment_id();
        if last_frag_id != Some(frag_id) {
            let frag_info = lookup_fragment(frag_id_to_offset, frag_id)?;
            last_frag_id = Some(frag_id);
            frag_offset = frag_info.row_offset;
            deleted_before_row = 0;
            deletions = frag_info
                .deletion_vector
                .as_ref()
                .map(|vector| vector.to_sorted_iter().peekable());
        }

        let row_offset = address.row_offset();
        if let Some(deletions) = &mut deletions {
            while deletions.next_if(|&deleted| deleted < row_offset).is_some() {
                deleted_before_row += 1;
            }
        }
        row_offsets[row_index] = frag_offset + u64::from(row_offset) - deleted_before_row;
    }
    Ok(())
}

fn valid_addresses_sorted(row_addr_values: &[u64], nulls: &NullBuffer) -> bool {
    let mut valid = nulls.valid_indices();
    let Some(first) = valid.next() else {
        return true;
    };
    let mut prev = row_addr_values[first];
    valid.all(|idx| {
        let curr = row_addr_values[idx];
        let ok = curr >= prev;
        prev = curr;
        ok
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn addr(frag_id: u32, row_offset: u32) -> u64 {
        u64::from(RowAddress::new_from_parts(frag_id, row_offset))
    }

    /// Reference implementation using unconditional sorting of valid indices.
    fn compute_row_offset_array_reference(
        row_addrs: &UInt64Array,
        frag_id_to_offset: &HashMap<u32, FragmentRowOffset>,
    ) -> Result<UInt64Array> {
        let row_addr_values = row_addrs.values();
        let mut row_offsets = vec![0; row_addr_values.len()];
        let mut sorted_row_indices: Vec<usize> = match row_addrs.nulls() {
            Some(nulls) => nulls.valid_indices().collect(),
            None => (0..row_addr_values.len()).collect(),
        };
        sorted_row_indices.sort_unstable_by_key(|index| row_addr_values[*index]);
        fill_with_deletions(
            row_addr_values,
            sorted_row_indices.into_iter(),
            &mut row_offsets,
            frag_id_to_offset,
        )?;
        Ok(UInt64Array::new(
            row_offsets.into(),
            row_addrs.nulls().cloned(),
        ))
    }

    #[test]
    fn row_offsets_preserve_unsorted_addresses_and_duplicates() {
        let address =
            |frag_id, row_offset| u64::from(RowAddress::new_from_parts(frag_id, row_offset));
        let row_addrs = UInt64Array::from(vec![
            address(9, 3),
            address(2, 100),
            address(2, 50),
            address(2, 100),
        ]);
        let fragments = HashMap::from([
            (
                2,
                FragmentRowOffset {
                    row_offset: 1_000,
                    deletion_vector: Some(Arc::new(DeletionVector::from_iter([10, 60]))),
                },
            ),
            (
                9,
                FragmentRowOffset {
                    row_offset: 1_150,
                    deletion_vector: None,
                },
            ),
        ]);

        let offsets = compute_row_offset_array(&row_addrs, &fragments).unwrap();
        assert_eq!(offsets.values(), &[1_153, 1_098, 1_049, 1_098]);
    }

    #[test]
    fn row_offsets_keep_null_addresses() {
        // The value behind a null is unspecified, so it may name no known fragment.
        let addresses = UInt64Array::new(
            vec![u64::MAX, u64::from(RowAddress::new_from_parts(2, 3))].into(),
            Some(vec![false, true].into()),
        );
        let fragments = HashMap::from([(
            2,
            FragmentRowOffset {
                row_offset: 10,
                deletion_vector: Some(Arc::new(DeletionVector::from_iter([1]))),
            },
        )]);

        let offsets = compute_row_offset_array(&addresses, &fragments).unwrap();
        assert_eq!(offsets, UInt64Array::from(vec![None, Some(12)]));
    }

    #[test]
    fn row_offsets_report_missing_fragments() {
        let addresses = UInt64Array::from(vec![u64::from(RowAddress::new_from_parts(7, 0))]);
        let error = compute_row_offset_array(&addresses, &HashMap::new()).unwrap_err();
        assert!(matches!(error, Error::Internal { .. }));
        assert!(error.to_string().contains("fragment 7"));
    }

    #[test]
    fn row_offsets_empty_and_all_nulls() {
        let empty = UInt64Array::from(Vec::<u64>::new());
        let out = compute_row_offset_array(&empty, &HashMap::new()).unwrap();
        assert_eq!(out.len(), 0);

        let all_nulls = UInt64Array::new(
            vec![u64::MAX, addr(999, 123)].into(),
            Some(vec![false, false].into()),
        );
        let out = compute_row_offset_array(&all_nulls, &HashMap::new()).unwrap();
        assert_eq!(out, UInt64Array::from(vec![None, None]));
        assert_eq!(out.values(), &[0, 0]);
    }

    #[test]
    fn row_offsets_sorted_and_unsorted_without_deletions() {
        let fragments = HashMap::from([
            (
                1,
                FragmentRowOffset {
                    row_offset: 100,
                    deletion_vector: None,
                },
            ),
            (
                4,
                FragmentRowOffset {
                    row_offset: 500,
                    deletion_vector: None,
                },
            ),
        ]);

        let sorted = UInt64Array::from(vec![addr(1, 0), addr(1, 5), addr(1, 5), addr(4, 2)]);
        assert_eq!(
            compute_row_offset_array(&sorted, &fragments).unwrap(),
            UInt64Array::from(vec![100, 105, 105, 502])
        );

        let unsorted = UInt64Array::from(vec![addr(4, 9), addr(1, 7), addr(4, 0), addr(1, 7)]);
        assert_eq!(
            compute_row_offset_array(&unsorted, &fragments).unwrap(),
            UInt64Array::from(vec![509, 107, 500, 107])
        );

        // Unrelated fragment with deletions must not prevent the fast path or change results.
        let mut fragments_with_unreferenced_del = fragments;
        fragments_with_unreferenced_del.insert(
            99,
            FragmentRowOffset {
                row_offset: 9_000,
                deletion_vector: Some(Arc::new(DeletionVector::from_iter([0, 3]))),
            },
        );
        assert_eq!(
            compute_row_offset_array(&unsorted, &fragments_with_unreferenced_del).unwrap(),
            UInt64Array::from(vec![509, 107, 500, 107])
        );
    }

    #[test]
    fn row_offsets_sorted_with_deletions_and_duplicates() {
        let fragments = HashMap::from([
            (
                2,
                FragmentRowOffset {
                    row_offset: 1_000,
                    deletion_vector: Some(Arc::new(DeletionVector::from_iter([1, 5, 6]))),
                },
            ),
            (
                5,
                FragmentRowOffset {
                    row_offset: 1_100,
                    deletion_vector: None,
                },
            ),
        ]);
        let sorted = UInt64Array::from(vec![
            addr(2, 0),
            addr(2, 2),
            addr(2, 2),
            addr(2, 7),
            addr(5, 3),
            addr(5, 3),
        ]);
        assert_eq!(
            compute_row_offset_array(&sorted, &fragments).unwrap(),
            UInt64Array::from(vec![1_000, 1_001, 1_001, 1_004, 1_103, 1_103])
        );
    }

    #[test]
    fn row_offsets_missing_fragment_all_paths() {
        let no_del_frags = HashMap::from([(
            1,
            FragmentRowOffset {
                row_offset: 0,
                deletion_vector: None,
            },
        )]);
        let del_frags = HashMap::from([(
            1,
            FragmentRowOffset {
                row_offset: 0,
                deletion_vector: Some(Arc::new(DeletionVector::from_iter([2]))),
            },
        )]);

        let cases = [
            (
                "non-null no-del",
                UInt64Array::from(vec![addr(1, 0), addr(7, 1)]),
                &no_del_frags,
            ),
            (
                "null no-del",
                UInt64Array::new(
                    vec![u64::MAX, addr(1, 0), addr(7, 1)].into(),
                    Some(vec![false, true, true].into()),
                ),
                &no_del_frags,
            ),
            (
                "non-null sorted del",
                UInt64Array::from(vec![addr(1, 0), addr(7, 1)]),
                &del_frags,
            ),
            (
                "null sorted del",
                UInt64Array::new(
                    vec![u64::MAX, addr(1, 0), addr(7, 1)].into(),
                    Some(vec![false, true, true].into()),
                ),
                &del_frags,
            ),
            (
                "non-null unsorted del",
                UInt64Array::from(vec![addr(7, 1), addr(1, 0)]),
                &del_frags,
            ),
            (
                "null unsorted del",
                UInt64Array::new(
                    vec![u64::MAX, addr(7, 1), addr(1, 0)].into(),
                    Some(vec![false, true, true].into()),
                ),
                &del_frags,
            ),
        ];

        for (label, addrs, frags) in cases {
            let err = compute_row_offset_array(&addrs, frags).unwrap_err();
            assert!(
                matches!(err, Error::Internal { .. }) && err.to_string().contains("fragment 7"),
                "unexpected error for {label}: {err}"
            );
        }
    }

    #[test]
    fn row_offsets_match_reference_algorithm() {
        let no_del_frags = HashMap::from([
            (
                0,
                FragmentRowOffset {
                    row_offset: 0,
                    deletion_vector: None,
                },
            ),
            (
                2,
                FragmentRowOffset {
                    row_offset: 200,
                    deletion_vector: None,
                },
            ),
            (
                5,
                FragmentRowOffset {
                    row_offset: 500,
                    deletion_vector: None,
                },
            ),
        ]);
        let del_frags = HashMap::from([
            (
                0,
                FragmentRowOffset {
                    row_offset: 0,
                    deletion_vector: Some(Arc::new(DeletionVector::from_iter([1, 3, 9]))),
                },
            ),
            (
                2,
                FragmentRowOffset {
                    row_offset: 197,
                    deletion_vector: None,
                },
            ),
            (
                5,
                FragmentRowOffset {
                    row_offset: 497,
                    deletion_vector: Some(Arc::new(DeletionVector::from_iter([0, 2, 4, 8]))),
                },
            ),
        ]);

        let raw_sorted = UInt64Array::from(vec![
            addr(0, 0),
            addr(0, 2),
            addr(0, 2),
            addr(0, 10),
            addr(2, 0),
            addr(2, 7),
            addr(5, 1),
            addr(5, 5),
            addr(5, 9),
        ]);
        let raw_unsorted = UInt64Array::from(vec![
            addr(5, 9),
            addr(0, 10),
            addr(2, 7),
            addr(0, 2),
            addr(5, 1),
            addr(0, 0),
            addr(2, 7),
            addr(5, 5),
            addr(0, 2),
        ]);
        let raw_nullable_sorted = UInt64Array::new(
            vec![
                u64::MAX,
                addr(0, 0),
                addr(99, 0),
                addr(0, 4),
                addr(0, 4),
                addr(2, 3),
                addr(0, 0),
                addr(5, 3),
                addr(5, 7),
            ]
            .into(),
            Some(vec![false, true, false, true, true, true, false, true, true].into()),
        );
        let raw_nullable_unsorted = UInt64Array::new(
            vec![
                addr(5, 7),
                u64::MAX,
                addr(0, 4),
                addr(88, 1),
                addr(2, 3),
                addr(0, 0),
                addr(5, 3),
                addr(99, 9),
                addr(0, 4),
            ]
            .into(),
            Some(vec![true, false, true, false, true, true, true, false, true].into()),
        );

        let inputs = [
            raw_sorted.clone(),
            raw_sorted.slice(2, 5),
            raw_unsorted.clone(),
            raw_unsorted.slice(1, 6),
            raw_nullable_sorted.clone(),
            raw_nullable_sorted.slice(1, 7),
            raw_nullable_unsorted.clone(),
            raw_nullable_unsorted.slice(2, 6),
        ];

        for frags in [&no_del_frags, &del_frags] {
            for input in &inputs {
                let actual = compute_row_offset_array(input, frags).unwrap();
                let expected = compute_row_offset_array_reference(input, frags).unwrap();
                assert_eq!(actual, expected);
                for idx in 0..input.len() {
                    if input.is_null(idx) {
                        assert_eq!(actual.value(idx), 0);
                    }
                }
            }
        }
    }
}
