// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use lance_core::utils::address::RowAddress;
use lance_select::{RowAddrMask, RowAddrTreeMap};
use roaring::RoaringBitmap;

use super::{EXTRA_DENSE_BUDGET, FragmentSelection, MAX_TOTAL_DENSE_BYTES, PreparedRowAddrMask};

#[test]
fn prepared_mask_preserves_compact_dense_ranges() {
    let mut range = RoaringBitmap::new();
    range.insert_range(0..1_000_000);
    range.optimize();
    let mut holes = range.clone();
    holes.remove(1);
    holes.remove(999998);
    holes.optimize();
    let mut rows = RowAddrTreeMap::new();
    rows.insert_bitmap(5, range);
    rows.insert_bitmap(6, holes);
    let input = (5..=6)
        .flat_map(|fragment| {
            [0, 1, 2, 999998, 999999, 1000000]
                .map(move |row| u64::from(RowAddress::new_from_parts(fragment, row)))
        })
        .collect::<Vec<_>>();
    for mask in [
        RowAddrMask::AllowList(rows.clone()),
        RowAddrMask::BlockList(rows),
    ] {
        let prepared = PreparedRowAddrMask::new(&mask);
        assert!(prepared.fragments.values().all(|selection| matches!(
            selection,
            FragmentSelection::Sparse(_) | FragmentSelection::Range { .. }
        )));
        assert_eq!(
            prepared.selected_indices(input.iter()),
            mask.selected_indices(input.iter())
        );
        let mut offsets = vec![u32::MAX];
        prepared.selected_offsets_into(&input, &mut offsets);
        assert_eq!(
            offsets
                .iter()
                .map(|&offset| u64::from(offset))
                .collect::<Vec<_>>(),
            mask.selected_indices(input.iter())
        );
        prepared.selected_offsets_into(&[], &mut offsets);
        assert!(offsets.is_empty());
    }
}

#[test]
fn prepared_mask_bounds_extra_dense_allocations() {
    let mut rows = RowAddrTreeMap::new();
    for fragment in 0..40 {
        rows.insert_bitmap(fragment, RoaringBitmap::from_iter([0, 999999]));
    }
    let input = (0..40)
        .flat_map(|fragment| {
            [0, 1, 999998, 999999, 1000000]
                .map(move |row| u64::from(RowAddress::new_from_parts(fragment, row)))
        })
        .collect::<Vec<_>>();
    for mask in [
        RowAddrMask::AllowList(rows.clone()),
        RowAddrMask::BlockList(rows),
    ] {
        let prepared = PreparedRowAddrMask::new(&mask);
        let dense_bytes: usize = prepared
            .fragments
            .values()
            .map(|selection| match selection {
                FragmentSelection::Dense { words, .. } => words.len() * 8,
                _ => 0,
            })
            .sum();
        assert!(dense_bytes > 0 && dense_bytes as u64 <= EXTRA_DENSE_BUDGET);
        assert!(
            prepared
                .fragments
                .values()
                .any(|selection| matches!(selection, FragmentSelection::Sparse(_)))
        );
        assert!(matches!(
            prepared.fragments.get(&0),
            Some(FragmentSelection::Dense { .. })
        ));
        assert_eq!(
            prepared.selected_indices(input.iter()),
            mask.selected_indices(input.iter())
        );
        let mut offsets = vec![u32::MAX];
        prepared.selected_offsets_into(&input, &mut offsets);
        assert_eq!(
            offsets
                .iter()
                .map(|&offset| u64::from(offset))
                .collect::<Vec<_>>(),
            mask.selected_indices(input.iter())
        );
        prepared.selected_offsets_into(&[], &mut offsets);
        assert!(offsets.is_empty());
    }
}

#[test]
fn prepared_mask_preserves_membership() {
    let mut rows = RowAddrTreeMap::new();
    let mut runs = RoaringBitmap::from_iter((0..32768).filter(|row| row % 64 < 32));
    runs.optimize();
    rows.insert_bitmap(7, runs);
    rows.insert_fragment(8);
    rows.insert_bitmap(9, RoaringBitmap::from_iter([0, u32::MAX - 1]));
    rows.insert_bitmap(10, RoaringBitmap::full());
    rows.insert_bitmap(11, RoaringBitmap::from_iter([65, 67, 128, 192]));
    let mut input = (0..33000)
        .map(|row| u64::from(RowAddress::new_from_parts(7, row)))
        .collect::<Vec<_>>();
    input.extend(
        [
            0,
            1,
            63,
            64,
            65,
            66,
            67,
            127,
            128,
            191,
            192,
            193,
            u32::MAX - 1,
            u32::MAX,
        ]
        .into_iter()
        .flat_map(|row| {
            (8..=12).map(move |fragment| u64::from(RowAddress::new_from_parts(fragment, row)))
        }),
    );
    input.extend([input[0], RowAddress::TOMBSTONE_ROW]);
    for mask in [
        RowAddrMask::AllowList(rows.clone()),
        RowAddrMask::BlockList(rows),
    ] {
        let prepared = PreparedRowAddrMask::new(&mask);
        assert!(matches!(
            prepared.fragments.get(&7),
            Some(FragmentSelection::Dense { .. })
        ));
        assert!(matches!(
            prepared.fragments.get(&9),
            Some(FragmentSelection::Sparse(_))
        ));
        assert!(matches!(
            prepared.fragments.get(&10),
            Some(FragmentSelection::Full)
        ));
        let expected = input
            .iter()
            .map(|&row| row != RowAddress::TOMBSTONE_ROW && mask.selected(row))
            .collect::<Vec<_>>();
        assert_eq!(prepared.acceptance(input.iter()), expected);
        assert_eq!(
            prepared.selected_indices(input.iter()),
            mask.selected_indices(input.iter())
        );
        let mut offsets = vec![u32::MAX];
        prepared.selected_offsets_into(&input, &mut offsets);
        assert_eq!(
            offsets
                .iter()
                .map(|&offset| u64::from(offset))
                .collect::<Vec<_>>(),
            mask.selected_indices(input.iter())
        );
        prepared.selected_offsets_into(&[], &mut offsets);
        assert!(offsets.is_empty());
    }
}

#[test]
fn prepared_mask_preserves_empty_masks_and_long_ranges() {
    let mut rows = RowAddrTreeMap::new();
    let mut range = RoaringBitmap::new();
    range.insert_range(0..10_000_000);
    range.optimize();
    rows.insert_bitmap(3, range);
    let prepared = PreparedRowAddrMask::new(&RowAddrMask::AllowList(rows));
    assert!(matches!(
        prepared.fragments.get(&3),
        Some(FragmentSelection::Range { .. })
    ));
    let input = [
        0,
        u64::from(RowAddress::new_from_parts(3, 5)),
        RowAddress::TOMBSTONE_ROW,
    ];
    for mask in [RowAddrMask::all_rows(), RowAddrMask::allow_nothing()] {
        let prepared = PreparedRowAddrMask::new(&mask);
        let expected = input
            .iter()
            .map(|&row| row != RowAddress::TOMBSTONE_ROW && mask.selected(row))
            .collect::<Vec<_>>();
        assert_eq!(prepared.acceptance(input.iter()), expected);
        assert_eq!(
            prepared.selected_indices(input.iter()),
            mask.selected_indices(input.iter())
        );
        let mut offsets = vec![u32::MAX];
        prepared.selected_offsets_into(&input, &mut offsets);
        assert_eq!(
            offsets
                .iter()
                .map(|&offset| u64::from(offset))
                .collect::<Vec<_>>(),
            mask.selected_indices(input.iter())
        );
        prepared.selected_offsets_into(&[], &mut offsets);
        assert!(offsets.is_empty());
    }
}
const BROAD_FRAGMENTS: u32 = 128;
const BROAD_FRAGMENT_ROWS: u32 = 1_000_000;
/// Rows per probe of [`broad_mask_and_probes`]. The dataset and segment
/// prefilters prepare a lookup mask only after 65,536 probed rows, which their
/// tests reach by filtering the first probe twice.
const BROAD_PROBE_ROWS: u64 = 32_768;

/// Half of every fragment's rows, in runs of 32, so each fragment is cheap as
/// roaring but expensive to expand into dense words.
fn broad_rows(fragments: u32) -> RowAddrTreeMap {
    let mut bitmap = RoaringBitmap::from_iter((0..BROAD_FRAGMENT_ROWS).filter(|row| row % 64 < 32));
    bitmap.optimize();
    let mut rows = RowAddrTreeMap::new();
    for fragment in 0..fragments {
        rows.insert_bitmap(fragment, bitmap.clone());
    }
    rows
}

pub fn broad_mask_and_probes() -> (Arc<RowAddrMask>, Vec<Vec<u64>>) {
    let domain = u64::from(BROAD_FRAGMENTS) * u64::from(BROAD_FRAGMENT_ROWS);
    let fragment_rows = u64::from(BROAD_FRAGMENT_ROWS);
    let probes = (0..2_u64)
        .map(|partition| {
            let mut rows = (0..BROAD_PROBE_ROWS)
                .map(|row| {
                    let sample = ((row * 2 + partition) * 911) % domain;
                    ((sample / fragment_rows) << 32) | (sample % fragment_rows)
                })
                .collect::<Vec<_>>();
            rows.sort_unstable();
            rows
        })
        .collect();
    (
        Arc::new(RowAddrMask::from_allowed(broad_rows(BROAD_FRAGMENTS))),
        probes,
    )
}

#[test]
fn prepared_mask_keeps_large_domains_in_roaring() {
    let (allow, probes) = broad_mask_and_probes();
    let RowAddrMask::AllowList(rows) = allow.as_ref() else {
        unreachable!()
    };
    for mask in [
        allow.clone(),
        Arc::new(RowAddrMask::from_block(rows.clone())),
    ] {
        let lookup = PreparedRowAddrMask::for_probe_rows(mask.clone(), probes[0].len());
        assert!(Arc::ptr_eq(lookup.original_mask().unwrap(), &mask));
        assert!(lookup.fragments.is_empty());
        let mut offsets = Vec::new();
        for probe in &probes {
            lookup.selected_offsets_into(probe, &mut offsets);
            assert_eq!(
                offsets
                    .iter()
                    .map(|&row| u64::from(row))
                    .collect::<Vec<_>>(),
                mask.selected_indices(probe.iter())
            );
            assert_eq!(
                lookup.selected_indices(probe.iter()),
                mask.selected_indices(probe.iter())
            );
            assert_eq!(
                lookup.acceptance(probe.iter()),
                probe
                    .iter()
                    .map(|&row| row != RowAddress::TOMBSTONE_ROW && mask.selected(row))
                    .collect::<Vec<_>>()
            );
        }
        assert_eq!(lookup.acceptance([u64::MAX].iter()), vec![false]);
    }

    // The word budget keeps the domain in roaring, not MAX_TOTAL_DENSE_BYTES:
    // the fragments that fit under the dense cap still stay in roaring, and
    // are prepared once twice the rows are probed to pay for them.
    let dense_fragment_bytes = u64::from(BROAD_FRAGMENT_ROWS).div_ceil(64) * 8;
    let capped = Arc::new(RowAddrMask::from_allowed(broad_rows(
        (MAX_TOTAL_DENSE_BYTES / dense_fragment_bytes) as u32,
    )));
    let probe_rows = probes[0].len();
    assert!(
        PreparedRowAddrMask::for_probe_rows(capped.clone(), probe_rows)
            .original_mask()
            .is_some()
    );
    assert!(
        PreparedRowAddrMask::for_probe_rows(capped, 2 * probe_rows)
            .original_mask()
            .is_none()
    );
}

#[test]
fn prepared_mask_admits_10m_stable_row_id_dense_and_handles_4096_boundary() {
    // 10M scattered stable row IDs in fragment key 0 (~1.25 MiB dense < 8 MiB cap).
    let mut rows = RowAddrTreeMap::new();
    let mut raw_4096 = vec![0u8; 8192];
    for i in 0..4096usize {
        let bit = i * 16;
        raw_4096[bit / 8] |= 1u8 << (bit % 8);
    }
    let mut bm = RoaringBitmap::from_lsb0_bytes(0, &raw_4096);
    assert_eq!(bm.len(), 4096);
    // Add dense scattered rows across [65_536, 10_000_000) so containers 1..153
    // are genuine Bitmap containers (60% scattered, matching 10M filtered IVF_RQ).
    let mut dense_chunk = vec![0u8; 8192];
    for i in 0..65_536usize {
        if i % 5 < 3 {
            dense_chunk[i / 8] |= 1u8 << (i % 8);
        }
    }
    for c in 1u32..153 {
        bm |= RoaringBitmap::from_lsb0_bytes(c * 65_536, &dense_chunk);
    }
    rows.insert_bitmap(0, bm);
    let mask = Arc::new(RowAddrMask::from_allowed(rows));

    // Cumulative 65,536 probed rows admits the 1.25 MiB dense lookup mask.
    let lookup = PreparedRowAddrMask::for_probe_rows(mask.clone(), 65_536);
    assert!(lookup.original_mask().is_none());
    assert!(matches!(
        lookup.fragments.get(&0),
        Some(FragmentSelection::Dense { .. })
    ));

    // Verify exact membership across container 0 (non-canonical 4096) and higher containers.
    let mut probe: Vec<u64> = (0..65_536u64).step_by(3).collect();
    probe.extend((65_536..10_000_000u64).step_by(1_009));
    let mut offsets = Vec::new();
    lookup.selected_offsets_into(&probe, &mut offsets);
    assert_eq!(
        offsets.iter().map(|&o| u64::from(o)).collect::<Vec<_>>(),
        mask.selected_indices(probe.iter())
    );
}
