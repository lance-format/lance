// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::ops::Range;

use lance_core::{Error, Result};
use proptest::prelude::*;
use rstest::rstest;

use super::{encode_holes_slice, encode_sorted_gaps, prev_zero_bit, take_bitmap};
use crate::rowids::bitmap::Bitmap;
use crate::rowids::encoded_array::EncodedU64Array;
use crate::rowids::runs::HoleRuns;
use crate::rowids::segment::U64Segment;
use crate::rowids::{RowIdSequence, read_row_ids, rechunk_sequences, write_row_ids};

/// Independent reference model matching the pre-change rechunk contract:
/// preserves empty segment boundaries, slices every piece through
/// `U64Segment::from_slice` (or `slice` for malformed segments), and merges
/// adjacent ranges only via `RowIdSequence::extend`.
fn reference_rechunk(
    sequences: Vec<RowIdSequence>,
    chunk_sizes: Vec<u64>,
    allow_incomplete: bool,
    malformed: bool,
) -> Result<Vec<RowIdSequence>> {
    let total_chunks = chunk_sizes.len();
    let mut segments = sequences
        .into_iter()
        .flat_map(|seq| seq.0.into_iter())
        .map(|seg| {
            let values = if malformed {
                None
            } else {
                Some(seg.iter().collect::<Vec<_>>())
            };
            (seg, values)
        })
        .peekable();

    let too_few = |idx: usize, expected: u64, remaining: u64| {
        Error::invalid_input(format!(
            "Got too few segments for chunk {idx}. Expected chunk size: {expected}, remaining needed: {remaining}"
        ))
    };
    let too_many = |processed: usize, total: usize| {
        Error::invalid_input(format!(
            "Got too many segments for the provided chunk lengths. Processed {processed} chunks out of {total} expected"
        ))
    };

    let mut out = Vec::with_capacity(total_chunks);
    let mut offset = 0_usize;

    for (idx, chunk_size) in chunk_sizes.into_iter().enumerate() {
        let mut seq = RowIdSequence::new();
        let mut remaining = chunk_size;

        while remaining > 0 {
            let seg_rem = segments.peek().map_or(0, |(seg, vals)| match vals {
                Some(v) => v.len() as u64 - offset as u64,
                None => seg.len() as u64 - offset as u64,
            });
            if seg_rem == 0 {
                if segments.next().is_some() {
                    offset = 0;
                    continue;
                }
                if allow_incomplete {
                    break;
                }
                return Err(too_few(idx, chunk_size, remaining));
            }
            let take = remaining.min(seg_rem) as usize;
            let piece = if remaining < seg_rem {
                let (seg, vals) = segments.peek().unwrap();
                let piece = match vals {
                    Some(v) => U64Segment::from_slice(&v[offset..offset + take]),
                    None => seg.slice(offset, take),
                };
                offset += take;
                piece
            } else {
                let (seg, vals) = segments.next().unwrap();
                let piece = match vals {
                    Some(v) => U64Segment::from_slice(&v[offset..offset + take]),
                    None => seg.slice(offset, take),
                };
                offset = 0;
                piece
            };
            seq.extend(RowIdSequence(vec![piece]));
            remaining -= take as u64;
        }
        out.push(seq);
    }

    if segments.peek().is_some() {
        return Err(too_many(out.len(), total_chunks));
    }
    Ok(out)
}

fn error_payload(err: &Error) -> (&'static str, String) {
    match err {
        Error::InvalidInput { source, .. } => ("InvalidInput", source.to_string()),
        other => panic!("expected InvalidInput, got {other:?}"),
    }
}

fn assert_rechunk_parity(
    sequences: Vec<RowIdSequence>,
    chunk_sizes: Vec<u64>,
    allow_incomplete: bool,
    check_reencode: bool,
) {
    let raw_ids: Vec<u64> = sequences.iter().flat_map(|s| s.iter()).collect();
    let expected = reference_rechunk(
        sequences.clone(),
        chunk_sizes.clone(),
        allow_incomplete,
        false,
    );
    let actual = rechunk_sequences(sequences, chunk_sizes.clone(), allow_incomplete);

    match (actual, expected) {
        (Ok(act), Ok(exp)) => {
            assert_eq!(act, exp);
            assert_eq!(act.len(), chunk_sizes.len());
            let mut flat_actual = Vec::new();
            for (chunk, expected_chunk) in act.iter().zip(&exp) {
                let actual_bytes = write_row_ids(chunk);
                let expected_bytes = write_row_ids(expected_chunk);
                assert_eq!(actual_bytes, expected_bytes);
                let round_tripped = read_row_ids(&actual_bytes).unwrap();
                let chunk_ids: Vec<u64> = chunk.iter().collect();
                assert_eq!(round_tripped.iter().collect::<Vec<_>>(), chunk_ids);
                assert_eq!(chunk.len() as usize, chunk_ids.len());
                flat_actual.extend(chunk_ids);
                if check_reencode {
                    assert_eq!(
                        chunk.reencode().iter().collect::<Vec<_>>(),
                        expected_chunk.reencode().iter().collect::<Vec<_>>()
                    );
                }
            }
            assert_eq!(flat_actual, raw_ids[..flat_actual.len()]);
        }
        (Err(act_err), Err(exp_err)) => {
            assert_eq!(error_payload(&act_err), error_payload(&exp_err));
        }
        (act, exp) => panic!("result mismatch: actual={act:?}, expected={exp:?}"),
    }
}

fn assert_malformed_parity(
    sequences: Vec<RowIdSequence>,
    chunk_sizes: Vec<u64>,
    allow_incomplete: bool,
) {
    let expected = reference_rechunk(
        sequences.clone(),
        chunk_sizes.clone(),
        allow_incomplete,
        true,
    );
    let actual = rechunk_sequences(sequences, chunk_sizes, allow_incomplete);
    match (actual, expected) {
        (Ok(act), Ok(exp)) => assert_eq!(act, exp),
        (Err(act_err), Err(exp_err)) => {
            assert_eq!(error_payload(&act_err), error_payload(&exp_err));
        }
        (act, exp) => panic!("malformed mismatch: actual={act:?}, expected={exp:?}"),
    }
}

#[test]
fn test_bitmap_copy_window_matches_bitmap_slice() {
    let len = 141_usize;
    let mut bitmap = Bitmap::new_empty(len);
    for i in 0..len {
        if i % 3 == 0 || i % 7 == 1 {
            bitmap.set(i);
        }
    }
    let starts = [0_usize, 1, 7, 8, 9, 63, 64, 65, 133, 140];
    let window_lens = [1_usize, 7, 8, 9, 15, 64, 65];
    for &start in &starts {
        for &wlen in &window_lens {
            if start + wlen > len {
                continue;
            }
            let fast = bitmap.copy_window(start, wlen);
            let oracle = Bitmap::from(bitmap.slice(start, wlen));
            assert_eq!(fast, oracle, "start={start}, len={wlen}");
            assert_eq!(fast.bytes().len(), wlen.div_ceil(8));
            assert!(fast.has_valid_padding(), "start={start}, len={wlen}");
        }
    }
}

#[test]
fn test_empty_excess_and_zero_chunk_contracts() {
    assert_rechunk_parity(vec![], vec![], false, true);
    assert_rechunk_parity(vec![], vec![0, 0], false, true);
    assert_rechunk_parity(vec![], vec![0, 0], true, true);

    // Trailing empty segment differs from an empty RowIdSequence.
    let trailing_empty_seg = vec![RowIdSequence::from(0..2), RowIdSequence::from(9..9)];
    assert_rechunk_parity(trailing_empty_seg.clone(), vec![2], false, true);
    assert_rechunk_parity(trailing_empty_seg.clone(), vec![2], true, true);
    assert_rechunk_parity(trailing_empty_seg.clone(), vec![2, 0], false, true);
    assert_rechunk_parity(trailing_empty_seg.clone(), vec![3], false, true);
    assert_rechunk_parity(trailing_empty_seg, vec![3], true, true);

    let trailing_empty_seq = vec![RowIdSequence::from(0..2), RowIdSequence::new()];
    assert_rechunk_parity(trailing_empty_seq, vec![2], false, true);

    // Deficit and excess errors match payloads in both modes.
    assert_rechunk_parity(
        vec![RowIdSequence::from(0..2)],
        vec![1, 3, 0, 2],
        false,
        true,
    );
    assert_rechunk_parity(
        vec![RowIdSequence::from(0..2)],
        vec![1, 3, 0, 2],
        true,
        true,
    );
    assert_rechunk_parity(vec![RowIdSequence::from(0..3)], vec![2], false, true);
    assert_rechunk_parity(vec![RowIdSequence::from(0..3)], vec![2], true, true);

    // Huge single request with tiny input must not allocate request size.
    assert_rechunk_parity(vec![RowIdSequence::from(0..1)], vec![u64::MAX], false, true);
    assert_rechunk_parity(vec![RowIdSequence::from(0..1)], vec![u64::MAX], true, true);

    // Adjacent ranges merge within one output only; reverse/overlap/repeat stay ordered.
    assert_rechunk_parity(
        vec![
            RowIdSequence::from(10..15),
            RowIdSequence::from(15..20),
            RowIdSequence::from(0..5),
            RowIdSequence::from(3..7),
        ],
        vec![8, 6, 4],
        false,
        false,
    );
    // Repeated singletons across segments and unsorted array with duplicate.
    assert_rechunk_parity(
        vec![
            RowIdSequence::from(5..6),
            RowIdSequence::from(5..6),
            RowIdSequence(vec![U64Segment::Array(vec![8, 3, 8].into())]),
        ],
        vec![1, 1, 3],
        false,
        false,
    );

    // Unsorted array with a locally increasing interior subslice.
    let unsorted = RowIdSequence(vec![U64Segment::Array(vec![20, 1, 2, 3, 15].into())]);
    let split_unsorted = rechunk_sequences([unsorted.clone()], [1, 3, 1], false).unwrap();
    assert!(matches!(
        split_unsorted[1].segments(),
        [U64Segment::Range(r)] if *r == (1..4)
    ));
    assert_rechunk_parity(vec![unsorted], vec![1, 3, 1], false, true);
}

#[rstest]
#[case::holes_beat_tied_bitmap(
    // Span 32 with 1 hole: holes = 24 + 4 = 28, bitmap = 24 + 4 = 28.
    (0..32_u64).filter(|&x| x != 10).collect::<Vec<_>>(),
    vec![31],
)]
#[case::bitmap_beats_tied_array(
    // IDs [0, 31]: bitmap = 24 + 4 = 28, sorted array = 24 + 4 = 28.
    vec![0_u64, 31],
    vec![2],
)]
#[case::u16_u32_boundary(
    vec![0_u64, 65_535, 65_536, u32::MAX as u64, u32::MAX as u64 + 1],
    vec![2, 2, 1],
)]
#[case::u64_max_boundary(
    vec![u64::MAX - 3, u64::MAX - 1, u64::MAX],
    vec![1, 2],
)]
fn test_cost_ties_and_width_boundaries(#[case] ids: Vec<u64>, #[case] chunk_sizes: Vec<u64>) {
    let seq = RowIdSequence::from(ids.as_slice());
    assert_rechunk_parity(vec![seq], chunk_sizes, false, true);
}

#[test]
fn test_ranges_holes_bitmap_transitions_and_large_gap() {
    // Huge gap inside Ranges must not materialize the gap.
    let huge_gap = U64Segment::from_sorted_ranges(&[10..15, 1_000_000_010..1_000_000_015]).unwrap();
    let seg_seq = RowIdSequence(vec![huge_gap]);
    let split = rechunk_sequences([seg_seq], [3, 4, 3], false).unwrap();
    assert_eq!(split[0].iter().collect::<Vec<_>>(), vec![10, 11, 12]);
    assert_eq!(
        split[1].iter().collect::<Vec<_>>(),
        vec![13, 14, 1_000_000_010, 1_000_000_011]
    );
    assert_eq!(
        split[2].iter().collect::<Vec<_>>(),
        vec![1_000_000_012, 1_000_000_013, 1_000_000_014]
    );
    assert!(matches!(split[0].segments(), [U64Segment::Range(_)]));
    assert!(matches!(split[1].segments(), [U64Segment::SortedArray(_)]));
    assert!(matches!(split[2].segments(), [U64Segment::Range(_)]));

    // Clustered runs cut on run boundaries and mid-runs.
    let runs = U64Segment::from_sorted_ranges(&[100..108, 120..124, 140..172, 174..206]).unwrap();
    assert_rechunk_parity(
        vec![RowIdSequence(vec![runs])],
        vec![4, 4, 4, 1, 30, 1, 32],
        false,
        true,
    );

    // Two distinct bitmaps back-to-back must not leak cursor state.
    let mut bm1 = Bitmap::new_full(24);
    bm1.clear(3);
    bm1.clear(11);
    let mut bm2 = Bitmap::new_full(17);
    bm2.clear(1);
    bm2.clear(8);
    bm2.clear(15);
    assert_rechunk_parity(
        vec![RowIdSequence(vec![
            U64Segment::RangeWithBitmap {
                range: 50..74,
                bitmap: bm1,
            },
            U64Segment::RangeWithBitmap {
                range: 200..217,
                bitmap: bm2,
            },
        ])],
        vec![5, 10, 7, 5, 5, 4],
        false,
        true,
    );

    // Range ending at u64::MAX stays O(1) and exact.
    assert_rechunk_parity(
        vec![RowIdSequence::from((u64::MAX - 10)..u64::MAX)],
        vec![4, 6],
        false,
        true,
    );

    // Standalone U64Segment::slice behavior stays unchanged for empty and OOB.
    let seg = U64Segment::Range(5..10);
    assert_eq!(seg.slice(0, 0), U64Segment::Range(0..0));
    assert_eq!(seg.slice(3, 10), U64Segment::Range(8..10));
}

#[test]
fn test_malformed_metadata_falls_back_to_slice() {
    // Unsorted holes and out-of-range hole.
    let bad_holes = U64Segment::RangeWithHoles {
        range: 10..20,
        holes: EncodedU64Array::U64(vec![15, 12]),
    };
    assert_malformed_parity(vec![RowIdSequence(vec![bad_holes])], vec![3, 5], false);

    // Bitmap with nonzero padding bits; clear two valid bits first so
    // count_ones() stays <= len and count_zeros() does not underflow.
    let mut padded = Bitmap::new_full(10);
    padded.clear(2);
    padded.clear(5);
    padded.data[1] |= 0b1100_0000;
    let bad_bm = U64Segment::RangeWithBitmap {
        range: 0..10,
        bitmap: padded,
    };
    assert_malformed_parity(vec![RowIdSequence(vec![bad_bm])], vec![4, 6], false);

    // Bitmap with mismatched range length.
    let short_bm = U64Segment::RangeWithBitmap {
        range: 0..12,
        bitmap: Bitmap::new_full(10),
    };
    assert_malformed_parity(vec![RowIdSequence(vec![short_bm])], vec![5, 7], false);

    // Ranges with mismatched span.
    let runs = HoleRuns::try_new(10, vec![3], vec![5]).unwrap();
    let bad_ranges = U64Segment::Ranges { range: 0..12, runs };
    assert_malformed_parity(vec![RowIdSequence(vec![bad_ranges])], vec![4, 4], false);
}

#[test]
fn test_masks_and_max_row_id_as_data() {
    let mut masked_bitmap = RowIdSequence::from(0..64);
    let dels: Vec<u32> = (0..64_u32).filter(|i| i % 3 == 0).collect();
    masked_bitmap.mask(dels).unwrap();
    let raw_live: Vec<u64> = (0..64_u64).filter(|i| i % 3 != 0).collect();
    let chunks = rechunk_sequences([masked_bitmap], [10, 12, 20], false).unwrap();
    assert_eq!(
        chunks.iter().flat_map(|c| c.iter()).collect::<Vec<_>>(),
        raw_live
    );

    // u64::MAX is ordinary data in RowIdSequence, never filtered as a tombstone.
    let max_seq = RowIdSequence(vec![U64Segment::SortedArray(
        vec![u64::MAX - 2, u64::MAX - 1, u64::MAX].into(),
    )]);
    assert_rechunk_parity(vec![max_seq], vec![1, 2], false, true);
}

#[derive(Clone, Copy, Debug)]
enum GenSegKind {
    Range,
    Holes,
    Bitmap,
    Ranges,
    SortedArray,
    Array,
}

fn build_segment(kind: GenSegKind, base: u64, mask_bits: &[bool]) -> U64Segment {
    let live: Vec<u64> = mask_bits
        .iter()
        .enumerate()
        .filter_map(|(i, &present)| present.then_some(base + i as u64))
        .collect();
    match kind {
        GenSegKind::Range => U64Segment::Range(base..(base + mask_bits.len() as u64)),
        GenSegKind::Holes => {
            let holes: Vec<u64> = mask_bits
                .iter()
                .enumerate()
                .filter_map(|(i, &present)| (!present).then_some(base + i as u64))
                .collect();
            U64Segment::RangeWithHoles {
                range: base..(base + mask_bits.len() as u64),
                holes: EncodedU64Array::from(holes),
            }
        }
        GenSegKind::Bitmap => U64Segment::RangeWithBitmap {
            range: base..(base + mask_bits.len() as u64),
            bitmap: Bitmap::from(mask_bits),
        },
        GenSegKind::Ranges => {
            let mut ranges: Vec<Range<u64>> = Vec::new();
            let mut start: Option<u64> = None;
            for (i, &present) in mask_bits.iter().enumerate() {
                let id = base + i as u64;
                if present {
                    start.get_or_insert(id);
                } else if let Some(s) = start.take() {
                    ranges.push(s..id);
                }
            }
            if let Some(s) = start {
                ranges.push(s..(base + mask_bits.len() as u64));
            }
            if ranges.len() >= 2 {
                U64Segment::from_sorted_ranges(&ranges).unwrap()
            } else {
                U64Segment::from_slice(&live)
            }
        }
        GenSegKind::SortedArray => U64Segment::SortedArray(EncodedU64Array::from(live)),
        GenSegKind::Array => {
            let mut reversed = live;
            reversed.reverse();
            U64Segment::Array(EncodedU64Array::from(reversed))
        }
    }
}

fn seg_strategy() -> impl Strategy<Value = U64Segment> {
    let kind = prop_oneof![
        Just(GenSegKind::Range),
        Just(GenSegKind::Holes),
        Just(GenSegKind::Bitmap),
        Just(GenSegKind::Ranges),
        Just(GenSegKind::SortedArray),
        Just(GenSegKind::Array),
    ];
    (
        kind,
        prop_oneof![
            Just(0_u64),
            Just(1_u64),
            Just(65_530_u64),
            Just(u32::MAX as u64 - 40),
        ],
        prop::collection::vec(any::<bool>(), 0..96),
    )
        .prop_map(|(kind, base, bits)| build_segment(kind, base, &bits))
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(128))]

    #[test]
    fn proptest_rechunk_matches_oracle(
        segments in prop::collection::vec(seg_strategy(), 0..8),
        cuts in prop::collection::vec(0_u64..48, 0..20),
        allow_incomplete in any::<bool>(),
    ) {
        let sequences: Vec<RowIdSequence> = segments
            .into_iter()
            .map(|seg| RowIdSequence(vec![seg]))
            .collect();
        assert_rechunk_parity(sequences, cuts, allow_incomplete, false);
    }
}

struct SplitRng(u64);

impl SplitRng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn gen_range(&mut self, upper: usize) -> usize {
        if upper == 0 {
            0
        } else {
            (self.next_u64() as usize) % upper
        }
    }
}

#[test]
fn test_seeded_161604_all_variants_and_masks() {
    let mut rng = SplitRng(161_604);
    let kinds = [
        GenSegKind::Range,
        GenSegKind::Holes,
        GenSegKind::Bitmap,
        GenSegKind::Ranges,
        GenSegKind::SortedArray,
        GenSegKind::Array,
    ];
    for _ in 0..128 {
        let num_segs = rng.gen_range(8);
        let mut sequences = Vec::with_capacity(num_segs);
        for _ in 0..num_segs {
            let kind = kinds[rng.gen_range(kinds.len())];
            let len = rng.gen_range(96);
            let base = [0_u64, 7, 65_530, u32::MAX as u64 - 50][rng.gen_range(4)];
            let bits: Vec<bool> = (0..len).map(|_| rng.next_u64() & 1 == 1).collect();
            let mut seq = RowIdSequence(vec![build_segment(kind, base, &bits)]);
            let seq_len = seq.len() as usize;
            if seq_len > 0 && rng.gen_range(2) == 0 {
                let dels: Vec<u32> = (0..seq_len as u32)
                    .filter(|_| rng.gen_range(4) == 0)
                    .collect();
                seq.mask(dels).unwrap();
            }
            sequences.push(seq);
        }
        let num_cuts = rng.gen_range(24);
        let cuts: Vec<u64> = (0..num_cuts).map(|_| rng.gen_range(32) as u64).collect();
        for allow_incomplete in [false, true] {
            assert_rechunk_parity(sequences.clone(), cuts.clone(), allow_incomplete, false);
        }
    }
}

#[test]
fn test_encode_holes_slice_exact_parity() {
    let cases: Vec<(EncodedU64Array, usize, usize)> = vec![
        // Empty slices across all variants
        (
            EncodedU64Array::U16 {
                base: 100,
                offsets: vec![0, 5],
            },
            1,
            1,
        ),
        (
            EncodedU64Array::U32 {
                base: 100,
                offsets: vec![0, 100_000],
            },
            0,
            0,
        ),
        (EncodedU64Array::U64(vec![0, u64::MAX]), 2, 2),
        // Single element from each variant (must encode as U16 { base: v, offsets: [0] })
        (
            EncodedU64Array::U16 {
                base: 500,
                offsets: vec![1, 10, 20],
            },
            1,
            2,
        ),
        (
            EncodedU64Array::U32 {
                base: 10_000,
                offsets: vec![0, 70_000, 90_000],
            },
            1,
            2,
        ),
        (EncodedU64Array::U64(vec![0, u64::MAX - 10, u64::MAX]), 2, 3),
        // U32 sub-slice fitting in U16 (exact boundary u16::MAX)
        (
            EncodedU64Array::U32 {
                base: 1_000,
                offsets: vec![0, 10, 10 + u16::MAX as u32, 100_000],
            },
            1,
            3,
        ),
        // U32 sub-slice at u16::MAX + 1 (must remain U32)
        (
            EncodedU64Array::U32 {
                base: 1_000,
                offsets: vec![0, 10, 10 + u16::MAX as u32 + 1, 200_000],
            },
            1,
            3,
        ),
        // U64 sub-slice demoting to U16, U32 (at u32::MAX), and staying U64 (at u32::MAX + 1)
        (
            EncodedU64Array::U64(vec![
                0,
                50_000,
                50_000 + u16::MAX as u64,
                50_000 + u32::MAX as u64,
                50_000 + u32::MAX as u64 + 1,
                u64::MAX,
            ]),
            1,
            3,
        ),
        (
            EncodedU64Array::U64(vec![
                0,
                50_000,
                50_000 + u16::MAX as u64 + 1,
                50_000 + u32::MAX as u64,
                u64::MAX,
            ]),
            1,
            4,
        ),
        (
            EncodedU64Array::U64(vec![0, 50_000, 50_000 + u32::MAX as u64 + 1, u64::MAX]),
            1,
            3,
        ),
        // Full 0..=u64::MAX span (no overflow)
        (EncodedU64Array::U64(vec![0, u64::MAX]), 0, 2),
    ];

    for (src, lo, hi) in cases {
        let expected_vals: Vec<u64> = (lo..hi).map(|i| src.get(i).unwrap()).collect();
        let expected = EncodedU64Array::from(expected_vals);
        let actual = encode_holes_slice(&src, lo, hi);
        assert_eq!(actual, expected);
    }
}

#[test]
fn test_encode_sorted_gaps_exact_parity() {
    let cases: Vec<Vec<Range<u64>>> = vec![
        vec![],
        vec![5..5, 10..10],
        vec![42..43],
        vec![100..105],
        vec![10..10, 50..52, 60..60, 70..73, 80..80],
        // Exact u16::MAX span vs u16::MAX + 1
        vec![
            1000..1001,
            (1000 + u16::MAX as u64)..(1001 + u16::MAX as u64),
        ],
        vec![
            1000..1001,
            (1001 + u16::MAX as u64)..(1002 + u16::MAX as u64),
        ],
        // Exact u32::MAX span vs u32::MAX + 1
        vec![10..11, (10 + u32::MAX as u64)..(11 + u32::MAX as u64)],
        vec![10..11, (11 + u32::MAX as u64)..(12 + u32::MAX as u64)],
        // High boundary near u64::MAX
        vec![0..1, (u64::MAX - 2)..u64::MAX],
        vec![(u64::MAX - 3)..(u64::MAX - 2), (u64::MAX - 1)..u64::MAX],
    ];

    for gaps in cases {
        let expected_vals: Vec<u64> = gaps.iter().cloned().flatten().collect();
        let n_holes = expected_vals.len();
        let expected = EncodedU64Array::from(expected_vals);
        let actual = encode_sorted_gaps(n_holes, gaps.into_iter());
        assert_eq!(actual, expected);
    }
}

#[test]
fn test_prev_zero_bit_boundaries() {
    // Empty range
    assert_eq!(prev_zero_bit(&[0x00], 5, 5), None);
    assert_eq!(prev_zero_bit(&[0x00], 6, 5), None);
    // All ones in range
    assert_eq!(prev_zero_bit(&[0xFF, 0xFF], 0, 16), None);
    assert_eq!(prev_zero_bit(&[0b1111_1110, 0xFF], 1, 16), None);
    // Single byte, head & tail masks
    assert_eq!(prev_zero_bit(&[0b1111_0111], 0, 8), Some(3));
    assert_eq!(prev_zero_bit(&[0b1111_0111], 3, 4), Some(3));
    assert_eq!(prev_zero_bit(&[0b1111_0111], 4, 8), None);
    assert_eq!(prev_zero_bit(&[0b0111_1111], 0, 7), None);
    assert_eq!(prev_zero_bit(&[0b0111_1111], 0, 8), Some(7));
    // Multi-byte with all-ones tail and all-ones middle
    assert_eq!(prev_zero_bit(&[0b1111_1011, 0xFF, 0xFF], 0, 24), Some(2));
    assert_eq!(prev_zero_bit(&[0b1111_1011, 0xFF, 0xFF], 3, 24), None);
    assert_eq!(prev_zero_bit(&[0xFF, 0b1110_1111, 0xFF], 0, 24), Some(12));
    assert_eq!(prev_zero_bit(&[0xFF, 0xFF, 0b1111_1110], 0, 17), Some(16));
}

#[test]
fn test_take_bitmap_holes_exact_base_and_width() {
    // Single hole far from window start: base MUST be the hole itself (50_000), not x+1 (1).
    let total = 100_000_usize;
    let mut bm = Bitmap::new_full(total);
    bm.clear(50_000);
    let seg = take_bitmap(&(0..total as u64), &bm, 0, (total - 1) as u64, total - 1).unwrap();
    assert_eq!(
        seg,
        U64Segment::RangeWithHoles {
            range: 0..total as u64,
            holes: EncodedU64Array::from(vec![50_000]),
        }
    );

    // Two holes separated by u16::MAX + 1 -> must promote to U32 with base = first hole.
    let mut bm2 = Bitmap::new_full(total);
    let h1 = 10_000_usize;
    let h2 = h1 + u16::MAX as usize + 1;
    bm2.clear(h1);
    bm2.clear(h2);
    let seg2 = take_bitmap(&(5..5 + total as u64), &bm2, 5, 4 + total as u64, total - 2).unwrap();
    assert_eq!(
        seg2,
        U64Segment::RangeWithHoles {
            range: 5..(5 + total as u64),
            holes: EncodedU64Array::from(vec![5 + h1 as u64, 5 + h2 as u64]),
        }
    );
}
