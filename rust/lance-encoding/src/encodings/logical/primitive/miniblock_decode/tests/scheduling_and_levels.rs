// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;

#[rstest]
#[case::no_levels_with_def(vec![], Some(vec![]), 0, PreambleAction::Absent, 0..1)]
#[case::no_levels_without_def(vec![], None, 0, PreambleAction::Absent, 1..2)]
#[case::skip_without_row_start(vec![0, 0], Some(vec![0, 0]), 2, PreambleAction::Skip, 0..1)]
#[case::take_without_row_start(vec![0, 0], Some(vec![0, 0]), 2, PreambleAction::Take, 0..1)]
#[case::unexpected_preamble(vec![0, 1], None, 2, PreambleAction::Absent, 0..1)]
#[case::reversed_range(vec![1, 0, 1], None, 3, PreambleAction::Absent, std::ops::Range { start: 2, end: 1 })]
#[case::start_past_last_row(vec![1, 0], Some(vec![0, 0]), 2, PreambleAction::Absent, 1..2)]
#[case::start_past_last_row_without_def(vec![1, 0], None, 2, PreambleAction::Absent, 1..2)]
#[case::end_past_last_row(vec![1, 0], Some(vec![0, 0]), 2, PreambleAction::Absent, 0..2)]
#[case::end_past_last_row_without_def(vec![1, 0], None, 2, PreambleAction::Absent, 0..2)]
#[case::end_past_last_row_after_preamble(vec![0, 1, 0], Some(vec![0, 0, 0]), 3, PreambleAction::Skip, 0..2)]
#[case::start_past_last_invisible_row(vec![1, 1], Some(vec![1, 1]), 0, PreambleAction::Absent, 2..3)]
fn test_map_range_rejects_inconsistent_levels(
    #[case] rep: Vec<u16>,
    #[case] def: Option<Vec<u16>>,
    #[case] total_items: u64,
    #[case] preamble_action: PreambleAction,
    #[case] range: std::ops::Range<u64>,
) {
    let direct = DecodeMiniBlockTask::map_range(
        range.clone(),
        Some(&rep),
        def.as_ref(),
        1,
        0,
        total_items,
        preamble_action,
    );
    let streamed = ChunkRepDefCursor::new(1, 0, total_items).map_range(
        range,
        Some(&rep),
        def.as_deref(),
        preamble_action,
    );
    for result in [direct, streamed] {
        let error = result.expect_err("levels that cannot hold the requested rows must fail");
        assert!(
            matches!(error, lance_core::Error::CorruptFile { .. }),
            "unexpected error: {error:?}"
        );
    }
}

#[test]
fn test_map_range() {
    // Null in the middle
    // [[A, B, C], [D, E], NULL, [F, G, H]]
    let rep = Some(vec![1, 0, 0, 1, 0, 1, 1, 0, 0]);
    let def = Some(vec![0, 0, 0, 0, 0, 1, 0, 0, 0]);
    let max_visible_def = 0;
    let total_items = 8;
    let max_rep = 1;

    let check = |range, expected_item_range, expected_level_range| {
        let (item_range, level_range) = DecodeMiniBlockTask::map_range(
            range,
            rep.as_ref(),
            def.as_ref(),
            max_rep,
            max_visible_def,
            total_items,
            PreambleAction::Absent,
        )
        .unwrap();
        assert_eq!(item_range, expected_item_range);
        assert_eq!(level_range, expected_level_range);
    };

    check(0..0, 0..0, 0..0);
    check(0..1, 0..3, 0..3);
    check(1..2, 3..5, 3..5);
    check(2..3, 5..5, 5..6);
    check(3..4, 5..8, 6..9);
    check(0..2, 0..5, 0..5);
    check(1..3, 3..5, 3..6);
    check(2..4, 5..8, 5..9);
    check(0..3, 0..5, 0..6);
    check(1..4, 3..8, 3..9);
    check(0..4, 0..8, 0..9);

    // Null at start
    // [NULL, [A, B], [C]]
    let rep = Some(vec![1, 1, 0, 1]);
    let def = Some(vec![1, 0, 0, 0]);
    let max_visible_def = 0;
    let total_items = 3;

    let check = |range, expected_item_range, expected_level_range| {
        let (item_range, level_range) = DecodeMiniBlockTask::map_range(
            range,
            rep.as_ref(),
            def.as_ref(),
            max_rep,
            max_visible_def,
            total_items,
            PreambleAction::Absent,
        )
        .unwrap();
        assert_eq!(item_range, expected_item_range);
        assert_eq!(level_range, expected_level_range);
    };

    check(0..1, 0..0, 0..1);
    check(1..2, 0..2, 1..3);
    check(2..3, 2..3, 3..4);
    check(0..2, 0..2, 0..3);
    check(1..3, 0..3, 1..4);
    check(0..3, 0..3, 0..4);

    // Null at end
    // [[A], [B, C], NULL]
    let rep = Some(vec![1, 1, 0, 1]);
    let def = Some(vec![0, 0, 0, 1]);
    let max_visible_def = 0;
    let total_items = 3;

    let check = |range, expected_item_range, expected_level_range| {
        let (item_range, level_range) = DecodeMiniBlockTask::map_range(
            range,
            rep.as_ref(),
            def.as_ref(),
            max_rep,
            max_visible_def,
            total_items,
            PreambleAction::Absent,
        )
        .unwrap();
        assert_eq!(item_range, expected_item_range);
        assert_eq!(level_range, expected_level_range);
    };

    check(0..1, 0..1, 0..1);
    check(1..2, 1..3, 1..3);
    check(2..3, 3..3, 3..4);
    check(0..2, 0..3, 0..3);
    check(1..3, 1..3, 1..4);
    check(0..3, 0..3, 0..4);

    // No nulls, with repetition
    // [[A, B], [C, D], [E, F]]
    let rep = Some(vec![1, 0, 1, 0, 1, 0]);
    let def: Option<&[u16]> = None;
    let max_visible_def = 0;
    let total_items = 6;

    let check = |range, expected_item_range, expected_level_range| {
        let (item_range, level_range) = DecodeMiniBlockTask::map_range(
            range,
            rep.as_ref(),
            def.as_ref(),
            max_rep,
            max_visible_def,
            total_items,
            PreambleAction::Absent,
        )
        .unwrap();
        assert_eq!(item_range, expected_item_range);
        assert_eq!(level_range, expected_level_range);
    };

    check(0..1, 0..2, 0..2);
    check(1..2, 2..4, 2..4);
    check(2..3, 4..6, 4..6);
    check(0..2, 0..4, 0..4);
    check(1..3, 2..6, 2..6);
    check(0..3, 0..6, 0..6);

    // No repetition, with nulls (this case is trivial)
    // [A, B, NULL, C]
    let rep: Option<&[u16]> = None;
    let def = Some(vec![0, 0, 1, 0]);
    let max_visible_def = 1;
    let total_items = 4;

    let check = |range, expected_item_range, expected_level_range| {
        let (item_range, level_range) = DecodeMiniBlockTask::map_range(
            range,
            rep.as_ref(),
            def.as_ref(),
            max_rep,
            max_visible_def,
            total_items,
            PreambleAction::Absent,
        )
        .unwrap();
        assert_eq!(item_range, expected_item_range);
        assert_eq!(level_range, expected_level_range);
    };

    check(0..1, 0..1, 0..1);
    check(1..2, 1..2, 1..2);
    check(2..3, 2..3, 2..3);
    check(0..2, 0..2, 0..2);
    check(1..3, 1..3, 1..3);
    check(0..3, 0..3, 0..3);

    // Tricky case, this chunk is a continuation and starts with a rep-index = 0
    // [[..., A] [B, C], NULL]
    //
    // What we do will depend on the preamble action
    let rep = Some(vec![0, 1, 0, 1]);
    let def = Some(vec![0, 0, 0, 1]);
    let max_visible_def = 0;
    let total_items = 3;

    let check = |range, expected_item_range, expected_level_range| {
        let (item_range, level_range) = DecodeMiniBlockTask::map_range(
            range,
            rep.as_ref(),
            def.as_ref(),
            max_rep,
            max_visible_def,
            total_items,
            PreambleAction::Take,
        )
        .unwrap();
        assert_eq!(item_range, expected_item_range);
        assert_eq!(level_range, expected_level_range);
    };

    // If we are taking the preamble then the range must start at 0
    check(0..1, 0..3, 0..3);
    check(0..2, 0..3, 0..4);

    let check = |range, expected_item_range, expected_level_range| {
        let (item_range, level_range) = DecodeMiniBlockTask::map_range(
            range,
            rep.as_ref(),
            def.as_ref(),
            max_rep,
            max_visible_def,
            total_items,
            PreambleAction::Skip,
        )
        .unwrap();
        assert_eq!(item_range, expected_item_range);
        assert_eq!(level_range, expected_level_range);
    };

    check(0..0, 1..1, 1..1);
    check(0..1, 1..3, 1..3);
    check(1..2, 3..3, 3..4);
    check(0..2, 1..3, 1..4);

    // Another preamble case but now it doesn't end with a new list
    // [[..., A], NULL, [D, E]]
    //
    // What we do will depend on the preamble action
    let rep = Some(vec![0, 1, 1, 0]);
    let def = Some(vec![0, 1, 0, 0]);
    let max_visible_def = 0;
    let total_items = 4;

    let check = |range, expected_item_range, expected_level_range| {
        let (item_range, level_range) = DecodeMiniBlockTask::map_range(
            range,
            rep.as_ref(),
            def.as_ref(),
            max_rep,
            max_visible_def,
            total_items,
            PreambleAction::Take,
        )
        .unwrap();
        assert_eq!(item_range, expected_item_range);
        assert_eq!(level_range, expected_level_range);
    };

    // If we are taking the preamble then the range must start at 0
    check(0..1, 0..1, 0..2);
    check(0..2, 0..3, 0..4);

    let check = |range, expected_item_range, expected_level_range| {
        let (item_range, level_range) = DecodeMiniBlockTask::map_range(
            range,
            rep.as_ref(),
            def.as_ref(),
            max_rep,
            max_visible_def,
            total_items,
            PreambleAction::Skip,
        )
        .unwrap();
        assert_eq!(item_range, expected_item_range);
        assert_eq!(level_range, expected_level_range);
    };

    // If we are taking the preamble then the range must start at 0
    check(0..1, 1..1, 1..2);
    check(1..2, 1..3, 2..4);
    check(0..2, 1..3, 1..4);

    // Now a preamble case without any definition levels
    // [[..., A] [B, C], [D]]
    let rep = Some(vec![0, 1, 0, 1]);
    let def: Option<Vec<u16>> = None;
    let max_visible_def = 0;
    let total_items = 4;

    let check = |range, expected_item_range, expected_level_range| {
        let (item_range, level_range) = DecodeMiniBlockTask::map_range(
            range,
            rep.as_ref(),
            def.as_ref(),
            max_rep,
            max_visible_def,
            total_items,
            PreambleAction::Take,
        )
        .unwrap();
        assert_eq!(item_range, expected_item_range);
        assert_eq!(level_range, expected_level_range);
    };

    // If we are taking the preamble then the range must start at 0
    check(0..1, 0..3, 0..3);
    check(0..2, 0..4, 0..4);

    let check = |range, expected_item_range, expected_level_range| {
        let (item_range, level_range) = DecodeMiniBlockTask::map_range(
            range,
            rep.as_ref(),
            def.as_ref(),
            max_rep,
            max_visible_def,
            total_items,
            PreambleAction::Skip,
        )
        .unwrap();
        assert_eq!(item_range, expected_item_range);
        assert_eq!(level_range, expected_level_range);
    };

    check(0..1, 1..3, 1..3);
    check(1..2, 3..4, 3..4);
    check(0..2, 1..4, 1..4);

    // If we have nested lists then non-top level lists may be empty/null
    // and we need to make sure we still handle them as invisible items (we
    // failed to do this previously)
    let rep = Some(vec![2, 1, 2, 0, 1, 2]);
    let def = Some(vec![0, 1, 2, 0, 0, 0]);
    let max_rep = 2;
    let max_visible_def = 0;
    let total_items = 4;

    let check = |range, expected_item_range, expected_level_range| {
        let (item_range, level_range) = DecodeMiniBlockTask::map_range(
            range,
            rep.as_ref(),
            def.as_ref(),
            max_rep,
            max_visible_def,
            total_items,
            PreambleAction::Absent,
        )
        .unwrap();
        assert_eq!(item_range, expected_item_range);
        assert_eq!(level_range, expected_level_range);
    };

    check(0..3, 0..4, 0..6);
    check(0..1, 0..1, 0..2);
    check(1..2, 1..3, 2..5);
    check(2..3, 3..4, 5..6);

    // Invisible items in a preamble that we are taking (regressing a previous failure)
    let rep = Some(vec![0, 0, 1, 0, 1, 1]);
    let def = Some(vec![0, 1, 0, 0, 0, 0]);
    let max_rep = 1;
    let max_visible_def = 0;
    let total_items = 5;

    let check = |range, expected_item_range, expected_level_range| {
        let (item_range, level_range) = DecodeMiniBlockTask::map_range(
            range,
            rep.as_ref(),
            def.as_ref(),
            max_rep,
            max_visible_def,
            total_items,
            PreambleAction::Take,
        )
        .unwrap();
        assert_eq!(item_range, expected_item_range);
        assert_eq!(level_range, expected_level_range);
    };

    check(0..0, 0..1, 0..2);
    check(0..1, 0..3, 0..4);
    check(0..2, 0..4, 0..5);

    // Skip preamble (with invis items) and skip a few rows (with invis items)
    // and then take a few rows but not all the rows
    let rep = Some(vec![0, 1, 0, 1, 0, 1, 0, 1]);
    let def = Some(vec![1, 0, 1, 1, 0, 0, 0, 0]);
    let max_rep = 1;
    let max_visible_def = 0;
    let total_items = 5;

    let check = |range, expected_item_range, expected_level_range| {
        let (item_range, level_range) = DecodeMiniBlockTask::map_range(
            range,
            rep.as_ref(),
            def.as_ref(),
            max_rep,
            max_visible_def,
            total_items,
            PreambleAction::Skip,
        )
        .unwrap();
        assert_eq!(item_range, expected_item_range);
        assert_eq!(level_range, expected_level_range);
    };

    check(2..3, 2..4, 5..7);
}

#[test]
fn test_schedule_instructions() {
    // Convert repetition index to bytes for testing
    let rep_data: Vec<u64> = vec![5, 2, 3, 0, 4, 7, 2, 0];
    let rep_bytes: Vec<u8> = rep_data.iter().flat_map(|v| v.to_le_bytes()).collect();
    let chunk_index = MiniBlockChunkIndex::new_nested_for_test(&rep_bytes, 2);

    let check = |user_ranges, expected_instructions| {
        let instructions = ChunkInstructions::schedule_instructions(&chunk_index, user_ranges);
        assert_eq!(instructions, expected_instructions);
    };

    // The instructions we expect if we're grabbing the whole range
    let expected_take_all = vec![
        ChunkInstructions {
            chunk_idx: 0,
            preamble: PreambleAction::Absent,
            rows_to_skip: 0,
            rows_to_take: 6,
            take_trailer: true,
        },
        ChunkInstructions {
            chunk_idx: 1,
            preamble: PreambleAction::Take,
            rows_to_skip: 0,
            rows_to_take: 2,
            take_trailer: false,
        },
        ChunkInstructions {
            chunk_idx: 2,
            preamble: PreambleAction::Absent,
            rows_to_skip: 0,
            rows_to_take: 5,
            take_trailer: true,
        },
        ChunkInstructions {
            chunk_idx: 3,
            preamble: PreambleAction::Take,
            rows_to_skip: 0,
            rows_to_take: 1,
            take_trailer: false,
        },
    ];

    // Take all as 1 range
    check(&[0..14], expected_take_all.clone());

    // Take all a individual rows
    check(
        &[
            0..1,
            1..2,
            2..3,
            3..4,
            4..5,
            5..6,
            6..7,
            7..8,
            8..9,
            9..10,
            10..11,
            11..12,
            12..13,
            13..14,
        ],
        expected_take_all,
    );

    // Test some partial takes

    // 2 rows in the same chunk but not contiguous
    check(
        &[0..1, 3..4],
        vec![
            ChunkInstructions {
                chunk_idx: 0,
                preamble: PreambleAction::Absent,
                rows_to_skip: 0,
                rows_to_take: 1,
                take_trailer: false,
            },
            ChunkInstructions {
                chunk_idx: 0,
                preamble: PreambleAction::Absent,
                rows_to_skip: 3,
                rows_to_take: 1,
                take_trailer: false,
            },
        ],
    );

    // Taking just a trailer/preamble
    check(
        &[5..6],
        vec![
            ChunkInstructions {
                chunk_idx: 0,
                preamble: PreambleAction::Absent,
                rows_to_skip: 5,
                rows_to_take: 1,
                take_trailer: true,
            },
            ChunkInstructions {
                chunk_idx: 1,
                preamble: PreambleAction::Take,
                rows_to_skip: 0,
                rows_to_take: 0,
                take_trailer: false,
            },
        ],
    );

    // Skipping an entire chunk
    check(
        &[7..10],
        vec![
            ChunkInstructions {
                chunk_idx: 1,
                preamble: PreambleAction::Skip,
                rows_to_skip: 1,
                rows_to_take: 1,
                take_trailer: false,
            },
            ChunkInstructions {
                chunk_idx: 2,
                preamble: PreambleAction::Absent,
                rows_to_skip: 0,
                rows_to_take: 2,
                take_trailer: false,
            },
        ],
    );
}

#[test]
fn test_schedule_stops_after_preamble_that_ends_the_row() {
    // Chunk 0 starts one row that bleeds into chunk 1 (ends=0, partial=1).
    // Chunk 1 is entirely a preamble and the row ends there (ends=1, partial=0).
    // Chunk 2 starts the next row (no preamble).
    //
    // If the requested range covers only that first row, the scheduler must stop
    // after chunk 1.  It used to keep `need_preamble` set for an all-preamble
    // chunk that has no trailer, then emitted a zero-row `Absent` instruction for
    // chunk 2.  `map_range` rejects an empty row range unless it is taking a
    // preamble, so that instruction panicked during decoding.
    let rep_data: Vec<u64> = vec![
        0, 1, // chunk 0: no rows end, trailer -> the row bleeds into chunk 1
        1, 0, // chunk 1: one row ends, no trailer -> all preamble, row ends here
        1, 0, // chunk 2: the next row starts
    ];
    let rep_bytes: Vec<u8> = rep_data.iter().flat_map(|v| v.to_le_bytes()).collect();
    let chunk_index = MiniBlockChunkIndex::new_nested_for_test(&rep_bytes, 2);

    let instructions = ChunkInstructions::schedule_instructions(&chunk_index, &[0..1]);

    assert_eq!(
        instructions,
        vec![
            ChunkInstructions {
                chunk_idx: 0,
                preamble: PreambleAction::Absent,
                rows_to_skip: 0,
                rows_to_take: 1,
                take_trailer: true,
            },
            ChunkInstructions {
                chunk_idx: 1,
                preamble: PreambleAction::Take,
                rows_to_skip: 0,
                rows_to_take: 0,
                take_trailer: false,
            },
        ]
    );
}

#[test]
fn test_drain_instructions() {
    fn drain_from_instructions(
        instructions: &mut VecDeque<ChunkInstructions>,
        mut rows_desired: u64,
        need_preamble: &mut bool,
        skip_in_chunk: &mut u64,
    ) -> Vec<ChunkDrainInstructions> {
        // Note: instructions.len() is an upper bound, we typically take much fewer
        let mut drain_instructions = Vec::with_capacity(instructions.len());
        while rows_desired > 0 || *need_preamble {
            let (next_instructions, consumed_chunk) = instructions
                .front()
                .unwrap()
                .drain_from_instruction(&mut rows_desired, need_preamble, skip_in_chunk);
            if consumed_chunk {
                instructions.pop_front();
            }
            drain_instructions.push(next_instructions);
        }
        drain_instructions
    }

    // Convert repetition index to bytes for testing
    let rep_data: Vec<u64> = vec![5, 2, 3, 0, 4, 7, 2, 0];
    let rep_bytes: Vec<u8> = rep_data.iter().flat_map(|v| v.to_le_bytes()).collect();
    let chunk_index = MiniBlockChunkIndex::new_nested_for_test(&rep_bytes, 2);
    let user_ranges = vec![1..7, 10..14];

    // First, schedule the ranges
    let scheduled = ChunkInstructions::schedule_instructions(&chunk_index, &user_ranges);

    let mut to_drain = VecDeque::from(scheduled.clone());

    // Now we drain in batches of 4

    let mut need_preamble = false;
    let mut skip_in_chunk = 0;

    let next_batch =
        drain_from_instructions(&mut to_drain, 4, &mut need_preamble, &mut skip_in_chunk);

    assert!(!need_preamble);
    assert_eq!(skip_in_chunk, 4);
    assert_eq!(
        next_batch,
        vec![ChunkDrainInstructions {
            chunk_instructions: scheduled[0].clone(),
            rows_to_take: 4,
            rows_to_skip: 0,
            preamble_action: PreambleAction::Absent,
        }]
    );

    let next_batch =
        drain_from_instructions(&mut to_drain, 4, &mut need_preamble, &mut skip_in_chunk);

    assert!(!need_preamble);
    assert_eq!(skip_in_chunk, 2);

    assert_eq!(
        next_batch,
        vec![
            ChunkDrainInstructions {
                chunk_instructions: scheduled[0].clone(),
                rows_to_take: 1,
                rows_to_skip: 4,
                preamble_action: PreambleAction::Absent,
            },
            ChunkDrainInstructions {
                chunk_instructions: scheduled[1].clone(),
                rows_to_take: 1,
                rows_to_skip: 0,
                preamble_action: PreambleAction::Take,
            },
            ChunkDrainInstructions {
                chunk_instructions: scheduled[2].clone(),
                rows_to_take: 2,
                rows_to_skip: 0,
                preamble_action: PreambleAction::Absent,
            }
        ]
    );

    let next_batch =
        drain_from_instructions(&mut to_drain, 2, &mut need_preamble, &mut skip_in_chunk);

    assert!(!need_preamble);
    assert_eq!(skip_in_chunk, 0);

    assert_eq!(
        next_batch,
        vec![
            ChunkDrainInstructions {
                chunk_instructions: scheduled[2].clone(),
                rows_to_take: 1,
                rows_to_skip: 2,
                preamble_action: PreambleAction::Absent,
            },
            ChunkDrainInstructions {
                chunk_instructions: scheduled[3].clone(),
                rows_to_take: 1,
                rows_to_skip: 0,
                preamble_action: PreambleAction::Take,
            },
        ]
    );

    // Regression case.  Need a chunk with preamble, rows, and trailer (the middle chunk here)
    let rep_data: Vec<u64> = vec![5, 2, 3, 3, 20, 0];
    let rep_bytes: Vec<u8> = rep_data.iter().flat_map(|v| v.to_le_bytes()).collect();
    let chunk_index = MiniBlockChunkIndex::new_nested_for_test(&rep_bytes, 2);
    let user_ranges = vec![0..28];

    // First, schedule the ranges
    let scheduled = ChunkInstructions::schedule_instructions(&chunk_index, &user_ranges);

    let mut to_drain = VecDeque::from(scheduled.clone());

    // Drain first chunk and some of second chunk

    let mut need_preamble = false;
    let mut skip_in_chunk = 0;

    let next_batch =
        drain_from_instructions(&mut to_drain, 7, &mut need_preamble, &mut skip_in_chunk);

    assert_eq!(
        next_batch,
        vec![
            ChunkDrainInstructions {
                chunk_instructions: scheduled[0].clone(),
                rows_to_take: 6,
                rows_to_skip: 0,
                preamble_action: PreambleAction::Absent,
            },
            ChunkDrainInstructions {
                chunk_instructions: scheduled[1].clone(),
                rows_to_take: 1,
                rows_to_skip: 0,
                preamble_action: PreambleAction::Take,
            },
        ]
    );

    assert!(!need_preamble);
    assert_eq!(skip_in_chunk, 1);

    // Now, the tricky part.  We drain the second chunk, including the trailer, and need to make sure
    // we get a drain task to take the preamble of the third chunk (and nothing else)
    let next_batch =
        drain_from_instructions(&mut to_drain, 2, &mut need_preamble, &mut skip_in_chunk);

    assert_eq!(
        next_batch,
        vec![
            ChunkDrainInstructions {
                chunk_instructions: scheduled[1].clone(),
                rows_to_take: 2,
                rows_to_skip: 1,
                preamble_action: PreambleAction::Skip,
            },
            ChunkDrainInstructions {
                chunk_instructions: scheduled[2].clone(),
                rows_to_take: 0,
                rows_to_skip: 0,
                preamble_action: PreambleAction::Take,
            },
        ]
    );

    assert!(!need_preamble);
    assert_eq!(skip_in_chunk, 0);
}

/// Builds a `Words` metadata buffer (u16 words) from `(log_num_values, num_bytes)`
/// pairs, returning the words and the total data-buffer size.
fn words_from(entries: &[(u32, u32)]) -> (Words, u64) {
    let mut raw = Vec::with_capacity(entries.len() * 2);
    let mut total = 0u64;
    for &(log, num_bytes) in entries {
        assert!(num_bytes > 0 && num_bytes % MINIBLOCK_ALIGNMENT as u32 == 0);
        let divided = num_bytes / MINIBLOCK_ALIGNMENT as u32 - 1;
        let word = (divided << 4) | log;
        assert!(word <= u16::MAX as u32, "test word {word} exceeds u16");
        raw.extend_from_slice(&(word as u16).to_le_bytes());
        total += num_bytes as u64;
    }
    (Words::from_bytes(Bytes::from(raw), false).unwrap(), total)
}

fn flat_repetition_index(values: &[u64], page_rows: u64) -> (RepetitionIndex, Option<Bytes>) {
    let bytes = values
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect::<Vec<_>>();
    let index = RepetitionIndex::flat((0, bytes.len() as u64), 1, Some(page_rows)).unwrap();
    (index, Some(Bytes::from(bytes)))
}

#[rstest]
// Two full chunks of 8 values (log 3) plus a partial last chunk; byte sizes vary
// independently of value counts.
#[case::uniform_partial_last(&[(3, 16), (3, 24), (0, 8)], 19, "uniform_flat", 8, 3)]
// Single chunk covers the whole page.
#[case::single_chunk(&[(0, 24)], 5, "uniform_flat", 5, 5)]
// Last chunk is also full (exact multiple).
#[case::exact_multiple(&[(3, 16), (3, 16)], 16, "uniform_flat", 8, 8)]
// Non-last chunks differ in size, so this is a non-uniform flat page.
#[case::non_uniform(&[(4, 16), (2, 16), (0, 8)], 21, "flat", 16, 1)]
fn test_flat_detection(
    #[case] entries: &[(u32, u32)],
    #[case] items_in_page: u64,
    #[case] expected_kind: &str,
    #[case] expected_first_items: u64,
    #[case] expected_last_items: u64,
) {
    let base = 100u64;
    let (words, data_buf_size) = words_from(entries);
    let index = build_chunk_index(&words, items_in_page, base, data_buf_size, None).unwrap();

    assert_eq!(index.row_mapping_debug(), expected_kind);
    assert_eq!(index.num_chunks(), entries.len());
    assert_eq!(index.items_in_chunk(0), expected_first_items);
    assert_eq!(index.items_in_chunk(entries.len() - 1), expected_last_items);

    // Byte ranges are absolute, contiguous, and exactly cover the data buffer.
    let mut expected_start = base;
    for (i, &(_, num_bytes)) in entries.iter().enumerate() {
        let range = index.byte_range(i);
        assert_eq!(range.start, expected_start);
        assert_eq!(range.end - range.start, num_bytes as u64);
        expected_start = range.end;
    }
    assert_eq!(expected_start, base + data_buf_size);

    // For flat pages rows == items, so the per-chunk items sum to the page total.
    let total_items: u64 = (0..index.num_chunks())
        .map(|i| index.items_in_chunk(i))
        .sum();
    assert_eq!(total_items, items_in_page);
}

#[rstest]
#[case::metadata_longer_than_data(8)]
#[case::metadata_shorter_than_data(24)]
fn test_rejects_mismatched_miniblock_data_size(#[case] data_buf_size: u64) {
    let (words, _) = words_from(&[(1, 8), (0, 8)]);

    let error = build_chunk_index(&words, 3, 0, data_buf_size, None).unwrap_err();

    assert!(matches!(error, lance_core::Error::CorruptFile { .. }));
    let message = error.to_string();
    assert!(message.contains("chunk_data_size=16"), "{message}");
    assert!(
        message.contains(&format!("data_buf_size={data_buf_size}")),
        "{message}"
    );
    assert!(message.contains("num_chunks=2"), "{message}");
}

#[test]
fn test_nested_detection_and_axes() {
    // Repetition index (stride 2): three chunks holding 5, 4, 3 rows, no trailers.
    let (index_encoding, rep) = flat_repetition_index(&[5, 0, 4, 0, 3, 0], 12);

    // Uniform leaf chunking: value counts 4, 4, 2.
    let (words, data_buf_size) = words_from(&[(2, 8), (2, 8), (0, 8)]);
    let index = build_chunk_index(
        &words,
        10,
        0,
        data_buf_size,
        Some((&index_encoding, rep.clone())),
    )
    .unwrap();
    assert_eq!(index.row_mapping_debug(), "nested");
    assert_eq!(index.num_chunks(), 3);
    // Rows come from the repetition index, not the value counts.
    assert_eq!(index.first_row(0), 0);
    assert_eq!(index.rows_in_chunk(0), 5);
    assert_eq!(index.first_row(1), 5);
    assert_eq!(index.rows_in_chunk(1), 4);
    assert_eq!(index.first_row(2), 9);
    assert_eq!(index.rows_in_chunk(2), 3);
    // Items come from the value words.
    assert_eq!(index.items_in_chunk(0), 4);
    assert_eq!(index.items_in_chunk(1), 4);
    assert_eq!(index.items_in_chunk(2), 2);

    // Non-uniform leaf chunking: value counts 8, 2, 5.
    let (words_nu, dbs_nu) = words_from(&[(3, 8), (1, 8), (0, 8)]);
    let index_nu =
        build_chunk_index(&words_nu, 15, 0, dbs_nu, Some((&index_encoding, rep))).unwrap();
    assert_eq!(index_nu.row_mapping_debug(), "nested");
    assert_eq!(index_nu.items_in_chunk(0), 8);
    assert_eq!(index_nu.items_in_chunk(1), 2);
    assert_eq!(index_nu.items_in_chunk(2), 5);
    // The row axis is unchanged by the leaf chunking.
    assert_eq!(index_nu.rows_in_chunk(0), 5);
}

#[test]
fn test_uniform_flat_matches_prefix_sum_flat() {
    // Distribution: 4 chunks of 4 values, last chunk 3 (15 items total).
    let (words, data_buf_size) = words_from(&[(2, 8), (2, 8), (2, 8), (0, 8)]);
    let uniform = build_chunk_index(&words, 15, 0, data_buf_size, None).unwrap();
    assert_eq!(uniform.row_mapping_debug(), "uniform_flat");

    // The same distribution expressed as a non-uniform Flat prefix-sum index.
    let byte_starts = PrefixSums::from_deltas([8u64, 8, 8, 8].into_iter(), 4, 32);
    let value_starts = PrefixSums::from_deltas([4u64, 4, 4, 3].into_iter(), 4, 15);
    let flat = MiniBlockChunkIndex::new(0, byte_starts, RowMapping::Flat { value_starts });
    assert_eq!(flat.row_mapping_debug(), "flat");

    // Lookup parity: identical byte ranges and item counts.
    for i in 0..4 {
        assert_eq!(uniform.byte_range(i), flat.byte_range(i));
        assert_eq!(uniform.items_in_chunk(i), flat.items_in_chunk(i));
    }

    // Scheduler parity across scan / single-row / partial / scattered multi-range.
    let range_sets: Vec<Vec<std::ops::Range<u64>>> = vec![
        vec![0..15],
        vec![0..1],
        vec![7..8],
        vec![14..15],
        vec![3..10],
        vec![0..2, 5..6, 12..15],
    ];
    for ranges in &range_sets {
        let from_uniform = ChunkInstructions::schedule_instructions(&uniform, ranges);
        let from_flat = ChunkInstructions::schedule_instructions(&flat, ranges);
        assert_eq!(from_uniform, from_flat, "mismatch for ranges {ranges:?}");
    }

    // A full scan yields one Absent, no-trailer instruction per chunk.
    let full = ChunkInstructions::schedule_instructions(&uniform, &[0..15]);
    assert_eq!(full.len(), 4);
    for (i, inst) in full.iter().enumerate() {
        assert_eq!(inst.chunk_idx, i);
        assert_eq!(inst.preamble, PreambleAction::Absent);
        assert_eq!(inst.rows_to_skip, 0);
        assert!(!inst.take_trailer);
    }
    assert_eq!(full.iter().map(|i| i.rows_to_take).sum::<u64>(), 15);
}

#[test]
fn test_deep_size_per_variant_below_legacy() {
    // The previous representation cached 48 bytes per chunk (24 for ChunkMeta plus
    // 24 for a rep-index block), plus two inline Vec headers.
    const LEGACY_PER_CHUNK: usize = 48;
    const LEGACY_FIXED_SIZE: usize = 2 * std::mem::size_of::<Vec<[u64; 3]>>();
    let num_chunks = 3;
    let legacy_size = LEGACY_FIXED_SIZE + LEGACY_PER_CHUNK * num_chunks;
    let size = |index: &MiniBlockChunkIndex| index.deep_size_of();

    let (uniform_words, uniform_dbs) = words_from(&[(2, 8), (2, 8), (0, 8)]);
    let uniform = build_chunk_index(&uniform_words, 10, 0, uniform_dbs, None).unwrap();
    assert_eq!(uniform.row_mapping_debug(), "uniform_flat");
    assert!(size(&uniform) < legacy_size);

    let (flat_words, flat_dbs) = words_from(&[(3, 8), (1, 8), (0, 8)]);
    let flat = build_chunk_index(&flat_words, 11, 0, flat_dbs, None).unwrap();
    assert_eq!(flat.row_mapping_debug(), "flat");
    assert!(size(&flat) < legacy_size);
    // Flat carries a value-starts array that UniformFlat derives arithmetically.
    assert!(size(&flat) > size(&uniform));

    let (index_encoding, rep) = flat_repetition_index(&[4, 0, 3, 0, 3, 0], 10);
    let (nested_words, nested_dbs) = words_from(&[(2, 8), (2, 8), (0, 8)]);
    let nested = build_chunk_index(
        &nested_words,
        10,
        0,
        nested_dbs,
        Some((&index_encoding, rep)),
    )
    .unwrap();
    assert_eq!(nested.row_mapping_debug(), "nested");
    let nested_size = size(&nested);
    assert!(
        nested_size < legacy_size,
        "nested index uses {nested_size} bytes, legacy uses {legacy_size}"
    );
}

#[test]
fn miniblock_cache_charges_small_fsst_dictionary_decoder_once() {
    // Even a verbatim dictionary retains the parsed FSST table.
    let values = StringArray::from(vec!["a", "bb"]);
    let (payload, encoding) = FsstBlockEncoder
        .compress(DataBlock::from_array(values))
        .unwrap();
    let layout = metadata::MiniBlockLayout {
        value_compression: Some(EncodingUtils::flat(32)),
        dictionary: Some(encoding),
        num_dictionary_items: 2,
        layers: vec![metadata::RepDefLayer::RepdefAllValidItem as i32],
        num_buffers: 1,
        num_items: 3,
        has_large_chunk: true,
        ..Default::default()
    };
    let base = DefaultDecompressionStrategy::default();
    let mut scheduler = MiniBlockScheduler::try_new(
        &[(0, 0), (0, 0), (0, payload.unwrap().len() as u64)],
        0,
        Some(3),
        &layout,
        &PlanarDecompressionStrategy::new(&base),
    )
    .unwrap();
    let with_dictionary = scheduler.estimated_size_bytes();
    scheduler.dictionary = None;
    let charged = with_dictionary - scheduler.estimated_size_bytes();
    assert!(charged >= std::mem::size_of::<fsst::fsst::FsstDecompressor>());
    assert_eq!(charged, std::mem::size_of::<FsstBlockDecompressor>());
}

#[test]
fn test_miniblock_dictionary_out_of_line_bitpacking_decode() {
    let rows = 10_000;
    let unique_values = 2_000;

    let dictionary_encoding = EncodingUtils::out_of_line_bitpacking(64, 11);
    let layout = metadata::MiniBlockLayout {
        rep_compression: None,
        def_compression: None,
        value_compression: Some(EncodingUtils::flat(64)),
        dictionary: Some(dictionary_encoding),
        num_dictionary_items: unique_values,
        layers: vec![metadata::RepDefLayer::RepdefAllValidItem as i32],
        num_buffers: 1,
        repetition_index_depth: 0,
        repetition_index: None,
        num_items: rows,
        has_large_chunk: false,
    };

    let buffer_offsets_and_sizes = vec![(0, 0), (0, 0), (0, 0)];
    let scheduler = MiniBlockScheduler::try_new(
        &buffer_offsets_and_sizes,
        /*priority=*/ 0,
        /*planar_page_rows=*/ Some(rows),
        &layout,
        &DefaultDecompressionStrategy::default(),
    )
    .unwrap();

    let dictionary = scheduler.dictionary.unwrap();
    assert_eq!(dictionary.num_dictionary_items, unique_values);
    assert_eq!(
        dictionary.dictionary_data_alignment,
        crate::encoder::MIN_PAGE_BUFFER_ALIGNMENT
    );
}

#[test]
fn test_miniblock_dictionary_rle_decode() {
    let rows = 10_000;

    // `create_block_compressor` picks RLE for dictionary values when the
    // merged values buffer is dominated by runs (e.g. several batches each
    // contributing the same single dictionary value into one page).  The
    // reader must accept the same encoding the writer emits.
    let dictionary_encoding = EncodingUtils::rle(EncodingUtils::flat(64), EncodingUtils::flat(8));
    let layout = metadata::MiniBlockLayout {
        rep_compression: None,
        def_compression: None,
        value_compression: Some(EncodingUtils::flat(64)),
        dictionary: Some(dictionary_encoding),
        num_dictionary_items: 1,
        layers: vec![metadata::RepDefLayer::RepdefAllValidItem as i32],
        num_buffers: 1,
        repetition_index_depth: 0,
        repetition_index: None,
        num_items: rows,
        has_large_chunk: false,
    };

    let buffer_offsets_and_sizes = vec![(0, 0), (0, 0), (0, 0)];
    let scheduler = MiniBlockScheduler::try_new(
        &buffer_offsets_and_sizes,
        /*priority=*/ 0,
        /*planar_page_rows=*/ Some(rows),
        &layout,
        &DefaultDecompressionStrategy::default(),
    )
    .unwrap();

    let dictionary = scheduler.dictionary.unwrap();
    assert_eq!(dictionary.num_dictionary_items, 1);
    assert_eq!(dictionary.dictionary_data_alignment, 1);
}

#[test]
fn missing_miniblock_value_compression_is_a_corrupt_file_error() {
    let layout = metadata::MiniBlockLayout {
        value_compression: None,
        layers: vec![metadata::RepDefLayer::RepdefAllValidItem as i32],
        num_buffers: 1,
        num_items: 1,
        ..Default::default()
    };

    let error = MiniBlockScheduler::try_new(
        &[(0, 0), (0, 0)],
        /*priority=*/ 0,
        /*planar_page_rows=*/ Some(1),
        &layout,
        &DefaultDecompressionStrategy::default(),
    )
    .unwrap_err();
    assert!(
        matches!(error, lance_core::Error::CorruptFile { .. }),
        "expected a corrupt-file error, got: {error}"
    );
    assert!(
        error
            .to_string()
            .contains("value compression descriptor is missing"),
        "unexpected error: {error}"
    );
}

#[test]
fn missing_miniblock_dictionary_compression_is_a_corrupt_file_error() {
    let layout = metadata::MiniBlockLayout {
        value_compression: Some(EncodingUtils::flat(64)),
        dictionary: Some(metadata::CompressiveEncoding { compression: None }),
        num_dictionary_items: 1,
        layers: vec![metadata::RepDefLayer::RepdefAllValidItem as i32],
        num_buffers: 1,
        num_items: 1,
        ..Default::default()
    };

    // chunk metadata, chunk data, dictionary
    let error = MiniBlockScheduler::try_new(
        &[(0, 0), (0, 0), (0, 0)],
        /*priority=*/ 0,
        /*planar_page_rows=*/ Some(1),
        &layout,
        &DefaultDecompressionStrategy::default(),
    )
    .unwrap_err();
    assert!(
        matches!(error, lance_core::Error::CorruptFile { .. }),
        "expected a corrupt-file error, got: {error}"
    );
    assert!(
        error
            .to_string()
            .contains("dictionary compression descriptor is missing"),
        "unexpected error: {error}"
    );
}

#[rstest]
#[case::utf8(Arc::new(StringArray::from(vec!["a", "bb", "ccc"])) as ArrayRef, 4, false)]
#[case::large_utf8(Arc::new(LargeStringArray::from(vec!["a", "bb", "ccc"])) as ArrayRef, 8, true)]
fn test_miniblock_variable_dictionary_offsets_aligned(
    #[case] values: ArrayRef,
    #[case] offset_alignment: usize,
    #[case] copied: bool,
) {
    let (payload, dictionary_encoding) = VariableEncoder::default()
        .compress(DataBlock::from_array(values))
        .unwrap();
    let payload = payload.unwrap();
    let layout = metadata::MiniBlockLayout {
        rep_compression: None,
        def_compression: None,
        value_compression: Some(EncodingUtils::flat(64)),
        dictionary: Some(dictionary_encoding),
        num_dictionary_items: 3,
        layers: vec![metadata::RepDefLayer::RepdefAllValidItem as i32],
        num_buffers: 1,
        repetition_index_depth: 0,
        repetition_index: None,
        num_items: 3,
        has_large_chunk: false,
    };
    let scheduler = MiniBlockScheduler::try_new(
        &[(0, 0), (0, 0), (0, 0)],
        /*priority=*/ 0,
        /*planar_page_rows=*/ Some(3),
        &layout,
        &DefaultDecompressionStrategy::default(),
    )
    .unwrap();
    let dictionary = scheduler.dictionary.unwrap();

    // A read can return the dictionary 4 bytes past an 8-byte boundary
    let mut padded = vec![0_u8; payload.len() + 8];
    let start = (12 - padded.as_ptr() as usize % 8) % 8;
    padded[start..start + payload.len()].copy_from_slice(&payload);
    let bytes = Bytes::from(padded).slice(start..start + payload.len());
    assert_eq!(bytes.as_ptr() as usize % 8, 4);
    let header_len = 2 * offset_alignment;
    let offsets_in_place = bytes.as_ptr().wrapping_add(header_len);

    let decoded = dictionary
        .dictionary_decompressor
        .decompress(
            Some(LanceBuffer::from_bytes(
                bytes,
                dictionary.dictionary_data_alignment,
            )),
            3,
        )
        .unwrap();

    let offsets = &decoded.as_variable_width_ref().unwrap().offsets;
    assert_eq!(offsets.as_ptr().align_offset(offset_alignment), 0);
    assert_eq!(offsets.as_ptr() != offsets_in_place, copied);
}

#[test]
fn miniblock_levels_use_one_count_for_mixed_codecs() {
    let actual_num_levels = usize::from(u16::MAX) + 8;
    let levels = vec![1_u16; actual_num_levels];
    let rep_frame = encoded_u16_frame(&levels, RunLengthWidth::U8);
    let rep_decompressor = RleDecompressor::new(16);
    let def_frame = LanceBuffer::reinterpret_slice(Arc::from(levels.clone()));
    let def_decompressor = ValueDecompressor::from_flat(&metadata::Flat { bits_per_value: 16 });

    let num_levels = DecodeMiniBlockTask::resolve_num_levels(
        Some(&rep_decompressor),
        Some(&rep_frame),
        Some(&def_decompressor),
        Some(&def_frame),
        7,
    )
    .unwrap();
    assert_eq!(num_levels, actual_num_levels as u64);

    let rep = DecodeMiniBlockTask::decode_levels(&rep_decompressor, rep_frame, num_levels).unwrap();
    let def = DecodeMiniBlockTask::decode_levels(&def_decompressor, def_frame, num_levels).unwrap();
    assert_eq!(rep.as_ref(), levels);
    assert_eq!(def, rep);
}

#[test]
fn miniblock_levels_reject_non_wrapped_count_mismatch() {
    let frame = encoded_u16_frame(&[1_u16; 8], RunLengthWidth::U8);
    let decompressor = RleDecompressor::new(16);

    let error =
        DecodeMiniBlockTask::resolve_num_levels(Some(&decompressor), Some(&frame), None, None, 7)
            .unwrap_err();
    assert!(matches!(error, lance_core::Error::CorruptFile { .. }));
    assert!(error.to_string().contains("not congruent modulo 65536"));
}

#[test]
fn miniblock_levels_reject_cross_stream_count_disagreement() {
    let rep_levels = vec![1_u16; usize::from(u16::MAX) + 8];
    let def_levels = vec![1_u16; rep_levels.len() + usize::from(u16::MAX) + 1];
    let rep_frame = encoded_u16_frame(&rep_levels, RunLengthWidth::U8);
    let def_frame = encoded_u16_frame(&def_levels, RunLengthWidth::U8);
    let decompressor = RleDecompressor::new(16);

    let error = DecodeMiniBlockTask::resolve_num_levels(
        Some(&decompressor),
        Some(&rep_frame),
        Some(&decompressor),
        Some(&def_frame),
        7,
    )
    .unwrap_err();
    assert!(matches!(error, lance_core::Error::CorruptFile { .. }));
    assert!(
        error
            .to_string()
            .contains("structural streams disagree on the level count")
    );
}

#[rstest]
#[case::rep_codec_without_payload(true, false, false, false, "repetition")]
#[case::rep_payload_without_codec(false, true, false, false, "repetition")]
#[case::def_codec_without_payload(false, false, true, false, "definition")]
#[case::def_payload_without_codec(false, false, false, true, "definition")]
fn miniblock_levels_reject_codec_payload_presence_disagreement(
    #[case] has_rep_codec: bool,
    #[case] has_rep_payload: bool,
    #[case] has_def_codec: bool,
    #[case] has_def_payload: bool,
    #[case] stream: &str,
) {
    let decompressor = ValueDecompressor::from_flat(&metadata::Flat { bits_per_value: 16 });
    let frame = LanceBuffer::reinterpret_vec(vec![0_u16; 4]);
    let codec = |present: bool| present.then_some(&decompressor as &dyn BlockDecompressor);
    let payload = |present: bool| present.then_some(&frame);

    let error = DecodeMiniBlockTask::resolve_num_levels(
        codec(has_rep_codec),
        payload(has_rep_payload),
        codec(has_def_codec),
        payload(has_def_payload),
        4,
    )
    .expect_err("a codec and its payload must be present together");
    assert!(matches!(error, lance_core::Error::CorruptFile { .. }));
    assert!(
        error.to_string().contains(stream),
        "unexpected error: {error}"
    );
    assert!(
        error
            .to_string()
            .contains("page layout and the chunk disagree"),
        "unexpected error: {error}"
    );
}

#[test]
fn miniblock_levels_reject_a_decoded_count_that_does_not_match() {
    /// Answers every request with one value fewer than asked, as a codec whose
    /// payload is shorter than the page claims would.
    #[derive(Debug)]
    struct ShortDecompressor;

    impl BlockDecompressor for ShortDecompressor {
        fn decompress(
            &self,
            _data: Option<LanceBuffer>,
            num_values: u64,
        ) -> crate::Result<DataBlock> {
            let num_values = num_values - 1;
            Ok(DataBlock::FixedWidth(FixedWidthDataBlock {
                num_values,
                data: LanceBuffer::reinterpret_vec(vec![0_u16; num_values as usize]),
                bits_per_value: 16,
                block_info: BlockInfo::new(),
            }))
        }
    }

    let error =
        DecodeMiniBlockTask::decode_levels(&ShortDecompressor, LanceBuffer::from(vec![0_u8; 8]), 4)
            .unwrap_err();
    assert!(matches!(error, lance_core::Error::CorruptFile { .. }));
    assert!(
        error.to_string().contains("decoded 3 values, expected 4"),
        "unexpected error: {error}"
    );
}

#[test]
fn miniblock_levels_reject_a_width_other_than_16_bits() {
    let decompressor = ValueDecompressor::from_flat(&metadata::Flat { bits_per_value: 32 });
    let frame = LanceBuffer::reinterpret_vec(vec![0_u32; 4]);

    let error = DecodeMiniBlockTask::decode_levels(&decompressor, frame, 4).unwrap_err();
    assert!(matches!(error, lance_core::Error::CorruptFile { .. }));
    assert!(
        error
            .to_string()
            .contains("decoded 32 bits per value, expected 16"),
        "unexpected error: {error}"
    );
}

/// Mini-block chunks whose u16 level header wrapped while out-of-line bitpacked
/// rep/def buffers retained every level.
mod wrapped_bitpacked_levels {
    use std::sync::Arc;

    use arrow_array::{Array, LargeListArray, UInt16Array};
    use arrow_schema::{DataType, Field as ArrowField};
    use lance_core::Error;
    use rstest::rstest;

    use super::super::DecodeMiniBlockTask;
    use crate::buffer::LanceBuffer;
    use crate::compression::BlockCompressor;
    use crate::data::{BlockInfo, DataBlock, FixedWidthDataBlock};
    use crate::encodings::physical::bitpacking::OutOfLineBitpacking;
    use crate::encodings::physical::value::ValueDecompressor;
    use crate::format::metadata;
    use crate::repdef::{CompositeRepDefUnraveler, DefinitionInterpretation, RepDefUnraveler};

    /// Construct a legacy chunk whose marker count was cast to u16 after packing.
    fn wrapped_bitpacked_chunk(num_levels: usize) -> (DecodeMiniBlockTask, LanceBuffer) {
        let num_values = 2048;
        let null_lists = num_levels - num_values;
        let mut rep = vec![1_u16; null_lists + 1];
        rep.resize(num_levels, 0);
        let mut def = vec![1_u16; null_lists];
        def.resize(num_levels, 0);
        let codec = Arc::new(OutOfLineBitpacking::new(1, 16));
        let pack = |levels: Vec<u16>| {
            codec
                .compress(DataBlock::FixedWidth(FixedWidthDataBlock {
                    num_values: levels.len() as u64,
                    data: LanceBuffer::reinterpret_vec(levels),
                    bits_per_value: 16,
                    block_info: BlockInfo::new(),
                }))
                .unwrap()
                .0
                .unwrap()
        };
        let rep = pack(rep);
        let def = pack(def);
        let mut bytes = Vec::new();
        for size in [
            num_levels as u16,
            rep.len() as u16,
            def.len() as u16,
            (num_values * 2) as u16,
        ] {
            bytes.extend_from_slice(&size.to_le_bytes());
        }
        for buffer in [
            rep,
            def,
            LanceBuffer::reinterpret_vec((0..num_values as u16).collect()),
        ] {
            bytes.extend_from_slice(buffer.as_ref());
            bytes.resize(bytes.len().div_ceil(8) * 8, 0);
        }
        let task = DecodeMiniBlockTask {
            structural_projection: None,
            rep_decompressor: Some(codec.clone()),
            def_decompressor: Some(codec),
            value_decompressor: Arc::new(ValueDecompressor::from_flat(&metadata::Flat {
                bits_per_value: 16,
            })),
            dictionary_data: None,
            def_meaning: Arc::from([
                DefinitionInterpretation::AllValidItem,
                DefinitionInterpretation::NullableList,
            ]),
            num_buffers: 1,
            max_visible_level: 0,
            chunks: Vec::new(),
            instructions: Vec::new(),
            has_large_chunk: false,
            variable_plan: Default::default(),
        };
        (task, LanceBuffer::from(bytes))
    }

    #[rstest]
    #[case::ordinary(6520)]
    #[case::wrapped(72056)]
    #[case::zero_header(65536)]
    #[case::multiple_wraps(131089)]
    fn test_wrapped_bitpacked_miniblock_lists(#[case] num_levels: usize) {
        let (task, bytes) = wrapped_bitpacked_chunk(num_levels);
        let decoded = task.decode_miniblock_chunk(&bytes, 2048).unwrap();
        let null_lists = num_levels - 2048;
        let rep = decoded.rep.unwrap();
        let def = decoded.def.unwrap();
        assert_eq!(rep.len(), num_levels);
        assert_eq!(def.len(), num_levels);
        assert!(rep[..null_lists + 1].iter().all(|&level| level == 1));
        assert!(rep[null_lists + 1..].iter().all(|&level| level == 0));
        assert!(def[..null_lists].iter().all(|&level| level == 1));
        assert!(def[null_lists..].iter().all(|&level| level == 0));
        let values = decoded
            .values
            .as_fixed_width()
            .unwrap()
            .data
            .borrow_to_typed_slice::<u16>();
        assert_eq!(
            values.as_ref(),
            (0..2048_u16).collect::<Vec<_>>().as_slice()
        );
        let mut repdef = CompositeRepDefUnraveler::new(vec![RepDefUnraveler::new(
            Some(rep.to_vec()),
            Some(def.to_vec()),
            task.def_meaning,
            2048,
        )]);
        assert!(repdef.unravel_validity(2048).unwrap().is_none());
        let (offsets, validity) = repdef.unravel_offsets::<i64>().unwrap();
        let lists = LargeListArray::try_new(
            Arc::new(ArrowField::new("item", DataType::UInt16, false)),
            offsets,
            Arc::new(UInt16Array::from(values.to_vec())),
            validity,
        )
        .unwrap();
        assert_eq!(lists.len(), null_lists + 1);
        assert_eq!(lists.null_count(), null_lists);
        assert!(
            lists.value_offsets()[..null_lists + 1]
                .iter()
                .all(|&offset| offset == 0)
        );
        assert_eq!(lists.value_offsets()[null_lists + 1], 2048);
        assert!(!lists.is_null(null_lists));
    }

    #[test]
    fn test_wrapped_bitpacked_stream_disagreement() {
        let (task, bytes) = wrapped_bitpacked_chunk(72056);
        let rep = bytes.slice_with_length(8, 9088);
        let def = rep.slice_with_length(0, 896);
        let error = DecodeMiniBlockTask::resolve_num_levels(
            task.rep_decompressor.as_deref(),
            Some(&rep),
            task.def_decompressor.as_deref(),
            Some(&def),
            6520,
        )
        .unwrap_err();
        assert!(matches!(error, Error::CorruptFile { .. }));
        assert!(error.to_string().contains("structural streams disagree"));
    }

    #[rstest]
    #[case::header(3)]
    #[case::rep_payload(100)]
    #[case::values(20000)]
    fn test_wrapped_bitpacked_truncated_chunk(#[case] length: usize) {
        let (task, bytes) = wrapped_bitpacked_chunk(72056);
        let error = task
            .decode_miniblock_chunk(&bytes.slice_with_length(0, length), 2048)
            .unwrap_err();
        assert!(matches!(error, Error::CorruptFile { .. }));
        assert!(error.to_string().contains("mini-block"));
    }
}

#[test]
fn test_ensure_scheduled_rows_rejects_mismatch() {
    let instructions = vec![ChunkInstructions {
        chunk_idx: 0,
        preamble: PreambleAction::Absent,
        rows_to_skip: 0,
        rows_to_take: 1,
        take_trailer: false,
    }];

    ensure_scheduled_rows(1, &instructions).expect("matching row counts must pass");

    let error = ensure_scheduled_rows(2, &instructions)
        .expect_err("a chunk index that maps too few rows must fail");
    assert!(
        matches!(error, lance_core::Error::CorruptFile { .. }),
        "expected CorruptFile, got: {error:?}"
    );
    assert!(
        error
            .to_string()
            .contains("maps 2 requested rows to 1 rows"),
        "unexpected error: {error}"
    );
}

#[test]
fn test_build_chunk_index_rejects_mismatched_rep_index() {
    // Two chunks in the metadata, but a repetition index that only covers one.
    let words = Words::from_bytes(bytes::Bytes::from(vec![1u8, 0, 0, 0]), false).unwrap();
    let (index_encoding, rep) = flat_repetition_index(&[1, 0], 1);
    let error = build_chunk_index(&words, 2, 0, 16, Some((&index_encoding, rep)))
        .expect_err("a repetition index that misses a chunk must fail");
    assert!(
        matches!(error, lance_core::Error::CorruptFile { .. }),
        "expected CorruptFile, got: {error:?}"
    );
    assert!(
        error
            .to_string()
            .contains("repetition index covers 1 chunks but the page has 2 chunks"),
        "unexpected error: {error}"
    );
}

#[test]
fn test_chunk_repdef_cursor_edge_cases() {
    let assert_sequence =
        |rep: Option<&[u16]>,
         def: Option<&[u16]>,
         max_rep: u16,
         max_visible_def: u16,
         total_items: u64,
         queries: &[(std::ops::Range<u64>, PreambleAction)]| {
            let mut cursor = ChunkRepDefCursor::new(max_rep, max_visible_def, total_items);
            for (idx, (range, action)) in queries.iter().enumerate() {
                let actual = cursor.map_range(range.clone(), rep, def, *action);
                let expected = DecodeMiniBlockTask::map_range(
                    range.clone(),
                    rep.as_ref(),
                    def.as_ref(),
                    max_rep,
                    max_visible_def,
                    total_items,
                    *action,
                );
                assert_eq!(
                    actual.unwrap(),
                    expected.unwrap(),
                    "mismatch at query {idx} ({range:?}, {action:?})"
                );
            }
        };

    // No repetition levels: identity mapping across monotonic, empty, and non-monotonic queries.
    assert_sequence(
        None,
        Some(&[0, 1, 0, 0]),
        0,
        0,
        4,
        &[
            (0..0, PreambleAction::Absent),
            (0..2, PreambleAction::Absent),
            (2..4, PreambleAction::Absent),
            (1..3, PreambleAction::Absent),
        ],
    );

    // Absent preamble with nullable lists: adjacent, empty, sparse, duplicate, backwards, EOF.
    // [[A, B, C], [D, E], NULL, [F, G, H]]
    assert_sequence(
        Some(&[1, 0, 0, 1, 0, 1, 1, 0, 0]),
        Some(&[0, 0, 0, 0, 0, 1, 0, 0, 0]),
        1,
        0,
        8,
        &[
            (0..0, PreambleAction::Absent),
            (0..1, PreambleAction::Absent),
            (1..1, PreambleAction::Absent),
            (1..2, PreambleAction::Absent),
            (2..3, PreambleAction::Absent),
            (3..3, PreambleAction::Absent),
            (3..4, PreambleAction::Absent),
            (4..4, PreambleAction::Absent),
            // Duplicate and backwards fallback after reaching EOF.
            (3..4, PreambleAction::Absent),
            (1..3, PreambleAction::Absent),
            (0..4, PreambleAction::Absent),
        ],
    );

    // Non-monotonic fallback mid-chunk followed by continued monotonic streaming.
    assert_sequence(
        Some(&[1, 1, 0, 1, 1, 0, 1]),
        Some(&[1, 0, 0, 1, 0, 0, 1]),
        1,
        0,
        4,
        &[
            (0..1, PreambleAction::Absent),
            (2..3, PreambleAction::Absent),
            (1..2, PreambleAction::Absent), // backwards fallback
            (2..3, PreambleAction::Absent), // duplicate fallback
            (3..4, PreambleAction::Absent), // monotonic resume
            (4..5, PreambleAction::Absent), // reaches EOF
        ],
    );

    // Preamble Take followed by Skip selections on the same cursor, including empty ranges
    // and invisible items inside both preamble and body.
    assert_sequence(
        Some(&[0, 0, 1, 0, 1, 0, 1, 0, 1]),
        Some(&[0, 1, 1, 0, 0, 1, 0, 0, 1]),
        1,
        0,
        5,
        &[
            (0..0, PreambleAction::Take),
            (0..1, PreambleAction::Take),
            (0..0, PreambleAction::Skip),
            (1..2, PreambleAction::Skip),
            (2..2, PreambleAction::Skip),
            (2..3, PreambleAction::Skip),
            (3..4, PreambleAction::Skip),
            (1..3, PreambleAction::Skip),
            (0..2, PreambleAction::Take),
        ],
    );

    // All-preamble chunk (no element equals max_rep).
    assert_sequence(
        Some(&[0, 0, 0]),
        Some(&[0, 1, 0]),
        1,
        0,
        2,
        &[(0..0, PreambleAction::Take)],
    );

    // No definition levels (`def == None`), including preamble Skip/Take and a range ending at
    // the last row.
    assert_sequence(
        Some(&[0, 1, 0, 1, 1]),
        None,
        1,
        0,
        5,
        &[
            (0..1, PreambleAction::Take),
            (0..0, PreambleAction::Skip),
            (0..1, PreambleAction::Skip),
            (1..2, PreambleAction::Skip),
            (2..3, PreambleAction::Skip),
            (0..3, PreambleAction::Skip),
        ],
    );

    // Nested lists (`max_rep = 2`, `max_visible_def = 1` so nullable items remain visible
    // while empty/null inner and outer lists are invisible).
    assert_sequence(
        Some(&[2, 1, 0, 2, 2, 1, 2]),
        Some(&[0, 1, 2, 3, 0, 2, 1]),
        2,
        1,
        4,
        &[
            (0..1, PreambleAction::Absent),
            (1..2, PreambleAction::Absent),
            (2..3, PreambleAction::Absent),
            (3..4, PreambleAction::Absent),
            (1..4, PreambleAction::Absent),
        ],
    );

    // Single-level chunks (1 visible item vs 1 invisible item).
    assert_sequence(
        Some(&[1]),
        Some(&[0]),
        1,
        0,
        1,
        &[
            (0..0, PreambleAction::Absent),
            (0..1, PreambleAction::Absent),
            (0..1, PreambleAction::Absent),
        ],
    );
    assert_sequence(
        Some(&[1]),
        Some(&[1]),
        1,
        0,
        0,
        &[
            (0..0, PreambleAction::Absent),
            (0..1, PreambleAction::Absent),
            (0..1, PreambleAction::Absent),
        ],
    );
}

#[test]
fn test_chunk_repdef_cursor_randomized_equivalence_sweep() {
    let mut rng = StdRng::seed_from_u64(0x7860_C0DE_5EED);
    let next_usize = |rng: &mut StdRng, bound: usize| (rng.next_u64() as usize) % bound;

    for case in 0..200 {
        let max_rep = (next_usize(&mut rng, 3) + 1) as u16;
        let has_def = case % 4 != 0;
        let max_visible_def = if has_def {
            next_usize(&mut rng, 3) as u16
        } else {
            0
        };
        let has_preamble = case % 3 == 0;
        let preamble_len = if has_preamble {
            next_usize(&mut rng, 6) + 1
        } else {
            0
        };
        let num_rows = next_usize(&mut rng, 48) + 1;
        let invis_pct = [0, 10, 50, 90, 100][case % 5];

        let mut rep = Vec::new();
        let mut def = Vec::new();
        for _ in 0..preamble_len {
            rep.push(next_usize(&mut rng, usize::from(max_rep)) as u16);
            if has_def {
                let is_invis = next_usize(&mut rng, 100) < invis_pct;
                let d = if is_invis {
                    max_visible_def + 1 + next_usize(&mut rng, 2) as u16
                } else {
                    next_usize(&mut rng, usize::from(max_visible_def) + 1) as u16
                };
                def.push(d);
            }
        }
        for _ in 0..num_rows {
            let row_len = if has_def && next_usize(&mut rng, 100) < invis_pct {
                1
            } else {
                next_usize(&mut rng, 4) + 1
            };
            for j in 0..row_len {
                rep.push(if j == 0 {
                    max_rep
                } else {
                    next_usize(&mut rng, usize::from(max_rep)) as u16
                });
                if has_def {
                    let is_invis = next_usize(&mut rng, 100) < invis_pct;
                    let d = if is_invis {
                        max_visible_def + 1 + next_usize(&mut rng, 2) as u16
                    } else {
                        next_usize(&mut rng, usize::from(max_visible_def) + 1) as u16
                    };
                    def.push(d);
                }
            }
        }

        let def_slice = has_def.then_some(def.as_slice());
        let total_items = if let Some(d) = def_slice {
            d.iter().filter(|&&v| v <= max_visible_def).count() as u64
        } else {
            rep.len() as u64
        };
        let base_action = if has_preamble {
            PreambleAction::Skip
        } else {
            PreambleAction::Absent
        };

        // 1. Monotonic sweep with gaps, adjacent ranges, empty ranges, and optional leading Take.
        let mut cursor = ChunkRepDefCursor::new(max_rep, max_visible_def, total_items);
        if has_preamble && case % 2 == 0 {
            let take_end = (next_usize(&mut rng, num_rows.min(3) + 1)) as u64;
            let range = 0..take_end;
            let actual =
                cursor.map_range(range.clone(), Some(&rep), def_slice, PreambleAction::Take);
            let expected = DecodeMiniBlockTask::map_range(
                range,
                Some(&rep.as_slice()),
                def_slice.as_ref(),
                max_rep,
                max_visible_def,
                total_items,
                PreambleAction::Take,
            );
            assert_eq!(
                actual.unwrap(),
                expected.unwrap(),
                "case {case} leading Take mismatch"
            );
        }

        let mut row = 0usize;
        while row < num_rows {
            if next_usize(&mut rng, 5) == 0 {
                let empty = (row as u64)..(row as u64);
                let actual = cursor.map_range(empty.clone(), Some(&rep), def_slice, base_action);
                let expected = DecodeMiniBlockTask::map_range(
                    empty,
                    Some(&rep.as_slice()),
                    def_slice.as_ref(),
                    max_rep,
                    max_visible_def,
                    total_items,
                    base_action,
                );
                assert_eq!(
                    actual.unwrap(),
                    expected.unwrap(),
                    "case {case} empty range mismatch"
                );
            }
            let gap = next_usize(&mut rng, 4);
            row = row.saturating_add(gap);
            if row >= num_rows {
                break;
            }
            let len = next_usize(&mut rng, 4) + 1;
            let end = (row + len).min(num_rows);
            let range = (row as u64)..(end as u64);
            let actual = cursor.map_range(range.clone(), Some(&rep), def_slice, base_action);
            let expected = DecodeMiniBlockTask::map_range(
                range,
                Some(&rep.as_slice()),
                def_slice.as_ref(),
                max_rep,
                max_visible_def,
                total_items,
                base_action,
            );
            assert_eq!(
                actual.unwrap(),
                expected.unwrap(),
                "case {case} monotonic range mismatch"
            );
            row = end;
        }

        // 2. Mixed monotonic + duplicate + overlapping + backwards + overshoot-end queries.
        let mut cursor = ChunkRepDefCursor::new(max_rep, max_visible_def, total_items);
        for step in 0..30 {
            let start = next_usize(&mut rng, num_rows) as u64;
            let extra = next_usize(&mut rng, 5) as u64;
            let range = start..(start + extra);
            let action = if has_preamble && start == 0 && step % 7 == 0 {
                PreambleAction::Take
            } else {
                base_action
            };
            let actual = cursor.map_range(range.clone(), Some(&rep), def_slice, action);
            let expected = DecodeMiniBlockTask::map_range(
                range.clone(),
                Some(&rep.as_slice()),
                def_slice.as_ref(),
                max_rep,
                max_visible_def,
                total_items,
                action,
            );
            // Overshooting ranges are rejected; anything else must map.
            assert_eq!(
                actual.is_ok(),
                range.end <= num_rows as u64,
                "case {case} step {step} {range:?} of {num_rows} rows: {actual:?}"
            );
            assert_eq!(
                actual.ok(),
                expected.ok(),
                "case {case} step {step} mixed range {range:?} ({action:?}) mismatch"
            );
        }
    }
}

fn build_rle_list_utf8_chunk(
    chunk_idx: usize,
    rep: &[u16],
    def: &[u16],
    values: &[&str],
) -> LoadedChunk {
    let value_slices = values.iter().map(|s| s.as_bytes()).collect::<Vec<_>>();
    let value_buf = binary_value_buffer(&value_slices, 32);
    let rep_buf = encoded_u16_frame(rep, RunLengthWidth::U8);
    let def_buf = encoded_u16_frame(def, RunLengthWidth::U8);
    let mut chunk = Vec::new();
    chunk.extend_from_slice(&(rep.len() as u16).to_le_bytes());
    chunk.extend_from_slice(&(rep_buf.len() as u16).to_le_bytes());
    chunk.extend_from_slice(&(def_buf.len() as u16).to_le_bytes());
    chunk.extend_from_slice(&(value_buf.len() as u32).to_le_bytes());
    chunk.resize(chunk.len().next_multiple_of(MINIBLOCK_ALIGNMENT), 0);
    for buf in [rep_buf.as_ref(), def_buf.as_ref(), value_buf.as_slice()] {
        chunk.extend_from_slice(buf);
        chunk.resize(chunk.len().next_multiple_of(MINIBLOCK_ALIGNMENT), 0);
    }
    LoadedChunk {
        data: LanceBuffer::from(chunk),
        items_in_chunk: values.len() as u64,
        chunk_idx,
    }
}

#[test]
fn test_miniblock_decode_and_structural_projection_multi_selection_cursor() {
    // Chunk 0 (no preamble, ends with trailer for row 19):
    // 20 rows, mostly NULL lists, non-null rows have 1-2 strings; row 19 trails into chunk 1.
    let mut rep0 = Vec::new();
    let mut def0 = Vec::new();
    let mut vals0 = Vec::new();
    for row in 0..20 {
        if row == 19 {
            rep0.push(1);
            def0.push(0);
            vals0.push("tail_a".to_string());
        } else if row % 5 == 0 {
            rep0.push(1);
            def0.push(0);
            vals0.push(format!("c0_r{row}_0"));
            rep0.push(0);
            def0.push(0);
            vals0.push(format!("c0_r{row}_1"));
        } else {
            rep0.push(1);
            def0.push(1);
        }
    }
    let vals0_refs = vals0.iter().map(String::as_str).collect::<Vec<_>>();
    let chunk0 = build_rle_list_utf8_chunk(0, &rep0, &def0, &vals0_refs);

    // Chunk 1 (starts with 2-item preamble continuing chunk 0 row 19, followed by 12 rows).
    let mut rep1 = vec![0, 0];
    let mut def1 = vec![0, 0];
    let mut vals1 = vec!["tail_b".to_string(), "tail_c".to_string()];
    for row in 0..12 {
        if row % 3 == 0 {
            rep1.push(1);
            def1.push(0);
            vals1.push(format!("c1_r{row}"));
        } else {
            rep1.push(1);
            def1.push(1);
        }
    }
    let vals1_refs = vals1.iter().map(String::as_str).collect::<Vec<_>>();
    let chunk1 = build_rle_list_utf8_chunk(1, &rep1, &def1, &vals1_refs);

    let def_meaning: Arc<[DefinitionInterpretation]> = Arc::from([
        DefinitionInterpretation::AllValidItem,
        DefinitionInterpretation::NullableList,
    ]);

    // Disjoint monotonic selections across chunk 0 (including duplicate/non-monotonic
    // fallback check and trailer) and chunk 1 (Take preamble + empty + Skip selections).
    let make_inst = |chunk_idx: usize,
                     rows_to_skip: u64,
                     rows_to_take: u64,
                     preamble: PreambleAction| ChunkDrainInstructions {
        chunk_instructions: ChunkInstructions {
            chunk_idx,
            preamble,
            rows_to_skip,
            rows_to_take,
            take_trailer: false,
        },
        rows_to_skip: 0,
        rows_to_take,
        preamble_action: preamble,
    };
    let instructions = vec![
        make_inst(0, 0, 1, PreambleAction::Absent),
        make_inst(0, 5, 1, PreambleAction::Absent),
        make_inst(0, 6, 1, PreambleAction::Absent),
        make_inst(0, 5, 1, PreambleAction::Absent), // non-monotonic fallback
        make_inst(0, 10, 1, PreambleAction::Absent),
        make_inst(0, 19, 1, PreambleAction::Absent), // trailer of chunk 0
        make_inst(1, 0, 1, PreambleAction::Take),    // preamble + row 0 of chunk 1
        make_inst(1, 3, 1, PreambleAction::Skip),
        make_inst(1, 4, 1, PreambleAction::Skip),
        make_inst(1, 9, 1, PreambleAction::Skip),
    ];

    let run_decode = |projection: Option<StructuralProjection>| {
        let task = DecodeMiniBlockTask {
            structural_projection: projection,
            rep_decompressor: Some(Arc::new(RleDecompressor::new(16))),
            def_decompressor: Some(Arc::new(RleDecompressor::new(16))),
            value_decompressor: Arc::new(BinaryMiniBlockDecompressor::new(32).unwrap()),
            dictionary_data: None,
            def_meaning: def_meaning.clone(),
            num_buffers: 1,
            max_visible_level: 0,
            chunks: vec![chunk0.clone(), chunk1.clone()],
            instructions: instructions
                .iter()
                .map(|i| ChunkDrainInstructions {
                    chunk_instructions: i.chunk_instructions.clone(),
                    rows_to_skip: i.rows_to_skip,
                    rows_to_take: i.rows_to_take,
                    preamble_action: i.preamble_action,
                })
                .collect(),
            has_large_chunk: true,
            variable_plan: Default::default(),
        };
        Box::new(task).decode().unwrap()
    };

    let standard = run_decode(None);
    let projected = run_decode(Some(StructuralProjection {
        mode: ListReadMode::Length,
        data_type: DataType::Utf8,
    }));

    // Verify leaf strings in standard decode match exact expected sequence.
    let expected_items = vec![
        "c0_r0_0", "c0_r0_1", "c0_r5_0", "c0_r5_1", "c0_r5_0", "c0_r5_1", "c0_r10_0", "c0_r10_1",
        "tail_a", "tail_b", "tail_c", "c1_r0", "c1_r3", "c1_r9",
    ];
    let values = standard.data.as_variable_width_ref().unwrap();
    assert_eq!(values.num_values, expected_items.len() as u64);
    assert_eq!(projected.data.num_values(), expected_items.len() as u64);
    let offsets = values.offsets.borrow_to_typed_slice::<i32>();
    let actual_items: Vec<&str> = offsets
        .windows(2)
        .map(|w| std::str::from_utf8(&values.data[w[0] as usize..w[1] as usize]).unwrap())
        .collect();
    assert_eq!(actual_items, expected_items);

    // Verify reconstructed outer list offsets and validity are bit-identical between
    // standard decode and structural projection.
    let unravel_list = |repdef| {
        let mut unr = CompositeRepDefUnraveler::new(vec![repdef]);
        let _ = unr.unravel_validity(expected_items.len()).unwrap();
        let (offsets, validity) = unr.unravel_offsets::<i32>().unwrap();
        ListArray::try_new(
            Arc::new(Field::new("item", DataType::Utf8, false)),
            offsets,
            Arc::new(StringArray::from(vec![""; expected_items.len()])),
            validity,
        )
        .unwrap()
    };
    let std_list = unravel_list(standard.repdef);
    let proj_list = unravel_list(projected.repdef);
    assert_eq!(std_list.value_offsets(), proj_list.value_offsets());
    assert_eq!(std_list.nulls(), proj_list.nulls());
    // Selected rows:
    // 0: [c0_r0_0, c0_r0_1] (len 2)
    // 1: [c0_r5_0, c0_r5_1] (len 2)
    // 2: NULL (len 0)
    // 3: [c0_r5_0, c0_r5_1] (len 2, duplicate fallback)
    // 4: [c0_r10_0, c0_r10_1] (len 2)
    // 5: [tail_a, tail_b, tail_c] (len 3, stitched across chunk 0 trailer + chunk 1 preamble)
    // 6: [c1_r0] (len 1)
    // 7: [c1_r3] (len 1)
    // 8: NULL (len 0)
    // 9: [c1_r9] (len 1)
    assert_eq!(
        std_list.value_offsets(),
        &[0, 2, 4, 4, 6, 8, 11, 12, 13, 13, 14]
    );
    let null_flags: Vec<bool> = (0..std_list.len()).map(|i| std_list.is_null(i)).collect();
    assert_eq!(
        null_flags,
        vec![
            false, false, true, false, false, false, false, false, true, false
        ]
    );
}

#[test]
fn test_miniblock_decoded_bytes_reuses_chunk_levels_across_selections() {
    #[derive(Debug)]
    struct CountedBlockDecompressor {
        inner: RleDecompressor,
        calls: AtomicUsize,
    }

    impl BlockDecompressor for CountedBlockDecompressor {
        fn decompress(
            &self,
            data: Option<LanceBuffer>,
            num_values: u64,
        ) -> crate::Result<DataBlock> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            BlockDecompressor::decompress(&self.inner, data, num_values)
        }

        fn infer_num_values(&self, data: &LanceBuffer) -> crate::Result<Option<u64>> {
            self.inner.infer_num_values(data)
        }

        fn infer_u16_wrapped_count(
            &self,
            data: &LanceBuffer,
            declared_num_values: u16,
        ) -> crate::Result<Option<u64>> {
            self.inner
                .infer_u16_wrapped_count(data, declared_num_values)
        }
    }

    // Build 2 chunks: chunk 0 has 64 rows (90% null) ending with a trailer, chunk 1 starts
    // with a preamble continuing chunk 0's trailer followed by 64 rows.
    let mut rep0 = Vec::new();
    let mut def0 = Vec::new();
    let mut vals0 = Vec::new();
    for row in 0..64 {
        if row == 63 {
            rep0.push(1);
            def0.push(0);
            vals0.push("trailer_0".to_string());
        } else if row % 8 == 0 {
            rep0.push(1);
            def0.push(0);
            vals0.push(format!("c0_{row:04}_a"));
            rep0.push(0);
            def0.push(0);
            vals0.push(format!("c0_{row:04}_b"));
        } else {
            rep0.push(1);
            def0.push(1);
        }
    }
    let vals0_refs = vals0.iter().map(String::as_str).collect::<Vec<_>>();
    let chunk0 = build_rle_list_utf8_chunk(0, &rep0, &def0, &vals0_refs);

    let mut rep1 = vec![0, 0];
    let mut def1 = vec![0, 0];
    let mut vals1 = vec!["preamble_1a".to_string(), "preamble_1b".to_string()];
    for row in 0..64 {
        if row % 6 == 0 {
            rep1.push(1);
            def1.push(0);
            vals1.push(format!("c1_{row:04}"));
        } else {
            rep1.push(1);
            def1.push(1);
        }
    }
    let vals1_refs = vals1.iter().map(String::as_str).collect::<Vec<_>>();
    let chunk1 = build_rle_list_utf8_chunk(1, &rep1, &def1, &vals1_refs);

    // 17 discrete single-row instructions across 2 chunks (9 in chunk 0 including a
    // duplicate non-monotonic instruction + trailer, 8 in chunk 1 starting with Take).
    let mut instructions = VecDeque::new();
    for row in [0_u64, 4, 8, 16, 8, 24, 32, 48] {
        instructions.push_back(ChunkInstructions {
            chunk_idx: 0,
            preamble: PreambleAction::Absent,
            rows_to_skip: row,
            rows_to_take: 1,
            take_trailer: false,
        });
    }
    instructions.push_back(ChunkInstructions {
        chunk_idx: 0,
        preamble: PreambleAction::Absent,
        rows_to_skip: 63,
        rows_to_take: 1,
        take_trailer: true,
    });
    instructions.push_back(ChunkInstructions {
        chunk_idx: 1,
        preamble: PreambleAction::Take,
        rows_to_skip: 0,
        rows_to_take: 1,
        take_trailer: false,
    });
    for row in [6_u64, 12, 18, 24, 36, 48, 60] {
        instructions.push_back(ChunkInstructions {
            chunk_idx: 1,
            preamble: PreambleAction::Skip,
            rows_to_skip: row,
            rows_to_take: 1,
            take_trailer: false,
        });
    }
    let total_rows = instructions.len() as u64;

    let rep_codec = Arc::new(CountedBlockDecompressor {
        inner: RleDecompressor::new(16),
        calls: AtomicUsize::new(0),
    });
    let def_codec = Arc::new(CountedBlockDecompressor {
        inner: RleDecompressor::new(16),
        calls: AtomicUsize::new(0),
    });
    let value_decompressor: Arc<dyn MiniBlockDecompressor> =
        Arc::new(BinaryMiniBlockDecompressor::new(32).unwrap());
    let def_meaning: Arc<[DefinitionInterpretation]> = Arc::from([
        DefinitionInterpretation::AllValidItem,
        DefinitionInterpretation::NullableList,
    ]);

    let decoder = MiniBlockDecoder {
        structural_projection: None,
        rep_decompressor: Some(rep_codec.clone()),
        def_decompressor: Some(def_codec.clone()),
        value_decompressor: value_decompressor.clone(),
        def_meaning,
        loaded_chunks: VecDeque::from([chunk0, chunk1]),
        instructions,
        offset_in_current_chunk: 0,
        num_rows: total_rows,
        num_buffers: 1,
        dictionary: None,
        dictionary_max_value_size: Default::default(),
        has_large_chunk: true,
    };

    // Compute the exact legacy byte count via direct `DecodeMiniBlockTask::map_range`.
    let legacy_decoded_bytes = |num_rows: u64| -> u64 {
        let mut prev_chunk_idx = None;
        let mut expected = 0u64;
        decoder
            .visit_planned_chunks(num_rows, |drain_inst, chunk| {
                let first = prev_chunk_idx.replace(chunk.chunk_idx) != Some(chunk.chunk_idx);
                let sections =
                    DecodeMiniBlockTask::split_miniblock_chunk(&chunk.data, true, true, 1, true)?;
                let (rep, def) = if chunk.chunk_idx == 0 {
                    (rep0.as_slice(), def0.as_slice())
                } else {
                    (rep1.as_slice(), def1.as_slice())
                };
                let start = drain_inst.rows_to_skip + drain_inst.chunk_instructions.rows_to_skip;
                let end = start + drain_inst.rows_to_take;
                let (item_range, _) = DecodeMiniBlockTask::map_range(
                    start..end,
                    Some(&rep),
                    Some(&def),
                    1,
                    0,
                    chunk.items_in_chunk,
                    drain_inst.preamble_action,
                )
                .unwrap();
                let item_count = item_range.end - item_range.start;
                let chunk_bytes = value_decompressor
                    .decoded_bytes_from_range(
                        &sections.value_buffers,
                        chunk.items_in_chunk,
                        item_range,
                    )
                    .unwrap();
                let stored_bytes = if first { chunk.data.len() as u64 } else { 0 };
                let alloc_bytes = stored_bytes
                    + value_decompressor
                        .stored_chunk_allocation_overhead(item_count)
                        .unwrap();
                expected += chunk_bytes.max(alloc_bytes);
                Ok(())
            })
            .unwrap();
        expected
    };

    // 1. Selections within chunk 0 only -> 1 rep decode and 1 def decode total.
    rep_codec.calls.store(0, Ordering::Relaxed);
    def_codec.calls.store(0, Ordering::Relaxed);
    let planned_chunk0 = decoder.decoded_bytes(8).unwrap();
    assert_eq!(planned_chunk0, legacy_decoded_bytes(8));
    assert_eq!(rep_codec.calls.load(Ordering::Relaxed), 1);
    assert_eq!(def_codec.calls.load(Ordering::Relaxed), 1);

    // 2. All 17 selections across both chunks -> exactly 2 rep decodes and 2 def decodes.
    rep_codec.calls.store(0, Ordering::Relaxed);
    def_codec.calls.store(0, Ordering::Relaxed);
    let planned_all = decoder.decoded_bytes(total_rows).unwrap();
    assert_eq!(planned_all, legacy_decoded_bytes(total_rows));
    assert_eq!(rep_codec.calls.load(Ordering::Relaxed), 2);
    assert_eq!(def_codec.calls.load(Ordering::Relaxed), 2);
}
