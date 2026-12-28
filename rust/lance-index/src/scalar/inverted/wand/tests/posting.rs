// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use crate::scalar::inverted::FtsSearchMemory;
use datafusion_common::DataFusionError;
use datafusion_execution::memory_pool::{GreedyMemoryPool, MemoryPool};

use super::super::posting::PackedDeltaSeek;

#[test]
fn find_next_geq_candidates_match_partition_point_for_full_u32_domain() {
    let cases = [
        vec![],
        vec![7],
        vec![0, 1, 2, 3, 4, 5, 6, 7],
        vec![0, 1, 2, 3, 4, 5, 6, 7, 8],
        (0..32).collect(),
        (0..256).collect(),
        vec![
            0,
            1,
            2,
            3,
            4,
            5,
            6,
            7,
            i32::MAX as u32,
            i32::MAX as u32 + 1,
            i32::MAX as u32 + 2,
            i32::MAX as u32 + 3,
            i32::MAX as u32 + 4,
            i32::MAX as u32 + 5,
            i32::MAX as u32 + 6,
            u32::MAX - 2,
            u32::MAX - 1,
            u32::MAX,
        ],
    ];
    let targets = [
        0,
        1,
        6,
        7,
        8,
        i32::MAX as u32 - 1,
        i32::MAX as u32,
        i32::MAX as u32 + 1,
        u32::MAX - 1,
        u32::MAX,
    ];

    for docs in &cases {
        for pos in 0..=docs.len() {
            for &target in &targets {
                let expected = pos + docs[pos..].partition_point(|&doc_id| doc_id < target);
                for candidate in FIND_NEXT_GEQ
                    .candidates()
                    .iter()
                    .chain(FIND_NEXT_GEQ_IN_BLOCK.candidates())
                {
                    let Some(kernel) = candidate.kernel() else {
                        continue;
                    };
                    assert_eq!(
                        kernel.call(docs, pos, target),
                        expected,
                        "{}: docs={docs:?}, pos={pos}, target={target}",
                        candidate.name()
                    );
                }
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[test]
fn find_next_geq_selects_neon_kernels() {
    assert_eq!(FIND_NEXT_GEQ.selected().name(), "find_next_geq_linear_neon");
    assert_eq!(
        FIND_NEXT_GEQ.candidates()[0].name(),
        "find_next_geq_linear_neon"
    );
    assert_eq!(
        FIND_NEXT_GEQ_IN_BLOCK.selected().name(),
        "find_next_geq_block_neon"
    );
    assert_eq!(
        FIND_NEXT_GEQ_IN_BLOCK.candidates()[0].name(),
        "find_next_geq_block_neon"
    );
}

#[test]
fn find_next_geq_candidates_cover_block_lengths_and_duplicates() {
    let mut lengths: Vec<usize> = (0..=33).collect();
    lengths.extend([64, 128, 256]);
    for len in lengths {
        // Sorted slice with duplicates and values spanning the full u32 domain.
        let docs: Vec<u32> = (0..len)
            .map(|i| match i {
                0 => 0,
                1 if len > 2 => 0,
                i if i + 1 == len => u32::MAX,
                i if i + 2 == len => u32::MAX - 1,
                i if i == len / 2 => i32::MAX as u32,
                i if i == len / 2 + 1 => i32::MAX as u32 + 1,
                i => (i / 2 * 3) as u32 + 1,
            })
            .collect();
        let mut sorted = docs;
        sorted.sort_unstable();
        let mut targets = vec![
            0,
            1,
            i32::MAX as u32,
            i32::MAX as u32 + 1,
            u32::MAX - 1,
            u32::MAX,
        ];
        if let Some(&mid) = sorted.get(len / 2) {
            targets.push(mid);
            if mid > 0 {
                targets.push(mid - 1);
            }
        }
        let positions = if len <= 33 {
            (0..=len).collect()
        } else {
            vec![0, 1, 3, 4, 7, 8, 15, 16, 31, 32, len / 2, len - 1, len]
        };
        for pos in positions {
            for &target in &targets {
                let expected = pos + sorted[pos..].partition_point(|&doc_id| doc_id < target);
                for candidate in FIND_NEXT_GEQ
                    .candidates()
                    .iter()
                    .chain(FIND_NEXT_GEQ_IN_BLOCK.candidates())
                {
                    let Some(kernel) = candidate.kernel() else {
                        continue;
                    };
                    assert_eq!(
                        kernel.call(&sorted, pos, target),
                        expected,
                        "{}: len={len}, pos={pos}, target={target}",
                        candidate.name()
                    );
                }
            }
        }
    }
}

#[rstest]
#[case::past_end(17)]
#[case::overflow(usize::MAX)]
fn find_next_geq_candidates_reject_invalid_positions(#[case] pos: usize) {
    let docs = [0; 16];
    for candidate in FIND_NEXT_GEQ
        .candidates()
        .iter()
        .chain(FIND_NEXT_GEQ_IN_BLOCK.candidates())
    {
        let Some(kernel) = candidate.kernel() else {
            continue;
        };
        let panic = std::panic::catch_unwind(|| kernel.call(&docs, pos, 0))
            .expect_err("an invalid posting position must be rejected");
        let message = panic
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| panic.downcast_ref::<&str>().copied())
            .unwrap();
        assert!(
            message.contains("posting position"),
            "{}: {message}",
            candidate.name()
        );
        assert!(
            message.contains("exceeds document count 16"),
            "{}: {message}",
            candidate.name()
        );
    }
}

fn generate_contiguous_impact_posting_list_with_block_size(
    total: usize,
    block_size: usize,
) -> PostingList {
    generate_impact_posting_list_with_freqs_and_block_size(
        (0..total as u32).collect(),
        vec![1; total],
        vec![1; total],
        block_size,
    )
}

#[rstest]
#[case::packed_delta(PositionStreamCodec::PackedDelta)]
#[case::varint_doc_delta(PositionStreamCodec::VarintDocDelta)]
fn test_shared_position_cursors_use_independent_scratch(
    #[case] codec: PositionStreamCodec,
) -> Result<()> {
    let mut posting_list =
        generate_posting_list_with_positions(vec![0], vec![vec![1_u32, 3, 10]], 1.0, true);
    let PostingList::Compressed(ref mut list) = posting_list else {
        unreachable!("the helper was asked for a compressed posting list");
    };
    let mut encoded = Vec::new();
    encode_position_stream_block_into(&[1, 3, 10], &[3], codec, &mut encoded)?;
    list.positions = Some(CompressedPositionStorage::SharedStream(
        SharedPositionStream::new(codec, vec![0], bytes::Bytes::from(encoded)),
    ));

    let fixed_bytes = 2 * list.block_size * size_of::<u32>() + "term".len();
    let tight_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(fixed_bytes));
    let tight_memory = FtsSearchMemory::for_pool(&tight_pool).unwrap();
    let tight = PostingIterator::new(String::from("term"), 0, 0, posting_list.clone(), 1)
        .with_memory(Some(&tight_memory))?;
    let error = tight.position_cursor().unwrap_err();
    assert!(
        matches!(&error, lance_core::Error::External { source }
        if matches!(source.downcast_ref::<DataFusionError>(), Some(DataFusionError::ResourcesExhausted(message))
            if message.contains("FTS search"))),
        "{error:?}"
    );
    drop(tight);
    assert_eq!(tight_pool.reserved(), 0);

    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(fixed_bytes + 4096));
    let memory = FtsSearchMemory::for_pool(&pool).unwrap();
    let posting = PostingIterator::new(String::from("term"), 0, 0, posting_list, 1)
        .with_memory(Some(&memory))?;
    let first = posting.position_cursor()?;
    let single_cursor_bytes = pool.reserved();
    let second = posting.position_cursor()?;
    let simultaneous_bytes = pool.reserved();
    assert!(simultaneous_bytes > single_cursor_bytes);

    assert_eq!(second.positions.as_slice(), &[1, 3, 10]);
    assert_eq!(first.positions.as_slice(), &[1, 3, 10]);
    let returned_buffer = second.positions.as_slice().as_ptr();
    assert_ne!(first.positions.as_slice().as_ptr(), returned_buffer);
    assert!(posting.position_scratch.borrow().is_none());
    drop(second);
    assert_eq!(pool.reserved(), simultaneous_bytes);
    drop(first);
    assert_eq!(pool.reserved(), single_cursor_bytes);

    // The iterator keeps the first returned allocation, even after both
    // cursors have gone away. The next cursor borrows that allocation again.
    {
        let storage = posting.position_scratch.borrow();
        let scratch = storage.as_ref().unwrap();
        assert_eq!(scratch.as_ptr(), returned_buffer);
        assert!(scratch.capacity() >= 3);
    }
    let reused = posting.position_cursor()?;
    assert_eq!(reused.positions.as_slice(), &[1, 3, 10]);
    assert_eq!(reused.positions.as_slice().as_ptr(), returned_buffer);
    assert_eq!(pool.reserved(), single_cursor_bytes);
    drop(reused);
    assert_eq!(pool.reserved(), single_cursor_bytes);
    drop(posting);
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

#[test]
fn packed_delta_seek_skips_frequency_decode_and_does_not_stick() -> Result<()> {
    let posting_list = generate_posting_list_with_positions(
        vec![0, 1],
        vec![vec![1_u32, 3], vec![4, 5, 6]],
        1.0,
        true,
    );
    let mut posting = PostingIterator::new(String::from("term"), 0, 0, posting_list, 2);
    posting.next(0);
    assert_eq!(posting.frequency_blocks_decoded(), 0);
    let first = posting.position_cursor_with_seek(Some(PackedDeltaSeek {
        delta_start: 0,
        delta_end: 2,
        total_deltas: 5,
    }))?;
    assert_eq!(first.positions.as_slice(), &[1, 3]);
    assert_eq!(posting.frequency_blocks_decoded(), 0);
    drop(first);

    posting.next(1);
    let second = posting.position_cursor()?;
    assert_eq!(second.positions.as_slice(), &[4, 5, 6]);
    Ok(())
}

#[test]
fn varint_position_cursor_ignores_a_packed_delta_seek() -> Result<()> {
    let mut posting_list =
        generate_posting_list_with_positions(vec![0], vec![vec![1_u32, 3, 10]], 1.0, true);
    let PostingList::Compressed(ref mut list) = posting_list else {
        unreachable!("the helper was asked for a compressed posting list");
    };
    let mut encoded = Vec::new();
    encode_position_stream_block_into(
        &[1, 3, 10],
        &[3],
        PositionStreamCodec::VarintDocDelta,
        &mut encoded,
    )?;
    list.positions = Some(CompressedPositionStorage::SharedStream(
        SharedPositionStream::new(
            PositionStreamCodec::VarintDocDelta,
            vec![0],
            bytes::Bytes::from(encoded),
        ),
    ));
    let mut posting = PostingIterator::new(String::from("term"), 0, 0, posting_list, 1);
    posting.next(0);
    let cursor = posting.position_cursor_with_seek(Some(PackedDeltaSeek {
        delta_start: 99,
        delta_end: 100,
        total_deltas: 100,
    }))?;
    assert_eq!(cursor.positions.as_slice(), &[1, 3, 10]);
    Ok(())
}

#[test]
fn test_posting_iterator_next_compressed_partition_point() {
    let mut docs = DocSet::default();
    let num_docs = (BLOCK_SIZE * 2 + 5) as u32;
    for i in 0..num_docs {
        docs.append(i as u64, 1);
    }

    let doc_ids = (0..num_docs).collect::<Vec<_>>();
    let posting = generate_posting_list(doc_ids, 1.0, None, true);
    let mut iter = PostingIterator::new(String::from("term"), 0, 0, posting, docs.len());

    iter.next(10);
    assert_eq!(iter.doc().unwrap().doc_id(), 10);

    let target = BLOCK_SIZE as u64 + 3;
    iter.next(target);
    assert_eq!(iter.doc().unwrap().doc_id(), target);

    iter.next(num_docs as u64 + 10);
    assert!(iter.doc().is_none());
}

#[test]
fn posting_iterator_fork_restarts_shared_compressed_payload() {
    let num_docs = (BLOCK_SIZE * 2 + 5) as u32;
    let posting = generate_posting_list((0..num_docs).collect(), 1.0, None, true);
    let mut original = PostingIterator::new(String::from("term"), 7, 3, posting, num_docs as usize);

    original.next(BLOCK_SIZE as u64 + 3);
    assert_eq!(
        original.doc().map(|doc| doc.doc_id()),
        Some(BLOCK_SIZE as u64 + 3)
    );

    let mut replay = original.fork_from_start();
    assert_eq!(replay.doc().map(|doc| doc.doc_id()), Some(0));
    replay.next(5);
    assert_eq!(replay.doc().map(|doc| doc.doc_id()), Some(5));
    assert_eq!(
        original.doc().map(|doc| doc.doc_id()),
        Some(BLOCK_SIZE as u64 + 3),
        "fork advancement must not mutate the membership cursor"
    );
}

#[test]
fn test_block_max_score_up_to_slides_and_expires_old_max() {
    let total = 5 * BLOCK_SIZE as u32;
    let posting = generate_posting_list(
        (0..total).collect(),
        5.0,
        Some(vec![1.0, 4.0, 2.0, 5.0, 3.0]),
        true,
    );
    let mut posting = PostingIterator::new(String::from("term"), 0, 0, posting, total as usize);

    posting.shallow_next(0);
    assert_eq!(
        posting
            .block_max_score_up_to_with_stats((3 * BLOCK_SIZE - 1) as u64, &UnitScorer)
            .score,
        4.0
    );

    posting.shallow_next((2 * BLOCK_SIZE) as u64);
    assert_eq!(
        posting
            .block_max_score_up_to_with_stats((4 * BLOCK_SIZE - 1) as u64, &UnitScorer)
            .score,
        5.0
    );

    posting.shallow_next((4 * BLOCK_SIZE) as u64);
    assert_eq!(
        posting
            .block_max_score_up_to_with_stats((5 * BLOCK_SIZE - 1) as u64, &UnitScorer)
            .score,
        3.0
    );
}

#[test]
fn test_impact_level1_skip_keeps_boundary_equality_in_group() {
    for block_size in [crate::scalar::inverted::LEGACY_BLOCK_SIZE, 256] {
        let total = (IMPACT_LEVEL1_BLOCKS + 1) * block_size;
        let mut posting = PostingIterator::new(
            String::from("term"),
            0,
            0,
            generate_contiguous_impact_posting_list_with_block_size(total, block_size),
            total,
        );
        let target = (IMPACT_LEVEL1_BLOCKS * block_size - 1) as u64;

        posting.shallow_next(target);
        assert_eq!(posting.block_idx, IMPACT_LEVEL1_BLOCKS - 1);

        posting.next(target);
        assert_eq!(posting.block_idx, IMPACT_LEVEL1_BLOCKS - 1);
        assert_eq!(posting.doc().map(|doc| doc.doc_id()), Some(target));
    }
}

#[test]
fn test_impact_level1_skip_handles_partial_final_group() {
    for block_size in [crate::scalar::inverted::LEGACY_BLOCK_SIZE, 256] {
        let total = (IMPACT_LEVEL1_BLOCKS + 3) * block_size + 17;
        let mut posting = PostingIterator::new(
            String::from("term"),
            0,
            0,
            generate_contiguous_impact_posting_list_with_block_size(total, block_size),
            total,
        );
        let target = (total - 1) as u64;
        let expected_block = total.div_ceil(block_size) - 1;

        posting.shallow_next(target);
        assert_eq!(posting.block_idx, expected_block);

        posting.next(target);
        assert_eq!(posting.block_idx, expected_block);
        assert_eq!(posting.doc().map(|doc| doc.doc_id()), Some(target));
    }
}

#[test]
fn test_impact_level1_skip_reaches_far_target_doc() {
    for block_size in [crate::scalar::inverted::LEGACY_BLOCK_SIZE, 256] {
        let total = (IMPACT_LEVEL1_BLOCKS * 3 + 5) * block_size;
        let target_block = IMPACT_LEVEL1_BLOCKS * 2 + 2;
        let target = (target_block * block_size + 17) as u64;
        let mut posting = PostingIterator::new(
            String::from("term"),
            0,
            0,
            generate_contiguous_impact_posting_list_with_block_size(total, block_size),
            total,
        );

        posting.shallow_next(target);
        assert_eq!(posting.block_idx, target_block);

        posting.next(target);
        assert_eq!(posting.block_idx, target_block);
        assert_eq!(posting.doc().map(|doc| doc.doc_id()), Some(target));
    }
}

#[test]
fn test_compressed_impact_block_max_score_memoizes_current_block() {
    let total = 2 * BLOCK_SIZE as u32;
    let doc_ids = (0..total).collect::<Vec<_>>();
    let freqs = doc_ids
        .iter()
        .map(|doc_id| if *doc_id < BLOCK_SIZE as u32 { 1 } else { 2 })
        .collect::<Vec<_>>();
    let doc_lengths = vec![1; total as usize];
    let posting_list = generate_impact_posting_list_with_freqs(doc_ids, freqs, doc_lengths);
    let mut posting =
        PostingIterator::new(String::from("term"), 0, 0, posting_list, total as usize);
    let scored = Arc::new(AtomicUsize::new(0));
    let scorer = CountingScorer {
        scored: scored.clone(),
    };

    let first_score = posting.block_max_score(&scorer);
    assert_eq!(first_score, 1.0);
    // Baking the query-local doc-weight bounds visits every frontier pair
    // once (two level0 entries plus one level1 entry for this list).
    let baked = scored.load(Ordering::Relaxed);
    assert!(baked >= 2);
    {
        let compressed = posting.compressed.as_mut().unwrap().get_mut();
        assert_eq!(
            compressed.level0_cache,
            Some((0, BLOCK_SIZE as u32 - 1, first_score))
        );
    }

    let second_score = posting.block_max_score(&scorer);
    assert_eq!(second_score, first_score);
    assert_eq!(
        scored.load(Ordering::Relaxed),
        baked,
        "repeated block max scores must not recompute doc weights"
    );

    posting.shallow_next(BLOCK_SIZE as u64);
    let next_block_score = posting.block_max_score(&scorer);
    assert_eq!(next_block_score, 2.0);
    assert_eq!(
        scored.load(Ordering::Relaxed),
        baked,
        "other blocks answer from the baked bounds without rescoring"
    );
}

#[rstest]
#[case(0.0)]
#[case(-1.0)]
fn test_non_positive_query_weight_skips_global_impact_bound(#[case] query_weight: f32) {
    let posting = PostingIterator::with_query_weight(
        String::from("term"),
        0,
        0,
        query_weight,
        generate_impact_posting_list_with_freqs(vec![0], vec![1], vec![1]),
        1,
    );
    let scored = Arc::new(AtomicUsize::new(0));
    let scorer = CountingScorer {
        scored: scored.clone(),
    };

    assert_eq!(posting.global_upper_bound(&scorer), 0.0);
    assert_eq!(scored.load(Ordering::Relaxed), 0);
}

#[test]
fn test_block_max_score_matches_stored_value() {
    let doc_ids = vec![0_u32];
    let block_max_scores = vec![0.7_f32];
    let posting_list = generate_posting_list(doc_ids, 0.7, Some(block_max_scores), true);
    let expected = match &posting_list {
        PostingList::Compressed(list) => list.block_max_score(0),
        PostingList::Plain(_) => unreachable!("expected compressed posting list"),
    };

    let posting = PostingIterator::new(String::from("test"), 0, 0, posting_list, 1);

    let actual = posting.block_max_score(&UnitScorer);
    assert!(
        (actual - expected).abs() < 1e-6,
        "block max score should match stored value"
    );
}

#[test]
fn test_modern_doc_id_validation_checks_layout_and_upper_bound() {
    let compressed = generate_posting_list(vec![0, 4], 1.0, None, true);
    let posting = PostingIterator::new(String::from("term"), 0, 0, compressed, 5);
    posting
        .validate_modern_doc_ids(5)
        .expect("largest DocId is inside the document table");
    let error = posting.validate_modern_doc_ids(4).unwrap_err();
    assert!(error.to_string().contains("DocId 4"));
    assert!(error.to_string().contains("[0, 4)"));

    let plain = generate_posting_list(vec![0], 1.0, None, false);
    let posting = PostingIterator::new(String::from("legacy"), 0, 0, plain, 1);
    let error = posting.validate_modern_doc_ids(1).unwrap_err();
    assert!(error.to_string().contains("legacy row-address layout"));
}

#[test]
fn test_256_document_blocks_without_impacts_use_conservative_quantized_score_bound() {
    let exact_doc_length = 300;
    let quantized_doc_length = crate::scalar::inverted::index::dequantize_doc_length(
        crate::scalar::inverted::index::quantize_doc_length(exact_doc_length),
    );
    assert!(quantized_doc_length < exact_doc_length);

    let scorer = Arc::new(MemBM25Scorer::new(100, 1, Default::default()));
    let stored_exact_score = scorer.doc_weight(1, exact_doc_length);
    let quantized_score = scorer.doc_weight(1, quantized_doc_length);
    assert!(quantized_score > stored_exact_score);

    let doc_ids = [0_u32];
    let frequencies = [1_u32];
    let blocks = compress_posting_list_with_tail_codec_and_block_size(
        doc_ids.len(),
        doc_ids.iter(),
        frequencies.iter(),
        std::iter::once(stored_exact_score),
        crate::scalar::inverted::PostingTailCodec::VarintDelta,
        MAX_POSTING_BLOCK_SIZE,
    )
    .unwrap();
    let posting_list = PostingList::Compressed(CompressedPostingList::new(
        blocks,
        stored_exact_score,
        doc_ids.len() as u32,
        crate::scalar::inverted::PostingTailCodec::VarintDelta,
        MAX_POSTING_BLOCK_SIZE,
        None,
        None,
    ));
    let posting = PostingIterator::new(String::from("term"), 0, 0, posting_list, doc_ids.len());
    let expected_bound = BM25_DOC_WEIGHT_UPPER_BOUND;

    assert_eq!(posting.approximate_upper_bound(), expected_bound);
    assert_eq!(posting.global_upper_bound(&scorer), expected_bound);
    assert_eq!(posting.block_max_score(&scorer), expected_bound);
    assert_eq!(
        posting.block_max_score_up_to_with_stats(0, &scorer).score,
        expected_bound
    );
    assert!(expected_bound >= quantized_score);
}

#[test]
fn test_256_document_blocks_without_impacts_unknown_scorer_uses_infinite_bound() {
    let doc_ids = [0_u32];
    let frequencies = [10_u32];
    let blocks = compress_posting_list_with_tail_codec_and_block_size(
        doc_ids.len(),
        doc_ids.iter(),
        frequencies.iter(),
        std::iter::once(10.0),
        crate::scalar::inverted::PostingTailCodec::VarintDelta,
        MAX_POSTING_BLOCK_SIZE,
    )
    .unwrap();
    let posting_list = PostingList::Compressed(CompressedPostingList::new(
        blocks,
        10.0,
        doc_ids.len() as u32,
        crate::scalar::inverted::PostingTailCodec::VarintDelta,
        MAX_POSTING_BLOCK_SIZE,
        None,
        None,
    ));
    let posting = PostingIterator::new(String::from("term"), 0, 0, posting_list, doc_ids.len());

    assert!(posting.global_upper_bound(&UnitScorer).is_infinite());
    assert!(posting.block_max_score(&UnitScorer).is_infinite());
    assert!(
        posting
            .block_max_score_up_to_with_stats(0, &UnitScorer)
            .score
            .is_infinite()
    );
}

#[test]
fn test_same_position_union_bound_sums_member_bounds() {
    // Two alternatives on one document, each with a tight stored block
    // maximum. The group scores the sum of both members, so its bound must
    // sum the member bounds: their maximum is below the score, and the f32
    // fold must stay under the summed bound. The statistics are those of
    // `grouped_union_bound_covers_exact_grouped_score`, the eager union's
    // version of this case.
    let num_docs = 1_975_725usize;
    let total_tokens = num_docs as u64 * u64::from(u32::MAX);
    let token_names = ["t0", "t1"];
    let token_docs = [1_970_713usize, 334_819];
    let frequencies = [138_872u32, 794_767];
    let doc_length = frequencies.into_iter().sum::<u32>();
    let scorer = MemBM25Scorer::new(
        total_tokens,
        num_docs,
        token_names
            .into_iter()
            .zip(token_docs)
            .map(|(token, docs)| (token.to_owned(), docs))
            .collect(),
    );
    let query_weights = token_names.map(|token| scorer.query_weight(token));
    let member_scores = query_weights
        .into_iter()
        .zip(frequencies)
        .map(|(query_weight, frequency)| query_weight * scorer.doc_weight(frequency, doc_length))
        .collect::<Vec<_>>();
    let exact_score = member_scores
        .iter()
        .fold(0.0_f32, |score, member_score| score + member_score);
    let members = token_names
        .into_iter()
        .zip(query_weights)
        .zip(frequencies.into_iter().zip(&member_scores))
        .enumerate()
        .map(
            |(token_id, ((token, query_weight), (frequency, member_score)))| {
                let posting = generate_posting_list_with_freqs(
                    vec![0],
                    vec![frequency],
                    *member_score,
                    Some(vec![*member_score]),
                    true,
                );
                PostingIterator::with_query_weight(
                    token.to_owned(),
                    token_id as u32,
                    0,
                    query_weight,
                    posting,
                    num_docs,
                )
            },
        )
        .collect::<Vec<_>>();
    let max_member_bound = members
        .iter()
        .map(|member| member.block_max_score(&scorer))
        .fold(0.0_f32, f32::max);
    let mut group = PostingIterator::same_position_union("t0".to_owned(), 0, 0, members).unwrap();
    group.shallow_next(0);
    let group_doc = group.doc().unwrap();
    let group_score = group.score(&scorer, group_doc.frequency(), doc_length);

    assert_eq!(group_doc.frequency(), doc_length);
    assert_eq!(group_score.to_bits(), exact_score.to_bits());
    assert!(max_member_bound < exact_score);
    assert!(group.block_max_score(&scorer) >= exact_score);
    assert!(
        group
            .block_max_score_up_to_with_stats(TERMINATED_DOC_ID, &scorer)
            .score
            >= exact_score
    );
}

#[test]
fn test_same_position_union_doc_bound_counts_only_members_on_the_doc() {
    // `t0` and `t1` are on document 0 and `t2` only on document 1, all in one
    // block window. On document 0 the group scores `t0 + t1`: a bound for
    // that document needs both of their bounds, each below the score alone,
    // but not `t2`'s, which the window bound still counts.
    let num_docs = 1_975_725usize;
    let total_tokens = num_docs as u64 * u64::from(u32::MAX);
    let token_names = ["t0", "t1", "t2"];
    let token_docs = [1_970_713usize, 334_819, 1_000];
    let member_docs = [0u32, 0, 1];
    let frequencies = [138_872u32, 794_767, 3];
    let doc_lengths = [frequencies[0] + frequencies[1], frequencies[2]];
    let scorer = MemBM25Scorer::new(
        total_tokens,
        num_docs,
        token_names
            .into_iter()
            .zip(token_docs)
            .map(|(token, docs)| (token.to_owned(), docs))
            .collect(),
    );
    let query_weights = token_names.map(|token| scorer.query_weight(token));
    let member_scores = (0..token_names.len())
        .map(|member| {
            query_weights[member]
                * scorer.doc_weight(
                    frequencies[member],
                    doc_lengths[member_docs[member] as usize],
                )
        })
        .collect::<Vec<_>>();
    let members = (0..token_names.len())
        .map(|member| {
            let posting = generate_posting_list_with_freqs(
                vec![member_docs[member]],
                vec![frequencies[member]],
                member_scores[member],
                Some(vec![member_scores[member]]),
                true,
            );
            PostingIterator::with_query_weight(
                token_names[member].to_owned(),
                member as u32,
                0,
                query_weights[member],
                posting,
                num_docs,
            )
        })
        .collect::<Vec<_>>();
    let mut group = PostingIterator::same_position_union("t0".to_owned(), 0, 0, members).unwrap();
    group.shallow_next(0);

    let exact_on_first_doc = member_scores[0] + member_scores[1];
    let group_doc = group.doc().unwrap();
    assert_eq!(group_doc.doc_id(), 0);
    assert_eq!(
        group
            .score(&scorer, group_doc.frequency(), doc_lengths[0])
            .to_bits(),
        exact_on_first_doc.to_bits()
    );
    assert!(member_scores[0].max(member_scores[1]) < exact_on_first_doc);
    let doc_bound = group.doc_max_score(0, &scorer);
    assert!(doc_bound >= exact_on_first_doc);
    assert!(doc_bound < group.block_max_score(&scorer));

    group.next(1);
    let group_doc = group.doc().unwrap();
    assert_eq!(group_doc.doc_id(), 1);
    let exact_on_second_doc = group.score(&scorer, group_doc.frequency(), doc_lengths[1]);
    assert_eq!(exact_on_second_doc.to_bits(), member_scores[2].to_bits());
    assert!(group.doc_max_score(1, &scorer) >= exact_on_second_doc);
}

#[test]
fn test_same_position_union_window_bounds_count_a_member_on_the_window_end() {
    // `t0` is on documents 0 to 128, so its first block ends the group's
    // window at document 127, where `t1` is too. The group scores `t0 + t1`
    // there, above `t0`'s bound alone, so both window bounds must count the
    // member that sits exactly on the window's last document.
    let doc_length = 10;
    let scorer = MemBM25Scorer::new(
        200 * u64::from(doc_length),
        200,
        [("t0".to_owned(), 129), ("t1".to_owned(), 1)]
            .into_iter()
            .collect(),
    );
    let member_docs = [(0..=128).collect::<Vec<u32>>(), vec![127]];
    let members = ["t0", "t1"]
        .into_iter()
        .zip(member_docs)
        .enumerate()
        .map(|(token_id, (token, doc_ids))| {
            let query_weight = scorer.query_weight(token);
            let member_score = query_weight * scorer.doc_weight(1, doc_length);
            let num_blocks = doc_ids
                .len()
                .div_ceil(crate::scalar::inverted::LEGACY_BLOCK_SIZE);
            let posting = generate_posting_list_with_freqs(
                doc_ids.clone(),
                vec![1; doc_ids.len()],
                member_score,
                Some(vec![member_score; num_blocks]),
                true,
            );
            PostingIterator::with_query_weight(
                token.to_owned(),
                token_id as u32,
                0,
                query_weight,
                posting,
                200,
            )
        })
        .collect::<Vec<_>>();
    let first_member_bound = members[0].block_max_score(&scorer);
    let mut group = PostingIterator::same_position_union("t0".to_owned(), 0, 0, members).unwrap();
    group.shallow_next(0);
    assert_eq!(group.block_end_doc(), 127);
    let block_bound = group.block_max_score(&scorer);
    let window_bound = group.block_max_score_up_to_with_stats(127, &scorer).score;

    group.next(127);
    let group_doc = group.doc().unwrap();
    assert_eq!(group_doc.doc_id(), 127);
    let exact_score = group.score(&scorer, group_doc.frequency(), doc_length);
    assert!(first_member_bound < exact_score);
    assert!(block_bound >= exact_score);
    assert!(window_bound >= exact_score);
}

#[test]
fn test_same_position_union_reports_only_members_on_the_doc() {
    // 49 alternatives: member `m` has frequency `m + 1` on document `m`, and
    // member 0 is also on every eighth document. A candidate records one pair
    // for each alternative on it, under that alternative's own term index and
    // in member order, so the absent alternatives take no space.
    const NUM_MEMBERS: u32 = 49;
    const FIRST_TERM_INDEX: u32 = 2;
    let members = (0..NUM_MEMBERS)
        .map(|member| {
            let doc_ids = if member == 0 {
                (0..NUM_MEMBERS).step_by(8).collect::<Vec<_>>()
            } else {
                vec![member]
            };
            let num_postings = doc_ids.len();
            let posting = generate_posting_list_with_freqs(
                doc_ids,
                vec![member + 1; num_postings],
                1.0,
                Some(vec![1.0]),
                true,
            );
            PostingIterator::with_query_weight(
                format!("t{member}"),
                member,
                FIRST_TERM_INDEX + member,
                1.0,
                posting,
                NUM_MEMBERS as usize,
            )
        })
        .collect::<Vec<_>>();
    let mut group = PostingIterator::same_position_union("t0".to_owned(), 0, 0, members).unwrap();
    group.shallow_next(0);

    assert_eq!(group.current_doc_id(), Some(0));
    assert_eq!(
        group.current_term_freqs().as_slice(),
        [(FIRST_TERM_INDEX, 1)]
    );
    group.next(5);
    assert_eq!(group.current_doc_id(), Some(5));
    assert_eq!(
        group.current_term_freqs().as_slice(),
        [(FIRST_TERM_INDEX + 5, 6)]
    );
    group.next(8);
    assert_eq!(group.current_doc_id(), Some(8));
    assert_eq!(
        group.current_term_freqs().as_slice(),
        [(FIRST_TERM_INDEX, 1), (FIRST_TERM_INDEX + 8, 9)]
    );
}
