// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use crate::scalar::inverted::search_memory::{reserve_heap, reserve_vec, resize_reservation};

impl InvertedPartition {
    // A governed union streams the sorted inputs through a heap. Its only
    // decoded position staging is the current document, even when the union
    // has to account for all matching documents.
    pub(super) fn union_compressed_posting_lists_with_memory(
        postings: Vec<PostingList>,
        docs: &LoadedDocLengths,
        with_positions: bool,
        score_upper_bound: GroupedScoreUpperBound,
        scorer: &MemBM25Scorer,
        memory: &FtsSearchMemory,
    ) -> Result<PostingList> {
        let block_size = postings
            .iter()
            .find_map(|posting| match posting {
                PostingList::Compressed(posting) => Some(posting.block_size),
                PostingList::Plain(_) => None,
            })
            .unwrap_or(LEGACY_BLOCK_SIZE);
        let mut cursors = FtsSearchResults::with_capacity(postings.len(), Some(memory))?;
        let mut head = BinaryHeap::new();
        let heap_memory = memory.reservation();
        for (position, posting) in postings.into_iter().enumerate() {
            let cursor = PostingIterator::with_query_weight(String::new(), 0, 0, 0.0, posting, 0)
                .with_memory(Some(memory))?;
            if let Some(doc_id) = cursor.current_doc_id() {
                reserve_heap(&mut head, Some(&heap_memory))?;
                head.push(Reverse((doc_id, position)));
            }
            cursors.rows.push(Some(cursor));
        }

        let mut builder = PostingListBuilder::new_with_block_size(with_positions, block_size);
        let builder_memory = memory.reservation();
        let scratch = memory.reservation();
        let mut positions = Vec::new();
        let mut block_scores = FtsSearchResults::with_capacity(0, Some(memory))?;
        let mut block_max = 0.0_f32;
        let mut block_len = 0;
        while let Some(Reverse((target, _))) = head.peek().copied() {
            positions.clear();
            let mut frequency = 0u32;
            while let Some(Reverse((doc_id, index))) =
                head.peek().copied().filter(|entry| entry.0.0 == target)
            {
                head.pop();
                let cursor = cursors.rows[index]
                    .as_mut()
                    .ok_or_else(|| Error::internal("FTS union lost a live posting cursor"))?;
                let doc = cursor
                    .doc()
                    .ok_or_else(|| Error::internal("FTS union cursor has no current document"))?;
                if with_positions {
                    cursor.append_current_positions(&mut positions, &scratch)?;
                } else {
                    frequency = frequency.checked_add(doc.frequency()).ok_or_else(|| {
                        Error::index(format!("posting frequency overflow for doc id {doc_id}"))
                    })?;
                }
                cursor.next(doc_id + 1);
                if let Some(next_doc) = cursor.current_doc_id() {
                    head.push(Reverse((next_doc, index)));
                } else {
                    cursors.rows[index] = None;
                }
            }
            let doc_id = u32::try_from(target).map_err(|_| {
                Error::index(format!(
                    "compressed posting doc id {target} exceeds u32::MAX"
                ))
            })?;
            if with_positions {
                positions.sort_unstable();
                frequency = u32::try_from(positions.len()).map_err(|_| {
                    Error::index(format!("posting frequency overflow for doc id {doc_id}"))
                })?;
            }
            builder.add_slice(
                doc_id,
                frequency,
                with_positions.then_some(positions.as_slice()),
            );
            resize_reservation(Some(&builder_memory), builder.size() as usize)?;
            block_max = block_max.max(Self::grouped_score_upper_bound(
                score_upper_bound,
                frequency,
                docs.scoring_num_tokens(doc_id),
                scorer,
            ));
            block_len += 1;
            if block_len == block_size {
                block_scores.push(block_max)?;
                block_len = 0;
                block_max = 0.0;
            }
        }
        if builder.is_empty() {
            return Ok(PostingList::Plain(PlainPostingList::new(
                ScalarBuffer::from(Vec::<u64>::new()),
                ScalarBuffer::from(Vec::<f32>::new()),
                None,
                None,
            )));
        }
        if block_len != 0 {
            block_scores.push(block_max)?;
        }
        drop(head);
        drop(heap_memory);
        drop(cursors);
        drop(positions);
        drop(scratch);
        let (block_scores, _score_memory) = block_scores.into_parts();
        let batch = builder.to_batch(block_scores)?;
        let max_score = batch[MAX_SCORE_COL].as_primitive::<Float32Type>().value(0);
        let length = batch[LENGTH_COL].as_primitive::<UInt32Type>().value(0);
        let mut posting = PostingList::from_batch(&batch, Some(max_score), Some(length))?;
        if let PostingList::Compressed(posting) = &mut posting {
            resize_reservation(Some(&builder_memory), posting.allocations().bytes())?;
            posting.pin_for_query(vec![Arc::new(builder_memory)]);
        }
        Ok(posting)
    }
}

#[cfg(test)]
mod tests {
    use datafusion_common::DataFusionError;
    use datafusion_execution::memory_pool::{GreedyMemoryPool, MemoryPool, PeakRecordingPool};
    use rstest::rstest;

    use super::*;

    #[rstest]
    #[case::frequencies(false)]
    #[case::positions(true)]
    fn governed_union_matches_existing_compressed_union(#[case] with_positions: bool) {
        const NUM_DOCS: usize = 2 * LEGACY_BLOCK_SIZE + 7;
        let mut documents = DocSet::default();
        let mut total_tokens = 0;
        for doc in 0..NUM_DOCS {
            let length = 8 * (1 + (doc / LEGACY_BLOCK_SIZE) as u32);
            documents.append(doc as u64, length);
            total_tokens += u64::from(length);
        }
        let docs = LoadedDocLengths::Legacy(Arc::new(documents));
        let scorer = MemBM25Scorer::new(total_tokens, NUM_DOCS, HashMap::new());
        let upper_bound = GroupedScoreUpperBound::new([1.0, 2.0].into_iter());
        let postings = [0, 1].map(|term| {
            let mut builder =
                PostingListBuilder::new_with_block_size(with_positions, LEGACY_BLOCK_SIZE);
            let mut count = 0usize;
            for doc in (0..NUM_DOCS as u32).filter(|doc| doc % 3 != term) {
                // The two inputs overlap every third document, with a repeated
                // position that must survive in their union's frequency.
                let positions: &[u32] = if term == 0 { &[0, 3] } else { &[1, 3, 6] };
                builder.add_slice(
                    doc,
                    positions.len() as u32,
                    with_positions.then_some(positions),
                );
                count += 1;
            }
            let batch = builder
                .to_batch(vec![1.0; count.div_ceil(LEGACY_BLOCK_SIZE)])
                .unwrap();
            PostingList::from_batch(&batch, Some(1.0), Some(count as u32)).unwrap()
        });
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(128 * 1024));
        let memory = FtsSearchMemory::for_pool(&pool).unwrap();
        for posting in &postings {
            let expected = GroupedTermScorer::new(1.0, posting);
            let actual = GroupedTermScorer::for_query(1.0, posting, Some(&memory)).unwrap();
            for doc in 0..NUM_DOCS as u64 {
                assert_eq!(actual.frequency(doc), expected.frequency(doc));
            }
        }
        assert_eq!(pool.reserved(), 0);

        let expected = InvertedPartition::union_posting_lists(
            postings.to_vec(),
            &docs,
            with_positions,
            upper_bound,
            &scorer,
        )
        .unwrap();
        let actual = InvertedPartition::union_compressed_posting_lists_with_memory(
            postings.to_vec(),
            &docs,
            with_positions,
            upper_bound,
            &scorer,
            &memory,
        )
        .unwrap();
        let decoded = |posting: &PostingList| {
            posting
                .iter()
                .map(|(doc_id, frequency, positions)| {
                    (
                        doc_id,
                        frequency,
                        positions.map(Iterator::collect::<Vec<_>>),
                    )
                })
                .collect::<Vec<_>>()
        };
        let rows = decoded(&actual);
        assert_eq!(rows, decoded(&expected));
        assert_eq!(rows.len(), NUM_DOCS);
        assert_eq!(rows[2], (2, 5, with_positions.then(|| vec![0, 1, 3, 3, 6])));
        let (PostingList::Compressed(actual_list), PostingList::Compressed(expected_list)) =
            (&actual, &expected)
        else {
            panic!("expected compressed posting unions");
        };
        let block_scores = (0..3)
            .map(|block| actual_list.block_max_score(block).to_bits())
            .collect::<Vec<_>>();
        assert_ne!(block_scores[0], block_scores[1]);
        assert_eq!(
            block_scores,
            (0..3)
                .map(|block| expected_list.block_max_score(block).to_bits())
                .collect::<Vec<_>>()
        );
        assert_eq!(
            actual_list.max_score.to_bits(),
            expected_list.max_score.to_bits()
        );
        assert!(pool.reserved() > 0);
        // The cursor buffers and temporary union positions have all been freed.
        assert_eq!(pool.reserved(), actual_list.allocations().bytes());
        drop(actual);
        assert_eq!(pool.reserved(), 0);

        if with_positions {
            // The initial cursors and heap fit. The first position decode must
            // grow its scratch before building the union's first document.
            let initial_bytes = 2 * size_of::<Option<PostingIterator>>()
                + 4 * LEGACY_BLOCK_SIZE * size_of::<u32>()
                + 4 * size_of::<Reverse<(u64, usize)>>();
            let tight = Arc::new(PeakRecordingPool::new(Arc::new(GreedyMemoryPool::new(
                initial_bytes,
            ))));
            let tight_memory =
                FtsSearchMemory::for_pool(&(tight.clone() as Arc<dyn MemoryPool>)).unwrap();
            let error = InvertedPartition::union_compressed_posting_lists_with_memory(
                postings.into(),
                &docs,
                true,
                upper_bound,
                &scorer,
                &tight_memory,
            )
            .unwrap_err();
            assert!(
                matches!(&error, Error::External { source }
                if matches!(source.downcast_ref::<DataFusionError>(), Some(DataFusionError::ResourcesExhausted(message))
                    if message.contains("FTS search"))),
                "{error:?}"
            );
            assert_eq!(tight.peak_reserved(), initial_bytes);
            assert_eq!(tight.reserved(), 0);
        }
    }
}
