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
                frequency = frequency.checked_add(doc.frequency()).ok_or_else(|| {
                    Error::index(format!("posting frequency overflow for doc id {doc_id}"))
                })?;
                if with_positions {
                    cursor.append_current_positions(&mut positions, &scratch)?;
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
