// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryPool};
use lance_index::scalar::inverted::{DocumentGranularity, FtsIdentityDomain, fts_schema};

use super::*;

#[test]
fn native_element_output_reserves_each_arrow_backing() {
    let schema = fts_schema(DocumentGranularity::ListElement, FtsIdentityDomain::RowAddr);
    let documents = vec![
        ScoredDoc::with_doc_index(11, vec![0, 1], 3.0),
        ScoredDoc::with_doc_index(5, vec![1, 0], 3.0),
        ScoredDoc::with_doc_index(5, vec![0, 2], 3.0),
    ];
    let expected =
        scored_documents_batch(schema.clone(), documents.clone(), true, Some(2)).unwrap();
    let coordinate_bytes = 4 * size_of::<u32>();
    let output_bytes =
        2 * (size_of::<u64>() + size_of::<f32>()) + 3 * size_of::<i32>() + coordinate_bytes;
    let scratch_bytes = documents.len() * size_of::<usize>();
    let tight_pool: Arc<dyn MemoryPool> =
        Arc::new(GreedyMemoryPool::new(output_bytes + scratch_bytes - 1));
    let memory = FtsSearchMemory::for_pool(&tight_pool).unwrap();
    let error = native_scored_documents_batch(
        schema.clone(),
        FtsSearchResults::unaccounted(documents.clone()),
        true,
        Some(2),
        Some(&memory),
    )
    .unwrap_err();
    assert!(
        matches!(native_search_error(error), DataFusionError::ResourcesExhausted(message) if message.contains("FTS search"))
    );
    assert_eq!(tight_pool.reserved(), 0);

    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(output_bytes + scratch_bytes));
    let memory = FtsSearchMemory::for_pool(&pool).unwrap();
    let batch = native_scored_documents_batch(
        schema,
        FtsSearchResults::unaccounted(documents),
        true,
        Some(2),
        Some(&memory),
    )
    .unwrap();
    assert_eq!(batch, expected);
    assert_eq!(pool.reserved(), output_bytes);
    let coordinates = batch[DOC_INDEX_COL].as_list::<i32>().value(0);
    drop(batch);
    assert_eq!(pool.reserved(), coordinate_bytes);
    assert_eq!(
        coordinates.as_primitive::<UInt32Type>().values().as_ref(),
        &[1, 0]
    );
    drop(coordinates);
    assert_eq!(pool.reserved(), 0);
}
