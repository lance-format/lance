// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use arrow_array::{RecordBatchIterator, record_batch};
use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryPool};
use lance_index::scalar::inverted::{DocumentGranularity, FtsIdentityDomain, fts_schema};

use super::*;
use crate::dataset::WriteParams;

#[tokio::test]
async fn native_element_output_reserves_each_arrow_backing() {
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
        None,
    )
    .await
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
        None,
    )
    .await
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

#[tokio::test]
async fn native_stable_row_id_cutoff_orders_list_elements_by_coordinate() {
    let input = record_batch!(("text", Utf8, vec!["quick"])).unwrap();
    let input_schema = input.schema();
    let dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(input)], input_schema),
        "memory://",
        Some(WriteParams {
            enable_stable_row_ids: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let address = u64::from(RowAddress::new_from_parts(
        dataset.get_fragments()[0].id() as u32,
        0,
    ));
    let documents = FtsSearchResults::unaccounted(vec![
        ScoredDoc::with_doc_index(address, vec![1, 0], 3.0),
        ScoredDoc::with_doc_index(address, vec![0, 2], 3.0),
    ]);
    let schema = fts_schema(DocumentGranularity::ListElement, FtsIdentityDomain::RowAddr);
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(256));
    let memory = FtsSearchMemory::for_pool(&pool).unwrap();
    let batch = native_scored_documents_batch(
        schema,
        documents,
        true,
        Some(1),
        Some(&memory),
        Some(&dataset),
    )
    .await
    .unwrap();
    assert_eq!(
        batch[ROW_ADDR]
            .as_primitive::<UInt64Type>()
            .values()
            .as_ref(),
        &[address]
    );
    let coordinate = batch[DOC_INDEX_COL].as_list::<i32>().value(0);
    assert_eq!(
        coordinate.as_primitive::<UInt32Type>().values().as_ref(),
        &[0, 2]
    );
}
