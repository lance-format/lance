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
async fn stable_row_id_lookup_reserves_retained_metadata() {
    use lance_core::deepsize::DeepSizeOf;
    use lance_table::format::RowIdMeta;
    use lance_table::rowids::{RowIdSequence, read_row_ids, write_row_ids};

    let input = record_batch!(("id", Int32, (0..10).collect::<Vec<_>>())).unwrap();
    let schema = input.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(input)], schema),
        "memory://",
        Some(WriteParams {
            enable_stable_row_ids: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset.delete("id = 0").await.unwrap();

    // Exercise the lazy index with discontiguous segments in physical-row order.
    let mut sequence = RowIdSequence::new();
    for id in (0..10).rev() {
        sequence.extend(RowIdSequence::from(id..id + 1));
    }
    let encoded = write_row_ids(&sequence);
    let decoded = read_row_ids(&encoded).unwrap();
    let index_bytes = decoded.segments().len() * size_of::<u64>();
    let sequence_bytes = decoded.deep_size_of();
    let manifest = Arc::make_mut(&mut dataset.manifest);
    let fragment = &mut Arc::make_mut(&mut manifest.fragments)[0];
    let fragment_id = fragment.id as u32;
    fragment.row_id_meta = Some(RowIdMeta::Inline(encoded.into()));
    let fragment = dataset.get_fragment(fragment_id as usize).unwrap();
    let deletion_bytes = fragment
        .get_deletion_vector()
        .await
        .unwrap()
        .unwrap()
        .as_ref()
        .deep_size_of();
    let shared_bytes = sequence_bytes + deletion_bytes;
    let entry_bytes = size_of::<(u32, RetainedFragmentRowIds)>();
    let lookup_bytes = entry_bytes + index_bytes;
    let required = shared_bytes + lookup_bytes;
    let fragments = roaring::RoaringBitmap::from_iter([fragment_id]);

    dataset.table_state.metadata_cache.clear().await;
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(required - 1));
    let memory = FtsSearchMemory::for_pool(&pool).unwrap();
    let error = stable_row_id_lookup_for_fragments(&dataset, fragments.clone(), Some(&memory))
        .await
        .err()
        .expect("cold lookup must reserve the lazy segment index");
    assert!(matches!(
        native_search_error(error),
        DataFusionError::ResourcesExhausted(_)
    ));
    assert_eq!(pool.reserved(), 0);

    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(required + lookup_bytes));
    let memory = FtsSearchMemory::for_pool(&pool).unwrap();
    let first = stable_row_id_lookup_for_fragments(&dataset, fragments.clone(), Some(&memory))
        .await
        .unwrap();
    let second = stable_row_id_lookup_for_fragments(&dataset, fragments, Some(&memory))
        .await
        .unwrap();
    assert_eq!(pool.reserved(), required + lookup_bytes);
    let address = |offset| u64::from(RowAddress::new_from_parts(fragment_id, offset));
    assert_eq!(first(address(0)).unwrap(), None);
    assert_eq!(first(address(9)).unwrap(), Some(0));
    drop(first);
    assert_eq!(pool.reserved(), required);
    assert_eq!(second(address(9)).unwrap(), Some(0));
    drop(second);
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
    // Leave room for the retained row-ID lookup and Arrow output buffers.
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(4096));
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
