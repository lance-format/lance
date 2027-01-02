// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;

use arrow_array::{Int32Array, Int64Array, StringArray};
use lance_io::storage::{Path, Storage};
use lance_select::RowSetOps;

use crate::metrics::LocalMetricsCollector;

fn make_btree_test_pool(
    limit_bytes: usize,
) -> (
    Arc<datafusion_execution::memory_pool::PeakRecordingPool>,
    Arc<dyn MemoryPool>,
) {
    use datafusion_execution::memory_pool::{FairSpillPool, PeakRecordingPool};
    let peak = Arc::new(PeakRecordingPool::new(Arc::new(FairSpillPool::new(
        limit_bytes,
    ))));
    let pool: Arc<dyn MemoryPool> = Arc::clone(&peak) as Arc<dyn MemoryPool>;
    (peak, pool)
}

fn make_wide_utf8_stream(keys: Vec<(String, u64)>, chunk_rows: usize) -> SendableRecordBatchStream {
    use arrow_array::StringArray;
    let schema = Arc::new(Schema::new(vec![
        Field::new(VALUE_COLUMN_NAME, DataType::Utf8, true),
        Field::new(ROW_ADDR, DataType::UInt64, false),
    ]));
    let mut batches = Vec::new();
    for chunk in keys.chunks(chunk_rows.max(1)) {
        let vals: Vec<&str> = chunk.iter().map(|(s, _)| s.as_str()).collect();
        let ids: Vec<u64> = chunk.iter().map(|(_, id)| *id).collect();
        batches.push(Ok(RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringArray::from(vals)),
                Arc::new(UInt64Array::from(ids)),
            ],
        )
        .unwrap()));
    }
    Box::pin(RecordBatchStreamAdapter::new(schema, stream::iter(batches)))
}

#[tokio::test]
async fn test_btree_memory_pool_reactive_lookup_flush_reopen_query_and_remap() {
    let store = Arc::new(LanceIndexStore::new(
        Arc::new(Storage::memory()),
        Path::default(),
        Arc::new(LanceCache::no_cache()),
    ));
    let pad = "x".repeat(4 * 1024);
    let keys: Vec<(String, u64)> = (0..64u64).map(|i| (format!("k_{i:04}_{pad}"), i)).collect();
    let input = make_wide_utf8_stream(keys, 4);

    // Tight pool where `lookup_max_buffered_bytes` exceeds `pool_limit` so
    // lookup flushes MUST be triggered reactively by `try_grow -> Err`
    // rather than the proactive buffer threshold (leaving > 1 key of
    // conversion headroom when a 4-row 16 KiB batch triggers flush).
    let pool_limit = 68 * 1024;
    let (peak, pool) = make_btree_test_pool(pool_limit);
    let stats = Arc::new(ScalarMemoryStats::default());
    let mut opts = BTreeWriteOptions::for_pool(pool.as_ref());
    opts.lookup_max_buffered_bytes = 4 * 1024 * 1024;

    write_btree_index_with_memory_pool(
        input,
        store.as_ref(),
        2,
        None,
        None,
        pool.clone(),
        opts,
        stats.clone(),
    )
    .await
    .unwrap();

    assert_eq!(pool.reserved(), 0);
    assert!(
        peak.peak_reserved() <= pool_limit,
        "peak={} exceeded pool_limit={pool_limit} (oversize_grants={})",
        peak.peak_reserved(),
        stats.oversize_grants()
    );
    assert!(
        stats.try_grow_failures() > 0,
        "expected reactive try_grow failures under tight 64 KiB pool"
    );
    assert!(
        stats.reactive_flushes() >= 2,
        "expected >= 2 reactive lookup flushes, got {}",
        stats.reactive_flushes()
    );
    assert_eq!(stats.oversize_grants(), 0);

    let index = BTreeIndex::load(store.clone(), None, &LanceCache::no_cache(), true)
        .await
        .unwrap();
    assert_eq!(index.page_lookup.batch.num_rows(), 32);

    let metrics = LocalMetricsCollector::default();
    let target = format!("k_{:04}_{pad}", 37);
    let SearchResult::Exact(found) = index
        .search(
            &SargableQuery::Equals(ScalarValue::Utf8(Some(target))),
            &metrics,
        )
        .await
        .unwrap()
    else {
        panic!("expected exact search result");
    };
    assert_eq!(
        found.selected_rows(),
        &lance_select::RowAddrTreeMap::from_iter([37u64])
    );

    // Verify remap under strict pool preserves query parity and releases 100%.
    let remap_store = Arc::new(LanceIndexStore::new(
        Arc::new(Storage::memory()),
        Path::default(),
        Arc::new(LanceCache::no_cache()),
    ));
    let mut mapping = HashMap::new();
    for i in 0..64u64 {
        mapping.insert(i, Some(i + 1000));
    }
    index
        .remap_with_memory_pool(
            RowAddrTranslator::sync(RowAddrRemap::Direct(mapping)),
            remap_store.as_ref(),
            pool.clone(),
        )
        .await
        .unwrap();
    assert_eq!(pool.reserved(), 0);

    let remapped = BTreeIndex::load(remap_store, None, &LanceCache::no_cache(), true)
        .await
        .unwrap();
    let SearchResult::Exact(found2) = remapped
        .search(
            &SargableQuery::Equals(ScalarValue::Utf8(Some(format!("k_{:04}_{pad}", 37)))),
            &metrics,
        )
        .await
        .unwrap()
    else {
        panic!("expected exact search result");
    };
    assert_eq!(
        found2.selected_rows(),
        &lance_select::RowAddrTreeMap::from_iter([1037u64])
    );
}

#[tokio::test]
async fn test_btree_i32_varlen_guards_lookup_and_streaming_data_page() {
    let store = Arc::new(LanceIndexStore::new(
        Arc::new(Storage::memory()),
        Path::default(),
        Arc::new(LanceCache::no_cache()),
    ));
    let (_, pool) = make_btree_test_pool(16 * 1024 * 1024);

    // 1. Multi-piece logical data page varlen guard: 4 slices of 2 rows * 1 KiB = 8 KiB
    // within a single logical page (batch_size = 8) rejected pre-publish when limit = 4 KiB.
    let pad = "p".repeat(1024);
    let keys: Vec<(String, u64)> = (0..8u64).map(|i| (format!("k_{i:02}_{pad}"), i)).collect();
    let mut opts = BTreeWriteOptions::for_pool(pool.as_ref());
    opts.max_page_varlen_bytes = 4 * 1024;
    let err = write_btree_index_with_memory_pool(
        make_wide_utf8_stream(keys, 2),
        store.as_ref(),
        8,
        None,
        None,
        pool.clone(),
        opts,
        Arc::new(ScalarMemoryStats::default()),
    )
    .await
    .unwrap_err();
    assert!(
        err.to_string().contains("logical data page"),
        "unexpected error: {err}"
    );
    assert_eq!(pool.reserved(), 0);

    // 2. Cumulative aggregate lookup varlen guard across multiple flushed lookup batches.
    let store2 = Arc::new(LanceIndexStore::new(
        Arc::new(Storage::memory()),
        Path::default(),
        Arc::new(LanceCache::no_cache()),
    ));
    let keys2: Vec<(String, u64)> = (0..10u64).map(|i| (format!("k_{i:02}_{pad}"), i)).collect();
    let mut opts2 = BTreeWriteOptions::for_pool(pool.as_ref());
    opts2.lookup_max_buffered_bytes = 2 * 1024;
    opts2.max_aggregate_lookup_varlen_bytes = 4 * 1024;
    let err2 = write_btree_index_with_memory_pool(
        make_wide_utf8_stream(keys2, 1),
        store2.as_ref(),
        1,
        None,
        None,
        pool.clone(),
        opts2,
        Arc::new(ScalarMemoryStats::default()),
    )
    .await
    .unwrap_err();
    assert!(
        err2.to_string().contains("lookup file would exceed"),
        "unexpected error: {err2}"
    );
    assert_eq!(pool.reserved(), 0);

    // 3. Range-partitioned lookup merge aggregate guard.
    let store3 = Arc::new(LanceIndexStore::new(
        Arc::new(Storage::memory()),
        Path::default(),
        Arc::new(LanceCache::no_cache()),
    ));
    for part in 0..3u32 {
        let pkeys: Vec<(String, u64)> = (0..2u64)
            .map(|j| (format!("p{part}_{j}_{pad}"), (part as u64) * 10 + j))
            .collect();
        write_btree_index_with_memory_pool(
            make_wide_utf8_stream(pkeys, 2),
            store3.as_ref(),
            2,
            None,
            Some(part),
            pool.clone(),
            BTreeWriteOptions::for_pool(pool.as_ref()),
            Arc::new(ScalarMemoryStats::default()),
        )
        .await
        .unwrap();
    }
    let part_lookups = vec![
        part_lookup_file_path(0),
        part_lookup_file_path(1u64 << 32),
        part_lookup_file_path(2u64 << 32),
    ];
    let err3 = merge_range_partitioned_lookups_with_limit(
        store3.as_ref(),
        &part_lookups,
        btree_lookup_schema(&DataType::Utf8),
        HashMap::new(),
        2,
        Some(1),
        noop_progress(),
        2 * 1024,
    )
    .await
    .unwrap_err();
    assert!(
        err3.to_string()
            .contains("Merged range-partitioned BTree lookup"),
        "unexpected error: {err3}"
    );
}

#[tokio::test]
async fn test_btree_24mib_merge_two_2048x6kib_segments_flat_standalone_and_ranged() {
    use datafusion_physical_plan::sorts::sort::SortExec;
    use lance_datafusion_exec::exec::{
        HardCapBatchSizeExec, LanceExecutionOptions, OneShotExec, execute_plan_with_context,
        new_task_context_with_pool,
    };

    let pad = "w".repeat(6 * 1024 - 16);
    let build_segment_keys = |seg: u64, count: u64| -> Vec<(String, u64)> {
        (0..count)
            .map(|i| {
                let g = i * 2 + seg;
                (format!("key_{g:08}_{pad}"), g)
            })
            .collect()
    };

    // Helper verifying empty new_data AND concurrently sorted non-empty new_data
    // sharing the EXACT same 24 MiB FairSpillPool.
    async fn run_merge_and_verify(
        segments: Vec<Arc<BTreeIndex>>,
        pad: &str,
        with_sorted_new_data: bool,
    ) {
        let pool_limit = 24 * 1024 * 1024;
        let (peak, pool) = make_btree_test_pool(pool_limit);
        let schema = Arc::new(Schema::new(vec![
            Field::new(VALUE_COLUMN_NAME, DataType::Utf8, true),
            Field::new(ROW_ADDR, DataType::UInt64, false),
        ]));
        let new_data: SendableRecordBatchStream = if with_sorted_new_data {
            // Unsorted 512 × 6 KiB (~3 MiB) new_data sorted through ByteBoundedSortExec
            // sharing the EXACT SAME 24 MiB FairSpillPool!
            let mut rows: Vec<(String, u64)> = (0..512u64)
                .rev()
                .map(|i| (format!("key_new_{i:08}_{pad}"), 100_000 + i))
                .collect();
            let raw = make_wide_utf8_stream(std::mem::take(&mut rows), 64);
            let sort_expr = PhysicalSortExpr {
                expr: Arc::new(Column::new(VALUE_COLUMN_NAME, 0)),
                options: SortOptions {
                    descending: false,
                    nulls_first: true,
                },
            };
            let capped: Arc<dyn datafusion_physical_plan::ExecutionPlan> = Arc::new(
                HardCapBatchSizeExec::new(Arc::new(OneShotExec::new(raw)), 1024 * 1024),
            );
            let plan: Arc<dyn datafusion_physical_plan::ExecutionPlan> =
                Arc::new(SortExec::new([sort_expr].into(), capped));
            assert_eq!(
                lance_datafusion_exec::byte_bounded_sort::rewrite_constrained_sorts(
                    Arc::clone(&plan),
                    pool_limit,
                )
                .unwrap()
                .name(),
                "ByteBoundedSortExec",
                "test must exercise real ByteBoundedSortExec multi-slice sharing"
            );
            let opts = LanceExecutionOptions {
                mem_pool_size: Some(pool_limit as u64),
                use_spilling: true,
                ..Default::default()
            };
            let ctx = new_task_context_with_pool(&opts, pool.clone()).unwrap();
            execute_plan_with_context(plan, opts, ctx).unwrap()
        } else {
            Box::pin(RecordBatchStreamAdapter::new(schema, stream::empty()))
        };

        let dest = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::memory()),
            Path::default(),
            Arc::new(LanceCache::no_cache()),
        ));
        let filters = vec![None; segments.len()];
        let (_created, stats) = BTreeIndex::merge_segments_with_memory_pool_and_stats(
            &segments,
            new_data,
            dest.as_ref(),
            &filters,
            pool.clone(),
        )
        .await
        .unwrap();

        assert_eq!(
            stats.oversize_grants(),
            0,
            "merge must not use oversize grants (with_new_data={with_sorted_new_data})"
        );
        assert_eq!(pool.reserved(), 0);
        assert!(
            peak.peak_reserved() <= pool_limit,
            "peak {} exceeded 24 MiB (with_new_data={with_sorted_new_data})",
            peak.peak_reserved()
        );

        let merged = BTreeIndex::load(dest, None, &LanceCache::no_cache(), true)
            .await
            .unwrap();
        let metrics = LocalMetricsCollector::default();
        for probe in [0u64, 1, 2047, 4094, 4095] {
            let target = format!("key_{probe:08}_{pad}");
            let SearchResult::Exact(res) = merged
                .search(
                    &SargableQuery::Equals(ScalarValue::Utf8(Some(target))),
                    &metrics,
                )
                .await
                .unwrap()
            else {
                panic!("expected exact search result");
            };
            assert_eq!(
                res.selected_rows(),
                &lance_select::RowAddrTreeMap::from_iter([probe])
            );
        }
        if with_sorted_new_data {
            let target = format!("key_new_{:08}_{pad}", 255);
            let SearchResult::Exact(res) = merged
                .search(
                    &SargableQuery::Equals(ScalarValue::Utf8(Some(target))),
                    &metrics,
                )
                .await
                .unwrap()
            else {
                panic!("expected exact search result");
            };
            assert_eq!(
                res.selected_rows(),
                &lance_select::RowAddrTreeMap::from_iter([100_255u64])
            );
        }
    }

    // (a) Flat page_data.lance (2 segments × 2,048 rows × 6 KiB = 4,096 rows = 25.2 MiB > 24 MiB)
    let mut flat_segments = Vec::new();
    for seg in 0..2u64 {
        let store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::memory()),
            Path::default(),
            Arc::new(LanceCache::no_cache()),
        ));
        train_btree_index(
            make_wide_utf8_stream(build_segment_keys(seg, 2048), 256),
            store.as_ref(),
            4096,
            None,
            None,
        )
        .await
        .unwrap();
        flat_segments.push(
            BTreeIndex::load(store, None, &LanceCache::no_cache(), true)
                .await
                .unwrap(),
        );
    }
    run_merge_and_verify(flat_segments.clone(), &pad, false).await;
    run_merge_and_verify(flat_segments, &pad, true).await;

    // (b) Standalone partition file via LazyRangedIndexReader (fragment_ids = Some(vec![seg]))
    let mut standalone_segments = Vec::new();
    for seg in 0..2u64 {
        let store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::memory()),
            Path::default(),
            Arc::new(LanceCache::no_cache()),
        ));
        train_btree_index(
            make_wide_utf8_stream(build_segment_keys(seg, 2048), 256),
            store.as_ref(),
            4096,
            Some(vec![seg as u32]),
            None,
        )
        .await
        .unwrap();
        standalone_segments.push(
            BTreeIndex::load(store, None, &LanceCache::no_cache(), true)
                .await
                .unwrap(),
        );
    }
    run_merge_and_verify(standalone_segments.clone(), &pad, false).await;
    run_merge_and_verify(standalone_segments, &pad, true).await;

    // (c) Multi-file range-partitioned (`ranges_to_files`) with short partition tails!
    let mut ranged_segments = Vec::new();
    for seg in 0..2u64 {
        let store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::memory()),
            Path::default(),
            Arc::new(LanceCache::no_cache()),
        ));
        let all_keys = build_segment_keys(seg, 2048);
        // Split into 2 uneven range partitions (1,000 + 1,048 rows) with short tails.
        let (part0, part1) = all_keys.split_at(1000);
        train_btree_index(
            make_wide_utf8_stream(part0.to_vec(), 256),
            store.as_ref(),
            4096,
            None,
            Some(0),
        )
        .await
        .unwrap();
        train_btree_index(
            make_wide_utf8_stream(part1.to_vec(), 256),
            store.as_ref(),
            4096,
            None,
            Some(1),
        )
        .await
        .unwrap();
        let part_lookups = vec![part_lookup_file_path(0), part_lookup_file_path(1u64 << 32)];
        let mut meta = HashMap::new();
        meta.insert(BATCH_SIZE_META_KEY.to_string(), "4096".to_string());
        merge_range_partitioned_lookups(
            store.as_ref(),
            &part_lookups,
            btree_lookup_schema(&DataType::Utf8),
            meta,
            4096,
            Some(1),
            noop_progress(),
        )
        .await
        .unwrap();
        ranged_segments.push(
            BTreeIndex::load(store, None, &LanceCache::no_cache(), true)
                .await
                .unwrap(),
        );
    }
    run_merge_and_verify(ranged_segments.clone(), &pad, false).await;
    run_merge_and_verify(ranged_segments, &pad, true).await;
}

#[tokio::test]
async fn test_btree_memory_pool_empty_error_leak_and_ample_fast_path() {
    // Empty stream cleanly builds 0-page index and releases pool to 0.
    let store = Arc::new(LanceIndexStore::new(
        Arc::new(Storage::memory()),
        Path::default(),
        Arc::new(LanceCache::no_cache()),
    ));
    let (_, pool) = make_btree_test_pool(512 * 1024 * 1024);
    let stats = Arc::new(ScalarMemoryStats::default());
    write_btree_index_with_memory_pool(
        make_wide_utf8_stream(vec![], 16),
        store.as_ref(),
        4096,
        None,
        None,
        pool.clone(),
        BTreeWriteOptions::for_pool(pool.as_ref()),
        stats.clone(),
    )
    .await
    .unwrap();
    assert_eq!(pool.reserved(), 0);
    assert_eq!(stats.try_grow_failures(), 0);
    assert_eq!(stats.reactive_flushes(), 0);
    assert_eq!(stats.oversize_grants(), 0);

    // Error mid-stream releases 100% of reservations via RAII Drop.
    let schema = Arc::new(Schema::new(vec![
        Field::new(VALUE_COLUMN_NAME, DataType::Int32, true),
        Field::new(ROW_ADDR, DataType::UInt64, false),
    ]));
    let good = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![1, 2, 3, 4])),
            Arc::new(UInt64Array::from(vec![0, 1, 2, 3])),
        ],
    )
    .unwrap();
    let failing: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(
        schema,
        stream::iter(vec![
            Ok(good),
            Err(DataFusionError::Execution("injected failure".to_string())),
        ]),
    ));
    let store_err = Arc::new(LanceIndexStore::new(
        Arc::new(Storage::memory()),
        Path::default(),
        Arc::new(LanceCache::no_cache()),
    ));
    let err = write_btree_index_with_memory_pool(
        failing,
        store_err.as_ref(),
        2,
        None,
        None,
        pool.clone(),
        BTreeWriteOptions::for_pool(pool.as_ref()),
        Arc::new(ScalarMemoryStats::default()),
    )
    .await
    .unwrap_err();
    assert!(err.to_string().contains("injected failure"));
    assert_eq!(pool.reserved(), 0);
}

#[tokio::test]
async fn test_btree_page_accumulator_accounts_retained_extrema_across_batches() {
    let store = Arc::new(LanceIndexStore::new(
        Arc::new(Storage::memory()),
        Path::default(),
        Arc::new(LanceCache::no_cache()),
    ));
    let (peak, pool) = make_btree_test_pool(16 * 1024 * 1024);
    let stats = Arc::new(ScalarMemoryStats::default());
    let flat_schema = Arc::new(Schema::new(vec![
        Field::new(VALUE_COLUMN_NAME, DataType::Utf8, true),
        Field::new(ROW_ADDR, DataType::UInt64, false),
    ]));
    let mut sub_index_file = store
        .new_index_file(BTREE_PAGES_NAME, flat_schema.clone())
        .await
        .unwrap();
    let mut lookup_buf = super::BTreeLookupBuffer::new(
        DataType::Utf8,
        super::btree_lookup_schema(&DataType::Utf8),
        BTREE_LOOKUP_NAME.to_string(),
        8 * 1024 * 1024,
        i32::MAX as u64,
        pool.clone(),
        stats.clone(),
    );
    // Logical page size = 2 rows, write 1 wide 1 MiB UTF-8 row first.
    let mut acc = super::BTreePageAccumulator::new(2, i32::MAX as u64);
    let wide_a = format!("a_{}", "x".repeat(1024 * 1024));
    let batch0 = RecordBatch::try_new(
        flat_schema.clone(),
        vec![
            Arc::new(StringArray::from(vec![Some(wide_a.as_str())])),
            Arc::new(UInt64Array::from(vec![0u64])),
        ],
    )
    .unwrap();
    let completed = acc
        .write_batch(
            batch0,
            &flat_schema,
            sub_index_file.as_mut(),
            &mut lookup_buf,
            store.as_ref(),
            true,
        )
        .await
        .unwrap();
    assert_eq!(completed, 0);
    // After `batch0` has dropped, the single retained `page_min` survives
    // across batch boundaries and MUST remain accounted in `pool`, while
    // `page_max` is deduplicated (`None`) so we never double-charge it.
    assert!(
        pool.reserved() >= 1024 * 1024 && pool.reserved() < 2 * 1024 * 1024,
        "retained deduplicated page_min must stay accounted without doubling page_max; reserved={}",
        pool.reserved()
    );

    let wide_b = format!("b_{}", "y".repeat(1024 * 1024));
    let batch1 = RecordBatch::try_new(
        flat_schema.clone(),
        vec![
            Arc::new(StringArray::from(vec![Some(wide_b.as_str())])),
            Arc::new(UInt64Array::from(vec![1u64])),
        ],
    )
    .unwrap();
    let completed = acc
        .write_batch(
            batch1,
            &flat_schema,
            sub_index_file.as_mut(),
            &mut lookup_buf,
            store.as_ref(),
            true,
        )
        .await
        .unwrap();
    assert_eq!(completed, 1);
    // Ownership transferred into `lookup_buf`: min + max remain accounted until finish/flush.
    assert!(pool.reserved() >= 2 * 1024 * 1024);

    sub_index_file.finish().await.unwrap();
    lookup_buf.finish(store.as_ref(), None).await.unwrap();
    assert_eq!(pool.reserved(), 0);
    assert!(peak.peak_reserved() >= 3 * 1024 * 1024);
}

#[tokio::test]
async fn test_btree_merge_compacts_large_dictionary_new_data_under_24mib_pool() {
    use arrow_array::{DictionaryArray, Int32Array, types::Int32Type};

    // Round 3 counterexample: 24 MiB pool, one small existing segment,
    // and sorted `new_data` containing 9,216 distinct 1 KiB dictionary
    // values (~9 MiB). Compact rechunking ensures every slice carries only
    // its own dictionary values so the merge fits well within 24 MiB.
    let dict_type = DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8));
    let schema = Arc::new(Schema::new(vec![
        Field::new(VALUE_COLUMN_NAME, dict_type.clone(), true),
        Field::new(ROW_ADDR, DataType::UInt64, false),
    ]));

    // Build small existing segment with 4 dictionary rows.
    let seg_store = Arc::new(LanceIndexStore::new(
        Arc::new(Storage::memory()),
        Path::from("seg0"),
        Arc::new(LanceCache::no_cache()),
    ));
    let seg_vals = Arc::new(StringArray::from(vec!["0000000_seg", "0005000_seg"]));
    let seg_keys = Int32Array::from(vec![0i32, 1i32]);
    let seg_dict = Arc::new(DictionaryArray::<Int32Type>::try_new(seg_keys, seg_vals).unwrap());
    let seg_batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            seg_dict,
            Arc::new(UInt64Array::from(vec![100_000u64, 100_001])),
        ],
    )
    .unwrap();
    train_btree_index(
        Box::pin(RecordBatchStreamAdapter::new(
            schema.clone(),
            stream::iter(vec![Ok(seg_batch)]),
        )),
        seg_store.as_ref(),
        4096,
        None,
        None,
    )
    .await
    .unwrap();
    let seg = BTreeIndex::load(seg_store, None, &LanceCache::no_cache(), true)
        .await
        .unwrap();

    // Build sorted `new_data` with 9,216 distinct 1 KiB dictionary entries.
    let n = 9_216usize;
    let pad = "k".repeat(1024 - 8);
    let new_vals: Vec<String> = (0..n).map(|i| format!("{i:07}_{pad}")).collect();
    let new_dict = Arc::new(
        DictionaryArray::<Int32Type>::try_new(
            Int32Array::from_iter_values(0..n as i32),
            Arc::new(StringArray::from(new_vals)),
        )
        .unwrap(),
    );
    let new_batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            new_dict,
            Arc::new(UInt64Array::from_iter_values(0..n as u64)),
        ],
    )
    .unwrap();
    let new_stream: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(
        schema.clone(),
        stream::iter(vec![Ok(new_batch)]),
    ));

    let dest_store = Arc::new(LanceIndexStore::new(
        Arc::new(Storage::memory()),
        Path::from("merged"),
        Arc::new(LanceCache::no_cache()),
    ));
    let pool_limit = 24 * 1024 * 1024;
    let (peak, pool) = make_btree_test_pool(pool_limit);
    BTreeIndex::merge_segments_with_memory_pool(
        &[seg],
        new_stream,
        dest_store.as_ref(),
        &[None],
        pool.clone(),
    )
    .await
    .unwrap();
    assert_eq!(pool.reserved(), 0);
    assert!(
        peak.peak_reserved() <= pool_limit,
        "dictionary merge peak {} exceeded 24 MiB limit {}",
        peak.peak_reserved(),
        pool_limit
    );
}

#[tokio::test]
async fn test_btree_merge_splits_repeated_16kib_dictionary_and_compacts_singleton_under_24mib_pool()
{
    use arrow_array::{DictionaryArray, Int32Array, types::Int32Type};

    let dict_type = DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8));
    let schema = Arc::new(Schema::new(vec![
        Field::new(VALUE_COLUMN_NAME, dict_type, true),
        Field::new(ROW_ADDR, DataType::UInt64, false),
    ]));

    // Build small existing segment with 2 dictionary rows.
    let seg_store = Arc::new(LanceIndexStore::new(
        Arc::new(Storage::memory()),
        Path::from("seg_rep"),
        Arc::new(LanceCache::no_cache()),
    ));
    let seg_vals = Arc::new(StringArray::from(vec!["aaa_seg", "zzz_seg"]));
    let seg_dict = Arc::new(
        DictionaryArray::<Int32Type>::try_new(Int32Array::from(vec![0i32, 1]), seg_vals).unwrap(),
    );
    let seg_batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            seg_dict,
            Arc::new(UInt64Array::from(vec![200_000u64, 200_001])),
        ],
    )
    .unwrap();
    train_btree_index(
        Box::pin(RecordBatchStreamAdapter::new(
            schema.clone(),
            stream::iter(vec![Ok(seg_batch)]),
        )),
        seg_store.as_ref(),
        4096,
        None,
        None,
    )
    .await
    .unwrap();
    let seg = BTreeIndex::load(seg_store, None, &LanceCache::no_cache(), true)
        .await
        .unwrap();

    // Batch 1: 4,096 rows repeating ONE 16 KiB dictionary value (~64 KiB
    // physical, >64 MiB hydrated in Arrow RowConverter).
    let repeated_val = format!("mmm_{}", "r".repeat(16 * 1024));
    let rep_dict = Arc::new(
        DictionaryArray::<Int32Type>::try_new(
            Int32Array::from(vec![0i32; 4096]),
            Arc::new(StringArray::from(vec![repeated_val.as_str()])),
        )
        .unwrap(),
    );
    let rep_batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            rep_dict,
            Arc::new(UInt64Array::from_iter_values(0..4096u64)),
        ],
    )
    .unwrap();

    // Batch 2: 1-row dictionary singleton referencing 1 entry inside a
    // 9,216-entry (~9 MiB) dictionary of unreferenced values.
    let pad_1k = "u".repeat(1024 - 8);
    let mut big_vals: Vec<String> = (0..9_215).map(|i| format!("n{i:06}_{pad_1k}")).collect();
    let singleton_val = format!("yyy_{pad_1k}");
    big_vals.push(singleton_val.clone());
    let singleton_dict = Arc::new(
        DictionaryArray::<Int32Type>::try_new(
            Int32Array::from(vec![9_215i32]),
            Arc::new(StringArray::from(big_vals)),
        )
        .unwrap(),
    );
    let singleton_batch = RecordBatch::try_new(
        schema.clone(),
        vec![singleton_dict, Arc::new(UInt64Array::from(vec![50_000u64]))],
    )
    .unwrap();

    let new_stream: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(
        schema.clone(),
        stream::iter(vec![Ok(rep_batch), Ok(singleton_batch)]),
    ));

    let dest_store = Arc::new(LanceIndexStore::new(
        Arc::new(Storage::memory()),
        Path::from("merged_rep"),
        Arc::new(LanceCache::no_cache()),
    ));
    let pool_limit = 24 * 1024 * 1024;
    let (peak, pool) = make_btree_test_pool(pool_limit);
    BTreeIndex::merge_segments_with_memory_pool(
        &[seg],
        new_stream,
        dest_store.as_ref(),
        &[None],
        pool.clone(),
    )
    .await
    .unwrap();

    assert_eq!(pool.reserved(), 0);
    assert!(
        peak.peak_reserved() <= pool_limit,
        "repeated/singleton dictionary merge peak {} exceeded 24 MiB",
        peak.peak_reserved()
    );

    let merged = BTreeIndex::load(dest_store, None, &LanceCache::no_cache(), true)
        .await
        .unwrap();
    let metrics = LocalMetricsCollector::default();
    let dict_scalar = |s: String| {
        ScalarValue::Dictionary(
            Box::new(DataType::Int32),
            Box::new(ScalarValue::Utf8(Some(s))),
        )
    };
    let SearchResult::Exact(found_rep) = merged
        .search(&SargableQuery::Equals(dict_scalar(repeated_val)), &metrics)
        .await
        .unwrap()
    else {
        panic!("expected exact search result for repeated dict value");
    };
    assert_eq!(found_rep.selected_rows().len(), Some(4096));

    let SearchResult::Exact(found_single) = merged
        .search(&SargableQuery::Equals(dict_scalar(singleton_val)), &metrics)
        .await
        .unwrap()
    else {
        panic!("expected exact search result for singleton dict value");
    };
    assert_eq!(
        found_single.selected_rows(),
        &lance_select::RowAddrTreeMap::from_iter([50_000u64])
    );
}

#[tokio::test]
async fn test_btree_merge_reclaims_lookup_buffer_on_refill_with_single_peer_cursor() {
    // Counterexample: 24 MiB pool, 1 old segment (`z`), logical page size 2,
    // `new_data` batches: 1 MiB `a`, 1 MiB `b`, short `c`, 11 MiB `d`.
    // After `a`+`b` complete page 0, `BTreeLookupBuffer` holds ~2 MiB
    // (< 3 MiB proactive cap). Refilling `d` (~22.34 MiB batch+rows) hits
    // `try_grow -> Err` with only 1 peer cursor (`z`), yields a 0-row
    // pressure signal so `BTreeLookupBuffer` flushes its 2 MiB, and then
    // retries `d` cleanly within 24 MiB.
    let seg_store = Arc::new(LanceIndexStore::new(
        Arc::new(Storage::memory()),
        Path::from("seg_z"),
        Arc::new(LanceCache::no_cache()),
    ));
    train_btree_index(
        make_wide_utf8_stream(vec![("z_tail".to_string(), 99)], 1),
        seg_store.as_ref(),
        2,
        None,
        None,
    )
    .await
    .unwrap();
    let seg = BTreeIndex::load(seg_store, None, &LanceCache::no_cache(), true)
        .await
        .unwrap();

    let key_a = format!("a_{}", "1".repeat(1024 * 1024));
    let key_b = format!("b_{}", "2".repeat(1024 * 1024));
    let key_c = "c_short".to_string();
    let key_d = format!("d_{}", "4".repeat(11 * 1024 * 1024));

    let new_stream = make_wide_utf8_stream(
        vec![
            (key_a.clone(), 1),
            (key_b.clone(), 2),
            (key_c.clone(), 3),
            (key_d.clone(), 4),
        ],
        1,
    );

    let dest_store = Arc::new(LanceIndexStore::new(
        Arc::new(Storage::memory()),
        Path::from("merged_reclaim"),
        Arc::new(LanceCache::no_cache()),
    ));
    let pool_limit = 24 * 1024 * 1024;
    let (peak, pool) = make_btree_test_pool(pool_limit);
    let (_created, stats) = BTreeIndex::merge_segments_with_memory_pool_and_stats(
        &[seg],
        new_stream,
        dest_store.as_ref(),
        &[None],
        pool.clone(),
    )
    .await
    .unwrap();

    assert_eq!(pool.reserved(), 0);
    assert_eq!(stats.oversize_grants(), 0);
    assert!(
        peak.peak_reserved() <= pool_limit,
        "reclaim merge peak {} exceeded 24 MiB",
        peak.peak_reserved()
    );
    assert!(
        stats.reactive_flushes() >= 1,
        "expected at least 1 reactive lookup flush on upstream refill pressure"
    );

    let merged = BTreeIndex::load(dest_store, None, &LanceCache::no_cache(), true)
        .await
        .unwrap();
    let metrics = LocalMetricsCollector::default();
    for (target, expected_row) in [
        (key_a, 1u64),
        (key_b, 2),
        (key_c, 3),
        (key_d, 4),
        ("z_tail".to_string(), 99),
    ] {
        let SearchResult::Exact(found) = merged
            .search(
                &SargableQuery::Equals(ScalarValue::Utf8(Some(target))),
                &metrics,
            )
            .await
            .unwrap()
        else {
            panic!("expected exact search result");
        };
        assert_eq!(
            found.selected_rows(),
            &lance_select::RowAddrTreeMap::from_iter([expected_row])
        );
    }
}

#[tokio::test]
async fn test_btree_merge_unfinished_partial_page_deduplicates_identical_extrema_under_24mib() {
    // pivot-r2 counterexample: 24 MiB pool, 1 old segment (`z`), page size 2,
    // singleton batches `[1 MiB a, 11 MiB d]`. After `a` starts page 0
    // (1/2 rows), `page_min = a` and `page_max = None` (no redundant second
    // 1 MiB copy of `a`), so refilling `d` (~22.34 MiB) fits within 24 MiB
    // and completing page 0 + serializing the lookup batch stays <= 24 MiB
    // with zero oversize grants and exact search parity.
    let seg_store = Arc::new(LanceIndexStore::new(
        Arc::new(Storage::memory()),
        Path::from("seg_z_partial"),
        Arc::new(LanceCache::no_cache()),
    ));
    train_btree_index(
        make_wide_utf8_stream(vec![("z_tail".to_string(), 99)], 1),
        seg_store.as_ref(),
        2,
        None,
        None,
    )
    .await
    .unwrap();
    let seg = BTreeIndex::load(seg_store, None, &LanceCache::no_cache(), true)
        .await
        .unwrap();

    let key_a = format!("a_{}", "1".repeat(1024 * 1024));
    let key_d = format!("d_{}", "4".repeat(11 * 1024 * 1024));
    let new_stream = make_wide_utf8_stream(vec![(key_a.clone(), 1), (key_d.clone(), 2)], 1);

    let dest_store = Arc::new(LanceIndexStore::new(
        Arc::new(Storage::memory()),
        Path::from("merged_partial_dedup"),
        Arc::new(LanceCache::no_cache()),
    ));
    let pool_limit = 24 * 1024 * 1024;
    let (peak, pool) = make_btree_test_pool(pool_limit);
    let (_created, stats) = BTreeIndex::merge_segments_with_memory_pool_and_stats(
        &[seg],
        new_stream,
        dest_store.as_ref(),
        &[None],
        pool.clone(),
    )
    .await
    .unwrap();

    assert_eq!(pool.reserved(), 0);
    assert_eq!(stats.oversize_grants(), 0);
    assert!(
        peak.peak_reserved() <= pool_limit,
        "partial-page merge peak {} exceeded 24 MiB",
        peak.peak_reserved()
    );

    let merged = BTreeIndex::load(dest_store, None, &LanceCache::no_cache(), true)
        .await
        .unwrap();
    let metrics = LocalMetricsCollector::default();
    for (target, expected_row) in [(key_a, 1u64), (key_d, 2), ("z_tail".to_string(), 99)] {
        let SearchResult::Exact(found) = merged
            .search(
                &SargableQuery::Equals(ScalarValue::Utf8(Some(target))),
                &metrics,
            )
            .await
            .unwrap()
        else {
            panic!("expected exact search result");
        };
        assert_eq!(
            found.selected_rows(),
            &lance_select::RowAddrTreeMap::from_iter([expected_row])
        );
    }
}

#[tokio::test]
async fn test_btree_range_partitioned_remap_bounds_lookup_consolidation_under_24mib_pool() {
    // Range-partitioned BTree index with 2 partitions × 1,024 wide (4 KiB)
    // pages (~16 MiB total lookup min+max data). Remapping under a 24 MiB
    // pool MUST forward the pool through `merge_metadata_files_with_memory_pool`,
    // bound lookup batch decoding, account retained batches through writes,
    // stay <= 24 MiB, and release 100%.
    let src_store = Arc::new(LanceIndexStore::new(
        Arc::new(Storage::memory()),
        Path::from("ranged_src"),
        Arc::new(LanceCache::no_cache()),
    ));
    let pad = "k".repeat(4 * 1024 - 16);
    let mut all_ids = Vec::new();
    for part in 0..2u32 {
        let base = (part as u64) * 1024;
        let keys: Vec<(String, u64)> = (0..1024u64)
            .map(|i| {
                let g = base + i;
                all_ids.push(g);
                (format!("p{part}_{g:06}_{pad}"), g)
            })
            .collect();
        train_btree_index(
            make_wide_utf8_stream(keys, 128),
            src_store.as_ref(),
            1,
            None,
            Some(part),
        )
        .await
        .unwrap();
    }
    let part_lookups = vec![part_lookup_file_path(0), part_lookup_file_path(1u64 << 32)];
    let mut meta = HashMap::new();
    meta.insert(BATCH_SIZE_META_KEY.to_string(), "1".to_string());
    merge_range_partitioned_lookups(
        src_store.as_ref(),
        &part_lookups,
        btree_lookup_schema(&DataType::Utf8),
        meta,
        1,
        Some(1),
        noop_progress(),
    )
    .await
    .unwrap();

    let src_index = BTreeIndex::load(src_store, None, &LanceCache::no_cache(), true)
        .await
        .unwrap();
    assert!(src_index.ranges_to_files.is_some());

    let dst_store = Arc::new(LanceIndexStore::new(
        Arc::new(Storage::memory()),
        Path::from("ranged_dst"),
        Arc::new(LanceCache::no_cache()),
    ));
    let mapping: HashMap<u64, Option<u64>> = all_ids
        .into_iter()
        .map(|id| (id, Some(id + 50_000)))
        .collect();
    let pool_limit = 24 * 1024 * 1024;
    let (peak, pool) = make_btree_test_pool(pool_limit);

    src_index
        .remap_with_memory_pool(
            RowAddrTranslator::sync(RowAddrRemap::Direct(mapping)),
            dst_store.as_ref(),
            pool.clone(),
        )
        .await
        .unwrap();

    assert_eq!(pool.reserved(), 0);
    assert!(
        peak.peak_reserved() > 0 && peak.peak_reserved() <= pool_limit,
        "range-partitioned remap peak {} outside (0, 24 MiB]",
        peak.peak_reserved()
    );

    let remapped = BTreeIndex::load(dst_store, None, &LanceCache::no_cache(), true)
        .await
        .unwrap();
    let metrics = LocalMetricsCollector::default();
    for (part, probe) in [(0u32, 0u64), (0, 512), (1, 1024), (1, 2047)] {
        let target = format!("p{part}_{probe:06}_{pad}");
        let SearchResult::Exact(found) = remapped
            .search(
                &SargableQuery::Equals(ScalarValue::Utf8(Some(target))),
                &metrics,
            )
            .await
            .unwrap()
        else {
            panic!("expected exact search result");
        };
        assert_eq!(
            found.selected_rows(),
            &lance_select::RowAddrTreeMap::from_iter([probe + 50_000])
        );
    }
}

#[tokio::test]
async fn test_btree_constant_9mib_page_and_multi_entry_borrowed_lookup_flush_under_24mib() {
    // Subcase A (pivot-r3 #1): Two consecutive singleton batches with the
    // SAME 9 MiB UTF-8 key in a 2-row page under a 24 MiB pool compare the
    // borrowed array element before allocating `max_val`, avoiding a third
    // unreserved 9 MiB copy.
    let store_a = Arc::new(LanceIndexStore::new(
        Arc::new(Storage::memory()),
        Path::from("const_9mib"),
        Arc::new(LanceCache::no_cache()),
    ));
    let key_9m = format!("c_{}", "9".repeat(9 * 1024 * 1024));
    let pool_limit = 24 * 1024 * 1024;
    let (peak_a, pool_a) = make_btree_test_pool(pool_limit);
    let stats_a = Arc::new(ScalarMemoryStats::default());
    write_btree_index_with_memory_pool(
        make_wide_utf8_stream(vec![(key_9m.clone(), 10), (key_9m.clone(), 20)], 1),
        store_a.as_ref(),
        2,
        None,
        None,
        pool_a.clone(),
        BTreeWriteOptions::for_pool(pool_a.as_ref()),
        stats_a.clone(),
    )
    .await
    .unwrap();
    assert_eq!(pool_a.reserved(), 0);
    assert_eq!(stats_a.oversize_grants(), 0);
    assert!(
        peak_a.peak_reserved() <= pool_limit,
        "constant 9 MiB page peak {} exceeded 24 MiB",
        peak_a.peak_reserved()
    );
    let idx_a = BTreeIndex::load(store_a, None, &LanceCache::no_cache(), true)
        .await
        .unwrap();
    let metrics = LocalMetricsCollector::default();
    let SearchResult::Exact(found_a) = idx_a
        .search(
            &SargableQuery::Equals(ScalarValue::Utf8(Some(key_9m))),
            &metrics,
        )
        .await
        .unwrap()
    else {
        panic!("expected exact search result");
    };
    assert_eq!(
        found_a.selected_rows(),
        &lance_select::RowAddrTreeMap::from_iter([10u64, 20u64])
    );

    // Subcase B (pivot-r3 #2): 24 MiB merge with 9 MiB old-segment `z` peer,
    // page size 2, and singleton inputs `[a, b, c, 2.5 MiB d, 2 MiB e]`.
    // Multi-entry lookup serialization uses borrowed builders (zero
    // `ScalarValue::clone()`), staying strictly <= 24 MiB with zero oversize
    // grants and exact query parity.
    let seg_store = Arc::new(LanceIndexStore::new(
        Arc::new(Storage::memory()),
        Path::from("seg_z_9mib"),
        Arc::new(LanceCache::no_cache()),
    ));
    let key_z = format!("z_{}", "z".repeat(9 * 1024 * 1024));
    train_btree_index(
        make_wide_utf8_stream(vec![(key_z.clone(), 99)], 1),
        seg_store.as_ref(),
        2,
        None,
        None,
    )
    .await
    .unwrap();
    let seg = BTreeIndex::load(seg_store, None, &LanceCache::no_cache(), true)
        .await
        .unwrap();

    let key_d = format!("d_{}", "d".repeat(2560 * 1024));
    let key_e = format!("e_{}", "e".repeat(2048 * 1024));
    let new_stream = make_wide_utf8_stream(
        vec![
            ("a_small".to_string(), 1),
            ("b_small".to_string(), 2),
            ("c_small".to_string(), 3),
            (key_d.clone(), 4),
            (key_e.clone(), 5),
        ],
        1,
    );
    let dest_store = Arc::new(LanceIndexStore::new(
        Arc::new(Storage::memory()),
        Path::from("merged_borrowed_lookup"),
        Arc::new(LanceCache::no_cache()),
    ));
    let (peak_b, pool_b) = make_btree_test_pool(pool_limit);
    let (_created, stats_b) = BTreeIndex::merge_segments_with_memory_pool_and_stats(
        &[seg],
        new_stream,
        dest_store.as_ref(),
        &[None],
        pool_b.clone(),
    )
    .await
    .unwrap();

    assert_eq!(pool_b.reserved(), 0);
    assert_eq!(stats_b.oversize_grants(), 0);
    assert!(
        peak_b.peak_reserved() <= pool_limit,
        "multi-entry borrowed lookup merge peak {} exceeded 24 MiB",
        peak_b.peak_reserved()
    );
    let merged = BTreeIndex::load(dest_store, None, &LanceCache::no_cache(), true)
        .await
        .unwrap();
    for (target, expected_row) in [
        ("a_small".to_string(), 1u64),
        ("b_small".to_string(), 2),
        ("c_small".to_string(), 3),
        (key_d, 4),
        (key_e, 5),
        (key_z, 99),
    ] {
        let SearchResult::Exact(found) = merged
            .search(
                &SargableQuery::Equals(ScalarValue::Utf8(Some(target))),
                &metrics,
            )
            .await
            .unwrap()
        else {
            panic!("expected exact search result");
        };
        assert_eq!(
            found.selected_rows(),
            &lance_select::RowAddrTreeMap::from_iter([expected_row])
        );
    }
}

#[tokio::test]
async fn test_btree_page_accumulator_coalesces_narrow_pieces_and_flushes_tail() {
    let store = Arc::new(LanceIndexStore::new(
        Arc::new(Storage::memory()),
        Path::from("btree_coalesce_test"),
        Arc::new(LanceCache::no_cache()),
    ));
    let (peak, pool) = make_btree_test_pool(16 * 1024 * 1024);
    let stats = Arc::new(ScalarMemoryStats::default());
    let schema = Arc::new(Schema::new(vec![
        Field::new(VALUE_COLUMN_NAME, DataType::Int64, true),
        Field::new(ROW_ADDR, DataType::UInt64, false),
    ]));
    // Send 5 narrow 3-row batches into a logical page size of 10 rows
    // (1 full coalesced page + 1 partial 5-row tail page).
    let batches: Vec<datafusion_common::Result<RecordBatch>> = (0..5i64)
        .map(|chunk| {
            let base = chunk * 3;
            Ok(RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from(vec![base, base + 1, base + 2])),
                    Arc::new(UInt64Array::from(vec![
                        base as u64,
                        (base + 1) as u64,
                        (base + 2) as u64,
                    ])),
                ],
            )
            .unwrap())
        })
        .collect();
    let stream: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(
        Arc::clone(&schema),
        stream::iter(batches),
    ));
    let _files = write_btree_index_with_memory_pool(
        stream,
        store.as_ref(),
        10,
        None,
        None,
        pool.clone(),
        super::BTreeWriteOptions::for_pool(pool.as_ref()),
        stats.clone(),
    )
    .await
    .unwrap();

    assert!(peak.peak_reserved() > 0);
    assert_eq!(pool.reserved(), 0);
    let idx = BTreeIndex::load(store, None, &LanceCache::no_cache(), true)
        .await
        .unwrap();
    let metrics = LocalMetricsCollector::default();
    for v in 0..15i64 {
        let SearchResult::Exact(found) = idx
            .search(
                &SargableQuery::Equals(ScalarValue::Int64(Some(v))),
                &metrics,
            )
            .await
            .unwrap()
        else {
            panic!("expected exact search result");
        };
        assert_eq!(
            found.selected_rows(),
            &lance_select::RowAddrTreeMap::from_iter([v as u64])
        );
    }
}

#[tokio::test]
async fn test_btree_page_accumulator_skips_coalescing_for_sliced_wide_parent_buffer() {
    use arrow_array::StringArray;

    let store = Arc::new(LanceIndexStore::new(
        Arc::new(Storage::memory()),
        Path::from("btree_sliced_wide_parent_test"),
        Arc::new(LanceCache::no_cache()),
    ));
    let (_peak, pool) = make_btree_test_pool(16 * 1024 * 1024);
    let stats = Arc::new(ScalarMemoryStats::default());
    let flat_schema = Arc::new(Schema::new(vec![
        Field::new(VALUE_COLUMN_NAME, DataType::Utf8, true),
        Field::new(ROW_ADDR, DataType::UInt64, false),
    ]));
    let mut sub_index_file = store
        .new_index_file(BTREE_PAGES_NAME, flat_schema.clone())
        .await
        .unwrap();
    let mut lookup_buf = super::BTreeLookupBuffer::new(
        DataType::Utf8,
        super::btree_lookup_schema(&DataType::Utf8),
        BTREE_LOOKUP_NAME.to_string(),
        8 * 1024 * 1024,
        i32::MAX as u64,
        pool.clone(),
        stats.clone(),
    );
    let mut acc = super::BTreePageAccumulator::with_coalesce_bytes(
        10,
        i32::MAX as u64,
        super::BTreePageAccumulator::coalesce_bytes_for_pool(pool.as_ref()),
    );
    let wide_1mib = format!("a_{}", "x".repeat(1024 * 1024));
    let parent = RecordBatch::try_new(
        flat_schema.clone(),
        vec![
            Arc::new(StringArray::from(vec![wide_1mib.as_str(), "z"])),
            Arc::new(UInt64Array::from(vec![0u64, 1])),
        ],
    )
    .unwrap();
    // Zero-copy 1-row tail slice has tiny logical size but retains the
    // 1 MiB parent Arrow buffer; accumulator must NOT buffer it in
    // `pending_pieces`.
    let tail_slice = parent.slice(1, 1);
    drop(parent);
    let completed = acc
        .write_batch(
            tail_slice,
            &flat_schema,
            sub_index_file.as_mut(),
            &mut lookup_buf,
            store.as_ref(),
            true,
        )
        .await
        .unwrap();
    assert_eq!(completed, 0);
    assert!(
        acc.pending_pieces.is_empty(),
        "sliced wide parent batch must stream immediately instead of coalescing"
    );
    assert!(
        pool.reserved() < 64 * 1024,
        "retained memory after streaming sliced wide parent should be tiny; reserved={}",
        pool.reserved()
    );
    acc.finish_partial_page(
        &flat_schema,
        sub_index_file.as_mut(),
        &mut lookup_buf,
        store.as_ref(),
    )
    .await
    .unwrap();
    let _ = sub_index_file.finish().await.unwrap();
    let _ = lookup_buf.finish(store.as_ref(), None).await.unwrap();
    assert_eq!(pool.reserved(), 0);
}
