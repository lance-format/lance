// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::tests::utf8_value_stream;
use super::*;

use arrow_array::StringArray;

fn make_bitmap_test_pool(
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

#[tokio::test]
async fn test_bitmap_24mib_byte_bounded_sort_1472x4kib_multi_slice() {
    use arrow_schema::SortOptions;
    use datafusion_physical_expr::{PhysicalSortExpr, expressions::Column};
    use datafusion_physical_plan::sorts::sort::SortExec;
    use lance_datafusion_exec::exec::{
        HardCapBatchSizeExec, LanceExecutionOptions, OneShotExec, execute_plan_with_context,
        new_task_context_with_pool,
    };

    // Exact r1 counterexample: 1,472 distinct 4 KiB UTF-8 keys sorted
    // through real ByteBoundedSortExec into BitmapBatchWriter sharing ONE
    // 24 MiB FairSpillPool across multiple lazy slices.
    let pool_limit = 24 * 1024 * 1024;
    let (peak, pool) = make_bitmap_test_pool(pool_limit);
    let pad = "b".repeat(4096 - 12);
    let schema = Arc::new(Schema::new(vec![
        Field::new(VALUE_COLUMN_NAME, DataType::Utf8, true),
        Field::new(ROW_ADDR, DataType::UInt64, false),
    ]));
    let vals: Vec<Option<String>> = (0..1472u64)
        .rev()
        .map(|i| Some(format!("k_{i:06}_{pad}")))
        .collect();
    let ids: Vec<u64> = (0..1472u64).rev().collect();
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(arrow_array::StringArray::from(vals)),
            Arc::new(UInt64Array::from(ids)),
        ],
    )
    .unwrap();
    let raw_stream: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(
        schema,
        stream::iter(vec![Ok(batch)]),
    ));
    let sort_expr = PhysicalSortExpr {
        expr: Arc::new(Column::new(VALUE_COLUMN_NAME, 0)),
        options: SortOptions {
            descending: false,
            nulls_first: true,
        },
    };
    let capped: Arc<dyn datafusion_physical_plan::ExecutionPlan> = Arc::new(
        HardCapBatchSizeExec::new(Arc::new(OneShotExec::new(raw_stream)), 1024 * 1024),
    );
    let sort_plan: Arc<dyn datafusion_physical_plan::ExecutionPlan> =
        Arc::new(SortExec::new([sort_expr].into(), capped));
    assert_eq!(
        lance_datafusion_exec::byte_bounded_sort::rewrite_constrained_sorts(
            Arc::clone(&sort_plan),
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
    let sorted_stream = execute_plan_with_context(sort_plan, opts, ctx).unwrap();

    let (_tmp, store) = test_util::index_store();
    let stats = Arc::new(ScalarMemoryStats::default());
    BitmapIndexPlugin::streaming_build_and_write_with_pool(
        sorted_stream,
        Vec::new(),
        store.as_ref(),
        BITMAP_LOOKUP_NAME,
        pool.clone(),
        stats.clone(),
    )
    .await
    .unwrap();

    assert_eq!(pool.reserved(), 0);
    assert!(
        peak.peak_reserved() <= pool_limit,
        "peak {} exceeded 24 MiB",
        peak.peak_reserved()
    );
    let loaded = BitmapIndex::load(store, None, &LanceCache::no_cache(), true)
        .await
        .unwrap();
    assert_eq!(loaded.index_map.len(), 1472);
    let probe_key = OrderableScalarValue(ScalarValue::Utf8(Some(format!("k_{:06}_{pad}", 777))));
    assert_eq!(
        *loaded.load_bitmap(&probe_key, None).await.unwrap(),
        RowAddrTreeMap::from_iter([777u64])
    );
}

#[tokio::test]
async fn test_bitmap_24mib_32_source_1mib_first_key_sequential_merge() {
    // Exact r3 P1 #4 counterexample: 32 sequential sources each storing a
    // ~1 MiB first-key posting (32 × 1 MiB = 32 MiB > 24 MiB if exhausted
    // singleton batches were retained). With immediate drop & shrink on
    // `row_offset + 1 >= batch_end`, peak stays well inside 24 MiB with
    // `oversize_grants == 0`.
    let mut big_posting = RowAddrTreeMap::new();
    // ~1.05 MiB serialized roaring bitmap (non-contiguous dense chunks across fragments).
    for frag in 0..135u32 {
        let mut bm = RoaringBitmap::new();
        for off in (0..65_536u32).step_by(2) {
            bm.insert(off);
        }
        big_posting.insert_bitmap(frag, bm);
    }
    assert!(
        big_posting.serialized_size() >= 1024 * 1024,
        "expected >= 1 MiB posting, got {}",
        big_posting.serialized_size()
    );

    let mut dirs = Vec::new();
    let mut sources = Vec::new();
    for src in 0..32usize {
        let (dir, store) = test_util::index_store();
        let mut writer =
            new_bitmap_batch_writer(store.as_ref(), BITMAP_LOOKUP_NAME, &DataType::Utf8)
                .await
                .unwrap();
        writer
            .emit(
                ScalarValue::Utf8(Some("k0_shared".to_string())),
                &big_posting,
            )
            .await
            .unwrap();
        writer
            .emit(
                ScalarValue::Utf8(Some(format!("k1_src_{src:02}"))),
                &RowAddrTreeMap::from_iter([10_000_000 + src as u64]),
            )
            .await
            .unwrap();
        writer.finish().await.unwrap();
        let idx = BitmapIndex::load(store, None, &LanceCache::no_cache(), true)
            .await
            .unwrap();
        dirs.push(dir);
        sources.push(idx);
    }

    let pool_limit = 24 * 1024 * 1024;
    let (peak, pool) = make_bitmap_test_pool(pool_limit);
    let (_dest_dir, dest) = test_util::index_store();
    let (_created, stats) = BitmapIndex::merge_segments_with_memory_pool_and_stats(
        &sources,
        utf8_value_stream(std::iter::empty::<Option<&str>>(), std::iter::empty()),
        dest.as_ref(),
        &vec![None; sources.len()],
        pool.clone(),
    )
    .await
    .unwrap();

    assert_eq!(
        stats.oversize_grants(),
        0,
        "32-source 1 MiB sequential merge must not use oversize grants"
    );
    assert_eq!(pool.reserved(), 0);
    assert!(
        peak.peak_reserved() <= pool_limit,
        "32-source sequential merge peak {} exceeded 24 MiB",
        peak.peak_reserved()
    );
    let merged = BitmapIndex::load(dest, None, &LanceCache::no_cache(), true)
        .await
        .unwrap();
    assert_eq!(merged.index_map.len(), 33);
    assert_eq!(
        *merged
            .load_bitmap(
                &OrderableScalarValue(ScalarValue::Utf8(Some("k0_shared".to_string()))),
                None,
            )
            .await
            .unwrap(),
        big_posting
    );
}

#[tokio::test]
async fn test_bitmap_24mib_33_source_local_window_merge_and_lru_eviction() {
    // Exact r2/r4 counterexample: 33 local sources (> MAX_OPEN_LOCAL_MERGE_SOURCES)
    // forcing `MergeBitmapReader::Window` under a strict 24 MiB pool, verifying
    // byte-truncated windows, `first = row` reload without prefix re-read,
    // LRU eviction, `oversize_grants == 0`, and exact merged query parity.
    let keys = 64u64;
    let mut dirs = Vec::new();
    let mut sources = Vec::new();
    // ~16 KiB posting per key -> 64 keys × 16 KiB = ~1 MiB per source (> max_window_bytes ~248 KiB)
    // so every source's window is byte-truncated and reloaded from `first = row`!
    let mut base_posting = RowAddrTreeMap::new();
    for frag in 0..2u32 {
        let mut bm = RoaringBitmap::new();
        for off in (0..65_536u32).step_by(2) {
            bm.insert(off);
        }
        base_posting.insert_bitmap(frag, bm);
    }

    for src in 0..33u64 {
        let (dir, store) = test_util::index_store();
        let mut writer =
            new_bitmap_batch_writer(store.as_ref(), BITMAP_LOOKUP_NAME, &DataType::Utf8)
                .await
                .unwrap();
        for k in 0..keys {
            let mut posting = base_posting.clone();
            posting.insert((1000 + src) << 32 | k);
            writer
                .emit(ScalarValue::Utf8(Some(format!("wk_{k:04}"))), &posting)
                .await
                .unwrap();
        }
        writer.finish().await.unwrap();
        let idx = BitmapIndex::load(store, None, &LanceCache::no_cache(), true)
            .await
            .unwrap();
        dirs.push(dir);
        sources.push(idx);
    }

    let pool_limit = 24 * 1024 * 1024;
    let (peak, pool) = make_bitmap_test_pool(pool_limit);
    let (_dest_dir, dest) = test_util::index_store();
    let (_created, stats) = BitmapIndex::merge_segments_with_memory_pool_and_stats(
        &sources,
        utf8_value_stream(std::iter::empty::<Option<&str>>(), std::iter::empty()),
        dest.as_ref(),
        &vec![None; sources.len()],
        pool.clone(),
    )
    .await
    .unwrap();

    assert_eq!(
        stats.oversize_grants(),
        0,
        "33-source local window merge must not use oversize grants"
    );
    assert_eq!(pool.reserved(), 0);
    assert!(
        peak.peak_reserved() <= pool_limit,
        "33-source window merge peak {} exceeded 24 MiB",
        peak.peak_reserved()
    );
    let merged = BitmapIndex::load(dest, None, &LanceCache::no_cache(), true)
        .await
        .unwrap();
    assert_eq!(merged.index_map.len(), keys as usize);
    let sample = merged
        .load_bitmap(
            &OrderableScalarValue(ScalarValue::Utf8(Some("wk_0063".to_string()))),
            None,
        )
        .await
        .unwrap();
    for src in 0..33u64 {
        assert!(sample.contains((1000 + src) << 32 | 63));
    }

    // Now verify Finding 3 pressure case: 33 local sources holding ~7.4 MiB
    // of live LRU windows (`hk_0001..hk_0014` loaded when `hk_0000_seed` is
    // consumed) while `new_data` builds and emits a ~10 MiB posting
    // (`hk_0000_z_heavy`, sorting right between `hk_0000_seed` and `hk_0001`).
    // Combined live windows (~7.4 MiB) + decoded builder (~10 MiB) + serialized
    // writer entry (~10 MiB) = ~27.4 MiB > 24 MiB, so `BitmapBatchWriter` MUST
    // evict live `OldSegments` LRU windows before granting oversize!
    let mut p_dirs = Vec::new();
    let mut p_sources = Vec::new();
    for src in 0..33u64 {
        let (dir, store) = test_util::index_store();
        let mut writer =
            new_bitmap_batch_writer(store.as_ref(), BITMAP_LOOKUP_NAME, &DataType::Utf8)
                .await
                .unwrap();
        let mut seed_posting = base_posting.clone();
        seed_posting.insert((2000 + src) << 32);
        writer
            .emit(
                ScalarValue::Utf8(Some("hk_0000_seed".to_string())),
                &seed_posting,
            )
            .await
            .unwrap();
        for k in 1..15u64 {
            let mut posting = base_posting.clone();
            posting.insert((2000 + src) << 32 | k);
            writer
                .emit(ScalarValue::Utf8(Some(format!("hk_{k:04}"))), &posting)
                .await
                .unwrap();
        }
        writer.finish().await.unwrap();
        let idx = BitmapIndex::load(store, None, &LanceCache::no_cache(), true)
            .await
            .unwrap();
        p_dirs.push(dir);
        p_sources.push(idx);
    }
    // Build a sorted `new_data` stream for `"hk_0000_z_heavy"` with 1,280
    // fragments × 32,768 rows (~10 MiB Roaring bitmap, ~10 MiB serialized)
    // in 32 KiB-row batches so the builder + writer grow cleanly under 24 MiB.
    let mut heavy_batches = Vec::new();
    let heavy_schema = Arc::new(Schema::new(vec![
        Field::new(VALUE_COLUMN_NAME, DataType::Utf8, true),
        Field::new(ROW_ADDR, DataType::UInt64, false),
    ]));
    for chunk in 0..1280u64 {
        // 1,280 distinct fragments × 8,192 alternating offsets -> 1,280 Bitmap
        // containers × 8 KiB = ~10.0 MiB in builder + ~10.0 MiB serialized!
        let frag = 5000 + chunk;
        let vals = vec![Some("hk_0000_z_heavy"); 8192];
        let ids: Vec<u64> = (0..8192u64).map(|j| (frag << 32) | (j * 8)).collect();
        heavy_batches.push(Ok(RecordBatch::try_new(
            heavy_schema.clone(),
            vec![
                Arc::new(arrow_array::StringArray::from(vals)),
                Arc::new(UInt64Array::from(ids)),
            ],
        )
        .unwrap()));
    }
    let heavy_stream: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(
        heavy_schema,
        stream::iter(heavy_batches),
    ));

    let (p_peak, p_pool) = make_bitmap_test_pool(pool_limit);
    let (_p_dest_dir, p_dest) = test_util::index_store();
    let (_p_created, p_stats) = BitmapIndex::merge_segments_with_memory_pool_and_stats(
        &p_sources,
        heavy_stream,
        p_dest.as_ref(),
        &vec![None; p_sources.len()],
        p_pool.clone(),
    )
    .await
    .unwrap();
    assert!(
        p_stats.lru_evictions() > 0,
        "33-source large-posting pressure merge must evict LRU windows before oversize"
    );
    assert_eq!(
        p_stats.oversize_grants(),
        0,
        "33-source large-posting pressure merge must not grant oversize after LRU eviction"
    );
    assert_eq!(p_pool.reserved(), 0);
    assert!(
        p_peak.peak_reserved() <= pool_limit,
        "33-source large-posting pressure peak {} exceeded 24 MiB",
        p_peak.peak_reserved()
    );
    let p_merged = BitmapIndex::load(p_dest, None, &LanceCache::no_cache(), true)
        .await
        .unwrap();
    assert_eq!(p_merged.index_map.len(), 16);
    let heavy_loaded = p_merged
        .load_bitmap(
            &OrderableScalarValue(ScalarValue::Utf8(Some("hk_0000_z_heavy".to_string()))),
            None,
        )
        .await
        .unwrap();
    assert!(heavy_loaded.contains(5000u64 << 32));
    assert!(heavy_loaded.contains(((5000u64 + 1279) << 32) | (8191 * 8)));
    let reloaded_tail = p_merged
        .load_bitmap(
            &OrderableScalarValue(ScalarValue::Utf8(Some("hk_0014".to_string()))),
            None,
        )
        .await
        .unwrap();
    for src in 0..33u64 {
        assert!(reloaded_tail.contains((2000 + src) << 32 | 14));
    }
}

#[tokio::test]
async fn test_bitmap_memory_pool_reactive_flush_boolean_remap_and_ample_fast_path() {
    // 1. Tight pool forces reactive flushes on high-cardinality Utf8 build.
    let (peak_tight, pool_tight) = make_bitmap_test_pool(128 * 1024);
    let stats_tight = Arc::new(ScalarMemoryStats::default());
    let (_tmp1, store1) = test_util::index_store();
    let pad = "v".repeat(2048);
    let vals: Vec<Option<String>> = (0..256u64)
        .map(|i| Some(format!("hc_{i:04}_{pad}")))
        .collect();
    let stream = utf8_value_stream(vals.iter().map(|s| s.as_deref()), 0..256u64);
    BitmapIndexPlugin::streaming_build_and_write_with_pool(
        stream,
        Vec::new(),
        store1.as_ref(),
        BITMAP_LOOKUP_NAME,
        pool_tight.clone(),
        stats_tight.clone(),
    )
    .await
    .unwrap();
    assert_eq!(pool_tight.reserved(), 0);
    assert!(
        stats_tight.reactive_flushes() > 0,
        "expected reactive flush under 128 KiB pool"
    );
    assert!(peak_tight.peak_reserved() <= 128 * 1024);

    // 2. Remap under strict pool preserves parity and releases 100%.
    let loaded = BitmapIndex::load(store1, None, &LanceCache::no_cache(), true)
        .await
        .unwrap();
    let (_tmp_rm, store_rm) = test_util::index_store();
    let mut map = HashMap::new();
    for i in 0..256u64 {
        map.insert(i, Some(i + 5000));
    }
    let translator =
        RowAddrTranslator::sync(lance_core::utils::row_addr_remap::RowAddrRemap::Direct(map));
    loaded
        .remap_with_memory_pool(
            translator.as_ref(),
            store_rm.as_ref(),
            pool_tight.clone(),
            Arc::new(ScalarMemoryStats::default()),
        )
        .await
        .unwrap();
    assert_eq!(pool_tight.reserved(), 0);
    let remapped = BitmapIndex::load(store_rm, None, &LanceCache::no_cache(), true)
        .await
        .unwrap();
    assert_eq!(
        *remapped
            .load_bitmap(
                &OrderableScalarValue(ScalarValue::Utf8(Some(format!("hc_{:04}_{pad}", 42)))),
                None,
            )
            .await
            .unwrap(),
        RowAddrTreeMap::from_iter([5042u64])
    );

    // 3. Boolean grouping drops builders by value and accounts accurately.
    let (peak_bool, pool_bool) = make_bitmap_test_pool(16 * 1024 * 1024);
    let stats_bool = Arc::new(ScalarMemoryStats::default());
    let (_tmp_b, store_b) = test_util::index_store();
    let bool_schema = Arc::new(Schema::new(vec![
        Field::new(VALUE_COLUMN_NAME, DataType::Boolean, true),
        Field::new(ROW_ADDR, DataType::UInt64, false),
    ]));
    let bool_vals: Vec<Option<bool>> = (0..10_000u64)
        .map(|i| match i % 3 {
            0 => None,
            1 => Some(false),
            _ => Some(true),
        })
        .collect();
    let bool_batch = RecordBatch::try_new(
        bool_schema.clone(),
        vec![
            Arc::new(arrow_array::BooleanArray::from(bool_vals)),
            Arc::new(UInt64Array::from_iter_values(0..10_000u64)),
        ],
    )
    .unwrap();
    BitmapIndexPlugin::streaming_build_and_write_with_pool(
        Box::pin(RecordBatchStreamAdapter::new(
            bool_schema,
            stream::iter(vec![Ok(bool_batch)]),
        )),
        Vec::new(),
        store_b.as_ref(),
        BITMAP_LOOKUP_NAME,
        pool_bool.clone(),
        stats_bool.clone(),
    )
    .await
    .unwrap();
    assert_eq!(pool_bool.reserved(), 0);
    assert!(peak_bool.peak_reserved() > 0);
    assert_eq!(stats_bool.oversize_grants(), 0);

    // 4. Ample 512 MiB pool fast path: zero try_grow_failures, zero reactive flushes.
    let (_, pool_ample) = make_bitmap_test_pool(512 * 1024 * 1024);
    let stats_ample = Arc::new(ScalarMemoryStats::default());
    let (_tmp_a, store_a) = test_util::index_store();
    BitmapIndexPlugin::streaming_build_and_write_with_pool(
        utf8_value_stream(vals.iter().map(|s| s.as_deref()), 0..256u64),
        Vec::new(),
        store_a.as_ref(),
        BITMAP_LOOKUP_NAME,
        pool_ample.clone(),
        stats_ample.clone(),
    )
    .await
    .unwrap();
    assert_eq!(pool_ample.reserved(), 0);
    assert_eq!(stats_ample.try_grow_failures(), 0);
    assert_eq!(stats_ample.reactive_flushes(), 0);
    assert_eq!(stats_ample.oversize_grants(), 0);
}

#[tokio::test]
async fn test_bitmap_remap_accounts_simultaneous_source_and_dest_postings() {
    // Low-cardinality index with 2 large postings (~600 KiB each decoded):
    // remapping into a tight pool MUST account both source and destination
    // simultaneously (peak >= src + remapped) and trigger reactive flush
    // while releasing 100% of reservations upon completion.
    let (_tmp_src, src_store) = test_util::index_store();
    let (_tmp_dst, dst_store) = test_util::index_store();

    let mut keys_in: Vec<Option<i32>> = Vec::with_capacity(200_000);
    let mut addrs_in: Vec<u64> = Vec::with_capacity(200_000);
    for key in 0..2i32 {
        for i in 0..100_000u64 {
            keys_in.push(Some(key));
            // Spread across fragments so each RowAddrTreeMap holds real roaring containers.
            let frag = (i / 100) as u32;
            let off = (i % 100) as u32 * 3 + key as u32;
            addrs_in.push((u64::from(frag) << 32) | u64::from(off));
        }
    }
    let schema = Arc::new(Schema::new(vec![
        Field::new(VALUE_COLUMN_NAME, DataType::Int32, true),
        Field::new(ROW_ADDR, DataType::UInt64, false),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(arrow_array::Int32Array::from(keys_in)),
            Arc::new(UInt64Array::from(addrs_in.clone())),
        ],
    )
    .unwrap();
    let (_, build_pool) = make_bitmap_test_pool(64 * 1024 * 1024);
    BitmapIndexPlugin::streaming_build_and_write_with_pool(
        Box::pin(RecordBatchStreamAdapter::new(
            schema,
            stream::iter(vec![Ok(batch)]),
        )),
        Vec::new(),
        src_store.as_ref(),
        BITMAP_LOOKUP_NAME,
        build_pool,
        Arc::new(ScalarMemoryStats::default()),
    )
    .await
    .unwrap();
    let loaded = BitmapIndex::load(src_store, None, &LanceCache::no_cache(), true)
        .await
        .unwrap();
    let sample_src = loaded.load_bitmap_at(0, None, true).await.unwrap();
    let single_posting_bytes = sample_src.deep_size_of();
    assert!(single_posting_bytes > 50 * 1024);

    let remap_map: HashMap<u64, Option<u64>> =
        addrs_in.into_iter().map(|a| (a, Some(a + 1))).collect();
    let remap = RowAddrRemap::direct(remap_map);
    let (peak, remap_pool) = make_bitmap_test_pool(single_posting_bytes * 4);
    let stats = Arc::new(ScalarMemoryStats::default());
    let mut writer = new_bounded_bitmap_batch_writer_with_pool(
        dst_store.as_ref(),
        BITMAP_LOOKUP_NAME,
        loaded.value_type(),
        None,
        remap_pool.clone(),
        stats.clone(),
    )
    .await
    .unwrap();
    let mut posting_remap = PostingRemap::new((&remap).into());
    remap_index_map(&loaded, &mut posting_remap, &mut writer)
        .await
        .unwrap();
    writer.finish().await.unwrap();

    assert_eq!(remap_pool.reserved(), 0);
    assert!(
        peak.peak_reserved() >= single_posting_bytes * 2,
        "remap must account simultaneous source + destination postings (peak={} < 2 * {})",
        peak.peak_reserved(),
        single_posting_bytes
    );
}

#[tokio::test]
async fn test_bitmap_wide_key_retained_across_batches_remains_accounted() {
    use tokio::sync::mpsc;

    // Stream a 2 MiB UTF-8 key split across batch 0 and batch 1, followed by
    // a null batch (retaining `last_non_null_key` across batch boundaries).
    // Verify `pool.reserved() >= 2 MiB` AFTER each batch is consumed &
    // dropped while waiting for the next batch, and 0 on completion.
    let (_tmp, store) = test_util::index_store();
    let schema = Arc::new(Schema::new(vec![
        Field::new(VALUE_COLUMN_NAME, DataType::Utf8, true),
        Field::new(ROW_ADDR, DataType::UInt64, false),
    ]));
    let wide_key = format!("k_{}", "w".repeat(2 * 1024 * 1024));
    let batch0 = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(StringArray::from(vec![Some(wide_key.as_str())])),
            Arc::new(UInt64Array::from(vec![1u64])),
        ],
    )
    .unwrap();
    let batch1 = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(StringArray::from(vec![Some(wide_key.as_str())])),
            Arc::new(UInt64Array::from(vec![2u64])),
        ],
    )
    .unwrap();
    let batch2_null = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(StringArray::from(vec![None::<&str>])),
            Arc::new(UInt64Array::from(vec![3u64])),
        ],
    )
    .unwrap();

    let (tx, rx) =
        mpsc::channel::<std::result::Result<RecordBatch, datafusion_common::DataFusionError>>(1);
    let data_stream: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(
        schema,
        stream::unfold(rx, |mut rx| async move {
            rx.recv().await.map(|item| (item, rx))
        }),
    ));

    let (_peak, pool) = make_bitmap_test_pool(32 * 1024 * 1024);
    let pool_bg = pool.clone();
    let store_bg = store.clone();
    let build_task = tokio::spawn(async move {
        BitmapIndexPlugin::streaming_build_and_write_with_pool(
            data_stream,
            Vec::new(),
            store_bg.as_ref(),
            BITMAP_LOOKUP_NAME,
            pool_bg,
            Arc::new(ScalarMemoryStats::default()),
        )
        .await
    });

    // Send batch 0 and wait until `emit_sorted_runs` has processed it and
    // parked on `data_source.try_next()` with `current_key` retained.
    tx.send(Ok(batch0)).await.unwrap();
    let mut observed_current_key = false;
    for _ in 0..200 {
        if pool.reserved() >= 2 * 1024 * 1024 {
            observed_current_key = true;
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    }
    assert!(
        observed_current_key,
        "retained 2 MiB current_key must remain accounted across batch boundary (reserved={})",
        pool.reserved()
    );

    // Send batch 1 (same key) then batch 2 (null run: `current_key` becomes
    // null while `last_non_null_key` retains the 2 MiB UTF-8 key across
    // batch boundary!).
    tx.send(Ok(batch1)).await.unwrap();
    tx.send(Ok(batch2_null)).await.unwrap();
    for _ in 0..200 {
        if tx.capacity() == 1 && pool.reserved() >= 2 * 1024 * 1024 {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    }
    assert!(
        pool.reserved() >= 2 * 1024 * 1024,
        "retained 2 MiB last_non_null_key must remain accounted across null batch boundary (reserved={})",
        pool.reserved()
    );

    drop(tx);
    build_task.await.unwrap().unwrap();
    assert_eq!(pool.reserved(), 0);
}

#[tokio::test]
async fn test_bitmap_merge_accounts_multi_segment_null_postings_under_tight_pool() {
    // Two source segments with large disjoint null postings: merging them
    // must account null union bytes against the shared MemoryPool inside
    // `OldSegments::take_null_bitmap` and release 100% on completion.
    let mut sources = Vec::new();
    let mut _tmps = Vec::new();
    for seg in 0..2u32 {
        let (tmp, store) = test_util::index_store();
        let mut keys: Vec<Option<i32>> = Vec::with_capacity(80_000);
        let mut addrs: Vec<u64> = Vec::with_capacity(80_000);
        for i in 0..80_000u64 {
            keys.push(None);
            let frag = seg * 1000 + (i / 100) as u32;
            let off = (i % 100) as u32 * 3;
            addrs.push((u64::from(frag) << 32) | u64::from(off));
        }
        let schema = Arc::new(Schema::new(vec![
            Field::new(VALUE_COLUMN_NAME, DataType::Int32, true),
            Field::new(ROW_ADDR, DataType::UInt64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(arrow_array::Int32Array::from(keys)),
                Arc::new(UInt64Array::from(addrs)),
            ],
        )
        .unwrap();
        let (_, build_pool) = make_bitmap_test_pool(64 * 1024 * 1024);
        BitmapIndexPlugin::streaming_build_and_write_with_pool(
            Box::pin(RecordBatchStreamAdapter::new(
                schema,
                stream::iter(vec![Ok(batch)]),
            )),
            Vec::new(),
            store.as_ref(),
            BITMAP_LOOKUP_NAME,
            build_pool,
            Arc::new(ScalarMemoryStats::default()),
        )
        .await
        .unwrap();
        let loaded = BitmapIndex::load(store, None, &LanceCache::no_cache(), true)
            .await
            .unwrap();
        sources.push(loaded);
        _tmps.push(tmp);
    }

    let null0_bytes = sources[0].load_null_map(None).await.unwrap().deep_size_of();
    let null1_bytes = sources[1].load_null_map(None).await.unwrap().deep_size_of();
    assert!(null0_bytes > 50 * 1024 && null1_bytes > 50 * 1024);

    let (_tmp_dst, dst_store) = test_util::index_store();
    let (peak, merge_pool) = make_bitmap_test_pool((null0_bytes + null1_bytes) * 4);
    let stats = Arc::new(ScalarMemoryStats::default());
    let mut writer = new_bounded_bitmap_batch_writer_with_pool(
        dst_store.as_ref(),
        BITMAP_LOOKUP_NAME,
        &DataType::Int32,
        None,
        merge_pool.clone(),
        stats,
    )
    .await
    .unwrap();
    let old_segments: Vec<OldSegment<'_>> = sources
        .iter()
        .map(|idx| OldSegment {
            index: idx.as_ref(),
            filter: None,
        })
        .collect();
    merge_index_maps(old_segments, &mut writer, None)
        .await
        .unwrap();
    writer.finish().await.unwrap();

    assert_eq!(merge_pool.reserved(), 0);
    assert!(
        peak.peak_reserved() >= null0_bytes + null1_bytes,
        "multi-segment null union must account combined null postings (peak={} < {})",
        peak.peak_reserved(),
        null0_bytes + null1_bytes
    );

    let merged = BitmapIndex::load(dst_store, None, &LanceCache::no_cache(), true)
        .await
        .unwrap();
    assert_eq!(
        merged.load_null_map(None).await.unwrap().len(),
        Some(160_000)
    );
}

#[tokio::test]
async fn test_bitmap_wide_key_transition_accounts_both_keys_during_old_segment_merge() {
    // pivot-r2 counterexample: old segment with a smaller key (`a_old`),
    // merged with two consecutive 2 MiB UTF-8 keys (`b_...`, `c_...`).
    // Both live owned keys (`prev_key` + successor `key` = 4 MiB) MUST be
    // accounted BEFORE awaiting `finish_run` (without cloning `prev_key`
    // into `OrderableScalarValue`), and released cleanly to 0 on finish.
    let (_tmp_old, old_store) = test_util::index_store();
    let (_, old_pool) = make_bitmap_test_pool(32 * 1024 * 1024);
    BitmapIndexPlugin::streaming_build_and_write_with_pool(
        utf8_value_stream([Some("a_old")], 0..1u64),
        Vec::new(),
        old_store.as_ref(),
        BITMAP_LOOKUP_NAME,
        old_pool,
        Arc::new(ScalarMemoryStats::default()),
    )
    .await
    .unwrap();
    let old_idx = BitmapIndex::load(old_store, None, &LanceCache::no_cache(), true)
        .await
        .unwrap();

    let key_b = format!("b_{}", "x".repeat(2 * 1024 * 1024));
    let key_c = format!("c_{}", "y".repeat(2 * 1024 * 1024));
    let (_tmp_dst, dst_store) = test_util::index_store();
    let (peak, merge_pool) = make_bitmap_test_pool(32 * 1024 * 1024);
    BitmapIndexPlugin::streaming_build_and_write_with_pool(
        utf8_value_stream([Some(key_b.as_str()), Some(key_c.as_str())], 10..12u64),
        vec![OldSegment {
            index: old_idx.as_ref(),
            filter: None,
        }],
        dst_store.as_ref(),
        BITMAP_LOOKUP_NAME,
        merge_pool.clone(),
        Arc::new(ScalarMemoryStats::default()),
    )
    .await
    .unwrap();

    assert_eq!(merge_pool.reserved(), 0);
    assert!(
        peak.peak_reserved() >= 4 * 1024 * 1024,
        "transition between consecutive 2 MiB keys must account both keys simultaneously \
         (peak={} < 4 MiB)",
        peak.peak_reserved()
    );
    let merged = BitmapIndex::load(dst_store, None, &LanceCache::no_cache(), true)
        .await
        .unwrap();
    assert_eq!(merged.index_map.len(), 3);
}

#[tokio::test]
async fn test_bitmap_deferred_null_posting_accounts_simultaneous_source_and_dest_no_cache() {
    use lance_index_core::remapping::RowAddrTranslator;

    // Build two BitmapIndex segments each with a NULL posting > 1 MiB
    // (`LAZY_NULL_BITMAP_THRESHOLD_BYTES`) so `BitmapIndex::load` with
    // `LanceCache::no_cache()` defers loading into `NullBitmapState::Lazy`.
    // 1 sparse row per fragment across 60_000 fragments yields ~1.44 MiB
    // serialized roaring bitmap with only 60_000 rows.
    let num_nulls = 60_000usize;
    let mut sources = Vec::new();
    let mut _tmps = Vec::new();
    for seg_idx in 0..2u64 {
        let (tmp, store) = test_util::index_store();
        let schema = Arc::new(Schema::new(vec![
            Field::new(VALUE_COLUMN_NAME, DataType::Int32, true),
            Field::new(ROW_ADDR, DataType::UInt64, false),
        ]));
        let frag_base = seg_idx * (num_nulls as u64);
        let mut vals: Vec<Option<i32>> = vec![None; num_nulls];
        let mut addrs: Vec<u64> = (0..num_nulls)
            .map(|i| ((frag_base + i as u64) << 32) | ((i % 7) as u64))
            .collect();
        vals.push(Some(7));
        addrs.push((frag_base << 32) | 100);
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(arrow_array::Int32Array::from(vals)),
                Arc::new(UInt64Array::from(addrs)),
            ],
        )
        .unwrap();
        let (_, build_pool) = make_bitmap_test_pool(64 * 1024 * 1024);
        BitmapIndexPlugin::streaming_build_and_write_with_pool(
            Box::pin(RecordBatchStreamAdapter::new(
                schema,
                stream::iter(vec![Ok(batch)]),
            )),
            Vec::new(),
            store.as_ref(),
            BITMAP_LOOKUP_NAME,
            build_pool,
            Arc::new(ScalarMemoryStats::default()),
        )
        .await
        .unwrap();
        let loaded = BitmapIndex::load(store, None, &LanceCache::no_cache(), true)
            .await
            .unwrap();
        assert!(
            matches!(loaded.null_state, NullBitmapState::Lazy { .. }),
            "expected deferred Lazy null_state for >256 KiB null posting"
        );
        sources.push(loaded);
        _tmps.push(tmp);
    }

    let null0_bytes = sources[0].load_null_map(None).await.unwrap().deep_size_of();
    let null1_bytes = sources[1].load_null_map(None).await.unwrap().deep_size_of();
    assert!(
        null0_bytes > 256 * 1024 && null1_bytes > 256 * 1024,
        "expected >256 KiB null postings, got {null0_bytes} and {null1_bytes}"
    );

    // 1. Remap with caching disabled must account BOTH the decoded deferred
    // NULL source and the remapped destination simultaneously (`>= 2 * null0_bytes`).
    let (_tmp_remap, remap_store) = test_util::index_store();
    let (remap_peak, remap_pool) = make_bitmap_test_pool(null0_bytes * 8);
    let mut remap_writer = new_bounded_bitmap_batch_writer_with_pool(
        remap_store.as_ref(),
        BITMAP_LOOKUP_NAME,
        &DataType::Int32,
        None,
        remap_pool.clone(),
        Arc::new(ScalarMemoryStats::default()),
    )
    .await
    .unwrap();
    let empty_map = HashMap::<u64, Option<u64>>::new();
    let translator = RowAddrTranslator::sync(
        lance_core::utils::row_addr_remap::RowAddrRemap::Direct(empty_map),
    );
    let mut posting_remap = PostingRemap::new(translator.as_ref());
    remap_index_map(sources[0].as_ref(), &mut posting_remap, &mut remap_writer)
        .await
        .unwrap();
    remap_writer.finish().await.unwrap();
    assert_eq!(remap_pool.reserved(), 0);
    assert!(
        remap_peak.peak_reserved() >= null0_bytes * 2,
        "deferred NULL remap must account simultaneous source+destination (peak={} < {})",
        remap_peak.peak_reserved(),
        null0_bytes * 2
    );
    let remapped = BitmapIndex::load(remap_store, None, &LanceCache::no_cache(), true)
        .await
        .unwrap();
    assert_eq!(
        remapped.load_null_map(None).await.unwrap().len(),
        Some(num_nulls as u64)
    );

    // 2. Filtered NULL merge with caching disabled must account accumulator +
    // decoded deferred source + filtered clone simultaneously
    // (`>= null0_bytes / 3 + 2 * null1_bytes` when merging seg 1 into seg 0).
    let half = (num_nulls / 2) as u32;
    let seg_len = num_nulls as u32;
    let filter_seg0 = crate::scalar::OldIndexDataFilter::Fragments {
        to_keep: (0..half).collect(),
        to_remove: (half..seg_len).collect(),
    };
    let filter_seg1 = crate::scalar::OldIndexDataFilter::Fragments {
        to_keep: (seg_len..seg_len + half).collect(),
        to_remove: (seg_len + half..seg_len * 2).collect(),
    };
    let (_tmp_merge, merge_store) = test_util::index_store();
    let (merge_peak, merge_pool) = make_bitmap_test_pool((null0_bytes + null1_bytes) * 8);
    let mut merge_writer = new_bounded_bitmap_batch_writer_with_pool(
        merge_store.as_ref(),
        BITMAP_LOOKUP_NAME,
        &DataType::Int32,
        None,
        merge_pool.clone(),
        Arc::new(ScalarMemoryStats::default()),
    )
    .await
    .unwrap();
    let old_segments = vec![
        OldSegment {
            index: sources[0].as_ref(),
            filter: Some(&filter_seg0),
        },
        OldSegment {
            index: sources[1].as_ref(),
            filter: Some(&filter_seg1),
        },
    ];
    merge_index_maps(old_segments, &mut merge_writer, None)
        .await
        .unwrap();
    merge_writer.finish().await.unwrap();
    assert_eq!(merge_pool.reserved(), 0);
    // After seg 0 (filtered to half of its fragments), acc ~= null0_bytes / 2;
    // when seg 1 loads and clones, peak must cover acc + 2 * null1_bytes.
    let expected_min_peak = (null0_bytes / 3) + null1_bytes * 2;
    assert!(
        merge_peak.peak_reserved() >= expected_min_peak,
        "filtered deferred NULL merge must account acc + source + clone (peak={} < {})",
        merge_peak.peak_reserved(),
        expected_min_peak
    );
    let merged = BitmapIndex::load(merge_store, None, &LanceCache::no_cache(), true)
        .await
        .unwrap();
    assert_eq!(
        merged.load_null_map(None).await.unwrap().len(),
        Some(num_nulls as u64)
    );
}

#[tokio::test]
async fn test_bitmap_sparse_131072_fragments_prepare_accounting_and_oversize_tracking() {
    // Regression test for sparse single-key postings across 131,072 distinct
    // fragments (`i << 32` per fragment):
    // 1. Under a 24 MiB pool, the flat spilled `BTreeMap<u64, PostingContainer>`
    //    representation plus exact post-`prepare()` accounting keeps peak
    //    accounted memory within 24 MiB with `oversize_grants == 0`.
    // 2. Under a tighter 12 MiB pool (where the first 65,536 spilled rows fit,
    //    then `prepare()` spills the final 65,536 rows), `emit_builder_with_evict`
    //    MUST account the `prepare()` growth before serialization so the pool
    //    exceeds 12 MiB visibly and records an oversize grant (`oversize_grants > 0`).
    let num_frags = 131_072u64;
    let make_sparse_stream = || -> SendableRecordBatchStream {
        let schema = Arc::new(Schema::new(vec![
            Field::new(VALUE_COLUMN_NAME, DataType::Utf8, true),
            Field::new(ROW_ADDR, DataType::UInt64, false),
        ]));
        let chunk_size = 16_384u64;
        let mut batches = Vec::new();
        let mut start = 0u64;
        while start < num_frags {
            let end = (start + chunk_size).min(num_frags);
            let len = (end - start) as usize;
            let vals = vec![Some("sparse_key"); len];
            let ids: Vec<u64> = (start..end).map(|frag| frag << 32).collect();
            batches.push(Ok(RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(StringArray::from(vals)),
                    Arc::new(UInt64Array::from(ids)),
                ],
            )
            .unwrap()));
            start = end;
        }
        Box::pin(RecordBatchStreamAdapter::new(schema, stream::iter(batches)))
    };

    // 1. 24 MiB pool: fits cleanly without hidden untracked memory or oversize.
    let pool_24m_limit = 24 * 1024 * 1024;
    let (peak_24m, pool_24m) = make_bitmap_test_pool(pool_24m_limit);
    let stats_24m = Arc::new(ScalarMemoryStats::default());
    let (_tmp_24m, store_24m) = test_util::index_store();
    BitmapIndexPlugin::streaming_build_and_write_with_pool(
        make_sparse_stream(),
        Vec::new(),
        store_24m.as_ref(),
        BITMAP_LOOKUP_NAME,
        pool_24m.clone(),
        stats_24m.clone(),
    )
    .await
    .unwrap();
    assert_eq!(pool_24m.reserved(), 0);
    assert_eq!(
        stats_24m.oversize_grants(),
        0,
        "flat spilled layout must fit 131,072 sparse fragments inside 24 MiB without oversize"
    );
    assert!(
        peak_24m.peak_reserved() > 14 * 1024 * 1024,
        "peak {} must faithfully account post-prepare BTreeMap nodes + serialized posting",
        peak_24m.peak_reserved()
    );
    assert!(
        peak_24m.peak_reserved() <= pool_24m_limit,
        "peak {} exceeded 24 MiB",
        peak_24m.peak_reserved()
    );
    let loaded_24m = BitmapIndex::load(store_24m, None, &LanceCache::no_cache(), true)
        .await
        .unwrap();
    let bm_24m = loaded_24m
        .load_bitmap(
            &OrderableScalarValue(ScalarValue::Utf8(Some("sparse_key".to_string()))),
            None,
        )
        .await
        .unwrap();
    assert_eq!(bm_24m.len(), Some(num_frags));
    assert!(bm_24m.contains(0));
    assert!(bm_24m.contains((num_frags - 1) << 32));

    // 2. Tighter 12 MiB pool: first 65,536 spilled rows (~7.5 MiB) fit before
    // `prepare()`, then `prepare()` spills the final 65,536 rows (+serialized
    // posting > 12 MiB), which MUST be charged before serialization and record
    // an oversize grant.
    let pool_12m_limit = 12 * 1024 * 1024;
    let (peak_12m, pool_12m) = make_bitmap_test_pool(pool_12m_limit);
    let stats_12m = Arc::new(ScalarMemoryStats::default());
    let (_tmp_12m, store_12m) = test_util::index_store();
    BitmapIndexPlugin::streaming_build_and_write_with_pool(
        make_sparse_stream(),
        Vec::new(),
        store_12m.as_ref(),
        BITMAP_LOOKUP_NAME,
        pool_12m.clone(),
        stats_12m.clone(),
    )
    .await
    .unwrap();
    assert_eq!(pool_12m.reserved(), 0);
    assert!(
        stats_12m.oversize_grants() > 0,
        "post-prepare sparse posting exceeding 12 MiB pool must record an oversize grant"
    );
    assert!(
        peak_12m.peak_reserved() > pool_12m_limit,
        "peak {} must reflect the true post-prepare + serialized footprint above 12 MiB",
        peak_12m.peak_reserved()
    );
    let loaded_12m = BitmapIndex::load(store_12m, None, &LanceCache::no_cache(), true)
        .await
        .unwrap();
    let bm_12m = loaded_12m
        .load_bitmap(
            &OrderableScalarValue(ScalarValue::Utf8(Some("sparse_key".to_string()))),
            None,
        )
        .await
        .unwrap();
    assert_eq!(bm_12m.len(), Some(num_frags));
}

#[tokio::test]
async fn test_bitmap_24mib_same_key_sparse_merge_accounts_decoded_roaring_containers() {
    // Regression test for decoded `RowAddrTreeMap` accounting during same-key
    // merge: 32,768 old fragments × 10 singleton Roaring containers + 131,072
    // disjoint new singleton fragments retain >24 MiB of live Roaring
    // `Vec<Container>` and singleton `Vec<u16>` allocations during union and
    // serialization. Under a 24 MiB pool, conservative decoded-posting
    // accounting must visibly exceed 24 MiB and record an oversize grant rather
    // than undercounting via `RoaringBitmap::serialized_size()`.
    let old_frags = 32_768u64;
    let containers_per_old_frag = 10u64;
    let new_frags = 131_072u64;

    let (_old_dir, old_store) = test_util::index_store();
    let mut old_builder = RowAddrTreeMapBuilder::new();
    for frag in 0..old_frags {
        for container in 0..containers_per_old_frag {
            old_builder.push((frag << 32) | (container << 16));
        }
    }
    let old_posting = old_builder.prepare().into_tree_map().unwrap();
    let mut old_writer =
        new_bitmap_batch_writer(old_store.as_ref(), BITMAP_LOOKUP_NAME, &DataType::Utf8)
            .await
            .unwrap();
    old_writer
        .emit(
            ScalarValue::Utf8(Some("merge_sparse_key".to_string())),
            &old_posting,
        )
        .await
        .unwrap();
    old_writer.finish().await.unwrap();
    let old_index = BitmapIndex::load(old_store, None, &LanceCache::no_cache(), true)
        .await
        .unwrap();

    let schema = Arc::new(Schema::new(vec![
        Field::new(VALUE_COLUMN_NAME, DataType::Utf8, true),
        Field::new(ROW_ADDR, DataType::UInt64, false),
    ]));
    let chunk_size = 16_384u64;
    let mut new_batches = Vec::new();
    let mut start = 0u64;
    while start < new_frags {
        let end = (start + chunk_size).min(new_frags);
        let len = (end - start) as usize;
        let vals = vec![Some("merge_sparse_key"); len];
        let ids: Vec<u64> = (start..end)
            .map(|offset| (100_000 + offset) << 32)
            .collect();
        new_batches.push(Ok(RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringArray::from(vals)),
                Arc::new(UInt64Array::from(ids)),
            ],
        )
        .unwrap()));
        start = end;
    }
    let new_data: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(
        schema,
        stream::iter(new_batches),
    ));

    let pool_limit = 24 * 1024 * 1024;
    let (peak, pool) = make_bitmap_test_pool(pool_limit);
    let (_dest_dir, dest) = test_util::index_store();
    let (_created, stats) = BitmapIndex::merge_segments_with_memory_pool_and_stats(
        &[old_index],
        new_data,
        dest.as_ref(),
        &[None],
        pool.clone(),
    )
    .await
    .unwrap();

    assert_eq!(pool.reserved(), 0);
    assert!(
        stats.oversize_grants() > 0,
        "decoded sparse merge exceeding 24 MiB must record an oversize grant"
    );
    assert!(
        peak.peak_reserved() > pool_limit,
        "peak {} must exceed 24 MiB to reflect live Roaring container + BTreeMap memory",
        peak.peak_reserved()
    );
    let merged = BitmapIndex::load(dest, None, &LanceCache::no_cache(), true)
        .await
        .unwrap();
    let bm = merged
        .load_bitmap(
            &OrderableScalarValue(ScalarValue::Utf8(Some("merge_sparse_key".to_string()))),
            None,
        )
        .await
        .unwrap();
    let mut expected = old_posting;
    for offset in 0..new_frags {
        expected.insert((100_000 + offset) << 32);
    }
    assert_eq!(
        bm.as_ref(),
        &expected,
        "merged sparse posting must match exact row-address membership"
    );
}

#[tokio::test]
async fn test_bitmap_24mib_dense_bitset_merge_no_false_oversize() {
    // Regression test ensuring `decoded_posting_memory_bytes` charges 8,192 B
    // per Roaring bitset container (NOT `n_bytes_bitset_containers`, which
    // `roaring 0.11` reports in bits = 65,536, an 8× overcharge).
    // Two same-key sources with 256 bitsets each (2 MiB + 2 MiB = 4 MiB total)
    // must merge cleanly inside a 24 MiB pool with zero oversize grants and
    // peak well under 12 MiB.
    let mut dense_bm = RoaringBitmap::new();
    for off in (0..65_536u32).step_by(2) {
        dense_bm.insert(off);
    }
    let mut expected = RowAddrTreeMap::new();
    let mut sources = Vec::new();
    let mut _dirs = Vec::new();
    for seg in 0..2u32 {
        let (dir, store) = test_util::index_store();
        let mut posting = RowAddrTreeMap::new();
        for f in 0..256u32 {
            let frag = seg * 256 + f;
            posting.insert_bitmap(frag, dense_bm.clone());
            expected.insert_bitmap(frag, dense_bm.clone());
        }
        let mut writer =
            new_bitmap_batch_writer(store.as_ref(), BITMAP_LOOKUP_NAME, &DataType::Utf8)
                .await
                .unwrap();
        writer
            .emit(ScalarValue::Utf8(Some("dense_key".to_string())), &posting)
            .await
            .unwrap();
        writer.finish().await.unwrap();
        sources.push(
            BitmapIndex::load(store, None, &LanceCache::no_cache(), true)
                .await
                .unwrap(),
        );
        _dirs.push(dir);
    }

    let pool_limit = 24 * 1024 * 1024;
    let (peak, pool) = make_bitmap_test_pool(pool_limit);
    let (_dest_dir, dest) = test_util::index_store();
    let (_created, stats) = BitmapIndex::merge_segments_with_memory_pool_and_stats(
        &sources,
        utf8_value_stream(std::iter::empty::<Option<&str>>(), std::iter::empty()),
        dest.as_ref(),
        &vec![None; sources.len()],
        pool.clone(),
    )
    .await
    .unwrap();

    assert_eq!(pool.reserved(), 0);
    assert_eq!(
        stats.oversize_grants(),
        0,
        "2×256 bitsets (4 MiB payload) must not trigger false oversize under 24 MiB pool"
    );
    assert!(
        peak.peak_reserved() < 12 * 1024 * 1024,
        "peak {} indicates bitset containers were overcharged",
        peak.peak_reserved()
    );
    let merged = BitmapIndex::load(dest, None, &LanceCache::no_cache(), true)
        .await
        .unwrap();
    let bm = merged
        .load_bitmap(
            &OrderableScalarValue(ScalarValue::Utf8(Some("dense_key".to_string()))),
            None,
        )
        .await
        .unwrap();
    assert_eq!(bm.as_ref(), &expected);
}

#[tokio::test]
async fn test_bitmap_24mib_filtered_sparse_merge_accounts_prefilter_and_compacts() {
    // Regression test for filtered sparse postings: 32,768 fragments × 32
    // singleton containers filtered in place via `OldIndexDataFilter::RowAddresses`
    // down to 1 container per fragment. The live unfiltered source (>24 MiB)
    // must be accounted before filtering (recording an oversize grant under a
    // 24 MiB pool), and `shrink_to_fit()` must release the dead `Vec<Container>`
    // capacity afterward before reconciliation.
    let num_frags = 32_768u64;
    let containers_per_frag = 32u64;

    let mut full_builder = RowAddrTreeMapBuilder::new();
    let mut deleted_builder = RowAddrTreeMapBuilder::new();
    let mut expected = RowAddrTreeMap::new();
    for frag in 0..num_frags {
        let kept_addr = frag << 32;
        full_builder.push(kept_addr);
        expected.insert(kept_addr);
        for c in 1..containers_per_frag {
            let del_addr = (frag << 32) | (c << 16);
            full_builder.push(del_addr);
            deleted_builder.push(del_addr);
        }
    }
    let full_posting = full_builder.prepare().into_tree_map().unwrap();
    let deleted_rows = deleted_builder.prepare().into_tree_map().unwrap();

    let (_src_dir, src_store) = test_util::index_store();
    let mut src_writer =
        new_bitmap_batch_writer(src_store.as_ref(), BITMAP_LOOKUP_NAME, &DataType::Utf8)
            .await
            .unwrap();
    src_writer
        .emit(
            ScalarValue::Utf8(Some("filtered_sparse_key".to_string())),
            &full_posting,
        )
        .await
        .unwrap();
    src_writer.finish().await.unwrap();
    let src_index = BitmapIndex::load(src_store, None, &LanceCache::no_cache(), true)
        .await
        .unwrap();

    let filter = crate::scalar::OldIndexDataFilter::RowAddresses {
        to_keep: (0..num_frags as u32).collect(),
        to_remove: RoaringBitmap::new(),
        deleted_rows,
    };

    let pool_limit = 24 * 1024 * 1024;
    let (peak, pool) = make_bitmap_test_pool(pool_limit);
    let (_dest_dir, dest) = test_util::index_store();
    let (_created, stats) = BitmapIndex::merge_segments_with_memory_pool_and_stats(
        &[src_index],
        utf8_value_stream(std::iter::empty::<Option<&str>>(), std::iter::empty()),
        dest.as_ref(),
        &[Some(filter)],
        pool.clone(),
    )
    .await
    .unwrap();

    assert_eq!(pool.reserved(), 0);
    assert!(
        stats.oversize_grants() > 0,
        "unfiltered sparse source exceeding 24 MiB must record an oversize grant before compaction"
    );
    assert!(
        peak.peak_reserved() > pool_limit,
        "peak {} must reflect the live unfiltered posting exceeding 24 MiB",
        peak.peak_reserved()
    );
    let merged = BitmapIndex::load(dest, None, &LanceCache::no_cache(), true)
        .await
        .unwrap();
    let bm = merged
        .load_bitmap(
            &OrderableScalarValue(ScalarValue::Utf8(Some("filtered_sparse_key".to_string()))),
            None,
        )
        .await
        .unwrap();
    assert_eq!(bm.as_ref(), &expected);
}

#[tokio::test]
async fn test_bitmap_24mib_filtered_dense_4x8mib_merge_no_false_oversize() {
    // Regression test ensuring filtered dense sources release freed fragment
    // and container charges immediately after compaction: 4 same-key sources
    // with 8 MiB of dense bitsets each (1,024 bitset fragments per source),
    // filtered via `OldIndexDataFilter::RowAddresses` down to 1 surviving
    // fragment (8 KiB) each, must merge inside a 24 MiB pool with zero oversize
    // grants and peak well under 16 MiB (not >32 MiB).
    let mut dense_bm = RoaringBitmap::new();
    for off in (0..65_536u32).step_by(2) {
        dense_bm.insert(off);
    }
    let frags_per_source = 1024u32;
    let mut sources = Vec::new();
    let mut filters = Vec::new();
    let mut expected = RowAddrTreeMap::new();
    let mut _dirs = Vec::new();

    for seg in 0..4u32 {
        let (dir, store) = test_util::index_store();
        let base_frag = seg * frags_per_source;
        let mut posting = RowAddrTreeMap::new();
        for f in 0..frags_per_source {
            posting.insert_bitmap(base_frag + f, dense_bm.clone());
        }
        // Keep only `base_frag` (deleting a single row to exercise in-place
        // `RowAddresses` subtraction as well as fragment filtering).
        let mut expected_bm = dense_bm.clone();
        expected_bm.remove(0);
        expected.insert_bitmap(base_frag, expected_bm);

        let mut deleted_rows = RowAddrTreeMap::new();
        deleted_rows.insert(u64::from(base_frag) << 32);
        let to_keep: RoaringBitmap = [base_frag].into_iter().collect();
        let to_remove: RoaringBitmap = (base_frag + 1..base_frag + frags_per_source).collect();
        filters.push(Some(crate::scalar::OldIndexDataFilter::RowAddresses {
            to_keep,
            to_remove,
            deleted_rows,
        }));

        let mut writer =
            new_bitmap_batch_writer(store.as_ref(), BITMAP_LOOKUP_NAME, &DataType::Utf8)
                .await
                .unwrap();
        writer
            .emit(
                ScalarValue::Utf8(Some("filtered_dense_key".to_string())),
                &posting,
            )
            .await
            .unwrap();
        writer.finish().await.unwrap();
        sources.push(
            BitmapIndex::load(store, None, &LanceCache::no_cache(), true)
                .await
                .unwrap(),
        );
        _dirs.push(dir);
    }

    let pool_limit = 24 * 1024 * 1024;
    let (peak, pool) = make_bitmap_test_pool(pool_limit);
    let (_dest_dir, dest) = test_util::index_store();
    let (_created, stats) = BitmapIndex::merge_segments_with_memory_pool_and_stats(
        &sources,
        utf8_value_stream(std::iter::empty::<Option<&str>>(), std::iter::empty()),
        dest.as_ref(),
        &filters,
        pool.clone(),
    )
    .await
    .unwrap();

    assert_eq!(pool.reserved(), 0);
    assert_eq!(
        stats.oversize_grants(),
        0,
        "4×8 MiB sources filtered to 4×8 KiB must not accumulate freed charges or oversize"
    );
    assert!(
        peak.peak_reserved() >= 16 * 1024 * 1024,
        "peak {} must reflect simultaneous 8 MiB serialized + 8 MiB decoded residency",
        peak.peak_reserved()
    );
    assert!(
        peak.peak_reserved() < 20 * 1024 * 1024,
        "peak {} indicates freed pre-filter allocations were retained across sources",
        peak.peak_reserved()
    );
    let merged = BitmapIndex::load(dest, None, &LanceCache::no_cache(), true)
        .await
        .unwrap();
    let bm = merged
        .load_bitmap(
            &OrderableScalarValue(ScalarValue::Utf8(Some("filtered_dense_key".to_string()))),
            None,
        )
        .await
        .unwrap();
    assert_eq!(bm.as_ref(), &expected);
}

#[test]
fn test_estimate_decoded_posting_bytes_conservative_and_tight() {
    // Verify the zero-allocation pre-decode estimator is >= actual decoded
    // memory across sparse, dense bitset, run-container, and full-fragment
    // postings, stays tight on dense postings, and never panics on corrupt input.
    let mut sparse = RowAddrTreeMap::new();
    for frag in 0..512u64 {
        sparse.insert(frag << 32);
        sparse.insert((frag << 32) | (1 << 16));
    }

    let mut dense_bm = RoaringBitmap::new();
    for off in (0..65_536u32).step_by(2) {
        dense_bm.insert(off);
    }
    let mut dense = RowAddrTreeMap::new();
    for frag in 0..1024u32 {
        dense.insert_bitmap(frag, dense_bm.clone());
    }

    let mut run_bm = RoaringBitmap::new();
    run_bm.insert_range(0..100_000);
    run_bm.optimize();
    let mut runs = RowAddrTreeMap::new();
    runs.insert_bitmap(0, run_bm);
    runs.insert_fragment(1);

    for (name, posting) in [("sparse", &sparse), ("dense", &dense), ("runs", &runs)] {
        let mut raw = Vec::new();
        posting.serialize_into(&mut raw).unwrap();
        let est = writer::estimate_decoded_posting_bytes(&raw);
        let actual = writer::decoded_posting_memory_bytes(posting);
        assert!(
            est >= actual,
            "{name}: pre-decode estimate {est} underestimated actual decoded bytes {actual}"
        );
        if name == "dense" {
            assert!(
                est < actual + 256 * 1024,
                "dense pre-decode estimate {est} drifted too far above actual {actual}"
            );
        }
        let roundtrip = RowAddrTreeMap::deserialize_from_slice(&raw).unwrap();
        assert_eq!(&roundtrip, posting);
    }

    // Corrupt / truncated inputs must never panic or report absurd sizes.
    assert_eq!(writer::estimate_decoded_posting_bytes(&[]), 0);
    assert_eq!(writer::estimate_decoded_posting_bytes(&[1, 2]), 2);
    let bogus_huge_count = [0xffu8; 16];
    let est = writer::estimate_decoded_posting_bytes(&bogus_huge_count);
    assert!(
        est <= 4096,
        "corrupt payload produced excessive estimate {est}"
    );
}

#[tokio::test]
async fn test_bitmap_24mib_pre_decode_admission_flushes_writer_sequential_and_window() {
    // Regression test proving BOTH `SequentialBitmapReader` and
    // `MergeBitmapReader::Window` reserve pre-decode headroom (triggering
    // reactive writer flush while the serialized batch is still resident)
    // STRICTLY BEFORE calling `deserialize_bitmap`:
    //   - 24 MiB pool
    //   - ~10 MiB buffered in `BitmapBatchWriter` (5 × 2 MiB keys `"a_00"`..`"a_04"`)
    //   - 8 MiB serialized posting `"b_big"` -> 10 + 8 = 18 MiB on batch load
    //     (no flush yet), then +8.5 MiB pre-decode = 26.5 MiB > 24 MiB -> MUST
    //     flush writer BEFORE deserializing!
    // We verify both:
    //   1. Happy path: `reactive_flushes > 0`, `oversize_grants == 0`,
    //      `peak_reserved <= 24 MiB`, exact merged parity.
    //   2. Corrupt-tail proof: flipping the final fragment's Roaring cookie
    //      causes `deserialize_bitmap` to return `Err`, yet `reactive_flushes > 0`
    //      still fires BEFORE deserialization fails and `pool.reserved() == 0`.
    let mut dense_bm = RoaringBitmap::new();
    for off in (0..65_536u32).step_by(2) {
        dense_bm.insert(off);
    }
    let mut prefix_posting = RowAddrTreeMap::new();
    for f in 0..256u32 {
        prefix_posting.insert_bitmap(f, dense_bm.clone());
    }
    let mut big_posting = RowAddrTreeMap::new();
    for f in 0..1024u32 {
        big_posting.insert_bitmap(10_000 + f, dense_bm.clone());
    }
    let mut corrupt_big_raw = Vec::new();
    big_posting.serialize_into(&mut corrupt_big_raw).unwrap();
    // Corrupt the very first fragment's Roaring cookie? No: corrupt the last
    // fragment's cookie so the first 1,023 fragments still contribute ~8.4 MiB
    // to the pre-decode estimate while `deserialize_bitmap` fails cleanly.
    let last_frag_cookie_offset = corrupt_big_raw.len() - (dense_bm.serialized_size());
    corrupt_big_raw[last_frag_cookie_offset..last_frag_cookie_offset + 4]
        .copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());

    let pool_limit = 24 * 1024 * 1024;

    for (mode, extra_tiny_sources) in [("sequential", 0usize), ("window_33_sources", 31usize)] {
        for corrupt_tail in [false, true] {
            let mut dirs = Vec::new();
            let mut sources = Vec::new();

            // Source 0: 5 × 2 MiB prefix keys (`"a_00"`..`"a_04"` -> ~10 MiB buffered in writer).
            let (d0, s0) = test_util::index_store();
            let mut w0 = new_bitmap_batch_writer(s0.as_ref(), BITMAP_LOOKUP_NAME, &DataType::Utf8)
                .await
                .unwrap();
            for k in 0..5u32 {
                w0.emit(
                    ScalarValue::Utf8(Some(format!("a_{k:02}"))),
                    &prefix_posting,
                )
                .await
                .unwrap();
            }
            w0.finish().await.unwrap();
            sources.push(
                BitmapIndex::load(s0, None, &LanceCache::no_cache(), true)
                    .await
                    .unwrap(),
            );
            dirs.push(d0);

            // Source 1: single 8 MiB dense posting (`"b_big"`), valid or corrupt-tail.
            let (d1, s1) = test_util::index_store();
            let mut w1 = new_bitmap_batch_writer(s1.as_ref(), BITMAP_LOOKUP_NAME, &DataType::Utf8)
                .await
                .unwrap();
            if corrupt_tail {
                w1.emit_serialized(
                    ScalarValue::Utf8(Some("b_big".to_string())),
                    corrupt_big_raw.len(),
                    |b| {
                        std::io::Write::write_all(b, &corrupt_big_raw)?;
                        Ok(())
                    },
                    None,
                )
                .await
                .unwrap();
            } else {
                w1.emit(ScalarValue::Utf8(Some("b_big".to_string())), &big_posting)
                    .await
                    .unwrap();
            }
            w1.finish().await.unwrap();
            sources.push(
                BitmapIndex::load(s1, None, &LanceCache::no_cache(), true)
                    .await
                    .unwrap(),
            );
            dirs.push(d1);

            // Optional extra tiny sources to exceed `MAX_OPEN_LOCAL_MERGE_SOURCES`
            // (32) and force `MergeBitmapReader::Window`.
            for extra in 0..extra_tiny_sources {
                let (de, se) = test_util::index_store();
                let mut we =
                    new_bitmap_batch_writer(se.as_ref(), BITMAP_LOOKUP_NAME, &DataType::Utf8)
                        .await
                        .unwrap();
                let mut tiny = RowAddrTreeMap::new();
                tiny.insert((20_000 + extra as u64) << 32);
                we.emit(ScalarValue::Utf8(Some(format!("z_{extra:02}"))), &tiny)
                    .await
                    .unwrap();
                we.finish().await.unwrap();
                sources.push(
                    BitmapIndex::load(se, None, &LanceCache::no_cache(), true)
                        .await
                        .unwrap(),
                );
                dirs.push(de);
            }

            let (peak, pool) = make_bitmap_test_pool(pool_limit);
            let (_dest_dir, dest) = test_util::index_store();

            if corrupt_tail {
                let stats = Arc::new(ScalarMemoryStats::default());
                let mut dest_writer = writer::new_bitmap_batch_writer_with_pool(
                    dest.as_ref(),
                    BITMAP_LOOKUP_NAME,
                    &DataType::Utf8,
                    pool.clone(),
                    stats.clone(),
                )
                .await
                .unwrap();
                let old_segments: Vec<OldSegment<'_>> = sources
                    .iter()
                    .map(|index| OldSegment {
                        index,
                        filter: None,
                    })
                    .collect();
                let result = merge_index_maps(old_segments, &mut dest_writer, None).await;
                drop(dest_writer);
                let err = result.expect_err(&format!(
                    "{mode}: corrupt-tail posting must fail deserialization"
                ));
                assert!(
                    err.to_string()
                        .contains("Failed to deserialize bitmap bytes"),
                    "{mode}: expected bitmap deserialization error, got: {err}"
                );
                assert!(
                    stats.reactive_flushes() > 0,
                    "{mode}: reactive writer flush must fire BEFORE deserialize_bitmap fails"
                );
                assert_eq!(
                    stats.oversize_grants(),
                    0,
                    "{mode}: pre-decode flush must prevent oversize grants before decode fails"
                );
                assert_eq!(
                    pool.reserved(),
                    0,
                    "{mode}: failed decode must roll back all transient and reader reservations"
                );
                assert!(
                    peak.peak_reserved() <= pool_limit,
                    "{mode}: corrupt-tail peak {} exceeded 24 MiB",
                    peak.peak_reserved()
                );
                assert!(
                    peak.peak_reserved() >= 18 * 1024 * 1024,
                    "{mode}: corrupt-tail peak {} did not reach 18 MiB pre-decode overlap",
                    peak.peak_reserved()
                );
            } else {
                let (_created, stats) = BitmapIndex::merge_segments_with_memory_pool_and_stats(
                    &sources,
                    utf8_value_stream(std::iter::empty::<Option<&str>>(), std::iter::empty()),
                    dest.as_ref(),
                    &vec![None; sources.len()],
                    pool.clone(),
                )
                .await
                .unwrap();
                assert_eq!(pool.reserved(), 0, "{mode}: must release all reservations");
                assert!(
                    peak.peak_reserved() <= pool_limit,
                    "{mode}: peak {} exceeded 24 MiB",
                    peak.peak_reserved()
                );
                assert!(
                    stats.reactive_flushes() > 0,
                    "{mode}: pre-decode admission must reactively flush 10 MiB writer before decoding 8 MiB posting"
                );
                assert_eq!(
                    stats.oversize_grants(),
                    0,
                    "{mode}: pre-decode flush must prevent oversize grants under 24 MiB pool"
                );
                let merged = BitmapIndex::load(dest, None, &LanceCache::no_cache(), true)
                    .await
                    .unwrap();
                let bm = merged
                    .load_bitmap(
                        &OrderableScalarValue(ScalarValue::Utf8(Some("b_big".to_string()))),
                        None,
                    )
                    .await
                    .unwrap();
                assert_eq!(bm.as_ref(), &big_posting);
            }
            drop(dirs);
        }
    }

    // Also verify pre-decode admission on deferred `Lazy` NULL postings (both
    // `OldSegments::take_null_bitmap` and `remap_index_map`) and on the
    // unsorted `remap_index_map` fallback (`rows_follow_key_order() == false`).
    let (_null_dir, null_store) = test_util::index_store();
    let mut wn = new_bitmap_batch_writer(null_store.as_ref(), BITMAP_LOOKUP_NAME, &DataType::Utf8)
        .await
        .unwrap();
    wn.emit_serialized(
        ScalarValue::Utf8(None),
        corrupt_big_raw.len(),
        |b| {
            std::io::Write::write_all(b, &corrupt_big_raw)?;
            Ok(())
        },
        None,
    )
    .await
    .unwrap();
    wn.finish().await.unwrap();
    let null_idx = BitmapIndex::load(null_store, None, &LanceCache::no_cache(), true)
        .await
        .unwrap();
    assert!(
        matches!(null_idx.null_state, NullBitmapState::Lazy { .. }),
        "expected >256 KiB corrupt-tail NULL posting to defer as NullBitmapState::Lazy"
    );

    for path in ["deferred_null_merge", "deferred_null_remap"] {
        let (peak, pool) = make_bitmap_test_pool(pool_limit);
        let (_dest_dir, dest) = test_util::index_store();
        let stats = Arc::new(ScalarMemoryStats::default());
        let mut dest_writer = writer::new_bitmap_batch_writer_with_pool(
            dest.as_ref(),
            BITMAP_LOOKUP_NAME,
            &DataType::Utf8,
            pool.clone(),
            stats.clone(),
        )
        .await
        .unwrap();
        for k in 0..5u32 {
            dest_writer
                .emit(
                    ScalarValue::Utf8(Some(format!("a_{k:02}"))),
                    &prefix_posting,
                )
                .await
                .unwrap();
        }
        assert_eq!(
            stats.reactive_flushes(),
            0,
            "{path}: 10 MiB prefix must stay buffered before deferred NULL admission"
        );
        let result = if path == "deferred_null_merge" {
            let old_segments = vec![OldSegment {
                index: null_idx.as_ref(),
                filter: None,
            }];
            merge_index_maps(old_segments, &mut dest_writer, None).await
        } else {
            let empty_map = HashMap::<u64, Option<u64>>::new();
            let translator = RowAddrTranslator::sync(
                lance_core::utils::row_addr_remap::RowAddrRemap::Direct(empty_map),
            );
            let mut posting_remap = PostingRemap::new(translator.as_ref());
            remap_index_map(null_idx.as_ref(), &mut posting_remap, &mut dest_writer).await
        };
        drop(dest_writer);
        let err = result.expect_err(&format!(
            "{path}: corrupt-tail deferred NULL must fail deserialization"
        ));
        assert!(
            err.to_string()
                .contains("Failed to deserialize bitmap bytes"),
            "{path}: expected bitmap deserialization error, got: {err}"
        );
        assert!(
            stats.reactive_flushes() > 0,
            "{path}: pre-decode admission must flush 10 MiB writer BEFORE deserialize_bitmap fails"
        );
        assert_eq!(stats.oversize_grants(), 0);
        assert_eq!(pool.reserved(), 0);
        assert!(peak.peak_reserved() <= pool_limit);
        assert!(peak.peak_reserved() >= 18 * 1024 * 1024);
    }

    // Unsorted remap fallback (`rows_follow_key_order() == false`): row 0 holds
    // `"z_first"`, rows 1..6 hold `"a_00"`..`"a_04"` (10 MiB buffered in writer),
    // and row 6 holds corrupt-tail `"b_big"` (8 MiB).
    let (_unsorted_dir, unsorted_store) = test_util::index_store();
    let mut wu =
        new_bitmap_batch_writer(unsorted_store.as_ref(), BITMAP_LOOKUP_NAME, &DataType::Utf8)
            .await
            .unwrap();
    let mut tiny = RowAddrTreeMap::new();
    tiny.insert(99_999u64 << 32);
    wu.emit(ScalarValue::Utf8(Some("z_first".to_string())), &tiny)
        .await
        .unwrap();
    for k in 0..5u32 {
        wu.emit(
            ScalarValue::Utf8(Some(format!("a_{k:02}"))),
            &prefix_posting,
        )
        .await
        .unwrap();
    }
    wu.emit_serialized(
        ScalarValue::Utf8(Some("b_big".to_string())),
        corrupt_big_raw.len(),
        |b| {
            std::io::Write::write_all(b, &corrupt_big_raw)?;
            Ok(())
        },
        None,
    )
    .await
    .unwrap();
    wu.finish().await.unwrap();
    let unsorted_idx = BitmapIndex::load(unsorted_store, None, &LanceCache::no_cache(), true)
        .await
        .unwrap();
    assert!(
        !unsorted_idx.rows_follow_key_order(),
        "expected unsorted remap fixture to take read_admitted_bitmap_row fallback"
    );
    let (peak, pool) = make_bitmap_test_pool(pool_limit);
    let (_dest_dir, dest) = test_util::index_store();
    let stats = Arc::new(ScalarMemoryStats::default());
    let mut dest_writer = writer::new_bitmap_batch_writer_with_pool(
        dest.as_ref(),
        BITMAP_LOOKUP_NAME,
        &DataType::Utf8,
        pool.clone(),
        stats.clone(),
    )
    .await
    .unwrap();
    let empty_map = HashMap::<u64, Option<u64>>::new();
    let translator = RowAddrTranslator::sync(
        lance_core::utils::row_addr_remap::RowAddrRemap::Direct(empty_map),
    );
    let mut posting_remap = PostingRemap::new(translator.as_ref());
    let err = remap_index_map(unsorted_idx.as_ref(), &mut posting_remap, &mut dest_writer)
        .await
        .expect_err("unsorted_remap: corrupt-tail posting must fail deserialization");
    drop(dest_writer);
    assert!(
        err.to_string()
            .contains("Failed to deserialize bitmap bytes"),
        "unsorted_remap: expected bitmap deserialization error, got: {err}"
    );
    assert!(
        stats.reactive_flushes() > 0,
        "unsorted_remap: pre-decode admission must flush 10 MiB writer BEFORE deserialize_bitmap fails"
    );
    assert_eq!(stats.oversize_grants(), 0);
    assert_eq!(pool.reserved(), 0);
    assert!(peak.peak_reserved() <= pool_limit);
    assert!(peak.peak_reserved() >= 18 * 1024 * 1024);
}
