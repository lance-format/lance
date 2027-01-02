// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use arrow_array::{
    FixedSizeListArray, Float32Array, RecordBatch, RecordBatchIterator, UInt64Array,
};
use arrow_schema::{DataType, Field, Schema as ArrowSchema};
use futures::TryStreamExt;
use lance_arrow::FixedSizeListArrayExt;
use lance_core::ROW_ID;
use lance_core::cache::LanceCache;
use lance_core::utils::tempfile::TempStrDir;
use lance_encoding::decoder::FilterExpression;
use lance_file::reader::{FileReader, FileReaderOptions};
use lance_index::IndexType;
use lance_index::metrics::NoOpMetricsCollector;
use lance_index::vector::flat::index::FlatIndex;
use lance_index::vector::ivf::IvfBuildParams;
use lance_io::ReadBatchParams;
use lance_io::scheduler::{ScanScheduler, SchedulerConfig};
use lance_io::storage::Path;
use lance_io::stream::RecordBatchStreamAdapter;
use lance_io::utils::CachedFileSize;
use lance_linalg::distance::DistanceType;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use super::*;
use crate::Dataset;
use crate::index::vector::VectorIndexParams;
use crate::index::{DatasetIndexExt, DatasetIndexInternalExt};

#[tokio::test]
async fn test_write_pq_zero_spill_stripes_exact_parity_with_spill_transposer() {
    use arrow::compute::concat_batches;
    use lance_index::vector::shared::partition_writer::SpillPqPartitionTransposer;
    use lance_io::spill::{LocalSpillStore, SpillStore};

    let dir = TempStrDir::default();
    let store = Arc::new(Storage::local());
    let code_width = 6usize;
    let (pq, storage_schema, input_schema) = make_pq_stream_test_fixture(code_width, true);

    let make_batch = |rows: &[Option<u64>], seed: u8, loss: &str| {
        let ids = UInt64Array::from(rows.to_vec());
        let pids = UInt32Array::from(vec![0u32; rows.len()]);
        let mut codes = Vec::with_capacity(rows.len() * code_width);
        for (r, _) in rows.iter().enumerate() {
            for s in 0..code_width {
                codes.push(seed.wrapping_mul(31).wrapping_add((r * 13 + s * 5) as u8));
            }
        }
        let fsl =
            FixedSizeListArray::try_new_from_values(UInt8Array::from(codes), code_width as i32)
                .unwrap();
        let mut meta = std::collections::HashMap::new();
        meta.insert(LOSS_METADATA_KEY.to_string(), loss.to_string());
        RecordBatch::try_new(
            Arc::new(ArrowSchema::new_with_metadata(
                input_schema.fields().clone(),
                meta,
            )),
            vec![Arc::new(ids), Arc::new(pids), Arc::new(fsl)],
        )
        .unwrap()
    };

    let all_ids: Vec<Option<u64>> = (0..37)
        .map(|i| {
            if i % 5 == 2 {
                None
            } else {
                Some(500 + i as u64)
            }
        })
        .collect();
    let batches = Arc::new(vec![
        make_batch(&all_ids[..5], 1, "1.25"),
        make_batch(&all_ids[5..16], 2, "2.50"),
        make_batch(&all_ids[16..23], 3, "3.75"),
        make_batch(&all_ids[23..], 4, "4.50"),
    ]);

    // Reference via SpillPqPartitionTransposer.
    let ref_path = Path::from(dir.as_ref()).join("pq_zero_spill_ref.lance");
    let mut ref_writer = file_versions::create_writer(
        ConcreteFileVersion::V2_1,
        store.create(&ref_path).await.unwrap(),
        Schema::try_from(storage_schema.as_ref()).unwrap(),
        FileWriterOptions::default(),
    )
    .unwrap();
    let mut ref_t = SpillPqPartitionTransposer::try_new(64, 9)
        .unwrap()
        .with_colocate_partition_pages(true);
    for b in batches.iter() {
        ref_t
            .push_batch(&b.drop_column(PART_ID_COLUMN).unwrap())
            .await
            .unwrap();
    }
    assert_eq!(ref_t.finish(&mut ref_writer).await.unwrap(), 37);
    ref_writer.finish().await.unwrap();

    // Zero-spill multi-pass stripe path (tiny stripe budget forces multiple passes).
    let spill_local = Arc::new(LocalSpillStore::new().unwrap());
    let spill_metrics = spill_local.metrics().clone();
    let spill_store: Arc<dyn SpillStore> = spill_local;
    let op_scope = OperationSpillScope::new(&spill_store, 64 * 1024).unwrap();
    let stripe_path = Path::from(dir.as_ref()).join("pq_zero_spill_stripe.lance");
    let mut stripe_writer = file_versions::create_writer(
        ConcreteFileVersion::V2_1,
        store.create(&stripe_path).await.unwrap(),
        Schema::try_from(storage_schema.as_ref()).unwrap(),
        FileWriterOptions::default(),
    )
    .unwrap();
    let config = FreshFlatStreamConfig {
        store: (*store).clone(),
        storage_path: stripe_path.clone(),
        format_version: ConcreteFileVersion::V2_1,
        transpose_codes: true,
        column: "vec".to_string(),
        quantizer: pq,
        identity_field: Field::new(ROW_ID, DataType::UInt64, true),
        storage_schema: storage_schema.clone(),
        frag_reuse_index: None,
        memory_budget_bytes: 1024,
        spill_scope: Some(op_scope.clone()),
        spill_store: None,
    };
    let batches_clone = batches.clone();
    let factory: PartitionBatchStreamFactory = Arc::new(move || {
        let bs = batches_clone.as_ref().clone();
        Box::pin(async move { Ok(stream::iter(bs.into_iter().map(Ok)).boxed()) })
    });
    let peak_multi = std::sync::atomic::AtomicUsize::new(0);
    let (written, loss) = write_pq_zero_spill_stripes_inner(
        factory.clone(),
        &mut stripe_writer,
        true,
        &config,
        None,
        45, // forces >10 output windows across 37 rows * 15 B/row
        9,
        None,
        Some(&peak_multi),
    )
    .await
    .unwrap();
    stripe_writer.finish().await.unwrap();
    assert_eq!(written, 37);
    assert!((loss - 12.0).abs() < 1e-6);
    assert_eq!(op_scope.metrics().unwrap().snapshot().accepted_bytes, 0);
    assert_eq!(spill_metrics.snapshot().accepted_bytes, 0);
    // Exact peak window allocation (`3*6 + 3*8 + ceil(3/8) = 43 B <= 45 B`) with zero per-slice copies.
    let observed_multi = peak_multi.load(std::sync::atomic::Ordering::Relaxed);
    assert!(
        observed_multi > 0 && observed_multi <= 45,
        "multi-pass stripe peak {observed_multi} exceeded 45-byte budget"
    );

    // Also verify single-pass in-RAM fast path stays within budget and matches reference bit-for-bit.
    let in_ram_budget = 1024usize;
    let in_ram_path = Path::from(dir.as_ref()).join("pq_zero_spill_in_ram.lance");
    let mut in_ram_writer = file_versions::create_writer(
        ConcreteFileVersion::V2_1,
        store.create(&in_ram_path).await.unwrap(),
        Schema::try_from(storage_schema.as_ref()).unwrap(),
        FileWriterOptions::default(),
    )
    .unwrap();
    let peak_single = std::sync::atomic::AtomicUsize::new(0);
    let (written_single, loss_single) = write_pq_zero_spill_stripes_inner(
        factory,
        &mut in_ram_writer,
        true,
        &config,
        None,
        in_ram_budget,
        9,
        None,
        Some(&peak_single),
    )
    .await
    .unwrap();
    in_ram_writer.finish().await.unwrap();
    assert_eq!(written_single, 37);
    assert!((loss_single - 12.0).abs() < 1e-6);
    let observed_single = peak_single.load(std::sync::atomic::Ordering::Relaxed);
    assert!(
        observed_single > 0 && observed_single <= in_ram_budget,
        "single-pass in-RAM peak {observed_single} exceeded {in_ram_budget}-byte budget"
    );

    // Verify `pq_window_to_arrays` and `.slice(...)` share the exact backing Vec allocations zero-copy.
    let ids_vec = vec![10u64, 20, 30, 40];
    let codes_vec = vec![1u8; 4 * code_width];
    let valids_vec = vec![0b0000_1101u8];
    let ids_ptr = ids_vec.as_ptr();
    let codes_ptr = codes_vec.as_ptr();
    let valids_ptr = valids_vec.as_ptr();
    let (all_ids, all_codes) =
        pq_window_to_arrays(ids_vec, Some(valids_vec), codes_vec, code_width).unwrap();
    let sliced_ids = all_ids.slice(1, 2);
    let sliced_codes = all_codes.slice(1, 2);
    assert_eq!(
        all_ids.as_primitive::<UInt64Type>().values().as_ptr(),
        ids_ptr
    );
    assert_eq!(
        sliced_ids.as_primitive::<UInt64Type>().values().as_ptr(),
        ids_ptr.wrapping_add(1)
    );
    assert_eq!(sliced_ids.nulls().unwrap().buffer().as_ptr(), valids_ptr);
    assert_eq!(
        all_codes
            .as_fixed_size_list()
            .values()
            .as_primitive::<UInt8Type>()
            .values()
            .as_ptr(),
        codes_ptr
    );
    assert_eq!(
        sliced_codes
            .as_fixed_size_list()
            .values()
            .as_primitive::<UInt8Type>()
            .values()
            .as_ptr(),
        codes_ptr.wrapping_add(code_width)
    );

    let read_all = |path: Path| {
        let store = store.clone();
        async move {
            let sched = ScanScheduler::new(store.clone(), SchedulerConfig::max_bandwidth(&store));
            let reader = FileReader::try_open(
                sched
                    .open_file(&path, &CachedFileSize::unknown())
                    .await
                    .unwrap(),
                None,
                Arc::default(),
                &LanceCache::no_cache(),
                FileReaderOptions::default(),
            )
            .await
            .unwrap();
            let fs: Arc<ArrowSchema> = Arc::new(reader.schema().as_ref().into());
            let bs: Vec<RecordBatch> = reader
                .read_stream(
                    ReadBatchParams::RangeFull,
                    1024,
                    1,
                    FilterExpression::no_filter(),
                )
                .await
                .unwrap()
                .try_collect()
                .await
                .unwrap();
            concat_batches(&fs, bs.iter()).unwrap()
        }
    };
    let ref_batch = read_all(ref_path).await;
    assert_eq!(read_all(stripe_path).await, ref_batch);
    assert_eq!(read_all(in_ram_path).await, ref_batch);
}

#[tokio::test]
async fn test_make_flat_stream_writer_overlapping_shuffler_and_pq_fallback_bounded() {
    use arrow::compute::concat_batches;
    use lance_index::vector::v3::shuffler::create_owned_ivf_shuffler;
    use lance_io::spill::{LocalSpillStore, SpillStore};

    let dir = TempStrDir::default();
    let store = Arc::new(Storage::local());
    let code_width = 16usize;
    let num_rows = 2000usize;
    let (pq, storage_schema, input_schema) = make_pq_stream_test_fixture(code_width, true);
    let ids = UInt64Array::from_iter_values(0..num_rows as u64);
    let pids = UInt32Array::from(vec![0u32; num_rows]);
    let codes: Vec<u8> = (0..num_rows * code_width)
        .map(|i| ((i * 7 + 13) % 251) as u8)
        .collect();
    let fsl = FixedSizeListArray::try_new_from_values(UInt8Array::from(codes), code_width as i32)
        .unwrap();
    let batch = RecordBatch::try_new(
        input_schema.clone(),
        vec![Arc::new(ids), Arc::new(pids), Arc::new(fsl)],
    )
    .unwrap();

    // Uncapped Session::default() parent + bounded OperationSpillScope.
    let parent_local = Arc::new(LocalSpillStore::new().unwrap());
    let parent_metrics = parent_local.metrics().clone();
    let parent_store: Arc<dyn SpillStore> = parent_local;
    // First measure real shuffle footprint on an uncapped scope so we can set
    // a tight cap that fits the live shuffle reader, leaving less headroom
    // than the PQ transposer needs (both proactive & runtime DiskCapExceeded!).
    let shuffler = create_owned_ivf_shuffler(1, ConcreteFileVersion::V2_1, None).unwrap();
    let probe_scope = OperationSpillScope::new(&parent_store, 16 * 1024 * 1024).unwrap();
    let probe_reader = shuffler
        .shuffle_with_spill_store(
            Box::new(RecordBatchStreamAdapter::new(
                input_schema.clone(),
                stream::iter([Ok(batch.clone())]),
            )),
            Some(probe_scope.store().as_ref()),
        )
        .await
        .unwrap();
    let shuffle_charged = probe_scope.charged_bytes();
    assert!(shuffle_charged > 0);
    drop(probe_reader);
    assert_eq!(probe_scope.charged_bytes(), 0);

    // Set cap = shuffle_charged + 8 KiB (enough for live shuffle reader,
    // NOT enough for 50 KiB PQ transposer scratch!).
    let cap = shuffle_charged + 8 * 1024;
    let op_scope = OperationSpillScope::new(&parent_store, cap).unwrap();
    let shuffler2 = create_owned_ivf_shuffler(1, ConcreteFileVersion::V2_1, None).unwrap();
    let live_reader: Arc<dyn ShuffleReader> = Arc::from(
        shuffler2
            .shuffle_with_spill_store(
                Box::new(RecordBatchStreamAdapter::new(
                    input_schema.clone(),
                    stream::iter([Ok(batch.clone())]),
                )),
                Some(op_scope.store().as_ref()),
            )
            .await
            .unwrap(),
    );
    assert_eq!(op_scope.charged_bytes(), shuffle_charged);
    assert_eq!(parent_metrics.snapshot().charged_bytes, shuffle_charged);

    // Test BOTH proactive fallback (`estimated_rows = Some(num_rows)`) AND
    // runtime DiskCapExceeded fallback (`estimated_rows = Some(250)`: exceeds
    // the 8 KiB in-RAM fast-path window `250 * 41 = 10_250 B`, while its
    // spill estimate `250 * 25 = 6_250 B` stays under the 8 KiB remaining
    // scope so `SpillPqPartitionTransposer` is attempted, hits
    // `DiskCapExceeded`, and falls back to zero-spill stripes cleanly!).
    let mut out_paths = Vec::new();
    for (label, est_rows) in [("proactive", Some(num_rows)), ("runtime", Some(250))] {
        let out_path = Path::from(dir.as_ref()).join(format!("pq_overlap_{label}.lance"));
        let writer = file_versions::create_writer(
            ConcreteFileVersion::V2_1,
            store.create(&out_path).await.unwrap(),
            Schema::try_from(storage_schema.as_ref()).unwrap(),
            FileWriterOptions::default(),
        )
        .unwrap();
        let config = FreshFlatStreamConfig {
            store: (*store).clone(),
            storage_path: out_path.clone(),
            format_version: ConcreteFileVersion::V2_1,
            transpose_codes: true,
            column: "vec".to_string(),
            quantizer: pq.clone(),
            identity_field: Field::new(ROW_ID, DataType::UInt64, true),
            storage_schema: storage_schema.clone(),
            frag_reuse_index: None,
            memory_budget_bytes: 16 * 1024,
            spill_scope: Some(op_scope.clone()),
            spill_store: None,
        };
        let reader_clone = live_reader.clone();
        let open_stream: PartitionBatchStreamFactory = Arc::new(move || {
            let reader = reader_clone.clone();
            Box::pin(async move {
                let s = reader
                    .read_partition(0)
                    .await?
                    .ok_or_else(|| Error::internal("missing partition 0"))?;
                Ok(s.boxed())
            })
        });
        let writer_fn = make_flat_stream_writer_from_factory(open_stream, est_rows, config, None);
        let (mut fw, written, _) = writer_fn(Some(writer), true, FileWriterOptions::default())
            .await
            .unwrap();
        fw.take().unwrap().finish().await.unwrap();
        assert_eq!(written, num_rows, "{label}: row count");
        assert!(
            op_scope.metrics().unwrap().snapshot().peak_charged_bytes <= cap,
            "{label}: peak_charged_bytes {} exceeded cap {cap}",
            op_scope.metrics().unwrap().snapshot().peak_charged_bytes
        );
        out_paths.push(out_path);
    }

    // Release live shuffle reader and verify complete quota & parent metric cleanup.
    drop(live_reader);
    assert_eq!(op_scope.charged_bytes(), 0);
    assert_eq!(parent_metrics.snapshot().charged_bytes, 0);

    // Both paths must be bit-for-bit identical.
    let read_all = |path: Path| {
        let store = store.clone();
        async move {
            let sched = ScanScheduler::new(store.clone(), SchedulerConfig::max_bandwidth(&store));
            let reader = FileReader::try_open(
                sched
                    .open_file(&path, &CachedFileSize::unknown())
                    .await
                    .unwrap(),
                None,
                Arc::default(),
                &LanceCache::no_cache(),
                FileReaderOptions::default(),
            )
            .await
            .unwrap();
            let fs: Arc<ArrowSchema> = Arc::new(reader.schema().as_ref().into());
            let bs: Vec<RecordBatch> = reader
                .read_stream(
                    ReadBatchParams::RangeFull,
                    1024,
                    1,
                    FilterExpression::no_filter(),
                )
                .await
                .unwrap()
                .try_collect()
                .await
                .unwrap();
            concat_batches(&fs, bs.iter()).unwrap()
        }
    };
    assert_eq!(
        read_all(out_paths[0].clone()).await,
        read_all(out_paths[1].clone()).await
    );
}

#[tokio::test]
async fn test_pq_transposer_tight_parent_cap_default_op_scope_runtime_fallback() {
    use arrow::compute::concat_batches;
    use lance_index::vector::shared::partition_writer::SpillPqPartitionTransposer;
    use lance_io::spill::{LocalSpillStore, SpillStore};
    use std::sync::atomic::{AtomicUsize, Ordering};

    let dir = TempStrDir::default();
    let store = Arc::new(Storage::local());
    let code_width = 64usize;
    let num_rows = 12_000usize;
    let (pq, storage_schema, input_schema) = make_pq_stream_test_fixture(code_width, true);
    let ids = UInt64Array::from_iter_values(1..=num_rows as u64);
    let pids = UInt32Array::from(vec![0u32; num_rows]);
    let codes: Vec<u8> = (0..num_rows * code_width)
        .map(|i| ((i * 13 + 7) % 251) as u8)
        .collect();
    let fsl = FixedSizeListArray::try_new_from_values(UInt8Array::from(codes), code_width as i32)
        .unwrap();
    let batch = RecordBatch::try_new(
        input_schema.clone(),
        vec![Arc::new(ids), Arc::new(pids), Arc::new(fsl)],
    )
    .unwrap();

    // Reference via SpillPqPartitionTransposer.
    let ref_path = Path::from(dir.as_ref()).join("pq_parent_cap_ref.lance");
    let mut ref_writer = file_versions::create_writer(
        ConcreteFileVersion::V2_1,
        store.create(&ref_path).await.unwrap(),
        Schema::try_from(storage_schema.as_ref()).unwrap(),
        FileWriterOptions::default(),
    )
    .unwrap();
    let mut ref_t = SpillPqPartitionTransposer::try_new(256 * 1024, 1024)
        .unwrap()
        .with_colocate_partition_pages(true);
    ref_t
        .push_batch(&batch.drop_column(PART_ID_COLUMN).unwrap())
        .await
        .unwrap();
    assert_eq!(ref_t.finish(&mut ref_writer).await.unwrap(), num_rows);
    ref_writer.finish().await.unwrap();

    // Production construction: tight parent `LocalSpillStore::with_cap(256 KiB)`
    // wrapped in `OperationSpillScope::default_for_session` (1 GiB child).
    // `in_ram_bytes` (`12_000 * 137 = 1.57 MiB`) > `zero_spill_stripe_budget`
    // (`1 MiB`), while `est_pq_bytes` (`12_000 * 73 = 855 KiB`) < 1 GiB child
    // cap, so `SpillPqPartitionTransposer` attempts spill, hits the 256 KiB
    // parent DiskQuota, tightens `op_scope.cap_bytes()` to 256 KiB, drops its
    // scratch, and completes via multi-pass zero-spill stripe fallback with
    // exact parity.
    let parent_cap = 256 * 1024u64;
    let parent_local = Arc::new(LocalSpillStore::with_cap(parent_cap).unwrap());
    let parent_metrics = parent_local.metrics().clone();
    let parent_store: Arc<dyn SpillStore> = parent_local;
    let op_scope = OperationSpillScope::default_for_session(&parent_store).unwrap();
    let opens = Arc::new(AtomicUsize::new(0));
    let opens_clone = opens.clone();
    let batch_clone = batch.clone();
    let open_stream: PartitionBatchStreamFactory = Arc::new(move || {
        opens_clone.fetch_add(1, Ordering::Relaxed);
        let b = batch_clone.clone();
        Box::pin(async move { Ok(stream::iter([Ok(b)]).boxed()) })
    });
    let out_path = Path::from(dir.as_ref()).join("pq_parent_cap_fallback.lance");
    let writer = file_versions::create_writer(
        ConcreteFileVersion::V2_1,
        store.create(&out_path).await.unwrap(),
        Schema::try_from(storage_schema.as_ref()).unwrap(),
        FileWriterOptions::default(),
    )
    .unwrap();
    let config = FreshFlatStreamConfig {
        store: (*store).clone(),
        storage_path: out_path.clone(),
        format_version: ConcreteFileVersion::V2_1,
        transpose_codes: true,
        column: "vec".to_string(),
        quantizer: pq,
        identity_field: Field::new(ROW_ID, DataType::UInt64, true),
        storage_schema: storage_schema.clone(),
        frag_reuse_index: None,
        // 2 MiB RAM budget -> zero_spill_stripe_budget = 1 MiB < 1.57 MiB
        // -> forces spill attempt + 2-pass multi-pass stripe fallback.
        memory_budget_bytes: 2 * 1024 * 1024,
        spill_scope: Some(op_scope.clone()),
        spill_store: None,
    };
    let writer_fn = make_flat_stream_writer_from_factory(open_stream, Some(num_rows), config, None);
    let (mut fw, written, _) = writer_fn(Some(writer), true, FileWriterOptions::default())
        .await
        .unwrap();
    fw.take().unwrap().finish().await.unwrap();
    assert_eq!(written, num_rows);
    assert!(
        opens.load(Ordering::Relaxed) >= 3,
        "expected spill attempt + multi-pass stripe replay, got {} opens",
        opens.load(Ordering::Relaxed)
    );
    assert_eq!(
        op_scope.cap_bytes(),
        parent_cap,
        "op_scope must learn tighter parent cap after DiskCapExceeded"
    );
    let snap = parent_metrics.snapshot();
    assert!(
        snap.quota_failures >= 1,
        "expected parent DiskCapExceeded quota failure"
    );
    assert!(
        snap.peak_charged_bytes <= parent_cap,
        "peak_charged_bytes {} exceeded parent_cap {parent_cap}",
        snap.peak_charged_bytes
    );
    assert_eq!(snap.charged_bytes, 0);

    let read_all = |path: Path| {
        let store = store.clone();
        async move {
            let sched = ScanScheduler::new(store.clone(), SchedulerConfig::max_bandwidth(&store));
            let reader = FileReader::try_open(
                sched
                    .open_file(&path, &CachedFileSize::unknown())
                    .await
                    .unwrap(),
                None,
                Arc::default(),
                &LanceCache::no_cache(),
                FileReaderOptions::default(),
            )
            .await
            .unwrap();
            let fs: Arc<ArrowSchema> = Arc::new(reader.schema().as_ref().into());
            let bs: Vec<RecordBatch> = reader
                .read_stream(
                    ReadBatchParams::RangeFull,
                    1024,
                    1,
                    FilterExpression::no_filter(),
                )
                .await
                .unwrap()
                .try_collect()
                .await
                .unwrap();
            concat_batches(&fs, bs.iter()).unwrap()
        }
    };
    assert_eq!(read_all(ref_path).await, read_all(out_path).await);
}

#[tokio::test]
async fn test_make_flat_stream_writer_pq_in_memory_fast_path_zero_spill_single_pass() {
    use arrow::compute::concat_batches;
    use lance_index::vector::shared::partition_writer::SpillPqPartitionTransposer;
    use lance_io::spill::{LocalSpillStore, SpillStore};
    use std::sync::atomic::{AtomicUsize, Ordering};

    let dir = TempStrDir::default();
    let store = Arc::new(Storage::local());
    let code_width = 16usize;
    let num_rows = 200usize;
    let (pq, storage_schema, input_schema) = make_pq_stream_test_fixture(code_width, true);
    let ids = UInt64Array::from_iter_values(100..100 + num_rows as u64);
    let pids = UInt32Array::from(vec![0u32; num_rows]);
    let codes: Vec<u8> = (0..num_rows * code_width)
        .map(|i| ((i * 11 + 3) % 251) as u8)
        .collect();
    let fsl = FixedSizeListArray::try_new_from_values(UInt8Array::from(codes), code_width as i32)
        .unwrap();
    let batch = RecordBatch::try_new(
        input_schema.clone(),
        vec![Arc::new(ids), Arc::new(pids), Arc::new(fsl)],
    )
    .unwrap();

    // Reference via SpillPqPartitionTransposer.
    let ref_path = Path::from(dir.as_ref()).join("pq_in_ram_ref.lance");
    let mut ref_writer = file_versions::create_writer(
        ConcreteFileVersion::V2_1,
        store.create(&ref_path).await.unwrap(),
        Schema::try_from(storage_schema.as_ref()).unwrap(),
        FileWriterOptions::default(),
    )
    .unwrap();
    let mut ref_t = SpillPqPartitionTransposer::try_new(4096, 64)
        .unwrap()
        .with_colocate_partition_pages(true);
    ref_t
        .push_batch(&batch.drop_column(PART_ID_COLUMN).unwrap())
        .await
        .unwrap();
    assert_eq!(ref_t.finish(&mut ref_writer).await.unwrap(), num_rows);
    ref_writer.finish().await.unwrap();

    // Generous spill scope AND memory budget (`200 * 41 = 8_200 B <= 64 KiB`):
    // must route to 1-pass in-memory zero-spill transpose (`0 B` spill, 1 open).
    let spill_local = Arc::new(LocalSpillStore::new().unwrap());
    let spill_metrics = spill_local.metrics().clone();
    let spill_store: Arc<dyn SpillStore> = spill_local;
    let op_scope = OperationSpillScope::new(&spill_store, 16 * 1024 * 1024).unwrap();
    let out_path = Path::from(dir.as_ref()).join("pq_in_ram_fast.lance");
    let writer = file_versions::create_writer(
        ConcreteFileVersion::V2_1,
        store.create(&out_path).await.unwrap(),
        Schema::try_from(storage_schema.as_ref()).unwrap(),
        FileWriterOptions::default(),
    )
    .unwrap();
    let config = FreshFlatStreamConfig {
        store: (*store).clone(),
        storage_path: out_path.clone(),
        format_version: ConcreteFileVersion::V2_1,
        transpose_codes: true,
        column: "vec".to_string(),
        quantizer: pq,
        identity_field: Field::new(ROW_ID, DataType::UInt64, true),
        storage_schema: storage_schema.clone(),
        frag_reuse_index: None,
        memory_budget_bytes: 128 * 1024,
        spill_scope: Some(op_scope.clone()),
        spill_store: None,
    };
    let open_count = Arc::new(AtomicUsize::new(0));
    let open_count_cb = Arc::clone(&open_count);
    let batch_cb = batch.clone();
    let open_stream: PartitionBatchStreamFactory = Arc::new(move || {
        open_count_cb.fetch_add(1, Ordering::SeqCst);
        let b = batch_cb.clone();
        Box::pin(async move { Ok(stream::iter([Ok(b)]).boxed()) })
    });
    let writer_fn = make_flat_stream_writer_from_factory(open_stream, Some(num_rows), config, None);
    let (mut fw, written, _) = writer_fn(Some(writer), true, FileWriterOptions::default())
        .await
        .unwrap();
    fw.take().unwrap().finish().await.unwrap();

    assert_eq!(written, num_rows);
    assert_eq!(open_count.load(Ordering::SeqCst), 1);
    assert_eq!(op_scope.metrics().unwrap().snapshot().accepted_bytes, 0);
    assert_eq!(spill_metrics.snapshot().accepted_bytes, 0);

    let read_all = |path: Path| {
        let store = store.clone();
        async move {
            let sched = ScanScheduler::new(store.clone(), SchedulerConfig::max_bandwidth(&store));
            let reader = FileReader::try_open(
                sched
                    .open_file(&path, &CachedFileSize::unknown())
                    .await
                    .unwrap(),
                None,
                Arc::default(),
                &LanceCache::no_cache(),
                FileReaderOptions::default(),
            )
            .await
            .unwrap();
            let fs: Arc<ArrowSchema> = Arc::new(reader.schema().as_ref().into());
            let bs: Vec<RecordBatch> = reader
                .read_stream(
                    ReadBatchParams::RangeFull,
                    1024,
                    1,
                    FilterExpression::no_filter(),
                )
                .await
                .unwrap()
                .try_collect()
                .await
                .unwrap();
            concat_batches(&fs, bs.iter()).unwrap()
        }
    };
    assert_eq!(read_all(out_path).await, read_all(ref_path).await);
}

#[tokio::test]
async fn test_existing_partition_logical_stream_transposed_pq_and_packed_rq_parity() {
    use arrow::compute::concat_batches;
    use lance_index::vector::bq::RQBuildParams;
    use lance_index::vector::bq::builder::RabitQuantizer;
    use lance_index::vector::pq::{PQBuildParams, ProductQuantizer};

    let dir = TempStrDir::default();
    let dim = 32usize;
    let num_rows = 300usize;
    let mut rng = StdRng::seed_from_u64(77);
    let values = Float32Array::from_iter_values((0..num_rows * dim).map(|_| rng.random::<f32>()));
    let vectors = FixedSizeListArray::try_new_from_values(values, dim as i32).unwrap();
    let schema = Arc::new(ArrowSchema::new(vec![Field::new(
        "vec",
        vectors.data_type().clone(),
        false,
    )]));
    let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(vectors)]).unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        dir.as_str(),
        None,
    )
    .await
    .unwrap();

    // 1. Transposed IVF_PQ
    let pq_params = VectorIndexParams::with_ivf_pq_params(
        DistanceType::L2,
        IvfBuildParams::new(2),
        PQBuildParams::new(4, 8),
    );
    dataset
        .create_index(
            &["vec"],
            IndexType::Vector,
            Some("pq_idx".into()),
            &pq_params,
            true,
        )
        .await
        .unwrap();
    let pq_meta = dataset.load_indices_by_name("pq_idx").await.unwrap()[0].clone();
    let pq_opened = dataset
        .open_vector_index("vec", &pq_meta.uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    let pq_source = ExistingIndex::unfiltered(pq_opened.clone(), true);

    for part_id in 0..2 {
        let (oracle_batches, _) =
            take_partition_batches(part_id, std::slice::from_ref(&pq_source), None)
                .await
                .unwrap();
        if oracle_batches.is_empty() {
            continue;
        }
        let oracle = concat_batches(&oracle_batches[0].schema(), &oracle_batches).unwrap();
        // Exclude every 7th row ID to exercise reassign_ids filtering.
        let oracle_ids = oracle[ROW_ID].as_primitive::<UInt64Type>();
        let mut exclude = RoaringTreemap::new();
        let mut expected_rows: Vec<(u64, Vec<u8>)> = Vec::new();
        let oracle_codes = oracle[PQ_CODE_COLUMN]
            .as_fixed_size_list()
            .values()
            .as_primitive::<UInt8Type>()
            .values();
        let width = oracle[PQ_CODE_COLUMN].as_fixed_size_list().value_length() as usize;
        for i in 0..oracle.num_rows() {
            let id = oracle_ids.value(i);
            if i % 7 == 0 {
                exclude.insert(id);
            } else {
                expected_rows.push((id, oracle_codes[i * width..(i + 1) * width].to_vec()));
            }
        }
        let exclude_arc = Arc::new(exclude);
        for subrange in [17usize, 37usize] {
            let streamed: Vec<RecordBatch> =
                existing_partition_logical_stream::<FlatIndex, ProductQuantizer>(
                    pq_source.clone(),
                    part_id,
                    exclude_arc.clone(),
                    Some(subrange),
                    None,
                )
                .await
                .unwrap()
                .try_collect()
                .await
                .unwrap();
            let mut got: Vec<(u64, Vec<u8>)> = Vec::new();
            for b in &streamed {
                let ids = b[ROW_ID].as_primitive::<UInt64Type>();
                let codes = b[PQ_CODE_COLUMN]
                    .as_fixed_size_list()
                    .values()
                    .as_primitive::<UInt8Type>()
                    .values();
                for i in 0..b.num_rows() {
                    got.push((ids.value(i), codes[i * width..(i + 1) * width].to_vec()));
                }
            }
            assert_eq!(got, expected_rows, "PQ part {part_id} subrange {subrange}");
        }

        // Also verify broker-admitted transposed PQ replay under tight pool
        // and fail-closed rejection when even 1 row cannot fit.
        {
            use datafusion::execution::memory_pool::MemoryPool;
            use lance_index::vector::v3::shuffler::memory::{MemoryPoolBroker, NoGrowMemoryPool};
            let tight_limit = 8 * 1024usize;
            let tight_pool = NoGrowMemoryPool::new(tight_limit);
            let tight_pool_dyn: Arc<dyn MemoryPool> = tight_pool.clone();
            let broker = MemoryPoolBroker::new(tight_pool_dyn, "test_existing_pq_replay");
            let streamed: Vec<RecordBatch> =
                existing_partition_logical_stream::<FlatIndex, ProductQuantizer>(
                    pq_source.clone(),
                    part_id,
                    exclude_arc.clone(),
                    None,
                    Some(broker),
                )
                .await
                .unwrap()
                .try_collect()
                .await
                .unwrap();
            let mut got: Vec<(u64, Vec<u8>)> = Vec::new();
            for b in &streamed {
                let ids = b[ROW_ID].as_primitive::<UInt64Type>();
                let codes = b[PQ_CODE_COLUMN]
                    .as_fixed_size_list()
                    .values()
                    .as_primitive::<UInt8Type>()
                    .values();
                for i in 0..b.num_rows() {
                    got.push((ids.value(i), codes[i * width..(i + 1) * width].to_vec()));
                }
            }
            assert_eq!(got, expected_rows, "PQ broker replay part {part_id}");
            assert!(tight_pool.peak_reserved() > 0);
            assert!(tight_pool.peak_reserved() <= tight_limit);
            assert_eq!(tight_pool.reserved(), 0);

            let tiny_pool = NoGrowMemoryPool::new(8);
            let tiny_pool_dyn: Arc<dyn MemoryPool> = tiny_pool.clone();
            let tiny_broker = MemoryPoolBroker::new(tiny_pool_dyn, "test_existing_pq_replay_tiny");
            let err = existing_partition_logical_stream::<FlatIndex, ProductQuantizer>(
                pq_source.clone(),
                part_id,
                exclude_arc.clone(),
                None,
                Some(tiny_broker),
            )
            .await
            .unwrap()
            .try_collect::<Vec<RecordBatch>>()
            .await
            .expect_err("tiny pool must reject transposed PQ existing-source replay");
            assert!(
                err.to_string().contains("Resources exhausted"),
                "unexpected error: {err}"
            );
            assert_eq!(tiny_pool.reserved(), 0);
        }
    }

    // 2. Packed IVF_RQ
    let rq_params = VectorIndexParams::with_ivf_rq_params(
        DistanceType::L2,
        IvfBuildParams::new(2),
        RQBuildParams::new(5),
    );
    dataset
        .create_index(
            &["vec"],
            IndexType::Vector,
            Some("rq_idx".into()),
            &rq_params,
            true,
        )
        .await
        .unwrap();
    let rq_meta = dataset.load_indices_by_name("rq_idx").await.unwrap()[0].clone();
    let rq_opened = dataset
        .open_vector_index("vec", &rq_meta.uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    let rq_source = ExistingIndex::unfiltered(rq_opened.clone(), true);

    for part_id in 0..2 {
        let (oracle_batches, _) =
            take_partition_batches(part_id, std::slice::from_ref(&rq_source), None)
                .await
                .unwrap();
        if oracle_batches.is_empty() {
            continue;
        }
        let oracle = concat_batches(&oracle_batches[0].schema(), &oracle_batches).unwrap();
        let oracle_ids = oracle[ROW_ID].as_primitive::<UInt64Type>();
        let mut exclude = RoaringTreemap::new();
        let mut keep_mask = Vec::with_capacity(oracle.num_rows());
        for i in 0..oracle.num_rows() {
            let id = oracle_ids.value(i);
            if i % 11 == 0 {
                exclude.insert(id);
                keep_mask.push(false);
            } else {
                keep_mask.push(true);
            }
        }
        let expected =
            arrow::compute::filter_record_batch(&oracle, &BooleanArray::from(keep_mask)).unwrap();
        let exclude_arc = Arc::new(exclude);
        for subrange in [17usize, 37usize] {
            let streamed: Vec<RecordBatch> =
                existing_partition_logical_stream::<FlatIndex, RabitQuantizer>(
                    rq_source.clone(),
                    part_id,
                    exclude_arc.clone(),
                    Some(subrange),
                    None,
                )
                .await
                .unwrap()
                .try_collect()
                .await
                .unwrap();
            let got = concat_batches(&expected.schema(), &streamed).unwrap();
            assert_eq!(got, expected, "RQ part {part_id} subrange {subrange}");
        }

        // Also verify broker-admitted packed RQ replay under tight pool.
        {
            use datafusion::execution::memory_pool::MemoryPool;
            use lance_index::vector::v3::shuffler::memory::{MemoryPoolBroker, NoGrowMemoryPool};
            // 8-column RQ(5) 32-row aligned block requires ~3.1 KiB per chunk
            // (~6.2 KiB unpacker workspace + read lease + output lease), so
            // 16 KiB is the tight feasible budget while 4 KiB fails closed.
            let tight_limit = 16 * 1024usize;
            let tight_pool = NoGrowMemoryPool::new(tight_limit);
            let tight_pool_dyn: Arc<dyn MemoryPool> = tight_pool.clone();
            let broker = MemoryPoolBroker::new(tight_pool_dyn, "test_existing_rq_replay");
            let streamed: Vec<RecordBatch> =
                existing_partition_logical_stream::<FlatIndex, RabitQuantizer>(
                    rq_source.clone(),
                    part_id,
                    exclude_arc.clone(),
                    None,
                    Some(broker),
                )
                .await
                .unwrap()
                .try_collect()
                .await
                .unwrap();
            let got = concat_batches(&expected.schema(), &streamed).unwrap();
            assert_eq!(got, expected, "RQ broker replay part {part_id}");
            assert!(tight_pool.peak_reserved() > 0);
            assert!(tight_pool.peak_reserved() <= tight_limit);
            assert_eq!(tight_pool.reserved(), 0);
        }
    }
}

#[tokio::test]
async fn test_fresh_pq_broker_contention_mid_batch_disk_cap_fallback_bounded() {
    use std::pin::Pin;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::task::{Context, Poll};

    use arrow_array::{FixedSizeListArray, UInt8Array, UInt32Array, UInt64Array};
    use arrow_schema::{DataType, Field, Schema as ArrowSchema};
    use datafusion::execution::memory_pool::{MemoryConsumer, MemoryPool};
    use lance_core::datatypes::Schema;
    use lance_core::utils::tempfile::TempStrDir;
    use lance_file::reader::FileReader;
    use lance_file::version::ConcreteFileVersion;
    use lance_file::writer::FileWriterOptions;
    use lance_index::vector::PART_ID_COLUMN;
    use lance_index::vector::v3::shuffler::memory::{
        BoundedReadBudget, MemoryPoolBroker, NoGrowMemoryPool,
    };
    use lance_index::vector::v3::shuffler::{ShuffleReader, Shuffler, TwoFileShuffler};
    use lance_io::scheduler::{ScanScheduler, SchedulerConfig};
    use lance_io::spill::{LocalSpillStore, SpillStore};
    use lance_io::storage::Storage;
    use lance_io::stream::{RecordBatchStream, RecordBatchStreamAdapter};

    use crate::index::vector::builder::file_versions;

    struct DropTrackedStream {
        inner: Box<dyn RecordBatchStream + Unpin + 'static>,
        active: Arc<AtomicUsize>,
    }

    impl Drop for DropTrackedStream {
        fn drop(&mut self) {
            self.active.fetch_sub(1, Ordering::SeqCst);
        }
    }

    impl futures::Stream for DropTrackedStream {
        type Item = Result<RecordBatch>;

        fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
            Pin::new(&mut self.inner).poll_next(cx)
        }
    }

    impl RecordBatchStream for DropTrackedStream {
        fn schema(&self) -> arrow_schema::SchemaRef {
            self.inner.schema()
        }
    }

    struct DropTrackedShuffleReader {
        inner: Arc<dyn ShuffleReader>,
        active_streams: Arc<AtomicUsize>,
        max_concurrent_streams: Arc<AtomicUsize>,
        open_count: Arc<AtomicUsize>,
        active_on_second_open: Arc<AtomicUsize>,
    }

    impl DropTrackedShuffleReader {
        fn wrap(
            &self,
            opt: Option<Box<dyn RecordBatchStream + Unpin + 'static>>,
        ) -> Option<Box<dyn RecordBatchStream + Unpin + 'static>> {
            opt.map(|inner| {
                let prev_active = self.active_streams.fetch_add(1, Ordering::SeqCst);
                let open_idx = self.open_count.fetch_add(1, Ordering::SeqCst);
                if open_idx == 1 {
                    self.active_on_second_open
                        .store(prev_active, Ordering::SeqCst);
                }
                let now = prev_active + 1;
                self.max_concurrent_streams.fetch_max(now, Ordering::SeqCst);
                Box::new(DropTrackedStream {
                    inner,
                    active: Arc::clone(&self.active_streams),
                }) as Box<dyn RecordBatchStream + Unpin + 'static>
            })
        }
    }

    #[lance_derive::async_trait]
    impl ShuffleReader for DropTrackedShuffleReader {
        async fn read_partition(
            &self,
            partition_id: usize,
        ) -> Result<Option<Box<dyn RecordBatchStream + Unpin + 'static>>> {
            Ok(self.wrap(self.inner.read_partition(partition_id).await?))
        }

        async fn read_partition_bounded(
            &self,
            partition_id: usize,
            budget: BoundedReadBudget,
        ) -> Result<Option<Box<dyn RecordBatchStream + Unpin + 'static>>> {
            Ok(self.wrap(
                self.inner
                    .read_partition_bounded(partition_id, budget)
                    .await?,
            ))
        }

        fn partition_size(&self, partition_id: usize) -> Result<usize> {
            self.inner.partition_size(partition_id)
        }

        fn total_loss(&self) -> Option<f64> {
            self.inner.total_loss()
        }
    }

    let dir = TempStrDir::default();
    let store = Arc::new(Storage::local());
    let code_width = 64usize;
    let num_rows = 12_000usize;
    let (pq, storage_schema, input_schema) = make_pq_stream_test_fixture(code_width, true);
    let ids = UInt64Array::from_iter_values(1..=num_rows as u64);
    let pids = UInt32Array::from(vec![0u32; num_rows]);
    let codes: Vec<u8> = (0..num_rows * code_width)
        .map(|i| ((i * 19 + 11) % 251) as u8)
        .collect();
    let fsl = FixedSizeListArray::try_new_from_values(UInt8Array::from(codes), code_width as i32)
        .unwrap();
    let batch = RecordBatch::try_new(
        input_schema.clone(),
        vec![Arc::new(ids), Arc::new(pids), Arc::new(fsl)],
    )
    .unwrap();

    // Shuffle into a real TwoFileShuffleReader so read_partition_bounded runs.
    let shuffler = TwoFileShuffler::new(Path::from(dir.as_ref()).join("shuffle"), 1);
    let stream = Box::new(RecordBatchStreamAdapter::new(
        input_schema.clone(),
        futures::stream::iter(vec![Ok(batch.clone())]),
    ));
    let raw_reader: Arc<dyn ShuffleReader> = Arc::from(shuffler.shuffle(stream).await.unwrap());

    // Build reference output using uncapped SpillPqPartitionTransposer.
    let ref_path = Path::from(dir.as_ref()).join("pq_broker_ref.lance");
    let mut ref_writer = file_versions::create_writer(
        ConcreteFileVersion::V2_1,
        store.create(&ref_path).await.unwrap(),
        Schema::try_from(storage_schema.as_ref()).unwrap(),
        FileWriterOptions::default(),
    )
    .unwrap();
    let mut ref_t = SpillPqPartitionTransposer::try_new(256 * 1024, 1024)
        .unwrap()
        .with_colocate_partition_pages(true);
    ref_t
        .push_batch(&batch.drop_column(PART_ID_COLUMN).unwrap())
        .await
        .unwrap();
    assert_eq!(ref_t.finish(&mut ref_writer).await.unwrap(), num_rows);
    ref_writer.finish().await.unwrap();

    // 1. Tight spill cap (32 KiB) triggers mid-batch DiskCapExceeded during
    //    SpillPqPartitionTransposer ingestion, while a tight NoGrowMemoryPool
    //    (512 KiB < ~768 KiB full-partition codes) forces multi-pass broker-
    //    leased stripe replay under external contention.
    let pool_limit = 512 * 1024usize;
    let pool = NoGrowMemoryPool::new(pool_limit);
    let pool_dyn: Arc<dyn MemoryPool> = pool.clone();
    let broker = MemoryPoolBroker::new(Arc::clone(&pool_dyn), "test_fresh_pq_fallback");
    let contender = MemoryConsumer::new("PqFallbackContender").register(&pool_dyn);
    contender.try_grow(192 * 1024).unwrap(); // leaves 320 KiB for stream + stripe buffers

    let spill_store: Arc<dyn SpillStore> = Arc::new(LocalSpillStore::with_cap(32 * 1024).unwrap());
    let op_scope = OperationSpillScope::default_for_session(&spill_store).unwrap();
    let tracked = Arc::new(DropTrackedShuffleReader {
        inner: Arc::clone(&raw_reader),
        active_streams: Arc::new(AtomicUsize::new(0)),
        max_concurrent_streams: Arc::new(AtomicUsize::new(0)),
        open_count: Arc::new(AtomicUsize::new(0)),
        active_on_second_open: Arc::new(AtomicUsize::new(usize::MAX)),
    });

    let out_path = Path::from(dir.as_ref()).join("pq_broker_out.lance");
    let writer = file_versions::create_writer(
        ConcreteFileVersion::V2_1,
        store.create(&out_path).await.unwrap(),
        Schema::try_from(storage_schema.as_ref()).unwrap(),
        FileWriterOptions::default(),
    )
    .unwrap();
    let config = FreshFlatStreamConfig {
        store: (*store).clone(),
        storage_path: out_path.clone(),
        format_version: ConcreteFileVersion::V2_1,
        transpose_codes: true,
        column: "vec".to_string(),
        quantizer: pq.clone(),
        identity_field: Field::new(ROW_ID, DataType::UInt64, true),
        storage_schema: storage_schema.clone(),
        frag_reuse_index: None,
        memory_budget_bytes: 2 * 1024 * 1024,
        spill_scope: Some(op_scope),
        spill_store: None,
    };
    let writer_fn = make_fresh_flat_stream_writer_with_broker(
        tracked.clone(),
        0,
        config,
        Some(Arc::clone(&broker)),
    );
    let (mut fw, written, _) = writer_fn(Some(writer), true, FileWriterOptions::default())
        .await
        .unwrap();
    fw.take().unwrap().finish().await.unwrap();

    assert_eq!(written, num_rows);
    assert!(
        tracked.open_count.load(Ordering::SeqCst) >= 3,
        "expected initial attempt + multi-pass stripe replay, got {} opens",
        tracked.open_count.load(Ordering::SeqCst)
    );
    assert_eq!(
        tracked.active_on_second_open.load(Ordering::SeqCst),
        0,
        "initial bounded stream must be dropped BEFORE DiskCapExceeded replay opens"
    );
    assert_eq!(
        tracked.max_concurrent_streams.load(Ordering::SeqCst),
        1,
        "bounded attempt stream and replay streams must never overlap"
    );
    assert_eq!(tracked.active_streams.load(Ordering::SeqCst), 0);
    assert!(
        pool.peak_reserved() <= pool_limit,
        "peak {} exceeded pool limit {pool_limit}",
        pool.peak_reserved()
    );
    assert!(
        pool.peak_reserved() > 192 * 1024,
        "fallback stripe buffers must acquire leases from shared broker"
    );
    drop(contender);
    assert_eq!(pool.reserved(), 0);

    // Verify bit-for-bit parity with uncapped reference file.
    let read_all = |path: Path| {
        let store = store.clone();
        async move {
            let sched = ScanScheduler::new(store.clone(), SchedulerConfig::max_bandwidth(&store));
            let reader = FileReader::try_open(
                sched
                    .open_file(&path, &CachedFileSize::unknown())
                    .await
                    .unwrap(),
                None,
                Default::default(),
                &lance_core::cache::LanceCache::no_cache(),
                Default::default(),
            )
            .await
            .unwrap();
            let batches: Vec<RecordBatch> = reader
                .read_stream(
                    ReadBatchParams::RangeFull,
                    u32::MAX,
                    1,
                    FilterExpression::no_filter(),
                )
                .await
                .unwrap()
                .try_collect()
                .await
                .unwrap();
            arrow::compute::concat_batches(
                &Arc::new(ArrowSchema::from(reader.schema().as_ref())),
                &batches,
            )
            .unwrap()
        }
    };
    let ref_out = read_all(ref_path).await;
    let cand_out = read_all(out_path).await;
    assert_eq!(cand_out.num_rows(), ref_out.num_rows());
    for col in 0..ref_out.num_columns() {
        assert_eq!(cand_out.column(col).as_ref(), ref_out.column(col).as_ref());
    }

    // 2. Exhausted pool during zero-spill stripe fallback must fail closed
    //    without exceeding the pool limit or leaking reservations.
    let tiny_limit = 16 * 1024usize;
    let tiny_pool = NoGrowMemoryPool::new(tiny_limit);
    let tiny_pool_dyn: Arc<dyn MemoryPool> = tiny_pool.clone();
    let tiny_broker =
        MemoryPoolBroker::new(Arc::clone(&tiny_pool_dyn), "test_fresh_pq_fallback_tiny");
    let tiny_contender = MemoryConsumer::new("PqFallbackTinyContender").register(&tiny_pool_dyn);
    tiny_contender.try_grow(tiny_limit - 16).unwrap();

    let fail_path = Path::from(dir.as_ref()).join("pq_broker_fail.lance");
    let mut fail_writer = file_versions::create_writer(
        ConcreteFileVersion::V2_1,
        store.create(&fail_path).await.unwrap(),
        Schema::try_from(storage_schema.as_ref()).unwrap(),
        FileWriterOptions::default(),
    )
    .unwrap();
    let fail_config = FreshFlatStreamConfig {
        store: (*store).clone(),
        storage_path: fail_path.clone(),
        format_version: ConcreteFileVersion::V2_1,
        transpose_codes: true,
        column: "vec".to_string(),
        quantizer: pq,
        identity_field: Field::new(ROW_ID, DataType::UInt64, true),
        storage_schema: storage_schema.clone(),
        frag_reuse_index: None,
        memory_budget_bytes: 2 * 1024 * 1024,
        spill_scope: None,
        spill_store: None,
    };
    let open_stream: PartitionBatchStreamFactory = Arc::new(move || {
        let b = batch.clone();
        Box::pin(async move { Ok(futures::stream::iter([Ok(b)]).boxed()) })
    });
    let err = write_pq_zero_spill_stripes(
        open_stream,
        &mut fail_writer,
        true,
        &fail_config,
        None,
        64 * 1024,
        4096,
        Some(&tiny_broker),
    )
    .await
    .expect_err("zero-spill stripe fallback must fail closed when pool cannot fit 1 row");
    let err_msg = err.to_string();
    assert!(
        err_msg.contains("Resources exhausted")
            || err_msg.contains("ResourcesExhausted")
            || err_msg.contains("Failed to allocate additional"),
        "expected memory pool exhaustion error, got: {err_msg}"
    );
    assert!(tiny_pool.peak_reserved() <= tiny_limit);
    drop(tiny_contender);
    assert_eq!(tiny_pool.reserved(), 0);
}

#[tokio::test]
async fn test_existing_replay_physical_pq_and_packed_rq_counterexamples() {
    use datafusion::execution::memory_pool::MemoryPool;
    use lance_index::vector::bq::RQBuildParams;
    use lance_index::vector::bq::builder::RabitQuantizer;
    use lance_index::vector::pq::{PQBuildParams, ProductQuantizer};
    use lance_index::vector::v3::shuffler::memory::{MemoryPoolBroker, NoGrowMemoryPool};

    // 0. Direct physical-range admission check for the 65,536-row x 128-byte
    //    transposed PQ counterexample: even 1 logical row touches 128 disjoint
    //    physical rows (16 KiB decoded codes, >32 KiB conservative workspace).
    let plan_65k = plan_transposed_pq_logical_subrange(65_536, 128, 8, 0, 1);
    assert_eq!(plan_65k.row_ranges.len(), 128);
    assert_eq!(
        plan_65k.row_ranges.iter().map(|r| r.len()).sum::<usize>(),
        128
    );
    assert!(
        plan_65k.admission_bytes >= 32 * 1024,
        "expected >= 32 KiB physical-range admission, got {}",
        plan_65k.admission_bytes
    );

    let dir = TempStrDir::default();
    let dim = 1024usize;
    let num_rows = 512usize;
    let mut rng = StdRng::seed_from_u64(2456);
    let values = Float32Array::from_iter_values((0..num_rows * dim).map(|_| rng.random::<f32>()));
    let vectors = FixedSizeListArray::try_new_from_values(values, dim as i32).unwrap();
    let schema = Arc::new(ArrowSchema::new(vec![Field::new(
        "vec",
        vectors.data_type().clone(),
        false,
    )]));
    let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(vectors)]).unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        dir.as_str(),
        None,
    )
    .await
    .unwrap();

    let empty_reassign = Arc::new(RoaringTreemap::new());

    // 1. Transposed PQ (128-byte codes, 512-row single partition):
    //    Even 1 logical row touches 128 disjoint physical rows (>= 32 KiB),
    //    so an 8 KiB pool must fail closed before reading.
    let mut ivf_params = IvfBuildParams::new(1);
    ivf_params.max_iters = 1;
    let codebook: arrow_array::ArrayRef = Arc::new(Float32Array::from(vec![0.0f32; 256 * dim]));
    let pq_params = VectorIndexParams::with_ivf_pq_params(
        DistanceType::L2,
        ivf_params.clone(),
        PQBuildParams::with_codebook(128, 8, codebook),
    );
    dataset
        .create_index(
            &["vec"],
            IndexType::Vector,
            Some("pq128_idx".into()),
            &pq_params,
            true,
        )
        .await
        .unwrap();
    let pq_meta = dataset.load_indices_by_name("pq128_idx").await.unwrap()[0].clone();
    let pq_opened = dataset
        .open_vector_index("vec", &pq_meta.uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    let pq_source = ExistingIndex::unfiltered(pq_opened, true);

    let pq_8k_pool = NoGrowMemoryPool::new(8 * 1024);
    let pq_8k_dyn: Arc<dyn MemoryPool> = pq_8k_pool.clone();
    let pq_8k_broker = MemoryPoolBroker::new(pq_8k_dyn, "test_pq128_8k");
    let err = existing_partition_logical_stream::<FlatIndex, ProductQuantizer>(
        pq_source.clone(),
        0,
        empty_reassign.clone(),
        None,
        Some(pq_8k_broker),
    )
    .await
    .unwrap()
    .try_collect::<Vec<RecordBatch>>()
    .await
    .expect_err("8 KiB pool must fail closed on 128-byte transposed PQ physical read");
    assert!(
        err.to_string().contains("Resources exhausted"),
        "unexpected PQ 8 KiB error: {err}"
    );
    assert!(pq_8k_pool.peak_reserved() <= 8 * 1024);
    assert_eq!(pq_8k_pool.reserved(), 0);

    let pq_256k_pool = NoGrowMemoryPool::new(256 * 1024);
    let pq_256k_dyn: Arc<dyn MemoryPool> = pq_256k_pool.clone();
    let pq_256k_broker = MemoryPoolBroker::new(pq_256k_dyn, "test_pq128_256k");
    let mut pq_stream = existing_partition_logical_stream::<FlatIndex, ProductQuantizer>(
        pq_source,
        0,
        empty_reassign.clone(),
        None,
        Some(pq_256k_broker),
    )
    .await
    .unwrap();
    let first_pq = pq_stream
        .try_next()
        .await
        .unwrap()
        .expect("256 KiB pool must yield transposed PQ rows");
    assert!(
        pq_256k_pool.reserved() >= 32 * 1024,
        "transposed PQ admission must stay held while yielded batch is live (got {})",
        pq_256k_pool.reserved()
    );
    let mut pq_rows = first_pq.num_rows();
    drop(first_pq);
    while let Some(b) = pq_stream.try_next().await.unwrap() {
        pq_rows += b.num_rows();
    }
    drop(pq_stream);
    assert_eq!(pq_rows, num_rows);
    assert!(pq_256k_pool.peak_reserved() <= 256 * 1024);
    assert_eq!(pq_256k_pool.reserved(), 0);

    // 2. Packed RQ1 (1024-dim => 128 B/row codes, 512-row single partition):
    //    A single 32-row aligned block requires >9 KiB (2 * pending_bytes) in
    //    PackedRqStreamUnpacker, so an 8 KiB pool must fail closed without
    //    retaining uncharged buffers across subranges or finish().
    let rq_params =
        VectorIndexParams::with_ivf_rq_params(DistanceType::L2, ivf_params, RQBuildParams::new(1));
    dataset
        .create_index(
            &["vec"],
            IndexType::Vector,
            Some("rq1_1024_idx".into()),
            &rq_params,
            true,
        )
        .await
        .unwrap();
    let rq_meta = dataset.load_indices_by_name("rq1_1024_idx").await.unwrap()[0].clone();
    let rq_opened = dataset
        .open_vector_index("vec", &rq_meta.uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    let rq_source = ExistingIndex::unfiltered(rq_opened, true);

    let rq_8k_pool = NoGrowMemoryPool::new(8 * 1024);
    let rq_8k_dyn: Arc<dyn MemoryPool> = rq_8k_pool.clone();
    let rq_8k_broker = MemoryPoolBroker::new(rq_8k_dyn, "test_rq1_1024_8k");
    let err = existing_partition_logical_stream::<FlatIndex, RabitQuantizer>(
        rq_source.clone(),
        0,
        empty_reassign.clone(),
        None,
        Some(rq_8k_broker),
    )
    .await
    .unwrap()
    .try_collect::<Vec<RecordBatch>>()
    .await
    .expect_err("8 KiB pool must fail closed on 512-row 1024-dim packed RQ1 replay");
    assert!(
        err.to_string().contains("Resources exhausted"),
        "unexpected RQ1 8 KiB error: {err}"
    );
    assert!(rq_8k_pool.peak_reserved() <= 8 * 1024);
    assert_eq!(rq_8k_pool.reserved(), 0);

    let rq_256k_pool = NoGrowMemoryPool::new(256 * 1024);
    let rq_256k_dyn: Arc<dyn MemoryPool> = rq_256k_pool.clone();
    let rq_256k_broker = MemoryPoolBroker::new(rq_256k_dyn, "test_rq1_1024_256k");
    let mut rq_stream = existing_partition_logical_stream::<FlatIndex, RabitQuantizer>(
        rq_source,
        0,
        empty_reassign,
        None,
        Some(rq_256k_broker),
    )
    .await
    .unwrap();
    let first_rq = rq_stream
        .try_next()
        .await
        .unwrap()
        .expect("256 KiB pool must yield packed RQ1 rows");
    assert!(
        rq_256k_pool.reserved() >= first_rq.get_array_memory_size(),
        "packed RQ1 admission must stay held while yielded batch is live (reserved={} < batch={})",
        rq_256k_pool.reserved(),
        first_rq.get_array_memory_size()
    );
    let mut rq_rows = first_rq.num_rows();
    drop(first_rq);
    while let Some(b) = rq_stream.try_next().await.unwrap() {
        rq_rows += b.num_rows();
    }
    drop(rq_stream);
    assert_eq!(rq_rows, num_rows);
    assert!(rq_256k_pool.peak_reserved() <= 256 * 1024);
    assert_eq!(rq_256k_pool.reserved(), 0);
}

pub(in crate::index::vector::builder) fn make_pq_stream_test_fixture(
    code_width: usize,
    nullable_rowid: bool,
) -> (
    lance_index::vector::pq::ProductQuantizer,
    Arc<ArrowSchema>,
    Arc<ArrowSchema>,
) {
    let pq = lance_index::vector::pq::ProductQuantizer::new(
        code_width,
        8,
        code_width * 2,
        FixedSizeListArray::try_new_from_values(
            Float32Array::from(vec![0.0f32; 256 * code_width * 2]),
            (code_width * 2) as i32,
        )
        .unwrap(),
        DistanceType::L2,
    );
    let code_field = Field::new(
        PQ_CODE_COLUMN,
        DataType::FixedSizeList(
            Arc::new(Field::new("item", DataType::UInt8, true)),
            code_width as i32,
        ),
        false,
    );
    let storage_schema = Arc::new(ArrowSchema::new(vec![
        Field::new(ROW_ID, DataType::UInt64, nullable_rowid),
        code_field.clone(),
    ]));
    let input_schema = Arc::new(ArrowSchema::new(vec![
        Field::new(ROW_ID, DataType::UInt64, nullable_rowid),
        Field::new(PART_ID_COLUMN, DataType::UInt32, false),
        code_field,
    ]));
    (pq, storage_schema, input_schema)
}

#[tokio::test]
async fn test_write_pq_zero_spill_stripes_rejects_non_deterministic_replay_order() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let dir = TempStrDir::default();
    let store = Arc::new(Storage::local());
    let code_width = 4usize;
    let (pq, storage_schema, input_schema) = make_pq_stream_test_fixture(code_width, false);

    let make_ordered_batch = |order: &[u64]| {
        let ids = UInt64Array::from(order.to_vec());
        let pids = UInt32Array::from(vec![0u32; order.len()]);
        let mut codes = Vec::with_capacity(order.len() * code_width);
        for &id in order {
            for s in 0..code_width {
                codes.push((id as u8).wrapping_mul(10).wrapping_add(s as u8));
            }
        }
        let fsl =
            FixedSizeListArray::try_new_from_values(UInt8Array::from(codes), code_width as i32)
                .unwrap();
        RecordBatch::try_new(
            Arc::clone(&input_schema),
            vec![Arc::new(ids), Arc::new(pids), Arc::new(fsl)],
        )
        .unwrap()
    };

    let order_a = make_ordered_batch(&[1, 2, 3, 4]);
    let order_b = make_ordered_batch(&[3, 4, 1, 2]);
    // Budget sized for 2 rows/stripe (2 * (4 + 9) = 26 B), forcing 2 stripes on 4 rows
    // while smaller than Pass-0 1-pass footprint (4 * (2*4 + 9) = 68 B).
    let two_row_stripe_budget = 2 * (code_width + 9);

    // Parameterize the failing replay pass so stripe-0 (pass 1) and stripe-1 (pass 2)
    // reorder cases share one writer/config setup without duplication.
    for failing_pass in [1usize, 2usize] {
        let path = Path::from(dir.as_ref()).join(format!("alt_{failing_pass}.lance"));
        let mut writer = file_versions::create_writer(
            ConcreteFileVersion::V2_1,
            store.create(&path).await.unwrap(),
            Schema::try_from(storage_schema.as_ref()).unwrap(),
            FileWriterOptions::default(),
        )
        .unwrap();
        let config = FreshFlatStreamConfig {
            store: (*store).clone(),
            storage_path: path,
            format_version: ConcreteFileVersion::V2_1,
            transpose_codes: true,
            column: "vec".to_string(),
            quantizer: pq.clone(),
            identity_field: Field::new(ROW_ID, DataType::UInt64, false),
            storage_schema: Arc::clone(&storage_schema),
            frag_reuse_index: None,
            memory_budget_bytes: 1024,
            spill_scope: None,
            spill_store: None,
        };
        let call_idx = Arc::new(AtomicUsize::new(0));
        let factory: PartitionBatchStreamFactory = {
            let a = order_a.clone();
            let b = order_b.clone();
            let calls = Arc::clone(&call_idx);
            Arc::new(move || {
                let n = calls.fetch_add(1, Ordering::SeqCst);
                let batch = if n == failing_pass {
                    b.clone()
                } else {
                    a.clone()
                };
                Box::pin(async move { Ok(stream::iter(vec![Ok(batch)]).boxed()) })
            })
        };
        let err = write_pq_zero_spill_stripes_inner(
            factory,
            &mut writer,
            false,
            &config,
            None,
            two_row_stripe_budget,
            2,
            None,
            None,
        )
        .await
        .expect_err("stripe reorder must be rejected before publication");
        assert!(
            err.to_string().contains("replay order or content changed"),
            "unexpected error on failing_pass={failing_pass}: {err}"
        );
        assert_eq!(call_idx.load(Ordering::SeqCst), failing_pass + 1);
    }
}

#[tokio::test]
async fn test_fresh_pq_stream_writer_with_broker_rejects_missing_partition_on_disk_cap_reopen() {
    use datafusion::execution::memory_pool::UnboundedMemoryPool;
    use lance_index::vector::pq::ProductQuantizer;
    use lance_index::vector::v3::shuffler::memory::MemoryPoolBroker;
    use lance_io::spill::LocalSpillStore;
    use lance_io::stream::RecordBatchStream;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Clone, Copy)]
    enum FaultyReopenMode {
        ReturnNone,
        EmptyStream,
        TruncatedStream(usize),
    }

    struct FaultyReopenPartitionReader {
        batch: RecordBatch,
        mode: FaultyReopenMode,
        reads: AtomicUsize,
    }

    #[lance_derive::async_trait]
    impl ShuffleReader for FaultyReopenPartitionReader {
        async fn read_partition(
            &self,
            _partition_id: usize,
        ) -> Result<Option<Box<dyn RecordBatchStream + Unpin + 'static>>> {
            let n = self.reads.fetch_add(1, Ordering::SeqCst);
            let schema = self.batch.schema();
            if n == 0 {
                return Ok(Some(Box::new(RecordBatchStreamAdapter::new(
                    schema,
                    stream::iter(vec![Ok(self.batch.clone())]),
                ))));
            }
            match self.mode {
                FaultyReopenMode::ReturnNone => Ok(None),
                FaultyReopenMode::EmptyStream => Ok(Some(Box::new(RecordBatchStreamAdapter::new(
                    schema,
                    stream::iter(Vec::<Result<RecordBatch>>::new()),
                )))),
                FaultyReopenMode::TruncatedStream(keep_rows) => {
                    let sliced = self.batch.slice(0, keep_rows);
                    Ok(Some(Box::new(RecordBatchStreamAdapter::new(
                        schema,
                        stream::iter(vec![Ok(sliced)]),
                    ))))
                }
            }
        }

        fn partition_size(&self, _partition_id: usize) -> Result<usize> {
            Ok(self.batch.num_rows())
        }

        fn total_loss(&self) -> Option<f64> {
            Some(0.0)
        }
    }

    let dir = lance_core::utils::tempfile::TempStrDir::default();
    let store = Arc::new(Storage::local());
    let code_width = 64usize;
    let (pq, storage_schema, input_schema) = make_pq_stream_test_fixture(code_width, false);

    // Choose `rows * (code_width * 2 + 9) > 1 MiB` (`MIN_SPILL_CHUNK_BYTES`) so
    // the unified PQ policy intentionally enters the spill path first and
    // triggers `DiskCapExceeded` reopen against the 1-byte `spill_store`.
    let rows = 8_192usize;
    let ids = UInt64Array::from((0..rows as u64).collect::<Vec<_>>());
    let pids = UInt32Array::from(vec![0u32; rows]);
    let fsl = FixedSizeListArray::try_new_from_values(
        UInt8Array::from(vec![7u8; rows * code_width]),
        code_width as i32,
    )
    .unwrap();
    let batch = RecordBatch::try_new(
        input_schema,
        vec![Arc::new(ids), Arc::new(pids), Arc::new(fsl)],
    )
    .unwrap();

    let cases = [
        ("none", FaultyReopenMode::ReturnNone, "partition 0 is empty"),
        (
            "empty_stream",
            FaultyReopenMode::EmptyStream,
            "yielded 0 rows, expected 8192",
        ),
        (
            "truncated_stream",
            FaultyReopenMode::TruncatedStream(rows / 2),
            "yielded 4096 rows, expected 8192",
        ),
    ];

    for (label, mode, expected_err) in cases {
        for is_merge in [false, true] {
            let reader = Arc::new(FaultyReopenPartitionReader {
                batch: batch.clone(),
                mode,
                reads: AtomicUsize::new(0),
            });
            let tiny_spill: Arc<dyn lance_io::spill::SpillStore> =
                Arc::new(LocalSpillStore::with_cap(1).unwrap());
            let path = Path::from(dir.as_ref()).join(format!(
                "faulty_{label}_{}.lance",
                if is_merge { "merge" } else { "fresh" }
            ));
            let writer = file_versions::create_writer(
                ConcreteFileVersion::V2_1,
                store.create(&path).await.unwrap(),
                Schema::try_from(storage_schema.as_ref()).unwrap(),
                FileWriterOptions::default(),
            )
            .unwrap();
            let config = FreshFlatStreamConfig {
                store: (*store).clone(),
                storage_path: path,
                format_version: ConcreteFileVersion::V2_1,
                transpose_codes: true,
                column: "vec".to_string(),
                quantizer: pq.clone(),
                identity_field: Field::new(ROW_ID, DataType::UInt64, false),
                storage_schema: Arc::clone(&storage_schema),
                frag_reuse_index: None,
                memory_budget_bytes: 1024,
                spill_scope: None,
                spill_store: Some(tiny_spill),
            };
            let broker = MemoryPoolBroker::new(
                Arc::new(UnboundedMemoryPool::default()),
                "test-faulty-pq-reopen",
            );
            let writer_fn = if is_merge {
                make_merge_flat_stream_writer::<FlatIndex, ProductQuantizer>(
                    0,
                    None,
                    Arc::new(Vec::new()),
                    Arc::new(RoaringTreemap::new()),
                    Arc::clone(&reader) as Arc<dyn ShuffleReader>,
                    config,
                    broker,
                )
            } else {
                make_fresh_flat_stream_writer_with_broker(
                    Arc::clone(&reader) as Arc<dyn ShuffleReader>,
                    0,
                    config,
                    Some(broker),
                )
            };
            let Err(err) = writer_fn(Some(writer), false, FileWriterOptions::default()).await
            else {
                panic!(
                    "reopening faulty PQ partition ({label}, is_merge={is_merge}) after DiskCapExceeded must fail"
                );
            };
            assert!(
                err.to_string().contains(expected_err),
                "case ({label}, is_merge={is_merge}) unexpected error: {err}"
            );
            assert_eq!(reader.reads.load(Ordering::SeqCst), 2);
        }
    }
}

#[tokio::test]
async fn test_merge_flat_stream_writer_proactive_pq_zero_spill_when_quota_insufficient() {
    use arrow_array::{FixedSizeListArray, UInt8Array, UInt32Array, UInt64Array};
    use datafusion::execution::memory_pool::UnboundedMemoryPool;
    use lance_core::datatypes::Schema;
    use lance_file::version::ConcreteFileVersion;
    use lance_file::writer::FileWriterOptions;
    use lance_index::vector::flat::index::FlatIndex;
    use lance_index::vector::pq::ProductQuantizer;
    use lance_index::vector::v3::shuffler::memory::MemoryPoolBroker;
    use lance_index::vector::v3::shuffler::{ShuffleReader, Shuffler, TwoFileShuffler};
    use lance_io::spill::{LocalSpillStore, SpillStore};
    use lance_io::storage::Storage;
    use lance_io::stream::RecordBatchStreamAdapter;
    use roaring::RoaringTreemap;

    use crate::index::vector::builder::file_versions;

    let dir = lance_core::utils::tempfile::TempStrDir::default();
    let store = Arc::new(Storage::local());
    let code_width = 64usize;
    let rows = 8_192usize;
    let (pq, storage_schema, input_schema) = make_pq_stream_test_fixture(code_width, false);

    let ids = UInt64Array::from((0..rows as u64).collect::<Vec<_>>());
    let pids = UInt32Array::from(vec![0u32; rows]);
    let codes: Vec<u8> = (0..rows * code_width)
        .map(|i| ((i * 31 + 7) % 251) as u8)
        .collect();
    let fsl = FixedSizeListArray::try_new_from_values(UInt8Array::from(codes), code_width as i32)
        .unwrap();
    let batch = RecordBatch::try_new(
        input_schema.clone(),
        vec![Arc::new(ids), Arc::new(pids), Arc::new(fsl)],
    )
    .unwrap();

    let shuffler = TwoFileShuffler::new(Path::from(dir.as_ref()).join("shuffle"), 1);
    let stream = Box::new(RecordBatchStreamAdapter::new(
        input_schema,
        futures::stream::iter(vec![Ok(batch)]),
    ));
    let reader: Arc<dyn ShuffleReader> = Arc::from(shuffler.shuffle(stream).await.unwrap());

    // Cap `op_scope` strictly below `rows * (code_width + 9)` (~598 KiB) while
    // keeping `rows * (code_width * 2 + 9) > 1 MiB` (`MIN_SPILL_CHUNK_BYTES`):
    // `make_merge_flat_stream_writer` must proactively route to zero-spill
    // stripes using the shared PQ admission policy with zero spill attempts and
    // zero `DiskCapExceeded` failures.
    let parent_local = Arc::new(LocalSpillStore::with_cap(128 * 1024).unwrap());
    let parent_metrics = parent_local.metrics().clone();
    let parent_store: Arc<dyn SpillStore> = parent_local;
    let op_scope = OperationSpillScope::new(&parent_store, 128 * 1024).unwrap();
    let out_path = Path::from(dir.as_ref()).join("merge_proactive_zero_spill.lance");
    let writer = file_versions::create_writer(
        ConcreteFileVersion::V2_1,
        store.create(&out_path).await.unwrap(),
        Schema::try_from(storage_schema.as_ref()).unwrap(),
        FileWriterOptions::default(),
    )
    .unwrap();
    let config = FreshFlatStreamConfig {
        store: (*store).clone(),
        storage_path: out_path,
        format_version: ConcreteFileVersion::V2_1,
        transpose_codes: true,
        column: "vec".to_string(),
        quantizer: pq,
        identity_field: Field::new(ROW_ID, DataType::UInt64, false),
        storage_schema,
        frag_reuse_index: None,
        memory_budget_bytes: 2 * 1024 * 1024,
        spill_scope: Some(op_scope.clone()),
        spill_store: None,
    };
    let broker = MemoryPoolBroker::new(
        Arc::new(UnboundedMemoryPool::default()),
        "test-merge-proactive-zero-spill",
    );
    let writer_fn = make_merge_flat_stream_writer::<FlatIndex, ProductQuantizer>(
        0,
        None,
        Arc::new(Vec::new()),
        Arc::new(RoaringTreemap::new()),
        reader,
        config,
        broker,
    );
    let (mut fw, written, _) = writer_fn(Some(writer), false, FileWriterOptions::default())
        .await
        .unwrap();
    fw.take().unwrap().finish().await.unwrap();

    assert_eq!(written, rows);
    let snap = parent_metrics.snapshot();
    assert_eq!(
        snap.quota_failures, 0,
        "merge writer must proactively route to zero-spill stripes before hitting DiskCapExceeded"
    );
    assert_eq!(
        snap.peak_charged_bytes, 0,
        "proactive zero-spill merge writer must write 0 bytes to spill store"
    );
}
