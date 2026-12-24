// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use arrow_array::{ArrayRef, Int64Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
use bytes::Bytes;
use futures::StreamExt;
use lance_core::cache::LanceCache;
use lance_core::datatypes::Schema;
use lance_core::{Error, Result};
use lance_derive::async_trait;
use lance_encoding::constants::{
    COMPRESSION_META_KEY, STRUCTURAL_ENCODING_FULLZIP, STRUCTURAL_ENCODING_META_KEY,
};
use lance_encoding::decoder::{DecoderPlugins, FilterExpression, PageEncoding};
use lance_encoding::format::pb23;
use lance_io::ReadBatchParams;
use lance_io::scheduler::{ScanScheduler, SchedulerConfig};
use lance_io::storage::Path;
use lance_io::storage::Storage;
use lance_io::utils::CachedFileSize;

use super::tests::{StrictSingleLeaseBudget, counting_memory_store};
use super::{RawIoBudget, RawSectionOpenOptions, RawSectionReader};
use crate::LanceEncodingsIo;
use crate::reader::{
    BufferDescriptor, FOOTER_LEN, FileReader, FileReaderOptions, ProjectedFileReader,
};
use crate::version::ConcreteFileVersion;
use crate::versions::{v2_1, v2_2, v2_3};
use crate::writer::FileWriterOptions;

fn ranges_overlap(a: &Range<u64>, b: &Range<u64>) -> bool {
    a.start < b.end && b.start < a.end
}

fn buffer_pairs(bufs: &[BufferDescriptor]) -> Vec<(u64, u64)> {
    bufs.iter().map(|b| (b.position, b.size)).collect()
}

async fn write_mixed_v2_3_fullzip_file(
    store: &Arc<Storage>,
    path: &Path,
    num_pages: usize,
    rows_per_page: usize,
) -> (u64, u64, u32, u32, Vec<u8>, Vec<u8>) {
    let id_field = ArrowField::new("id", DataType::Int64, false).with_metadata(HashMap::from([
        (
            STRUCTURAL_ENCODING_META_KEY.into(),
            STRUCTURAL_ENCODING_FULLZIP.into(),
        ),
        (COMPRESSION_META_KEY.into(), "none".into()),
    ]));
    let title_field =
        ArrowField::new("title", DataType::Utf8, false).with_metadata(HashMap::from([
            (
                STRUCTURAL_ENCODING_META_KEY.into(),
                STRUCTURAL_ENCODING_FULLZIP.into(),
            ),
            (COMPRESSION_META_KEY.into(), "none".into()),
        ]));
    let arrow_schema = Arc::new(ArrowSchema::new(vec![id_field, title_field]));
    let lance_schema = Schema::try_from(arrow_schema.as_ref()).unwrap();

    let total_rows = num_pages * rows_per_page;
    let ids: Vec<i64> = (0..total_rows as i64).map(|i| 10_000 + i * 7).collect();
    let titles: Vec<String> = (0..total_rows)
        .map(|i| format!("doc-{i:05}-{}", "payload".repeat(3 + (i % 4))))
        .collect();

    let obj_writer = store.create(path).await.unwrap();
    let mut writer = v2_3::Writer::try_new(
        obj_writer,
        lance_schema,
        FileWriterOptions {
            data_cache_bytes: Some(1),
            ..Default::default()
        },
    )
    .unwrap();

    for page_idx in 0..num_pages {
        let start = page_idx * rows_per_page;
        let end = start + rows_per_page;
        let batch = RecordBatch::try_new(
            arrow_schema.clone(),
            vec![
                Arc::new(Int64Array::from(ids[start..end].to_vec())) as ArrayRef,
                Arc::new(StringArray::from(titles[start..end].to_vec())) as ArrayRef,
            ],
        )
        .unwrap();
        writer.write_batch(&batch).await.unwrap();
    }

    let slab_payload: Vec<u8> = (0..64 * 1024).map(|i| ((i * 13 + 5) % 251) as u8).collect();
    let slab_pos = writer.begin_global_buffer_stream().await.unwrap();
    assert_eq!(slab_pos % 64, 0);
    writer
        .write_global_buffer_chunk(&slab_payload[..32 * 1024])
        .await
        .unwrap();
    writer
        .write_global_buffer_chunk(&slab_payload[32 * 1024..])
        .await
        .unwrap();
    let slab_idx = writer.finish_global_buffer_stream().await.unwrap();

    let tail_dir: Vec<u8> = (0..2048).map(|i| ((i * 29 + 11) % 251) as u8).collect();
    let tail_idx = writer
        .add_tail_global_buffer(Bytes::from(tail_dir.clone()))
        .unwrap();

    let write_result = writer.finish_with_metadata_size().await.unwrap();
    let file_size = write_result.summary().size_bytes;
    let meta_size = write_result.metadata_size_bytes().get();
    (
        file_size,
        meta_size,
        slab_idx,
        tail_idx,
        slab_payload,
        tail_dir,
    )
}

#[tokio::test]
async fn test_covering_fullzip_zero_duplicate_metadata_gets() {
    let handles = counting_memory_store().await;
    let store = handles.store;
    let path = Path::from("mixed_v2_3_fullzip_covering.lance");
    let (file_size, meta_size, slab_idx, tail_idx, slab_payload, tail_dir) =
        write_mixed_v2_3_fullzip_file(&store, &path, 8, 32).await;

    // Baseline: decode stock FileReader metadata once for field-by-field parity checks
    // and verify both covering columns actually wrote FULLZIP page layouts.
    let stock_scheduler = ScanScheduler::new(store.clone(), SchedulerConfig::default_for_testing())
        .open_file(&path, &CachedFileSize::new(file_size))
        .await
        .unwrap();
    let stock_meta = FileReader::read_all_metadata(&stock_scheduler)
        .await
        .unwrap();
    assert_eq!(stock_meta.column_infos.len(), 2);
    for (col_idx, col_info) in stock_meta.column_infos.iter().enumerate() {
        assert!(
            !col_info.page_infos.is_empty(),
            "column {col_idx} has no pages"
        );
        for page in col_info.page_infos.iter() {
            assert!(
                matches!(
                    &page.encoding,
                    PageEncoding::Planar(planar)
                        if matches!(
                            planar.values.as_ref().and_then(|v| v.codec.as_ref()),
                            Some(pb23::value_plane::Codec::Zipped(_))
                        )
                ),
                "column {col_idx} expected v2.3 zipped (FULLZIP) layout, got {:?}",
                page.encoding
            );
        }
    }

    // Phase 1: open RawSectionReader with exact hint + retain_column_metadata=true.
    handles.get_ranges.store(0, Ordering::SeqCst);
    handles.heads.store(0, Ordering::SeqCst);
    handles.recorded_ranges.lock().unwrap().clear();

    let raw = RawSectionReader::open(
        store.clone(),
        path.clone(),
        RawSectionOpenOptions {
            known_file_size: Some(file_size),
            metadata_size_hint: Some(meta_size),
            retain_column_metadata: true,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    assert_eq!(raw.num_columns(), 2);
    assert!(raw.has_full_column_metadata());
    assert_eq!(handles.heads.load(Ordering::SeqCst), 0);
    assert_eq!(
        handles.get_ranges.load(Ordering::SeqCst),
        1,
        "single-chunk open must issue exactly 1 GET"
    );
    let col_meta_region = raw.footer.column_meta_start..raw.footer.global_buff_offsets_start;

    // Tail GBO hits retained bytes with 0 GETs.
    assert_eq!(
        raw.retained_global_buffer(tail_idx).unwrap().as_ref(),
        tail_dir.as_slice()
    );
    assert_eq!(handles.get_ranges.load(Ordering::SeqCst), 1);

    // Phase 2A: eager bridge (`read_file_metadata`) -> 0 GETs + exact field-by-field parity.
    handles.recorded_ranges.lock().unwrap().clear();
    let bridged_meta = Arc::new(raw.read_file_metadata().await.unwrap());
    assert_eq!(handles.get_ranges.load(Ordering::SeqCst), 1);
    assert!(handles.recorded_ranges.lock().unwrap().is_empty());
    assert!(bridged_meta.retained_global_buffers.is_empty());
    assert_eq!(bridged_meta.num_rows, stock_meta.num_rows);
    assert_eq!(bridged_meta.file_schema, stock_meta.file_schema);
    assert_eq!(
        buffer_pairs(&bridged_meta.file_buffers),
        buffer_pairs(&stock_meta.file_buffers)
    );
    assert_eq!(bridged_meta.num_data_bytes, stock_meta.num_data_bytes);
    assert_eq!(
        bridged_meta.num_column_metadata_bytes,
        stock_meta.num_column_metadata_bytes
    );
    assert_eq!(
        bridged_meta.num_global_buffer_bytes,
        stock_meta.num_global_buffer_bytes
    );
    assert_eq!(bridged_meta.num_footer_bytes, stock_meta.num_footer_bytes);
    assert_eq!(bridged_meta.column_metadatas, stock_meta.column_metadatas);
    assert_eq!(bridged_meta.version, stock_meta.version);
    assert_eq!(bridged_meta.file_size_bytes, stock_meta.file_size_bytes);

    let scan_scheduler = ScanScheduler::new(store.clone(), SchedulerConfig::default_for_testing());
    let file_scheduler = scan_scheduler
        .open_file(&path, &CachedFileSize::new(file_size))
        .await
        .unwrap();
    let io = Arc::new(LanceEncodingsIo::new(file_scheduler));
    let eager_cache = LanceCache::no_cache();
    let eager_reader = FileReader::try_open_with_file_metadata(
        io.clone(),
        path.clone(),
        None,
        Arc::<DecoderPlugins>::default(),
        bridged_meta,
        &eager_cache,
        FileReaderOptions::default(),
    )
    .await
    .unwrap();
    assert!(
        handles.recorded_ranges.lock().unwrap().is_empty(),
        "FileReader::try_open_with_file_metadata must issue 0 GETs"
    );

    let take_rows = vec![3u32, 42, 199];
    let mut eager_tasks = eager_reader
        .read_tasks(
            ReadBatchParams::Indices(take_rows.clone().into()),
            16,
            None,
            FilterExpression::no_filter(),
        )
        .await
        .unwrap();
    let mut eager_batches = Vec::new();
    while let Some(task) = eager_tasks.next().await {
        eager_batches.push(task.task.await.unwrap());
    }
    let eager_ranges = handles.recorded_ranges.lock().unwrap().clone();
    assert!(!eager_ranges.is_empty(), "take_rows must read data pages");
    for r in &eager_ranges {
        assert!(
            !ranges_overlap(r, &col_meta_region),
            "eager take unexpectedly re-read column metadata/CMO region {col_meta_region:?} via {r:?}"
        );
    }
    let eager_batch =
        arrow_select::concat::concat_batches(&eager_batches[0].schema(), &eager_batches).unwrap();
    let got_ids = eager_batch
        .column(0)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    let got_titles = eager_batch
        .column(1)
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    for (pos, &row) in take_rows.iter().enumerate() {
        assert_eq!(got_ids.value(pos), 10_000 + row as i64 * 7);
        assert_eq!(
            got_titles.value(pos),
            format!("doc-{row:05}-{}", "payload".repeat(3 + (row as usize % 4)))
        );
    }

    // Phase 2B: lazy projected bridge (`read_metadata_index`) on non-first column `title`
    // with a SEPARATE fresh cold `LanceCache::no_cache()`.
    handles.recorded_ranges.lock().unwrap().clear();
    let gets_before_lazy = handles.get_ranges.load(Ordering::SeqCst);
    let meta_index = Arc::new(raw.read_metadata_index().await.unwrap());
    assert!(meta_index.retained_global_buffers.is_empty());
    assert_eq!(handles.get_ranges.load(Ordering::SeqCst), gets_before_lazy);

    let title_projection = v2_3::projection_from_column_names(raw.schema(), &["title"]).unwrap();
    assert_eq!(title_projection.column_indices, vec![1]);
    let lazy_cache = LanceCache::no_cache();
    let projected_reader = ProjectedFileReader::try_open_with_metadata_index(
        io,
        path.clone(),
        Some(title_projection),
        Arc::<DecoderPlugins>::default(),
        meta_index,
        &lazy_cache,
        FileReaderOptions::default(),
    )
    .await
    .unwrap();
    assert!(
        handles.recorded_ranges.lock().unwrap().is_empty(),
        "ProjectedFileReader::try_open_with_metadata_index must issue 0 GETs"
    );

    let mut lazy_tasks = projected_reader
        .read_tasks(
            ReadBatchParams::Indices(take_rows.clone().into()),
            16,
            None,
            FilterExpression::no_filter(),
        )
        .await
        .unwrap();
    let mut lazy_batches = Vec::new();
    while let Some(task) = lazy_tasks.next().await {
        lazy_batches.push(task.task.await.unwrap());
    }
    let lazy_ranges = handles.recorded_ranges.lock().unwrap().clone();
    assert!(
        !lazy_ranges.is_empty(),
        "lazy take must read data/index pages"
    );
    for r in &lazy_ranges {
        assert!(
            !ranges_overlap(r, &col_meta_region),
            "lazy projected take unexpectedly re-read column metadata/CMO region {col_meta_region:?} via {r:?}"
        );
    }
    let lazy_batch =
        arrow_select::concat::concat_batches(&lazy_batches[0].schema(), &lazy_batches).unwrap();
    assert_eq!(lazy_batch.num_columns(), 1);
    let lazy_titles = lazy_batch
        .column(0)
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    for (pos, &row) in take_rows.iter().enumerate() {
        assert_eq!(
            lazy_titles.value(pos),
            format!("doc-{row:05}-{}", "payload".repeat(3 + (row as usize % 4)))
        );
    }

    // Streamed raw slab sub-range read remains intact.
    let slab_head = raw
        .read_global_buffer_range(slab_idx, 0..1024)
        .await
        .unwrap();
    assert_eq!(slab_head.as_ref(), &slab_payload[..1024]);
}

#[tokio::test]
async fn test_short_probe_partial_column_metadata_suffix_and_budget_fallback() {
    let handles = counting_memory_store().await;
    let store = handles.store;
    let path = Path::from("short_probe_partial_suffix.lance");
    let (file_size, _meta_size, _slab_idx, _tail_idx, _slab, _tail) =
        write_mixed_v2_3_fullzip_file(&store, &path, 12, 16).await;

    // Discover exact column metadata offsets using a full open first.
    let full_raw = RawSectionReader::open(
        store.clone(),
        path.clone(),
        RawSectionOpenOptions {
            known_file_size: Some(file_size),
            metadata_size_hint: Some(file_size),
            retain_column_metadata: true,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    let full_index = full_raw.read_metadata_index().await.unwrap();
    let (col0_pos, col0_len) = full_index.column_metadata_offsets[0];
    let (col1_pos, col1_len) = full_index.column_metadata_offsets[1];
    assert!(col0_pos < col1_pos);
    assert!(col0_pos + col0_len <= col1_pos);
    assert!(col1_pos + col1_len <= full_raw.footer.column_meta_offsets_start);

    // Place `tail_offset` strictly after `col0_pos` and at `col1_pos`:
    // - `GBO[0]` is NOT in initial probe (forces GBO[0] fallback under StrictSingleLeaseBudget)
    // - `col1` (`title`) + CMO ARE completely covered by initial probe
    // - `col0` (`id`) is NOT covered by initial probe.
    let partial_hint = file_size - col1_pos;
    let active_leases = Arc::new(AtomicUsize::new(0));
    let max_concurrent_leases = Arc::new(AtomicUsize::new(0));
    let budget: Arc<dyn RawIoBudget> = Arc::new(StrictSingleLeaseBudget {
        max_bytes: 256 * 1024,
        active_leases: active_leases.clone(),
        max_concurrent_leases: max_concurrent_leases.clone(),
    });

    handles.recorded_ranges.lock().unwrap().clear();
    let short_raw = RawSectionReader::open(
        store.clone(),
        path.clone(),
        RawSectionOpenOptions {
            known_file_size: Some(file_size),
            metadata_size_hint: Some(partial_hint),
            retain_column_metadata: true,
            ..Default::default()
        },
        Some(budget),
    )
    .await
    .unwrap();
    assert_eq!(active_leases.load(Ordering::SeqCst), 0);
    assert_eq!(
        max_concurrent_leases.load(Ordering::SeqCst),
        1,
        "single-lease drop-before-acquire violated on GBO[0] fallback"
    );
    assert!(!short_raw.has_full_column_metadata());

    let col_meta_region =
        short_raw.footer.column_meta_start..short_raw.footer.global_buff_offsets_start;
    let cmo_region =
        short_raw.footer.column_meta_offsets_start..short_raw.footer.global_buff_offsets_start;

    let scan_scheduler = ScanScheduler::new(store.clone(), SchedulerConfig::default_for_testing());
    let file_scheduler = scan_scheduler
        .open_file(&path, &CachedFileSize::new(file_size))
        .await
        .unwrap();
    let io = Arc::new(LanceEncodingsIo::new(file_scheduler));

    // 1. Projecting `title` (col1) hits retained suffix -> 0 CMO/column-metadata GETs!
    handles.recorded_ranges.lock().unwrap().clear();
    let idx_for_title = Arc::new(short_raw.read_metadata_index().await.unwrap());
    assert!(handles.recorded_ranges.lock().unwrap().is_empty());
    let title_proj = v2_3::projection_from_column_names(short_raw.schema(), &["title"]).unwrap();
    let title_cache = LanceCache::no_cache();
    let title_reader = ProjectedFileReader::try_open_with_metadata_index(
        io.clone(),
        path.clone(),
        Some(title_proj),
        Arc::<DecoderPlugins>::default(),
        idx_for_title,
        &title_cache,
        FileReaderOptions::default(),
    )
    .await
    .unwrap();
    let mut tasks = title_reader
        .read_tasks(
            ReadBatchParams::Indices(vec![5u32, 100].into()),
            16,
            None,
            FilterExpression::no_filter(),
        )
        .await
        .unwrap();
    let mut batches = Vec::new();
    while let Some(task) = tasks.next().await {
        batches.push(task.task.await.unwrap());
    }
    for r in handles.recorded_ranges.lock().unwrap().iter() {
        assert!(
            !ranges_overlap(r, &col_meta_region),
            "projected `title` unexpectedly fetched metadata/CMO {r:?}"
        );
    }
    let batch = arrow_select::concat::concat_batches(&batches[0].schema(), &batches).unwrap();
    let titles = batch
        .column(0)
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    assert_eq!(
        titles.value(0),
        format!("doc-00005-{}", "payload".repeat(4))
    );
    assert_eq!(
        titles.value(1),
        format!("doc-00100-{}", "payload".repeat(3))
    );

    // 2. Projecting `id` (col0) misses retained suffix -> 0 CMO GETs, fetches ONLY col0 range!
    handles.recorded_ranges.lock().unwrap().clear();
    let idx_for_id = Arc::new(short_raw.read_metadata_index().await.unwrap());
    assert!(handles.recorded_ranges.lock().unwrap().is_empty());
    let id_proj = v2_3::projection_from_column_names(short_raw.schema(), &["id"]).unwrap();
    let id_cache = LanceCache::no_cache();
    let id_reader = ProjectedFileReader::try_open_with_metadata_index(
        io,
        path.clone(),
        Some(id_proj),
        Arc::<DecoderPlugins>::default(),
        idx_for_id,
        &id_cache,
        FileReaderOptions::default(),
    )
    .await
    .unwrap();
    let mut id_tasks = id_reader
        .read_tasks(
            ReadBatchParams::Indices(vec![5u32, 100].into()),
            16,
            None,
            FilterExpression::no_filter(),
        )
        .await
        .unwrap();
    let mut id_batches = Vec::new();
    while let Some(task) = id_tasks.next().await {
        id_batches.push(task.task.await.unwrap());
    }
    let id_ranges = handles.recorded_ranges.lock().unwrap().clone();
    let mut meta_fetches = Vec::new();
    for r in &id_ranges {
        assert!(
            !ranges_overlap(r, &cmo_region),
            "projected `id` unexpectedly re-read CMO {r:?}"
        );
        if ranges_overlap(r, &col_meta_region) {
            meta_fetches.push(r.clone());
        }
    }
    assert_eq!(
        meta_fetches,
        vec![col0_pos..(col0_pos + col0_len)],
        "expected lazy loader to fetch ONLY missing col0 metadata range"
    );
    let id_batch =
        arrow_select::concat::concat_batches(&id_batches[0].schema(), &id_batches).unwrap();
    let ids = id_batch
        .column(0)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    assert_eq!(ids.value(0), 10_000 + 5 * 7);
    assert_eq!(ids.value(1), 10_000 + 100 * 7);

    // 3. Eager `read_file_metadata()` on short_raw falls back cleanly to `[A..cmo_end)`.
    handles.recorded_ranges.lock().unwrap().clear();
    let fallback_meta = short_raw.read_file_metadata().await.unwrap();
    assert_eq!(fallback_meta.column_metadatas.len(), 2);
    let cmo_end = short_raw.footer.column_meta_offsets_start + 32;
    assert_eq!(
        handles.recorded_ranges.lock().unwrap().as_slice(),
        &[short_raw.footer.column_meta_start..cmo_end]
    );

    // 4. Tight `RawIoBudget::max_single_io` smaller than `[A..cmo_end)` fails before any GET.
    let full_col_len = (cmo_end - short_raw.footer.column_meta_start) as usize;
    let gbo0_len = short_raw.gbo_table()[0].size as usize;
    let gbo_table_len =
        (file_size - FOOTER_LEN as u64 - short_raw.footer.global_buff_offsets_start) as usize;
    let tight_max = (FOOTER_LEN.max(gbo0_len).max(gbo_table_len)).min(full_col_len - 1);
    assert!(tight_max < full_col_len);
    let tight_budget: Arc<dyn RawIoBudget> = Arc::new(StrictSingleLeaseBudget {
        max_bytes: tight_max,
        active_leases: Arc::new(AtomicUsize::new(0)),
        max_concurrent_leases: Arc::new(AtomicUsize::new(0)),
    });
    let tight_raw = RawSectionReader::open(
        store.clone(),
        path.clone(),
        RawSectionOpenOptions {
            known_file_size: Some(file_size),
            metadata_size_hint: Some(FOOTER_LEN as u64),
            retain_column_metadata: true,
            ..Default::default()
        },
        Some(tight_budget),
    )
    .await
    .unwrap();
    handles.recorded_ranges.lock().unwrap().clear();
    let err = tight_raw.read_file_metadata().await.unwrap_err();
    assert!(
        matches!(err, Error::InvalidInput { .. }),
        "expected InvalidInput for over-budget fallback, got {err:?}"
    );
    assert!(
        handles.recorded_ranges.lock().unwrap().is_empty(),
        "over-budget fallback must fail before issuing any GET"
    );
}

#[tokio::test]
async fn test_cmo_alignment_padding_and_truncated_cmo_rejection() {
    let handles = counting_memory_store().await;
    let store = handles.store;
    let orig_path = Path::from("cmo_padding_base_v2_2.lance");

    let arrow_schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("a", DataType::Int64, false),
        ArrowField::new("b", DataType::Utf8, false),
    ]));
    let lance_schema = Schema::try_from(arrow_schema.as_ref()).unwrap();
    let batch = RecordBatch::try_new(
        arrow_schema,
        vec![
            Arc::new(Int64Array::from(vec![1, 2, 3, 4])) as ArrayRef,
            Arc::new(StringArray::from(vec!["w", "x", "y", "z"])) as ArrayRef,
        ],
    )
    .unwrap();
    let mut writer = v2_2::Writer::try_new(
        store.create(&orig_path).await.unwrap(),
        lance_schema,
        Default::default(),
    )
    .unwrap();
    writer.write_batch(&batch).await.unwrap();
    let tail_idx = writer
        .add_tail_global_buffer(Bytes::from_static(b"tail-payload-check"))
        .unwrap();
    let res = writer.finish_with_metadata_size().await.unwrap();
    let orig_size = res.summary().size_bytes;

    // Capture baseline expected metadata before inserting CMO alignment padding.
    let orig_raw = RawSectionReader::open(
        store.clone(),
        orig_path.clone(),
        RawSectionOpenOptions {
            known_file_size: Some(orig_size),
            metadata_size_hint: Some(orig_size),
            retain_column_metadata: true,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    let expected_meta = orig_raw.read_file_metadata().await.unwrap();
    let expected_index = orig_raw.read_metadata_index().await.unwrap();
    let orig_bytes = store
        .read_range_raw(&orig_path, 0..orig_size)
        .await
        .unwrap();
    let orig_footer = orig_raw.footer;
    assert_eq!(orig_footer.num_columns, 2);

    // 1. Valid CMO alignment padding: insert 64 zero bytes between CMO end and GBO table start.
    let pad_len: usize = 64;
    let gbo_start = orig_footer.global_buff_offsets_start as usize;
    let mut padded_bytes = Vec::with_capacity(orig_bytes.len() + pad_len);
    padded_bytes.extend_from_slice(&orig_bytes[..gbo_start]);
    padded_bytes.extend_from_slice(&vec![0u8; pad_len]);
    padded_bytes.extend_from_slice(&orig_bytes[gbo_start..]);
    let padded_size = padded_bytes.len() as u64;
    let padded_footer_start = padded_bytes.len() - FOOTER_LEN;
    let new_gbo_start = orig_footer.global_buff_offsets_start + pad_len as u64;
    // Footer layout: [col_meta_start: u64][cmo_start: u64][gbo_start: u64][num_gbo: u32][num_cols: u32]...
    padded_bytes[padded_footer_start + 16..padded_footer_start + 24]
        .copy_from_slice(&new_gbo_start.to_le_bytes());

    let padded_path = Path::from("cmo_with_valid_padding_v2_2.lance");
    store.put(&padded_path, &padded_bytes).await.unwrap();

    for retain in [true, false] {
        let padded_raw = RawSectionReader::open(
            store.clone(),
            padded_path.clone(),
            RawSectionOpenOptions {
                known_file_size: Some(padded_size),
                metadata_size_hint: Some(padded_size),
                retain_column_metadata: retain,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        assert_eq!(
            padded_raw
                .retained_global_buffer(tail_idx)
                .unwrap()
                .as_ref(),
            b"tail-payload-check"
        );
        let meta = padded_raw.read_file_metadata().await.unwrap();
        assert_eq!(meta.column_metadatas, expected_meta.column_metadatas);
        let idx = padded_raw.read_metadata_index().await.unwrap();
        assert_eq!(
            idx.column_metadata_offsets,
            expected_index.column_metadata_offsets
        );
    }

    // 2. Truncated CMO (`B + 16 * num_columns > C`): RawSectionReader::open MUST still succeed
    // for raw GBO callers, while read_file_metadata / read_metadata_index MUST reject with
    // CorruptFile BEFORE acquiring any fallback lease or issuing any fallback GET.
    let mut trunc_bytes = orig_bytes.to_vec();
    let trunc_footer_start = trunc_bytes.len() - FOOTER_LEN;
    let bad_cmo_start = orig_footer.column_meta_offsets_start + 8; // only 24 B < 32 B
    trunc_bytes[trunc_footer_start + 8..trunc_footer_start + 16]
        .copy_from_slice(&bad_cmo_start.to_le_bytes());
    let trunc_path = Path::from("cmo_truncated_v2_2.lance");
    store.put(&trunc_path, &trunc_bytes).await.unwrap();

    let lease_calls = Arc::new(AtomicUsize::new(0));
    struct CountingBudget {
        calls: Arc<AtomicUsize>,
    }
    #[async_trait]
    impl RawIoBudget for CountingBudget {
        async fn acquire_io(&self, _bytes: usize) -> Result<Box<dyn Send + Sync>> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Ok(Box::new(()))
        }
        fn max_single_io(&self) -> usize {
            1024 * 1024
        }
    }

    for retain in [true, false] {
        let trunc_raw = RawSectionReader::open(
            store.clone(),
            trunc_path.clone(),
            RawSectionOpenOptions {
                known_file_size: Some(orig_size),
                metadata_size_hint: Some(orig_size),
                retain_column_metadata: retain,
                ..Default::default()
            },
            Some(Arc::new(CountingBudget {
                calls: lease_calls.clone(),
            })),
        )
        .await
        .unwrap();
        assert_eq!(
            trunc_raw.retained_global_buffer(tail_idx).unwrap().as_ref(),
            b"tail-payload-check"
        );

        handles.recorded_ranges.lock().unwrap().clear();
        let leases_before = lease_calls.load(Ordering::SeqCst);
        let meta_err = trunc_raw.read_file_metadata().await.unwrap_err();
        assert!(
            matches!(meta_err, Error::CorruptFile { .. }),
            "expected CorruptFile from read_file_metadata, got {meta_err:?}"
        );
        let idx_err = trunc_raw.read_metadata_index().await.unwrap_err();
        assert!(
            matches!(idx_err, Error::CorruptFile { .. }),
            "expected CorruptFile from read_metadata_index, got {idx_err:?}"
        );
        assert_eq!(
            lease_calls.load(Ordering::SeqCst),
            leases_before,
            "truncated CMO must fail before acquiring any fallback budget lease"
        );
        assert!(
            handles.recorded_ranges.lock().unwrap().is_empty(),
            "truncated CMO must fail before issuing any fallback GET"
        );
    }
}

#[tokio::test]
async fn test_zero_column_metadata_bridge_across_versions_and_padding() {
    let handles = counting_memory_store().await;
    let store = handles.store;
    let empty_schema = Schema::try_from(&ArrowSchema::empty()).unwrap();

    async fn finish_zero_col(
        store: &Arc<Storage>,
        path: &Path,
        version: ConcreteFileVersion,
        schema: Schema,
    ) -> (u64, u64) {
        let obj_writer = store.create(path).await.unwrap();
        match version {
            ConcreteFileVersion::V2_1 => {
                let mut w = v2_1::Writer::try_new(obj_writer, schema, Default::default()).unwrap();
                w.add_tail_global_buffer(Bytes::from_static(b"v21-tail"))
                    .unwrap();
                let r = w.finish_with_metadata_size().await.unwrap();
                (r.summary().size_bytes, r.metadata_size_bytes().get())
            }
            ConcreteFileVersion::V2_2 => {
                let mut w = v2_2::Writer::try_new(obj_writer, schema, Default::default()).unwrap();
                w.add_tail_global_buffer(Bytes::from_static(b"v22-tail"))
                    .unwrap();
                let r = w.finish_with_metadata_size().await.unwrap();
                (r.summary().size_bytes, r.metadata_size_bytes().get())
            }
            ConcreteFileVersion::V2_3 => {
                let mut w = v2_3::Writer::try_new(obj_writer, schema, Default::default()).unwrap();
                w.add_tail_global_buffer(Bytes::from_static(b"v23-tail"))
                    .unwrap();
                let r = w.finish_with_metadata_size().await.unwrap();
                (r.summary().size_bytes, r.metadata_size_bytes().get())
            }
            other => panic!("unexpected version {other:?}"),
        }
    }

    for (version, name) in [
        (ConcreteFileVersion::V2_1, "zero_col_v2_1.lance"),
        (ConcreteFileVersion::V2_2, "zero_col_v2_2.lance"),
        (ConcreteFileVersion::V2_3, "zero_col_v2_3.lance"),
    ] {
        let path = Path::from(name);
        let (file_size, meta_size) =
            finish_zero_col(&store, &path, version, empty_schema.clone()).await;
        for retain in [true, false] {
            let raw = RawSectionReader::open(
                store.clone(),
                path.clone(),
                RawSectionOpenOptions {
                    known_file_size: Some(file_size),
                    metadata_size_hint: Some(meta_size),
                    retain_column_metadata: retain,
                    ..Default::default()
                },
                None,
            )
            .await
            .unwrap();
            assert_eq!(raw.num_columns(), 0);
            assert!(raw.has_full_column_metadata());
            handles.recorded_ranges.lock().unwrap().clear();
            let meta = raw.read_file_metadata().await.unwrap();
            assert_eq!(meta.version, version);
            assert!(meta.column_metadatas.is_empty());
            assert!(meta.column_infos.is_empty());
            let idx = raw.read_metadata_index().await.unwrap();
            assert_eq!(idx.version, version);
            assert_eq!(idx.num_columns(), 0);
            assert!(idx.column_metadata_offsets.is_empty());
            assert!(idx.retained_column_metadata.is_none());
            assert!(
                handles.recorded_ranges.lock().unwrap().is_empty(),
                "zero-column bridge must issue 0 GETs"
            );
        }
    }

    // Zero-column file with `A < B == C` (non-empty region between A and B, 0 columns):
    // must skip `[A, B)` copy/GET/lease completely.
    let v22_path = Path::from("zero_col_v2_2.lance");
    let v22_size = store.size(&v22_path).await.unwrap();
    let mut padded_zero = store
        .read_range_raw(&v22_path, 0..v22_size)
        .await
        .unwrap()
        .to_vec();
    let footer_start = padded_zero.len() - FOOTER_LEN;
    let orig_footer =
        FileReader::decode_footer(&Bytes::copy_from_slice(&padded_zero[footer_start..])).unwrap();
    assert_eq!(orig_footer.num_columns, 0);
    let raw_check = RawSectionReader::open(
        store.clone(),
        v22_path.clone(),
        RawSectionOpenOptions {
            known_file_size: Some(v22_size),
            metadata_size_hint: Some(v22_size),
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    let gbo0_end = raw_check.gbo_table()[0].position + raw_check.gbo_table()[0].size;
    let shifted_a = orig_footer
        .column_meta_start
        .saturating_sub(4)
        .max(gbo0_end);
    assert!(shifted_a < orig_footer.column_meta_offsets_start);
    padded_zero[footer_start..footer_start + 8].copy_from_slice(&shifted_a.to_le_bytes());
    let a_lt_b_path = Path::from("zero_col_a_lt_b_v2_2.lance");
    store.put(&a_lt_b_path, &padded_zero).await.unwrap();

    let raw_zero = RawSectionReader::open(
        store.clone(),
        a_lt_b_path,
        RawSectionOpenOptions {
            known_file_size: Some(v22_size),
            metadata_size_hint: Some(FOOTER_LEN as u64),
            retain_column_metadata: true,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    assert_eq!(raw_zero.num_columns(), 0);
    assert!(raw_zero.has_full_column_metadata());
    handles.recorded_ranges.lock().unwrap().clear();
    let meta = raw_zero.read_file_metadata().await.unwrap();
    assert!(meta.column_metadatas.is_empty());
    let idx = raw_zero.read_metadata_index().await.unwrap();
    assert!(idx.column_metadata_offsets.is_empty());
    assert!(idx.retained_column_metadata.is_none());
    assert!(handles.recorded_ranges.lock().unwrap().is_empty());
}

#[tokio::test]
async fn test_default_no_retain_and_clear_retained_column_metadata() {
    let handles = counting_memory_store().await;
    let store = handles.store;
    let path = Path::from("default_no_retain_and_clear.lance");
    let (file_size, meta_size, _slab_idx, tail_idx, _slab, tail_dir) =
        write_mixed_v2_3_fullzip_file(&store, &path, 4, 16).await;

    // 1. Default `retain_column_metadata: false`: retains 0 column metadata bytes and falls
    // back to `[A..cmo_end)` / `[B..cmo_end)`.
    let raw_default = RawSectionReader::open(
        store.clone(),
        path.clone(),
        RawSectionOpenOptions {
            known_file_size: Some(file_size),
            metadata_size_hint: Some(meta_size),
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    assert_eq!(raw_default.num_columns(), 2);
    assert!(!raw_default.has_full_column_metadata());
    let cmo_end = raw_default.footer.column_meta_offsets_start + 32;

    handles.recorded_ranges.lock().unwrap().clear();
    let meta = raw_default.read_file_metadata().await.unwrap();
    assert_eq!(meta.column_metadatas.len(), 2);
    assert_eq!(
        handles.recorded_ranges.lock().unwrap().as_slice(),
        &[raw_default.footer.column_meta_start..cmo_end]
    );

    handles.recorded_ranges.lock().unwrap().clear();
    let idx = raw_default.read_metadata_index().await.unwrap();
    assert_eq!(idx.num_columns(), 2);
    assert!(idx.retained_column_metadata.is_none());
    assert_eq!(
        handles.recorded_ranges.lock().unwrap().as_slice(),
        &[raw_default.footer.column_meta_offsets_start..cmo_end]
    );

    // 2. Opt-in `retain_column_metadata: true` followed by `clear_retained_column_metadata()`.
    let mut raw_retained = RawSectionReader::open(
        store.clone(),
        path.clone(),
        RawSectionOpenOptions {
            known_file_size: Some(file_size),
            metadata_size_hint: Some(meta_size),
            retain_column_metadata: true,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    assert!(raw_retained.has_full_column_metadata());
    handles.recorded_ranges.lock().unwrap().clear();
    let _ = raw_retained.read_file_metadata().await.unwrap();
    assert!(handles.recorded_ranges.lock().unwrap().is_empty());

    raw_retained.clear_retained_column_metadata();
    assert!(!raw_retained.has_full_column_metadata());
    // Tail global buffers remain intact after clearing column metadata.
    assert_eq!(
        raw_retained
            .retained_global_buffer(tail_idx)
            .unwrap()
            .as_ref(),
        tail_dir.as_slice()
    );
    handles.recorded_ranges.lock().unwrap().clear();
    let idx_after_clear = raw_retained.read_metadata_index().await.unwrap();
    assert!(idx_after_clear.retained_column_metadata.is_none());
    assert_eq!(
        handles.recorded_ranges.lock().unwrap().as_slice(),
        &[raw_retained.footer.column_meta_offsets_start..cmo_end]
    );
}
