// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Counting-allocator O(1) planning memory scaling regression test for H2
//! (`unsplit_index_needs_rewrite`, `plan_split_vector_index`, and
//! `consolidate::plan_selection`).
//!
//! Builds multi-segment vector indices with large centroids (`DIM = 512`,
//! `num_partitions = 128` -> `256 KiB` centroids/segment) and asserts that
//! planning peak live heap bytes remain bounded (O(1) handles, not O(N)) as
//! segment count grows from 4 -> 16 -> 32 under 0-capacity caches and
//! `io_parallelism = 1`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use arrow_array::{
    Array, FixedSizeListArray, RecordBatch, RecordBatchIterator, types::Float32Type,
};
use arrow_schema::{DataType, Field, Schema as ArrowSchema};
use bytes::Bytes;
use lance::dataset::{CommitBuilder, Dataset, WriteMode, WriteParams, builder::DatasetBuilder};
use lance::index::{DatasetIndexExt, optimize::plan_optimize_indices, vector::VectorIndexParams};
use lance::session::Session;
use lance_arrow::FixedSizeListArrayExt;
use lance_core::utils::tempfile::TempStrDir;
use lance_file::writer::FileWriterOptions;
use lance_index::{
    INDEX_AUXILIARY_FILE_NAME, IndexType,
    optimize::OptimizeOptions,
    pb,
    vector::{
        DISTANCE_TYPE_KEY,
        bq::{RQBuildParams, RQRotationType},
        ivf::{IvfBuildParams, storage::IVF_METADATA_KEY},
        pq::storage::ProductQuantizationMetadata,
        storage::STORAGE_METADATA_KEY,
    },
};
use lance_io::object_store::ObjectStore;
use lance_linalg::distance::MetricType;
use lance_table::transaction::{Operation, Transaction};
use lance_testing::datagen::generate_random_array_with_seed;
use object_store::path::Path as ObjectPath;
use prost::Message;
use serial_test::serial;

struct CountingAllocator;

static LIVE_BYTES: AtomicUsize = AtomicUsize::new(0);
static PEAK_BYTES: AtomicUsize = AtomicUsize::new(0);

#[global_allocator]
static ALLOC: CountingAllocator = CountingAllocator;

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            let live = LIVE_BYTES.fetch_add(layout.size(), Ordering::Relaxed) + layout.size();
            PEAK_BYTES.fetch_max(live, Ordering::Relaxed);
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE_BYTES.fetch_sub(layout.size(), Ordering::Relaxed);
        unsafe { System.dealloc(ptr, layout) };
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let new_ptr = unsafe { System.realloc(ptr, layout, new_size) };
        if !new_ptr.is_null() {
            if new_size >= layout.size() {
                let delta = new_size - layout.size();
                let live = LIVE_BYTES.fetch_add(delta, Ordering::Relaxed) + delta;
                PEAK_BYTES.fetch_max(live, Ordering::Relaxed);
            } else {
                LIVE_BYTES.fetch_sub(layout.size() - new_size, Ordering::Relaxed);
            }
        }
        new_ptr
    }
}

fn reset_peak_to_live() -> usize {
    let live = LIVE_BYTES.load(Ordering::SeqCst);
    PEAK_BYTES.store(live, Ordering::SeqCst);
    live
}

fn peak_delta_since(baseline: usize) -> usize {
    PEAK_BYTES.load(Ordering::SeqCst).saturating_sub(baseline)
}

async fn build_multi_segment_dataset(
    dir: &str,
    num_segments: usize,
    rows_per_segment: usize,
    dim: usize,
    num_partitions: usize,
) -> (u64, u64) {
    let make_batch = |seed: u8| {
        let values =
            generate_random_array_with_seed::<Float32Type>(rows_per_segment * dim, [seed; 32]);
        let fsl = FixedSizeListArray::try_new_from_values(values, dim as i32).unwrap();
        let schema = Arc::new(ArrowSchema::new(vec![Field::new(
            "vector",
            fsl.data_type().clone(),
            false,
        )]));
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(fsl)]).unwrap();
        RecordBatchIterator::new(vec![Ok(batch)], schema)
    };

    let mut ds = Dataset::write(
        make_batch(1),
        dir,
        Some(WriteParams {
            max_rows_per_file: rows_per_segment,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let params = VectorIndexParams::with_ivf_rq_params(
        MetricType::L2,
        IvfBuildParams::new(num_partitions),
        RQBuildParams {
            num_bits: 4,
            rotation_type: RQRotationType::Fast,
            rotation: None,
        },
    );
    ds.create_index(
        &["vector"],
        IndexType::Vector,
        Some("vec_idx".to_string()),
        &params,
        true,
    )
    .await
    .unwrap();

    for i in 1..num_segments {
        ds.append(
            make_batch((i + 1) as u8),
            Some(WriteParams {
                mode: WriteMode::Append,
                max_rows_per_file: rows_per_segment,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        ds.optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();
    }
    let steady_version = ds.manifest.version;

    // Add one unindexed fragment for split-append planning.
    ds.append(
        make_batch(200),
        Some(WriteParams {
            mode: WriteMode::Append,
            max_rows_per_file: rows_per_segment,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    (steady_version, ds.manifest.version)
}

#[tokio::test(flavor = "current_thread")]
#[serial]
async fn test_vector_optimize_and_consolidate_planning_memory_is_o1() {
    // 512d * 256 partitions * 4B = 512 KiB centroids per segment.
    // Across 24 segments, retaining all centroids simultaneously costs >= 12 MiB
    // (plus resident columns & reader overhead). Descriptor-based planning keeps
    // peak planning allocation flat across 4 vs 24 segments.
    let dim = 512;
    let num_partitions = 256;
    let rows_per_segment = 256;

    let mut unsplit_peaks = Vec::new();
    let mut split_peaks = Vec::new();
    let mut consolidate_peaks = Vec::new();

    for num_segments in [4usize, 16, 24] {
        let dir = TempStrDir::default();
        let (steady_ver, unindexed_ver) =
            build_multi_segment_dataset(&dir, num_segments, rows_per_segment, dim, num_partitions)
                .await;

        let open_cold = |ver: u64| {
            let uri = dir.to_string();
            async move {
                DatasetBuilder::from_uri(&uri)
                    .with_version(ver)
                    .with_session(Arc::new(Session::new(0, 0, Default::default())))
                    .load()
                    .await
                    .unwrap()
            }
        };

        // 1) Unsplit steady-state planning (`unsplit_index_needs_rewrite`).
        let ds_steady = open_cold(steady_ver).await;
        let base = reset_peak_to_live();
        let _plan = plan_optimize_indices(&ds_steady, &OptimizeOptions::default())
            .await
            .unwrap();
        let unsplit_delta = peak_delta_since(base);
        drop(ds_steady);

        // 2) Split planning with absorb (`plan_split_vector_index`).
        let ds_unindexed = open_cold(unindexed_ver).await;
        let base = reset_peak_to_live();
        let _plan = plan_optimize_indices(
            &ds_unindexed,
            &OptimizeOptions::merge(num_segments).max_rows_per_segment(Some(512)),
        )
        .await
        .unwrap();
        let split_delta = peak_delta_since(base);
        drop(ds_unindexed);

        // 3) Consolidation planning (`consolidate::plan_selection`).
        let ds_consolidate = open_cold(steady_ver).await;
        let base = reset_peak_to_live();
        let _plan = plan_optimize_indices(&ds_consolidate, &OptimizeOptions::consolidate(100_000))
            .await
            .unwrap();
        let consolidate_delta = peak_delta_since(base);
        drop(ds_consolidate);

        unsplit_peaks.push(unsplit_delta);
        split_peaks.push(split_delta);
        consolidate_peaks.push(consolidate_delta);
    }

    // 24 segments has 6x as many segments as 4 segments (12 MiB of centroids alone),
    // yet descriptor planning peak heap must stay well below linear 6x growth and
    // below 8 MiB absolute.
    let cap_bytes = 8 * 1024 * 1024;
    assert!(
        unsplit_peaks[2] < cap_bytes,
        "unsplit planning peak grew too large: {:?}",
        unsplit_peaks
    );
    assert!(
        split_peaks[2] < cap_bytes,
        "split planning peak grew too large: {:?}",
        split_peaks
    );
    assert!(
        consolidate_peaks[2] < cap_bytes,
        "consolidate planning peak grew too large: {:?}",
        consolidate_peaks
    );
}

async fn build_inline_pq_in_schema_dataset(
    dir: &str,
    num_segments: usize,
    rows_per_segment: usize,
    dim: usize,
    num_partitions: usize,
    num_sub_vectors: usize,
) -> (u64, u64) {
    let make_batch = |seed: u8| {
        let values =
            generate_random_array_with_seed::<Float32Type>(rows_per_segment * dim, [seed; 32]);
        let fsl = FixedSizeListArray::try_new_from_values(values, dim as i32).unwrap();
        let schema = Arc::new(ArrowSchema::new(vec![Field::new(
            "vector",
            fsl.data_type().clone(),
            false,
        )]));
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(fsl)]).unwrap();
        RecordBatchIterator::new(vec![Ok(batch)], schema)
    };

    let mut ds = Dataset::write(
        make_batch(1),
        dir,
        Some(WriteParams {
            max_rows_per_file: rows_per_segment,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let params = VectorIndexParams::ivf_pq(num_partitions, 8, num_sub_vectors, MetricType::L2, 1);
    ds.create_index(
        &["vector"],
        IndexType::Vector,
        Some("pq_idx".to_string()),
        &params,
        true,
    )
    .await
    .unwrap();

    for i in 1..num_segments {
        ds.append(
            make_batch((i + 1) as u8),
            Some(WriteParams {
                mode: WriteMode::Append,
                max_rows_per_file: rows_per_segment,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        ds.optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();
    }

    // Rewrite every segment's `auxiliary.idx` into legacy `pq_in_schema` format
    // (`codebook_position = 0`, inline `codebook_tensor` in `STORAGE_METADATA_KEY`)
    // and clear `IndexMetadata.files` so cached file sizes reflect the rewritten
    // legacy files.
    let codebook_values = generate_random_array_with_seed::<Float32Type>(256 * dim, [99; 32]);
    let codebook_fsl =
        FixedSizeListArray::try_new_from_values(codebook_values, dim as i32).unwrap();
    let inline_bytes = pb::Tensor::try_from(&codebook_fsl).unwrap().encode_to_vec();
    let inline_pq_meta = ProductQuantizationMetadata {
        codebook_position: 0,
        nbits: 8,
        num_sub_vectors,
        dimension: dim,
        codebook: None,
        codebook_tensor: inline_bytes,
        transposed: true,
    };
    let storage_meta_json =
        serde_json::to_string(&vec![serde_json::to_string(&inline_pq_meta).unwrap()]).unwrap();
    let ivf_buf = Bytes::from(
        pb::Ivf {
            offsets: vec![0; num_partitions],
            lengths: vec![0; num_partitions],
            ..Default::default()
        }
        .encode_to_vec(),
    );

    let store = ObjectStore::local();
    let old_indices: Vec<_> = ds.load_indices().await.unwrap().to_vec();
    assert_eq!(old_indices.len(), num_segments);
    let mut new_indices = Vec::with_capacity(num_segments);
    for seg in &old_indices {
        let aux_fs_path = std::path::Path::new(dir)
            .join("_indices")
            .join(seg.uuid.to_string())
            .join(INDEX_AUXILIARY_FILE_NAME);
        let aux_path = ObjectPath::from_filesystem_path(&aux_fs_path).unwrap();
        let mut aux_kv = HashMap::new();
        aux_kv.insert(DISTANCE_TYPE_KEY.to_string(), "l2".to_string());
        aux_kv.insert(IVF_METADATA_KEY.to_string(), "1".to_string());
        aux_kv.insert(STORAGE_METADATA_KEY.to_string(), storage_meta_json.clone());
        let aux_schema = lance_core::datatypes::Schema::try_from(
            &ArrowSchema::new(vec![Field::new("_rowid", DataType::UInt64, true)])
                .with_metadata(aux_kv),
        )
        .unwrap();
        let aux_out = store.create(&aux_path).await.unwrap();
        let mut aux_writer = lance_file::versions::v2_0::create_writer(
            aux_out,
            aux_schema,
            FileWriterOptions::default(),
        )
        .unwrap();
        aux_writer.add_global_buffer(ivf_buf.clone()).await.unwrap();
        aux_writer.finish().await.unwrap();

        let mut legacy_seg = seg.clone();
        legacy_seg.files = None;
        new_indices.push(legacy_seg);
    }

    let tx = Transaction::new(
        ds.manifest.version,
        Operation::CreateIndex {
            new_indices,
            removed_indices: old_indices,
        },
        None,
    );
    let mut ds = CommitBuilder::new(Arc::new(ds)).execute(tx).await.unwrap();
    let steady_version = ds.manifest.version;

    // Append one unindexed fragment for split-append planning.
    ds.append(
        make_batch(201),
        Some(WriteParams {
            mode: WriteMode::Append,
            max_rows_per_file: rows_per_segment,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    (steady_version, ds.manifest.version)
}

#[tokio::test(flavor = "current_thread")]
#[serial]
async fn test_inline_pq_in_schema_planning_memory_is_o1() {
    // 512d * 256 centroids * 4B = 512 KiB inline PQ codebook per segment.
    // Across 24 segments, retaining inline codebooks across all descriptors
    // costs >= 12 MiB of codebook bytes alone. Deferring inline schema reads
    // keeps peak planning heap flat across 4 vs 24 segments.
    let dim = 512;
    let num_partitions = 8;
    let num_sub_vectors = 64;
    let rows_per_segment = 260;

    let mut unsplit_peaks = Vec::new();
    let mut split_peaks = Vec::new();
    let mut consolidate_peaks = Vec::new();

    for num_segments in [4usize, 24] {
        let dir = TempStrDir::default();
        let (steady_ver, unindexed_ver) = build_inline_pq_in_schema_dataset(
            &dir,
            num_segments,
            rows_per_segment,
            dim,
            num_partitions,
            num_sub_vectors,
        )
        .await;

        let open_cold = |ver: u64| {
            let uri = dir.to_string();
            async move {
                DatasetBuilder::from_uri(&uri)
                    .with_version(ver)
                    .with_session(Arc::new(Session::new(0, 0, Default::default())))
                    .load()
                    .await
                    .unwrap()
            }
        };

        // 1) Unsplit steady-state planning (`unsplit_index_needs_rewrite`).
        let ds_steady = open_cold(steady_ver).await;
        let base = reset_peak_to_live();
        let _plan = plan_optimize_indices(&ds_steady, &OptimizeOptions::default())
            .await
            .unwrap();
        let unsplit_delta = peak_delta_since(base);
        drop(ds_steady);

        // 2) Split planning with absorb (`plan_split_vector_index`).
        let ds_unindexed = open_cold(unindexed_ver).await;
        let base = reset_peak_to_live();
        let _plan = plan_optimize_indices(
            &ds_unindexed,
            &OptimizeOptions::merge(num_segments).max_rows_per_segment(Some(520)),
        )
        .await
        .unwrap();
        let split_delta = peak_delta_since(base);
        drop(ds_unindexed);

        // 3) Consolidation planning (`consolidate::plan_selection`).
        let ds_consolidate = open_cold(steady_ver).await;
        let base = reset_peak_to_live();
        let _plan = plan_optimize_indices(&ds_consolidate, &OptimizeOptions::consolidate(100_000))
            .await
            .unwrap();
        let consolidate_delta = peak_delta_since(base);
        drop(ds_consolidate);

        unsplit_peaks.push(unsplit_delta);
        split_peaks.push(split_delta);
        consolidate_peaks.push(consolidate_delta);
    }

    // 24 segments * 512 KiB = 12 MiB of inline codebooks. Deferred reading
    // keeps peak live heap well below 10 MiB and prevents linear growth from 4
    // to 24 segments (< 3 MiB growth across +20 segments = +10 MiB codebooks).
    let cap_bytes = 10 * 1024 * 1024;
    let max_growth = 3 * 1024 * 1024;
    assert!(
        unsplit_peaks[1] < cap_bytes
            && unsplit_peaks[1].saturating_sub(unsplit_peaks[0]) < max_growth,
        "inline pq_in_schema unsplit planning peak grew too large: {:?}",
        unsplit_peaks
    );
    assert!(
        split_peaks[1] < cap_bytes && split_peaks[1].saturating_sub(split_peaks[0]) < max_growth,
        "inline pq_in_schema split planning peak grew too large: {:?}",
        split_peaks
    );
    assert!(
        consolidate_peaks[1] < cap_bytes
            && consolidate_peaks[1].saturating_sub(consolidate_peaks[0]) < max_growth,
        "inline pq_in_schema consolidate planning peak grew too large: {:?}",
        consolidate_peaks
    );
}
