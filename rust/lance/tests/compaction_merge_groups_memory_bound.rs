// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Regression test: compaction planning over many `IVF_FLAT` / `IVF_SQ` vector
//! index segments must keep peak extra heap allocation bounded as segment count
//! scales (`N = 4, 16, 32`) for both compatible (`K = 1`) and distinct (`K = N`)
//! models, rather than retaining every segment's centroids/handles at once.
//!
//! Uses a dedicated process-global `CountingAllocator` so peak heap growth is
//! measured directly without interference from sibling tests.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::Arc;
use std::sync::atomic::{AtomicIsize, Ordering};

use arrow_array::types::{Float32Type, Int32Type};
use arrow_array::{FixedSizeListArray, Float32Array};
use lance::Dataset;
use lance::dataset::builder::DatasetBuilder;
use lance::dataset::index::DatasetIndexRemapperOptions;
use lance::dataset::optimize::{CompactionOptions, CompactionPlanner, DefaultCompactionPlanner};
use lance::dataset::{ReadParams, WriteParams};
use lance::index::vector::VectorIndexParams;
use lance::index::{CreateIndexBuilder, DatasetIndexExt};
use lance::session::Session;
use lance_arrow::FixedSizeListArrayExt;
use lance_core::utils::tempfile::TempStrDir;
use lance_datagen::{BatchCount, Dimension, RowCount};
use lance_index::IndexType;
use lance_index::vector::ivf::IvfBuildParams;
use lance_index::vector::sq::builder::SQBuildParams;
use lance_io::object_store::ObjectStoreParams;
use lance_linalg::distance::DistanceType;
use roaring::RoaringBitmap;
use uuid::Uuid;

struct CountingAllocator;

static LIVE_BYTES: AtomicIsize = AtomicIsize::new(0);
static PEAK_BYTES_SEEN: AtomicIsize = AtomicIsize::new(0);

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let live = LIVE_BYTES.fetch_add(layout.size() as isize, Ordering::Relaxed)
            + layout.size() as isize;
        PEAK_BYTES_SEEN.fetch_max(live, Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE_BYTES.fetch_sub(layout.size() as isize, Ordering::Relaxed);
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

const MIB: isize = 1024 * 1024;
/// 256 partitions * 2048 dim * 4 bytes = 2 MiB raw centroids per segment.
/// At N = 32 segments, retaining all segments simultaneously requires >= 64 MiB
/// of centroid buffers alone (plus FileReader/schema overhead).
const DIM: u32 = 2048;
const PARTITIONS: usize = 256;
/// Peak extra heap bound during compaction planning with `io_parallelism = 1`
/// and 0-byte caches: bounded to O(1) segments regardless of N.
const MAX_ALLOWED_GROWTH_BYTES: isize = 24 * MIB;

async fn measure_heap_growth<T>(fut: impl std::future::Future<Output = T>) -> (T, isize) {
    let live_before = LIVE_BYTES.load(Ordering::Relaxed);
    PEAK_BYTES_SEEN.store(live_before, Ordering::Relaxed);
    let result = fut.await;
    let peak_growth = PEAK_BYTES_SEEN.load(Ordering::Relaxed) - live_before;
    (result, peak_growth)
}

fn make_centroids(seed: f32) -> FixedSizeListArray {
    let values = (0..PARTITIONS * DIM as usize)
        .map(|i| seed + (i % 31) as f32 * 0.01)
        .collect::<Vec<f32>>();
    FixedSizeListArray::try_new_from_values(Float32Array::from(values), DIM as i32).unwrap()
}

async fn build_dataset_with_segments(
    num_segments: usize,
    distinct_models: bool,
    is_sq: bool,
) -> (TempStrDir, String) {
    let test_dir = TempStrDir::default();
    let uri = test_dir.as_str().to_string();
    let reader = lance_datagen::gen_batch()
        .col("id", lance_datagen::array::step::<Int32Type>())
        .col(
            "vec",
            lance_datagen::array::rand_vec::<Float32Type>(Dimension::from(DIM)),
        )
        .into_reader_rows(RowCount::from(1), BatchCount::from(num_segments as u32));
    let mut dataset = Dataset::write(
        reader,
        &uri,
        Some(WriteParams {
            max_rows_per_file: 1,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let build_template = |seed: f32| {
        let ivf =
            IvfBuildParams::try_with_centroids(PARTITIONS, Arc::new(make_centroids(seed))).unwrap();
        if is_sq {
            VectorIndexParams::with_ivf_sq_params(DistanceType::L2, ivf, SQBuildParams::default())
        } else {
            VectorIndexParams::with_ivf_flat_params(DistanceType::L2, ivf)
        }
    };

    let mut segments = Vec::with_capacity(num_segments);
    if distinct_models {
        for idx in 0..num_segments {
            let params = build_template((idx + 1) as f32);
            let mut seg =
                CreateIndexBuilder::new(&mut dataset, &["vec"], IndexType::Vector, &params)
                    .name("vec_idx".to_string())
                    .execute_uncommitted()
                    .await
                    .unwrap();
            seg.fragment_bitmap = Some(RoaringBitmap::from_iter([idx as u32]));
            segments.push(seg);
        }
    } else {
        let params = build_template(1.0);
        let tmpl = CreateIndexBuilder::new(&mut dataset, &["vec"], IndexType::Vector, &params)
            .name("vec_idx".to_string())
            .execute_uncommitted()
            .await
            .unwrap();
        for idx in 0..num_segments {
            let mut seg = tmpl.clone();
            seg.uuid = Uuid::new_v4();
            seg.fragment_bitmap = Some(RoaringBitmap::from_iter([idx as u32]));
            let store = dataset.object_store(None).await.unwrap();
            for file in tmpl.files.as_ref().unwrap() {
                store
                    .copy(
                        &dataset
                            .indices_dir()
                            .join(tmpl.uuid.to_string())
                            .join(file.path.as_str()),
                        &dataset
                            .indices_dir()
                            .join(seg.uuid.to_string())
                            .join(file.path.as_str()),
                    )
                    .await
                    .unwrap();
            }
            segments.push(seg);
        }
    }

    dataset
        .commit_existing_index_segments("vec_idx", "vec", segments)
        .await
        .unwrap();
    (test_dir, uri)
}

async fn run_planning_case(num_segments: usize, distinct_models: bool, is_sq: bool) -> isize {
    let (_dir, uri) = build_dataset_with_segments(num_segments, distinct_models, is_sq).await;
    let session = Arc::new(Session::new(0, 0, Default::default()));
    let store_params = ObjectStoreParams {
        io_parallelism: Some(1),
        ..Default::default()
    };
    let dataset = DatasetBuilder::from_uri(&uri)
        .with_session(session)
        .with_read_params(ReadParams {
            store_options: Some(store_params),
            ..Default::default()
        })
        .load()
        .await
        .unwrap();

    let options = CompactionOptions {
        target_rows_per_fragment: 10_000,
        ..Default::default()
    };
    let (plan, peak_growth) = measure_heap_growth(async {
        DefaultCompactionPlanner::new(options)
            .unwrap()
            .with_index_remapper(&DatasetIndexRemapperOptions::default())
            .plan(&dataset)
            .await
            .unwrap()
    })
    .await;

    if distinct_models {
        assert!(
            plan.tasks.iter().all(|task| task.fragments.len() <= 1),
            "distinct models must not cross physical segment boundaries (N={num_segments}, is_sq={is_sq})"
        );
    } else {
        assert_eq!(
            plan.num_tasks(),
            1,
            "compatible segments must coalesce into 1 compaction task (N={num_segments}, is_sq={is_sq})"
        );
        assert_eq!(
            plan.tasks[0].fragments.len(),
            num_segments,
            "compatible segments must cross all {num_segments} physical segment boundaries (is_sq={is_sq})"
        );
    }

    assert!(
        peak_growth < MAX_ALLOWED_GROWTH_BYTES,
        "compaction planning peak heap growth exceeded O(1) bound: {:.2} MiB >= {:.2} MiB \
         (N={num_segments}, distinct={distinct_models}, is_sq={is_sq})",
        peak_growth as f64 / MIB as f64,
        MAX_ALLOWED_GROWTH_BYTES as f64 / MIB as f64,
    );
    peak_growth
}

#[tokio::test(flavor = "current_thread")]
async fn test_compaction_merge_groups_memory_stays_bounded_with_segment_count() {
    for is_sq in [false, true] {
        for distinct_models in [false, true] {
            let mut peaks = Vec::new();
            for n in [4usize, 16, 32] {
                let peak = run_planning_case(n, distinct_models, is_sq).await;
                peaks.push((n, peak));
            }
            // Peak at N=32 must stay flat (well below 2x the N=4 peak + 8 MiB headroom),
            // proving O(1) retention rather than O(N) scaling across 8x more segments.
            let peak_4 = peaks[0].1.max(0);
            let peak_32 = peaks[2].1.max(0);
            assert!(
                peak_32 <= peak_4.saturating_mul(2) + 8 * MIB,
                "peak heap scaled super-constantly from N=4 ({:.2} MiB) to N=32 ({:.2} MiB) \
                 for is_sq={is_sq}, distinct={distinct_models}",
                peak_4 as f64 / MIB as f64,
                peak_32 as f64 / MIB as f64,
            );
        }
    }
}
