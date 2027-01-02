// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Regression tests for lightweight vector segment compatibility probing during
//! `commit_existing_index_segments` and `validate_committed_vector_segments`.

use std::collections::HashMap;
use std::num::NonZeroU64;
use std::sync::Arc;

use arrow_array::{
    FixedSizeListArray, Float32Array, Int32Array, RecordBatch, RecordBatchIterator, UInt8Array,
};
use arrow_schema::{DataType, Field, Schema};
use bytes::Bytes;
use futures::TryStreamExt;
use lance_arrow::FixedSizeListArrayExt;
use lance_core::{Error, utils::tempfile::TempStrDir};
use lance_file::{
    reader::{FOOTER_LEN, FileReader, FileReaderOptions},
    versions,
    writer::FileWriterOptions,
};
use lance_index::{
    INDEX_AUXILIARY_FILE_NAME, INDEX_FILE_NAME, IndexType, pb,
    vector::{
        bq::{RQBuildParams, RQRotationType},
        flat::index::FlatIndex,
        hnsw::builder::HnswBuildParams,
        ivf::IvfBuildParams,
        pq::builder::PQBuildParams,
        sq::builder::SQBuildParams,
        storage::STORAGE_METADATA_KEY,
        v3::subindex::IvfSubIndex,
    },
};
use lance_io::{
    scheduler::{ScanScheduler, SchedulerConfig},
    utils::CachedFileSize,
};
use lance_linalg::distance::DistanceType;
use lance_table::{
    format::{Fragment, IndexMetadata},
    transaction::RewriteGroup,
};
use prost::Message;
use rstest::rstest;
use uuid::Uuid;

use super::support::segment_from_metadata;
use crate::{
    Dataset,
    dataset::{
        CommitBuilder, WriteParams,
        builder::DatasetBuilder,
        transaction::{Operation, Transaction},
    },
    index::{
        DatasetIndexExt,
        frag_reuse::{frag_reuse_entry_appending, with_compatibility_fri_plan_builds},
        frag_reuse_reader::tests::prepare_partition,
        lifecycle::decide_segment_commit,
        loading::IvfIndexStateCacheKey,
        vector::{VectorIndexParams, ivf::compatibility::with_compatibility_open_stats},
    },
    session::{ResidentColumnsSetting, Session},
    utils::test::copy_test_data_to_tmp,
};

/// Commit a real v1 tagged-FRI rewrite partitioning `source_ids` into two
/// destination fragments numbered from `dest_base_id`.
async fn commit_tagged_partition(
    mut dataset: Dataset,
    source_ids: &[u64],
    dest_base_id: u64,
) -> (Dataset, Vec<u32>) {
    dataset
        .apply_commit(
            Transaction::new(
                dataset.manifest.version,
                Operation::ReserveFragments { num_fragments: 20 },
                None,
            ),
            &Default::default(),
            &Default::default(),
        )
        .await
        .unwrap();
    let old_fragments: Vec<Fragment> = source_ids
        .iter()
        .map(|id| {
            dataset
                .fragments()
                .iter()
                .find(|f| f.id == *id)
                .unwrap()
                .clone()
        })
        .collect();
    let (transition, destinations) = prepare_partition(&dataset, source_ids, dest_base_id).await;
    let dest_ids: Vec<u32> = destinations.iter().map(|f| f.id as u32).collect();
    let read_version = dataset.manifest.version;
    let frag_reuse_index = Some(
        frag_reuse_entry_appending(&dataset, vec![transition])
            .await
            .unwrap(),
    );
    let rewritten = CommitBuilder::new(Arc::new(dataset))
        .execute(Transaction::new(
            read_version,
            Operation::Rewrite {
                groups: vec![RewriteGroup {
                    old_fragments,
                    new_fragments: destinations,
                }],
                rewritten_indices: vec![],
                frag_reuse_index,
            },
            None,
        ))
        .await
        .unwrap();
    (rewritten, dest_ids)
}

async fn write_float_vector_dataset(
    uri: &str,
    dim: i32,
    num_fragments: usize,
    rows_per_fragment: usize,
    enable_stable_row_ids: bool,
    session: Option<Arc<Session>>,
) -> Dataset {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new(
            "vector",
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), dim),
            false,
        ),
    ]));
    let batches = (0..num_fragments)
        .map(|frag| {
            let start_id = (frag * rows_per_fragment) as i32;
            let values: Vec<f32> = (0..rows_per_fragment * dim as usize)
                .map(|i| {
                    let row = i / dim as usize;
                    let col = i % dim as usize;
                    ((frag * 100 + row * 7 + col * 13) % 97) as f32 * 0.01 + 0.05
                })
                .collect();
            let fsl =
                FixedSizeListArray::try_new_from_values(Float32Array::from(values), dim).unwrap();
            RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int32Array::from_iter_values(
                        start_id..start_id + rows_per_fragment as i32,
                    )),
                    Arc::new(fsl),
                ],
            )
            .unwrap()
        })
        .collect::<Vec<_>>();
    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema);
    Dataset::write(
        reader,
        uri,
        Some(WriteParams {
            max_rows_per_file: rows_per_fragment,
            max_rows_per_group: rows_per_fragment,
            enable_stable_row_ids,
            session,
            ..Default::default()
        }),
    )
    .await
    .unwrap()
}

async fn write_binary_vector_dataset(
    uri: &str,
    dim_bytes: i32,
    num_fragments: usize,
    rows_per_fragment: usize,
    session: Option<Arc<Session>>,
) -> Dataset {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new(
            "vector",
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::UInt8, true)),
                dim_bytes,
            ),
            false,
        ),
    ]));
    let batches = (0..num_fragments)
        .map(|frag| {
            let start_id = (frag * rows_per_fragment) as i32;
            let values: Vec<u8> = (0..rows_per_fragment * dim_bytes as usize)
                .map(|i| ((frag * 31 + i * 17) % 251) as u8)
                .collect();
            let fsl = FixedSizeListArray::try_new_from_values(UInt8Array::from(values), dim_bytes)
                .unwrap();
            RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int32Array::from_iter_values(
                        start_id..start_id + rows_per_fragment as i32,
                    )),
                    Arc::new(fsl),
                ],
            )
            .unwrap()
        })
        .collect::<Vec<_>>();
    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema);
    Dataset::write(
        reader,
        uri,
        Some(WriteParams {
            max_rows_per_file: rows_per_fragment,
            max_rows_per_group: rows_per_fragment,
            session,
            ..Default::default()
        }),
    )
    .await
    .unwrap()
}

async fn assert_no_vector_state_cached(dataset: &Dataset, segments: &[&IndexMetadata]) {
    for segment in segments {
        let store = dataset.storage_for_index(segment).await.unwrap();
        let index_file = dataset
            .indice_files_dir(segment)
            .unwrap()
            .join(segment.uuid.to_string())
            .join(INDEX_FILE_NAME);
        let state_key =
            IvfIndexStateCacheKey::new(&segment.uuid, &store.store_prefix, index_file.as_ref());
        assert!(
            dataset.index_cache.get_with_key(&state_key).await.is_none(),
            "segment {} must not admit IvfIndexState into index_cache",
            segment.uuid
        );
    }
}

fn edit_storage_metadata_json(
    meta: &mut HashMap<String, String>,
    edit: impl FnOnce(&mut serde_json::Value),
) {
    let raw = meta
        .get_mut(STORAGE_METADATA_KEY)
        .expect("STORAGE_METADATA_KEY must exist in auxiliary.idx");
    let mut entries: Vec<String> = serde_json::from_str(raw).unwrap();
    assert!(!entries.is_empty());
    let mut val: serde_json::Value = serde_json::from_str(&entries[0]).unwrap();
    edit(&mut val);
    entries[0] = serde_json::to_string(&val).unwrap();
    *raw = serde_json::to_string(&entries).unwrap();
}

async fn build_uncommitted_segment(
    dataset: &mut Dataset,
    params: &VectorIndexParams,
    fragment_ids: Vec<u32>,
) -> IndexMetadata {
    dataset
        .create_index_builder(&["vector"], IndexType::Vector, params)
        .name("vector_idx".to_string())
        .replace(true)
        .fragments(fragment_ids)
        .execute_uncommitted()
        .await
        .unwrap()
}

/// Rewrite a Lance v2 index or auxiliary file in-place while modifying schema
/// metadata and/or global buffers (preserving all existing columns & rows).
async fn rewrite_lance_file_with_edits(
    dataset: &Dataset,
    segment: &IndexMetadata,
    file_name: &str,
    edit_metadata: impl FnOnce(&mut HashMap<String, String>),
    edit_global_buffers: impl FnOnce(&mut Vec<Bytes>),
) {
    let store = dataset.storage_for_index(segment).await.unwrap();
    let path = dataset
        .indice_files_dir(segment)
        .unwrap()
        .join(segment.uuid.to_string())
        .join(file_name);
    let scheduler = ScanScheduler::new(store.clone(), SchedulerConfig::max_bandwidth(&store));
    let file_sched = scheduler
        .open_file(&path, &CachedFileSize::unknown())
        .await
        .unwrap();
    let reader = FileReader::try_open(
        file_sched,
        None,
        Default::default(),
        &lance_core::cache::LanceCache::no_cache(),
        FileReaderOptions::default(),
    )
    .await
    .unwrap();
    let mut schema = reader.schema().as_ref().clone();
    edit_metadata(&mut schema.metadata);

    let num_global_buffers = reader.metadata().file_buffers.len();
    let mut extra_buffers = Vec::new();
    for idx in 1..num_global_buffers {
        extra_buffers.push(reader.read_global_buffer(idx as u32).await.unwrap());
    }
    edit_global_buffers(&mut extra_buffers);

    let batches: Vec<RecordBatch> = reader
        .read_stream(
            lance_io::ReadBatchParams::RangeFull,
            u32::MAX,
            1,
            lance_encoding::decoder::FilterExpression::no_filter(),
        )
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();

    let writer_handle = store.create(&path).await.unwrap();
    let mut writer =
        versions::v2_1::create_writer(writer_handle, schema, FileWriterOptions::default()).unwrap();
    for buf in extra_buffers {
        writer.add_global_buffer(buf).await.unwrap();
    }
    for batch in batches {
        writer.write_batch(&batch).await.unwrap();
    }
    writer.finish().await.unwrap();
}

/// Update `segment.files` size_bytes from actual object store lengths after an
/// on-disk rewrite so file size hints do not fail before metadata validation.
async fn refresh_segment_file_sizes(dataset: &Dataset, segment: &mut IndexMetadata) {
    let store = dataset.storage_for_index(segment).await.unwrap();
    let dir = dataset
        .indice_files_dir(segment)
        .unwrap()
        .join(segment.uuid.to_string());
    if let Some(files) = segment.files.as_mut() {
        for file in files.iter_mut() {
            let size = store
                .size(&dir.clone().join(file.path.as_str()))
                .await
                .unwrap();
            file.size_bytes = size;
            file.file_metadata_size_bytes = None;
        }
    }
}

#[rstest]
#[case::ivf_flat(VectorIndexParams::ivf_flat(2, DistanceType::L2), false)]
#[case::ivf_pq(
    VectorIndexParams::with_ivf_pq_params(
        DistanceType::L2,
        IvfBuildParams::new(2),
        PQBuildParams::new(4, 8),
    ),
    false
)]
#[case::ivf_sq(
    VectorIndexParams::with_ivf_sq_params(
        DistanceType::L2,
        IvfBuildParams::new(2),
        SQBuildParams::default(),
    ),
    false
)]
#[case::ivf_rq_1bit_fast(
    VectorIndexParams::with_ivf_rq_params(
        DistanceType::L2,
        IvfBuildParams::new(2),
        RQBuildParams::with_rotation_type(1, RQRotationType::Fast),
    ),
    false
)]
#[case::ivf_rq_4bit_raw_query(
    VectorIndexParams::with_ivf_rq_params(
        DistanceType::Cosine,
        IvfBuildParams::new(2),
        RQBuildParams::with_rotation_type(4, RQRotationType::Fast),
    ),
    false
)]
#[case::ivf_hnsw_flat(
    VectorIndexParams::ivf_hnsw(
        DistanceType::L2,
        IvfBuildParams::new(2),
        HnswBuildParams::default(),
    ),
    false
)]
#[case::ivf_hnsw_pq(
    VectorIndexParams::with_ivf_hnsw_pq_params(
        DistanceType::L2,
        IvfBuildParams::new(2),
        HnswBuildParams::default(),
        PQBuildParams::new(4, 8),
    ),
    false
)]
#[case::ivf_hnsw_sq(
    VectorIndexParams::with_ivf_hnsw_sq_params(
        DistanceType::L2,
        IvfBuildParams::new(2),
        HnswBuildParams::default(),
        SQBuildParams::default(),
    ),
    false
)]
#[case::ivf_hnsw_rq(
    VectorIndexParams::with_ivf_hnsw_rq_params(
        DistanceType::L2,
        IvfBuildParams::new(2),
        HnswBuildParams::default(),
        RQBuildParams::with_rotation_type(1, RQRotationType::Fast),
    ),
    false
)]
#[case::ivf_flat_bin(VectorIndexParams::ivf_flat(2, DistanceType::Hamming), true)]
#[case::ivf_hnsw_flat_bin(
    VectorIndexParams::ivf_hnsw(
        DistanceType::Hamming,
        IvfBuildParams::new(2),
        HnswBuildParams::default(),
    ),
    true
)]
#[tokio::test]
async fn test_commit_all_builtin_vector_subtypes_tier1_zero_full_opens(
    #[case] params: VectorIndexParams,
    #[case] is_binary: bool,
) {
    let test_dir = TempStrDir::default();
    let uri = format!("{}/tier1_subtypes", test_dir.as_str());
    let mut dataset = if is_binary {
        write_binary_vector_dataset(&uri, 16, 3, 256, None).await
    } else {
        write_float_vector_dataset(&uri, 32, 3, 256, false, None).await
    };

    let seg0 = build_uncommitted_segment(&mut dataset, &params, vec![0]).await;
    let seg1 = build_uncommitted_segment(&mut dataset, &params, vec![1]).await;
    let seg2 = build_uncommitted_segment(&mut dataset, &params, vec![2]).await;

    // Reopen with a completely fresh Session so index_cache starts empty.
    let fresh_session = Arc::new(Session::default());
    let mut fresh = DatasetBuilder::from_uri(&uri)
        .with_session(fresh_session)
        .load()
        .await
        .unwrap();

    // Commit 1: two staged segments (all-new multi-segment commit).
    let (res, stats) = with_compatibility_open_stats(fresh.commit_existing_index_segments(
        "vector_idx",
        "vector",
        vec![segment_from_metadata(&seg0), segment_from_metadata(&seg1)],
    ))
    .await;
    res.unwrap();
    assert_eq!(stats, (0, 0));
    assert_no_vector_state_cached(&fresh, &[&seg0, &seg1]).await;

    // Commit 2: two retained + one staged segment (incremental append).
    let (res, stats) = with_compatibility_open_stats(fresh.commit_existing_index_segments(
        "vector_idx",
        "vector",
        vec![segment_from_metadata(&seg2)],
    ))
    .await;
    res.unwrap();
    assert_eq!(stats, (0, 0));
    assert_no_vector_state_cached(&fresh, &[&seg0, &seg1, &seg2]).await;

    let indices = fresh.load_indices_by_name("vector_idx").await.unwrap();
    assert_eq!(indices.len(), 3);

    // Confirm the committed multi-segment index is queryable end-to-end.
    let query: Arc<dyn arrow_array::Array> = if is_binary {
        Arc::new(UInt8Array::from(vec![1u8; 16]))
    } else {
        Arc::new(Float32Array::from(vec![0.1f32; 32]))
    };
    let batch = fresh
        .scan()
        .nearest("vector", query.as_ref(), 5)
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(batch.num_rows(), 5);
}

#[tokio::test]
async fn test_tier1_large_block_size_bypasses_small_reader_and_skips_centroids() {
    let test_dir = TempStrDir::default();
    let uri = format!("{}/large_block_size", test_dir.as_str());
    let dim = 128i32;
    let num_partitions = 16_384usize; // 16_384 * 128 * 4 = 8 MiB centroids per segment

    let mut dataset = write_float_vector_dataset(&uri, dim, 2, 16, false, None).await;
    let centroid_values: Vec<f32> = (0..num_partitions * dim as usize)
        .map(|i| ((i % 251) as f32) * 0.001)
        .collect();
    let centroids = Arc::new(
        FixedSizeListArray::try_new_from_values(Float32Array::from(centroid_values), dim).unwrap(),
    );
    let ivf = IvfBuildParams::try_with_centroids(num_partitions, centroids).unwrap();
    let params = VectorIndexParams::with_ivf_rq_params(
        DistanceType::L2,
        ivf,
        RQBuildParams::with_rotation_type(1, RQRotationType::Fast),
    );

    let seg0 = build_uncommitted_segment(&mut dataset, &params, vec![0]).await;
    let seg1 = build_uncommitted_segment(&mut dataset, &params, vec![1]).await;

    let idx0_size = seg0.file_size_map().get(INDEX_FILE_NAME).copied().unwrap();
    assert!(
        idx0_size >= 8 * 1024 * 1024,
        "expected >= 8 MiB index.idx, got {idx0_size}"
    );

    // Open with a 16 MiB block_size (> index.idx size), where `Storage::open`
    // would select `SmallReader` and download the entire 8+ MiB file on first read.
    let mut fresh = DatasetBuilder::from_uri(&uri)
        .with_block_size(16 * 1024 * 1024)
        .with_session(Arc::new(Session::default()))
        .load()
        .await
        .unwrap();

    let _ = fresh.table_state.storage.io_stats_incremental();
    let (res, stats) = with_compatibility_open_stats(fresh.commit_existing_index_segments(
        "vector_idx",
        "vector",
        vec![segment_from_metadata(&seg0), segment_from_metadata(&seg1)],
    ))
    .await;
    res.unwrap();
    let io = fresh.table_state.storage.io_stats_incremental();
    assert_eq!(stats, (0, 0));

    let index_bytes_read: u64 = io
        .requests
        .iter()
        .filter(|r| r.path.as_ref().ends_with(INDEX_FILE_NAME))
        .map(|r| r.range.as_ref().map(|rng| rng.end - rng.start).unwrap_or(0))
        .sum();
    assert!(
        index_bytes_read < 1024 * 1024 && io.read_bytes < 2 * 1024 * 1024,
        "Tier 1 must bypass SmallReader and skip 16 MiB of centroids across 2 segments, read index={index_bytes_read} total={} bytes",
        io.read_bytes
    );
}

#[tokio::test]
async fn test_tier1_rejects_displaced_gbo_and_oversized_metadata_hint_and_falls_back_sequentially()
{
    let test_dir = TempStrDir::default();
    let uri = format!("{}/bounded_prechecks", test_dir.as_str());
    let mut dataset = write_float_vector_dataset(&uri, 16, 3, 64, false, None).await;
    let params = VectorIndexParams::ivf_flat(2, DistanceType::L2);

    let seg0 = build_uncommitted_segment(&mut dataset, &params, vec![0]).await;
    let mut seg1_oversized_hint = build_uncommitted_segment(&mut dataset, &params, vec![1]).await;
    let mut seg2_displaced_gbo = build_uncommitted_segment(&mut dataset, &params, vec![2]).await;

    // (a) Mark seg1 with an oversized metadata size hint (> 8 MiB MAX_COMPAT_METADATA_BYTES).
    if let Some(files) = seg1_oversized_hint.files.as_mut() {
        for file in files.iter_mut() {
            if file.path == INDEX_FILE_NAME {
                file.file_metadata_size_bytes = NonZeroU64::new(16 * 1024 * 1024);
            }
        }
    }

    // (b) Insert a 2 MiB gap between GBO end and 40-byte footer in seg2's index.idx.
    {
        let store = dataset
            .storage_for_index(&seg2_displaced_gbo)
            .await
            .unwrap();
        let path = dataset
            .indice_files_dir(&seg2_displaced_gbo)
            .unwrap()
            .join(seg2_displaced_gbo.uuid.to_string())
            .join(INDEX_FILE_NAME);
        let orig = store.read_one_all(&path).await.unwrap().to_vec();
        let footer_start = orig.len() - FOOTER_LEN;
        let footer_bytes = &orig[footer_start..];
        let gbo_start = u64::from_le_bytes(footer_bytes[16..24].try_into().unwrap()) as usize;
        let num_gbo = u32::from_le_bytes(footer_bytes[24..28].try_into().unwrap()) as usize;
        let gbo_end = gbo_start + num_gbo * 16;
        assert_eq!(gbo_end, footer_start);

        let gap = 2 * 1024 * 1024;
        let mut displaced = Vec::with_capacity(orig.len() + gap);
        displaced.extend_from_slice(&orig[..gbo_end]);
        displaced.resize(gbo_end + gap, 0);
        displaced.extend_from_slice(footer_bytes);
        store.put(&path, &displaced).await.unwrap();
        refresh_segment_file_sizes(&dataset, &mut seg2_displaced_gbo).await;
    }

    let mut fresh = DatasetBuilder::from_uri(&uri)
        .with_session(Arc::new(Session::default()))
        .load()
        .await
        .unwrap();

    let (res, stats) = with_compatibility_open_stats(fresh.commit_existing_index_segments(
        "vector_idx",
        "vector",
        vec![
            segment_from_metadata(&seg0),
            segment_from_metadata(&seg1_oversized_hint),
            segment_from_metadata(&seg2_displaced_gbo),
        ],
    ))
    .await;
    res.unwrap();
    // seg0 resolves on Tier 1 (0 opens); seg1 and seg2 route sequentially to Tier 2
    // once in `decide_segment_commit` (2 opens), and `validate_committed_vector_segments`
    // reuses the per-call prevalidated contracts without re-opening them, keeping
    // `max_live == 1` across the entire commit lifecycle.
    assert_eq!(stats, (2, 1));
    assert_no_vector_state_cached(&fresh, &[&seg0, &seg1_oversized_hint, &seg2_displaced_gbo])
        .await;
}

#[tokio::test]
async fn test_commit_detects_last_segment_incompatibility_all_four_checks_staged_and_retained() {
    let test_dir = TempStrDir::default();
    let uri = format!("{}/all_four_checks", test_dir.as_str());
    let mut dataset = write_float_vector_dataset(&uri, 16, 3, 256, false, None).await;

    let base_params = VectorIndexParams::ivf_flat(2, DistanceType::L2);
    let seg0 = build_uncommitted_segment(&mut dataset, &base_params, vec![0]).await;
    let seg1 = build_uncommitted_segment(&mut dataset, &base_params, vec![1]).await;

    let bad_metric = build_uncommitted_segment(
        &mut dataset,
        &VectorIndexParams::ivf_flat(2, DistanceType::Cosine),
        vec![2],
    )
    .await;
    let bad_sub_index = build_uncommitted_segment(
        &mut dataset,
        &VectorIndexParams::ivf_hnsw(
            DistanceType::L2,
            IvfBuildParams::new(2),
            HnswBuildParams::default(),
        ),
        vec![2],
    )
    .await;
    let bad_quantizer = build_uncommitted_segment(
        &mut dataset,
        &VectorIndexParams::with_ivf_sq_params(
            DistanceType::L2,
            IvfBuildParams::new(2),
            SQBuildParams::default(),
        ),
        vec![2],
    )
    .await;

    // Build a segment with mismatched centroid dimension (dim = 8 instead of 16)
    // by rewriting seg2's IVF centroids tensor in `index.idx`.
    let mut bad_dim = build_uncommitted_segment(&mut dataset, &base_params, vec![2]).await;
    rewrite_lance_file_with_edits(
        &dataset,
        &bad_dim,
        INDEX_FILE_NAME,
        |_| {},
        |buffers| {
            // Find the IVF protobuf global buffer and rewrite centroids to dim=8.
            let ivf = pb::Ivf::decode(buffers[0].as_ref()).unwrap();
            let partitions = ivf.lengths.len();
            let replaced = pb::Ivf {
                offsets: ivf.offsets,
                lengths: ivf.lengths,
                centroids_tensor: Some(pb::Tensor {
                    data_type: pb::tensor::DataType::Float32 as i32,
                    shape: vec![partitions as u32, 8],
                    data: vec![0u8; partitions * 8 * 4],
                }),
                loss: ivf.loss,
                ..Default::default()
            };
            buffers[0] = Bytes::from(replaced.encode_to_vec());
        },
    )
    .await;
    refresh_segment_file_sizes(&dataset, &mut bad_dim).await;

    let version_before = dataset.manifest.version;
    for (label, bad_seg, expected_substr) in [
        ("metric", &bad_metric, "has metric"),
        ("dimension", &bad_dim, "has dimension 8, expected 16"),
        ("sub_index_type", &bad_sub_index, "has type"),
        ("quantizer_type", &bad_quantizer, "has type"),
    ] {
        let err = dataset
            .commit_existing_index_segments(
                "vector_idx",
                "vector",
                vec![
                    segment_from_metadata(&seg0),
                    segment_from_metadata(&seg1),
                    segment_from_metadata(bad_seg),
                ],
            )
            .await
            .unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput { .. }),
            "{label}: expected InvalidInput, got {err:?}"
        );
        let msg = err.to_string();
        assert!(
            msg.contains("segment 2") && msg.contains(expected_substr),
            "{label}: unexpected message: {msg}"
        );
        assert_eq!(dataset.manifest.version, version_before);
    }

    // Commit seg0 + seg1, then verify the same four mismatches fail against
    // retained segments at segment index 2 without changing the manifest.
    dataset
        .commit_existing_index_segments(
            "vector_idx",
            "vector",
            vec![segment_from_metadata(&seg0), segment_from_metadata(&seg1)],
        )
        .await
        .unwrap();
    let retained_version = dataset.manifest.version;
    for (label, bad_seg, expected_substr) in [
        ("retained-metric", &bad_metric, "has metric"),
        (
            "retained-dimension",
            &bad_dim,
            "has dimension 16, expected 8",
        ),
        ("retained-sub_index_type", &bad_sub_index, "has type"),
        ("retained-quantizer_type", &bad_quantizer, "has type"),
    ] {
        let err = dataset
            .commit_existing_index_segments(
                "vector_idx",
                "vector",
                vec![segment_from_metadata(bad_seg)],
            )
            .await
            .unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput { .. }),
            "{label}: expected InvalidInput, got {err:?}"
        );
        // `coexisting_indices` orders staged segments before retained ones, so
        // the first retained segment (idx 1) mismatches staged segment 0.
        let msg = err.to_string();
        assert!(
            msg.contains("segment 1") && msg.contains(expected_substr),
            "{label}: unexpected message: {msg}"
        );
        assert_eq!(dataset.manifest.version, retained_version);
    }
}

#[tokio::test]
async fn test_open_error_precedes_earlier_compatibility_mismatch() {
    let test_dir = TempStrDir::default();
    let uri = format!("{}/open_precedence", test_dir.as_str());
    let mut dataset = write_float_vector_dataset(&uri, 16, 3, 64, false, None).await;

    let seg0_l2 = build_uncommitted_segment(
        &mut dataset,
        &VectorIndexParams::ivf_flat(2, DistanceType::L2),
        vec![0],
    )
    .await;
    let seg1_cosine = build_uncommitted_segment(
        &mut dataset,
        &VectorIndexParams::ivf_flat(2, DistanceType::Cosine),
        vec![1],
    )
    .await;
    let seg2_broken = build_uncommitted_segment(
        &mut dataset,
        &VectorIndexParams::ivf_flat(2, DistanceType::L2),
        vec![2],
    )
    .await;

    // Delete seg2's index.idx so opening seg2 fails while seg1 mismatches seg0.
    let seg2_path = dataset
        .indice_files_dir(&seg2_broken)
        .unwrap()
        .join(seg2_broken.uuid.to_string())
        .join(INDEX_FILE_NAME);
    dataset
        .storage_for_index(&seg2_broken)
        .await
        .unwrap()
        .delete(&seg2_path)
        .await
        .unwrap();

    let err = dataset
        .commit_existing_index_segments(
            "vector_idx",
            "vector",
            vec![
                segment_from_metadata(&seg0_l2),
                segment_from_metadata(&seg1_cosine),
                segment_from_metadata(&seg2_broken),
            ],
        )
        .await
        .unwrap_err();
    assert!(
        !err.to_string().contains("has metric"),
        "segment 2's open error must take precedence over segment 1's metric mismatch, got: {err}"
    );

    // Retained variant: commit seg0 + a valid seg2, then delete seg2's index.idx
    // and stage seg1 (mismatched metric). Retained open error must win.
    let seg2_valid = build_uncommitted_segment(
        &mut dataset,
        &VectorIndexParams::ivf_flat(2, DistanceType::L2),
        vec![2],
    )
    .await;
    dataset
        .commit_existing_index_segments(
            "vector_idx",
            "vector",
            vec![
                segment_from_metadata(&seg0_l2),
                segment_from_metadata(&seg2_valid),
            ],
        )
        .await
        .unwrap();
    let retained_path = dataset
        .indice_files_dir(&seg2_valid)
        .unwrap()
        .join(seg2_valid.uuid.to_string())
        .join(INDEX_FILE_NAME);
    dataset
        .storage_for_index(&seg2_valid)
        .await
        .unwrap()
        .delete(&retained_path)
        .await
        .unwrap();

    let err = dataset
        .commit_existing_index_segments(
            "vector_idx",
            "vector",
            vec![segment_from_metadata(&seg1_cosine)],
        )
        .await
        .unwrap_err();
    assert!(
        err.to_string().contains("retained")
            || err.to_string().contains(&seg2_valid.uuid.to_string()),
        "retained open error must win over mismatch, got: {err}"
    );
}

#[tokio::test]
async fn test_tier1_corruption_parity_staged_and_retained_including_hnsw_rq_num_bits_zero() {
    let test_dir = TempStrDir::default();
    let uri = format!("{}/corruption_parity", test_dir.as_str());
    let mut dataset = write_float_vector_dataset(&uri, 32, 3, 128, false, None).await;

    let flat_params = VectorIndexParams::ivf_flat(2, DistanceType::L2);
    let rq_params = VectorIndexParams::with_ivf_rq_params(
        DistanceType::L2,
        IvfBuildParams::new(2),
        RQBuildParams::with_rotation_type(4, RQRotationType::Fast),
    );
    let hnsw_rq_params = VectorIndexParams::with_ivf_hnsw_rq_params(
        DistanceType::L2,
        IvfBuildParams::new(2),
        HnswBuildParams::default(),
        RQBuildParams::with_rotation_type(1, RQRotationType::Fast),
    );

    let good_flat = build_uncommitted_segment(&mut dataset, &flat_params, vec![0]).await;

    // 1. Corrupt `S::metadata_key()` JSON in `index.idx`
    let mut bad_sub_json = build_uncommitted_segment(&mut dataset, &flat_params, vec![1]).await;
    rewrite_lance_file_with_edits(
        &dataset,
        &bad_sub_json,
        INDEX_FILE_NAME,
        |meta| {
            meta.insert(
                FlatIndex::metadata_key().to_string(),
                "{not-json".to_string(),
            );
        },
        |_| {},
    )
    .await;
    refresh_segment_file_sizes(&dataset, &mut bad_sub_json).await;
    assert!(
        dataset
            .commit_existing_index_segments(
                "vector_idx",
                "vector",
                vec![
                    segment_from_metadata(&good_flat),
                    segment_from_metadata(&bad_sub_json),
                ],
            )
            .await
            .is_err(),
        "corrupt S::metadata_key() JSON must be rejected"
    );

    // 2. Missing `STORAGE_METADATA_KEY` in `auxiliary.idx`
    let mut missing_storage_meta =
        build_uncommitted_segment(&mut dataset, &flat_params, vec![1]).await;
    rewrite_lance_file_with_edits(
        &dataset,
        &missing_storage_meta,
        INDEX_AUXILIARY_FILE_NAME,
        |meta| {
            meta.remove(STORAGE_METADATA_KEY);
        },
        |_| {},
    )
    .await;
    refresh_segment_file_sizes(&dataset, &mut missing_storage_meta).await;
    assert!(
        dataset
            .commit_existing_index_segments(
                "vector_idx",
                "vector",
                vec![
                    segment_from_metadata(&good_flat),
                    segment_from_metadata(&missing_storage_meta),
                ],
            )
            .await
            .is_err(),
        "missing STORAGE_METADATA_KEY must be rejected"
    );

    // 3. Corrupt `RawQuery` rotation shape/code_dim in `auxiliary.idx`
    let good_rq = build_uncommitted_segment(&mut dataset, &rq_params, vec![0]).await;
    let mut bad_rq_rotation = build_uncommitted_segment(&mut dataset, &rq_params, vec![1]).await;
    rewrite_lance_file_with_edits(
        &dataset,
        &bad_rq_rotation,
        INDEX_AUXILIARY_FILE_NAME,
        |meta| {
            edit_storage_metadata_json(meta, |val| {
                // Corrupt `code_dim` so centroid/rotation validation fails.
                val["code_dim"] = serde_json::json!(999);
            });
        },
        |_| {},
    )
    .await;
    refresh_segment_file_sizes(&dataset, &mut bad_rq_rotation).await;
    assert!(
        dataset
            .commit_existing_index_segments(
                "vector_idx",
                "vector",
                vec![
                    segment_from_metadata(&good_rq),
                    segment_from_metadata(&bad_rq_rotation),
                ],
            )
            .await
            .is_err(),
        "mismatched RawQuery rotation/code_dim must be rejected"
    );

    // 4. Invalid `IVF_HNSW_RQ` with `num_bits = 0`: must return Err (ZERO panic!)
    // on BOTH Tier 1 AND forced Tier-2 fallback.
    let good_hnsw_rq = build_uncommitted_segment(&mut dataset, &hnsw_rq_params, vec![0]).await;
    let mut bad_hnsw_rq = build_uncommitted_segment(&mut dataset, &hnsw_rq_params, vec![1]).await;
    rewrite_lance_file_with_edits(
        &dataset,
        &bad_hnsw_rq,
        INDEX_AUXILIARY_FILE_NAME,
        |meta| {
            edit_storage_metadata_json(meta, |val| {
                val["num_bits"] = serde_json::json!(0);
            });
        },
        |_| {},
    )
    .await;
    refresh_segment_file_sizes(&dataset, &mut bad_hnsw_rq).await;

    // 4a. Tier 1 rejection without panic.
    let err_t1 = dataset
        .commit_existing_index_segments(
            "vector_idx",
            "vector",
            vec![
                segment_from_metadata(&good_hnsw_rq),
                segment_from_metadata(&bad_hnsw_rq),
            ],
        )
        .await
        .unwrap_err();
    assert!(
        !err_t1.to_string().is_empty(),
        "expected clean error on Tier 1 for num_bits=0"
    );

    // 4b. Force Tier 2 fallback via oversized metadata hint: must ALSO return Err
    // cleanly without panicking inside `storage.quantizer()`.
    let mut bad_hnsw_rq_t2 = bad_hnsw_rq.clone();
    if let Some(files) = bad_hnsw_rq_t2.files.as_mut() {
        for file in files.iter_mut() {
            if file.path == INDEX_FILE_NAME {
                file.file_metadata_size_bytes = NonZeroU64::new(16 * 1024 * 1024);
            }
        }
    }
    let err_t2 = dataset
        .commit_existing_index_segments(
            "vector_idx",
            "vector",
            vec![
                segment_from_metadata(&good_hnsw_rq),
                segment_from_metadata(&bad_hnsw_rq_t2),
            ],
        )
        .await
        .unwrap_err();
    assert!(
        !err_t2.to_string().is_empty(),
        "expected clean error on Tier 2 for num_bits=0"
    );

    // 5. Retained corruption: commit valid flat seg0, corrupt its HNSW/Flat
    // metadata key on disk, then stage seg1 -> commit must refuse without publishing.
    let mut retained_seg = build_uncommitted_segment(&mut dataset, &flat_params, vec![0]).await;
    dataset
        .commit_existing_index_segments(
            "vector_idx",
            "vector",
            vec![segment_from_metadata(&retained_seg)],
        )
        .await
        .unwrap();
    rewrite_lance_file_with_edits(
        &dataset,
        &retained_seg,
        INDEX_FILE_NAME,
        |meta| {
            meta.insert(FlatIndex::metadata_key().to_string(), "corrupt".to_string());
        },
        |_| {},
    )
    .await;
    refresh_segment_file_sizes(&dataset, &mut retained_seg).await;
    let staged_seg = build_uncommitted_segment(&mut dataset, &flat_params, vec![1]).await;
    let version_before = dataset.manifest.version;
    assert!(
        dataset
            .commit_existing_index_segments(
                "vector_idx",
                "vector",
                vec![segment_from_metadata(&staged_seg)],
            )
            .await
            .is_err(),
        "corrupt retained segment must be rejected"
    );
    assert_eq!(dataset.manifest.version, version_before);
}

#[tokio::test]
async fn test_tier2_fallback_legacy_v02_and_resident_columns_suppressed_cold_and_cached() {
    // Part A: Legacy v0.2 fixture (`v0.11.0/legacy_hnsw_sq`) — verify BOTH
    // `commit_existing_index_segments` AND raw `Operation::CreateIndex` commit
    // hook maintain `max_live == 1` and zero `index_cache` delta.
    {
        let test_dir = copy_test_data_to_tmp("v0.11.0/legacy_hnsw_sq").unwrap();
        let mut dataset = DatasetBuilder::from_uri(test_dir.path_str())
            .with_session(Arc::new(Session::default()))
            .load()
            .await
            .unwrap();
        let existing = dataset
            .load_index_by_name("vector_idx")
            .await
            .unwrap()
            .unwrap();
        // Append a second fragment so we can attach a cloned legacy segment on it.
        let batch = dataset.scan().try_into_batch().await.unwrap();
        dataset
            .append(
                RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
                None,
            )
            .await
            .unwrap();
        let new_frag_id = dataset.get_fragments().last().unwrap().id() as u32;

        let cloned_uuid = Uuid::new_v4();
        let indices_root = test_dir.std_path().join("_indices");
        let src = indices_root.join(existing.uuid.to_string());
        let dst = indices_root.join(cloned_uuid.to_string());
        std::fs::create_dir_all(&dst).unwrap();
        for entry in std::fs::read_dir(&src).unwrap() {
            let entry = entry.unwrap();
            std::fs::copy(entry.path(), dst.join(entry.file_name())).unwrap();
        }
        let mut cloned = existing.clone();
        cloned.uuid = cloned_uuid;
        cloned.fragment_bitmap = Some([new_frag_id].into_iter().collect());

        let cache_before = dataset.index_cache.size_bytes().await;
        // Raw commit exercises `validate_committed_vector_segments` directly.
        let tx = Transaction::new(
            dataset.manifest.version,
            Operation::CreateIndex {
                new_indices: vec![cloned],
                removed_indices: vec![],
            },
            None,
        );
        let (dataset, (full_opens, max_live)) =
            with_compatibility_open_stats(CommitBuilder::new(Arc::new(dataset)).execute(tx)).await;
        let dataset = dataset.unwrap();
        assert!(full_opens >= 2, "legacy v0.2 must use Tier-2 fallback");
        assert_eq!(max_live, 1, "commit hook must keep max_live <= 1");
        assert_no_vector_state_cached(&dataset, &[&existing]).await;
        // Only tiny manifest index listing bytes may be added by `CommitBuilder`,
        // never a legacy vector index handle.
        assert!(
            dataset
                .index_cache
                .size_bytes()
                .await
                .saturating_sub(cache_before)
                < 16 * 1024,
            "legacy v0.2 compatibility fallback must not admit vector index into index_cache"
        );
    }

    // Part B: Multi-bit resident-eligible `IVF_RQ` with `ResidentColumnsSetting::On`
    // forced onto Tier 2 (oversized metadata hint), tested BOTH cold AND with
    // pre-warmed `IvfIndexState` in `index_cache` (cached-state reconstruction).
    {
        let test_dir = TempStrDir::default();
        let uri = format!("{}/resident_suppressed", test_dir.as_str());
        let mut dataset = write_float_vector_dataset(&uri, 32, 3, 128, false, None).await;
        let rq_params = VectorIndexParams::with_ivf_rq_params(
            DistanceType::L2,
            IvfBuildParams::new(2),
            RQBuildParams::with_rotation_type(4, RQRotationType::Fast),
        );
        let mut seg0 = build_uncommitted_segment(&mut dataset, &rq_params, vec![0]).await;
        let mut seg1 = build_uncommitted_segment(&mut dataset, &rq_params, vec![1]).await;
        let mut seg2 = build_uncommitted_segment(&mut dataset, &rq_params, vec![2]).await;

        for seg in [&mut seg0, &mut seg1, &mut seg2] {
            if let Some(files) = seg.files.as_mut() {
                for f in files.iter_mut() {
                    if f.path == INDEX_FILE_NAME {
                        f.file_metadata_size_bytes = NonZeroU64::new(16 * 1024 * 1024);
                    }
                }
            }
        }

        let resident_session =
            Arc::new(Session::default().with_index_resident_columns(ResidentColumnsSetting::On));
        let mut ds = DatasetBuilder::from_uri(&uri)
            .with_session(resident_session)
            .load()
            .await
            .unwrap();

        // Cold Tier-2 commit: zero IvfIndexState / resident store admission.
        let (res, stats) = with_compatibility_open_stats(ds.commit_existing_index_segments(
            "vector_idx",
            "vector",
            vec![segment_from_metadata(&seg0), segment_from_metadata(&seg1)],
        ))
        .await;
        res.unwrap();
        // `decide_segment_commit` opens each fallback segment once sequentially (`max_live == 1`),
        // and `validate_committed_vector_segments` reuses the prevalidated contracts without
        // a redundant second full open.
        assert_eq!(stats, (2, 1));
        assert_no_vector_state_cached(&ds, &[&seg0, &seg1]).await;

        // Warm seg0's state into `index_cache` via a normal query, then commit seg2
        // so retained seg0 hits `reconstruct_ivf_index_from_state` on Tier 2.
        let query = Float32Array::from(vec![0.1f32; 32]);
        let _ = ds
            .scan()
            .nearest("vector", &query, 3)
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        let cache_after_warm = ds.index_cache.size_bytes().await;
        assert!(cache_after_warm > 0);

        let (res, stats) = with_compatibility_open_stats(ds.commit_existing_index_segments(
            "vector_idx",
            "vector",
            vec![segment_from_metadata(&seg2)],
        ))
        .await;
        res.unwrap();
        assert_eq!(stats, (3, 1));
        assert_no_vector_state_cached(&ds, &[&seg2]).await;
        assert!(
            ds.index_cache
                .size_bytes()
                .await
                .saturating_sub(cache_after_warm)
                < 16 * 1024,
            "cached-state Tier-2 reconstruction must not admit resident store or extra vector state"
        );
    }
}

#[tokio::test]
async fn test_tagged_fri_retained_partial_commit_reuses_single_plan() {
    let test_dir = TempStrDir::default();
    let uri = format!("{}/tagged_fri_compat", test_dir.as_str());
    let mut dataset = write_float_vector_dataset(&uri, 16, 4, 64, false, None).await;
    let params = VectorIndexParams::ivf_flat(2, DistanceType::L2);

    let seg0 = build_uncommitted_segment(&mut dataset, &params, vec![0]).await;
    let seg1 = build_uncommitted_segment(&mut dataset, &params, vec![1]).await;
    let seg2 = build_uncommitted_segment(&mut dataset, &params, vec![2]).await;
    dataset
        .commit_existing_index_segments(
            "vector_idx",
            "vector",
            vec![
                segment_from_metadata(&seg0),
                segment_from_metadata(&seg1),
                segment_from_metadata(&seg2),
            ],
        )
        .await
        .unwrap();

    // Commit a real v1 tagged-FRI rewrite over indexed fragments 0 and 1.
    let (mut dataset, _dest_ids) = commit_tagged_partition(dataset, &[0, 1], 10).await;

    // Stage a new segment for live unindexed fragment 3.
    let seg_new = build_uncommitted_segment(&mut dataset, &params, vec![3]).await;

    let mut fresh = DatasetBuilder::from_uri(&uri)
        .with_session(Arc::new(Session::default()))
        .load()
        .await
        .unwrap();

    let ((res, stats), fri_builds) = with_compatibility_fri_plan_builds(
        with_compatibility_open_stats(fresh.commit_existing_index_segments(
            "vector_idx",
            "vector",
            vec![segment_from_metadata(&seg_new)],
        )),
    )
    .await;
    res.unwrap();
    assert_eq!(stats, (0, 0));
    assert_eq!(
        fri_builds, 1,
        "retained segments under v1 tagged FRI must share exactly one FriQueryPlan, built {fri_builds}"
    );
    assert_no_vector_state_cached(&fresh, &[&seg0, &seg1, &seg2, &seg_new]).await;
}

#[tokio::test]
async fn test_commit_builder_conflict_retry_rebaseable_and_pinned() {
    let test_dir = TempStrDir::default();
    let uri = format!("{}/conflict_retry", test_dir.as_str());
    let mut dataset = write_float_vector_dataset(&uri, 16, 4, 64, false, None).await;
    let l2_params = VectorIndexParams::ivf_flat(2, DistanceType::L2);
    let cosine_params = VectorIndexParams::ivf_flat(2, DistanceType::Cosine);

    let seg0 = build_uncommitted_segment(&mut dataset, &l2_params, vec![0]).await;
    let seg1 = build_uncommitted_segment(&mut dataset, &l2_params, vec![1]).await;

    // Stale handle read BEFORE concurrent data append advances the manifest.
    let mut stale_for_rebase = DatasetBuilder::from_uri(&uri)
        .with_session(Arc::new(Session::default()))
        .load()
        .await
        .unwrap();

    // 1. Rebaseable conflict: concurrent data append happens before committing seg0+seg1.
    let batch = dataset
        .scan()
        .limit(Some(10), None)
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    dataset
        .append(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            None,
        )
        .await
        .unwrap();

    let (res, stats) =
        with_compatibility_open_stats(stale_for_rebase.commit_existing_index_segments(
            "vector_idx",
            "vector",
            vec![segment_from_metadata(&seg0), segment_from_metadata(&seg1)],
        ))
        .await;
    res.unwrap();
    assert_eq!(stats, (0, 0));

    // 2. Genuinely PinnedToReadVersion conflict retry:
    // Use a dedicated dataset with 4 fragments (0..=3, 64 rows each), commit L2
    // segments over [0], [1], and [2], then publish a real v1 tagged-FRI rewrite
    // partitioning (0, 1) -> dest_ids ([10, 11]). `p_seg0` and `p_seg1` become
    // historical candidates covering `dest_ids`, while `p_seg2` stays on [2] and
    // [3] remains unindexed. Staging an L2 segment over `dest_ids` drops both
    // historical candidates on a partial commit (`missing_fragments = {2, 3}`),
    // so `decide_segment_commit` returns `requires_unchanged_snapshot == true`
    // (`PinnedToReadVersion`) while passing compatibility on `handle_b`'s stale
    // snapshot. Concurrently, `handle_a` commits a non-conflicting tagged
    // partition of (2, 3) -> [20, 21]. Because `handle_b`'s decision is pinned,
    // `CommitBuilder` cannot rebase — it reloads to `handle_a`'s version and
    // re-runs `decide_segment_commit_with_contracts` against the refreshed
    // snapshot (clearing and repopulating `PrevalidatedVectorContracts`).
    //
    // Marking retained `p_seg2` with an oversized metadata hint forces it onto
    // Tier 2 (1 full open per `decide_segment_commit` attempt), proving:
    // - Attempt 1 ran compatibility on the stale snapshot (open #1),
    // - Conflict forced a genuine pinned re-decision on the refreshed snapshot
    //   (open #2, NOT a rebase), and
    // - `validate_committed_vector_segments` reused Attempt 2's prevalidated
    //   contract without a 3rd open (`full_opens == 2`, `max_live == 1`).
    let uri_pinned = format!("{}/conflict_retry_pinned", test_dir.as_str());
    let mut pinned_ds = write_float_vector_dataset(&uri_pinned, 16, 4, 64, false, None).await;
    let p_seg0 = build_uncommitted_segment(&mut pinned_ds, &l2_params, vec![0]).await;
    let p_seg1 = build_uncommitted_segment(&mut pinned_ds, &l2_params, vec![1]).await;
    let mut p_seg2 = build_uncommitted_segment(&mut pinned_ds, &l2_params, vec![2]).await;
    if let Some(files) = p_seg2.files.as_mut() {
        for f in files.iter_mut() {
            if f.path == INDEX_FILE_NAME {
                f.file_metadata_size_bytes = NonZeroU64::new(16 * 1024 * 1024);
            }
        }
    }
    pinned_ds
        .commit_existing_index_segments(
            "vector_idx",
            "vector",
            vec![
                segment_from_metadata(&p_seg0),
                segment_from_metadata(&p_seg1),
                segment_from_metadata(&p_seg2),
            ],
        )
        .await
        .unwrap();

    let (mut pinned_ds, dest_ids) = commit_tagged_partition(pinned_ds, &[0, 1], 10).await;
    let seg_l2_dests =
        build_uncommitted_segment(&mut pinned_ds, &l2_params, dest_ids.clone()).await;

    let handle_a = DatasetBuilder::from_uri(&uri_pinned)
        .with_session(Arc::new(Session::default()))
        .load()
        .await
        .unwrap();
    let mut handle_b = DatasetBuilder::from_uri(&uri_pinned)
        .with_session(Arc::new(Session::default()))
        .load()
        .await
        .unwrap();

    // Prove `handle_b`'s first attempt genuinely produces a compatible,
    // `PinnedToReadVersion` (`requires_unchanged_snapshot == true`) decision.
    let (_, requires_unchanged_snapshot) = decide_segment_commit(
        &handle_b,
        "vector_idx",
        "vector",
        vec![segment_from_metadata(&seg_l2_dests)],
    )
    .await
    .expect("stale snapshot decision must be compatible before handle_a commits");
    assert!(
        requires_unchanged_snapshot,
        "dropping historical FRI candidates must produce a PinnedToReadVersion decision"
    );

    // Concurrent non-conflicting append advances the manifest version while
    // keeping `p_seg2` live on `[2]`, so Attempt 2 must re-run compatibility
    // against `[seg_l2_dests, p_seg2]` on the refreshed snapshot.
    let mut handle_a = handle_a;
    let append_batch = handle_a
        .scan()
        .limit(Some(4), None)
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    handle_a
        .append(
            RecordBatchIterator::new([Ok(append_batch.clone())], append_batch.schema()),
            None,
        )
        .await
        .unwrap();
    let version_after_a = handle_a.manifest.version;
    assert!(version_after_a > handle_b.manifest.version);

    let (res, stats) = with_compatibility_open_stats(handle_b.commit_existing_index_segments(
        "vector_idx",
        "vector",
        vec![segment_from_metadata(&seg_l2_dests)],
    ))
    .await;
    res.unwrap();
    assert_eq!(handle_b.manifest.version, version_after_a + 1);
    assert_eq!(
        stats,
        (2, 1),
        "pinned retry must re-run compatibility on refreshed snapshot (2 Tier-2 opens of p_seg2, max_live=1, zero redundant hook open)"
    );

    // 3. Also verify a stale-snapshot metric mismatch against a concurrently
    // committed compatible segment still rejects cleanly with zero full opens.
    let seg_cos = build_uncommitted_segment(&mut pinned_ds, &cosine_params, dest_ids).await;
    let mut handle_c = DatasetBuilder::from_uri(&uri_pinned)
        .with_session(Arc::new(Session::default()))
        .load()
        .await
        .unwrap();
    let (res, stats) = with_compatibility_open_stats(handle_c.commit_existing_index_segments(
        "vector_idx",
        "vector",
        vec![segment_from_metadata(&seg_cos)],
    ))
    .await;
    let err = res.unwrap_err();
    assert!(matches!(err, Error::InvalidInput { .. }));
    assert!(err.to_string().contains("has metric"));
    // Retained `p_seg2` is forced onto Tier 2 (1 open, max_live=1); `seg_cos` stays Tier 1.
    assert_eq!(stats, (1, 1));
}

#[tokio::test]
async fn test_raw_commit_rejects_corrupt_column_metadata_incoming_and_retained() {
    let test_dir = TempStrDir::default();
    let uri = format!("{}/corrupt_col_meta_raw", test_dir.as_str());
    let mut dataset = write_float_vector_dataset(&uri, 16, 3, 64, false, None).await;
    let params = VectorIndexParams::ivf_flat(2, DistanceType::L2);

    let seg0 = build_uncommitted_segment(&mut dataset, &params, vec![0]).await;
    let seg1 = build_uncommitted_segment(&mut dataset, &params, vec![1]).await;
    let seg2 = build_uncommitted_segment(&mut dataset, &params, vec![2]).await;

    let corrupt_first_cmo_entry = |bytes: &mut [u8]| {
        let footer_start = bytes.len() - FOOTER_LEN;
        let cmo_start = u64::from_le_bytes(
            bytes[footer_start + 8..footer_start + 16]
                .try_into()
                .unwrap(),
        ) as usize;
        // Keep schema (global buffer 0) and footer offsets completely valid,
        // while corrupting the first column's metadata length in the CMO table.
        bytes[cmo_start + 8..cmo_start + 16].copy_from_slice(&u64::MAX.to_le_bytes());
    };

    // 1. Incoming segment with intact schema + corrupt column metadata must be
    // rejected by raw `Operation::CreateIndex` commit validation.
    let mut bad_incoming = seg1.clone();
    {
        let store = dataset.storage_for_index(&bad_incoming).await.unwrap();
        let path = dataset
            .indice_files_dir(&bad_incoming)
            .unwrap()
            .join(bad_incoming.uuid.to_string())
            .join(INDEX_FILE_NAME);
        let mut bytes = store.read_one_all(&path).await.unwrap().to_vec();
        corrupt_first_cmo_entry(&mut bytes);
        store.put(&path, &bytes).await.unwrap();
        refresh_segment_file_sizes(&dataset, &mut bad_incoming).await;
    }

    let tx_bad_incoming = Transaction::new(
        dataset.manifest.version,
        Operation::CreateIndex {
            new_indices: vec![seg0.clone(), bad_incoming],
            removed_indices: vec![],
        },
        None,
    );
    let err = CommitBuilder::new(Arc::new(dataset.clone()))
        .execute(tx_bad_incoming)
        .await
        .unwrap_err();
    assert!(
        matches!(err, Error::CorruptFile { .. }) || !err.to_string().is_empty(),
        "expected error for corrupt incoming column metadata, got {err:?}"
    );

    // 2. Commit valid seg0, then corrupt retained seg0's column metadata while
    // leaving its schema intact; raw `Operation::CreateIndex` adding valid seg2
    // must reject the corrupt retained segment.
    let version_before = dataset.manifest.version;
    let dataset = CommitBuilder::new(Arc::new(dataset))
        .execute(Transaction::new(
            version_before,
            Operation::CreateIndex {
                new_indices: vec![seg0.clone()],
                removed_indices: vec![],
            },
            None,
        ))
        .await
        .unwrap();
    {
        let store = dataset.storage_for_index(&seg0).await.unwrap();
        let path = dataset
            .indice_files_dir(&seg0)
            .unwrap()
            .join(seg0.uuid.to_string())
            .join(INDEX_FILE_NAME);
        let mut bytes = store.read_one_all(&path).await.unwrap().to_vec();
        corrupt_first_cmo_entry(&mut bytes);
        store.put(&path, &bytes).await.unwrap();
    }

    let tx_bad_retained = Transaction::new(
        dataset.manifest.version,
        Operation::CreateIndex {
            new_indices: vec![seg2],
            removed_indices: vec![],
        },
        None,
    );
    let err = CommitBuilder::new(Arc::new(dataset))
        .execute(tx_bad_retained)
        .await
        .unwrap_err();
    assert!(
        matches!(err, Error::CorruptFile { .. }) || !err.to_string().is_empty(),
        "expected error for corrupt retained column metadata, got {err:?}"
    );
}

#[tokio::test]
async fn test_tier1_corrupt_footer_large_block_size_stays_bounded() {
    let test_dir = TempStrDir::default();
    let uri = format!("{}/corrupt_footer_bounded", test_dir.as_str());
    let dim = 128i32;
    let num_partitions = 16_384usize; // ~8 MiB centroids in index.idx

    let mut dataset = write_float_vector_dataset(&uri, dim, 2, 16, false, None).await;
    let centroid_values: Vec<f32> = (0..num_partitions * dim as usize)
        .map(|i| ((i % 251) as f32) * 0.001)
        .collect();
    let centroids = Arc::new(
        FixedSizeListArray::try_new_from_values(Float32Array::from(centroid_values), dim).unwrap(),
    );
    let ivf = IvfBuildParams::try_with_centroids(num_partitions, centroids).unwrap();
    let params = VectorIndexParams::with_ivf_rq_params(
        DistanceType::L2,
        ivf,
        RQBuildParams::with_rotation_type(1, RQRotationType::Fast),
    );

    let seg0 = build_uncommitted_segment(&mut dataset, &params, vec![0]).await;
    let mut bad_seg = build_uncommitted_segment(&mut dataset, &params, vec![1]).await;

    // Corrupt `column_meta_offsets_start` so `column_meta_start > column_meta_offsets_start`,
    // which passes `open_bounded_compat_file`'s bounds checks and triggers
    // `Error::CorruptFile` in `FileReader::validate_footer`.
    {
        let store = dataset.storage_for_index(&bad_seg).await.unwrap();
        let path = dataset
            .indice_files_dir(&bad_seg)
            .unwrap()
            .join(bad_seg.uuid.to_string())
            .join(INDEX_FILE_NAME);
        let mut bytes = store.read_one_all(&path).await.unwrap().to_vec();
        assert!(bytes.len() >= 8 * 1024 * 1024);
        let footer_start = bytes.len() - FOOTER_LEN;
        let col_meta_start =
            u64::from_le_bytes(bytes[footer_start..footer_start + 8].try_into().unwrap());
        let bad_cmo_start = col_meta_start.saturating_sub(1);
        bytes[footer_start + 8..footer_start + 16].copy_from_slice(&bad_cmo_start.to_le_bytes());
        store.put(&path, &bytes).await.unwrap();
        refresh_segment_file_sizes(&dataset, &mut bad_seg).await;
    }

    // Open with 16 MiB block_size (> 8 MiB file) so any fallback to `open_index_file`
    // + `read_last_block` would select `SmallReader` and download the entire 8+ MiB file.
    let mut fresh = DatasetBuilder::from_uri(&uri)
        .with_block_size(16 * 1024 * 1024)
        .with_session(Arc::new(Session::default()))
        .load()
        .await
        .unwrap();

    // (a) `commit_existing_index_segments` (`probe_vector_segment_compatibility`)
    let _ = fresh.table_state.storage.io_stats_incremental();
    let (res, stats) = with_compatibility_open_stats(fresh.commit_existing_index_segments(
        "vector_idx",
        "vector",
        vec![
            segment_from_metadata(&seg0),
            segment_from_metadata(&bad_seg),
        ],
    ))
    .await;
    let err = res.unwrap_err();
    assert!(
        matches!(err, Error::CorruptFile { .. }),
        "expected CorruptFile from commit_existing_index_segments, got {err:?}"
    );
    assert_eq!(stats, (0, 0));
    let io_commit = fresh.table_state.storage.io_stats_incremental();
    assert!(
        io_commit.read_bytes < 512 * 1024,
        "CorruptFile handling must reuse bounded tail instead of SmallReader whole-file download; read {} bytes",
        io_commit.read_bytes
    );

    // (b) Raw `Operation::CreateIndex` (`probe_vector_segment_contract`)
    let _ = fresh.table_state.storage.io_stats_incremental();
    let tx = Transaction::new(
        fresh.manifest.version,
        Operation::CreateIndex {
            new_indices: vec![seg0, bad_seg],
            removed_indices: vec![],
        },
        None,
    );
    let (res, stats) =
        with_compatibility_open_stats(CommitBuilder::new(Arc::new(fresh.clone())).execute(tx))
            .await;
    let err = res.unwrap_err();
    assert!(
        err.to_string().contains("corrupt file footer"),
        "expected corrupt file footer error from raw Operation::CreateIndex, got {err:?}"
    );
    assert_eq!(stats, (0, 0));
    let io_raw = fresh.table_state.storage.io_stats_incremental();
    assert!(
        io_raw.read_bytes < 512 * 1024,
        "raw commit CorruptFile handling must stay bounded without SmallReader; read {} bytes",
        io_raw.read_bytes
    );
}

#[tokio::test]
async fn test_tier2_fallback_zero_dimension_centroidless_ivf() {
    let test_dir = TempStrDir::default();
    let uri = format!("{}/zero_dim_ivf", test_dir.as_str());
    let mut dataset = write_float_vector_dataset(&uri, 16, 2, 64, false, None).await;
    let params = VectorIndexParams::ivf_flat(2, DistanceType::L2);

    let seg0 = build_uncommitted_segment(&mut dataset, &params, vec![0]).await;
    let mut seg1_centroidless = build_uncommitted_segment(&mut dataset, &params, vec![1]).await;

    // Strip centroids_tensor from seg1's IVF protobuf so `dimension() == 0`
    // and Tier 1 routes it sequentially to Tier 2.
    rewrite_lance_file_with_edits(
        &dataset,
        &seg1_centroidless,
        INDEX_FILE_NAME,
        |_| {},
        |buffers| {
            let ivf = pb::Ivf::decode(buffers[0].as_ref()).unwrap();
            let stripped = pb::Ivf {
                offsets: ivf.offsets,
                lengths: ivf.lengths,
                centroids_tensor: None,
                loss: ivf.loss,
                ..Default::default()
            };
            buffers[0] = Bytes::from(stripped.encode_to_vec());
        },
    )
    .await;
    refresh_segment_file_sizes(&dataset, &mut seg1_centroidless).await;

    let mut fresh = DatasetBuilder::from_uri(&uri)
        .with_session(Arc::new(Session::default()))
        .load()
        .await
        .unwrap();

    // Centroid-less IVF segment falls back to Tier 2 (full_opens == 1, max_live == 1);
    // its `vector_index_dimension` still resolves from the quantizer (16), so it
    // matches seg0 without failing or misreporting dimension 0.
    let (res, stats) = with_compatibility_open_stats(fresh.commit_existing_index_segments(
        "vector_idx",
        "vector",
        vec![
            segment_from_metadata(&seg0),
            segment_from_metadata(&seg1_centroidless),
        ],
    ))
    .await;
    res.unwrap();
    assert_eq!(stats, (1, 1));
    assert_no_vector_state_cached(&fresh, &[&seg0, &seg1_centroidless]).await;
}

#[tokio::test]
async fn test_lance_commit_hook_rebases_disjoint_untagged_vector_create_index() {
    let dir = TempStrDir::default();
    let uri = dir.to_string();
    let mut dataset = write_float_vector_dataset(&uri, 8, 4, 64, false, None).await;
    let params = VectorIndexParams::with_ivf_rq_params(
        DistanceType::L2,
        IvfBuildParams::new(2),
        RQBuildParams::with_rotation_type(1, RQRotationType::Fast),
    );
    let mut initial = Vec::new();
    for frag in 0..3u32 {
        initial.push(build_uncommitted_segment(&mut dataset, &params, vec![frag]).await);
    }
    dataset
        .commit_existing_index_segments("vector_idx", "vector", initial)
        .await
        .unwrap();

    let base = Dataset::open(&uri).await.unwrap();
    let base_version = base.version_id();
    let base_segments = base.load_indices_by_name("vector_idx").await.unwrap();
    assert_eq!(base_segments.len(), 3);
    let seg_by_frag = |frag: u32| {
        base_segments
            .iter()
            .find(|seg| {
                seg.fragment_bitmap
                    .as_ref()
                    .is_some_and(|bm| bm.contains(frag))
            })
            .unwrap()
            .clone()
    };

    // Two independent workers build disjoint replacement segments against the
    // exact same `base_version`: Worker A consolidates [0, 1]; Worker B
    // refreshes [2, 3].
    let mut worker_a_ds = base.clone();
    let seg_c = build_uncommitted_segment(&mut worker_a_ds, &params, vec![0, 1]).await;
    let mut worker_b_ds = base.clone();
    let seg_t0_next = build_uncommitted_segment(&mut worker_b_ds, &params, vec![2, 3]).await;

    let tx_a = Transaction::new(
        base_version,
        Operation::CreateIndex {
            new_indices: vec![seg_c.clone()],
            removed_indices: vec![seg_by_frag(0), seg_by_frag(1)],
        },
        None,
    );
    let tx_b = Transaction::new(
        base_version,
        Operation::CreateIndex {
            new_indices: vec![seg_t0_next.clone()],
            removed_indices: vec![seg_by_frag(2)],
        },
        None,
    );

    let after_a = CommitBuilder::new(Arc::new(base.clone()))
        .execute(tx_a)
        .await
        .unwrap();
    assert_eq!(after_a.version_id(), base_version + 1);

    // Worker B commits against stale `base` through `LanceCommitHook`,
    // exercising `check_commit_window(..., hooks.index)` and canonical
    // `compatible_vector_details`.
    let after_b = CommitBuilder::new(Arc::new(base))
        .execute(tx_b)
        .await
        .expect("disjoint untagged vector CreateIndex must rebase through LanceCommitHook");
    assert_eq!(after_b.version_id(), base_version + 2);
    let final_segments = after_b.load_indices_by_name("vector_idx").await.unwrap();
    let final_uuids: std::collections::HashSet<Uuid> =
        final_segments.iter().map(|seg| seg.uuid).collect();
    assert_eq!(
        final_uuids,
        std::collections::HashSet::from([seg_c.uuid, seg_t0_next.uuid])
    );
}
