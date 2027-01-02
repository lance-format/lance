// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Segment merge layout and recall regressions.

use super::*;
use crate::utils::test::FailingProxyStore;
use lance_index::INDEX_FILE_NAME;
use lance_io::storage::BackendWrapper;

/// Ship a merge artifact the way a Spark or Ray driver does.
///
/// The distributed tests move every artifact through serialization to prove
/// the plan/task/result types survive the hop to an executor.
fn round_trip<T: serde::Serialize + serde::de::DeserializeOwned>(value: &T) -> T {
    serde_json::from_str(&serde_json::to_string(value).unwrap()).unwrap()
}

/// Read the `packed` flag from an IVF_RQ segment's auxiliary storage file.
/// Distributed shards store row-major codes, merged segments packed codes.
async fn read_rq_segment_packed(dataset: &Dataset, uuid: &Uuid) -> bool {
    let aux_path = dataset
        .indices_dir()
        .join(uuid.to_string().as_str())
        .join(INDEX_AUXILIARY_FILE_NAME);
    let object_store = dataset.storage(None).await.unwrap();
    let scheduler = ScanScheduler::new(
        object_store.clone(),
        SchedulerConfig::max_bandwidth(object_store.as_ref()),
    );
    let reader = FileReader::try_open(
        scheduler
            .open_file(&aux_path, &CachedFileSize::unknown())
            .await
            .unwrap(),
        None,
        Arc::<DecoderPlugins>::default(),
        &LanceCache::no_cache(),
        FileReaderOptions::default(),
    )
    .await
    .unwrap();
    let storage_meta = reader
        .schema()
        .metadata
        .get(STORAGE_METADATA_KEY)
        .expect("RQ auxiliary file must carry storage metadata");
    let entries: Vec<String> = serde_json::from_str(storage_meta).unwrap();
    let meta: RabitQuantizationMetadata = serde_json::from_str(&entries[0]).unwrap();
    meta.packed
}

/// Read the `transposed` flag from a PQ segment's auxiliary storage file.
/// Distributed shards store row-major codes, merged segments column-major.
async fn read_pq_segment_transposed(dataset: &Dataset, uuid: &Uuid) -> bool {
    let aux_path = dataset
        .indices_dir()
        .join(uuid.to_string().as_str())
        .join(INDEX_AUXILIARY_FILE_NAME);
    let object_store = dataset.storage(None).await.unwrap();
    let scheduler = ScanScheduler::new(
        object_store.clone(),
        SchedulerConfig::max_bandwidth(object_store.as_ref()),
    );
    let reader = FileReader::try_open(
        scheduler
            .open_file(&aux_path, &CachedFileSize::unknown())
            .await
            .unwrap(),
        None,
        Arc::<DecoderPlugins>::default(),
        &LanceCache::no_cache(),
        FileReaderOptions::default(),
    )
    .await
    .unwrap();
    let storage_meta = reader
        .schema()
        .metadata
        .get(STORAGE_METADATA_KEY)
        .expect("PQ auxiliary file must carry storage metadata");
    let entries: Vec<String> = serde_json::from_str(storage_meta).unwrap();
    let meta: ProductQuantizationMetadata = serde_json::from_str(&entries[0]).unwrap();
    meta.transposed
}

/// Build index params for a distributed segment build of `index_type`,
/// with globally shared models (IVF centroids, PQ codebook, pinned RQ
/// rotation) so independently built segments are merge compatible.
async fn shared_model_params(dataset: &Dataset, index_type: IndexType) -> VectorIndexParams {
    match index_type {
        IndexType::IvfFlat => {
            let ivf_params = prepare_global_ivf(dataset, "vector").await;
            VectorIndexParams::with_ivf_flat_params(DistanceType::L2, ivf_params)
        }
        IndexType::IvfPq => {
            let (ivf_params, pq_params) = prepare_global_ivf_pq(dataset, "vector").await;
            VectorIndexParams::with_ivf_pq_params(DistanceType::L2, ivf_params, pq_params)
        }
        IndexType::IvfSq => {
            let ivf_params = prepare_global_ivf(dataset, "vector").await;
            VectorIndexParams::with_ivf_sq_params(
                DistanceType::L2,
                ivf_params,
                SQBuildParams::default(),
            )
        }
        IndexType::IvfRq => {
            let ivf_params = prepare_global_ivf(dataset, "vector").await;
            ivf_rq_params(ivf_params, 1)
        }
        IndexType::IvfHnswPq => {
            let (ivf_params, pq_params) = prepare_global_ivf_pq(dataset, "vector").await;
            VectorIndexParams::with_ivf_hnsw_pq_params(
                DistanceType::L2,
                ivf_params,
                HnswBuildParams::default(),
                pq_params,
            )
        }
        other => panic!("unsupported test index type: {}", other),
    }
}

/// Mean recall@K of the committed index against brute-force ground truth,
/// averaged over a deterministic query set drawn from the data.
async fn merged_index_recall(dataset: &Dataset, column: &str) -> f32 {
    // Mirrors the single-node measurement in `test_recall`: all partitions
    // probed, k large because quantized codes on random data are coarse.
    const K: usize = 100;
    const NUM_QUERIES: usize = 10;
    let query_batch = dataset
        .scan()
        .project(&[column] as &[&str])
        .unwrap()
        .limit(Some(NUM_QUERIES as i64), None)
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let vectors = query_batch[column].as_fixed_size_list();
    let mut total = 0.0f32;
    for i in 0..vectors.len() {
        let query = vectors.value(i);
        let result = dataset
            .scan()
            .with_row_id()
            .project(&["_rowid"] as &[&str])
            .unwrap()
            .nearest(column, query.as_ref(), K)
            .unwrap()
            .nprobes(TWO_FRAG_NUM_PARTITIONS)
            .try_into_batch()
            .await
            .unwrap();
        let got: HashSet<u64> = result[ROW_ID]
            .as_primitive::<UInt64Type>()
            .values()
            .iter()
            .copied()
            .collect();
        let gt = ground_truth(dataset, column, query.as_ref(), K, DistanceType::L2).await;
        total += got.intersection(&gt).count() as f32 / K as f32;
    }
    total / vectors.len() as f32
}

async fn assert_merged_index_recall(dataset: &Dataset, column: &str, min_recall: f32) {
    let recall = merged_index_recall(dataset, column).await;
    assert!(
        recall >= min_recall,
        "merged index recall {recall} < {min_recall}; codes are likely corrupt",
    );
}

#[rstest]
#[case::legacy_flat(IndexType::IvfFlat, false, false)]
#[case::flat(IndexType::IvfFlat, true, false)]
#[case::sq(IndexType::IvfSq, true, false)]
#[case::pq(IndexType::IvfPq, true, false)]
#[case::rq(IndexType::IvfRq, true, false)]
#[case::lone_rq(IndexType::IvfRq, true, true)]
#[tokio::test]
async fn test_staged_merge_filters_ivf_shards_in_their_stored_domain(
    #[case] subtype: IndexType,
    #[case] address_domain: bool,
    #[case] lone: bool,
) {
    const ROWS_PER_FRAGMENT: usize = 32;
    const ROWS: usize = 4 * ROWS_PER_FRAGMENT;
    const INDEX_NAME: &str = "vector_idx";
    let dir = TempStrDir::default();
    let (fragment, schema) = make_seeded_vector_batch(ROWS_PER_FRAGMENT);
    let batches = (0..4).map(|i| {
        let ids = (i * ROWS_PER_FRAGMENT..(i + 1) * ROWS_PER_FRAGMENT).map(|id| id as u64);
        RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(UInt64Array::from_iter_values(ids)),
                fragment["vector"].clone(),
            ],
        )
    });
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(batches.collect::<Vec<_>>(), schema),
        dir.as_str(),
        Some(WriteParams {
            max_rows_per_file: ROWS_PER_FRAGMENT,
            max_rows_per_group: ROWS_PER_FRAGMENT,
            enable_stable_row_ids: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    if address_domain {
        dataset
            .update_config([(
                crate::index::vector::VECTOR_INDEX_ROW_ADDR_DOMAIN_CONFIG_KEY,
                "true",
            )])
            .await
            .unwrap();
    }
    let vectors = fragment["vector"].as_fixed_size_list();
    let centroids = Arc::new(vectors.slice(0, 1));
    let ivf = IvfBuildParams::try_with_centroids(1, centroids).unwrap();
    // Identical vector batches yield matching SQ bounds. PQ and RQ explicitly
    // share the codebook and rotation across shards.
    let mut params = match subtype {
        IndexType::IvfFlat => VectorIndexParams::with_ivf_flat_params(DistanceType::L2, ivf),
        IndexType::IvfSq => {
            VectorIndexParams::with_ivf_sq_params(DistanceType::L2, ivf, SQBuildParams::default())
        }
        IndexType::IvfPq => VectorIndexParams::with_ivf_pq_params(
            DistanceType::L2,
            ivf,
            PQBuildParams::with_codebook(
                8,
                4,
                Arc::new(generate_random_array_with_seed::<Float32Type>(
                    DIM * 16,
                    [7; 32],
                )),
            ),
        ),
        IndexType::IvfRq => ivf_rq_params(ivf, 1),
        _ => unreachable!(),
    };
    let groups = if lone {
        // Full coverage selects the table writer, which packs RQ by default.
        params.skip_transpose(true);
        vec![vec![0, 1, 2, 3]]
    } else {
        vec![vec![0, 1, 2], vec![2, 3]]
    };
    let mut shards =
        build_segments_for_fragment_groups(&mut dataset, groups, &params, INDEX_NAME).await;
    assert!(
        shards
            .iter()
            .all(|shard| shard.results_are_row_addrs() == address_domain)
    );
    if !lone {
        // The first file physically contains fragment 2, but only the second
        // shard owns it. The merged file must contain each row once.
        assert!(shards[0].fragment_bitmap.as_mut().unwrap().remove(2));
    }
    if subtype == IndexType::IvfRq {
        assert!(!read_rq_segment_packed(&dataset, &shards[0].uuid).await);
    }
    dataset.delete("id = 33").await.unwrap();
    let merged = dataset.merge_existing_index_segments(shards).await.unwrap();
    assert_eq!(merged.results_are_row_addrs(), address_domain);
    assert_eq!(merged.fragment_bitmap.as_ref().unwrap().len(), 4);
    if subtype == IndexType::IvfRq {
        assert!(read_rq_segment_packed(&dataset, &merged.uuid).await);
    }
    let merged_uuid = merged.uuid;
    dataset
        .commit_existing_index_segments(INDEX_NAME, "vector", vec![merged])
        .await
        .unwrap();

    let query = vectors.value(0);
    let indexed = dataset
        .scan()
        .fast_search()
        .with_row_id()
        .nearest("vector", query.as_ref(), ROWS)
        .unwrap()
        .nprobes(1)
        .try_into_batch()
        .await
        .unwrap();
    let exhaustive = dataset
        .scan()
        .with_row_id()
        .nearest("vector", query.as_ref(), ROWS)
        .unwrap()
        .use_index(false)
        .try_into_batch()
        .await
        .unwrap();
    let sorted_ids = |batch: &RecordBatch| {
        let mut rows = batch[ROW_ID].as_primitive::<UInt64Type>().values().to_vec();
        rows.sort_unstable();
        rows
    };
    assert_eq!(
        sorted_ids(&indexed),
        sorted_ids(&exhaustive),
        "indexed={} exhaustive={}",
        indexed.num_rows(),
        exhaustive.num_rows(),
    );
    assert_eq!(indexed.num_rows(), ROWS - 1);

    let index = dataset
        .open_vector_index("vector", &merged_uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    let mut stored = Vec::new();
    for batch in index.partition_storage_batches(0).await.unwrap() {
        stored.extend_from_slice(batch[ROW_ID].as_primitive::<UInt64Type>().values());
    }
    assert_eq!(stored.len(), ROWS - 1);
    let row_ids = row_ids_matching(&dataset, "id >= 0").await;
    let row_addrs = row_addrs_matching(&dataset, "id >= 0").await;
    assert_ne!(row_ids, row_addrs);
    assert_eq!(
        stored.into_iter().collect::<HashSet<_>>(),
        if address_domain { row_addrs } else { row_ids },
    );
}

#[tokio::test]
async fn test_staged_merge_rejects_mixed_vector_identity_domains() {
    let dir = TempStrDir::default();
    let (mut dataset, batch) = multi_fragment_stable_row_id_dataset(dir.as_str(), 64).await;
    let centroids = Arc::new(batch["vector"].as_fixed_size_list().slice(0, 1));
    let ivf = IvfBuildParams::try_with_centroids(1, centroids).unwrap();
    let params = VectorIndexParams::with_ivf_flat_params(DistanceType::L2, ivf);
    let mut shards =
        build_segments_for_fragment_groups(&mut dataset, vec![vec![0]], &params, "vector_idx")
            .await;
    dataset
        .update_config([(
            crate::index::vector::VECTOR_INDEX_ROW_ADDR_DOMAIN_CONFIG_KEY,
            None,
        )])
        .await
        .unwrap();
    shards.extend(
        build_segments_for_fragment_groups(&mut dataset, vec![vec![1]], &params, "vector_idx")
            .await,
    );
    assert!(shards[0].results_are_row_addrs());
    assert!(!shards[1].results_are_row_addrs());
    let err = dataset
        .merge_existing_index_segments(shards)
        .await
        .unwrap_err();
    assert!(
        err.to_string()
            .contains("must all have the same index version"),
        "{err}"
    );
}

fn ivf_rq_params(ivf_params: IvfBuildParams, num_bits: u8) -> VectorIndexParams {
    // Pin one shared RaBitQ rotation so every segment's binary codes are
    // comparable when merged. Without it each segment trains an independent
    // random rotation and the merged codes are meaningless.
    let quantizer = RabitQuantizer::new_with_rotation::<Float32Type>(
        num_bits,
        TWO_FRAG_DIM as i32,
        RQRotationType::Fast,
    );
    let mut rq_params = RQBuildParams::with_rotation_type(num_bits, RQRotationType::Fast);
    rq_params.rotation = Some(quantizer.metadata_ref().clone());
    VectorIndexParams::with_ivf_rq_params(DistanceType::L2, ivf_params, rq_params)
}

#[rstest]
#[case::cleanup_succeeds(false)]
#[case::cleanup_fails(true)]
#[tokio::test]
async fn test_failed_lone_rq_shard_pack(#[case] fail_cleanup: bool) {
    let (schema, batches) = make_two_fragment_batches();
    let mut dataset = write_dataset_from_batches("memory://", schema, batches).await;
    let params = shared_model_params(&dataset, IndexType::IvfRq).await;
    let shard = build_vector_segment(&mut dataset, &params, vec![0, 1]).await;
    assert!(!read_rq_segment_packed(&dataset, &shard.uuid).await);
    let source_files = index_files(&dataset).await;

    // The remapper finishes auxiliary.idx before it writes the root index.
    let failures = Arc::new(FailingProxyStore::new());
    failures.fail_when("put", INDEX_FILE_NAME, "injected root write failure");
    if fail_cleanup {
        failures.fail_when(
            "delete",
            INDEX_AUXILIARY_FILE_NAME,
            "injected delete failure",
        );
    }
    let failing = dataset.with_backend_wrappers([failures as Arc<dyn BackendWrapper>]);
    let error = failing
        .merge_existing_index_segments(vec![shard])
        .await
        .unwrap_err();
    assert!(matches!(error.find_root(), Error::IO { .. }), "{error}");
    assert!(
        error.to_string().contains("injected root write failure"),
        "{error}"
    );

    let remaining = index_files(&dataset).await;
    if fail_cleanup {
        assert!(source_files.is_subset(&remaining));
        let (path, _) = remaining.difference(&source_files).exactly_one().unwrap();
        assert_eq!(path.filename(), Some(INDEX_AUXILIARY_FILE_NAME));
    } else {
        assert_eq!(remaining, source_files);
    }
}

/// A tree merge feeds the packed output of one merge level into the next,
/// so the merger must unpack packed IVF_RQ inputs rather than re-pack
/// them, which silently corrupts the codes and collapses recall.
#[rstest]
#[case::single_bit(1)]
#[case::multi_bit(4)]
#[tokio::test]
async fn test_merge_existing_ivf_rq_segments_compose_packed(#[case] num_bits: u8) {
    const INDEX_NAME: &str = "vector_idx";

    let test_dir = TempStrDir::default();
    let (schema, batches) = make_two_fragment_batches();
    let mut dataset = write_dataset_from_batches(test_dir.as_str(), schema, batches).await;

    let fragments = dataset.get_fragments();
    assert!(
        fragments.len() >= 4,
        "expected >=4 fragments for a tree merge, got {}",
        fragments.len()
    );

    let ivf_params = prepare_global_ivf(&dataset, "vector").await;
    let params = ivf_rq_params(ivf_params, num_bits);

    // One row-major shard per fragment (the distributed-build layout).
    let fragment_groups = fragments
        .iter()
        .map(|fragment| vec![fragment.id() as u32])
        .collect::<Vec<_>>();
    let shards =
        build_segments_for_fragment_groups(&mut dataset, fragment_groups, &params, INDEX_NAME)
            .await;
    assert_eq!(shards.len(), 4);
    for shard in &shards {
        assert!(
            !read_rq_segment_packed(&dataset, &shard.uuid).await,
            "distributed shards must store row-major (packed=false) codes",
        );
    }

    // Level 1: merge disjoint shard pairs. Each merged segment is packed.
    let merged_a = dataset
        .merge_existing_index_segments(vec![shards[0].clone(), shards[1].clone()])
        .await
        .unwrap();
    let merged_b = dataset
        .merge_existing_index_segments(vec![shards[2].clone(), shards[3].clone()])
        .await
        .unwrap();
    assert!(
        read_rq_segment_packed(&dataset, &merged_a.uuid).await
            && read_rq_segment_packed(&dataset, &merged_b.uuid).await,
        "merged IVF_RQ segments are expected to be packed (the level-2 input)",
    );

    // Level 2: both inputs are packed, exercising the unpack path.
    let final_segment = dataset
        .merge_existing_index_segments(vec![merged_a, merged_b])
        .await
        .unwrap();
    dataset
        .commit_existing_index_segments(INDEX_NAME, "vector", vec![final_segment])
        .await
        .unwrap();

    assert_merged_index_recall(&dataset, "vector", 0.4).await;
}

/// A merge mixing an already-packed segment with row-major shards must
/// honor each input's layout independently. The `multi_bit` case also
/// covers the mixed-layout and ex-code interaction.
#[rstest]
#[case::single_bit(1)]
#[case::multi_bit(4)]
#[tokio::test]
async fn test_merge_existing_ivf_rq_segments_heterogeneous(#[case] num_bits: u8) {
    const INDEX_NAME: &str = "vector_idx";

    let test_dir = TempStrDir::default();
    let (schema, batches) = make_two_fragment_batches();
    let mut dataset = write_dataset_from_batches(test_dir.as_str(), schema, batches).await;

    let fragments = dataset.get_fragments();
    assert!(fragments.len() >= 4);
    let ivf_params = prepare_global_ivf(&dataset, "vector").await;
    let params = ivf_rq_params(ivf_params, num_bits);

    let fragment_groups = fragments
        .iter()
        .map(|fragment| vec![fragment.id() as u32])
        .collect::<Vec<_>>();
    let shards =
        build_segments_for_fragment_groups(&mut dataset, fragment_groups, &params, INDEX_NAME)
            .await;

    // One packed segment (from a prior merge) plus two row-major shards.
    let merged = dataset
        .merge_existing_index_segments(vec![shards[0].clone(), shards[1].clone()])
        .await
        .unwrap();
    assert!(read_rq_segment_packed(&dataset, &merged.uuid).await);
    assert!(!read_rq_segment_packed(&dataset, &shards[2].uuid).await);

    let final_segment = dataset
        .merge_existing_index_segments(vec![merged, shards[2].clone(), shards[3].clone()])
        .await
        .unwrap();
    dataset
        .commit_existing_index_segments(INDEX_NAME, "vector", vec![final_segment])
        .await
        .unwrap();

    assert_merged_index_recall(&dataset, "vector", 0.4).await;
}

/// Composing merges to 3+ levels feeds a packed-of-packed segment into the
/// merger, exercising the unpack path at every level of the tree.
#[tokio::test]
async fn test_merge_existing_ivf_rq_segments_three_level_compose() {
    const INDEX_NAME: &str = "vector_idx";

    let test_dir = TempStrDir::default();
    let (schema, batches) = make_two_fragment_batches();
    // 8 fragments so a 3-level binary merge tree has disjoint inputs at each level.
    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema);
    let mut dataset = Dataset::write(
        reader,
        test_dir.as_str(),
        Some(WriteParams {
            // Eight fragments, so a three-level binary merge tree has disjoint
            // inputs at every level.
            max_rows_per_file: TWO_FRAG_NUM_ROWS / 8,
            mode: WriteMode::Overwrite,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let fragments = dataset.get_fragments();
    assert!(
        fragments.len() >= 8,
        "expected >=8 fragments, got {}",
        fragments.len()
    );
    let ivf_params = prepare_global_ivf(&dataset, "vector").await;
    let params = ivf_rq_params(ivf_params, 1);

    let groups = fragments
        .iter()
        .take(8)
        .map(|fragment| vec![fragment.id() as u32])
        .collect::<Vec<_>>();
    let shards =
        build_segments_for_fragment_groups(&mut dataset, groups, &params, INDEX_NAME).await;

    // Level 1: 8 row-major shards -> 4 packed segments.
    let mut level = Vec::new();
    for pair in shards.chunks(2) {
        level.push(
            dataset
                .merge_existing_index_segments(pair.to_vec())
                .await
                .unwrap(),
        );
    }
    // Levels 2 and 3: merge packed-of-packed down to a single segment.
    while level.len() > 1 {
        let mut next = Vec::new();
        for pair in level.chunks(2) {
            for seg in pair {
                assert!(read_rq_segment_packed(&dataset, &seg.uuid).await);
            }
            next.push(
                dataset
                    .merge_existing_index_segments(pair.to_vec())
                    .await
                    .unwrap(),
            );
        }
        level = next;
    }
    dataset
        .commit_existing_index_segments(INDEX_NAME, "vector", level)
        .await
        .unwrap();

    assert_merged_index_recall(&dataset, "vector", 0.4).await;
}

/// NULL vectors are filtered at index build, so they never reach the merge.
/// This guards that the compose/tree merge still produces a correct index
/// when the underlying data carries nulls (and partitions vary in size).
#[tokio::test]
async fn test_merge_existing_ivf_rq_segments_with_null_vectors() {
    const INDEX_NAME: &str = "vector_idx";

    let ids = Arc::new(UInt64Array::from_iter_values(0..TWO_FRAG_NUM_ROWS as u64));
    let inner =
        generate_random_array_with_range::<Float32Type>(TWO_FRAG_NUM_ROWS * TWO_FRAG_DIM, 0.0..1.0);
    let item_field = Arc::new(Field::new("item", DataType::Float32, true));
    // Every 7th vector is null.
    let nulls = NullBuffer::from_iter((0..TWO_FRAG_NUM_ROWS).map(|i| !i.is_multiple_of(7)));
    let vectors = Arc::new(FixedSizeListArray::new(
        item_field,
        TWO_FRAG_DIM as i32,
        Arc::new(inner),
        Some(nulls),
    ));
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::UInt64, false),
        Field::new("vector", vectors.data_type().clone(), true),
    ]));
    let batch = RecordBatch::try_new(schema.clone(), vec![ids, vectors]).unwrap();

    let test_dir = TempStrDir::default();
    let mut dataset = write_dataset_from_batches(test_dir.as_str(), schema, vec![batch]).await;

    let fragments = dataset.get_fragments();
    assert!(fragments.len() >= 4);
    let ivf_params = prepare_global_ivf(&dataset, "vector").await;
    let params = ivf_rq_params(ivf_params, 1);

    let fragment_groups = fragments
        .iter()
        .map(|fragment| vec![fragment.id() as u32])
        .collect::<Vec<_>>();
    let shards =
        build_segments_for_fragment_groups(&mut dataset, fragment_groups, &params, INDEX_NAME)
            .await;

    let merged_a = dataset
        .merge_existing_index_segments(vec![shards[0].clone(), shards[1].clone()])
        .await
        .unwrap();
    let merged_b = dataset
        .merge_existing_index_segments(vec![shards[2].clone(), shards[3].clone()])
        .await
        .unwrap();
    let final_segment = dataset
        .merge_existing_index_segments(vec![merged_a, merged_b])
        .await
        .unwrap();
    dataset
        .commit_existing_index_segments(INDEX_NAME, "vector", vec![final_segment])
        .await
        .unwrap();

    assert_merged_index_recall(&dataset, "vector", 0.4).await;
}

/// Merged inputs must be re-mergeable for every IVF storage layout so the
/// merge composes into a tree. PQ-backed merged segments store column-major
/// codes that must be transposed back on re-read, the analog of the packed
/// RQ case. The final heterogeneous merge mixes one merged input with
/// row-major shards, exercising the per-shard layout flags.
///
/// PQ recall on this uniform random data tops out near 0.24 even
/// single-node, so the usual 0.5 floor is unreachable here. The 0.15
/// threshold sits between a correct merge (~0.24) and the double-transpose
/// corruption signature (~0.07), stable with an unseeded codebook RNG.
// IVF_SQ is absent: each SQ shard trains its own bounds and no shared SQ
// model can be pinned, so the merge fails closed on a bounds mismatch. See
// test_merge_existing_ivf_sq_segments_rejects_mismatched_bounds.
#[rstest]
#[case::ivf_flat(IndexType::IvfFlat, 0.95)]
#[case::ivf_pq(IndexType::IvfPq, 0.15)]
#[case::ivf_hnsw_pq(IndexType::IvfHnswPq, 0.15)]
#[tokio::test]
async fn test_merge_existing_ivf_segments_compose(
    #[case] index_type: IndexType,
    #[case] min_recall: f32,
) {
    const INDEX_NAME: &str = "vector_idx";

    let test_dir = TempStrDir::default();
    let (schema, batches) = make_two_fragment_batches();
    let mut dataset = write_dataset_from_batches(test_dir.as_str(), schema, batches).await;

    let fragments = dataset.get_fragments();
    assert!(
        fragments.len() >= 4,
        "expected >=4 fragments for a tree merge, got {}",
        fragments.len()
    );

    let params = shared_model_params(&dataset, index_type).await;

    // One row-major shard per fragment (the distributed-build layout).
    let fragment_groups = fragments
        .iter()
        .map(|fragment| vec![fragment.id() as u32])
        .collect::<Vec<_>>();
    let shards =
        build_segments_for_fragment_groups(&mut dataset, fragment_groups, &params, INDEX_NAME)
            .await;
    assert_eq!(shards.len(), 4);
    let is_pq_backed = matches!(index_type, IndexType::IvfPq | IndexType::IvfHnswPq);
    if is_pq_backed {
        for shard in &shards {
            assert!(
                !read_pq_segment_transposed(&dataset, &shard.uuid).await,
                "distributed shards must store row-major (transposed=false) codes",
            );
        }
    }

    // Level 1: merge disjoint shard pairs.
    let merged_a = dataset
        .merge_existing_index_segments(vec![shards[0].clone(), shards[1].clone()])
        .await
        .unwrap();
    let merged_b = dataset
        .merge_existing_index_segments(vec![shards[2].clone(), shards[3].clone()])
        .await
        .unwrap();
    if is_pq_backed {
        assert!(
            read_pq_segment_transposed(&dataset, &merged_a.uuid).await
                && read_pq_segment_transposed(&dataset, &merged_b.uuid).await,
            "merged PQ segments are expected to be transposed (the level-2 input)",
        );
    }

    // Level 2: both inputs are merged segments. For PQ this exercises the
    // untranspose path.
    let final_segment = dataset
        .merge_existing_index_segments(vec![merged_a.clone(), merged_b])
        .await
        .unwrap();
    dataset
        .commit_existing_index_segments(INDEX_NAME, "vector", vec![final_segment])
        .await
        .unwrap();

    assert_merged_index_recall(&dataset, "vector", min_recall).await;

    // Heterogeneous: one merged (query-optimized layout) input mixed with
    // row-major shards in a single merge call.
    let heterogeneous = dataset
        .merge_existing_index_segments(vec![merged_a, shards[2].clone(), shards[3].clone()])
        .await
        .unwrap();
    dataset
        .commit_existing_index_segments(INDEX_NAME, "vector", vec![heterogeneous])
        .await
        .unwrap();

    assert_merged_index_recall(&dataset, "vector", min_recall).await;
}

/// SQ shards trained under per-fragment filters can learn different bounds
/// while the merged file carries a single ScalarQuantizationMetadata, so
/// the merge must fail closed on a bounds mismatch instead of decoding
/// later shards against the first shard's bounds. The fragments draw from
/// disjoint value ranges so the bounds genuinely differ.
#[tokio::test]
async fn test_merge_existing_ivf_sq_segments_rejects_mismatched_bounds() {
    const INDEX_NAME: &str = "vector_idx";
    const ROWS_PER_RANGE: usize = 512;

    // Two row groups drawn from disjoint value ranges. Written as separate
    // fragments so a per-fragment SQ build sees only one range and learns bounds
    // that cannot match the other shard's.
    let mut ids: Vec<u64> = Vec::with_capacity(ROWS_PER_RANGE * 2);
    let mut values: Vec<f32> = Vec::with_capacity(ROWS_PER_RANGE * 2 * TWO_FRAG_DIM);
    for (group, range) in [(0usize, 0.0f32..1.0f32), (1usize, 100.0f32..101.0f32)] {
        let group_values =
            generate_random_array_with_range::<Float32Type>(ROWS_PER_RANGE * TWO_FRAG_DIM, range);
        values.extend(group_values.values().iter().copied());
        ids.extend(
            ((group * ROWS_PER_RANGE) as u64..((group + 1) * ROWS_PER_RANGE) as u64)
                .collect::<Vec<_>>(),
        );
    }

    let ids = Arc::new(UInt64Array::from_iter_values(ids));
    let vectors = Arc::new(
        FixedSizeListArray::try_new_from_values(Float32Array::from(values), TWO_FRAG_DIM as i32)
            .unwrap(),
    );
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::UInt64, false),
        Field::new("vector", vectors.data_type().clone(), false),
    ]));
    let batch = RecordBatch::try_new(schema.clone(), vec![ids, vectors]).unwrap();

    let test_dir = TempStrDir::default();
    let batches = RecordBatchIterator::new(vec![Ok(batch)].into_iter(), schema);
    let mut dataset = Dataset::write(
        batches,
        test_dir.as_str(),
        Some(WriteParams {
            // One fragment per value range, so each SQ shard trains on one range.
            max_rows_per_file: ROWS_PER_RANGE,
            mode: WriteMode::Overwrite,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let fragments = dataset.get_fragments();
    assert_eq!(
        fragments.len(),
        2,
        "expected one fragment per value range, got {}",
        fragments.len()
    );

    // Shared IVF centroids, so the ONLY thing that differs across the two shards is
    // the independently trained scalar quantizer.
    let ivf_params = prepare_global_ivf(&dataset, "vector").await;
    let params = VectorIndexParams::with_ivf_sq_params(
        DistanceType::L2,
        ivf_params,
        SQBuildParams::default(),
    );
    let fragment_groups = fragments
        .iter()
        .map(|fragment| vec![fragment.id() as u32])
        .collect::<Vec<_>>();
    let shards =
        build_segments_for_fragment_groups(&mut dataset, fragment_groups, &params, INDEX_NAME)
            .await;
    assert_eq!(shards.len(), 2);

    let err = dataset
        .merge_existing_index_segments(vec![shards[0].clone(), shards[1].clone()])
        .await
        .expect_err(
            "merging SQ shards trained on separated value ranges must fail closed \
                 rather than decode later shards against the first shard's bounds",
        );
    let message = err.to_string();
    assert!(
        (message.contains("different") && message.contains("scalar quantizer"))
            || message.contains("SQ quantizer metadata mismatch"),
        "error should identify the scalar quantizer mismatch, got: {message}"
    );
}

/// Distributed optimize round trip: the coordinator plans disjoint merge
/// tasks, workers run each one independently, and the coordinator commits
/// every merged segment at once. The second round consumes the merged
/// outputs of the first, requiring composable merges. The PQ threshold is
/// 0.15 for the reason in `test_merge_existing_ivf_segments_compose`.
// IVF_SQ is absent: each SQ shard trains its own bounds and no shared SQ
// model can be pinned, so the merge fails closed on a bounds mismatch. See
// test_merge_existing_ivf_sq_segments_rejects_mismatched_bounds.
#[rstest]
#[case::ivf_flat(IndexType::IvfFlat, 0.95)]
#[case::ivf_pq(IndexType::IvfPq, 0.15)]
#[case::ivf_rq(IndexType::IvfRq, 0.4)]
#[tokio::test]
async fn test_plan_index_segment_merge_two_rounds(
    #[case] index_type: IndexType,
    #[case] min_recall: f32,
) {
    const INDEX_NAME: &str = "vector_idx";

    let test_dir = TempStrDir::default();
    let (schema, batches) = make_two_fragment_batches();
    let mut dataset = write_dataset_from_batches(test_dir.as_str(), schema, batches).await;

    let fragments = dataset.get_fragments();
    assert!(
        fragments.len() >= 4,
        "expected >=4 fragments for two merge rounds, got {}",
        fragments.len()
    );

    let params = shared_model_params(&dataset, index_type).await;

    let fragment_groups = fragments
        .iter()
        .map(|fragment| vec![fragment.id() as u32])
        .collect::<Vec<_>>();
    let shards =
        build_segments_for_fragment_groups(&mut dataset, fragment_groups, &params, INDEX_NAME)
            .await;
    assert_eq!(shards.len(), 4);
    dataset
        .commit_existing_index_segments(INDEX_NAME, "vector", shards)
        .await
        .unwrap();

    // Round 1: plan on the coordinator, run each task as a worker would. The
    // artifacts cross a driver-to-executor boundary as JSON in production, so
    // every hop here goes through serde to prove they survive it.
    let plan = round_trip(
        &dataset
            .plan_index_segment_merge(INDEX_NAME, 2, None)
            .await
            .unwrap(),
    );
    assert_eq!(plan.tasks.len(), 2);
    assert_eq!(plan.read_version, dataset.manifest.version);
    assert_eq!(plan.source_frontier.len(), 4);
    let mut results = Vec::with_capacity(plan.tasks.len());
    for task in &plan.tasks {
        assert_eq!(task.sources.len(), 2);
        results.push(round_trip(
            &dataset
                .execute_index_merge_task(&plan, task.task_id)
                .await
                .unwrap(),
        ));
    }
    dataset
        .commit_index_merge_results(&plan, results)
        .await
        .unwrap();
    assert_eq!(
        dataset
            .load_indices_by_name(INDEX_NAME)
            .await
            .unwrap()
            .len(),
        2
    );

    // Round 2: the plan now covers the packed outputs of round 1. A bounded
    // fan-out round leaves several terminal segments, so reducing the index to
    // one root takes another round against a fresh plan.
    let plan = round_trip(
        &dataset
            .plan_index_segment_merge(INDEX_NAME, 2, None)
            .await
            .unwrap(),
    );
    assert_eq!(plan.tasks.len(), 1);
    let result = dataset.execute_index_merge_task(&plan, 0).await.unwrap();
    dataset
        .commit_index_merge_results(&plan, vec![result])
        .await
        .unwrap();
    assert_eq!(
        dataset
            .load_indices_by_name(INDEX_NAME)
            .await
            .unwrap()
            .len(),
        1
    );

    assert_merged_index_recall(&dataset, "vector", min_recall).await;
}

/// Workers reopen the dataset at the version their plan pinned.
///
/// Merging against the pinned snapshot means an append landing mid-round
/// neither invalidates the round nor leaks rows into a segment that never
/// read them. The appended fragment stays unindexed and is answered by
/// the flat fallback until the next build.
#[tokio::test]
async fn test_execute_index_merge_task_uses_pinned_snapshot() {
    const INDEX_NAME: &str = "vector_idx";

    let test_dir = TempStrDir::default();
    let (schema, batches) = make_two_fragment_batches();
    let mut dataset = write_dataset_from_batches(test_dir.as_str(), schema.clone(), batches).await;

    let params = shared_model_params(&dataset, IndexType::IvfFlat).await;
    let fragment_groups = dataset
        .get_fragments()
        .iter()
        .map(|fragment| vec![fragment.id() as u32])
        .collect::<Vec<_>>();
    let planned_fragments = fragment_groups.len();
    let shards =
        build_segments_for_fragment_groups(&mut dataset, fragment_groups, &params, INDEX_NAME)
            .await;
    dataset
        .commit_existing_index_segments(INDEX_NAME, "vector", shards)
        .await
        .unwrap();

    let plan = round_trip(
        &dataset
            .plan_index_segment_merge(INDEX_NAME, 2, None)
            .await
            .unwrap(),
    );
    let pinned_version = plan.read_version;

    // The table moves on while the workers are still running.
    let (_, more_batches) = make_two_fragment_batches();
    let appended = RecordBatchIterator::new(more_batches.into_iter().map(Ok), schema);
    dataset = Dataset::write(
        appended,
        test_dir.as_str(),
        Some(WriteParams {
            max_rows_per_file: 500,
            mode: WriteMode::Append,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert!(dataset.manifest.version > pinned_version);
    assert!(dataset.get_fragments().len() > planned_fragments);

    let mut results = Vec::with_capacity(plan.tasks.len());
    for task in &plan.tasks {
        let result = round_trip(
            &dataset
                .execute_index_merge_task(&plan, task.task_id)
                .await
                .unwrap(),
        );
        assert_eq!(
            result.read_version, pinned_version,
            "the worker must merge at the pinned version, not its own"
        );
        assert_eq!(
            result.output.fragment_ids,
            task.coverage(),
            "the merged segment must claim exactly what its sources claimed, so the \
                 fragment appended mid-round stays unindexed"
        );
        results.push(result);
    }

    dataset
        .commit_index_merge_results(&plan, results)
        .await
        .unwrap();
    assert_eq!(
        dataset
            .load_indices_by_name(INDEX_NAME)
            .await
            .unwrap()
            .len(),
        plan.tasks.len(),
        "each task publishes one terminal segment"
    );

    assert_merged_index_recall(&dataset, "vector", 0.95).await;
}

/// A partial round can finish out of order. The next merge must still carry
/// the oldest source version, not whichever output happens to be first.
#[tokio::test]
async fn test_partial_round_with_different_source_versions() {
    let test_dir = TempStrDir::default();
    let (schema, batches) = make_two_fragment_batches();
    let mut dataset = write_dataset_from_batches(test_dir.as_str(), schema, batches).await;
    let params = shared_model_params(&dataset, IndexType::IvfFlat).await;
    let groups = dataset
        .get_fragments()
        .iter()
        .map(|fragment| vec![fragment.id() as u32])
        .collect::<Vec<_>>();
    for group in groups {
        let build_name = format!("build_fragment_{}", group[0]);
        let mut shards =
            build_segments_for_fragment_groups(&mut dataset, vec![group], &params, &build_name)
                .await;
        shards[0].name = "vector_idx".to_string();
        dataset
            .commit_existing_index_segments("vector_idx", "vector", vec![shards.remove(0)])
            .await
            .unwrap();
    }
    let plan = dataset
        .plan_index_segment_merge("vector_idx", 2, None)
        .await
        .unwrap();
    let result = dataset.execute_index_merge_task(&plan, 1).await.unwrap();
    dataset
        .commit_index_merge_results(&plan, vec![result])
        .await
        .unwrap();
    let result = dataset.execute_index_merge_task(&plan, 0).await.unwrap();
    dataset
        .commit_index_merge_results(&plan, vec![result])
        .await
        .unwrap();
    let plan = dataset
        .plan_index_segment_merge("vector_idx", 4, None)
        .await
        .unwrap();
    let result = dataset.execute_index_merge_task(&plan, 0).await.unwrap();
    dataset
        .commit_index_merge_results(&plan, vec![result])
        .await
        .unwrap();
}

/// The details blob names the RQ family but not its rotation signs, so a
/// forged output can keep the same shape while decoding different codes.
/// Admission must fence the durable quantizer, not just the details.
#[tokio::test]
async fn test_commit_rejects_changed_rq_rotation() {
    let test_dir = TempStrDir::default();
    let (schema, batches) = make_two_fragment_batches();
    let mut dataset = write_dataset_from_batches(test_dir.as_str(), schema, batches).await;
    let params = shared_model_params(&dataset, IndexType::IvfRq).await;
    let groups = dataset
        .get_fragments()
        .iter()
        .map(|fragment| vec![fragment.id() as u32])
        .collect::<Vec<_>>();
    let shards =
        build_segments_for_fragment_groups(&mut dataset, groups, &params, "vector_idx").await;
    dataset
        .commit_existing_index_segments("vector_idx", "vector", shards)
        .await
        .unwrap();
    let plan = dataset
        .plan_index_segment_merge("vector_idx", 4, None)
        .await
        .unwrap();
    let result = dataset.execute_index_merge_task(&plan, 0).await.unwrap();
    let store = dataset.storage(None).await.unwrap();
    let path = dataset
        .indices_dir()
        .join(result.output.uuid.to_string())
        .join(INDEX_AUXILIARY_FILE_NAME);
    let mut bytes = store.read_one_all(&path).await.unwrap().to_vec();
    let key = b"fast_rotation_signs";
    let locations = bytes
        .windows(key.len())
        .enumerate()
        .filter_map(|(i, value)| (value == key).then_some(i + key.len()))
        .collect::<Vec<_>>();
    assert!(!locations.is_empty());
    for location in locations {
        let mut i = location + bytes[location..].iter().position(|&b| b == b'[').unwrap() + 1;
        while bytes[i] != b']' {
            if bytes[i].is_ascii_digit() && !bytes[i + 1].is_ascii_digit() {
                bytes[i] = if bytes[i] == b'0' { b'1' } else { b'0' };
            }
            i += 1;
        }
    }
    store.put(&path, &bytes).await.unwrap();
    let outcome = dataset
        .commit_index_merge_results(&plan, vec![result])
        .await;
    assert!(
        outcome.is_err(),
        "an output with another RQ rotation must be rejected: {outcome:?}"
    );
}

/// `ProductQuantizationMetadata::codebook` is skipped by serde, so the fence
/// must decode the durable global buffer before comparing models.
#[tokio::test]
async fn test_commit_rejects_changed_pq_codebook() {
    use prost::Message;

    let test_dir = TempStrDir::default();
    let (schema, batches) = make_two_fragment_batches();
    let mut dataset = write_dataset_from_batches(test_dir.as_str(), schema, batches).await;
    let params = shared_model_params(&dataset, IndexType::IvfPq).await;
    let groups = dataset
        .get_fragments()
        .iter()
        .map(|fragment| vec![fragment.id() as u32])
        .collect::<Vec<_>>();
    let shards =
        build_segments_for_fragment_groups(&mut dataset, groups, &params, "vector_idx").await;
    dataset
        .commit_existing_index_segments("vector_idx", "vector", shards)
        .await
        .unwrap();
    let plan = dataset
        .plan_index_segment_merge("vector_idx", 4, None)
        .await
        .unwrap();
    let result = dataset.execute_index_merge_task(&plan, 0).await.unwrap();
    let store = dataset.storage(None).await.unwrap();
    let path = dataset
        .indices_dir()
        .join(result.output.uuid.to_string())
        .join(INDEX_AUXILIARY_FILE_NAME);
    let scheduler = ScanScheduler::new(
        store.clone(),
        SchedulerConfig::max_bandwidth(store.as_ref()),
    );
    let reader = FileReader::try_open(
        scheduler
            .open_file(&path, &CachedFileSize::unknown())
            .await
            .unwrap(),
        None,
        Arc::<DecoderPlugins>::default(),
        &LanceCache::no_cache(),
        FileReaderOptions::default(),
    )
    .await
    .unwrap();
    let entries: Vec<String> =
        serde_json::from_str(reader.schema().metadata.get(STORAGE_METADATA_KEY).unwrap()).unwrap();
    let metadata: ProductQuantizationMetadata = serde_json::from_str(&entries[0]).unwrap();
    let descriptor = &reader.metadata().file_buffers[metadata.codebook_position];
    let original = reader
        .read_global_buffer(metadata.codebook_position as u32)
        .await
        .unwrap();
    let mut tensor = lance_index::pb::Tensor::decode(original).unwrap();
    assert_eq!(
        tensor.data_type,
        lance_index::pb::tensor::DataType::Float32 as i32
    );
    let (values, _) = tensor.data.as_chunks_mut::<4>();
    for value in values {
        value.copy_from_slice(&1000.0f32.to_le_bytes());
    }
    let replacement = tensor.encode_to_vec();
    assert_eq!(replacement.len(), descriptor.size as usize);
    let mut bytes = store.read_one_all(&path).await.unwrap().to_vec();
    let start = descriptor.position as usize;
    bytes[start..start + replacement.len()].copy_from_slice(&replacement);
    store.put(&path, &bytes).await.unwrap();
    let outcome = dataset
        .commit_index_merge_results(&plan, vec![result])
        .await;
    assert!(
        outcome.is_err(),
        "different durable PQ codebook must be rejected: {outcome:?}"
    );
}

/// The RQ model is written both under `lance:rabit` and inside
/// `storage_metadata`, and queries read the latter. Mutating only the
/// `storage_metadata` copy must still be rejected.
#[tokio::test]
async fn test_commit_rejects_changed_storage_metadata_rq_rotation() {
    let test_dir = TempStrDir::default();
    let (schema, batches) = make_two_fragment_batches();
    let mut dataset = write_dataset_from_batches(test_dir.as_str(), schema, batches).await;
    let params = shared_model_params(&dataset, IndexType::IvfRq).await;
    let groups = dataset
        .get_fragments()
        .iter()
        .map(|fragment| vec![fragment.id() as u32])
        .collect::<Vec<_>>();
    let shards =
        build_segments_for_fragment_groups(&mut dataset, groups, &params, "vector_idx").await;
    dataset
        .commit_existing_index_segments("vector_idx", "vector", shards)
        .await
        .unwrap();
    let plan = dataset
        .plan_index_segment_merge("vector_idx", 4, None)
        .await
        .unwrap();
    let result = dataset.execute_index_merge_task(&plan, 0).await.unwrap();
    let store = dataset.storage(None).await.unwrap();
    let path = dataset
        .indices_dir()
        .join(result.output.uuid.to_string())
        .join(INDEX_AUXILIARY_FILE_NAME);
    let mut bytes = store.read_one_all(&path).await.unwrap().to_vec();
    let storage_key = b"storage_metadata";
    let storage_start = bytes
        .windows(storage_key.len())
        .position(|window| window == storage_key)
        .unwrap()
        + storage_key.len();
    let signs_key = b"fast_rotation_signs";
    let signs_start = storage_start
        + bytes[storage_start..]
            .windows(signs_key.len())
            .position(|window| window == signs_key)
            .unwrap()
        + signs_key.len();
    let mut i = signs_start
        + bytes[signs_start..]
            .iter()
            .position(|&b| b == b'[')
            .unwrap()
        + 1;
    while bytes[i] != b']' {
        if bytes[i].is_ascii_digit() && !bytes[i + 1].is_ascii_digit() {
            bytes[i] = if bytes[i] == b'0' { b'1' } else { b'0' };
        }
        i += 1;
    }
    store.put(&path, &bytes).await.unwrap();
    let outcome = dataset
        .commit_index_merge_results(&plan, vec![result])
        .await;
    assert!(
        outcome.is_err(),
        "an output with changed storage_metadata rotation signs must be rejected: {outcome:?}"
    );
}

async fn read_segment_ivf_lengths(dataset: &Dataset, uuid: &Uuid) -> Vec<u32> {
    use prost::Message;

    let aux_path = dataset
        .indices_dir()
        .join(uuid.to_string().as_str())
        .join(INDEX_AUXILIARY_FILE_NAME);
    let object_store = dataset.storage(None).await.unwrap();
    let scheduler = ScanScheduler::new(
        object_store.clone(),
        SchedulerConfig::max_bandwidth(object_store.as_ref()),
    );
    let reader = FileReader::try_open(
        scheduler
            .open_file(&aux_path, &CachedFileSize::unknown())
            .await
            .unwrap(),
        None,
        Arc::<DecoderPlugins>::default(),
        &LanceCache::no_cache(),
        FileReaderOptions::default(),
    )
    .await
    .unwrap();
    let ivf_pos: usize = reader
        .schema()
        .metadata
        .get(lance_index::vector::ivf::storage::IVF_METADATA_KEY)
        .expect("PQ auxiliary file must carry IVF metadata")
        .parse()
        .unwrap();
    let buf = reader.read_global_buffer(ivf_pos as u32).await.unwrap();
    let ivf = lance_index::pb::Ivf::decode(buf).unwrap();
    ivf.lengths
}

#[tokio::test]
async fn test_ivf_pq_distributed_merge_with_deletions_reclaims_session_spills() {
    use lance_index::vector::distributed::index_merger::with_merge_window_byte_budget_for_test;
    use lance_io::spill::LocalSpillStore;

    const INDEX_NAME: &str = "vector_pq_spill_idx";
    const NUM_ROWS: usize = 1024;
    const ROWS_PER_FRAG: usize = 256;
    const DIM: usize = 32;

    let test_dir = TempStrDir::default();
    let spill_parent = tempfile::tempdir().unwrap();
    let spill_store = Arc::new(
        LocalSpillStore::new()
            .unwrap()
            .with_parent_dir(spill_parent.path()),
    );
    let metrics = spill_store.metrics();

    // Build a skewed 4-fragment dataset: 80% of rows (id % 5 != 0) cluster around +10.0
    // (oversized hotspot partition 1) and 20% (id % 5 == 0) around -10.0 (partition 0).
    let mut rng = rand::rngs::StdRng::seed_from_u64(0x1D24_9055);
    let ids = Arc::new(UInt64Array::from_iter_values(0..NUM_ROWS as u64));
    let mut values = Vec::with_capacity(NUM_ROWS * DIM);
    for row_id in 0..NUM_ROWS {
        let center = if row_id % 5 == 0 { -10.0f32 } else { 10.0f32 };
        for _ in 0..DIM {
            values.push(center + rng.random_range(-0.4f32..0.4f32));
        }
    }
    let vectors = Arc::new(
        FixedSizeListArray::try_new_from_values(Float32Array::from(values), DIM as i32).unwrap(),
    );
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::UInt64, false),
        Field::new("vector", vectors.data_type().clone(), false),
    ]));
    let batch = RecordBatch::try_new(schema.clone(), vec![ids, vectors]).unwrap();

    let session = Arc::new(Session::default().with_spill_store(spill_store));
    let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
    let mut dataset = Dataset::write(
        reader,
        test_dir.as_str(),
        Some(WriteParams {
            max_rows_per_file: ROWS_PER_FRAG,
            enable_stable_row_ids: true,
            session: Some(session.clone()),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let mut centroid_vals = Vec::with_capacity(2 * DIM);
    centroid_vals.extend(std::iter::repeat_n(-10.0f32, DIM));
    centroid_vals.extend(std::iter::repeat_n(10.0f32, DIM));
    let centroids = Arc::new(
        FixedSizeListArray::try_new_from_values(Float32Array::from(centroid_vals), DIM as i32)
            .unwrap(),
    );
    let ivf_params = IvfBuildParams::try_with_centroids(2, centroids).unwrap();
    let (_, pq_params) = prepare_ivf_pq(&dataset, "vector", DIM, 2, 8, 8, 4, 7).await;
    let params = VectorIndexParams::with_ivf_pq_params(DistanceType::L2, ivf_params, pq_params);

    let fragment_groups = dataset
        .get_fragments()
        .iter()
        .map(|f| vec![f.id() as u32])
        .collect::<Vec<_>>();
    assert_eq!(fragment_groups.len(), 4);
    let shards =
        build_segments_for_fragment_groups(&mut dataset, fragment_groups, &params, INDEX_NAME)
            .await;
    dataset
        .commit_existing_index_segments(INDEX_NAME, "vector", shards)
        .await
        .unwrap();

    // Round 1: merge 4 row-major shards into two already-transposed PQ segments.
    let plan1 = dataset
        .plan_index_segment_merge(INDEX_NAME, 2, None)
        .await
        .unwrap();
    let mut results1 = Vec::new();
    for task in &plan1.tasks {
        results1.push(
            dataset
                .execute_index_merge_task(&plan1, task.task_id)
                .await
                .unwrap(),
        );
    }
    dataset
        .commit_index_merge_results(&plan1, results1)
        .await
        .unwrap();
    let round1_indices = dataset.load_indices_by_name(INDEX_NAME).await.unwrap();
    assert_eq!(round1_indices.len(), 2);
    let mut pre_hot_rows = 0u32;
    let mut pre_total_rows = 0u32;
    for idx in &round1_indices {
        assert!(read_pq_segment_transposed(&dataset, &idx.uuid).await);
        let lengths = read_segment_ivf_lengths(&dataset, &idx.uuid).await;
        assert_eq!(lengths.len(), 2);
        pre_hot_rows += lengths[1];
        pre_total_rows += lengths.iter().sum::<u32>();
    }
    assert_eq!(pre_total_rows as usize, NUM_ROWS);
    assert!(
        pre_hot_rows > 700,
        "expected oversized hotspot partition 1, got {pre_hot_rows}"
    );

    // Delete noncontiguous rows across BOTH partitions (including inside the oversized
    // hotspot partition 1, since 7 is coprime to 5).
    dataset.delete("id % 7 = 0").await.unwrap();
    let expected_surviving_total = (0..NUM_ROWS).filter(|id| id % 7 != 0).count();
    let expected_surviving_hot = (0..NUM_ROWS)
        .filter(|id| id % 5 != 0 && id % 7 != 0)
        .count();

    let plan2 = dataset
        .plan_index_segment_merge(INDEX_NAME, 2, None)
        .await
        .unwrap();
    assert_eq!(plan2.tasks.len(), 1);

    // Force an oversized-partition budget (512 bytes) so the distributed worker MUST
    // take `PartitionWork::StreamDirect`, exercising both SpillPqPartitionUntransposer
    // and SpillPqPartitionTransposer through the dataset session's SpillStore.
    let before_worker = metrics.snapshot();
    assert_eq!(before_worker.live_files, 0);
    let result2 = with_merge_window_byte_budget_for_test(512, async {
        dataset.execute_index_merge_task(&plan2, 0).await.unwrap()
    })
    .await;
    let after_worker = metrics.snapshot();
    // 2 oversized partitions across 2 transposed source shards:
    // - source SpillPqPartitionUntransposer allocates 2 files * 2 shards * 2 partitions = 8 files
    // - output SpillPqPartitionTransposer allocates 2 files * 2 partitions = 4 files
    // Total = 12 files (strictly > 4 output-only max and > 8 source-only max), proving both
    // source untranspose and output transpose spilled through the dataset session SpillStore.
    let worker_files = after_worker
        .files_created
        .saturating_sub(before_worker.files_created);
    assert_eq!(
        worker_files, 12,
        "distributed worker StreamDirect must spill both source untranspose (8 files) and \
         output transpose (4 files) through session SpillStore \
         (before={before_worker:?}, after={after_worker:?})"
    );
    assert!(
        after_worker.bytes_written > before_worker.bytes_written,
        "distributed worker must write spilled bytes through session SpillStore \
         (before={before_worker:?}, after={after_worker:?})"
    );
    assert_eq!(
        after_worker.live_files, 0,
        "worker spills must be reclaimed before returning: {after_worker:?}"
    );
    assert_eq!(
        after_worker.charged_bytes, 0,
        "worker charged bytes must return to 0: {after_worker:?}"
    );

    // Coordinator commit validation must separately spill through the session SpillStore
    // when digesting output + transposed source segments.
    with_merge_window_byte_budget_for_test(512, async {
        dataset
            .commit_index_merge_results(&plan2, vec![result2])
            .await
            .unwrap()
    })
    .await;
    let after_commit = metrics.snapshot();
    assert!(
        after_commit.files_created > after_worker.files_created,
        "coordinator commit validation must spill through session SpillStore \
         (after_worker={after_worker:?}, after_commit={after_commit:?})"
    );
    assert!(
        after_commit.bytes_written > after_worker.bytes_written,
        "coordinator commit validation must write spilled bytes through session SpillStore \
         (after_worker={after_worker:?}, after_commit={after_commit:?})"
    );
    assert_eq!(
        after_commit.live_files, 0,
        "all coordinator spills must be reclaimed: {after_commit:?}"
    );
    assert_eq!(
        after_commit.charged_bytes, 0,
        "charged bytes must return to 0 after commit: {after_commit:?}"
    );

    let final_indices = dataset.load_indices_by_name(INDEX_NAME).await.unwrap();
    assert_eq!(final_indices.len(), 1);
    assert!(read_pq_segment_transposed(&dataset, &final_indices[0].uuid).await);
    let final_lengths = read_segment_ivf_lengths(&dataset, &final_indices[0].uuid).await;
    assert_eq!(final_lengths.len(), 2);
    assert_eq!(
        final_lengths.iter().sum::<u32>() as usize,
        expected_surviving_total
    );
    assert_eq!(
        final_lengths[1] as usize, expected_surviving_hot,
        "deletions inside oversized hotspot partition 1 must be reflected accurately"
    );
    assert!(final_lengths[1] < pre_hot_rows);
    assert_merged_index_recall(&dataset, "vector", 0.15).await;

    let spill_dir_entries: Vec<_> = std::fs::read_dir(spill_parent.path())
        .unwrap()
        .collect::<std::io::Result<Vec<_>>>()
        .unwrap();
    for entry in &spill_dir_entries {
        if entry.path().is_dir() {
            let nested = std::fs::read_dir(entry.path()).unwrap().count();
            assert_eq!(
                nested,
                0,
                "expected no leaked spill files inside {:?}",
                entry.path()
            );
        }
    }
}
