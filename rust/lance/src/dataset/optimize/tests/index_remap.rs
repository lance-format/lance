// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Compaction tests for the index remap contract area.

use super::*;
use crate::dataset::NewColumnTransform;
use crate::dataset::builder::DatasetBuilder;
use crate::index::vector::VECTOR_INDEX_ROW_ADDR_DOMAIN_CONFIG_KEY;
use crate::utils::test::FailingProxyStore;
use lance_core::ROW_ADDR;
use lance_index::scalar::btree::BTREE_LOOKUP_NAME;
use lance_io::storage::StorageParams;

#[rstest]
#[case::current(false)]
#[case::stale(true)]
#[tokio::test]
async fn test_remap_segments_after_concurrent_update(#[case] is_stale: bool) {
    let mut batches = lance_datagen::gen_batch()
        .col("id", lance_datagen::array::step::<Int32Type>())
        .col("value", lance_datagen::array::step::<Int32Type>())
        .col("other", lance_datagen::array::step::<Int32Type>())
        .col(
            "vec",
            lance_datagen::array::rand_vec::<Float32Type>(Dimension::from(8)),
        )
        .into_reader_rows(RowCount::from(200), BatchCount::from(2));
    let batch = batches.next().unwrap().unwrap();
    let schema = batch.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema.clone()),
        "memory://",
        None,
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &["id"],
            IndexType::ZoneMap,
            None,
            &ScalarIndexParams::default(),
            false,
        )
        .await
        .unwrap();
    let options = CompactionOptions {
        defer_index_remap: true,
        ..Default::default()
    };

    // The first deferred compaction must itself rebase over an update.
    let mut compactor = dataset.clone();
    UpdateBuilder::new(Arc::new(dataset))
        .update_where("id % 5 = 0")
        .unwrap()
        .set("value", "-1")
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap();
    compact_files(&mut compactor, options.clone(), None)
        .await
        .unwrap();
    let mut dataset = compactor;
    let batch = batches.next().unwrap().unwrap().slice(0, 100);
    dataset
        .append(RecordBatchIterator::new(vec![Ok(batch)], schema), None)
        .await
        .unwrap();
    if dataset.frag_reuse_index().await.unwrap().is_some() {
        remapping::remap_column_index(&mut dataset, &["id"], None)
            .await
            .unwrap();
        cleanup_frag_reuse_index(&mut dataset).await.unwrap();
    }
    dataset
        .create_index(
            &["vec"],
            IndexType::Vector,
            None,
            &VectorIndexParams::ivf_flat(1, DistanceType::L2),
            false,
        )
        .await
        .unwrap();
    compact_files(&mut dataset, options, None).await.unwrap();
    let updated = UpdateBuilder::new(Arc::new(dataset))
        .update_where("id % 5 = 0")
        .unwrap()
        .set("other", "-1")
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap();
    let mut dataset = (*updated.new_dataset).clone();
    dataset.optimize_indices(&Default::default()).await.unwrap();
    let segments = load_all_indices(&dataset).await.unwrap();
    let segments = segments
        .iter()
        .filter(|index| index.name == "vec_idx")
        .collect::<Vec<_>>();
    assert_eq!(segments.len(), 2);

    let mut remapper = dataset.clone();
    let updated = UpdateBuilder::new(Arc::new(dataset))
        .update_where("id % 5 = 0")
        .unwrap()
        .set("value", "-2")
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap();
    let current_segments = load_all_indices(&updated.new_dataset).await.unwrap();
    assert!(
        current_segments
            .iter()
            .all(|index| index.uuid != segments[1].uuid),
        "the update removes the empty delta before the remap rebases"
    );
    if !is_stale {
        remapper = (*updated.new_dataset).clone();
    }
    remapping::remap_column_index(&mut remapper, &["vec"], None)
        .await
        .unwrap();
    assert_eq!(
        remapper.manifest.version,
        updated.new_dataset.manifest.version + 1,
        "only the surviving segment needs a remap commit"
    );
    let segments_after = load_all_indices(&remapper).await.unwrap();
    assert_eq!(
        segments_after
            .iter()
            .filter(|index| index.name == "vec_idx")
            .count(),
        1
    );
    assert!(
        segments
            .iter()
            .all(|before| segments_after.iter().all(|after| before.uuid != after.uuid)),
        "the surviving segment is remapped and the empty delta stays removed"
    );
    cleanup_frag_reuse_index(&mut remapper).await.unwrap();
    assert_eq!(remapper.count_rows(None).await.unwrap(), 300);
    assert_eq!(
        remapper
            .count_rows(Some("value = -2".into()))
            .await
            .unwrap(),
        60,
        "the concurrent update must survive the remap"
    );
    let query = vec![0.0; 8];
    assert_eq!(
        exact_knn_ids(&remapper, &query, 10, true).await,
        exact_knn_ids(&remapper, &query, 10, false).await,
        "IVF_FLAT must retain exact recall after remapping and cleanup"
    );
}

#[rstest]
#[case::missing_lookup(false)]
#[case::read_failure_after_planning(true)]
#[tokio::test]
async fn compaction_propagates_index_open_error(#[case] fail_after_planning: bool) {
    let dir = TempStrDir::default();
    let uri = url::Url::from_directory_path(dir.as_str())
        .unwrap()
        .as_str()
        .replacen("file:", "file-object-store:", 1);
    let mut original = lance_datagen::gen_batch()
        .col("i", lance_datagen::array::step::<Int32Type>())
        .into_dataset(&uri, FragmentCount::from(2), FragmentRowCount::from(2))
        .await
        .unwrap();
    create_scalar_index(&mut original, "i", false).await;
    let storage = original.storage(None).await.unwrap();
    let indices = read_manifest_indexes(&storage, original.manifest_location(), &original.manifest)
        .await
        .unwrap();
    let [index] = indices.as_slice() else {
        panic!("expected a single BTree segment");
    };
    assert_eq!(
        index.fragment_bitmap,
        Some(RoaringBitmap::from_iter([0, 1]))
    );

    let failing = Arc::new(FailingProxyStore::new());
    let mut dataset = DatasetBuilder::from_uri(&uri)
        .with_store_params(StorageParams {
            backend_wrappers: vec![failing.clone()],
            ..Default::default()
        })
        .load()
        .await
        .unwrap();
    let options = CompactionOptions::default();
    if fail_after_planning {
        let tasks = execute_compaction_plan(&dataset, &options).await;
        failing.fail_when("get_opts", BTREE_LOOKUP_NAME, "injected BTree read failure");
        let error = commit_compaction(
            &mut dataset,
            tasks,
            Arc::new(DatasetIndexRemapperOptions::default()),
            &options,
        )
        .await
        .unwrap_err();
        assert!(matches!(error.find_root(), Error::IO { .. }), "{error:?}");
        assert!(
            error.to_string().contains("injected BTree read failure"),
            "{error}"
        );
    } else {
        let lookup = original
            .indices_dir()
            .join(index.uuid.to_string())
            .join(BTREE_LOOKUP_NAME);
        storage.delete(&lookup).await.unwrap();
        let error = compact_files(&mut dataset, options, None)
            .await
            .unwrap_err();
        assert!(error.is_not_found(), "{error:?}");
        assert!(error.to_string().contains(BTREE_LOOKUP_NAME), "{error}");
    }

    let latest = Dataset::open(&uri).await.unwrap();
    let stored = read_manifest_indexes(&storage, latest.manifest_location(), &latest.manifest)
        .await
        .unwrap();
    assert_eq!(latest.fragments(), original.fragments());
    assert_eq!(stored, indices);
}

#[rstest::rstest]
#[tokio::test]
async fn test_stable_row_indices(#[values(false, true)] row_addr_domain: bool) {
    // Validate behavior of indices after compaction with stable row ids.
    let mut data_gen = BatchGenerator::new()
        .col(Box::new(
            RandomVector::new().vec_width(16).named("vec".to_owned()),
        ))
        .col(Box::new(IncrementingInt32::new().named("i".to_owned())));
    let mut dataset = Dataset::write(
        data_gen.batch(500),
        "memory://test/table",
        Some(WriteParams {
            enable_stable_row_ids: true,
            max_rows_per_file: 100, // 5 files
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    if row_addr_domain {
        dataset
            .update_config([(VECTOR_INDEX_ROW_ADDR_DOMAIN_CONFIG_KEY, "true")])
            .await
            .unwrap();
    }

    // Delete first 110 rows so rowids != final rowaddrs
    // First 100 rows deletes first file. Next 10 deletes part of second
    // file, so we will trigger the with deletions code path.
    dataset.delete("i < 110").await.unwrap();

    dataset
        .create_index(
            &["i"],
            IndexType::Scalar,
            Some("scalar".into()),
            &ScalarIndexParams::default(),
            false,
        )
        .await
        .unwrap();
    let params = VectorIndexParams::ivf_pq(1, 8, 1, MetricType::L2, 50);
    dataset
        .create_index(
            &["vec"],
            IndexType::Vector,
            Some("vector".into()),
            &params,
            false,
        )
        .await
        .unwrap();

    async fn index_by_name(dataset: &Dataset) -> HashMap<String, Uuid> {
        let mut by_name = HashMap::new();
        for index in dataset.load_indices().await.unwrap().iter() {
            if let Some(existing) = by_name.insert(index.name.clone(), index.uuid) {
                panic!(
                    "index name {:?} is not unique: segments {existing} and {} share it",
                    index.name, index.uuid
                );
            }
        }
        by_name
    }
    let indices = index_by_name(&dataset).await;

    async fn vector_query(dataset: &Dataset) -> RecordBatch {
        let mut scanner = dataset.scan();

        let query = Float32Array::from(vec![0.0f32; 16]);
        scanner
            .nearest("vec", &query, 10)
            .unwrap()
            .project(&["i"])
            .unwrap();

        scanner.try_into_batch().await.unwrap()
    }

    async fn scalar_query(dataset: &Dataset) -> RecordBatch {
        let mut scanner = dataset.scan();

        scanner.filter("i = 100").unwrap().project(&["i"]).unwrap();

        scanner.try_into_batch().await.unwrap()
    }

    let before_vec_result = vector_query(&dataset).await;
    let before_scalar_result = scalar_query(&dataset).await;

    let options = CompactionOptions {
        target_rows_per_fragment: 180,
        ..Default::default()
    };
    let _metrics = compact_files(&mut dataset, options, None).await.unwrap();

    // An address-domain index under stable row ids (BTree for the scalar
    // one, and the vector one when the dataset opts in) supports remap, so
    // eager compaction remaps it in place: a new uuid, but full coverage of
    // the live fragments -- unlike an index whose type cannot remap (ZoneMap,
    // BloomFilter, FM; see
    // `test_addr_domain_index_after_compaction_with_stable_row_ids`).
    // Without the opt-in the vector index stays in the row-id domain: stable
    // row ids survive the rewrite on their own, so it follows its data for
    // free and keeps its uuid.
    let current_indices = index_by_name(&dataset).await;
    if row_addr_domain {
        assert_ne!(current_indices["vector"], indices["vector"]);
    } else {
        assert_eq!(current_indices["vector"], indices["vector"]);
    }
    assert_ne!(current_indices["scalar"], indices["scalar"]);

    let live_fragments: RoaringBitmap = dataset.fragments().iter().map(|f| f.id as u32).collect();
    let loaded = dataset.load_indices().await.unwrap();
    let remapped: &[&str] = if row_addr_domain {
        &["scalar", "vector"]
    } else {
        &["scalar"]
    };
    for &name in remapped {
        let index = loaded.iter().find(|index| index.name == name).unwrap();
        assert_eq!(
            index.effective_fragment_bitmap(&live_fragments),
            Some(live_fragments.clone()),
            "{name} must still cover every live fragment"
        );
    }

    let after_vec_result = vector_query(&dataset).await;
    assert_eq!(before_vec_result, after_vec_result);

    let after_scalar_result = scalar_query(&dataset).await;
    assert_eq!(before_scalar_result, after_scalar_result);
}
/// Regression test for https://github.com/lance-format/lance/issues/8076
///
/// Coverage must follow physical row addresses after compaction. The index
/// either remaps its addresses or loses coverage of the rewritten fragments.
#[rstest]
#[case::zone_map(BuiltinIndexType::ZoneMap, IndexType::ZoneMap, "i", "i > 0", 199)]
#[case::bloom_filter(BuiltinIndexType::BloomFilter, IndexType::BloomFilter, "i", "i = 0", 1)]
#[case::fm(
    BuiltinIndexType::Fm,
    IndexType::Fm,
    "text",
    "contains(text, 'needle')",
    100
)]
#[tokio::test]
async fn test_addr_domain_index_after_compaction_with_stable_row_ids(
    #[case] builtin: BuiltinIndexType,
    #[case] index_type: IndexType,
    #[case] indexed_column: &str,
    #[case] query: &str,
    #[case] expected_rows: usize,
    #[values(false, true)] defer_index_remap: bool,
) {
    let mut dataset = lance_datagen::gen_batch()
        .col("i", lance_datagen::array::step::<Int32Type>())
        .col(
            "text",
            lance_datagen::array::cycle_utf8_literals(&["needle", "haystack"]),
        )
        .into_ram_dataset_with_params(
            FragmentCount::from(2),
            FragmentRowCount::from(100),
            Some(WriteParams {
                enable_stable_row_ids: true,
                max_rows_per_file: 100,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

    dataset
        .create_index(
            &[indexed_column],
            index_type,
            Some("addr_idx".to_string()),
            &ScalarIndexParams::for_builtin(builtin),
            false,
        )
        .await
        .unwrap();

    let options = CompactionOptions {
        defer_index_remap,
        ..Default::default()
    };
    let metrics = compact_files(&mut dataset, options, None).await.unwrap();
    assert_eq!(metrics.fragments_removed, 2);

    let live_fragments: RoaringBitmap = dataset.fragments().iter().map(|f| f.id as u32).collect();
    let index = dataset
        .load_indices()
        .await
        .unwrap()
        .iter()
        .find(|index| index.name == "addr_idx")
        .expect("index must survive compaction")
        .clone();
    let covered = index.effective_fragment_bitmap(&live_fragments);
    if defer_index_remap || index_type == IndexType::Fm {
        // Deferred indices translate on read; eager FM remaps the stored addresses.
        assert_eq!(covered, Some(live_fragments));
    } else {
        // The index only knows the pre-compaction fragments, so it must not claim
        // to cover the fragment they were rewritten into.
        assert!(
            covered.is_none_or(|covered| covered.is_empty()),
            "compaction must not point an address-domain index at the fragments it wrote"
        );
    }

    let mut scanner = dataset.scan();
    scanner.filter(query).unwrap();
    if index_type == IndexType::Fm {
        let plan = scanner.explain_plan(false).await.unwrap();
        assert!(plan.contains("ScalarIndexQuery"), "{plan}");
    }
    let matched = scanner.try_into_batch().await.unwrap();
    assert_eq!(matched.num_rows(), expected_rows);
}
#[tokio::test]
async fn test_remap_index_after_compaction() {
    let mut data_gen = BatchGenerator::new()
        .col(Box::new(
            RandomVector::new().vec_width(128).named("vec".to_owned()),
        ))
        .col(Box::new(IncrementingInt32::new().named("i".to_owned())));

    let mut dataset = Dataset::write(
        data_gen.batch(6_000),
        "memory://test/table",
        Some(WriteParams {
            max_rows_per_file: 1_000, // 6 files
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    // Create a index to be remapped
    let index_name = Some("scalar".into());
    dataset
        .create_index(
            &["i"],
            IndexType::Scalar,
            index_name.clone(),
            &ScalarIndexParams::default(),
            false,
        )
        .await
        .unwrap();

    let options = CompactionOptions {
        target_rows_per_fragment: 2_000,
        defer_index_remap: true,
        ..Default::default()
    };

    // Remap without a frag reuse index should yield unsupported
    let Some(scalar_index) = dataset.load_index_by_name("scalar").await.unwrap() else {
        panic!("scalar index must be available");
    };

    let result = remapping::remap_column_index(&mut dataset, &["i"], index_name.clone()).await;
    assert!(matches!(result, Err(Error::NotSupported { .. })));

    let plan = plan_compaction(&dataset, &options).await.unwrap();

    // Commit each rewrite task separately to simulate 3 compaction runs
    // being accumulated in the fragment reuse index
    for task in plan.tasks().iter() {
        let rewrite_result = rewrite_files(Cow::Borrowed(&dataset), task.clone(), &options)
            .await
            .unwrap();

        commit_compaction(
            &mut dataset,
            Vec::from([rewrite_result]),
            Arc::new(DatasetIndexRemapperOptions::default()),
            &options,
        )
        .await
        .unwrap();
    }

    // Load and verify the fragment reuse index content
    let Some(frag_reuse_index_meta) = dataset
        .load_index_by_name(FRAG_REUSE_INDEX_NAME)
        .await
        .unwrap()
    else {
        panic!("Fragment reuse index must be available");
    };
    let frag_reuse_details = load_frag_reuse_index_details(&dataset, &frag_reuse_index_meta)
        .await
        .unwrap();
    let frag_reuse_index =
        open_frag_reuse_index(frag_reuse_index_meta.uuid, frag_reuse_details.as_ref())
            .await
            .unwrap();

    assert_eq!(frag_reuse_index.details.versions.len(), plan.tasks().len());

    // Check auto-remap
    let mut all_fragment_bitmap = RoaringBitmap::new();
    dataset.fragments().iter().for_each(|f| {
        all_fragment_bitmap.insert(f.id as u32);
    });
    let Some(scalar_index_before_remap) = dataset.load_index_by_name("scalar").await.unwrap()
    else {
        panic!("scalar index must be available");
    };
    assert_eq!(
        scalar_index_before_remap.fragment_bitmap.unwrap(),
        all_fragment_bitmap
    );

    // Trigger index remap
    remapping::remap_column_index(&mut dataset, &["i"], index_name.clone())
        .await
        .unwrap();

    // Compare against original index
    let indices = read_manifest_indexes(
        &dataset.table_state.storage,
        &dataset.table_state.manifest_location,
        &dataset.manifest,
    )
    .await
    .unwrap();
    let Some(remapped_scalar_index) = indices.into_iter().find(|idx| idx.name == "scalar") else {
        panic!("scalar index must be available");
    };
    assert_ne!(remapped_scalar_index.uuid, scalar_index.uuid);
    assert_eq!(
        remapped_scalar_index.fragment_bitmap.unwrap(),
        all_fragment_bitmap
    );
}
#[tokio::test]
async fn test_read_bitmap_index_with_defer_index_remap() {
    // Create a dataset with categorical values
    let mut dataset = lance_datagen::gen_batch()
        .col(
            "vec",
            lance_datagen::array::rand_vec::<Float32Type>(Dimension::from(128)),
        )
        .col(
            "category",
            lance_datagen::array::cycle::<Int32Type>(vec![1, 2, 3]),
        )
        .into_ram_dataset(FragmentCount::from(6), FragmentRowCount::from(1000))
        .await
        .unwrap();

    // Get initial counts for each category
    let count1 = dataset
        .count_rows(Some("category = 1".to_owned()))
        .await
        .unwrap();
    let count2 = dataset
        .count_rows(Some("category = 2".to_owned()))
        .await
        .unwrap();
    let count3 = dataset
        .count_rows(Some("category = 3".to_owned()))
        .await
        .unwrap();

    // Create a bitmap index on the category column
    let index_name = Some("category_idx".into());
    dataset
        .create_index(
            &["category"],
            IndexType::Bitmap,
            index_name.clone(),
            &ScalarIndexParams::default(),
            false,
        )
        .await
        .unwrap();
    let indices = dataset.load_indices().await.unwrap();
    let original_index = indices
        .iter()
        .find(|idx| idx.name == "category_idx")
        .unwrap();

    // Run compaction with deferred index remapping
    let options = CompactionOptions {
        target_rows_per_fragment: 2_000,
        defer_index_remap: true,
        ..Default::default()
    };

    let metrics = compact_files(&mut dataset, options, None).await.unwrap();
    assert!(metrics.fragments_removed > 0);
    assert!(metrics.fragments_added > 0);

    // Verify the index UUID is unchanged (it should not be remapped yet)
    let Some(current_index) = dataset.load_index_by_name("category_idx").await.unwrap() else {
        panic!("category index must be available");
    };
    assert_eq!(current_index.uuid, original_index.uuid);

    // Verify that scans still work correctly and return the same counts
    assert_eq!(
        dataset
            .count_rows(Some("category = 1".to_owned()))
            .await
            .unwrap(),
        count1
    );
    assert_eq!(
        dataset
            .count_rows(Some("category = 2".to_owned()))
            .await
            .unwrap(),
        count2
    );
    assert_eq!(
        dataset
            .count_rows(Some("category = 3".to_owned()))
            .await
            .unwrap(),
        count3
    );

    // Verify that after index creation and compaction, scan uses bitmap index scan
    let mut scanner = dataset.scan();
    scanner.filter("category = 1").unwrap();
    scanner.project::<String>(&[]).unwrap().with_row_id();
    let plan = scanner.explain_plan(false).await.unwrap();
    assert!(
        plan.contains("ScalarIndexQuery: query=[category = 1]@category_idx(Bitmap)"),
        "Expected index query in plan: {}",
        plan
    );
}
/// A zone map is built over `_rowaddr`, so a rewrite invalidates every
/// address it stores. Stable row ids do not save it: they spare the
/// row-id-domain indices a remap, not this one.
///
/// Without a deferred remap there is nothing to repair those addresses with,
/// so the rewritten fragments are dropped from its coverage and the scanner
/// falls back to a full scan. Answers stay correct; the index stops earning
/// its keep.
#[tokio::test]
async fn test_zonemap_loses_coverage_compacting_stable_row_ids() {
    let mut dataset = zonemap_stable_row_id_dataset("memory://").await;

    compact_files(
        &mut dataset,
        CompactionOptions {
            target_rows_per_fragment: 512,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();

    assert!(
        dataset
            .load_index_by_name(FRAG_REUSE_INDEX_NAME)
            .await
            .unwrap()
            .is_none(),
        "an eager compaction writes no fragment-reuse index"
    );
    assert!(
        zonemap_coverage(&dataset).await.is_empty(),
        "coverage should have been dropped rather than followed"
    );
    assert_zonemap_answers_match_scan(&dataset).await;
}
/// When a remap-capable index (BTree) shares a stable-row-id table with a
/// ZoneMap, an eager compaction must still remap the BTree in place and
/// drop the ZoneMap's coverage of the rewritten fragments -- the same
/// outcome as each index alone -- even though `DatasetIndexRemapper`
/// never opens the ZoneMap to find that out (it isn't
/// `supports_eager_remap`, so it's excluded up front rather than opened
/// and found to report `RemapResult::Drop`).
#[tokio::test]
async fn test_eager_compaction_remaps_btree_and_drops_zonemap_coverage_together() {
    let mut dataset = zonemap_stable_row_id_dataset("memory://").await;
    dataset
        .create_index(
            &["id"],
            IndexType::BTree,
            Some("id_idx".into()),
            &ScalarIndexParams::default(),
            false,
        )
        .await
        .unwrap();
    let id_idx_before = dataset.load_indices_by_name("id_idx").await.unwrap();
    assert_eq!(id_idx_before.len(), 1);

    compact_files(
        &mut dataset,
        CompactionOptions {
            target_rows_per_fragment: 512,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();

    assert!(
        dataset
            .load_index_by_name(FRAG_REUSE_INDEX_NAME)
            .await
            .unwrap()
            .is_none(),
        "an eager compaction writes no fragment-reuse index"
    );

    let id_idx_after = dataset.load_indices_by_name("id_idx").await.unwrap();
    assert_eq!(id_idx_after.len(), 1);
    assert_ne!(
        id_idx_before[0].uuid, id_idx_after[0].uuid,
        "the BTree must be remapped onto the rewritten fragments"
    );
    assert!(
        zonemap_coverage(&dataset).await.is_empty(),
        "the ZoneMap's coverage should have been dropped rather than remapped"
    );

    assert_zonemap_answers_match_scan(&dataset).await;
    let mut by_id = dataset.scan();
    by_id.filter("id = 7").unwrap();
    by_id.project(&["id"]).unwrap();
    assert_eq!(
        by_id.try_into_batch().await.unwrap()["id"]
            .as_primitive::<Int32Type>()
            .values(),
        &[7],
    );
}
/// The deletion sits at a non-zero offset of fragment 0 and the matches span
/// every fragment, so an address the index fails to translate loses rows.
#[rstest]
#[case::zone_map(AddressIndex::ZoneMap)]
#[case::bloom_filter(AddressIndex::BloomFilter)]
#[tokio::test]
async fn test_read_address_index_with_defer_index_remap(
    #[case] address_index: AddressIndex,
    #[values(false, true)] enable_stable_row_ids: bool,
) {
    let dir = TempStrDir::default();
    let batch = arrow_array::record_batch!(
        ("id", Int32, (0..12).collect::<Vec<_>>()),
        (
            "value",
            Int64,
            [
                Some(0),
                None,
                Some(20),
                Some(30),
                Some(40),
                None,
                Some(60),
                Some(70),
                Some(80),
                None,
                Some(100),
                Some(110)
            ]
        )
    )
    .unwrap();
    let reader = RecordBatchIterator::new([Ok(batch.clone())], batch.schema());
    let mut dataset = Dataset::write(
        reader,
        dir.as_str(),
        Some(WriteParams {
            max_rows_per_file: 4,
            max_rows_per_group: 4,
            enable_stable_row_ids,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.get_fragments().len(), 3);
    address_index.create(&mut dataset, false).await;
    dataset.delete("id = 1").await.unwrap();

    let metrics = compact_files(
        &mut dataset,
        CompactionOptions {
            target_rows_per_fragment: 512,
            defer_index_remap: true,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    assert_eq!(metrics.fragments_removed, 3);
    assert_eq!(metrics.fragments_added, 1);
    assert!(dataset.frag_reuse_index().await.unwrap().is_some());
    assert_index_answers(&dataset, &address_index.cases(false)).await;

    let mut dataset = Dataset::open(dir.as_str()).await.unwrap();
    assert_index_answers(&dataset, &address_index.cases(false)).await;

    let merged = dataset
        .merge_existing_index_segments(dataset.load_indices_by_name("addr_idx").await.unwrap())
        .await
        .unwrap();
    dataset
        .commit_existing_index_segments("addr_idx", address_index.column(), vec![merged])
        .await
        .unwrap();
    assert_index_answers(&dataset, &address_index.cases(false)).await;

    let appended = arrow_array::record_batch!(
        ("id", Int32, [12, 13, 14, 15]),
        ("value", Int64, [None, Some(130), None, Some(150)])
    )
    .unwrap();
    dataset
        .append(
            RecordBatchIterator::new([Ok(appended.clone())], appended.schema()),
            None,
        )
        .await
        .unwrap();
    dataset
        .optimize_indices(&lance_index::optimize::OptimizeOptions::merge(1))
        .await
        .unwrap();
    assert_index_answers(&dataset, &address_index.cases(true)).await;

    address_index.create(&mut dataset, true).await;
    assert_index_answers(&dataset, &address_index.cases(true)).await;
}
#[rstest]
#[tokio::test]
async fn test_read_fm_index_with_defer_index_remap(#[values(false, true)] has_deletions: bool) {
    let dir = TempStrDir::default();
    let batch = arrow_array::record_batch!(
        ("id", Int32, (0..12).collect::<Vec<_>>()),
        (
            "text",
            Utf8,
            [
                Some("needle alpha"),
                None,
                Some("needle deleted"),
                Some("haystack"),
                Some("needle"),
                Some("haystack"),
                Some("needle"),
                Some("haystack"),
                Some("needle"),
                None,
                Some("needle needle"),
                Some("haystack")
            ]
        )
    )
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        dir.as_str(),
        Some(WriteParams {
            max_rows_per_file: 4,
            max_rows_per_group: 4,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.get_fragments().len(), 3);
    dataset
        .create_index(
            &["text"],
            IndexType::Fm,
            Some("addr_idx".to_string()),
            &ScalarIndexParams::for_builtin(BuiltinIndexType::Fm),
            false,
        )
        .await
        .unwrap();
    if has_deletions {
        dataset.delete("id = 2").await.unwrap();
    }
    let cases = [
        (
            "contains(text, 'needle')",
            (0..12)
                .step_by(2)
                .filter(|id| !has_deletions || *id != 2)
                .collect(),
        ),
        (
            "contains(text, 'deleted')",
            if has_deletions { vec![] } else { vec![2] },
        ),
        ("contains(text, 'haystack')", vec![3, 5, 7, 11]),
        ("contains(text, 'absent')", vec![]),
    ];
    assert_index_answers(&dataset, &cases).await;

    let metrics = compact_files(
        &mut dataset,
        CompactionOptions {
            defer_index_remap: true,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    assert_eq!(metrics.fragments_removed, 3);
    assert_eq!(metrics.fragments_added, 1);
    let fri = dataset
        .load_index_by_name(FRAG_REUSE_INDEX_NAME)
        .await
        .unwrap()
        .expect("deferred compaction must record a fragment reuse index");
    assert_eq!(fri.index_version, 0);
    assert_index_answers(&dataset, &cases).await;

    let reopened = Dataset::open(dir.as_str()).await.unwrap();
    assert_index_answers(&reopened, &cases).await;
}

#[tokio::test]
async fn test_read_btree_index_with_defer_index_remap() {
    // Create a dataset with an incremental ID column
    let mut dataset = lance_datagen::gen_batch()
        .col(
            "vec",
            lance_datagen::array::rand_vec::<Float32Type>(Dimension::from(128)),
        )
        .col("id", lance_datagen::array::step::<Int32Type>())
        .into_ram_dataset(FragmentCount::from(110), FragmentRowCount::from(1000))
        .await
        .unwrap();

    // Get initial counts for some ID ranges
    let count_low = dataset
        .count_rows(Some("id < 1000".to_owned()))
        .await
        .unwrap();
    let count_mid = dataset
        .count_rows(Some("id >= 2000 and id < 3000".to_owned()))
        .await
        .unwrap();
    let count_high = dataset
        .count_rows(Some("id >= 5000".to_owned()))
        .await
        .unwrap();

    // Create a btree index on the id column
    let index_name = Some("id_idx".into());
    dataset
        .create_index(
            &["id"],
            IndexType::BTree,
            index_name.clone(),
            &ScalarIndexParams::default(),
            false,
        )
        .await
        .unwrap();
    let indices = dataset.load_indices().await.unwrap();
    let original_index = indices.iter().find(|idx| idx.name == "id_idx").unwrap();

    // Run compaction with deferred index remapping
    let options = CompactionOptions {
        target_rows_per_fragment: 50_000,
        defer_index_remap: true,
        ..Default::default()
    };

    let metrics = compact_files(&mut dataset, options, None).await.unwrap();
    assert!(metrics.fragments_removed > 0);
    assert!(metrics.fragments_added > 0);

    // Verify the index UUID is unchanged (it should not be remapped yet)
    let Some(current_index) = dataset.load_index_by_name("id_idx").await.unwrap() else {
        panic!("id index must be available");
    };
    assert_eq!(current_index.uuid, original_index.uuid);

    // Verify that scans still work correctly and return the same counts
    assert_eq!(
        dataset
            .count_rows(Some("id < 1000".to_owned()))
            .await
            .unwrap(),
        count_low
    );
    assert_eq!(
        dataset
            .count_rows(Some("id >= 2000 and id < 3000".to_owned()))
            .await
            .unwrap(),
        count_mid
    );
    assert_eq!(
        dataset
            .count_rows(Some("id >= 5000".to_owned()))
            .await
            .unwrap(),
        count_high
    );

    // Verify that after index creation and compaction, scan uses btree index scan
    let mut scanner = dataset.scan();
    scanner.filter("id >= 2000 and id < 3000").unwrap();
    scanner.project::<String>(&[]).unwrap().with_row_id();
    let plan = scanner.explain_plan(false).await.unwrap();
    assert!(
        plan.contains("ScalarIndexQuery: query=[id >= 2000 && id < 3000]@id_idx(BTree)"),
        "Expected scalar index query in plan: {}",
        plan
    );
}
#[rstest]
#[case(IndexRemapMode::Compact)]
#[case(IndexRemapMode::Direct)]
#[tokio::test]
async fn test_btree_index_remap_after_compaction(#[case] index_remap_mode: IndexRemapMode) {
    let mut dataset = lance_datagen::gen_batch()
        .col(
            "vec",
            lance_datagen::array::rand_vec::<Float32Type>(Dimension::from(32)),
        )
        .col("id", lance_datagen::array::step::<Int32Type>())
        .into_ram_dataset(FragmentCount::from(6), FragmentRowCount::from(1000))
        .await
        .unwrap();

    // Delete rows scattered across fragments so the remap must drop some old
    // addresses and shift the survivors.
    dataset.delete("id % 10 == 0").await.unwrap();

    dataset
        .create_index(
            &["id"],
            IndexType::BTree,
            Some("id_idx".into()),
            &ScalarIndexParams::default(),
            false,
        )
        .await
        .unwrap();

    let count_low = dataset
        .count_rows(Some("id < 1000".to_owned()))
        .await
        .unwrap();
    let count_mid = dataset
        .count_rows(Some("id >= 2000 and id < 3000".to_owned()))
        .await
        .unwrap();
    let count_high = dataset
        .count_rows(Some("id >= 5000".to_owned()))
        .await
        .unwrap();

    let options = CompactionOptions {
        target_rows_per_fragment: 50_000,
        index_remap_mode,
        ..Default::default()
    };
    let metrics = compact_files(&mut dataset, options, None).await.unwrap();
    assert!(metrics.fragments_removed > 0);
    assert!(metrics.fragments_added > 0);

    // The index was remapped inline and must still drive scans.
    let mut scanner = dataset.scan();
    scanner.filter("id >= 2000 and id < 3000").unwrap();
    scanner.project::<String>(&[]).unwrap().with_row_id();
    let plan = scanner.explain_plan(false).await.unwrap();
    assert!(
        plan.contains("ScalarIndexQuery: query=[id >= 2000 && id < 3000]@id_idx(BTree)"),
        "Expected scalar index query in plan: {}",
        plan
    );

    // Counts resolved through the remapped index match the pre-compaction
    // values in both remap modes.
    assert_eq!(
        dataset
            .count_rows(Some("id < 1000".to_owned()))
            .await
            .unwrap(),
        count_low
    );
    assert_eq!(
        dataset
            .count_rows(Some("id >= 2000 and id < 3000".to_owned()))
            .await
            .unwrap(),
        count_mid
    );
    assert_eq!(
        dataset
            .count_rows(Some("id >= 5000".to_owned()))
            .await
            .unwrap(),
        count_high
    );
}
#[rstest]
#[case(IndexRemapMode::Compact)]
#[case(IndexRemapMode::Direct)]
#[tokio::test]
async fn test_inverted_index_remap_after_compaction(#[case] index_remap_mode: IndexRemapMode) {
    use arrow_array::cast::AsArray;

    let mut dataset = lance_datagen::gen_batch()
        .col("id", lance_datagen::array::step::<Int32Type>())
        .col("doc", lance_datagen::array::random_sentence(1, 100, false))
        .into_ram_dataset(FragmentCount::from(6), FragmentRowCount::from(1000))
        .await
        .unwrap();

    dataset
        .create_index(
            &["doc"],
            IndexType::Inverted,
            Some("doc_idx".into()),
            &InvertedIndexParams::default(),
            false,
        )
        .await
        .unwrap();
    let original_uuid = dataset
        .load_index_by_name("doc_idx")
        .await
        .unwrap()
        .unwrap()
        .uuid;

    // Sample a few words from a real document to drive full-text searches.
    let words: Vec<String> = {
        let mut scanner = dataset.scan();
        scanner
            .project(&["doc"])
            .unwrap()
            .limit(Some(1), None)
            .unwrap();
        let batches = scanner
            .try_into_stream()
            .await
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        let mut words: Vec<String> = batches[0]["doc"]
            .as_string::<i32>()
            .value(0)
            .split_whitespace()
            .map(|s| s.to_string())
            .collect();
        words.sort();
        words.dedup();
        words.truncate(3);
        words
    };
    assert!(!words.is_empty(), "sampled document must contain words");

    // Delete rows scattered across fragments so the remap must drop some old
    // addresses and shift the survivors.
    dataset.delete("id % 10 == 0").await.unwrap();

    // Capture the post-deletion full-text-search counts (resolved through the
    // index + deletion vectors) before compaction physically remaps.
    let mut before = Vec::new();
    for word in &words {
        let mut scanner = dataset.scan();
        scanner
            .full_text_search(FullTextSearchQuery::new(word.clone()))
            .unwrap();
        scanner.project::<String>(&[]).unwrap().with_row_id();
        before.push(scanner.count_rows().await.unwrap());
    }

    // Inline remap (defer_index_remap = false): compaction physically rebuilds
    // the inverted index through the configured remap mode.
    let options = CompactionOptions {
        target_rows_per_fragment: 50_000,
        index_remap_mode,
        ..Default::default()
    };
    let metrics = compact_files(&mut dataset, options, None).await.unwrap();
    assert!(metrics.fragments_removed > 0);
    assert!(metrics.fragments_added > 0);

    // The index was physically remapped inline, so its uuid must change.
    assert_ne!(
        dataset
            .load_index_by_name("doc_idx")
            .await
            .unwrap()
            .unwrap()
            .uuid,
        original_uuid,
        "inverted index must be physically remapped inline (mode {index_remap_mode:?})"
    );

    // The remapped index must still drive full-text search.
    let mut scanner = dataset.scan();
    scanner
        .full_text_search(FullTextSearchQuery::new(words[0].clone()))
        .unwrap();
    scanner.project::<String>(&[]).unwrap().with_row_id();
    let plan = scanner.explain_plan(true).await.unwrap();
    assert!(
        plan.contains("MatchQuery"),
        "Expected inverted index scan in plan: {}",
        plan
    );

    // Counts resolved through the remapped index match the pre-compaction
    // values in both remap modes.
    for (word, expected) in words.iter().zip(before) {
        let mut scanner = dataset.scan();
        scanner
            .full_text_search(FullTextSearchQuery::new(word.clone()))
            .unwrap();
        scanner.project::<String>(&[]).unwrap().with_row_id();
        assert_eq!(
            scanner.count_rows().await.unwrap(),
            expected,
            "full-text count for {word:?} changed after compaction (mode {index_remap_mode:?})"
        );
    }
}
#[tokio::test]
async fn test_read_inverted_index_with_defer_index_remap() {
    // Generate random words using lance-datagen
    let mut words_gen = lance_datagen::array::random_sentence(1, 100, true);
    let doc_col = words_gen
        .generate_default(lance_datagen::RowCount::from(6000))
        .unwrap();

    let batch = RecordBatch::try_new(
        Schema::new(vec![Field::new("doc", DataType::LargeUtf8, false)]).into(),
        vec![doc_col.clone()],
    )
    .unwrap();
    let schema_ref = batch.schema();
    let stream = RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema_ref);
    let mut dataset = Dataset::write(
        stream,
        "memory://test/table",
        Some(WriteParams {
            max_rows_per_file: 1_000, // 6 files
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    // Get initial counts for some word searches
    // Extract some test words from the generated documents
    let large_string_array = doc_col.as_any().downcast_ref::<LargeStringArray>().unwrap();
    let sample_words: Vec<String> = large_string_array
        .value(0)
        .split_whitespace()
        .take(10)
        .map(|s| s.to_string())
        .collect();
    let test_word1 = &sample_words[0];
    let test_word2 = &sample_words[1];
    let test_word3 = &sample_words[2];

    // Create an inverted index on the doc column
    let index_name = Some("doc_idx".into());
    dataset
        .create_index(
            &["doc"],
            IndexType::Inverted,
            index_name.clone(),
            &InvertedIndexParams::default(),
            false,
        )
        .await
        .unwrap();
    let indices = dataset.load_indices().await.unwrap();
    let original_index = indices.iter().find(|idx| idx.name == "doc_idx").unwrap();

    // Run compaction with deferred index remapping
    let options = CompactionOptions {
        target_rows_per_fragment: 2_000,
        defer_index_remap: true,
        ..Default::default()
    };

    let metrics = compact_files(&mut dataset, options, None).await.unwrap();
    assert!(metrics.fragments_removed > 0);
    assert!(metrics.fragments_added > 0);

    // Verify the index UUID is unchanged (it should not be remapped yet)
    let Some(current_index) = dataset.load_index_by_name("doc_idx").await.unwrap() else {
        panic!("doc index must be available");
    };
    assert_eq!(current_index.uuid, original_index.uuid);

    // Initial scan
    let mut scanner = dataset.scan();
    scanner
        .full_text_search(FullTextSearchQuery::new(test_word1.clone()))
        .unwrap();
    scanner.project::<String>(&[]).unwrap().with_row_id();
    let count1 = scanner.count_rows().await.unwrap();
    scanner = dataset.scan();
    scanner
        .full_text_search(FullTextSearchQuery::new(test_word2.clone()))
        .unwrap();
    scanner.project::<String>(&[]).unwrap().with_row_id();
    let count2 = scanner.count_rows().await.unwrap();
    scanner = dataset.scan();
    scanner
        .full_text_search(FullTextSearchQuery::new(test_word3.clone()))
        .unwrap();
    scanner.project::<String>(&[]).unwrap().with_row_id();
    let count3 = scanner.count_rows().await.unwrap();

    // Verify that after index creation and compaction, scan uses inverted index scan
    let mut scanner = dataset.scan();
    scanner
        .full_text_search(FullTextSearchQuery::new(test_word1.clone()))
        .unwrap();
    scanner.project::<String>(&[]).unwrap().with_row_id();
    let plan = scanner.explain_plan(true).await.unwrap();
    assert!(
        plan.contains("MatchQuery"),
        "Expected inverted index scan in plan: {}",
        plan
    );
    assert!(
        !plan.contains("LanceScan"),
        "Expected no fragment scan in plan: {}",
        plan
    );

    // Reindex to the latest
    dataset
        .create_index(
            &["doc"],
            IndexType::Inverted,
            index_name.clone(),
            &InvertedIndexParams::default(),
            true,
        )
        .await
        .unwrap();

    // Verify that scans still work correctly and return the same counts
    let mut scanner = dataset.scan();
    scanner
        .full_text_search(FullTextSearchQuery::new(test_word1.clone()))
        .unwrap();
    scanner.project::<String>(&[]).unwrap().with_row_id();
    assert_eq!(scanner.count_rows().await.unwrap(), count1);
    scanner = dataset.scan();
    scanner
        .full_text_search(FullTextSearchQuery::new(test_word2.clone()))
        .unwrap();
    scanner.project::<String>(&[]).unwrap().with_row_id();
    assert_eq!(scanner.count_rows().await.unwrap(), count2);
    scanner = dataset.scan();
    scanner
        .full_text_search(FullTextSearchQuery::new(test_word3.clone()))
        .unwrap();
    scanner.project::<String>(&[]).unwrap().with_row_id();
    assert_eq!(scanner.count_rows().await.unwrap(), count3);
}
/// Deferred compaction that materializes deletions must not corrupt an
/// inverted (FTS) index read through the fragment-reuse index. The index's
/// posting lists reference doc_ids positionally; if the load-time remap
/// dropped the deleted rows it would renumber the doc_ids and desync the
/// posting lists (out-of-bounds `num_tokens`, wrong/stale row ids). The
/// tombstone-preserve-positions load path must keep results correct in the
/// FRI window and after the physical remap + trim.
#[rstest]
#[case::plain(false, false)]
#[case::covered(true, false)]
#[case::covered_stable_ids(true, true)]
#[tokio::test]
async fn test_read_inverted_index_with_defer_index_remap_and_deletions(
    #[case] covered: bool,
    #[case] stable: bool,
) {
    // Enough surviving docs for several compressed posting-list blocks
    // (BLOCK_SIZE = 128), split across several fragments so compaction has
    // real work — but no larger.
    const ROWS: i32 = 1200;

    // Every row contains "lance", so the term matches all live rows; `id`
    // tells us exactly which rows survive.
    let ids = Int32Array::from_iter_values(0..ROWS);
    let docs = LargeStringArray::from_iter_values((0..ROWS).map(|_| "lance apple orange"));
    let batch = RecordBatch::try_new(
        Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("doc", DataType::LargeUtf8, false),
        ])
        .into(),
        vec![Arc::new(ids) as ArrayRef, Arc::new(docs) as ArrayRef],
    )
    .unwrap();
    let tail = batch.slice(0, 1);
    let schema_ref = batch.schema();
    let stream = RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema_ref);
    let dir = TempStrDir::default();
    let mut dataset = Dataset::write(
        stream,
        &dir,
        Some(WriteParams {
            enable_stable_row_ids: stable,
            max_rows_per_file: 200, // 6 fragments
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let mut params = InvertedIndexParams::default();
    if covered {
        params.covering_columns.push("id".into());
    }
    dataset
        .create_index(
            &["doc"],
            IndexType::Inverted,
            Some("doc_idx".into()),
            &params,
            false,
        )
        .await
        .unwrap();

    // Delete interleaved rows in each fragment so postings and payload have gaps.
    dataset.delete("id % 3 = 0").await.unwrap();
    compact_files(
        &mut dataset,
        CompactionOptions {
            target_rows_per_fragment: 2_000,
            defer_index_remap: true,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    assert!(
        dataset
            .load_index_by_name(FRAG_REUSE_INDEX_NAME)
            .await
            .unwrap()
            .is_some(),
        "deferred compaction must leave a fragment-reuse index"
    );

    // Return all surviving business IDs through the public scanner.
    async fn search_ids(dataset: &Dataset) -> Vec<i32> {
        let mut scanner = dataset.scan();
        scanner
            .full_text_search(FullTextSearchQuery::new("lance".to_owned()))
            .unwrap();
        scanner.project::<&str>(&["id"]).unwrap();
        let batches = scanner
            .try_into_stream()
            .await
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        let mut ids: Vec<i32> = batches
            .iter()
            .flat_map(|b| {
                b.column_by_name("id")
                    .unwrap()
                    .as_any()
                    .downcast_ref::<Int32Array>()
                    .unwrap()
                    .values()
                    .to_vec()
            })
            .collect();
        ids.sort_unstable();
        ids
    }

    let mut expected = (0..ROWS).filter(|id| id % 3 != 0).collect::<Vec<_>>();

    // FRI window: index read through the reuse index.
    let during = search_ids(&dataset).await;
    assert_eq!(
        during, expected,
        "FRI-window FTS must return exactly the surviving rows (no resurrection, no loss, no stale rows)"
    );

    // A named remap can update only the destination fragments of the FTS
    // segment. Keep another index and an unindexed matching row across it.
    let before = dataset
        .load_index_by_name("doc_idx")
        .await
        .unwrap()
        .unwrap();
    let mut sibling = None;
    if covered {
        create_scalar_index(&mut dataset, "id", false).await;
        sibling = dataset.load_index_by_name("scalar").await.unwrap();
        dataset
            .append(
                RecordBatchIterator::new([Ok(tail.clone())], tail.schema()),
                None,
            )
            .await
            .unwrap();
        expected.insert(0, 0);
    }
    // On the covered path, prove that remapping uses only the stored payload.
    let base = std::path::Path::new(dir.as_str());
    if covered {
        std::fs::rename(base.join("data"), base.join("offline")).unwrap();
        dataset = Dataset::open(dir.as_str()).await.unwrap();
    }
    // Physical remap + trim: must still be correct.
    remapping::remap_column_index(&mut dataset, &["doc"], Some("doc_idx".into()))
        .await
        .unwrap();
    if let Some(sibling) = sibling {
        std::fs::rename(base.join("offline"), base.join("data")).unwrap();
        let after = dataset
            .load_index_by_name("doc_idx")
            .await
            .unwrap()
            .unwrap();
        assert_ne!(before.uuid, after.uuid);
        assert_eq!(after.covering_fields, before.covering_fields);
        assert_eq!(after.results_are_row_addrs(), stable);
        {
            use crate::dataset::index::LanceIndexStoreExt;
            use lance_index::scalar::{IndexStore, lance_format::LanceIndexStore};
            let store = LanceIndexStore::from_dataset_for_existing(&dataset, &after)
                .await
                .unwrap();
            let identity = if stable { ROW_ADDR } else { ROW_ID };
            let mut scan = dataset.scan();
            scan.project(&["id"]).unwrap();
            scan.with_row_address();
            let rows = scan.try_into_batch().await.unwrap();
            let truth: HashMap<u64, i32> = rows[ROW_ADDR]
                .as_primitive::<UInt64Type>()
                .values()
                .iter()
                .copied()
                .zip(
                    rows["id"]
                        .as_primitive::<Int32Type>()
                        .values()
                        .iter()
                        .copied(),
                )
                .collect();
            let mut stored = Vec::new();
            for file in after
                .files
                .as_ref()
                .unwrap()
                .iter()
                .filter(|file| file.path.ends_with("_docs.lance"))
            {
                let reader = store.open_index_file(&file.path).await.unwrap();
                let schema = reader.schema();
                let declared = schema.metadata["covering_field_ids"]
                    .split(',')
                    .map(|text| text.parse::<i32>().unwrap())
                    .collect::<Vec<_>>();
                let position = declared
                    .iter()
                    .position(|id| *id == before.covering_fields[0])
                    .unwrap();
                let name = &schema.fields[schema.fields.len() - declared.len() + position].name;
                let batch = reader
                    .read_range(0..reader.num_rows(), Some(&[identity, name.as_str()]))
                    .await
                    .unwrap();
                let addresses = batch[identity].as_primitive::<UInt64Type>().values();
                let values = batch[name].as_primitive::<Int32Type>().values();
                for (address, value) in addresses.iter().zip(values.iter()) {
                    assert_eq!(truth.get(address), Some(value));
                }
                stored.extend_from_slice(values);
            }
            stored.sort_unstable();
            assert_eq!(
                stored,
                expected[1..],
                "unindexed tail must stay outside remap"
            );
        }
        let tail = dataset.fragments().last().unwrap().id as u32;
        assert!(!after.fragment_bitmap.as_ref().unwrap().contains(tail));
        assert_eq!(
            sibling.uuid,
            dataset
                .load_index_by_name("scalar")
                .await
                .unwrap()
                .unwrap()
                .uuid
        );
        let version = dataset.manifest.version;
        remapping::remap_column_index(&mut dataset, &["doc"], Some("doc_idx".into()))
            .await
            .unwrap();
        assert_eq!(version, dataset.manifest.version);
    }
    cleanup_frag_reuse_index(&mut dataset).await.unwrap();
    let after = search_ids(&dataset).await;
    assert_eq!(
        after, expected,
        "FTS must stay correct after physical remap + fragment-reuse trim"
    );
}
#[tokio::test]
async fn test_read_ngram_index_with_defer_index_remap() {
    // Generate random words using lance-datagen
    let mut words_gen = lance_datagen::array::random_sentence(1, 100, true);
    let doc_col = words_gen
        .generate_default(lance_datagen::RowCount::from(6000))
        .unwrap();

    let batch = RecordBatch::try_new(
        Schema::new(vec![Field::new("doc", DataType::LargeUtf8, false)]).into(),
        vec![doc_col.clone()],
    )
    .unwrap();
    let schema_ref = batch.schema();
    let stream = RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema_ref);
    let mut dataset = Dataset::write(
        stream,
        "memory://test/table",
        Some(WriteParams {
            max_rows_per_file: 1_000, // 6 files
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    // Get initial counts for some word searches
    // Extract some test words from the generated documents
    let large_string_array = doc_col.as_any().downcast_ref::<LargeStringArray>().unwrap();
    let sample_words: Vec<String> = large_string_array
        .value(0)
        .split_whitespace()
        .take(10)
        .map(|s| s.to_string())
        .collect();
    let test_word1 = &sample_words[0];
    let test_word2 = &sample_words[1];
    let test_word3 = &sample_words[2];

    // Create an inverted index on the doc column
    let index_name = Some("doc_idx".into());
    dataset
        .create_index(
            &["doc"],
            IndexType::NGram,
            index_name.clone(),
            &ScalarIndexParams::default(),
            false,
        )
        .await
        .unwrap();
    let indices = dataset.load_indices().await.unwrap();
    let original_index = indices.iter().find(|idx| idx.name == "doc_idx").unwrap();

    // Initial scan
    let count1 = dataset
        .count_rows(Some(format!("contains(doc, '{}')", test_word1)))
        .await
        .unwrap();
    let count2 = dataset
        .count_rows(Some(format!("contains(doc, '{}')", test_word2)))
        .await
        .unwrap();
    let count3 = dataset
        .count_rows(Some(format!("contains(doc, '{}')", test_word3)))
        .await
        .unwrap();

    // Run compaction with deferred index remapping
    let options = CompactionOptions {
        target_rows_per_fragment: 2_000,
        defer_index_remap: true,
        ..Default::default()
    };

    let metrics = compact_files(&mut dataset, options, None).await.unwrap();
    assert!(metrics.fragments_removed > 0);
    assert!(metrics.fragments_added > 0);

    // Verify the index UUID is unchanged (it should not be remapped yet)
    let Some(current_index) = dataset.load_index_by_name("doc_idx").await.unwrap() else {
        panic!("doc index must be available");
    };
    assert_eq!(current_index.uuid, original_index.uuid);

    // Verify that scans still work correctly and return the same counts
    assert_eq!(
        dataset
            .count_rows(Some(format!("contains(doc, '{}')", test_word1)))
            .await
            .unwrap(),
        count1
    );
    assert_eq!(
        dataset
            .count_rows(Some(format!("contains(doc, '{}')", test_word2)))
            .await
            .unwrap(),
        count2
    );
    assert_eq!(
        dataset
            .count_rows(Some(format!("contains(doc, '{}')", test_word3)))
            .await
            .unwrap(),
        count3
    );

    // Verify that after index creation and compaction, scan uses inverted index scan
    let mut scanner = dataset.scan();
    scanner
        .filter(&format!("contains(doc, '{}')", test_word1))
        .unwrap();
    scanner.project::<String>(&[]).unwrap().with_row_id();
    let plan = scanner.explain_plan(false).await.unwrap();
    assert!(
        plan.contains("ScalarIndexQuery: query=[contains(doc, Utf8"),
        "Expected scalar index query in plan: {}",
        plan
    );
}
#[tokio::test]
async fn test_compaction_preserves_legacy_nullable_label_list_version() {
    let dir =
        crate::utils::test::copy_test_data_to_tmp("v3.0.1/nullable_label_list/data.lance").unwrap();
    let mut dataset = Dataset::open(&dir.path_str()).await.unwrap();
    assert_eq!(dataset.get_fragments().len(), 2);
    let original = dataset.load_indices_by_name("labels_idx").await.unwrap();
    assert_eq!(original[0].index_version, 0);
    let predicate = "NOT array_has_any(labels, [1])";
    // Version 0 cannot recover list-level NULLs. Keep its existing reader
    // behavior rather than advertise the current NULL-aware format.
    let legacy_count = dataset.count_rows(Some(predicate.into())).await.unwrap();
    compact_files(&mut dataset, CompactionOptions::default(), None)
        .await
        .unwrap();
    assert_eq!(dataset.get_fragments().len(), 1);
    let remapped = dataset.load_indices_by_name("labels_idx").await.unwrap();
    assert_eq!(remapped[0].index_version, 0);
    assert_eq!(remapped[0].index_details, original[0].index_details);
    assert_ne!(remapped[0].uuid, original[0].uuid);
    assert_eq!(
        dataset.count_rows(Some(predicate.into())).await.unwrap(),
        legacy_count
    );
    for (predicate, expected) in [
        ("array_has_any(labels, [1])", 2),
        ("labels IS NULL", 2),
        ("labels IS NOT NULL", 6),
    ] {
        let mut plan_scan = dataset.scan();
        plan_scan.filter(predicate).unwrap();
        let plan = plan_scan.explain_plan(false).await.unwrap();
        if predicate.contains("IS NULL") || predicate.contains("IS NOT NULL") {
            assert!(
                !plan.contains("ScalarIndexQuery"),
                "legacy v0 `{predicate}` must fall back to flat scan:\n{plan}"
            );
        } else {
            assert!(
                plan.contains("ScalarIndexQuery"),
                "legacy v0 `{predicate}` should still use ScalarIndexQuery:\n{plan}"
            );
        }
        for indexed in [false, true] {
            let mut scan = dataset.scan();
            scan.use_scalar_index(indexed).filter(predicate).unwrap();
            assert_eq!(scan.try_into_batch().await.unwrap().num_rows(), expected);
        }
    }
    let opened = crate::index::scalar::open_scalar_index(
        &dataset,
        "labels",
        &remapped[0],
        &lance_index::metrics::NoOpMetricsCollector,
    )
    .await
    .unwrap();
    let err = opened
        .search(
            &lance_index::scalar::LabelListQuery::IsNull,
            &lance_index::metrics::NoOpMetricsCollector,
        )
        .await
        .unwrap_err();
    assert!(matches!(err, crate::Error::NotSupported { .. }), "{err}");
}

#[tokio::test]
async fn test_deferred_remap_preserves_legacy_nullable_label_list_version() {
    let dir =
        crate::utils::test::copy_test_data_to_tmp("v3.0.1/nullable_label_list/data.lance").unwrap();
    let mut dataset = Dataset::open(&dir.path_str()).await.unwrap();
    assert_eq!(dataset.get_fragments().len(), 2);
    let original = dataset.load_indices_by_name("labels_idx").await.unwrap();
    assert_eq!(original[0].index_version, 0);

    // Before compaction: IS NULL / IS NOT NULL fall back to flat scan; direct IsNull errors.
    for filter in ["labels IS NULL", "labels IS NOT NULL"] {
        let mut plan_scan = dataset.scan();
        plan_scan.filter(filter).unwrap();
        let plan = plan_scan.explain_plan(false).await.unwrap();
        assert!(!plan.contains("ScalarIndexQuery"), "{plan}");
        let mut indexed = dataset.scan();
        indexed.use_scalar_index(true).filter(filter).unwrap();
        let mut flat = dataset.scan();
        flat.use_scalar_index(false).filter(filter).unwrap();
        assert_eq!(
            indexed.try_into_batch().await.unwrap().num_rows(),
            flat.try_into_batch().await.unwrap().num_rows()
        );
    }

    // Run deferred compaction, then physical catch-up via remap_column_index, then reopen.
    compact_files(
        &mut dataset,
        CompactionOptions {
            defer_index_remap: true,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    assert_eq!(dataset.get_fragments().len(), 1);
    remapping::remap_column_index(&mut dataset, &["labels"], Some("labels_idx".to_string()))
        .await
        .unwrap();

    // Reopen fresh from storage to ensure no missing-metadata error and exact v0 preservation.
    let reopened = Dataset::open(&dir.path_str()).await.unwrap();
    let remapped = reopened.load_indices_by_name("labels_idx").await.unwrap();
    assert_eq!(remapped.len(), 1);
    assert_eq!(
        remapped[0].index_version, 0,
        "deferred remap_column_index must keep legacy v0 at index_version == 0"
    );
    assert_ne!(remapped[0].uuid, original[0].uuid);

    for filter in ["labels IS NULL", "labels IS NOT NULL"] {
        let mut plan_scan = reopened.scan();
        plan_scan.filter(filter).unwrap();
        let plan = plan_scan.explain_plan(false).await.unwrap();
        assert!(
            !plan.contains("ScalarIndexQuery"),
            "deferred-remapped v0 `{filter}` must fall back to flat scan:\n{plan}"
        );
        let mut indexed = reopened.scan();
        indexed.use_scalar_index(true).filter(filter).unwrap();
        let mut flat = reopened.scan();
        flat.use_scalar_index(false).filter(filter).unwrap();
        assert_eq!(
            indexed.try_into_batch().await.unwrap().num_rows(),
            flat.try_into_batch().await.unwrap().num_rows()
        );
    }

    let opened = crate::index::scalar::open_scalar_index(
        &reopened,
        "labels",
        &remapped[0],
        &lance_index::metrics::NoOpMetricsCollector,
    )
    .await
    .unwrap();
    let err = opened
        .search(
            &lance_index::scalar::LabelListQuery::IsNull,
            &lance_index::metrics::NoOpMetricsCollector,
        )
        .await
        .unwrap_err();
    assert!(matches!(err, crate::Error::NotSupported { .. }), "{err}");
}

#[tokio::test]
async fn test_legacy_nullable_label_list_direct_merge_and_update_preserve_v0() {
    use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
    use lance_core::ROW_ADDR;
    use lance_index::progress::NoopIndexBuildProgress;
    use lance_index::scalar::label_list::{
        BITMAP_LOOKUP_NAME, LABEL_LIST_NULLS_METADATA_KEY, LabelListIndex, LabelListIndexPlugin,
    };
    use lance_index::scalar::lance_format::LanceIndexStore;
    use lance_index::scalar::registry::{ScalarIndexPlugin, VALUE_COLUMN_NAME};
    use lance_index::scalar::{IndexStore, LabelListQuery, ScalarIndex};
    use lance_select::RowSetOps;

    let dir =
        crate::utils::test::copy_test_data_to_tmp("v3.0.1/nullable_label_list/data.lance").unwrap();
    let dataset = Dataset::open(&dir.path_str()).await.unwrap();
    let original = dataset.load_indices_by_name("labels_idx").await.unwrap();
    assert_eq!(original[0].index_version, 0);

    let opened = crate::index::scalar::open_scalar_index(
        &dataset,
        "labels",
        &original[0],
        &lance_index::metrics::NoOpMetricsCollector,
    )
    .await
    .unwrap();
    let legacy = opened
        .as_any()
        .downcast_ref::<LabelListIndex>()
        .expect("expected LabelListIndex");

    // 1) Direct `LabelListIndex::merge_segments` on the released v0 fixture (rows 1 & 5
    // are NULL lists) must preserve index_version = 0 and omit `lance:label_list_nulls`.
    let storage = dataset.storage(None).await.unwrap();
    let merge_store = Arc::new(LanceIndexStore::new(
        storage.clone(),
        dataset.indices_dir().join(Uuid::new_v4().to_string()),
        Arc::new(lance_core::cache::LanceCache::no_cache()),
    ));
    let created_merge = LabelListIndex::merge_segments(
        &[legacy],
        None,
        merge_store.as_ref(),
        &[None],
        &NoopIndexBuildProgress,
    )
    .await
    .unwrap();
    assert_eq!(created_merge.index_version, 0);
    let merge_reader = merge_store
        .open_index_file(BITMAP_LOOKUP_NAME)
        .await
        .unwrap();
    assert!(
        !merge_reader
            .schema()
            .metadata
            .contains_key(LABEL_LIST_NULLS_METADATA_KEY),
        "direct merge_segments on v0 fixture must not fabricate list-nulls metadata"
    );
    let reopened_merge = LabelListIndexPlugin
        .load_index(
            merge_store,
            &created_merge.index_details,
            created_merge.index_version,
            None,
            &lance_core::cache::LanceCache::no_cache(),
        )
        .await
        .unwrap();
    let err = reopened_merge
        .search(
            &LabelListQuery::IsNull,
            &lance_index::metrics::NoOpMetricsCollector,
        )
        .await
        .unwrap_err();
    assert!(matches!(err, crate::Error::NotSupported { .. }), "{err}");

    // 2) Direct `ScalarIndex::update` on the released v0 fixture must preserve
    // index_version = 0 for `IS NULL` while retaining newly added NULL row 101
    // for negated label queries (`track_nulls = true`).
    let mut builder =
        arrow_array::builder::ListBuilder::new(arrow_array::builder::Int64Builder::new());
    builder.values().append_value(42);
    builder.append(true);
    builder.append(false);
    let values: ArrayRef = Arc::new(builder.finish());
    let row_addrs: ArrayRef = Arc::new(arrow_array::UInt64Array::from(vec![100u64, 101u64]));
    let batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new(VALUE_COLUMN_NAME, values.data_type().clone(), true),
            Field::new(ROW_ADDR, DataType::UInt64, false),
        ])),
        vec![values, row_addrs],
    )
    .unwrap();
    let stream = Box::pin(RecordBatchStreamAdapter::new(
        batch.schema(),
        futures::stream::iter([Ok(batch)]),
    ));

    let update_store = Arc::new(LanceIndexStore::new(
        storage,
        dataset.indices_dir().join(Uuid::new_v4().to_string()),
        Arc::new(lance_core::cache::LanceCache::no_cache()),
    ));
    let created_update = legacy
        .update(stream, update_store.as_ref(), None)
        .await
        .unwrap();
    assert_eq!(created_update.index_version, 0);
    let reopened_update = LabelListIndexPlugin
        .load_index(
            update_store,
            &created_update.index_details,
            created_update.index_version,
            None,
            &lance_core::cache::LanceCache::no_cache(),
        )
        .await
        .unwrap();
    let err = reopened_update
        .search(
            &LabelListQuery::IsNull,
            &lance_index::metrics::NoOpMetricsCollector,
        )
        .await
        .unwrap_err();
    assert!(matches!(err, crate::Error::NotSupported { .. }), "{err}");
    // Known NULL row 101 from the update batch must still be reported in `null_rows`
    // for negated label lookups (`track_nulls = true`).
    let lance_index::scalar::SearchResult::Exact(found) = reopened_update
        .search_with_options(
            &LabelListQuery::HasAnyLabel(vec![datafusion::common::ScalarValue::Int64(Some(42))]),
            lance_index::scalar::SearchOptions::default().with_track_nulls(true),
            &lance_index::metrics::NoOpMetricsCollector,
        )
        .await
        .unwrap()
    else {
        panic!("expected Exact");
    };
    assert!(found.true_rows().contains(100));
    assert!(found.null_rows().contains(101));
}

#[tokio::test]
async fn test_synthetic_buffer_v0_label_list_rejects_is_null_direct_and_scan() {
    use crate::dataset::transaction::Operation;

    // Build a normal v1 LabelList dataset (which carries `lance:label_list_nulls` in the file),
    // then rewrite its manifest entry to index_version = 0 to model an older-Lance compacted v0
    // segment that carries a synthetic empty `lance:label_list_nulls` global buffer.
    let dir = TempStrDir::default();
    let mut builder =
        arrow_array::builder::ListBuilder::new(arrow_array::builder::Int64Builder::new());
    builder.append_null();
    builder.values().append_value(1);
    builder.append(true);
    builder.append_null();
    builder.values().append_value(2);
    builder.append(true);
    let labels = Arc::new(builder.finish());
    let schema = Arc::new(arrow_schema::Schema::new(vec![arrow_schema::Field::new(
        "labels",
        labels.data_type().clone(),
        true,
    )]));
    let batch = RecordBatch::try_new(schema.clone(), vec![labels]).unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        &*dir,
        None,
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &["labels"],
            IndexType::LabelList,
            Some("labels_idx".to_string()),
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();

    let original = dataset.load_indices_by_name("labels_idx").await.unwrap();
    let mut synthetic_v0 = original.clone();
    synthetic_v0[0].index_version = 0;
    Dataset::commit(
        &*dir,
        Operation::CreateIndex {
            new_indices: synthetic_v0,
            removed_indices: original,
        },
        Some(dataset.manifest.version),
        None,
        None,
        dataset.session(),
        false,
    )
    .await
    .unwrap();
    let reopened = Dataset::open(&*dir).await.unwrap();
    let seg = &reopened.load_indices_by_name("labels_idx").await.unwrap()[0];
    assert_eq!(seg.index_version, 0);

    // Direct open_scalar_index MUST reject LabelListQuery::IsNull despite the file buffer.
    let opened = crate::index::scalar::open_scalar_index(
        &reopened,
        "labels",
        seg,
        &lance_index::metrics::NoOpMetricsCollector,
    )
    .await
    .unwrap();
    let err = opened
        .search(
            &lance_index::scalar::LabelListQuery::IsNull,
            &lance_index::metrics::NoOpMetricsCollector,
        )
        .await
        .unwrap_err();
    assert!(matches!(err, crate::Error::NotSupported { .. }), "{err}");

    // Dataset scans fall back to flat scan and return exact counts.
    for (filter, expected) in [("labels IS NULL", 2), ("labels IS NOT NULL", 2)] {
        let mut plan_scan = reopened.scan();
        plan_scan.filter(filter).unwrap();
        let plan = plan_scan.explain_plan(false).await.unwrap();
        assert!(!plan.contains("ScalarIndexQuery"), "{plan}");
        let mut scan = reopened.scan();
        scan.use_scalar_index(true).filter(filter).unwrap();
        assert_eq!(scan.try_into_batch().await.unwrap().num_rows(), expected);
    }
}
#[tokio::test]
async fn test_read_label_list_index_with_defer_index_remap() {
    // Create a dataset with list data for labels
    let mut dataset = lance_datagen::gen_batch()
        .col(
            "vec",
            lance_datagen::array::rand_vec::<Float32Type>(Dimension::from(128)),
        )
        .col(
            "labels",
            lance_datagen::array::rand_list_any(
                lance_datagen::array::cycle::<Int64Type>(vec![1, 2, 3, 4, 5]),
                false,
            ),
        )
        .into_ram_dataset(FragmentCount::from(6), FragmentRowCount::from(1000))
        .await
        .unwrap();

    // Get initial counts for different label values
    let count1 = dataset
        .count_rows(Some("array_has_any(labels, [1])".to_owned()))
        .await
        .unwrap();
    let count2 = dataset
        .count_rows(Some("array_has_any(labels, [5])".to_owned()))
        .await
        .unwrap();
    let count3 = dataset
        .count_rows(Some("array_has_any(labels, [10])".to_owned()))
        .await
        .unwrap();

    // Create a label list index on the labels column
    let index_name = Some("labels_idx".into());
    dataset
        .create_index(
            &["labels"],
            IndexType::LabelList,
            index_name.clone(),
            &ScalarIndexParams::default(),
            false,
        )
        .await
        .unwrap();
    let indices = dataset.load_indices().await.unwrap();
    let original_index = indices.iter().find(|idx| idx.name == "labels_idx").unwrap();

    // Run compaction with deferred index remapping
    let options = CompactionOptions {
        target_rows_per_fragment: 2000,
        defer_index_remap: true,
        ..Default::default()
    };
    let metrics = compact_files(&mut dataset, options, None).await.unwrap();
    assert!(metrics.fragments_removed > 0);
    assert!(metrics.fragments_added > 0);

    // Verify that the index UUID remains unchanged
    let indices = dataset.load_indices().await.unwrap();
    let current_index = indices.iter().find(|idx| idx.name == "labels_idx").unwrap();
    assert_eq!(current_index.uuid, original_index.uuid);

    // Verify that scans still work correctly and return the same counts
    assert_eq!(
        dataset
            .count_rows(Some("array_has_any(labels, [1])".to_owned()))
            .await
            .unwrap(),
        count1
    );
    assert_eq!(
        dataset
            .count_rows(Some("array_has_any(labels, [5])".to_owned()))
            .await
            .unwrap(),
        count2
    );
    assert_eq!(
        dataset
            .count_rows(Some("array_has_any(labels, [10])".to_owned()))
            .await
            .unwrap(),
        count3
    );

    // Verify that after index creation and compaction, scan uses label list index scan
    let mut scanner = dataset.scan();
    scanner.filter("array_has_any(labels, [1])").unwrap();
    scanner.project::<String>(&[]).unwrap().with_row_id();
    let plan = scanner.explain_plan(false).await.unwrap();
    assert!(
        plan.contains(
            "ScalarIndexQuery: query=[array_has_any(labels, List([1]))]@labels_idx(LabelList)",
        ),
        "Expected scalar index query in plan: {}",
        plan
    );
}
#[tokio::test]
async fn test_bitmap_index_defer_compaction_with_deletions() {
    use arrow_array::cast::AsArray;
    use arrow_array::types::Int32Type;
    let mut dataset = lance_datagen::gen_batch()
        .col("id", lance_datagen::array::step::<Int32Type>())
        .col(
            "category",
            lance_datagen::array::cycle::<Int32Type>(vec![1, 2, 3]),
        )
        .into_ram_dataset(FragmentCount::from(6), FragmentRowCount::from(1000))
        .await
        .unwrap();
    dataset
        .create_index(
            &["category"],
            IndexType::Bitmap,
            Some("category_idx".into()),
            &ScalarIndexParams::default(),
            false,
        )
        .await
        .unwrap();
    dataset.delete("id < 1500").await.unwrap();
    let metrics = compact_files(
        &mut dataset,
        CompactionOptions {
            target_rows_per_fragment: 2_000,
            defer_index_remap: true,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    assert!(metrics.fragments_removed > 0);
    assert!(
        dataset
            .load_indices()
            .await
            .unwrap()
            .iter()
            .any(|idx| idx.name == FRAG_REUSE_INDEX_NAME),
        "deferred compaction must record a frag-reuse index"
    );

    let mut scanner = dataset.scan();
    scanner.filter("category = 3").unwrap();
    scanner.project(&["id"]).unwrap();
    let batches = scanner
        .try_into_stream()
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    let mut returned = 0;
    for b in &batches {
        for id in b["id"].as_primitive::<Int32Type>().values() {
            assert!(
                *id >= 1500,
                "bitmap returned deleted id {id} in the FRI window"
            );
            returned += 1;
        }
    }
    assert!(returned > 0, "expected surviving category=3 rows");
}

async fn write_indexed_three_fragment_dataset(enable_stable_row_ids: bool) -> Dataset {
    let batch = record_batch!(
        ("id", Int32, (0..20).collect::<Vec<_>>()),
        ("other", Int32, (100..120).collect::<Vec<_>>())
    )
    .unwrap();
    let schema = batch.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 10,
            max_rows_per_group: 10,
            enable_stable_row_ids,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.get_fragments().len(), 2);
    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::BTree);
    dataset
        .create_index(
            &["id"],
            IndexType::BTree,
            Some("id_idx".into()),
            &params,
            false,
        )
        .await
        .unwrap();
    let tail = record_batch!(
        ("id", Int32, (20..40).collect::<Vec<_>>()),
        ("other", Int32, (120..140).collect::<Vec<_>>())
    )
    .unwrap();
    let tail_schema = tail.schema();
    dataset
        .append(RecordBatchIterator::new(vec![Ok(tail)], tail_schema), None)
        .await
        .unwrap();
    let tail_fragment_id = dataset.get_fragments()[2].id() as u32;
    dataset
        .create_index_builder(&["other"], IndexType::BTree, &params)
        .name("other_idx".into())
        .fragments(vec![tail_fragment_id])
        .await
        .unwrap();
    dataset
}

#[rstest]
#[case::compact_first_eager_addr_ids(true, false, false)]
#[case::compact_first_eager_stable_ids(true, false, true)]
#[case::compact_first_deferred_addr_ids(true, true, false)]
#[case::compact_first_deferred_stable_ids(true, true, true)]
#[case::drop_first_eager_addr_ids(false, false, false)]
#[case::drop_first_eager_stable_ids(false, false, true)]
#[case::drop_first_deferred_addr_ids(false, true, false)]
#[case::drop_first_deferred_stable_ids(false, true, true)]
#[tokio::test]
async fn test_concurrent_drop_index_and_compact_files(
    #[case] is_compact_first: bool,
    #[case] is_deferred: bool,
    #[case] enable_stable_row_ids: bool,
) {
    let mut dataset = write_indexed_three_fragment_dataset(enable_stable_row_ids).await;
    let initial_id_idx = dataset
        .load_index_by_name("id_idx")
        .await
        .unwrap()
        .expect("id_idx should exist");
    let mut stale_drop = dataset.clone();
    let mut stale_compact = dataset.clone();
    let options = CompactionOptions {
        target_rows_per_fragment: 20,
        defer_index_remap: is_deferred,
        ..Default::default()
    };

    if is_compact_first {
        compact_files(&mut stale_compact, options, None)
            .await
            .unwrap();
        let after_compact = stale_compact
            .load_index_by_name("id_idx")
            .await
            .unwrap()
            .expect("id_idx should survive compaction");
        let result = stale_drop.drop_index("id_idx").await;
        dataset.checkout_latest().await.unwrap();
        if is_deferred {
            assert_eq!(after_compact.uuid, initial_id_idx.uuid);
            result.expect("drop_index should succeed when compaction deferred remap");
            assert!(
                dataset
                    .load_index_by_name("id_idx")
                    .await
                    .unwrap()
                    .is_none()
            );
        } else {
            assert_ne!(after_compact.uuid, initial_id_idx.uuid);
            let err = result.expect_err("drop_index must conflict after compaction remapped UUID");
            assert!(
                matches!(err, Error::RetryableCommitConflict { .. }),
                "expected RetryableCommitConflict, got {err:?}"
            );
            let message = err.to_string();
            assert!(
                message.contains("preempted by concurrent transaction"),
                "unexpected conflict message: {message}"
            );
            let surviving = dataset
                .load_index_by_name("id_idx")
                .await
                .unwrap()
                .expect("remapped id_idx must stay alive after rejected drop");
            assert_eq!(surviving.uuid, after_compact.uuid);
        }
    } else {
        stale_drop.drop_index("id_idx").await.unwrap();
        compact_files(&mut stale_compact, options, None)
            .await
            .unwrap();
        dataset.checkout_latest().await.unwrap();
        assert!(
            dataset
                .load_index_by_name("id_idx")
                .await
                .unwrap()
                .is_none()
        );
        assert!(
            dataset
                .load_index_by_name("other_idx")
                .await
                .unwrap()
                .is_some()
        );
    }
    assert_eq!(dataset.count_rows(None).await.unwrap(), 40);
}

/// A branch or shallow clone cannot verify the coverage it inherits for a
/// fragment holding rows updated before the index was built, so queries scan
/// that fragment instead. Compaction must still move the index's postings: once
/// it drops the updated rows, the output fragment counts as covered again.
#[rstest]
#[case::branch(false)]
#[case::shallow_clone(true)]
#[tokio::test]
async fn test_full_text_search_after_compacting_inherited_index(#[case] shallow_clone: bool) {
    async fn matching_ids(dataset: &Dataset) -> Vec<i32> {
        let mut scanner = dataset.scan();
        scanner
            .full_text_search(FullTextSearchQuery::new("needle".to_string()))
            .unwrap();
        scanner.project(&["id"]).unwrap();
        let batch = scanner.try_into_batch().await.unwrap();
        let mut ids = batch["id"].as_primitive::<Int32Type>().values().to_vec();
        ids.sort_unstable();
        ids
    }

    let test_dir = TempStrDir::default();
    let source_uri = format!("{}/source", test_dir.as_str());
    let clone_uri = format!("{}/clone", test_dir.as_str());
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("text", DataType::Utf8, false),
        Field::new("value", DataType::Int32, false),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from_iter_values(0..10)),
            Arc::new(arrow_array::StringArray::from_iter_values(
                (0..10).map(|id| if id % 2 == 0 { "needle" } else { "hay" }),
            )),
            Arc::new(Int32Array::from_iter_values(0..10)),
        ],
    )
    .unwrap();
    let source = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        &source_uri,
        Some(WriteParams {
            enable_stable_row_ids: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    // One fragment holds both original and updated rows when it is indexed.
    let updated = UpdateBuilder::new(Arc::new(source))
        .update_where("id >= 8")
        .unwrap()
        .set("value", "-1")
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap();
    let mut source = updated.new_dataset.as_ref().clone();
    compact_files(&mut source, CompactionOptions::default(), None)
        .await
        .unwrap();
    assert_eq!(source.get_fragments().len(), 1);
    source
        .create_index(
            &["text"],
            IndexType::Inverted,
            None,
            &InvertedIndexParams::default(),
            false,
        )
        .await
        .unwrap();

    let version = source.manifest.version;
    let mut derived = if shallow_clone {
        source
            .shallow_clone(&clone_uri, version, None)
            .await
            .unwrap()
    } else {
        source.create_branch("dev", version, None).await.unwrap()
    };
    derived.delete("id >= 8").await.unwrap();
    assert_eq!(matching_ids(&derived).await, vec![0, 2, 4, 6]);
    compact_files(&mut derived, CompactionOptions::default(), None)
        .await
        .unwrap();

    // Read through a new handle, so only what compaction committed counts.
    let reopened = if shallow_clone {
        Dataset::open(&clone_uri).await.unwrap()
    } else {
        let source = Dataset::open(&source_uri).await.unwrap();
        source.checkout_branch("dev").await.unwrap()
    };
    assert_eq!(reopened.count_deleted_rows().await.unwrap(), 0);
    assert_eq!(matching_ids(&reopened).await, vec![0, 2, 4, 6]);
}

#[rstest]
#[case::eager_addr_ids(false, false)]
#[case::eager_stable_ids(false, true)]
#[case::deferred_addr_ids(true, false)]
#[case::deferred_stable_ids(true, true)]
#[tokio::test]
async fn test_drop_unrelated_index_compatible_with_compact_files(
    #[case] is_deferred: bool,
    #[case] enable_stable_row_ids: bool,
) {
    let mut dataset = write_indexed_three_fragment_dataset(enable_stable_row_ids).await;
    let initial_id_idx = dataset
        .load_index_by_name("id_idx")
        .await
        .unwrap()
        .expect("id_idx should exist");
    let mut stale_drop = dataset.clone();
    compact_files(
        &mut dataset,
        CompactionOptions {
            target_rows_per_fragment: 20,
            defer_index_remap: is_deferred,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    let after_compact = dataset
        .load_index_by_name("id_idx")
        .await
        .unwrap()
        .expect("id_idx should survive compaction");
    assert_eq!(after_compact.uuid != initial_id_idx.uuid, !is_deferred);

    stale_drop.drop_index("other_idx").await.unwrap();
    dataset.checkout_latest().await.unwrap();
    assert_eq!(
        dataset
            .load_index_by_name("id_idx")
            .await
            .unwrap()
            .expect("id_idx should stay alive")
            .uuid,
        after_compact.uuid
    );
    assert!(
        dataset
            .load_index_by_name("other_idx")
            .await
            .unwrap()
            .is_none()
    );
    assert_eq!(dataset.count_rows(None).await.unwrap(), 40);
}

/// Full-text coverage is verified once per snapshot and the result is kept on
/// the dataset handle. Compaction advances the handle to a snapshot with new
/// fragments, so the result for the old fragments must not be reused.
#[rstest]
#[case::compact_files(false)]
#[case::commit_compaction(true)]
#[tokio::test]
async fn test_full_text_search_after_compacting_a_branch(#[case] distributed: bool) {
    let test_dir = TempStrDir::default();
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("text", DataType::Utf8, false),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from_iter_values(0..40)),
            Arc::new(arrow_array::StringArray::from_iter_values(
                (0..40).map(|id| if id % 2 == 0 { "needle" } else { "hay" }),
            )),
        ],
    )
    .unwrap();
    let mut main = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        test_dir.as_str(),
        Some(WriteParams {
            max_rows_per_file: 10,
            enable_stable_row_ids: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    main.create_index(
        &["text"],
        IndexType::Inverted,
        None,
        &InvertedIndexParams::default(),
        false,
    )
    .await
    .unwrap();

    let version = main.manifest.version;
    let mut branch = main.create_branch("dev", version, None).await.unwrap();
    branch
        .add_columns(
            NewColumnTransform::SqlExpressions(vec![("next".into(), "id + 1".into())]),
            None,
            None,
        )
        .await
        .unwrap();

    async fn matching_ids(dataset: &Dataset) -> Vec<i32> {
        let mut scanner = dataset.scan();
        scanner
            .full_text_search(FullTextSearchQuery::new("needle".to_string()))
            .unwrap();
        scanner.project(&["id"]).unwrap();
        let batch = scanner.try_into_batch().await.unwrap();
        let mut ids = batch["id"].as_primitive::<Int32Type>().values().to_vec();
        ids.sort_unstable();
        ids
    }

    let expected = (0..40).step_by(2).collect::<Vec<i32>>();
    assert_eq!(matching_ids(&branch).await, expected);

    let options = CompactionOptions::default();
    if distributed {
        let plan = plan_compaction(&branch, &options).await.unwrap();
        let mut results = Vec::new();
        for task in plan.compaction_tasks() {
            results.push(task.execute(&branch).await.unwrap());
        }
        commit_compaction(
            &mut branch,
            results,
            Arc::new(DatasetIndexRemapperOptions::default()),
            &options,
        )
        .await
        .unwrap();
    } else {
        compact_files(&mut branch, options, None).await.unwrap();
    }
    assert_eq!(branch.get_fragments().len(), 1);

    assert_eq!(matching_ids(&branch).await, expected);
}
