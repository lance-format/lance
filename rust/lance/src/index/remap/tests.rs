// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use crate::index::tests::support::*;
use std::collections::HashMap;

use arrow::datatypes::{Float32Type, Int32Type};
use arrow_array::cast::AsArray;
use lance_core::utils::row_addr_remap::RowAddrRemap;
use lance_datagen::{BatchCount, Dimension, RowCount, array, gen_batch};
use lance_index::scalar::{BuiltinIndexType, FullTextSearchQuery};
use lance_linalg::distance::DistanceType;
use lance_table::feature_flags::FLAG_INDEPENDENT_COVERING_FIELDS;
use rstest::rstest;

use crate::dataset::optimize::{CompactionOptions, compact_files};
use crate::dataset::transaction::{Operation, Transaction};
use crate::index::DatasetIndexExt;
use crate::index::segment::index_type_is_known;
use crate::index::vector::VectorIndexParams;
use crate::utils::test::copy_test_data_to_tmp;

#[rstest]
#[case::missing_details("v0.18.2/index_no_details.lance", None)]
#[case::v036(
    "0.36.0/btree_in_index_pkg.lance",
    Some("/lance.index.pb.BTreeIndexDetails")
)]
#[tokio::test]
async fn test_historical_scalar_indices_support_remapping(
    #[case] fixture: &str,
    #[case] type_url: Option<&str>,
) {
    let test_dir = copy_test_data_to_tmp(fixture).unwrap();
    let dataset = Dataset::open(&test_dir.path_str()).await.unwrap();
    let indices = dataset.load_indices().await.unwrap();
    assert!(!indices.is_empty());

    for index in indices.iter() {
        assert_eq!(
            index
                .index_details
                .as_ref()
                .map(|details| details.type_url.as_str()),
            type_url
        );
        if let Some(details) = &index.index_details {
            assert_eq!(
                IndexDetails(details.clone()).get_plugin().unwrap().name(),
                "BTree"
            );
        }
        assert!(index_type_is_known(index));
        let result = remap_index(
            &dataset,
            &index.uuid,
            &RowAddrTranslator::sync(RowAddrRemap::empty()),
            None,
        )
        .await
        .unwrap();
        assert!(matches!(result, RemapResult::Remapped(_)), "{result:?}");
    }
}

#[tokio::test]
async fn test_remap_empty_chain() {
    let data = gen_batch()
        .col("int", array::step::<Int32Type>())
        .col(
            "vector",
            array::rand_vec::<Float32Type>(Dimension::from(16)),
        )
        .into_reader_rows(RowCount::from(256), BatchCount::from(1));
    let mut dataset = Dataset::write(data, "memory://", None).await.unwrap();

    let params = VectorIndexParams::ivf_pq(1, 8, 1, DistanceType::L2, 1);
    dataset
        .create_index(&["vector"], IndexType::Vector, None, &params, false)
        .await
        .unwrap();

    let index_uuid = dataset.load_indices().await.unwrap()[0].uuid;
    let row_count = dataset.count_all_rows().await.unwrap();
    let first_half = (0..row_count / 2)
        .map(|i| (i as u64, None))
        .collect::<HashMap<_, _>>();
    let second_half = (row_count / 2..row_count)
        .map(|i| (i as u64, None))
        .collect::<HashMap<_, _>>();
    let remap_to_empty = RowAddrRemap::chained([
        RowAddrRemap::direct(first_half),
        RowAddrRemap::direct(second_half),
    ]);
    let new_uuid = remap_index(
        &dataset,
        &index_uuid,
        &RowAddrTranslator::sync(remap_to_empty.clone()),
        None,
    )
    .await
    .unwrap();
    assert_eq!(new_uuid, RemapResult::Keep(index_uuid));
}

#[tokio::test]
async fn test_remap_partial_map_does_not_keep_index() {
    let data = gen_batch()
        .col("int", array::step::<Int32Type>())
        .col(
            "vector",
            array::rand_vec::<Float32Type>(Dimension::from(16)),
        )
        .into_reader_rows(RowCount::from(256), BatchCount::from(1));
    let mut dataset = Dataset::write(data, "memory://", None).await.unwrap();

    let params = VectorIndexParams::ivf_pq(1, 8, 1, DistanceType::L2, 1);
    dataset
        .create_index(&["vector"], IndexType::Vector, None, &params, false)
        .await
        .unwrap();

    let index_meta = dataset.load_indices().await.unwrap()[0].clone();
    assert_eq!(dataset.count_all_rows().await.unwrap(), 256);
    assert_eq!(
        index_meta.fragment_bitmap,
        Some(RoaringBitmap::from_iter([0u32]))
    );

    let remap = RowAddrRemap::direct(HashMap::from([(0u64, None)]));
    assert_eq!(remap.get(1), None);

    let result = remap_index(
        &dataset,
        &index_meta.uuid,
        &RowAddrTranslator::sync(remap.clone()),
        None,
    )
    .await
    .unwrap();
    assert_ne!(result, RemapResult::Keep(index_meta.uuid));

    let complete_remap = RowAddrRemap::direct((0u64..256).map(|offset| (offset, None)).collect());
    let mut legacy_dataset = dataset.clone();
    let manifest = Arc::make_mut(&mut legacy_dataset.manifest);
    Arc::make_mut(&mut manifest.fragments)[0].physical_rows = None;
    assert!(
        !remap_deletes_all_indexed_rows(
            &legacy_dataset,
            index_meta.fragment_bitmap.as_ref().unwrap(),
            &RowAddrTranslator::sync(complete_remap.clone()),
        )
        .await
        .unwrap()
    );
}

/// The `fields.len() > 1` rejection in `remap_index`, which had no dedicated
/// coverage. A covered index never reaches it: the withdrawal above returns
/// `RemapResult::Drop` first, which is what
/// `test_compaction_withdraws_a_covered_index_without_failing` in
/// `dataset/tests/dataset_index.rs` exercises, and
/// `test_remap_column_index_refuses_a_covered_index` in
/// `dataset/optimize/remapping.rs` never reaches `remap_index` at all since
/// `remap_column_index` refuses first. So only a genuinely composite index --
/// two keyed fields, no covering declaration -- arrives here, and it must
/// still be rejected.
#[tokio::test]
async fn test_remap_index_rejects_composite_index() {
    let data = gen_batch()
        .col("a", array::step::<Int32Type>())
        .col("b", array::step::<Int32Type>())
        .into_reader_rows(RowCount::from(20), BatchCount::from(1));
    let mut dataset = Dataset::write(data, "memory://", None).await.unwrap();
    dataset
        .create_index(
            &["a"],
            IndexType::BTree,
            None,
            &lance_index::scalar::ScalarIndexParams::for_builtin(BuiltinIndexType::BTree),
            false,
        )
        .await
        .unwrap();

    let a_id = dataset.schema().field("a").unwrap().id;
    let b_id = dataset.schema().field("b").unwrap().id;
    let current = dataset.load_indices().await.unwrap();
    let mut composite = current[0].clone();
    // No covering declaration at all -- genuinely composite, not covered.
    composite.fields = vec![a_id, b_id];
    composite.covering_fields = vec![];

    let transaction = Transaction::new(
        dataset.manifest.version,
        Operation::CreateIndex {
            new_indices: vec![composite],
            removed_indices: current.to_vec(),
        },
        None,
    );
    dataset
        .apply_commit(transaction, &Default::default(), &Default::default())
        .await
        .unwrap();

    let index_uuid = dataset.load_indices().await.unwrap()[0].uuid;
    let error = remap_index(
        &dataset,
        &index_uuid,
        &RowAddrTranslator::sync(RowAddrRemap::empty()),
        None,
    )
    .await
    .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("only one keyed field is supported"),
        "{error}"
    );
}

/// Decoding a manifest validates the declaration, so `matched` cannot be
/// malformed by that route -- but it is not the only route: metadata
/// constructed in-process (segment conversion, a distributed build's output)
/// reaches this guard without ever passing through
/// `IndexMetadata::from_manifest_proto`. This guard is therefore load-bearing on its
/// own, and must produce a named error rather than let corrupt metadata
/// through as an ordinary covered index and get it quietly withdrawn. A
/// repeated carried field is invalid under either covering layout. The test
/// reaches it by seeding the index cache, the same way the migration-path
/// test in `dataset/index.rs` does.
#[tokio::test]
async fn test_remap_index_rejects_malformed_covering_fields() {
    let data = gen_batch()
        .col("id", array::step::<Int32Type>())
        .into_reader_rows(RowCount::from(20), BatchCount::from(1));
    let mut dataset = Dataset::write(data, "memory://", None).await.unwrap();
    dataset
        .create_index(
            &["id"],
            IndexType::BTree,
            None,
            &lance_index::scalar::ScalarIndexParams::for_builtin(BuiltinIndexType::BTree),
            false,
        )
        .await
        .unwrap();

    let index_uuid = dataset.load_indices().await.unwrap()[0].uuid;

    // Malform the cached metadata directly: one carried field declared
    // twice. No commit and no manifest decode can produce this -- both
    // reject a repeated carried field -- which is exactly why the guard has
    // to stand on its own for metadata that reached it by neither route.
    let mut indices = dataset.load_indices().await.unwrap().as_ref().clone();
    for idx in &mut indices {
        if idx.uuid == index_uuid {
            idx.covering_fields = vec![999, 999];
        }
    }
    assert!(
        indices
            .iter()
            .any(|idx| idx.uuid == index_uuid && idx.covering_fields == [999, 999]),
        "test setup should have produced a malformed entry"
    );
    dataset.index_cache.clear().await;
    let metadata_key = crate::session::index_caches::IndexMetadataKey {
        version: dataset.version().version,
        store_identity: &dataset.table_state.object_store.store_prefix,
        e_tag: dataset.table_state.manifest_location.e_tag.as_deref(),
    };
    dataset
        .index_cache
        .insert_with_key(&metadata_key, Arc::new(indices))
        .await;

    // The validation runs first in `remap_index`, ahead of the withdrawal and
    // of every row-map-dependent branch, so an empty remap reaches it.
    let error = remap_index(
        &dataset,
        &index_uuid,
        &RowAddrTranslator::sync(RowAddrRemap::empty()),
        None,
    )
    .await
    .expect_err("malformed covering metadata must not be silently accepted");
    assert!(
        error.to_string().contains("more than once"),
        "expected the validator's message, got: {error}"
    );
}

/// Remap withdraws a covered index in either layout: no index type carries
/// the payload through a remap, and the check reads only whether
/// `covering_fields` is empty.
#[rstest]
#[case::suffix(false)]
#[case::keys_only(true)]
#[tokio::test]
async fn test_remap_index_drops_a_covered_index(#[case] keys_only: bool) {
    let mut dataset = write_btree_table("memory://", &["a"], None).await;
    let a = dataset.schema().field_id("a").unwrap();
    let b = dataset.schema().field_id("b").unwrap();
    let plain = dataset.load_indices().await.unwrap()[0].clone();
    let fields = if keys_only { vec![a] } else { vec![a, b] };
    let transaction = redeclare_covering(&dataset, &plain, fields, vec![b]);
    dataset
        .apply_commit(transaction, &Default::default(), &Default::default())
        .await
        .unwrap();
    assert_eq!(
        covering_bits(&dataset).0 & FLAG_INDEPENDENT_COVERING_FIELDS != 0,
        keys_only,
        "precondition: the committed layout"
    );

    let result = remap_index(
        &dataset,
        &plain.uuid,
        &RowAddrTranslator::sync(RowAddrRemap::empty()),
        None,
    )
    .await
    .unwrap();
    assert_eq!(result, RemapResult::Drop);
}

/// A legacy-format FTS index cannot be remapped in place, so a rewrite
/// rebuilds it by rescanning -- and that scan sees the addresses the rewrite
/// is about to retire. Without translating them the rebuilt index points at
/// fragments the commit removes, and the same query silently returns nothing
/// rather than failing.
#[tokio::test]
async fn test_legacy_fts_index_survives_eager_compaction() {
    use crate::dataset::optimize::{CompactionOptions, compact_files};
    use lance_index::scalar::FullTextSearchQuery;
    let dir = copy_test_data_to_tmp("0.27.0/legacy_fts_index").unwrap();
    let mut dataset = Dataset::open(&dir.path_str()).await.unwrap();
    dataset.delete("contains(text, 'happy')").await.unwrap();
    let before = dataset
        .scan()
        .full_text_search(FullTextSearchQuery::new("puppy".into()))
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(before.num_rows(), 2);
    let metrics = compact_files(
        &mut dataset,
        CompactionOptions {
            defer_index_remap: false,
            materialize_deletions: true,
            materialize_deletions_threshold: 0.1,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    assert!(
        metrics.fragments_removed > 0,
        "compaction must rewrite the indexed fragment"
    );
    assert_eq!(dataset.count_rows(None).await.unwrap(), 2);
    let after = dataset
        .scan()
        .full_text_search(FullTextSearchQuery::new("puppy".into()))
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(
        after.num_rows(),
        before.num_rows(),
        "legacy indexed rows must survive eager compaction"
    );
}

#[tokio::test]
async fn test_legacy_fts_index_survives_deferred_remap_compaction() {
    let dir = copy_test_data_to_tmp("0.27.0/legacy_fts_index").unwrap();
    let mut dataset = Dataset::open(&dir.path_str()).await.unwrap();
    dataset.delete("text = 'frodo was a puppy'").await.unwrap();

    let run_query = |ds: &Dataset, query: &str| {
        let ds = ds.clone();
        let query = query.to_string();
        async move {
            let batch = ds
                .scan()
                .full_text_search(FullTextSearchQuery::new(query))
                .unwrap()
                .try_into_batch()
                .await
                .unwrap();
            let texts = batch["text"].as_string::<i32>();
            let scores = batch["_score"].as_primitive::<Float32Type>();
            let mut results: HashMap<String, f32> = HashMap::new();
            for i in 0..batch.num_rows() {
                results.insert(texts.value(i).to_string(), scores.value(i));
            }
            results
        }
    };

    let queries = ["puppy", "happy", "tail", "frodo puppy"];
    let mut before_scores = HashMap::new();
    for query in queries {
        let scores = run_query(&dataset, query).await;
        assert!(
            !scores.is_empty(),
            "pre-compaction query '{query}' must match"
        );
        before_scores.insert(query, scores);
    }

    let pre_compaction_version = dataset.manifest.version;
    let metrics = compact_files(
        &mut dataset,
        CompactionOptions {
            defer_index_remap: true,
            materialize_deletions: true,
            materialize_deletions_threshold: 0.1,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    assert!(
        metrics.fragments_removed > 0,
        "compaction must rewrite the indexed fragment"
    );
    assert_eq!(dataset.count_rows(None).await.unwrap(), 2);
    assert!(
        dataset.frag_reuse_index().await.unwrap().is_some(),
        "deferred compaction must record a fragment reuse history"
    );

    for query in queries {
        let after = run_query(&dataset, query).await;
        assert_eq!(
            after, before_scores[query],
            "query '{query}' scores must match pre-compaction after deferred remap"
        );
    }

    // Querying the pre-compaction snapshot through the same session cache must
    // still return exact scores (cached postings must stay untranslated).
    let pre_compaction = dataset
        .checkout_version(pre_compaction_version)
        .await
        .unwrap();
    for query in queries {
        let historical = run_query(&pre_compaction, query).await;
        assert_eq!(
            historical, before_scores[query],
            "historical query '{query}' must not see translated cache entries"
        );
    }
}
