// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;

use arrow_array::types::{Int32Type, UInt64Type};
use arrow_array::{
    Array, FixedSizeListArray, Float32Array, RecordBatch, RecordBatchIterator, RecordBatchReader,
    cast::AsArray, record_batch,
};
use arrow_schema::Field;
use lance::dataset::cleanup::CleanupPolicy;
use lance::dataset::optimize::{CompactionOptions, compact_files};
use lance::dataset::scanner::{ColumnOrdering, MaterializationStyle};
use lance::dataset::{MergeInsertBuilder, UpdateBuilder, WhenMatched, WhenNotMatched, WriteParams};
use lance::index::{DatasetIndexExt, vector::VectorIndexParams};
use lance::{Dataset, Error, Result};
use lance_arrow::RecordBatchExt;
use lance_core::utils::{address::RowAddress, tempfile::TempStrDir};
use lance_datagen::{BatchCount, RowCount, array, gen_batch};
use lance_index::{
    IndexParams, IndexType,
    optimize::OptimizeOptions,
    scalar::{
        BuiltinIndexType, FullTextSearchQuery, InvertedIndexParams, ScalarIndexParams,
        minhash_lsh::MinHashQuery,
    },
};
use lance_linalg::distance::MetricType;
use lance_select::RowAddrTreeMap;
use lance_table_runtime::TableBuilder;
use rstest::rstest;

fn rows(batch: &RecordBatch) -> Vec<(i32, i32)> {
    batch["key"]
        .as_primitive::<Int32Type>()
        .values()
        .iter()
        .copied()
        .zip(
            batch["payload"]
                .as_primitive::<Int32Type>()
                .values()
                .iter()
                .copied(),
        )
        .collect()
}

async fn identities(dataset: &Dataset) -> Result<BTreeMap<i32, (u64, u64)>> {
    let batch = dataset
        .scan()
        .with_row_id()
        .with_row_address()
        .try_into_batch()
        .await?;
    let ids = batch["_rowid"].as_primitive::<UInt64Type>().values();
    let addresses = batch["_rowaddr"].as_primitive::<UInt64Type>().values();
    let identities: BTreeMap<_, _> = rows(&batch)
        .into_iter()
        .map(|(key, _)| key)
        .zip(ids.iter().copied().zip(addresses.iter().copied()))
        .collect();
    assert_eq!(identities.len(), batch.num_rows());
    Ok(identities)
}

async fn assert_removed_version(dataset: &Dataset, version: u64) {
    let error = dataset.checkout_version(version).await.unwrap_err();
    let expected_path = format!("_versions/{version}.manifest");
    assert!(
        matches!(&error, Error::DatasetNotFound { path, .. } if path.ends_with(&expected_path)),
        "{error}"
    );
}

#[tokio::test]
async fn stable_row_id_lookup_after_mutation_compaction_and_cleanup() -> Result<()> {
    let dir = TempStrDir::default();
    let input = record_batch!(
        ("key", Int32, [0, 1, 2, 3, 4, 5]),
        ("payload", Int32, [0, 10, 20, 30, 40, 50])
    )?;
    let reader = RecordBatchIterator::new([Ok(input.clone())], input.schema());
    let mut dataset = Dataset::write(
        reader,
        dir.as_str(),
        Some(WriteParams {
            enable_stable_row_ids: true,
            max_rows_per_group: 2,
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await?;
    assert!(dataset.manifest().uses_stable_row_ids());
    assert_eq!(dataset.get_fragments().len(), 3);
    let original_version = dataset.version_id();
    let original = identities(&dataset).await?;
    assert_ne!(original[&4].0, original[&4].1);

    dataset.delete("key = 1").await?;
    let updated = UpdateBuilder::new(Arc::new(dataset))
        .update_where("key = 2")?
        .set("payload", "200")?
        .build()?
        .execute()
        .await?;
    let input = record_batch!(("key", Int32, [4, 6]), ("payload", Int32, [400, 60]))?;
    let reader = RecordBatchIterator::new([Ok(input.clone())], input.schema());
    let (merged, _) = MergeInsertBuilder::try_new(updated.new_dataset, vec!["key".into()])?
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::InsertAll)
        .try_build()?
        .execute_reader(reader)
        .await?;
    let before_compaction = identities(&merged).await?;
    assert_eq!(
        before_compaction.keys().copied().collect::<Vec<_>>(),
        [0, 2, 3, 4, 5, 6]
    );
    assert!(
        original
            .values()
            .all(|(id, _)| *id != before_compaction[&6].0)
    );
    for key in [0, 2, 3, 4, 5] {
        assert_eq!(before_compaction[&key].0, original[&key].0, "key={key}");
    }

    let mut dataset = (*merged).clone();
    let metrics = compact_files(&mut dataset, CompactionOptions::default(), None).await?;
    assert!(metrics.fragments_removed > 0, "{metrics:?}");
    let latest_version = dataset.version_id();
    dataset
        .cleanup(CleanupPolicy {
            versions: Some([original_version].into_iter().collect()),
            ..Default::default()
        })
        .execute()
        .await?;
    let dataset = Dataset::open(dir.as_str()).await?;
    assert_eq!(dataset.version_id(), latest_version);
    assert_removed_version(&dataset, original_version).await;
    let retained = dataset.checkout_version(merged.version_id()).await?;
    assert_eq!(retained.version_id(), merged.version_id());
    assert_eq!(retained.count_rows(None).await?, 6);
    let after = identities(&dataset).await?;
    assert_ne!(after[&4].1, before_compaction[&4].1);
    assert_eq!(after.len(), before_compaction.len());
    for (key, (id, _)) in before_compaction {
        assert_eq!(after[&key].0, id, "key={key}");
    }

    let mut lookup = dataset.scan();
    lookup.filter(&format!("_rowid = {} AND key = 4", original[&4].0))?;
    assert_eq!(rows(&lookup.try_into_batch().await?), [(4, 400)]);

    let mut page = dataset.scan();
    page.filter("key > 0")?
        .order_by(Some(vec![ColumnOrdering::asc_nulls_first("key".into())]))?
        .limit(Some(2), Some(1))?;
    assert_eq!(rows(&page.try_into_batch().await?), [(3, 30), (4, 400)]);

    let projection = dataset.schema().clone();
    let expected = [(0, 0), (2, 200), (3, 30), (4, 400), (5, 50), (6, 60)];
    let survivor_ids = [
        original[&0].0,
        original[&2].0,
        original[&3].0,
        original[&4].0,
        original[&5].0,
        after[&6].0,
    ];
    let result = dataset.take_rows(&survivor_ids, projection.clone()).await?;
    assert_eq!(rows(&result), expected);
    let ids = [
        after[&6].0,
        original[&1].0,
        after[&0].0,
        after[&6].0,
        u64::MAX,
    ];
    let result = dataset.take_rows(&ids, projection.clone()).await?;
    assert_eq!(rows(&result), [(6, 60), (0, 0), (6, 60)]);
    let logical_order = dataset
        .scan()
        .project(&["key"])?
        .scan_in_order(true)
        .try_into_batch()
        .await?;
    let keys = logical_order["key"].as_primitive::<Int32Type>();
    let expected_by_key: BTreeMap<_, _> = expected.into_iter().collect();
    let result = dataset.take(&[3, 0, 3], projection).await?;
    assert_eq!(
        rows(&result),
        [3, 0, 3].map(|position| {
            let key = keys.value(position);
            (key, expected_by_key[&key])
        })
    );
    Ok(())
}

/// Take every ID ever allocated, through the dataset and through a bare table, and compare
/// both with a scan of the same version.
async fn assert_takes_match_scan(dataset: &Dataset, step: &str) -> Result<()> {
    let scanned = dataset.scan().with_row_id().try_into_batch().await?;
    let live = scanned["_rowid"]
        .as_primitive::<UInt64Type>()
        .values()
        .iter()
        .copied()
        .zip(rows(&scanned))
        .collect::<BTreeMap<_, _>>();
    assert_eq!(live.len(), scanned.num_rows(), "{step}");
    let next = dataset.manifest().next_row_id;
    // 7 is coprime to every allocation count here, so this visits each ID once, out of order.
    assert_ne!(next % 7, 0, "{step}");
    let mut batch = (0..next).map(|i| i * 7 % next).collect::<Vec<_>>();
    batch.extend([batch[0], next, u64::MAX]);
    let singles = [0, next / 2, next - 1, next].map(|id| vec![id]);

    let table = TableBuilder::from_uri(dataset.uri())
        .with_version(dataset.version_id())
        .load()
        .await?;
    for ids in [vec![batch], singles.into()].concat() {
        let expected = ids
            .iter()
            .filter_map(|id| live.get(id).copied())
            .collect::<Vec<_>>();
        for (reader, taken) in [
            (
                "dataset",
                dataset.take_rows(&ids, dataset.schema().clone()).await?,
            ),
            ("table", table.take_rows(&ids, table.schema()).await?),
        ] {
            assert_eq!(
                rows(&taken),
                expected,
                "{step}: {reader} take of {} IDs",
                ids.len()
            );
        }
    }
    Ok(())
}

#[tokio::test]
async fn dataset_and_table_takes_follow_rows_through_table_history() -> Result<()> {
    let dir = TempStrDir::default();
    let batch = |keys: std::ops::Range<i32>| {
        let payload = keys.clone().map(|key| key * 10).collect::<Vec<_>>();
        record_batch!(
            ("key", Int32, keys.collect::<Vec<_>>()),
            ("payload", Int32, payload)
        )
    };
    let input = batch(0..40)?;
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(input.clone())], input.schema()),
        dir.as_str(),
        Some(WriteParams {
            enable_stable_row_ids: true,
            max_rows_per_file: 8,
            ..Default::default()
        }),
    )
    .await?;
    let first = dataset.version_id();
    assert_takes_match_scan(&dataset, "write").await?;

    dataset.delete("key % 5 = 1").await?;
    let deleted = dataset.version_id();
    assert_takes_match_scan(&dataset, "delete").await?;

    let updated = UpdateBuilder::new(Arc::new(dataset))
        .update_where("key % 3 = 0")?
        .set("payload", "payload + 1")?
        .build()?
        .execute()
        .await?;
    let mut dataset = (*updated.new_dataset).clone();
    assert_takes_match_scan(&dataset, "update").await?;

    let input = batch(40..53)?;
    dataset
        .append(
            RecordBatchIterator::new([Ok(input.clone())], input.schema()),
            None,
        )
        .await?;
    assert_takes_match_scan(&dataset, "append").await?;

    let metrics = compact_files(&mut dataset, CompactionOptions::default(), None).await?;
    assert!(metrics.fragments_removed > 0, "{metrics:?}");
    assert_takes_match_scan(&dataset, "compact").await?;

    // The versions share a session, so an older one must not see newer cached answers.
    for version in [first, deleted] {
        let old = dataset.checkout_version(version).await?;
        assert_takes_match_scan(&old, "checkout").await?;
    }
    let mut restored = dataset.checkout_version(deleted).await?;
    restored.restore().await?;
    assert_takes_match_scan(&restored, "restore").await
}

fn search_rows(start: i32, end: i32) -> impl RecordBatchReader + Send {
    let scalar = record_batch!(
        ("key", Int32, (start..end).collect::<Vec<_>>()),
        (
            "payload",
            Int32,
            (start..end).map(|key| key * 10).collect::<Vec<_>>()
        ),
        (
            "text",
            Utf8,
            (start..end)
                .map(|key| format!("lance token{key}"))
                .collect::<Vec<_>>()
        )
    )
    .unwrap();
    let vectors = FixedSizeListArray::from_iter_primitive::<arrow_array::types::Float32Type, _, _>(
        (start..end).map(|key| Some([Some(key as f32), Some(0.0)])),
        2,
    );
    let field = Field::new("vector", vectors.data_type().clone(), false);
    let batch = scalar.try_with_column(field, Arc::new(vectors)).unwrap();
    let schema = batch.schema();
    RecordBatchIterator::new(std::iter::once(Ok(batch)), schema)
}

// The union of both segments still includes the moved row's stable ID. Each
// search path must reject the old segment's hit without losing the new one.
#[rstest]
#[case::scalar(
    "payload",
    IndexType::BTree,
    ScalarIndexParams::default(),
    "ScalarIndexQuery:"
)]
#[case::fts(
    "text",
    IndexType::Inverted,
    InvertedIndexParams::default(),
    "MatchQuery:"
)]
#[case::minhash(
    "text",
    IndexType::MinHashLsh,
    ScalarIndexParams::for_builtin(BuiltinIndexType::MinHashLsh),
    "MinHashSearch:"
)]
#[case::vector(
    "vector",
    IndexType::Vector,
    VectorIndexParams::ivf_flat(1, MetricType::L2),
    "ANNSubIndex:"
)]
#[tokio::test]
async fn only_the_owning_segment_answers_for_a_moved_row(
    #[case] column: &str,
    #[case] index_type: IndexType,
    #[case] params: impl IndexParams,
    #[case] indexed_node: &str,
) -> Result<()> {
    let mut dataset = Dataset::write(
        search_rows(1, 9),
        "memory://",
        Some(WriteParams {
            enable_stable_row_ids: true,
            max_rows_per_file: 4,
            ..Default::default()
        }),
    )
    .await?;
    let original = dataset
        .create_index(&[column], index_type, None, &params, false)
        .await?;
    let hits = async |dataset: &Dataset, value: i32| {
        let mut scan = dataset.scan();
        scan.project(&["key"])?.with_row_id();
        match index_type {
            IndexType::BTree => scan.filter(&format!("payload = {}", value * 10))?,
            IndexType::Inverted => {
                scan.full_text_search(FullTextSearchQuery::new(format!("token{value}")))?
            }
            IndexType::MinHashLsh => scan
                .minhash_search(MinHashQuery::new(format!("lance token{value}"), column))?
                .limit(Some(8), None)?,
            // One IVF_FLAT partition and a radius below the spacing between vectors
            // make this an exact lookup, including when there should be no hit.
            IndexType::Vector => scan
                .nearest(column, &Float32Array::from(vec![value as f32, 0.0]), 8)?
                .distance_range(None, Some(0.5)),
            _ => unreachable!(),
        };
        let plan = scan.explain_plan(false).await?;
        assert!(
            plan.lines()
                .any(|line| line.trim_start().starts_with(indexed_node)),
            "{plan}"
        );
        let batch = scan.try_into_batch().await?;
        Ok::<_, Error>(
            batch["_rowid"]
                .as_primitive::<UInt64Type>()
                .values()
                .to_vec(),
        )
    };

    let (id, address) = identities(&dataset).await?[&6];
    assert_eq!(hits(&dataset, 6).await?, [id]);
    let updated = UpdateBuilder::new(Arc::new(dataset))
        .update_where("key = 6")?
        .set("payload", "600")?
        .set("text", "'lance token60'")?
        .set("vector", "array[60.0, 0.0]")?
        .build()?
        .execute()
        .await?;
    let mut dataset = updated.new_dataset.as_ref().clone();
    dataset.optimize_indices(&OptimizeOptions::append()).await?;

    let (moved_id, moved_address) = identities(&dataset).await?[&6];
    assert_eq!(moved_id, id);
    let from = RowAddress::new_from_u64(address).fragment_id();
    let to = RowAddress::new_from_u64(moved_address).fragment_id();
    assert_ne!(from, to);
    let segments = dataset.load_indices_by_name(&original.name).await?;
    assert_eq!(segments.len(), 2);
    assert!(segments.iter().any(|segment| segment.uuid == original.uuid));
    for segment in segments {
        let coverage = segment.fragment_bitmap.unwrap();
        assert_eq!(coverage.contains(from), segment.uuid == original.uuid);
        assert_eq!(coverage.contains(to), segment.uuid != original.uuid);
    }
    assert!(hits(&dataset, 6).await?.is_empty());
    assert_eq!(hits(&dataset, 60).await?, [id]);
    Ok(())
}

#[rstest]
#[case::vector(false, "ANNSubIndex:", "KNNVectorDistance:")]
#[case::fts(true, "MatchQuery:", "FlatMatchQuery:")]
#[tokio::test]
async fn stable_row_ids_search_covers_indexed_and_flat_rows_after_compaction(
    #[case] fts: bool,
    #[case] indexed_node: &str,
    #[case] flat_node: &str,
) -> Result<()> {
    let dir = TempStrDir::default();
    let write_params = WriteParams {
        enable_stable_row_ids: true,
        max_rows_per_group: 4,
        max_rows_per_file: 4,
        ..Default::default()
    };
    let mut dataset =
        Dataset::write(search_rows(0, 8), dir.as_str(), Some(write_params.clone())).await?;
    dataset
        .create_index_builder(&["key"], IndexType::BTree, &ScalarIndexParams::default())
        .await?;
    let index_name = "srid_search";
    if fts {
        dataset
            .create_index(
                &["text"],
                IndexType::Inverted,
                Some(index_name.into()),
                &InvertedIndexParams::default(),
                false,
            )
            .await?;
    } else {
        dataset
            .create_index(
                &["vector"],
                IndexType::Vector,
                Some(index_name.into()),
                &VectorIndexParams::ivf_flat(1, MetricType::L2),
                false,
            )
            .await?;
    }
    let indexed_version = dataset.version_id();
    dataset
        .append(search_rows(8, 16), Some(write_params.clone()))
        .await?;
    dataset.delete("key IN (3, 11)").await?;

    let first = compact_files(&mut dataset, CompactionOptions::default(), None).await?;
    assert!(first.fragments_removed > 0, "{first:?}");
    let retained_version = dataset.version_id();
    let stats: serde_json::Value =
        serde_json::from_str(&dataset.index_statistics(index_name).await?).unwrap();
    assert_eq!(stats["num_indexed_rows"], 7);
    assert_eq!(stats["num_unindexed_rows"], 7);

    let query = async |dataset: &Dataset, end: i32, expect_tail: bool| {
        let mut scan = dataset.scan();
        scan.prefilter(true)
            .filter(&format!("key >= 2 AND key < {end}"))?;
        scan.project(&["key", "payload"])?;
        if fts {
            scan.full_text_search(FullTextSearchQuery::new("lance".into()))?;
        } else {
            scan.nearest("vector", &Float32Array::from(vec![0.0; 2]), 20)?
                .minimum_nprobes(1)
                .maximum_nprobes(1);
        }
        scan.order_by(Some(vec![ColumnOrdering::asc_nulls_first("key".into())]))?;
        let plan = scan.explain_plan(false).await?;
        assert!(plan.contains("ScalarIndexQuery:"), "{plan}");
        assert!(
            plan.lines()
                .any(|line| line.trim_start().starts_with(indexed_node)),
            "{plan}"
        );
        if expect_tail {
            assert!(
                plan.lines()
                    .any(|line| line.trim_start().starts_with(flat_node)),
                "{plan}"
            );
        }
        let expected: Vec<_> = (2..end)
            .filter(|key| ![3, 11].contains(key))
            .map(|key| (key, key * 10))
            .collect();
        assert_eq!(rows(&scan.try_into_batch().await?), expected);
        Ok::<_, lance::Error>(())
    };
    query(&dataset, 14, true).await?;
    if !fts {
        let mut rank = dataset.scan();
        rank.prefilter(true).filter("key >= 2 AND key < 14")?;
        rank.project(&["key", "payload"])?;
        rank.nearest("vector", &Float32Array::from(vec![7.25, 0.0]), 3)?
            .minimum_nprobes(1)
            .maximum_nprobes(1);
        assert_eq!(
            rows(&rank.try_into_batch().await?),
            [(7, 70), (8, 80), (6, 60)]
        );
    }

    dataset.optimize_indices(&OptimizeOptions::append()).await?;
    dataset
        .append(search_rows(16, 24), Some(write_params))
        .await?;
    let second = compact_files(&mut dataset, CompactionOptions::default(), None).await?;
    assert!(second.fragments_removed > 0, "{second:?}");
    dataset.optimize_indices(&OptimizeOptions::append()).await?;
    let latest_version = dataset.version_id();
    dataset
        .cleanup(CleanupPolicy {
            versions: Some([indexed_version].into_iter().collect()),
            ..Default::default()
        })
        .execute()
        .await?;

    let dataset = Dataset::open(dir.as_str()).await?;
    assert_eq!(dataset.version_id(), latest_version);
    assert_removed_version(&dataset, indexed_version).await;
    let retained = dataset.checkout_version(retained_version).await?;
    assert_eq!(retained.version_id(), retained_version);
    query(&retained, 14, true).await?;
    let stats: serde_json::Value =
        serde_json::from_str(&dataset.index_statistics(index_name).await?).unwrap();
    assert_eq!(stats["num_indexed_rows"], 22);
    assert_eq!(stats["num_unindexed_rows"], 0);
    query(&dataset, 22, false).await?;
    Ok(())
}

#[tokio::test]
async fn stable_row_stream_reads_only_matching_deletions() -> Result<()> {
    let dir = TempStrDir::default();
    let reader = gen_batch()
        .col("i", array::step::<Int32Type>())
        .col("payload", array::step::<Int32Type>())
        .into_reader_rows(RowCount::from(16), BatchCount::from(64));
    let mut dataset = Dataset::write(
        reader,
        dir.as_str(),
        Some(WriteParams {
            max_rows_per_file: 16,
            enable_stable_row_ids: true,
            ..Default::default()
        }),
    )
    .await?;
    dataset.delete("i % 16 = 0").await?;
    assert_eq!(dataset.fragments().len(), 64);
    assert!(
        dataset
            .fragments()
            .iter()
            .all(|f| f.deletion_file.is_some())
    );

    // Reopen with a cold cache. Only the first stage knows the physical address.
    let dataset = Dataset::open(&dir).await?;
    let store = dataset.storage(None).await?;
    store.io_stats_incremental();
    let batch = dataset
        .scan()
        .with_physical_row_addr_prefilter(RowAddrTreeMap::from_iter([u64::from(
            RowAddress::new_from_parts(32, 1),
        )]))
        .filter("i > 0")?
        .materialization_style(MaterializationStyle::AllLate)
        .project(&["payload"])?
        .try_into_batch()
        .await?;
    assert_eq!(
        batch["payload"].as_primitive::<Int32Type>().values(),
        &[513]
    );
    let files = store
        .io_stats_snapshot()
        .requests
        .into_iter()
        .map(|request| request.path)
        .filter(|path| path.as_ref().contains("_deletions/"))
        .collect::<HashSet<_>>();
    assert_eq!(files.len(), 1);
    Ok(())
}
