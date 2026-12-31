// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! End-to-end regression tests for ENT-5367: legacy row-ID-domain scalar and
//! FTS indexes on stable-row-ID (SRID) tables whose `fragment_bitmap` was
//! falsely extended by historical Lance Core 12 / Core 14 Spark `MERGE INTO`
//! or `UPDATE` writers (including after eager compaction and during
//! `optimize_indices()` repair with 0 new rows).

use std::collections::HashSet;
use std::sync::Arc;

use arrow_array::builder::{ListBuilder, StringBuilder};
use arrow_array::cast::AsArray;
use arrow_array::types::{Float32Type, Int32Type};
use arrow_array::{
    Array, ArrayRef, FixedSizeListArray, Float32Array, Int32Array, RecordBatch,
    RecordBatchIterator, StringArray,
};
use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
use futures::TryStreamExt;
use lance_arrow::FixedSizeListArrayExt;
use lance_core::utils::tempfile::TempStrDir;
use lance_index::IndexType;
use lance_index::metrics::NoOpMetricsCollector;
use lance_index::optimize::OptimizeOptions;
use lance_index::scalar::bitmap::BITMAP_ROW_ID_DOMAIN_VERSION;
use lance_index::scalar::btree::BTREE_ROW_ID_DOMAIN_VERSION;
use lance_index::scalar::inverted::query::{FtsQuery, MatchQuery, PhraseQuery};
use lance_index::scalar::inverted::{DocumentGranularity, InvertedIndexParams};
use lance_index::scalar::label_list::LABEL_LIST_ROW_ID_DOMAIN_VERSION;
use lance_index::scalar::minhash_lsh::MinHashQuery;
use lance_index::scalar::{BuiltinIndexType, FullTextSearchQuery, ScalarIndexParams};
use lance_index::vector::{DEFAULT_QUERY_PARALLELISM, Query};
use lance_linalg::distance::MetricType;
use lance_table::format::overlay::OverlayCoverage;
use prost::Message;
use roaring::RoaringBitmap;

use super::dataset_overlay_index_masking::commit_overlay;
use crate::datafusion::lookup_index::load_lookup_index;
use crate::dataset::cleanup::CleanupPolicyBuilder;
use crate::dataset::optimize::{CompactionOptions, compact_files};
use crate::dataset::retrieval::{CheckedIndexedBm25, resolve_fts_target};
use crate::dataset::scanner::{QueryFilter, ScalarIndexPolicy};
use crate::dataset::transaction::{Operation, Transaction, UpdateMode};
use crate::dataset::{MergeInsertBuilder, UpdateBuilder, WhenMatched, WhenNotMatched, WriteParams};
use crate::index::DatasetIndexExt;
use crate::index::frag_reuse_reader::tests::{persist_fixture, persist_fixture_with_transaction};
use crate::index::loading::DatasetIndexInternalExt;
use crate::index::optimize::{commit_optimize_indices, plan_optimize_indices};
use crate::index::provenance::legacy_row_id_has_suspect_fragments;
use crate::index::vector::VectorIndexParams;
use crate::{Dataset, Error};

fn copy_dir_recursive(src: &std::path::Path, dst: &std::path::Path) {
    std::fs::create_dir_all(dst).unwrap();
    for entry in std::fs::read_dir(src).unwrap() {
        let entry = entry.unwrap();
        let dst_path = dst.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            copy_dir_recursive(&entry.path(), &dst_path);
        } else {
            std::fs::copy(entry.path(), dst_path).unwrap();
        }
    }
}

fn to_format_tx(tx: &Transaction) -> lance_table::format::Transaction {
    lance_table::format::pb::Transaction::try_from(tx)
        .unwrap()
        .into()
}

fn srid_write_params(max_rows_per_file: usize) -> WriteParams {
    WriteParams {
        max_rows_per_file,
        enable_stable_row_ids: true,
        ..Default::default()
    }
}

fn make_kv_batch(ids: &[i32], ks: &[i32], gs: &[i32], texts: &[&str]) -> RecordBatch {
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        ArrowField::new("k", DataType::Int32, true),
        ArrowField::new("g", DataType::Int32, false),
        ArrowField::new("text", DataType::Utf8, false),
    ]));
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from(ids.to_vec())) as ArrayRef,
            Arc::new(Int32Array::from(ks.to_vec())) as ArrayRef,
            Arc::new(Int32Array::from(gs.to_vec())) as ArrayRef,
            Arc::new(StringArray::from(texts.to_vec())) as ArrayRef,
        ],
    )
    .unwrap()
}

fn make_kv_batch_with_labels(
    ids: &[i32],
    ks: &[i32],
    gs: &[i32],
    labels: &[Vec<&str>],
    texts: &[&str],
) -> RecordBatch {
    let mut label_builder = ListBuilder::new(StringBuilder::new());
    for row_labels in labels {
        for label in row_labels {
            label_builder.values().append_value(label);
        }
        label_builder.append(true);
    }
    let label_array = label_builder.finish();
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        ArrowField::new("k", DataType::Int32, true),
        ArrowField::new("g", DataType::Int32, false),
        ArrowField::new("labels", label_array.data_type().clone(), false),
        ArrowField::new("text", DataType::Utf8, false),
    ]));
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from(ids.to_vec())) as ArrayRef,
            Arc::new(Int32Array::from(ks.to_vec())) as ArrayRef,
            Arc::new(Int32Array::from(gs.to_vec())) as ArrayRef,
            Arc::new(label_array) as ArrayRef,
            Arc::new(StringArray::from(texts.to_vec())) as ArrayRef,
        ],
    )
    .unwrap()
}

async fn query_ids(dataset: &Dataset, filter: &str, use_scalar_index: bool) -> Vec<i32> {
    let batches: Vec<RecordBatch> = dataset
        .scan()
        .project(&["id"])
        .unwrap()
        .filter(filter)
        .unwrap()
        .use_scalar_index(use_scalar_index)
        .try_into_stream()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    let mut out: Vec<i32> = batches
        .into_iter()
        .flat_map(|batch| {
            batch["id"]
                .as_primitive::<Int32Type>()
                .values()
                .iter()
                .copied()
                .collect::<Vec<_>>()
        })
        .collect();
    out.sort_unstable();
    out
}

async fn count_with_filter(dataset: &Dataset, filter: &str, use_scalar_index: bool) -> usize {
    dataset
        .scan()
        .filter(filter)
        .unwrap()
        .use_scalar_index(use_scalar_index)
        .count_rows()
        .await
        .unwrap() as usize
}

async fn assert_filter_parity(dataset: &Dataset, filters: &[&str]) {
    for &filter in filters {
        let indexed = query_ids(dataset, filter, true).await;
        let scanned = query_ids(dataset, filter, false).await;
        assert_eq!(
            indexed, scanned,
            "indexed vs scan row-set mismatch for filter `{filter}`"
        );
        let indexed_count = count_with_filter(dataset, filter, true).await;
        let scanned_count = count_with_filter(dataset, filter, false).await;
        assert_eq!(
            indexed_count, scanned_count,
            "indexed vs scan count mismatch for filter `{filter}`"
        );
        assert_eq!(indexed_count, scanned.len());
    }
}

/// Downgrade an index built on a single initial fragment (where row IDs equal
/// row addresses) to a legacy row-ID-domain `index_version`, keeping its
/// `dataset_version` aligned with its publication commit.
async fn downgrade_index_to_legacy_version(
    dataset: &mut Dataset,
    index_name: &str,
    legacy_version: i32,
) -> (uuid::Uuid, u64) {
    let mut stored = dataset
        .table_view()
        .to_table()
        .load_index_metadata()
        .await
        .unwrap()
        .as_ref()
        .clone();
    let idx = stored
        .iter_mut()
        .find(|idx| idx.name == index_name)
        .expect("index must exist");
    let build_version = dataset.manifest.version;
    idx.index_version = legacy_version;
    idx.dataset_version = build_version;
    let uuid = idx.uuid;
    let new_idx = idx.clone();
    let tx = Transaction::new(
        build_version,
        Operation::CreateIndex {
            new_indices: vec![new_idx.clone()],
            removed_indices: vec![new_idx],
        },
        None,
    );
    persist_fixture_with_transaction(dataset, stored, Some(to_format_tx(&tx))).await;
    (uuid, build_version)
}

/// Simulate Core 12 / Core 14's `register_pure_rewrite_rows_update_frags_in_indices`
/// bug: falsely insert `extra_frags` into `index_name`'s `fragment_bitmap` while
/// keeping its original `dataset_version` and `uuid` untouched (and without
/// creating a `CreateIndex` transaction).
async fn falsely_claim_fragments(
    dataset: &mut Dataset,
    index_name: &str,
    extra_frags: &[u32],
    build_version: u64,
) {
    let mut stored = dataset
        .table_view()
        .to_table()
        .load_index_metadata()
        .await
        .unwrap()
        .as_ref()
        .clone();
    let idx = stored
        .iter_mut()
        .find(|idx| idx.name == index_name)
        .expect("index must exist");
    idx.dataset_version = build_version;
    let bm = idx.fragment_bitmap.get_or_insert_with(RoaringBitmap::new);
    for &frag_id in extra_frags {
        bm.insert(frag_id);
    }
    persist_fixture(dataset, stored).await;
}

/// Reproduces ENT-5367 end-to-end for Spark 0.8.0 (Core 12) BTree v0 on SRID:
/// 1. Pre-compaction MERGE INTO (delete + insert in new fragment falsely claimed):
///    equality (`k = 3`), range, IN, negated (`k != 3`, `NOT IN`, `IS NOT NULL`),
///    and COUNT(*) all match scan 100%, `load_indices()` stays unmutated (ENT-5368),
///    and `ScalarIndexPolicy::RequireFull` rejects.
/// 2. Post-compaction (200 -> 1 fragment with ~5% stale rows):
///    exact results on positive/negated/COUNT(*), stays in `stale_rows` (indexed
///    path active via `overlay_block` + Stale-Take), single-key `merge_insert`
///    (`LookupIndex`) produces zero duplicate primary keys.
/// 3. Explicit `optimize_indices()` with 0 new rows upgrades v0 -> v1 and repairs
///    coverage cleanly.
#[tokio::test]
async fn test_spark_merge_into_btree_v0_pre_and_post_compaction() {
    let dir = TempStrDir::default();
    let n = 200i32;
    let ids: Vec<i32> = (0..n).collect();
    // Initial data has NO rows with k = 3 (k = id + 100), so after MERGE INTO
    // inserts 10 rows with k = 3, a broken index returns 0 instead of 10!
    let ks: Vec<i32> = (0..n).map(|i| i + 100).collect();
    let gs: Vec<i32> = (0..n).map(|i| i % 5).collect();
    let texts: Vec<&str> = vec!["alpha"; n as usize];
    let batch = make_kv_batch(&ids, &ks, &gs, &texts);

    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        dir.as_str(),
        Some(srid_write_params(1000)),
    )
    .await
    .unwrap();
    assert_eq!(dataset.fragments().len(), 1);

    dataset
        .create_index(
            &["k"],
            IndexType::BTree,
            Some("k_idx".into()),
            &ScalarIndexParams::for_builtin(BuiltinIndexType::BTree),
            false,
        )
        .await
        .unwrap();
    let (_uuid, build_version) = downgrade_index_to_legacy_version(
        &mut dataset,
        "k_idx",
        BTREE_ROW_ID_DOMAIN_VERSION as i32,
    )
    .await;

    // Healthy unmutated v0: zero suspect fragments, stays metadata-only.
    let raw_idx = dataset.load_indices_by_name("k_idx").await.unwrap();
    assert!(!legacy_row_id_has_suspect_fragments(&dataset, &raw_idx[0]));

    // Simulate Spark 0.8.0 MERGE INTO: delete 10 rows and append 10 replacement
    // rows with k = 3 (so 10/200 = 5% stale after compaction), then falsely
    // claim the newly minted fragment in BTree v0 `fragment_bitmap`.
    dataset.delete("id < 10").await.unwrap();
    let merged_ids: Vec<i32> = (0..10).collect();
    let merged_ks: Vec<i32> = vec![3; 10];
    let merged_gs: Vec<i32> = vec![3; 10];
    let merged_texts: Vec<&str> = vec!["merged"; 10];
    let merged_batch = make_kv_batch(&merged_ids, &merged_ks, &merged_gs, &merged_texts);
    dataset
        .append(
            RecordBatchIterator::new([Ok(merged_batch.clone())], merged_batch.schema()),
            Some(srid_write_params(1000)),
        )
        .await
        .unwrap();
    let new_frag_id = dataset.fragments().last().unwrap().id as u32;
    falsely_claim_fragments(&mut dataset, "k_idx", &[new_frag_id], build_version).await;

    // ENT-5368 safety: raw `load_indices()` and `load_indices_by_name()` are NOT mutated.
    let raw_all = dataset.load_indices().await.unwrap();
    let raw_k = raw_all.iter().find(|i| i.name == "k_idx").unwrap();
    assert!(
        raw_k
            .fragment_bitmap
            .as_ref()
            .unwrap()
            .contains(new_frag_id),
        "load_indices() must remain unmutated for ENT-5368 Spark writer safety"
    );
    let raw_after = dataset.load_indices_by_name("k_idx").await.unwrap();
    assert!(
        raw_after[0]
            .fragment_bitmap
            .as_ref()
            .unwrap()
            .contains(new_frag_id),
        "load_indices_by_name() must remain unmutated for non-FTS scalar indexes"
    );
    // Query-path `unindexed_fragments()` sees the withdrawn fragment.
    let unindexed = dataset.unindexed_fragments("k_idx").await.unwrap();
    assert!(unindexed.iter().any(|f| f.id as u32 == new_frag_id));

    let filters = [
        "k = 3",
        "k >= 2 AND k <= 105",
        "k IN (3, 110, 115)",
        "k != 3",
        "k NOT IN (3, 110, 115)",
        "k IS NOT NULL",
    ];
    assert_filter_parity(&dataset, &filters).await;
    assert_eq!(query_ids(&dataset, "k = 3", true).await.len(), 10);

    // Create a full healthy v1 index on `g` AFTER the append so `g_idx` covers
    // 100% of live fragments while `k_idx` is damaged; RequireFull must reject
    // `k = 3` yet succeed on unrelated column `g = 150`.
    dataset
        .create_index(
            &["g"],
            IndexType::BTree,
            Some("g_idx".into()),
            &ScalarIndexParams::for_builtin(BuiltinIndexType::BTree),
            false,
        )
        .await
        .unwrap();
    let req_err = dataset
        .scan()
        .filter("k = 3")
        .unwrap()
        .scalar_index_policy(ScalarIndexPolicy::RequireFull)
        .try_into_batch()
        .await;
    assert!(req_err.is_err(), "RequireFull must reject damaged v0 index");
    let unrelated_ok = dataset
        .scan()
        .filter("g = 150")
        .unwrap()
        .scalar_index_policy(ScalarIndexPolicy::RequireFull)
        .try_into_batch()
        .await;
    assert!(
        unrelated_ok.is_ok(),
        "RequireFull on unrelated column must not be blocked by damaged k_idx"
    );

    // Eager compaction collapses the 2 fragments into 1 fragment (~5% stale).
    compact_files(
        &mut dataset,
        CompactionOptions {
            target_rows_per_fragment: 1000,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    assert_eq!(dataset.fragments().len(), 1);
    let compacted_frag_id = dataset.fragments()[0].id as u32;

    // Post-compaction: fragment stays in coverage with bounded `stale_rows`
    // (NOT withdrawn), so indexed execution remains active while returning
    // 100% exact positive, negated, and COUNT(*) results!
    let staleness = dataset
        .legacy_row_id_scalar_staleness("k_idx")
        .await
        .unwrap();
    let seg_staleness = staleness.values().next().expect("segment must be stale");
    assert!(
        seg_staleness.withdrawn_fragments.is_empty(),
        "5% stale compacted fragment should stay in coverage via stale_rows"
    );
    assert_eq!(
        seg_staleness
            .stale_rows
            .get(&compacted_frag_id)
            .map(RoaringBitmap::len),
        Some(10),
        "exact 10 merged rows must be flagged as stale physical offsets"
    );

    let plan = dataset
        .scan()
        .filter("k = 3")
        .unwrap()
        .explain_plan(true)
        .await
        .unwrap();
    assert!(
        plan.contains("ScalarIndexQuery")
            || plan.contains("ScalarIndexExec")
            || plan.contains("FilteredRead"),
        "post-compaction indexed path should stay active; plan:\n{plan}"
    );
    assert_filter_parity(&dataset, &filters).await;
    assert_eq!(query_ids(&dataset, "k = 3", true).await.len(), 10);

    // RequireFull still rejects post-compaction because stale rows are present.
    let req_err_compacted = dataset
        .scan()
        .filter("k = 3")
        .unwrap()
        .scalar_index_policy(ScalarIndexPolicy::RequireFull)
        .try_into_batch()
        .await;
    assert!(
        req_err_compacted.is_err(),
        "RequireFull must reject post-compaction partially stale v0 index"
    );

    // R2 P0 #2: `load_lookup_index` must include legacy `stale_rows` so
    // single-key `merge_insert` (`IndexJoinExec`) never misses stale compacted
    // keys or inserts duplicate primary keys!
    let lookup = load_lookup_index(&Arc::new(dataset.clone()), "k")
        .await
        .unwrap()
        .expect("lookup index must load on partially stale compacted v0");
    assert_eq!(
        lookup
            .stale_rows
            .get(&compacted_frag_id)
            .map(RoaringBitmap::len),
        Some(10),
        "LookupIndex.stale_rows must carry exact legacy stale offsets"
    );

    // End-to-end single-key `merge_insert` on an isolated copy of the
    // post-compaction table must match the stale compacted `k = 3` rows rather
    // than inserting duplicate `k = 3` rows, while leaving `dir` untouched for
    // the 0-new-rows `optimize_indices()` repair check below.
    {
        fn copy_dir_recursive(src: &std::path::Path, dst: &std::path::Path) {
            std::fs::create_dir_all(dst).unwrap();
            for entry in std::fs::read_dir(src).unwrap() {
                let entry = entry.unwrap();
                let dst_path = dst.join(entry.file_name());
                if entry.file_type().unwrap().is_dir() {
                    copy_dir_recursive(&entry.path(), &dst_path);
                } else {
                    std::fs::copy(entry.path(), dst_path).unwrap();
                }
            }
        }
        let merge_copy_dir = TempStrDir::default();
        copy_dir_recursive(
            std::path::Path::new(dir.as_str()),
            std::path::Path::new(merge_copy_dir.as_str()),
        );
        let merge_target = Arc::new(Dataset::open(merge_copy_dir.as_str()).await.unwrap());
        let upsert_batch = make_kv_batch(&[999], &[3], &[777], &["upserted"]);
        let mut merge_builder =
            MergeInsertBuilder::try_new(merge_target, vec!["k".into()]).unwrap();
        merge_builder
            .when_matched(WhenMatched::UpdateAll)
            .when_not_matched(WhenNotMatched::InsertAll);
        let (merged_ds, stats) = merge_builder
            .try_build()
            .unwrap()
            .execute_reader(Box::new(RecordBatchIterator::new(
                [Ok(upsert_batch.clone())],
                upsert_batch.schema(),
            )))
            .await
            .unwrap();
        assert_eq!(
            stats.num_inserted_rows, 0,
            "merge_insert must match stale compacted k=3 rows instead of inserting duplicates"
        );
        assert_eq!(stats.num_updated_rows, 10);
        assert_eq!(merged_ds.count_rows(None).await.unwrap(), 200);
        assert_filter_parity(&merged_ds, &["k = 3", "g = 777"]).await;
    }

    // Explicit `optimize_indices()` with 0 new rows must repair and upgrade
    // v0 -> address-domain v1 covering 100% of live rows!
    dataset
        .optimize_indices(&OptimizeOptions::default())
        .await
        .unwrap();
    let repaired = dataset.load_indices_by_name("k_idx").await.unwrap();
    assert_eq!(repaired.len(), 1);
    assert!(
        repaired[0].results_are_row_addrs(),
        "optimize_indices() with 0 new rows must upgrade damaged v0 to address-domain v1"
    );
    assert!(
        dataset
            .legacy_row_id_scalar_staleness("k_idx")
            .await
            .unwrap()
            .is_empty()
    );
    assert_filter_parity(&dataset, &filters).await;
}

/// Reproduces Spark 0.9.0 (Core 14) on Bitmap v0 and LabelList v1 (both pre-
/// and post-compaction), and verifies `optimize_indices()` repairs with 0 new rows.
#[tokio::test]
async fn test_spark_090_bitmap_v0_and_label_list_v1_pre_and_post_compaction() {
    let dir = TempStrDir::default();
    let n = 100i32;
    let ids: Vec<i32> = (0..n).collect();
    let ks: Vec<i32> = (0..n).collect();
    let gs: Vec<i32> = (0..n).map(|i| if i % 4 == 0 { 1 } else { 2 }).collect();
    let labels: Vec<Vec<&str>> = (0..n).map(|_| vec!["old_tag"]).collect();
    let texts: Vec<&str> = vec!["doc"; n as usize];
    let batch = make_kv_batch_with_labels(&ids, &ks, &gs, &labels, &texts);

    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        dir.as_str(),
        Some(srid_write_params(1000)),
    )
    .await
    .unwrap();

    dataset
        .create_index(
            &["g"],
            IndexType::Bitmap,
            Some("g_idx".into()),
            &ScalarIndexParams::for_builtin(BuiltinIndexType::Bitmap),
            false,
        )
        .await
        .unwrap();
    dataset
        .create_index(
            &["labels"],
            IndexType::LabelList,
            Some("labels_idx".into()),
            &ScalarIndexParams::for_builtin(BuiltinIndexType::LabelList),
            false,
        )
        .await
        .unwrap();

    let (_g_uuid, g_build) = downgrade_index_to_legacy_version(
        &mut dataset,
        "g_idx",
        BITMAP_ROW_ID_DOMAIN_VERSION as i32,
    )
    .await;
    let (_l_uuid, l_build) = downgrade_index_to_legacy_version(
        &mut dataset,
        "labels_idx",
        LABEL_LIST_ROW_ID_DOMAIN_VERSION as i32,
    )
    .await;

    // Simulate Spark 0.9.0 MERGE INTO touching 5 rows (5% stale after compaction).
    dataset.delete("id < 5").await.unwrap();
    let merged_ids: Vec<i32> = (0..5).collect();
    let merged_ks: Vec<i32> = (0..5).collect();
    let merged_gs: Vec<i32> = vec![3; 5];
    let merged_labels: Vec<Vec<&str>> = vec![vec!["new_tag", "old_tag"]; 5];
    let merged_texts: Vec<&str> = vec!["merged"; 5];
    let merged = make_kv_batch_with_labels(
        &merged_ids,
        &merged_ks,
        &merged_gs,
        &merged_labels,
        &merged_texts,
    );
    dataset
        .append(
            RecordBatchIterator::new([Ok(merged.clone())], merged.schema()),
            Some(srid_write_params(1000)),
        )
        .await
        .unwrap();
    let new_frag_id = dataset.fragments().last().unwrap().id as u32;
    falsely_claim_fragments(&mut dataset, "g_idx", &[new_frag_id], g_build).await;
    falsely_claim_fragments(&mut dataset, "labels_idx", &[new_frag_id], l_build).await;

    let filters = [
        "g = 3",
        "g != 3",
        "g IN (1, 3)",
        "array_has_any(labels, ['new_tag'])",
        "NOT array_has_any(labels, ['new_tag'])",
    ];
    assert_filter_parity(&dataset, &filters).await;
    assert_eq!(query_ids(&dataset, "g = 3", true).await.len(), 5);
    assert_eq!(
        query_ids(&dataset, "array_has_any(labels, ['new_tag'])", true)
            .await
            .len(),
        5
    );

    // Compact into 1 fragment and verify post-compaction parity + repair.
    compact_files(
        &mut dataset,
        CompactionOptions {
            target_rows_per_fragment: 1000,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    assert_filter_parity(&dataset, &filters).await;

    dataset
        .optimize_indices(&OptimizeOptions::default())
        .await
        .unwrap();
    assert!(dataset.load_indices_by_name("g_idx").await.unwrap()[0].results_are_row_addrs());
    assert!(dataset.load_indices_by_name("labels_idx").await.unwrap()[0].results_are_row_addrs());
    assert_filter_parity(&dataset, &filters).await;
}

/// Reproduces `lance-spark#917`: an UPDATE on an indexed column that preserves
/// `_rowid` and `created_at_version <= build_version` while bumping
/// `last_updated_at_version > build_version` with empty
/// `fields_for_preserving_frag_bitmap: []`.
#[tokio::test]
async fn test_spark_update_indexed_column_preserves_rowid_and_created_at() {
    let dir = TempStrDir::default();
    let n = 100i32;
    let ids: Vec<i32> = (0..n).collect();
    let ks: Vec<i32> = (0..n).collect();
    let gs: Vec<i32> = (0..n).map(|i| i % 4).collect();
    let texts: Vec<&str> = vec!["row"; n as usize];
    let batch = make_kv_batch(&ids, &ks, &gs, &texts);

    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        dir.as_str(),
        Some(srid_write_params(1000)),
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &["k"],
            IndexType::BTree,
            Some("k_idx".into()),
            &ScalarIndexParams::for_builtin(BuiltinIndexType::BTree),
            false,
        )
        .await
        .unwrap();
    let (_uuid, build_version) = downgrade_index_to_legacy_version(
        &mut dataset,
        "k_idx",
        BTREE_ROW_ID_DOMAIN_VERSION as i32,
    )
    .await;

    // Native UpdateBuilder updates `k` while preserving `_rowid` and
    // `created_at_version <= build_version` and stamping `last_updated_at_version`.
    let mut updated = UpdateBuilder::new(Arc::new(dataset))
        .update_where("id < 5")
        .unwrap()
        .set("k", "999")
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap()
        .new_dataset
        .as_ref()
        .clone();
    let moved_frag_id = updated.fragments().last().unwrap().id as u32;
    // Simulate legacy Spark's false bitmap claim (which passed `fields = []`).
    falsely_claim_fragments(&mut updated, "k_idx", &[moved_frag_id], build_version).await;

    // Notice `k = 999` has the new values AND `k = 0` must NO LONGER match!
    assert_filter_parity(&updated, &["k = 999", "k = 0", "k != 999", "k != 0"]).await;
    assert_eq!(query_ids(&updated, "k = 999", true).await.len(), 5);
    assert_eq!(query_ids(&updated, "k = 0", true).await.len(), 0);

    // Compact and re-verify exactness.
    compact_files(
        &mut updated,
        CompactionOptions {
            target_rows_per_fragment: 1000,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    assert_filter_parity(&updated, &["k = 999", "k = 0", "k != 999", "k != 0"]).await;

    // Follow-up unrelated-column UPDATE (`g = 888`) on the SAME 5 corrupted
    // rows overwrites `last_updated_at` from the unsafe `k` update version to
    // the safe `g` update version. Step 5's prefix-monotonic walk must stop at
    // the earlier unsafe commit so `k = 999` / `k = 0` remain 100% exact!
    let after_unrelated = UpdateBuilder::new(Arc::new(updated))
        .update_where("id < 5")
        .unwrap()
        .set("g", "888")
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap()
        .new_dataset
        .as_ref()
        .clone();
    assert_filter_parity(
        &after_unrelated,
        &["k = 999", "k = 0", "k != 999", "k != 0", "g = 888"],
    )
    .await;
    assert_eq!(query_ids(&after_unrelated, "k = 999", true).await.len(), 5);
    assert_eq!(query_ids(&after_unrelated, "k = 0", true).await.len(), 0);
}

/// Verifies all-withdrawn legacy v0 indexes cleanly fall back to scan without
/// panicking or throwing internal errors in `Scanner`, `ScalarIndexPolicy::RequireFull`,
/// single-key & composite-key `MergeInsert`, and `MinHash` (`flat_plan`).
#[tokio::test]
async fn test_all_withdrawn_v0_clean_fallback_scanner_merge_insert_and_minhash() {
    let dir = TempStrDir::default();
    let n = 20i32;
    let ids: Vec<i32> = (0..n).collect();
    let ks: Vec<i32> = (0..n).collect();
    let gs: Vec<i32> = (0..n).collect();
    let texts: Vec<&str> = (0..n)
        .map(|i| {
            if i % 2 == 0 {
                "quick brown fox jumps over lazy dog"
            } else {
                "hello world lance stable row id test"
            }
        })
        .collect();
    let batch = make_kv_batch(&ids, &ks, &gs, &texts);

    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        dir.as_str(),
        Some(srid_write_params(1000)),
    )
    .await
    .unwrap();

    dataset
        .create_index(
            &["k"],
            IndexType::BTree,
            Some("k_idx".into()),
            &ScalarIndexParams::for_builtin(BuiltinIndexType::BTree),
            false,
        )
        .await
        .unwrap();
    dataset
        .create_index(
            &["g"],
            IndexType::BTree,
            Some("g_idx".into()),
            &ScalarIndexParams::for_builtin(BuiltinIndexType::BTree),
            false,
        )
        .await
        .unwrap();
    let minhash_params = ScalarIndexParams::for_builtin(BuiltinIndexType::MinHashLsh);
    dataset
        .create_index(
            &["text"],
            IndexType::MinHashLsh,
            Some("mh_idx".into()),
            &minhash_params,
            false,
        )
        .await
        .unwrap();

    let (_k_uuid, k_build) = downgrade_index_to_legacy_version(
        &mut dataset,
        "k_idx",
        BTREE_ROW_ID_DOMAIN_VERSION as i32,
    )
    .await;
    let (_g_uuid, g_build) = downgrade_index_to_legacy_version(
        &mut dataset,
        "g_idx",
        BTREE_ROW_ID_DOMAIN_VERSION as i32,
    )
    .await;
    let (_mh_uuid, mh_build) = downgrade_index_to_legacy_version(&mut dataset, "mh_idx", 0).await;

    // Delete >50% of rows and replace them, then compact into 1 fragment (>25%
    // stale => ALL fragments withdrawn for k_idx, g_idx, and mh_idx!).
    dataset.delete("id < 12").await.unwrap();
    let repl_ids: Vec<i32> = (0..12).collect();
    let repl_ks: Vec<i32> = (100..112).collect();
    let repl_gs: Vec<i32> = (100..112).collect();
    let repl_texts: Vec<&str> = vec!["brand new minhash shingle document value"; 12];
    let repl = make_kv_batch(&repl_ids, &repl_ks, &repl_gs, &repl_texts);
    dataset
        .append(
            RecordBatchIterator::new([Ok(repl.clone())], repl.schema()),
            Some(srid_write_params(1000)),
        )
        .await
        .unwrap();
    let new_frag_id = dataset.fragments().last().unwrap().id as u32;
    falsely_claim_fragments(&mut dataset, "k_idx", &[new_frag_id], k_build).await;
    falsely_claim_fragments(&mut dataset, "g_idx", &[new_frag_id], g_build).await;
    falsely_claim_fragments(&mut dataset, "mh_idx", &[new_frag_id], mh_build).await;
    compact_files(
        &mut dataset,
        CompactionOptions {
            target_rows_per_fragment: 1000,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    assert_eq!(dataset.fragments().len(), 1);
    let only_frag = dataset.fragments()[0].id as u32;
    assert!(
        dataset
            .legacy_row_id_scalar_staleness("k_idx")
            .await
            .unwrap()
            .values()
            .next()
            .unwrap()
            .withdrawn_fragments
            .contains(only_frag),
        ">25% stale single fragment must withdraw all coverage"
    );

    // 1. Scanner falls back cleanly with exact results (zero crashes).
    assert_filter_parity(&dataset, &["k = 105", "k != 105", "k >= 100"]).await;

    // 2. RequireFull errors cleanly.
    assert!(
        dataset
            .scan()
            .filter("k = 105")
            .unwrap()
            .scalar_index_policy(ScalarIndexPolicy::RequireFull)
            .try_into_batch()
            .await
            .is_err()
    );

    // 3. MinHash falls back to `flat_plan` cleanly and finds the new text!
    let mh_res = dataset
        .scan()
        .minhash_search(MinHashQuery::new(
            "brand new minhash shingle document value",
            "text",
        ))
        .unwrap()
        .limit(Some(5), None)
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert!(
        mh_res.num_rows() > 0,
        "MinHash flat fallback must find new rows"
    );

    // 4. Composite-key `MergeInsert` (MapIndexExec path) and single-key `MergeInsert`
    //    must cleanly fall back to scan without crashing on all-withdrawn v0 indexes!
    let upsert_batch = make_kv_batch(&[0], &[100], &[100], &["updated_via_merge_insert"]);
    let mut mi =
        MergeInsertBuilder::try_new(Arc::new(dataset.clone()), vec!["k".into(), "g".into()])
            .unwrap();
    mi.when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::InsertAll);
    let (merged_ds, stats) = mi
        .try_build()
        .unwrap()
        .execute_reader(Box::new(RecordBatchIterator::new(
            [Ok(upsert_batch.clone())],
            upsert_batch.schema(),
        )))
        .await
        .unwrap();
    assert_eq!(stats.num_updated_rows, 1);
    assert_eq!(stats.num_inserted_rows, 0);
    assert_eq!(merged_ds.count_rows(None).await.unwrap(), n as usize);
}

/// Verifies R2 P0 #1 (`optimize.rs` & `append.rs`):
/// (a) Healthy unmutated v0 stays a no-op under `plan_optimize_indices`.
/// (b) Damaged v0 + genuinely unindexed newly appended fragment preserves BOTH
///     the damaged fragment AND the genuinely unindexed fragment through
///     `plan_optimize_indices` -> `OptimizeIndexTask::execute` -> `commit_optimize_indices`.
/// (c) Healthy v0 with a data overlay still refreshes the overlay on `optimize_indices()`.
#[tokio::test]
async fn test_optimize_indices_plan_and_execute_with_unindexed_and_healthy_controls() {
    let dir = TempStrDir::default();
    let n = 60i32;
    let ids: Vec<i32> = (0..n).collect();
    let ks: Vec<i32> = (0..n).collect();
    let gs: Vec<i32> = (0..n).map(|i| i % 3).collect();
    let texts: Vec<&str> = vec!["healthy"; n as usize];
    let batch = make_kv_batch(&ids, &ks, &gs, &texts);

    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        dir.as_str(),
        Some(srid_write_params(1000)),
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &["k"],
            IndexType::BTree,
            Some("k_idx".into()),
            &ScalarIndexParams::for_builtin(BuiltinIndexType::BTree),
            false,
        )
        .await
        .unwrap();
    let (_uuid, build_version) = downgrade_index_to_legacy_version(
        &mut dataset,
        "k_idx",
        BTREE_ROW_ID_DOMAIN_VERSION as i32,
    )
    .await;

    // (a) Healthy unmutated v0: `plan_optimize_indices` is a clean no-op!
    let empty_plan = plan_optimize_indices(&dataset, &OptimizeOptions::default())
        .await
        .unwrap();
    assert!(
        empty_plan.tasks.is_empty(),
        "healthy v0 index must remain a no-op under plan_optimize_indices"
    );

    // (c) Healthy v0 + data overlay on `k` (checked on a separate table copy):
    // `needs_no_rewrite_if_covered` is preserved so overlay refresh still runs!
    let overlay_dir = TempStrDir::default();
    let mut overlay_ds = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        overlay_dir.as_str(),
        Some(srid_write_params(1000)),
    )
    .await
    .unwrap();
    overlay_ds
        .create_index(
            &["k"],
            IndexType::BTree,
            Some("k_idx".into()),
            &ScalarIndexParams::for_builtin(BuiltinIndexType::BTree),
            false,
        )
        .await
        .unwrap();
    downgrade_index_to_legacy_version(&mut overlay_ds, "k_idx", BTREE_ROW_ID_DOMAIN_VERSION as i32)
        .await;
    let k_field_id = overlay_ds.schema().field("k").unwrap().id;
    let overlay_ds = commit_overlay(
        overlay_ds,
        "ov1",
        0,
        &[k_field_id],
        OverlayCoverage::Shared(Arc::new(RoaringBitmap::from_iter([0u32]))),
        vec![Arc::new(Int32Array::from(vec![777])) as ArrayRef],
    )
    .await;
    assert!(
        overlay_ds
            .legacy_row_id_scalar_staleness("k_idx")
            .await
            .unwrap()
            .is_empty(),
        "healthy covered v0 index with a live DataOverlay must NOT be falsely classified as legacy-corrupted"
    );
    assert_filter_parity(&overlay_ds, &["k = 777", "k = 0", "k != 777", "k != 0"]).await;
    let overlay_plan = plan_optimize_indices(&overlay_ds, &OptimizeOptions::default())
        .await
        .unwrap();
    assert!(
        !overlay_plan.tasks.is_empty(),
        "healthy covered v0 index with data overlay must still schedule overlay refresh"
    );

    // (b) Damaged v0 + genuinely unindexed newly appended fragment:
    // First corrupt v0 with 2 merged rows -> compact into 1 partially stale frag,
    // THEN append a brand-new genuinely unindexed fragment (ids 60..70, k=500).
    dataset.delete("id < 2").await.unwrap();
    let merged = make_kv_batch(&[0, 1], &[400, 401], &[0, 1], &["m", "m"]);
    dataset
        .append(
            RecordBatchIterator::new([Ok(merged.clone())], merged.schema()),
            Some(srid_write_params(1000)),
        )
        .await
        .unwrap();
    let merged_frag = dataset.fragments().last().unwrap().id as u32;
    falsely_claim_fragments(&mut dataset, "k_idx", &[merged_frag], build_version).await;
    compact_files(
        &mut dataset,
        CompactionOptions {
            target_rows_per_fragment: 1000,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    let appended = make_kv_batch(
        &(60..70).collect::<Vec<_>>(),
        &[500; 10],
        &[0; 10],
        &["new"; 10],
    );
    dataset
        .append(
            RecordBatchIterator::new([Ok(appended.clone())], appended.schema()),
            Some(srid_write_params(1000)),
        )
        .await
        .unwrap();
    let unindexed_frag_id = dataset.fragments().last().unwrap().id as u32;

    let opts = OptimizeOptions::default();
    let plan = plan_optimize_indices(&dataset, &opts).await.unwrap();
    assert_eq!(plan.tasks.len(), 1);
    assert!(
        plan.tasks[0].fragments.contains(&unindexed_frag_id),
        "plan_optimize_indices must NOT drop genuinely unindexed fragment when legacy_stale is non-empty"
    );
    let mut results = Vec::new();
    for task in &plan.tasks {
        results.push(
            task.execute(&dataset)
                .await
                .unwrap()
                .expect("optimize task must produce an index segment result"),
        );
    }
    commit_optimize_indices(&mut dataset, results, &opts)
        .await
        .unwrap();
    let final_idx = dataset.load_indices_by_name("k_idx").await.unwrap();
    assert_eq!(final_idx.len(), 1);
    assert!(final_idx[0].results_are_row_addrs());
    assert!(
        final_idx[0]
            .fragment_bitmap
            .as_ref()
            .unwrap()
            .contains(unindexed_frag_id),
        "rebuilt v1 index must cover genuinely unindexed fragment too"
    );
    assert_filter_parity(&dataset, &["k = 400", "k = 500", "k != 500"]).await;
}

/// Verifies Step 4 & Step 5 false-positive / false-exoneration invariants:
/// - Healthy native unrelated-column UPDATE (`fields_for_preserving_frag_bitmap != []`)
///   produces zero false positives.
/// - Healthy Core 12/14 `min()` merge watermark with clean `(build_version, V_pub)`
///   (even after compaction) produces zero false positives.
/// - Rebased `CreateIndex` (`tx.read_version < V_pub - 1`) does NOT exonerate
///   commits after `tx.read_version`.
/// - Core 12/14 `Update(RewriteRows)` with `!new_fragments.is_empty()` inside
///   `(build_version, V_pub)` does NOT raise `segment_watermark` past inserted rows.
#[tokio::test]
async fn test_core12_min_merge_watermark_healthy_vs_corrupted_and_unrelated_updates() {
    async fn create_v0_btree_fixture() -> (TempStrDir, Dataset, uuid::Uuid, u64) {
        let dir = TempStrDir::default();
        let n = 40i32;
        let ids: Vec<i32> = (0..n).collect();
        let ks: Vec<i32> = (0..n).collect();
        let gs: Vec<i32> = (0..n).collect();
        let texts: Vec<&str> = vec!["init"; n as usize];
        let batch = make_kv_batch(&ids, &ks, &gs, &texts);

        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            dir.as_str(),
            Some(srid_write_params(1000)),
        )
        .await
        .unwrap();
        dataset
            .create_index(
                &["k"],
                IndexType::BTree,
                Some("k_idx".into()),
                &ScalarIndexParams::for_builtin(BuiltinIndexType::BTree),
                false,
            )
            .await
            .unwrap();
        let (v0_uuid, build_version) = downgrade_index_to_legacy_version(
            &mut dataset,
            "k_idx",
            BTREE_ROW_ID_DOMAIN_VERSION as i32,
        )
        .await;
        (dir, dataset, v0_uuid, build_version)
    }

    // 1. Healthy native unrelated-column UPDATE (modifies `g`, NOT `k`).
    //    `UpdateBuilder` populates `fields_for_preserving_frag_bitmap = [g_id]`.
    {
        let (_dir, dataset, _, _) = create_v0_btree_fixture().await;
        let updated_unrelated = UpdateBuilder::new(Arc::new(dataset))
            .update_where("id < 4")
            .unwrap()
            .set("g", "999")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap()
            .new_dataset
            .as_ref()
            .clone();
        assert!(
            updated_unrelated
                .legacy_row_id_scalar_staleness("k_idx")
                .await
                .unwrap()
                .is_empty(),
            "healthy unrelated-column UPDATE must produce zero false positives on v0 k_idx"
        );
    }

    // 2. Healthy Core 12/14 `min()` merge watermark:
    //    Append clean new rows -> commit a `CreateIndex` at `V_pub` with
    //    `read_version == V_pub - 1`, new segment UUID, covering both fragments
    //    while stamping `dataset_version = build_version` (Core 12 `min()`).
    {
        let (_dir, mut min_merge_ds, _, build_version) = create_v0_btree_fixture().await;
        let extra = make_kv_batch(&[40, 41], &[40, 41], &[40, 41], &["e", "e"]);
        min_merge_ds
            .append(
                RecordBatchIterator::new([Ok(extra.clone())], extra.schema()),
                Some(srid_write_params(1000)),
            )
            .await
            .unwrap();
        let read_ver = min_merge_ds.manifest.version;
        let mut stored = min_merge_ds
            .table_view()
            .to_table()
            .load_index_metadata()
            .await
            .unwrap()
            .as_ref()
            .clone();
        let old_seg = stored.iter().find(|i| i.name == "k_idx").unwrap().clone();
        let mut merged_seg = old_seg.clone();
        merged_seg.uuid = uuid::Uuid::new_v4();
        merged_seg.dataset_version = build_version; // Core 12/14 `min()` watermark!
        merged_seg.fragment_bitmap = Some(min_merge_ds.fragment_bitmap().as_ref().clone());
        for s in &mut stored {
            if s.name == "k_idx" {
                *s = merged_seg.clone();
            }
        }
        let tx = Transaction::new(
            read_ver,
            Operation::CreateIndex {
                new_indices: vec![merged_seg.clone()],
                removed_indices: vec![old_seg.clone()],
            },
            None,
        );
        persist_fixture_with_transaction(&mut min_merge_ds, stored, Some(to_format_tx(&tx))).await;
        // Compact after V_pub too: `(build_version, V_pub)` had only Append -> clean!
        compact_files(
            &mut min_merge_ds,
            CompactionOptions {
                target_rows_per_fragment: 1000,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        assert!(
            min_merge_ds
                .legacy_row_id_scalar_staleness("k_idx")
                .await
                .unwrap()
                .is_empty(),
            "healthy Core 12/14 min() merge watermark + compaction must produce zero false positives"
        );
    }

    // 3. Rebased `CreateIndex` (`tx.read_version < V_pub - 1`):
    //    Commit Append at `v_late = read_ver + 1` AFTER `read_ver`, then commit
    //    `CreateIndex` with `tx.read_version = read_ver` that falsely claims
    //    `v_late`'s fragment -> watermark MUST clamp at `read_ver`, NOT `V_pub - 1`!
    {
        let (_dir, mut rebased_ds, v0_uuid, build_version) = create_v0_btree_fixture().await;
        let r_read_ver = rebased_ds.manifest.version;
        let late = make_kv_batch(&[50, 51], &[50, 51], &[50, 51], &["late", "late"]);
        rebased_ds
            .append(
                RecordBatchIterator::new([Ok(late.clone())], late.schema()),
                Some(srid_write_params(1000)),
            )
            .await
            .unwrap();
        let late_frag = rebased_ds.fragments().last().unwrap().id as u32;
        let mut r_stored = rebased_ds
            .table_view()
            .to_table()
            .load_index_metadata()
            .await
            .unwrap()
            .as_ref()
            .clone();
        let r_old = r_stored.iter().find(|i| i.name == "k_idx").unwrap().clone();
        assert_eq!(r_old.uuid, v0_uuid);
        let mut r_new = r_old.clone();
        r_new.uuid = uuid::Uuid::new_v4();
        r_new.dataset_version = build_version;
        r_new.fragment_bitmap = Some(rebased_ds.fragment_bitmap().as_ref().clone());
        for s in &mut r_stored {
            if s.name == "k_idx" {
                *s = r_new.clone();
            }
        }
        let rebased_tx = Transaction::new(
            r_read_ver, // strictly < V_pub - 1!
            Operation::CreateIndex {
                new_indices: vec![r_new.clone()],
                removed_indices: vec![r_old],
            },
            None,
        );
        persist_fixture_with_transaction(
            &mut rebased_ds,
            r_stored,
            Some(to_format_tx(&rebased_tx)),
        )
        .await;
        let r_staleness = rebased_ds
            .legacy_row_id_scalar_staleness("k_idx")
            .await
            .unwrap();
        assert!(
            r_staleness
                .get(&r_new.uuid)
                .is_some_and(|s| s.withdrawn_fragments.contains(late_frag)),
            "rebased CreateIndex must clamp pub_watermark to tx.read_version and withdraw late fragment"
        );
    }

    // 4. R2 P0 #3: Core 12/14 `Update(RewriteRows)` with `!new_fragments.is_empty()`
    //    and non-empty disjoint `fields_for_preserving_frag_bitmap` inside
    //    `(build_version, V_pub)` must NOT raise `segment_watermark` over inserted rows!
    {
        let (_dir, mut rw_ds, _, build_version) = create_v0_btree_fixture().await;
        let rw_read_ver = rw_ds.manifest.version;
        // Append a fragment first so we have a real fragment with `c_ver = rw_read_ver + 1`.
        let inserted = make_kv_batch(&[60, 61], &[60, 61], &[60, 61], &["ins", "ins"]);
        rw_ds
            .append(
                RecordBatchIterator::new([Ok(inserted.clone())], inserted.schema()),
                Some(srid_write_params(1000)),
            )
            .await
            .unwrap();
        let ins_frag = rw_ds.fragments().last().unwrap().clone();
        let ins_frag_id = ins_frag.id as u32;
        // Re-stamp that commit version with an `Operation::Update(RewriteRows)`
        // carrying `!new_fragments.is_empty()` and non-empty disjoint `g` field!
        let g_field_id = rw_ds.schema().field("g").unwrap().id as u32;
        let mut rw_stored = rw_ds
            .table_view()
            .to_table()
            .load_index_metadata()
            .await
            .unwrap()
            .as_ref()
            .clone();
        let rw_old = rw_stored
            .iter()
            .find(|i| i.name == "k_idx")
            .unwrap()
            .clone();
        let mut rw_claimed = rw_old.clone();
        rw_claimed
            .fragment_bitmap
            .get_or_insert_with(RoaringBitmap::new)
            .insert(ins_frag_id);
        for s in &mut rw_stored {
            if s.name == "k_idx" {
                *s = rw_claimed.clone();
            }
        }
        let rw_tx = Transaction::new(
            rw_read_ver,
            Operation::Update {
                removed_fragment_ids: vec![],
                updated_fragments: vec![],
                new_fragments: vec![ins_frag],
                fields_modified: vec![],
                compacted_sstables: vec![],
                mem_wal_dir_id: None,
                fields_for_preserving_frag_bitmap: vec![g_field_id],
                update_mode: Some(UpdateMode::RewriteRows),
                inserted_rows_filter: None,
                updated_fragment_offsets: None,
            },
            None,
        );
        persist_fixture_with_transaction(&mut rw_ds, rw_stored.clone(), Some(to_format_tx(&rw_tx)))
            .await;
        // Now publish a `CreateIndex` at `V_pub` that merges `rw_claimed` (with
        // `ins_frag_id` already inside `removed_indices` -> NOT in `N_pub`!).
        let mut rw_merged = rw_claimed.clone();
        rw_merged.uuid = uuid::Uuid::new_v4();
        rw_merged.dataset_version = build_version;
        for s in &mut rw_stored {
            if s.name == "k_idx" {
                *s = rw_merged.clone();
            }
        }
        let rw_pub_tx = Transaction::new(
            rw_ds.manifest.version,
            Operation::CreateIndex {
                new_indices: vec![rw_merged.clone()],
                removed_indices: vec![rw_claimed],
            },
            None,
        );
        persist_fixture_with_transaction(&mut rw_ds, rw_stored, Some(to_format_tx(&rw_pub_tx)))
            .await;
        let rw_staleness = rw_ds.legacy_row_id_scalar_staleness("k_idx").await.unwrap();
        assert!(
            rw_staleness
                .get(&rw_merged.uuid)
                .is_some_and(|s| s.withdrawn_fragments.contains(ins_frag_id)),
            "Update(RewriteRows) with !new_fragments.is_empty() in (build_version, V_pub) must NOT raise segment_watermark over inserted rows"
        );
    }
}

/// Verifies legacy row-ID-domain Inverted (v0..v3) staleness withdrawal on both
/// FTS queries and `contains_tokens`, plus `optimize_indices()` repair with 0 new rows.
#[tokio::test]
async fn test_legacy_inverted_v0_staleness_and_optimize_repair() {
    let dir = TempStrDir::default();
    let n = 40i32;
    let ids: Vec<i32> = (0..n).collect();
    let ks: Vec<i32> = (0..n).collect();
    let gs: Vec<i32> = (0..n).collect();
    let texts: Vec<&str> = vec!["ordinary document"; n as usize];
    let batch = make_kv_batch(&ids, &ks, &gs, &texts);

    // Build a genuine SRID dataset (with full row-version metadata) and attach
    // a genuine `_rowid`-domain Inverted v3 segment trained on the same 40 rows
    // (row IDs 0..40), matching historical SRID tables with legacy row-ID FTS.
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        dir.as_str(),
        Some(srid_write_params(1000)),
    )
    .await
    .unwrap();

    let legacy_src_dir = TempStrDir::default();
    let mut legacy_src = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        legacy_src_dir.as_str(),
        Some(WriteParams {
            max_rows_per_file: 1000,
            enable_stable_row_ids: false,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    legacy_src
        .create_index(
            &["text"],
            IndexType::Inverted,
            Some("text_idx".into()),
            &InvertedIndexParams::default(),
            false,
        )
        .await
        .unwrap();
    let mut saved_indices = legacy_src
        .table_view()
        .to_table()
        .load_index_metadata()
        .await
        .unwrap()
        .as_ref()
        .clone();
    assert!(
        !saved_indices[0].results_are_row_addrs(),
        "non-SRID Inverted build must be in row-ID domain"
    );

    let idx_uuid = saved_indices[0].uuid.to_string();
    copy_dir_recursive(
        &std::path::Path::new(legacy_src_dir.as_str())
            .join("_indices")
            .join(&idx_uuid),
        &std::path::Path::new(dir.as_str())
            .join("_indices")
            .join(&idx_uuid),
    );
    let build_version = dataset.manifest.version;
    for idx in &mut saved_indices {
        if idx.name == "text_idx" {
            idx.dataset_version = build_version;
        }
    }
    let published_text_idx = saved_indices
        .iter()
        .find(|idx| idx.name == "text_idx")
        .unwrap()
        .clone();
    let create_tx = Transaction::new(
        build_version,
        Operation::CreateIndex {
            new_indices: vec![published_text_idx],
            removed_indices: vec![],
        },
        None,
    );
    persist_fixture_with_transaction(&mut dataset, saved_indices, Some(to_format_tx(&create_tx)))
        .await;

    // Healthy legacy row-ID-domain Inverted segment works cleanly with zero staleness.
    assert!(
        dataset
            .legacy_row_id_scalar_staleness("text_idx")
            .await
            .unwrap()
            .is_empty()
    );
    let healthy_fts = dataset
        .scan()
        .full_text_search(FullTextSearchQuery::new("ordinary".into()))
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(healthy_fts.num_rows(), n as usize);

    // Unrelated-column Spark empty-field UPDATE on healthy legacy Inverted v3:
    // reads stay 100% exact via query-time withdrawal, while `merge(1)` and
    // default `optimize_indices()` stay strict no-ops (no bit-18 writer fence).
    {
        let unrelated_dir = TempStrDir::default();
        copy_dir_recursive(
            std::path::Path::new(dir.as_str()),
            std::path::Path::new(unrelated_dir.as_str()),
        );
        let mut unrelated_ds = Dataset::open(unrelated_dir.as_str()).await.unwrap();
        apply_legacy_spark_empty_field_update(
            std::path::Path::new(unrelated_dir.as_str()),
            &mut unrelated_ds,
            "text_idx",
            build_version,
            "id < 3",
            "g",
            "42",
        )
        .await;
        let unrelated_fts = unrelated_ds
            .scan()
            .full_text_search(FullTextSearchQuery::new("ordinary".into()))
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(unrelated_fts.num_rows(), n as usize);
        assert_filter_parity(&unrelated_ds, &["contains_tokens(text, 'ordinary')"]).await;
        let staleness = unrelated_ds
            .legacy_row_id_scalar_staleness("text_idx")
            .await
            .unwrap();
        assert!(!staleness.is_empty());
        assert!(staleness.values().all(|s| !s.confirmed_damaged));
        assert!(
            plan_optimize_indices(&unrelated_ds, &OptimizeOptions::default())
                .await
                .unwrap()
                .tasks
                .is_empty()
        );
        assert!(
            plan_optimize_indices(&unrelated_ds, &OptimizeOptions::merge(1))
                .await
                .unwrap()
                .tasks
                .is_empty(),
            "OptimizeOptions::merge(1) must NOT rebuild legacy Inverted v3 after unrelated Spark UPDATE"
        );
        let version_before = unrelated_ds.manifest.version;
        let flags_before = unrelated_ds.manifest.writer_feature_flags;
        let uuid_before = unrelated_ds
            .load_indices()
            .await
            .unwrap()
            .iter()
            .find(|i| i.name == "text_idx")
            .unwrap()
            .uuid;
        unrelated_ds
            .optimize_indices(&OptimizeOptions::default())
            .await
            .unwrap();
        unrelated_ds
            .optimize_indices(&OptimizeOptions::merge(1))
            .await
            .unwrap();
        assert_eq!(unrelated_ds.manifest.version, version_before);
        assert_eq!(unrelated_ds.manifest.writer_feature_flags, flags_before);
        let after_seg = unrelated_ds
            .load_indices()
            .await
            .unwrap()
            .iter()
            .find(|i| i.name == "text_idx")
            .unwrap()
            .clone();
        assert_eq!(after_seg.uuid, uuid_before);
        assert!(!after_seg.results_are_row_addrs());
    }

    // Simulate Spark MERGE INTO adding rows containing "needle_token".
    dataset.delete("id < 2").await.unwrap();
    let merged = make_kv_batch(
        &[0, 1],
        &[0, 1],
        &[0, 1],
        &["needle_token alpha", "needle_token beta"],
    );
    dataset
        .append(
            RecordBatchIterator::new([Ok(merged.clone())], merged.schema()),
            Some(srid_write_params(1000)),
        )
        .await
        .unwrap();
    let new_frag_id = dataset.fragments().last().unwrap().id as u32;
    falsely_claim_fragments(&mut dataset, "text_idx", &[new_frag_id], build_version).await;

    // Pre-compaction FTS and `contains_tokens` must both find the 2 "needle_token" rows!
    let pre_fts = dataset
        .scan()
        .full_text_search(FullTextSearchQuery::new("needle_token".into()))
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(pre_fts.num_rows(), 2);
    assert_filter_parity(&dataset, &["contains_tokens(text, 'needle_token')"]).await;

    // Post-compaction: legacy Inverted puts stale compacted fragment into
    // `withdrawn_fragments` so FTS flat scan and `contains_tokens` still find both rows!
    compact_files(
        &mut dataset,
        CompactionOptions {
            target_rows_per_fragment: 1000,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    let post_fts = dataset
        .scan()
        .full_text_search(FullTextSearchQuery::new("needle_token".into()))
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(post_fts.num_rows(), 2);
    assert_filter_parity(&dataset, &["contains_tokens(text, 'needle_token')"]).await;

    // `optimize_indices()` with 0 new rows rebuilds legacy Inverted -> address-domain!
    dataset
        .optimize_indices(&OptimizeOptions::default())
        .await
        .unwrap();
    let rebuilt = dataset.load_indices_by_name("text_idx").await.unwrap();
    assert!(
        rebuilt[0].results_are_row_addrs(),
        "optimize_indices() with 0 new rows must upgrade damaged legacy Inverted"
    );
    let after_opt = dataset
        .scan()
        .full_text_search(FullTextSearchQuery::new("needle_token".into()))
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(after_opt.num_rows(), 2);
    assert_filter_parity(&dataset, &["contains_tokens(text, 'needle_token')"]).await;
}

/// Build an SRID dataset with a genuine legacy `_rowid`-domain Inverted v3
/// index attached on `"text"` using `params`.
async fn build_srid_with_legacy_inverted_index(
    dir: &std::path::Path,
    texts: &[&str],
    max_rows_per_file: usize,
    params: &InvertedIndexParams,
) -> (Dataset, u64) {
    let n = texts.len() as i32;
    let ids: Vec<i32> = (0..n).collect();
    let ks: Vec<i32> = (0..n).collect();
    let gs: Vec<i32> = (0..n).collect();
    let batch = make_kv_batch(&ids, &ks, &gs, texts);

    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        dir.to_str().unwrap(),
        Some(srid_write_params(max_rows_per_file)),
    )
    .await
    .unwrap();

    // Write all rows into a single non-SRID fragment so their `_rowid` values
    // are contiguous `0..n`, matching the SRID dataset's stable row IDs even
    // when the SRID dataset spans multiple fragments.
    let legacy_src_dir = TempStrDir::default();
    let mut legacy_src = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        legacy_src_dir.as_str(),
        Some(WriteParams {
            max_rows_per_file: texts.len().max(1),
            enable_stable_row_ids: false,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    legacy_src
        .create_index(
            &["text"],
            IndexType::Inverted,
            Some("text_idx".into()),
            params,
            false,
        )
        .await
        .unwrap();
    let mut saved_indices = legacy_src
        .table_view()
        .to_table()
        .load_index_metadata()
        .await
        .unwrap()
        .as_ref()
        .clone();
    assert!(
        !saved_indices[0].results_are_row_addrs(),
        "non-SRID Inverted build must be in row-ID domain"
    );

    let idx_uuid = saved_indices[0].uuid.to_string();
    copy_dir_recursive(
        &std::path::Path::new(legacy_src_dir.as_str())
            .join("_indices")
            .join(&idx_uuid),
        &dir.join("_indices").join(&idx_uuid),
    );
    let build_version = dataset.manifest.version;
    let srid_frag_bitmap = dataset.fragment_bitmap().as_ref().clone();
    for idx in &mut saved_indices {
        if idx.name == "text_idx" {
            idx.dataset_version = build_version;
            idx.fragment_bitmap = Some(srid_frag_bitmap.clone());
        }
    }
    let published_text_idx = saved_indices
        .iter()
        .find(|idx| idx.name == "text_idx")
        .unwrap()
        .clone();
    let create_tx = Transaction::new(
        build_version,
        Operation::CreateIndex {
            new_indices: vec![published_text_idx],
            removed_indices: vec![],
        },
        None,
    );
    persist_fixture_with_transaction(&mut dataset, saved_indices, Some(to_format_tx(&create_tx)))
        .await;
    (dataset, build_version)
}

fn extract_fts_id_scores(batch: &RecordBatch) -> Vec<(i32, f32)> {
    let ids = batch["id"].as_primitive::<Int32Type>();
    let scores = batch["_score"].as_primitive::<Float32Type>();
    (0..batch.num_rows())
        .map(|i| (ids.value(i), scores.value(i)))
        .collect()
}

fn assert_fts_id_scores_eq(actual: &[(i32, f32)], expected: &[(i32, f32)], context: &str) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "{context}: result count mismatch (actual={actual:?}, expected={expected:?})"
    );
    for (idx, (&(actual_id, actual_score), &(expected_id, expected_score))) in
        actual.iter().zip(expected.iter()).enumerate()
    {
        assert_eq!(
            actual_id, expected_id,
            "{context}: rank {idx} id mismatch (actual={actual:?}, expected={expected:?})"
        );
        assert!(
            (actual_score - expected_score).abs() < 1e-5,
            "{context}: rank {idx} score mismatch for id={actual_id} (actual={actual_score}, expected={expected_score})"
        );
    }
}

/// Verifies that withdrawing legacy row-ID-domain Inverted coverage (both
/// complete withdrawal and partial multi-fragment withdrawal) scores the
/// current corpus exactly once, retains the index's custom tokenizer, and
/// collects whole-corpus BM25 statistics before applying candidate filters
/// or fragment selections for both Match and Phrase queries.
#[tokio::test]
async fn test_legacy_inverted_unrelated_update_preserves_ranking() {
    let texts = [
        "alpha alpha",
        "beta filler filler filler filler filler",
        "alpha",
    ];
    let match_query = FullTextSearchQuery::new("alpha beta".into()).limit(Some(3));
    let phrase_query = FullTextSearchQuery::new_query(FtsQuery::Phrase(
        PhraseQuery::new("beta filler".into()).with_column(Some("text".into())),
    ))
    .limit(Some(3));
    let params = InvertedIndexParams::default().with_position(true);

    // Case 1: Complete withdrawal (single fragment rewritten by unrelated-column UPDATE).
    {
        let dir = TempStrDir::default();
        let (mut ds, build_version) = build_srid_with_legacy_inverted_index(
            std::path::Path::new(dir.as_str()),
            &texts,
            1000,
            &params,
        )
        .await;
        assert_eq!(ds.fragments().len(), 1);

        let healthy_match = extract_fts_id_scores(
            &ds.scan()
                .full_text_search(match_query.clone())
                .unwrap()
                .try_into_batch()
                .await
                .unwrap(),
        );
        assert_eq!(
            healthy_match.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
            vec![0, 1, 2],
            "precondition: healthy Match ranking must put id=0 first"
        );
        let healthy_phrase = extract_fts_id_scores(
            &ds.scan()
                .full_text_search(phrase_query.clone())
                .unwrap()
                .try_into_batch()
                .await
                .unwrap(),
        );
        assert_eq!(
            healthy_phrase.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
            vec![1],
        );

        apply_legacy_spark_empty_field_update(
            std::path::Path::new(dir.as_str()),
            &mut ds,
            "text_idx",
            build_version,
            "id < 3",
            "g",
            "42",
        )
        .await;
        assert_eq!(
            ds.unindexed_fragments("text_idx").await.unwrap().len(),
            ds.fragments().len(),
            "Case 1 precondition: complete withdrawal leaves all fragments unindexed"
        );

        let after_match = extract_fts_id_scores(
            &ds.scan()
                .full_text_search(match_query.clone())
                .unwrap()
                .try_into_batch()
                .await
                .unwrap(),
        );
        assert_fts_id_scores_eq(&after_match, &healthy_match, "complete withdrawal Match");

        // Candidate filter must be applied at emission AFTER whole-corpus stats.
        let filtered_match = extract_fts_id_scores(
            &ds.scan()
                .filter("id < 2")
                .unwrap()
                .full_text_search(match_query.clone())
                .unwrap()
                .try_into_batch()
                .await
                .unwrap(),
        );
        let expected_filtered: Vec<(i32, f32)> = healthy_match
            .iter()
            .copied()
            .filter(|(id, _)| *id < 2)
            .collect();
        assert_fts_id_scores_eq(
            &filtered_match,
            &expected_filtered,
            "complete withdrawal filtered Match (whole-corpus stats)",
        );

        let after_phrase = extract_fts_id_scores(
            &ds.scan()
                .full_text_search(phrase_query.clone())
                .unwrap()
                .try_into_batch()
                .await
                .unwrap(),
        );
        assert_fts_id_scores_eq(&after_phrase, &healthy_phrase, "complete withdrawal Phrase");

        let filtered_phrase = extract_fts_id_scores(
            &ds.scan()
                .filter("id >= 1")
                .unwrap()
                .full_text_search(phrase_query.clone())
                .unwrap()
                .try_into_batch()
                .await
                .unwrap(),
        );
        assert_fts_id_scores_eq(
            &filtered_phrase,
            &healthy_phrase,
            "complete withdrawal filtered Phrase (whole-corpus stats)",
        );
    }

    // Case 2: Partial withdrawal (2 fragments; only fragment 1 is rewritten and withdrawn).
    {
        let dir = TempStrDir::default();
        let (mut ds, build_version) = build_srid_with_legacy_inverted_index(
            std::path::Path::new(dir.as_str()),
            &texts,
            2,
            &params,
        )
        .await;
        assert_eq!(
            ds.fragments().len(),
            2,
            "Case 2 precondition: must span 2 fragments"
        );

        let healthy_match = extract_fts_id_scores(
            &ds.scan()
                .full_text_search(match_query.clone())
                .unwrap()
                .try_into_batch()
                .await
                .unwrap(),
        );
        let healthy_phrase = extract_fts_id_scores(
            &ds.scan()
                .full_text_search(phrase_query.clone())
                .unwrap()
                .try_into_batch()
                .await
                .unwrap(),
        );

        apply_legacy_spark_empty_field_update(
            std::path::Path::new(dir.as_str()),
            &mut ds,
            "text_idx",
            build_version,
            "id = 2",
            "g",
            "42",
        )
        .await;
        let unindexed = ds.unindexed_fragments("text_idx").await.unwrap();
        assert_eq!(
            unindexed.len(),
            1,
            "Case 2 precondition: only the updated fragment must be withdrawn"
        );
        assert_eq!(ds.fragments().len(), 2);

        let after_match = extract_fts_id_scores(
            &ds.scan()
                .full_text_search(match_query.clone())
                .unwrap()
                .try_into_batch()
                .await
                .unwrap(),
        );
        assert_fts_id_scores_eq(&after_match, &healthy_match, "partial withdrawal Match");

        let filtered_match = extract_fts_id_scores(
            &ds.scan()
                .filter("id < 2")
                .unwrap()
                .full_text_search(match_query.clone())
                .unwrap()
                .try_into_batch()
                .await
                .unwrap(),
        );
        let expected_filtered: Vec<(i32, f32)> = healthy_match
            .iter()
            .copied()
            .filter(|(id, _)| *id < 2)
            .collect();
        assert_fts_id_scores_eq(
            &filtered_match,
            &expected_filtered,
            "partial withdrawal filtered Match (whole-corpus stats)",
        );

        // Targeting ONLY the withdrawn fragment via `with_fragments` must still
        // score against the whole corpus without double-counting index stats.
        let scoped_match = extract_fts_id_scores(
            &ds.scan()
                .with_fragments(unindexed)
                .full_text_search(match_query.clone())
                .unwrap()
                .try_into_batch()
                .await
                .unwrap(),
        );
        let expected_scoped: Vec<(i32, f32)> = healthy_match
            .iter()
            .copied()
            .filter(|(id, _)| *id == 2)
            .collect();
        assert_fts_id_scores_eq(
            &scoped_match,
            &expected_scoped,
            "partial withdrawal fragment-scoped Match (whole-corpus stats)",
        );

        let after_phrase = extract_fts_id_scores(
            &ds.scan()
                .full_text_search(phrase_query.clone())
                .unwrap()
                .try_into_batch()
                .await
                .unwrap(),
        );
        assert_fts_id_scores_eq(&after_phrase, &healthy_phrase, "partial withdrawal Phrase");

        let filtered_phrase = extract_fts_id_scores(
            &ds.scan()
                .filter("id >= 1")
                .unwrap()
                .full_text_search(phrase_query.clone())
                .unwrap()
                .try_into_batch()
                .await
                .unwrap(),
        );
        assert_fts_id_scores_eq(
            &filtered_phrase,
            &healthy_phrase,
            "partial withdrawal filtered Phrase (whole-corpus stats)",
        );
    }

    // Case 3: Custom tokenizer (`lower_case(false)`) must be retained on full-scan fallback.
    {
        let dir = TempStrDir::default();
        let case_sensitive_texts = [
            "Alpha alpha",
            "beta filler filler filler filler filler",
            "alpha",
        ];
        let custom_params = InvertedIndexParams::default()
            .lower_case(false)
            .with_position(true);
        let (mut ds, build_version) = build_srid_with_legacy_inverted_index(
            std::path::Path::new(dir.as_str()),
            &case_sensitive_texts,
            1000,
            &custom_params,
        )
        .await;
        let case_query = FullTextSearchQuery::new("Alpha".into()).limit(Some(3));
        let healthy_case = extract_fts_id_scores(
            &ds.scan()
                .full_text_search(case_query.clone())
                .unwrap()
                .try_into_batch()
                .await
                .unwrap(),
        );
        assert_eq!(
            healthy_case.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
            vec![0],
            "precondition: lower_case(false) matches only uppercase 'Alpha'"
        );

        apply_legacy_spark_empty_field_update(
            std::path::Path::new(dir.as_str()),
            &mut ds,
            "text_idx",
            build_version,
            "id < 3",
            "g",
            "42",
        )
        .await;

        let after_case = extract_fts_id_scores(
            &ds.scan()
                .full_text_search(case_query)
                .unwrap()
                .try_into_batch()
                .await
                .unwrap(),
        );
        assert_fts_id_scores_eq(
            &after_case,
            &healthy_case,
            "withdrawn legacy FTS must retain custom lower_case(false) tokenizer",
        );
    }
}

/// Build an SRID dataset with a 2D vector column `"vec"` and a genuine legacy
/// `_rowid`-domain Inverted v3 index on `"text"`.
async fn build_srid_with_vector_and_legacy_inverted_index(
    dir: &std::path::Path,
    texts: &[&str],
    vectors: &[f32],
    max_rows_per_file: usize,
    params: &InvertedIndexParams,
) -> (Dataset, u64) {
    let n = texts.len() as i32;
    let ids: Vec<i32> = (0..n).collect();
    let ks: Vec<i32> = (0..n).collect();
    let gs: Vec<i32> = (0..n).collect();
    let vec_arr =
        FixedSizeListArray::try_new_from_values(Float32Array::from(vectors.to_vec()), 2).unwrap();
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        ArrowField::new("k", DataType::Int32, true),
        ArrowField::new("g", DataType::Int32, false),
        ArrowField::new("text", DataType::Utf8, true),
        ArrowField::new(
            "vec",
            DataType::FixedSizeList(
                Arc::new(ArrowField::new("item", DataType::Float32, true)),
                2,
            ),
            false,
        ),
    ]));
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from(ids)) as ArrayRef,
            Arc::new(Int32Array::from(ks)),
            Arc::new(Int32Array::from(gs)),
            Arc::new(StringArray::from(texts.to_vec())),
            Arc::new(vec_arr),
        ],
    )
    .unwrap();

    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        dir.to_str().unwrap(),
        Some(srid_write_params(max_rows_per_file)),
    )
    .await
    .unwrap();

    let legacy_src_dir = TempStrDir::default();
    let mut legacy_src = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        legacy_src_dir.as_str(),
        Some(WriteParams {
            max_rows_per_file: texts.len().max(1),
            enable_stable_row_ids: false,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    legacy_src
        .create_index(
            &["text"],
            IndexType::Inverted,
            Some("text_idx".into()),
            params,
            false,
        )
        .await
        .unwrap();
    let mut saved_indices = legacy_src
        .table_view()
        .to_table()
        .load_index_metadata()
        .await
        .unwrap()
        .as_ref()
        .clone();
    assert!(!saved_indices[0].results_are_row_addrs());

    let idx_uuid = saved_indices[0].uuid.to_string();
    copy_dir_recursive(
        &std::path::Path::new(legacy_src_dir.as_str())
            .join("_indices")
            .join(&idx_uuid),
        &dir.join("_indices").join(&idx_uuid),
    );
    let build_version = dataset.manifest.version;
    let srid_frag_bitmap = dataset.fragment_bitmap().as_ref().clone();
    for idx in &mut saved_indices {
        if idx.name == "text_idx" {
            idx.dataset_version = build_version;
            idx.fragment_bitmap = Some(srid_frag_bitmap.clone());
        }
    }
    let published_text_idx = saved_indices
        .iter()
        .find(|idx| idx.name == "text_idx")
        .unwrap()
        .clone();
    let create_tx = Transaction::new(
        build_version,
        Operation::CreateIndex {
            new_indices: vec![published_text_idx],
            removed_indices: vec![],
        },
        None,
    );
    persist_fixture_with_transaction(&mut dataset, saved_indices, Some(to_format_tx(&create_tx)))
        .await;
    (dataset, build_version)
}

fn flat_l2_vector_query(k: usize) -> Query {
    Query {
        column: "vec".to_string(),
        key: Arc::new(Float32Array::from(vec![0.0f32, 0.0f32])),
        k,
        lower_bound: None,
        upper_bound: None,
        minimum_nprobes: 1,
        maximum_nprobes: None,
        search_effort: 0.5,
        ef: None,
        refine_factor: None,
        metric_type: Some(MetricType::L2),
        use_index: false,
        query_parallelism: DEFAULT_QUERY_PARALLELISM,
        dist_q_c: 0.0,
        approx_mode: Default::default(),
        segment_ef: Default::default(),
        rq_graph_scoring: Default::default(),
    }
}

/// Verifies that vector-prefiltered FTS `Match` reranking (`fts_rerank`) and
/// distributed BM25 export/import/target resolution handle both complete and
/// partial legacy FTS withdrawal without double-counting or leaking stale
/// indexed corpus statistics.
#[tokio::test]
async fn test_legacy_inverted_rerank_and_distributed_bm25_on_withdrawal() {
    let texts = [
        "alpha alpha",
        "beta filler filler filler filler filler",
        "alpha",
    ];
    // Distances from [0, 0]: id=0 -> 0.0, id=1 -> 1.0, id=2 -> 100.0.
    let vectors = [0.0f32, 0.0, 1.0, 0.0, 10.0, 0.0];
    let match_query = FullTextSearchQuery::new("alpha beta".into()).limit(Some(3));
    let exact_match_query = FullTextSearchQuery::new_query(FtsQuery::Match(
        MatchQuery::new("alpha beta".into())
            .with_column(Some("text".into()))
            .with_fuzziness(Some(0)),
    ))
    .limit(Some(3));
    let params = InvertedIndexParams::default().with_position(true);

    for (label, max_rows_per_file, predicate) in [
        ("complete withdrawal", 1000usize, "id < 3"),
        ("partial withdrawal", 2usize, "id = 2"),
    ] {
        let dir = TempStrDir::default();
        let (mut ds, build_version) = build_srid_with_vector_and_legacy_inverted_index(
            std::path::Path::new(dir.as_str()),
            &texts,
            &vectors,
            max_rows_per_file,
            &params,
        )
        .await;

        let healthy_match = extract_fts_id_scores(
            &ds.scan()
                .full_text_search(match_query.clone())
                .unwrap()
                .try_into_batch()
                .await
                .unwrap(),
        );
        assert_eq!(
            healthy_match.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
            vec![0, 1, 2],
            "{label}: healthy baseline must rank id=0 first"
        );

        let before_rerank_top2 = extract_fts_id_scores(
            &ds.scan()
                .full_text_search(match_query.clone())
                .unwrap()
                .prefilter(true)
                .filter_query(QueryFilter::Vector(flat_l2_vector_query(2)))
                .unwrap()
                .try_into_batch()
                .await
                .unwrap(),
        );

        // Before withdrawal, distributed BM25 export and checked import succeed.
        let mut healthy_stats_scan = ds.scan();
        healthy_stats_scan
            .full_text_search(exact_match_query.clone())
            .unwrap();
        let healthy_stats_bytes = healthy_stats_scan.fts_global_statistics().await.unwrap();
        CheckedIndexedBm25::try_from_bytes(
            Arc::new(ds.clone()),
            "text_idx",
            &exact_match_query,
            &healthy_stats_bytes,
            1024 * 1024,
        )
        .await
        .unwrap();

        apply_legacy_spark_empty_field_update(
            std::path::Path::new(dir.as_str()),
            &mut ds,
            "text_idx",
            build_version,
            predicate,
            "g",
            "42",
        )
        .await;

        // 1. Vector-prefiltered Match rerank with k=3 (all 3 rows selected):
        // must score the whole corpus once and preserve `[0, 1, 2]` + exact scores.
        let rerank_all = extract_fts_id_scores(
            &ds.scan()
                .full_text_search(match_query.clone())
                .unwrap()
                .prefilter(true)
                .filter_query(QueryFilter::Vector(flat_l2_vector_query(3)))
                .unwrap()
                .try_into_batch()
                .await
                .unwrap(),
        );
        assert_fts_id_scores_eq(&rerank_all, &healthy_match, &format!("{label} rerank k=3"));

        // 2. Vector-prefiltered Match rerank with k=2 (only id=0,1 selected):
        // must still collect whole-corpus stats before restricting to vector candidates.
        let rerank_top2 = extract_fts_id_scores(
            &ds.scan()
                .full_text_search(match_query.clone())
                .unwrap()
                .prefilter(true)
                .filter_query(QueryFilter::Vector(flat_l2_vector_query(2)))
                .unwrap()
                .try_into_batch()
                .await
                .unwrap(),
        );
        let expected_top2: Vec<(i32, f32)> = healthy_match
            .iter()
            .copied()
            .filter(|(id, _)| *id < 2)
            .collect();
        assert_fts_id_scores_eq(
            &rerank_top2,
            &expected_top2,
            &format!("{label} rerank k=2 whole-corpus stats"),
        );
        assert_eq!(
            before_rerank_top2, rerank_top2,
            "{label}: unrelated g-only update must preserve hybrid rerank k=2 order and scores"
        );

        // 3. Distributed BM25 export must fail closed on withdrawn legacy segments.
        let mut withdrawn_stats_scan = ds.scan();
        withdrawn_stats_scan
            .full_text_search(exact_match_query.clone())
            .unwrap();
        let export_err = withdrawn_stats_scan
            .fts_global_statistics()
            .await
            .unwrap_err();
        assert!(
            matches!(export_err, Error::NotSupported { .. }),
            "{label}: expected NotSupported on fts_global_statistics, got {export_err}"
        );

        // 4. Checked BM25 import must also fail closed even if a caller supplies
        // a payload matching the post-update dataset version and segment UUIDs.
        let mut retagged_proto =
            crate::pb::FtsGlobalStatisticsProto::decode(healthy_stats_bytes.as_slice()).unwrap();
        retagged_proto.dataset_version = ds.version_id();
        let retagged_bytes = retagged_proto.encode_to_vec();
        let import_err = CheckedIndexedBm25::try_from_bytes(
            Arc::new(ds.clone()),
            "text_idx",
            &exact_match_query,
            &retagged_bytes,
            1024 * 1024,
        )
        .await
        .unwrap_err();
        assert!(
            matches!(import_err, Error::NotSupported { .. }),
            "{label}: expected NotSupported on CheckedIndexedBm25::try_from_bytes, got {import_err}"
        );

        // 5. Direct retrieval target resolution: segment-only fails closed;
        // full-table forces full flat fallback with zero opened legacy segments.
        let seg_uuid = ds.load_indices_by_name("text_idx").await.unwrap()[0].uuid;
        let seg_only_err = resolve_fts_target(
            &Arc::new(ds.clone()),
            "text",
            DocumentGranularity::Row,
            Some("text_idx"),
            Some(&[seg_uuid]),
            None,
            &NoOpMetricsCollector,
        )
        .await
        .err()
        .expect("segment-only retrieval must fail");
        assert!(
            matches!(seg_only_err, Error::NotSupported { .. }),
            "{label}: expected NotSupported on segment-only resolve_fts_target, got {seg_only_err}"
        );

        let full_target = resolve_fts_target(
            &Arc::new(ds.clone()),
            "text",
            DocumentGranularity::Row,
            Some("text_idx"),
            None,
            None,
            &NoOpMetricsCollector,
        )
        .await
        .unwrap();
        assert!(
            full_target.force_full_flat && full_target.segments.is_empty(),
            "{label}: full-table resolve_fts_target must force full flat fallback with no legacy segments"
        );
        assert_eq!(full_target.uncovered_fragments.len(), ds.fragments().len());
    }

    // 6. Unbounded vector rerank (`q.limit == None`) with reversed physical and
    // relevance order + scanner `.limit(Some(1), None)` must still return the
    // highest-scoring document (not physical row 0).
    {
        let reversed_texts = [
            "beta filler filler filler filler filler",
            "alpha alpha",
            "alpha",
        ];
        let dir = TempStrDir::default();
        let (mut ds, build_version) = build_srid_with_vector_and_legacy_inverted_index(
            std::path::Path::new(dir.as_str()),
            &reversed_texts,
            &vectors,
            1000,
            &params,
        )
        .await;
        let healthy_top1 = extract_fts_id_scores(
            &ds.scan()
                .full_text_search(FullTextSearchQuery::new("alpha beta".into()).limit(Some(1)))
                .unwrap()
                .try_into_batch()
                .await
                .unwrap(),
        );
        assert_eq!(
            healthy_top1.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
            vec![1],
            "precondition: physical row 1 ('alpha alpha') must outscore physical row 0"
        );

        let before_update = extract_fts_id_scores(
            &ds.scan()
                .full_text_search(FullTextSearchQuery::new("alpha beta".into()))
                .unwrap()
                .prefilter(true)
                .filter_query(QueryFilter::Vector(flat_l2_vector_query(2)))
                .unwrap()
                .limit(Some(1), None)
                .unwrap()
                .try_into_batch()
                .await
                .unwrap(),
        );
        let before_limit_zero = ds
            .scan()
            .full_text_search(FullTextSearchQuery::new("alpha beta".into()).limit(Some(0)))
            .unwrap()
            .prefilter(true)
            .filter_query(QueryFilter::Vector(flat_l2_vector_query(2)))
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(
            before_limit_zero.num_rows(),
            0,
            "pre-update vector rerank with FTS limit(0) must return 0 rows"
        );

        apply_legacy_spark_empty_field_update(
            std::path::Path::new(dir.as_str()),
            &mut ds,
            "text_idx",
            build_version,
            "id < 3",
            "g",
            "42",
        )
        .await;

        let rerank_unbounded_top1 = extract_fts_id_scores(
            &ds.scan()
                .full_text_search(FullTextSearchQuery::new("alpha beta".into()))
                .unwrap()
                .prefilter(true)
                .filter_query(QueryFilter::Vector(flat_l2_vector_query(2)))
                .unwrap()
                .limit(Some(1), None)
                .unwrap()
                .try_into_batch()
                .await
                .unwrap(),
        );
        assert_fts_id_scores_eq(
            &rerank_unbounded_top1,
            &healthy_top1,
            "unbounded vector rerank with scanner limit(1) must sort by BM25 score DESC",
        );
        assert_eq!(
            before_update, rerank_unbounded_top1,
            "unrelated g-only update must not change hybrid vector+FTS top-1 id or BM25 score"
        );
        let after_limit_zero = ds
            .scan()
            .full_text_search(FullTextSearchQuery::new("alpha beta".into()).limit(Some(0)))
            .unwrap()
            .prefilter(true)
            .filter_query(QueryFilter::Vector(flat_l2_vector_query(2)))
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(
            after_limit_zero.num_rows(),
            0,
            "post-update vector rerank with FTS limit(0) must return 0 rows"
        );
    }

    // 7. Partially indexed table (indexed fragment + unindexed appended
    // fragment): both pre-update and post-withdrawal rerank must count every
    // corpus document once so an unrelated `g`-only update cannot flip top-1.
    {
        let partial_dir = TempStrDir::default();
        let indexed_texts = ["beta delta", "alpha alpha"];
        let indexed_vectors = [0.0f32, 0.0, 1.0, 0.0];
        let (mut ds, build_version) = build_srid_with_vector_and_legacy_inverted_index(
            std::path::Path::new(partial_dir.as_str()),
            &indexed_texts,
            &indexed_vectors,
            1000,
            &params,
        )
        .await;

        let extra_vec =
            FixedSizeListArray::try_new_from_values(Float32Array::from(vec![10.0f32, 0.0]), 2)
                .unwrap();
        let extra_schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int32, false),
            ArrowField::new("k", DataType::Int32, true),
            ArrowField::new("g", DataType::Int32, false),
            ArrowField::new("text", DataType::Utf8, true),
            ArrowField::new(
                "vec",
                DataType::FixedSizeList(
                    Arc::new(ArrowField::new("item", DataType::Float32, true)),
                    2,
                ),
                false,
            ),
        ]));
        let extra_batch = RecordBatch::try_new(
            extra_schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![2])) as ArrayRef,
                Arc::new(Int32Array::from(vec![2])),
                Arc::new(Int32Array::from(vec![2])),
                Arc::new(StringArray::from(vec!["alpha delta"])),
                Arc::new(extra_vec),
            ],
        )
        .unwrap();
        ds.append(
            RecordBatchIterator::new([Ok(extra_batch)], extra_schema),
            Some(srid_write_params(1000)),
        )
        .await
        .unwrap();
        // Build a vector index covering both fragments so `.fast_search()`
        // exercises `fts_rerank` rather than short-circuiting inside vector
        // search. `text_idx` still covers only fragment 0 (id=2 stays unindexed
        // in FTS).
        ds.create_index(
            &["vec"],
            IndexType::Vector,
            Some("vec_idx".into()),
            &VectorIndexParams::ivf_flat(1, MetricType::L2),
            false,
        )
        .await
        .unwrap();
        let mut indexed_vec_query = flat_l2_vector_query(3);
        indexed_vec_query.use_index = true;

        let before_partial_top1 = extract_fts_id_scores(
            &ds.scan()
                .full_text_search(FullTextSearchQuery::new("alpha beta".into()).limit(Some(1)))
                .unwrap()
                .prefilter(true)
                .filter_query(QueryFilter::Vector(flat_l2_vector_query(2)))
                .unwrap()
                .try_into_batch()
                .await
                .unwrap(),
        );
        let before_partial_all = extract_fts_id_scores(
            &ds.scan()
                .full_text_search(FullTextSearchQuery::new("alpha beta".into()))
                .unwrap()
                .prefilter(true)
                .filter_query(QueryFilter::Vector(flat_l2_vector_query(2)))
                .unwrap()
                .try_into_batch()
                .await
                .unwrap(),
        );
        assert_eq!(
            before_partial_all
                .iter()
                .map(|(id, _)| *id)
                .collect::<Vec<_>>(),
            vec![0, 1],
            "partially indexed corpus counts unindexed doc 2 once, so id=0 ('beta delta') must outrank id=1"
        );
        assert_eq!(
            before_partial_top1
                .iter()
                .map(|(id, _)| *id)
                .collect::<Vec<_>>(),
            vec![0],
            "pre-update partially indexed top-1 must select id=0"
        );

        let before_partial_fast_all3 = extract_fts_id_scores(
            &ds.scan()
                .fast_search()
                .full_text_search(FullTextSearchQuery::new("alpha beta".into()))
                .unwrap()
                .prefilter(true)
                .filter_query(QueryFilter::Vector(indexed_vec_query.clone()))
                .unwrap()
                .try_into_batch()
                .await
                .unwrap(),
        );
        assert_eq!(
            before_partial_fast_all3
                .iter()
                .map(|(id, _)| *id)
                .collect::<Vec<_>>(),
            vec![0, 1, 2],
            "fast_search must retain flat vector-rerank semantics and include unindexed candidate id=2"
        );

        apply_legacy_spark_empty_field_update(
            std::path::Path::new(partial_dir.as_str()),
            &mut ds,
            "text_idx",
            build_version,
            "id = 0",
            "g",
            "42",
        )
        .await;

        let after_partial_top1 = extract_fts_id_scores(
            &ds.scan()
                .full_text_search(FullTextSearchQuery::new("alpha beta".into()).limit(Some(1)))
                .unwrap()
                .prefilter(true)
                .filter_query(QueryFilter::Vector(flat_l2_vector_query(2)))
                .unwrap()
                .try_into_batch()
                .await
                .unwrap(),
        );
        let after_partial_all = extract_fts_id_scores(
            &ds.scan()
                .full_text_search(FullTextSearchQuery::new("alpha beta".into()))
                .unwrap()
                .prefilter(true)
                .filter_query(QueryFilter::Vector(flat_l2_vector_query(2)))
                .unwrap()
                .try_into_batch()
                .await
                .unwrap(),
        );
        let after_partial_fast_indexed_vecs = extract_fts_id_scores(
            &ds.scan()
                .fast_search()
                .full_text_search(FullTextSearchQuery::new("alpha beta".into()))
                .unwrap()
                .prefilter(true)
                .filter_query(QueryFilter::Vector(indexed_vec_query))
                .unwrap()
                .try_into_batch()
                .await
                .unwrap(),
        );
        assert_eq!(
            before_partial_all, after_partial_all,
            "unrelated g-only update on partially indexed table must preserve exact rerank order and BM25 scores"
        );
        assert_eq!(
            before_partial_top1, after_partial_top1,
            "unrelated g-only update on partially indexed table must preserve top-1 id and BM25 score"
        );
        assert_eq!(
            after_partial_fast_indexed_vecs,
            before_partial_fast_all3[1..],
            "fast_search vector rerank after FTS withdrawal must retain flat execution over indexed vector candidates [1, 2] with exact 3-doc corpus BM25 scores"
        );
    }

    // 8. Equal-score BM25 ties must preserve vector-distance ordering (`[1, 0]`)
    // consistently across both healthy and fallback paths, including bounded
    // FTS `limit(Some(1))` and scanner `.limit(Some(1), None)`.
    {
        let tie_dir = TempStrDir::default();
        let tie_texts = ["alpha", "alpha", "filler"];
        // Distances from [0, 0]: id=1 -> 0.0 (closer), id=0 -> 1.0, id=2 -> 100.0.
        let tie_vectors = [1.0f32, 0.0, 0.0, 0.0, 10.0, 0.0];
        let (mut ds, build_version) = build_srid_with_vector_and_legacy_inverted_index(
            std::path::Path::new(tie_dir.as_str()),
            &tie_texts,
            &tie_vectors,
            1000,
            &params,
        )
        .await;

        let before_tie_fts_top1 = extract_fts_id_scores(
            &ds.scan()
                .full_text_search(FullTextSearchQuery::new("alpha".into()).limit(Some(1)))
                .unwrap()
                .prefilter(true)
                .filter_query(QueryFilter::Vector(flat_l2_vector_query(2)))
                .unwrap()
                .try_into_batch()
                .await
                .unwrap(),
        );
        let before_tie_scan_top1 = extract_fts_id_scores(
            &ds.scan()
                .full_text_search(FullTextSearchQuery::new("alpha".into()))
                .unwrap()
                .prefilter(true)
                .filter_query(QueryFilter::Vector(flat_l2_vector_query(2)))
                .unwrap()
                .limit(Some(1), None)
                .unwrap()
                .try_into_batch()
                .await
                .unwrap(),
        );
        let before_tie_all = extract_fts_id_scores(
            &ds.scan()
                .full_text_search(FullTextSearchQuery::new("alpha".into()))
                .unwrap()
                .prefilter(true)
                .filter_query(QueryFilter::Vector(flat_l2_vector_query(2)))
                .unwrap()
                .try_into_batch()
                .await
                .unwrap(),
        );
        assert_eq!(
            before_tie_all.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
            vec![1, 0],
            "pre-update equal-score tie must preserve vector order [1, 0]"
        );
        assert_eq!(
            before_tie_fts_top1
                .iter()
                .map(|(id, _)| *id)
                .collect::<Vec<_>>(),
            vec![1],
            "pre-update bounded FTS limit(1) on equal-score tie must select vector-closer id=1"
        );
        assert_eq!(before_tie_fts_top1, before_tie_scan_top1);

        apply_legacy_spark_empty_field_update(
            std::path::Path::new(tie_dir.as_str()),
            &mut ds,
            "text_idx",
            build_version,
            "id = 2",
            "g",
            "42",
        )
        .await;

        let after_tie_fts_top1 = extract_fts_id_scores(
            &ds.scan()
                .full_text_search(FullTextSearchQuery::new("alpha".into()).limit(Some(1)))
                .unwrap()
                .prefilter(true)
                .filter_query(QueryFilter::Vector(flat_l2_vector_query(2)))
                .unwrap()
                .try_into_batch()
                .await
                .unwrap(),
        );
        let after_tie_scan_top1 = extract_fts_id_scores(
            &ds.scan()
                .full_text_search(FullTextSearchQuery::new("alpha".into()))
                .unwrap()
                .prefilter(true)
                .filter_query(QueryFilter::Vector(flat_l2_vector_query(2)))
                .unwrap()
                .limit(Some(1), None)
                .unwrap()
                .try_into_batch()
                .await
                .unwrap(),
        );
        let after_tie_all = extract_fts_id_scores(
            &ds.scan()
                .full_text_search(FullTextSearchQuery::new("alpha".into()))
                .unwrap()
                .prefilter(true)
                .filter_query(QueryFilter::Vector(flat_l2_vector_query(2)))
                .unwrap()
                .try_into_batch()
                .await
                .unwrap(),
        );
        assert_eq!(
            before_tie_all, after_tie_all,
            "post-update equal-score tie must preserve vector order [1, 0] and exact scores"
        );
        assert_eq!(
            before_tie_fts_top1, after_tie_fts_top1,
            "post-update bounded FTS limit(1) on equal-score tie must keep id=1"
        );
        assert_eq!(
            before_tie_scan_top1, after_tie_scan_top1,
            "post-update scanner limit(1) on equal-score tie must keep id=1"
        );
    }

    // 9. Live `RowLevel` DataOverlay on an indexed text column must not
    // double-count the overlaid document into BM25 statistics during vector
    // reranking.
    {
        let overlay_dir = TempStrDir::default();
        let overlay_texts = ["beta delta", "alpha alpha", "alpha delta"];
        let overlay_vectors = [0.0f32, 0.0, 1.0, 0.0, 10.0, 0.0];
        let (ds, _build_version) = build_srid_with_vector_and_legacy_inverted_index(
            std::path::Path::new(overlay_dir.as_str()),
            &overlay_texts,
            &overlay_vectors,
            1000,
            &params,
        )
        .await;

        let before_overlay = extract_fts_id_scores(
            &ds.scan()
                .full_text_search(FullTextSearchQuery::new("alpha beta".into()).limit(Some(1)))
                .unwrap()
                .prefilter(true)
                .filter_query(QueryFilter::Vector(flat_l2_vector_query(2)))
                .unwrap()
                .try_into_batch()
                .await
                .unwrap(),
        );
        assert_eq!(
            before_overlay.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
            vec![0],
            "precondition: id=0 ('beta delta') must outrank id=1"
        );

        let text_field_id = ds.schema().field("text").unwrap().id;
        let overlaid = commit_overlay(
            ds,
            "live_ov_rerank_text",
            0,
            &[text_field_id],
            OverlayCoverage::dense(RoaringBitmap::from_iter([0u32])),
            vec![Arc::new(StringArray::from(vec!["beta delta"])) as ArrayRef],
        )
        .await;

        let after_overlay = extract_fts_id_scores(
            &overlaid
                .scan()
                .full_text_search(FullTextSearchQuery::new("alpha beta".into()).limit(Some(1)))
                .unwrap()
                .prefilter(true)
                .filter_query(QueryFilter::Vector(flat_l2_vector_query(2)))
                .unwrap()
                .try_into_batch()
                .await
                .unwrap(),
        );
        assert_eq!(
            before_overlay, after_overlay,
            "same-value RowLevel text overlay must not double-count id=0 or flip rerank top-1"
        );
    }
}

/// Verifies that a live `DataOverlay` on an indexed column of a healthy legacy
/// row-ID-domain BTree or Inverted segment is NOT falsely withdrawn as legacy
/// Spark corruption, whereas a `DataOverlay` applied *after* an unsafe indexed
/// `UPDATE` still fails closed because Step 5 stops at the earlier unsafe commit.
#[tokio::test]
async fn test_legacy_v0_live_data_overlay_vs_prior_corruption() {
    let dir = TempStrDir::default();
    let n = 10i32;
    let ids: Vec<i32> = (0..n).collect();
    let ks: Vec<i32> = (0..n).collect();
    let gs: Vec<i32> = vec![1; n as usize];
    let texts: Vec<&str> = vec!["alpha beta"; n as usize];
    let batch = make_kv_batch(&ids, &ks, &gs, &texts);

    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        dir.as_str(),
        Some(srid_write_params(1000)),
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &["k"],
            IndexType::BTree,
            Some("k_idx".into()),
            &ScalarIndexParams::for_builtin(BuiltinIndexType::BTree),
            false,
        )
        .await
        .unwrap();
    downgrade_index_to_legacy_version(&mut dataset, "k_idx", BTREE_ROW_ID_DOMAIN_VERSION as i32)
        .await;

    // 1. Healthy legacy v0 + live DataOverlay on `k`: NOT legacy-corrupted,
    //    natively masked by IndexVisibility, 100% exact results.
    let k_field_id = dataset.schema().field("k").unwrap().id;
    let overlaid = commit_overlay(
        dataset,
        "live_ov_k",
        0,
        &[k_field_id],
        OverlayCoverage::dense(RoaringBitmap::from_iter([0u32])),
        vec![Arc::new(Int32Array::from(vec![555])) as ArrayRef],
    )
    .await;
    assert!(
        overlaid
            .legacy_row_id_scalar_staleness("k_idx")
            .await
            .unwrap()
            .is_empty(),
        "healthy legacy v0 index with live DataOverlay must have empty legacy staleness"
    );
    assert_filter_parity(&overlaid, &["k = 555", "k = 0", "k != 555", "k != 0"]).await;

    // 2. Prior Spark corruption on `k` FOLLOWED BY a live DataOverlay on `g`:
    //    Step 5 stops at the earlier unsafe commit so corrupted rows are STILL caught.
    let dir2 = TempStrDir::default();
    let mut ds2 = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        dir2.as_str(),
        Some(srid_write_params(1000)),
    )
    .await
    .unwrap();
    ds2.create_index(
        &["k"],
        IndexType::BTree,
        Some("k_idx".into()),
        &ScalarIndexParams::for_builtin(BuiltinIndexType::BTree),
        false,
    )
    .await
    .unwrap();
    let (_uuid2, build_version2) =
        downgrade_index_to_legacy_version(&mut ds2, "k_idx", BTREE_ROW_ID_DOMAIN_VERSION as i32)
            .await;
    let mut corrupted = UpdateBuilder::new(Arc::new(ds2))
        .update_where("id = 0")
        .unwrap()
        .set("k", "888")
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap()
        .new_dataset
        .as_ref()
        .clone();
    let moved_frag = corrupted.fragments().last().unwrap().id as u32;
    falsely_claim_fragments(&mut corrupted, "k_idx", &[moved_frag], build_version2).await;
    let g_field_id = corrupted.schema().field("g").unwrap().id;
    let corrupted_then_overlaid = commit_overlay(
        corrupted,
        "ov_after_corrupt",
        moved_frag as u64,
        &[g_field_id],
        OverlayCoverage::dense(RoaringBitmap::from_iter([0u32])),
        vec![Arc::new(Int32Array::from(vec![99])) as ArrayRef],
    )
    .await;
    assert!(
        !corrupted_then_overlaid
            .legacy_row_id_scalar_staleness("k_idx")
            .await
            .unwrap()
            .is_empty(),
        "DataOverlay after an unsafe indexed Update must NOT mask the earlier corruption"
    );
    assert_filter_parity(
        &corrupted_then_overlaid,
        &["k = 888", "k = 0", "k != 888", "k != 0"],
    )
    .await;
}

/// Verifies the Step 5 history-budget boundary for ENT-5367 / ENT-5368:
/// 1. A healthy unrelated-column `UPDATE` beyond the 64-version lookup budget
///    fails closed on reads (exact query parity) WITHOUT setting
///    `confirmed_damaged` or triggering an automatic 0-new-row
///    `optimize_indices()` rebuild (preventing an unnecessary
///    `FLAG_ROW_ADDR_INDICES` writer fence against older Spark writers).
/// 2. In contrast, a real unsafe indexed-column `UPDATE` beyond the 64-version
///    lookup budget IS caught by direct probe (`confirmed_damaged == true`) and
///    repaired by `optimize_indices()` with 0 new rows.
#[tokio::test]
async fn test_history_budget_boundary_separates_query_fallback_from_auto_repair() {
    let n = 20i32;
    let ids: Vec<i32> = (0..n).collect();
    let ks: Vec<i32> = (0..n).collect();
    let gs: Vec<i32> = vec![1; n as usize];
    let texts: Vec<&str> = vec!["row"; n as usize];
    let batch = make_kv_batch(&ids, &ks, &gs, &texts);

    // 1. Healthy unrelated-column UPDATE after 70 harmless `update_config` commits:
    let dir1 = TempStrDir::default();
    let mut ds1 = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        dir1.as_str(),
        Some(srid_write_params(1000)),
    )
    .await
    .unwrap();
    ds1.create_index(
        &["k"],
        IndexType::BTree,
        Some("k_idx".into()),
        &ScalarIndexParams::for_builtin(BuiltinIndexType::BTree),
        false,
    )
    .await
    .unwrap();
    downgrade_index_to_legacy_version(&mut ds1, "k_idx", BTREE_ROW_ID_DOMAIN_VERSION as i32).await;

    for step in 0..70 {
        let value = step.to_string();
        ds1.update_config([("test_budget_step", value.as_str())])
            .await
            .unwrap();
    }

    let mut after_unrelated = UpdateBuilder::new(Arc::new(ds1))
        .update_where("id = 0")
        .unwrap()
        .set("g", "42")
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap()
        .new_dataset
        .as_ref()
        .clone();

    // Reads stay 100% exact via conservative fallback, while `confirmed_damaged`
    // stays false so `optimize_indices()` is a strict no-op (no writer fence).
    assert_filter_parity(&after_unrelated, &["k = 0", "k != 0", "k = 5", "g = 42"]).await;
    let staleness = after_unrelated
        .legacy_row_id_scalar_staleness("k_idx")
        .await
        .unwrap();
    assert!(
        staleness.values().all(|s| !s.confirmed_damaged),
        "unverified healthy unrelated update beyond budget must NOT set confirmed_damaged"
    );
    let plan = plan_optimize_indices(&after_unrelated, &OptimizeOptions::default())
        .await
        .unwrap();
    assert!(
        plan.tasks.is_empty(),
        "unverified healthy unrelated update beyond budget must NOT schedule automatic rebuild"
    );
    let version_before = after_unrelated.manifest.version;
    let uuid_before = after_unrelated.load_indices_by_name("k_idx").await.unwrap()[0].uuid;
    after_unrelated
        .optimize_indices(&OptimizeOptions::default())
        .await
        .unwrap();
    assert_eq!(after_unrelated.manifest.version, version_before);
    let after_opt_idx = after_unrelated.load_indices_by_name("k_idx").await.unwrap();
    assert_eq!(after_opt_idx[0].uuid, uuid_before);
    assert!(!after_opt_idx[0].results_are_row_addrs());

    // 2. Real unsafe indexed-column UPDATE after 70 `update_config` commits:
    let dir2 = TempStrDir::default();
    let mut ds2 = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        dir2.as_str(),
        Some(srid_write_params(1000)),
    )
    .await
    .unwrap();
    ds2.create_index(
        &["k"],
        IndexType::BTree,
        Some("k_idx".into()),
        &ScalarIndexParams::for_builtin(BuiltinIndexType::BTree),
        false,
    )
    .await
    .unwrap();
    let (_uuid2, build_version2) =
        downgrade_index_to_legacy_version(&mut ds2, "k_idx", BTREE_ROW_ID_DOMAIN_VERSION as i32)
            .await;

    for step in 0..70 {
        let value = step.to_string();
        ds2.update_config([("test_budget_step", value.as_str())])
            .await
            .unwrap();
    }

    let mut after_unsafe = UpdateBuilder::new(Arc::new(ds2))
        .update_where("id = 0")
        .unwrap()
        .set("k", "777")
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap()
        .new_dataset
        .as_ref()
        .clone();
    let moved_frag = after_unsafe.fragments().last().unwrap().id as u32;
    falsely_claim_fragments(&mut after_unsafe, "k_idx", &[moved_frag], build_version2).await;

    assert_filter_parity(&after_unsafe, &["k = 777", "k = 0", "k != 777", "k != 0"]).await;
    let unsafe_staleness = after_unsafe
        .legacy_row_id_scalar_staleness("k_idx")
        .await
        .unwrap();
    assert!(
        unsafe_staleness.values().any(|s| s.confirmed_damaged),
        "real unsafe indexed update beyond budget must be caught by direct probe and set confirmed_damaged"
    );
    after_unsafe
        .optimize_indices(&OptimizeOptions::default())
        .await
        .unwrap();
    assert!(
        after_unsafe.load_indices_by_name("k_idx").await.unwrap()[0].results_are_row_addrs(),
        "confirmed damaged index beyond budget must still repair on optimize_indices()"
    );
    assert_filter_parity(&after_unsafe, &["k = 777", "k = 0", "k != 777", "k != 0"]).await;
}

/// Regression tests for ENT-5368 writer-fence safety on healthy legacy v0 indexes:
/// 1. Healthy Core 12 `min()` merge (with real on-disk merged BTree files) whose
///    publication commit falls outside the 64-version backward publication scan:
///    reads stay exact, `plan_optimize_indices` is empty, and `optimize_indices()`
///    leaves legacy domain and writer feature flags untouched.
/// 2. Metadata-only unrelated column drop (`Operation::Project`) followed by an
///    unrelated-column `UPDATE`: `Project` preserves indexed columns without
///    stopping the safety proof, reads stay exact, and `optimize_indices()` is a
///    no-op with unchanged legacy domain and writer feature flags.
/// 3. Stopped safety proof from genuinely missing transaction history
///    (`read_transaction_by_version == None`) followed by an unrelated-column
///    `UPDATE`: reads fail closed with exact parity while `confirmed_damaged`
///    stays false and `optimize_indices()` triggers no rebuild or writer fence.
/// 4. Reverted indexed-column `UPDATE` via `Operation::Restore`, followed by an
///    unrelated-column `UPDATE`: reads fail closed with exact parity while
///    `confirmed_damaged` stays false and `optimize_indices()` triggers no
///    rebuild or writer fence.
/// 5. Indexed-column `UPDATE` on one row (`id = 0`) followed by `DELETE` of
///    that row (both whole-fragment deletion and deletion-vector tombstone on a
///    multi-row fragment) and an unrelated-column `UPDATE` on a different row
///    (`id = 1`): reads fail closed with exact parity while `confirmed_damaged`
///    stays false and `optimize_indices()` triggers no rebuild or writer fence.
#[tokio::test]
async fn test_healthy_min_merge_beyond_pub_scan_and_project_drop_no_writer_fence() {
    let n = 20i32;
    let ids: Vec<i32> = (0..n).collect();
    let ks: Vec<i32> = (0..n).collect();
    let gs: Vec<i32> = vec![1; n as usize];
    let texts: Vec<&str> = vec!["row"; n as usize];
    let batch = make_kv_batch(&ids, &ks, &gs, &texts);

    // 1. Healthy Core 12 `min()` merge + 70 config commits pushing `V_pub` past
    //    `MAX_PUBLICATION_SCAN = 64` (with genuine merged row-ID-domain BTree
    //    physical files covering all 22 rows `rowid 0..22`):
    {
        let dir = TempStrDir::default();
        let mut ds = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            dir.as_str(),
            Some(srid_write_params(1000)),
        )
        .await
        .unwrap();
        ds.create_index(
            &["k"],
            IndexType::BTree,
            Some("k_idx".into()),
            &ScalarIndexParams::for_builtin(BuiltinIndexType::BTree),
            false,
        )
        .await
        .unwrap();
        let (_uuid, build_version) =
            downgrade_index_to_legacy_version(&mut ds, "k_idx", BTREE_ROW_ID_DOMAIN_VERSION as i32)
                .await;

        let extra = make_kv_batch(&[40, 41], &[40, 41], &[40, 41], &["e", "e"]);
        ds.append(
            RecordBatchIterator::new([Ok(extra.clone())], extra.schema()),
            Some(srid_write_params(1000)),
        )
        .await
        .unwrap();

        // Build a real row-ID-domain BTree segment on all 22 rows (single
        // non-SRID fragment has row addresses `0..22`, matching exact SRID
        // `_rowid` values `0..20` on fragment 0 and `20..22` on fragment 1)
        // and copy its physical index directory under the merged UUID.
        let helper_dir = TempStrDir::default();
        let mut all_ids = ids.clone();
        all_ids.extend_from_slice(&[40, 41]);
        let mut all_ks = ks.clone();
        all_ks.extend_from_slice(&[40, 41]);
        let mut all_gs = gs.clone();
        all_gs.extend_from_slice(&[40, 41]);
        let mut all_texts = texts.clone();
        all_texts.extend_from_slice(&["e", "e"]);
        let merged_batch = make_kv_batch(&all_ids, &all_ks, &all_gs, &all_texts);
        let mut helper_ds = Dataset::write(
            RecordBatchIterator::new([Ok(merged_batch.clone())], merged_batch.schema()),
            helper_dir.as_str(),
            Some(WriteParams {
                max_rows_per_file: 1000,
                enable_stable_row_ids: false,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        helper_ds
            .create_index(
                &["k"],
                IndexType::BTree,
                Some("k_idx".into()),
                &ScalarIndexParams::for_builtin(BuiltinIndexType::BTree),
                false,
            )
            .await
            .unwrap();
        let helper_idx = helper_ds
            .table_view()
            .to_table()
            .load_index_metadata()
            .await
            .unwrap()
            .as_ref()
            .iter()
            .find(|i| i.name == "k_idx")
            .unwrap()
            .clone();
        let merged_uuid = helper_idx.uuid;
        copy_dir_recursive(
            &std::path::Path::new(helper_dir.as_str())
                .join("_indices")
                .join(merged_uuid.to_string()),
            &std::path::Path::new(dir.as_str())
                .join("_indices")
                .join(merged_uuid.to_string()),
        );

        let read_ver = ds.manifest.version;
        let mut stored = ds
            .table_view()
            .to_table()
            .load_index_metadata()
            .await
            .unwrap()
            .as_ref()
            .clone();
        let old_seg = stored.iter().find(|i| i.name == "k_idx").unwrap().clone();
        let mut merged_seg = helper_idx;
        merged_seg.index_version = BTREE_ROW_ID_DOMAIN_VERSION as i32;
        merged_seg.dataset_version = build_version;
        let all_frags: RoaringBitmap = ds.fragments().iter().map(|f| f.id as u32).collect();
        merged_seg.fragment_bitmap = Some(all_frags);
        for s in &mut stored {
            if s.name == "k_idx" {
                *s = merged_seg.clone();
            }
        }
        let merge_tx = Transaction::new(
            read_ver,
            Operation::CreateIndex {
                new_indices: vec![merged_seg],
                removed_indices: vec![old_seg],
            },
            None,
        );
        persist_fixture_with_transaction(&mut ds, stored, Some(to_format_tx(&merge_tx))).await;

        // Verify the real physical merged BTree works cleanly before pushing V_pub past budget.
        assert!(
            ds.legacy_row_id_scalar_staleness("k_idx")
                .await
                .unwrap()
                .is_empty()
        );
        assert_filter_parity(&ds, &["k = 40", "k = 0", "k != 40", "k != 0"]).await;

        // Push `V_pub` past the 64-version backward publication scan.
        for step in 0..70 {
            let value = step.to_string();
            ds.update_config([("pub_scan_step", value.as_str())])
                .await
                .unwrap();
        }

        assert_filter_parity(&ds, &["k = 40", "k = 0", "k != 40", "k != 0"]).await;
        let staleness = ds.legacy_row_id_scalar_staleness("k_idx").await.unwrap();
        assert!(
            !staleness.is_empty(),
            "unresolved publication watermark must still fail closed on reads"
        );
        assert!(
            staleness.values().all(|s| !s.confirmed_damaged),
            "unresolved Core 12 min() merge publication watermark must NOT set confirmed_damaged"
        );
        let plan = plan_optimize_indices(&ds, &OptimizeOptions::default())
            .await
            .unwrap();
        assert!(
            plan.tasks.is_empty(),
            "unresolved Core 12 min() merge must NOT schedule automatic rebuild"
        );
        let version_before = ds.manifest.version;
        let flags_before = ds.manifest.writer_feature_flags;
        let uuid_before = ds.load_indices_by_name("k_idx").await.unwrap()[0].uuid;
        ds.optimize_indices(&OptimizeOptions::default())
            .await
            .unwrap();
        assert_eq!(ds.manifest.version, version_before);
        assert_eq!(ds.manifest.writer_feature_flags, flags_before);
        let after_idx = ds.load_indices_by_name("k_idx").await.unwrap();
        assert_eq!(after_idx[0].uuid, uuid_before);
        assert!(!after_idx[0].results_are_row_addrs());
    }

    // 2. Metadata-only unrelated column drop (`Operation::Project`) followed by
    //    unrelated-column `UPDATE`:
    {
        let dir = TempStrDir::default();
        let mut ds = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            dir.as_str(),
            Some(srid_write_params(1000)),
        )
        .await
        .unwrap();
        ds.create_index(
            &["k"],
            IndexType::BTree,
            Some("k_idx".into()),
            &ScalarIndexParams::for_builtin(BuiltinIndexType::BTree),
            false,
        )
        .await
        .unwrap();
        downgrade_index_to_legacy_version(&mut ds, "k_idx", BTREE_ROW_ID_DOMAIN_VERSION as i32)
            .await;

        ds.drop_columns(&["text"]).await.unwrap();
        let mut updated = UpdateBuilder::new(Arc::new(ds))
            .update_where("id = 0")
            .unwrap()
            .set("g", "42")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap()
            .new_dataset
            .as_ref()
            .clone();

        assert_filter_parity(&updated, &["k = 0", "k != 0", "k = 5", "g = 42"]).await;
        assert!(
            updated
                .legacy_row_id_scalar_staleness("k_idx")
                .await
                .unwrap()
                .is_empty(),
            "unrelated Project drop + unrelated Update must keep healthy v0 k_idx clean"
        );
        let plan = plan_optimize_indices(&updated, &OptimizeOptions::default())
            .await
            .unwrap();
        assert!(plan.tasks.is_empty());
        let version_before = updated.manifest.version;
        let flags_before = updated.manifest.writer_feature_flags;
        let uuid_before = updated.load_indices_by_name("k_idx").await.unwrap()[0].uuid;
        updated
            .optimize_indices(&OptimizeOptions::default())
            .await
            .unwrap();
        assert_eq!(updated.manifest.version, version_before);
        assert_eq!(updated.manifest.writer_feature_flags, flags_before);
        let after_idx = updated.load_indices_by_name("k_idx").await.unwrap();
        assert_eq!(after_idx[0].uuid, uuid_before);
        assert!(!after_idx[0].results_are_row_addrs());
    }

    // 3. Stopped safety proof (`Step5VersionClass::Unverified` via genuinely
    //    missing transaction history — neither external `.txn` nor inline
    //    `transaction_section`) followed by two unrelated-column `UPDATE`s of
    //    the same row. The second update's pre-image already carries the first
    //    update's version, so it cannot be proven safe on its own:
    {
        let dir = TempStrDir::default();
        let mut ds = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            dir.as_str(),
            Some(srid_write_params(1000)),
        )
        .await
        .unwrap();
        ds.create_index(
            &["k"],
            IndexType::BTree,
            Some("k_idx".into()),
            &ScalarIndexParams::for_builtin(BuiltinIndexType::BTree),
            false,
        )
        .await
        .unwrap();
        downgrade_index_to_legacy_version(&mut ds, "k_idx", BTREE_ROW_ID_DOMAIN_VERSION as i32)
            .await;

        let stored = ds
            .table_view()
            .to_table()
            .load_index_metadata()
            .await
            .unwrap()
            .as_ref()
            .clone();
        // `persist_fixture` clears both `transaction_file` and `transaction_section`.
        persist_fixture(&mut ds, stored).await;
        let missing_tx_ver = ds.manifest.version;
        assert!(
            ds.read_transaction_by_version(missing_tx_ver)
                .await
                .unwrap()
                .is_none(),
            "precondition: version {missing_tx_ver} must have genuinely missing transaction history"
        );

        let ds = UpdateBuilder::new(Arc::new(ds))
            .update_where("id = 0")
            .unwrap()
            .set("g", "76")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap()
            .new_dataset
            .as_ref()
            .clone();
        let mut updated = UpdateBuilder::new(Arc::new(ds))
            .update_where("id = 0")
            .unwrap()
            .set("g", "77")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap()
            .new_dataset
            .as_ref()
            .clone();

        assert_filter_parity(&updated, &["k = 0", "k != 0", "k = 5", "g = 77"]).await;
        let staleness = updated
            .legacy_row_id_scalar_staleness("k_idx")
            .await
            .unwrap();
        assert!(
            !staleness.is_empty(),
            "stopped safety proof must still fail closed on reads"
        );
        assert!(
            staleness.values().all(|s| !s.confirmed_damaged),
            "stopped safety proof from Unverified history must NOT set confirmed_damaged"
        );
        let plan = plan_optimize_indices(&updated, &OptimizeOptions::default())
            .await
            .unwrap();
        assert!(plan.tasks.is_empty());
        let version_before = updated.manifest.version;
        let flags_before = updated.manifest.writer_feature_flags;
        let uuid_before = updated.load_indices_by_name("k_idx").await.unwrap()[0].uuid;
        updated
            .optimize_indices(&OptimizeOptions::default())
            .await
            .unwrap();
        assert_eq!(updated.manifest.version, version_before);
        assert_eq!(updated.manifest.writer_feature_flags, flags_before);
        let after_idx = updated.load_indices_by_name("k_idx").await.unwrap();
        assert_eq!(after_idx[0].uuid, uuid_before);
        assert!(!after_idx[0].results_are_row_addrs());
    }

    // 4. Reverted indexed-column `UPDATE` (`Operation::Restore` back to the
    //    healthy pre-update snapshot) followed by an unrelated-column `UPDATE`:
    {
        let dir = TempStrDir::default();
        let mut ds = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            dir.as_str(),
            Some(srid_write_params(1000)),
        )
        .await
        .unwrap();
        ds.create_index(
            &["k"],
            IndexType::BTree,
            Some("k_idx".into()),
            &ScalarIndexParams::for_builtin(BuiltinIndexType::BTree),
            false,
        )
        .await
        .unwrap();
        downgrade_index_to_legacy_version(&mut ds, "k_idx", BTREE_ROW_ID_DOMAIN_VERSION as i32)
            .await;
        let healthy_ver = ds.manifest.version;

        // Perform a damaging indexed-column update on `k`, then revert via Restore.
        let after_k_update = UpdateBuilder::new(Arc::new(ds))
            .update_where("id = 0")
            .unwrap()
            .set("k", "999")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap()
            .new_dataset
            .as_ref()
            .clone();
        let mut restored = after_k_update.checkout_version(healthy_ver).await.unwrap();
        restored.restore().await.unwrap();

        // Now perform a healthy unrelated-column update on `g`.
        let mut after_unrelated = UpdateBuilder::new(Arc::new(restored))
            .update_where("id = 0")
            .unwrap()
            .set("g", "55")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap()
            .new_dataset
            .as_ref()
            .clone();

        assert_filter_parity(&after_unrelated, &["k = 0", "k = 999", "k != 0", "g = 55"]).await;
        let staleness = after_unrelated
            .legacy_row_id_scalar_staleness("k_idx")
            .await
            .unwrap();
        assert!(
            staleness.values().all(|s| !s.confirmed_damaged),
            "reverted indexed-column Update followed by Restore + unrelated Update must NOT set confirmed_damaged"
        );
        let plan = plan_optimize_indices(&after_unrelated, &OptimizeOptions::default())
            .await
            .unwrap();
        assert!(
            plan.tasks.is_empty(),
            "reverted update + Restore must NOT schedule automatic rebuild / writer fence"
        );
        let version_before = after_unrelated.manifest.version;
        let flags_before = after_unrelated.manifest.writer_feature_flags;
        let uuid_before = after_unrelated.load_indices_by_name("k_idx").await.unwrap()[0].uuid;
        after_unrelated
            .optimize_indices(&OptimizeOptions::default())
            .await
            .unwrap();
        assert_eq!(after_unrelated.manifest.version, version_before);
        assert_eq!(after_unrelated.manifest.writer_feature_flags, flags_before);
        let after_idx = after_unrelated.load_indices_by_name("k_idx").await.unwrap();
        assert_eq!(after_idx[0].uuid, uuid_before);
        assert!(!after_idx[0].results_are_row_addrs());
    }

    // 5. Indexed-column `UPDATE` on `id = 0`, followed by `DELETE` of `id = 0`
    //    (both deleted-fragment and live-fragment-with-deletion-vector subcases),
    //    then unrelated-column `UPDATE` on `id = 1`: damage must NOT propagate
    //    across unrelated rows or deleted rows into an automatic bit-18 fence.
    {
        let dir = TempStrDir::default();
        let mut ds = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            dir.as_str(),
            Some(srid_write_params(1000)),
        )
        .await
        .unwrap();
        ds.create_index(
            &["k"],
            IndexType::BTree,
            Some("k_idx".into()),
            &ScalarIndexParams::for_builtin(BuiltinIndexType::BTree),
            false,
        )
        .await
        .unwrap();
        let (_uuid, build_version) =
            downgrade_index_to_legacy_version(&mut ds, "k_idx", BTREE_ROW_ID_DOMAIN_VERSION as i32)
                .await;

        // 5a. Update `k` on `id = 0` (even when falsely claimed in `k_idx`),
        //     delete `id = 0`, then update unrelated `g` on `id = 1`.
        let mut after_k = UpdateBuilder::new(Arc::new(ds))
            .update_where("id = 0")
            .unwrap()
            .set("k", "999")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap()
            .new_dataset
            .as_ref()
            .clone();
        let moved_k_frag = after_k.fragments().last().unwrap().id as u32;
        falsely_claim_fragments(&mut after_k, "k_idx", &[moved_k_frag], build_version).await;
        after_k.delete("id = 0").await.unwrap();

        let mut after_g = UpdateBuilder::new(Arc::new(after_k))
            .update_where("id = 1")
            .unwrap()
            .set("g", "42")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap()
            .new_dataset
            .as_ref()
            .clone();

        assert_filter_parity(&after_g, &["k = 0", "k = 1", "k = 999", "k != 1", "g = 42"]).await;
        let staleness = after_g
            .legacy_row_id_scalar_staleness("k_idx")
            .await
            .unwrap();
        assert!(
            staleness.values().all(|s| !s.confirmed_damaged),
            "deleted indexed update + unrelated update on another row must NOT set confirmed_damaged"
        );
        let plan = plan_optimize_indices(&after_g, &OptimizeOptions::default())
            .await
            .unwrap();
        assert!(plan.tasks.is_empty());
        let version_before = after_g.manifest.version;
        let flags_before = after_g.manifest.writer_feature_flags;
        let uuid_before = after_g.load_indices_by_name("k_idx").await.unwrap()[0].uuid;
        after_g
            .optimize_indices(&OptimizeOptions::default())
            .await
            .unwrap();
        assert_eq!(after_g.manifest.version, version_before);
        assert_eq!(after_g.manifest.writer_feature_flags, flags_before);
        let after_idx = after_g.load_indices_by_name("k_idx").await.unwrap();
        assert_eq!(after_idx[0].uuid, uuid_before);
        assert!(!after_idx[0].results_are_row_addrs());
    }

    // 5b. Deletion-vector subcase: falsely claim `id = 0` updated in `k`,
    //     compact so `id = 0` shares a fragment with healthy rows, then delete
    //     `id = 0` via deletion vector (fragment stays live with deletion_file).
    {
        let dir = TempStrDir::default();
        let mut ds = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            dir.as_str(),
            Some(srid_write_params(1000)),
        )
        .await
        .unwrap();
        ds.create_index(
            &["k"],
            IndexType::BTree,
            Some("k_idx".into()),
            &ScalarIndexParams::for_builtin(BuiltinIndexType::BTree),
            false,
        )
        .await
        .unwrap();
        let (_uuid, build_version) =
            downgrade_index_to_legacy_version(&mut ds, "k_idx", BTREE_ROW_ID_DOMAIN_VERSION as i32)
                .await;
        let mut after_k = UpdateBuilder::new(Arc::new(ds))
            .update_where("id = 0")
            .unwrap()
            .set("k", "999")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap()
            .new_dataset
            .as_ref()
            .clone();
        let moved_k_frag = after_k.fragments().last().unwrap().id as u32;
        falsely_claim_fragments(&mut after_k, "k_idx", &[moved_k_frag], build_version).await;
        compact_files(
            &mut after_k,
            CompactionOptions {
                target_rows_per_fragment: 1000,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        assert_eq!(after_k.fragments().len(), 1);
        after_k.delete("id = 0").await.unwrap();
        assert!(
            after_k.fragments()[0].deletion_file.is_some(),
            "precondition: compacted fragment must retain a deletion file for id = 0"
        );
        assert_filter_parity(&after_k, &["k = 0", "k = 1", "k = 999", "k != 1"]).await;
        let staleness = after_k
            .legacy_row_id_scalar_staleness("k_idx")
            .await
            .unwrap();
        assert!(
            staleness.values().all(|s| !s.confirmed_damaged),
            "tombstoned damaged row in deletion vector must NOT set confirmed_damaged"
        );
        let plan = plan_optimize_indices(&after_k, &OptimizeOptions::default())
            .await
            .unwrap();
        assert!(plan.tasks.is_empty());
        let version_before = after_k.manifest.version;
        let flags_before = after_k.manifest.writer_feature_flags;
        after_k
            .optimize_indices(&OptimizeOptions::default())
            .await
            .unwrap();
        assert_eq!(after_k.manifest.version, version_before);
        assert_eq!(after_k.manifest.writer_feature_flags, flags_before);
    }
}

/// Simulates an authentic `lance-spark 0.8.0` / Core 12 position-delta `UPDATE`
/// (`Operation::Update(RewriteRows)` with BOTH `fields_modified: []` and
/// `fields_for_preserving_frag_bitmap: []`) that falsely preserves the
/// rewritten fragment inside `index_name`'s `fragment_bitmap` without leaving
/// any intermediate `UpdateBuilder` transaction in `dataset`'s history.
async fn apply_legacy_spark_empty_field_update(
    dir: &std::path::Path,
    dataset: &mut Dataset,
    index_name: &str,
    build_version: u64,
    predicate: &str,
    column: &str,
    expr: &str,
) -> u64 {
    let tmp_dir = TempStrDir::default();
    copy_dir_recursive(dir, std::path::Path::new(tmp_dir.as_str()));
    let tmp_ds = Dataset::open(tmp_dir.as_str()).await.unwrap();
    let read_ver = tmp_ds.manifest.version;
    let tmp_updated = UpdateBuilder::new(Arc::new(tmp_ds))
        .update_where(predicate)
        .unwrap()
        .set(column, expr)
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap()
        .new_dataset
        .as_ref()
        .clone();
    let spark_ver = tmp_updated.manifest.version;
    assert_eq!(spark_ver, read_ver + 1);

    for subdir in ["data", "_deletions"] {
        let src = std::path::Path::new(tmp_dir.as_str()).join(subdir);
        if src.exists() {
            copy_dir_recursive(&src, &dir.join(subdir));
        }
    }

    let orig_tx = tmp_updated
        .read_transaction_by_version(spark_ver)
        .await
        .unwrap()
        .expect("UpdateBuilder commit must record a transaction");
    let (removed_fragment_ids, updated_fragments, new_fragments) = match orig_tx.operation {
        Operation::Update {
            removed_fragment_ids,
            updated_fragments,
            new_fragments,
            ..
        } => (removed_fragment_ids, updated_fragments, new_fragments),
        other => panic!("expected Operation::Update, got {other:?}"),
    };
    let existing_frag_ids: HashSet<u64> = dataset.fragments().iter().map(|f| f.id).collect();
    let moved_frag_ids: Vec<u32> = tmp_updated
        .fragments()
        .iter()
        .filter(|f| !existing_frag_ids.contains(&f.id))
        .map(|f| f.id as u32)
        .collect();
    assert!(
        !moved_frag_ids.is_empty(),
        "precondition: UpdateBuilder must assign at least one new committed fragment ID"
    );
    let spark_tx = Transaction::new(
        read_ver,
        Operation::Update {
            removed_fragment_ids,
            updated_fragments,
            new_fragments,
            fields_modified: vec![],
            compacted_sstables: vec![],
            mem_wal_dir_id: None,
            fields_for_preserving_frag_bitmap: vec![],
            update_mode: Some(UpdateMode::RewriteRows),
            inserted_rows_filter: None,
            updated_fragment_offsets: None,
        },
        None,
    );

    let mut stored = dataset
        .table_view()
        .to_table()
        .load_index_metadata()
        .await
        .unwrap()
        .as_ref()
        .clone();
    let idx = stored
        .iter_mut()
        .find(|idx| idx.name == index_name)
        .expect("index must exist");
    idx.dataset_version = build_version;
    let bm = idx.fragment_bitmap.get_or_insert_with(RoaringBitmap::new);
    for frag_id in moved_frag_ids {
        bm.insert(frag_id);
    }

    let mut manifest = dataset.manifest.as_ref().clone();
    manifest.fragments = tmp_updated.manifest.fragments.clone();
    manifest.max_fragment_id = tmp_updated.manifest.max_fragment_id;
    manifest.next_row_id = tmp_updated.manifest.next_row_id;
    dataset.manifest = Arc::new(manifest);
    persist_fixture_with_transaction(dataset, stored, Some(to_format_tx(&spark_tx))).await;
    assert_eq!(dataset.manifest.version, spark_ver);
    spark_ver
}

/// Regression for genuine `lance-spark 0.8.0` / Core 12 empty-field-list
/// `Operation::Update(RewriteRows)` (`fields_modified: []` and
/// `fields_for_preserving_frag_bitmap: []`):
/// 1. Unrelated-column Spark `UPDATE SET g = 42`: keeps conservative exact
///    reads WITHOUT setting `confirmed_damaged` or activating bit 18
///    (`FLAG_ROW_ADDR_INDICES`) on `optimize_indices()`, preserving active
///    Spark 0.8.0/0.9.0 writer compatibility (`ENT-5368`).
/// 2. Indexed-column Spark `UPDATE SET k = 999`: keeps 100% exact reads before
///    and after compaction via conservative fallback without an automatic
///    unverified fence (including under `OptimizeOptions::merge(1)`), and
///    repairs cleanly under explicit `create_index(..., replace=true)`.
#[tokio::test]
async fn test_spark_empty_field_list_update_unrelated_vs_indexed_no_false_fence() {
    let n = 20i32;
    let ids: Vec<i32> = (0..n).collect();
    let ks: Vec<i32> = (0..n).collect();
    let gs: Vec<i32> = vec![1; n as usize];
    let texts: Vec<&str> = vec!["row"; n as usize];
    let batch = make_kv_batch(&ids, &ks, &gs, &texts);

    // 1. Unrelated-column Spark 0.8.0 empty-field UPDATE (`SET g = 42`):
    {
        let dir = TempStrDir::default();
        let mut ds = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            dir.as_str(),
            Some(srid_write_params(1000)),
        )
        .await
        .unwrap();
        ds.create_index(
            &["k"],
            IndexType::BTree,
            Some("k_idx".into()),
            &ScalarIndexParams::for_builtin(BuiltinIndexType::BTree),
            false,
        )
        .await
        .unwrap();
        let (_uuid, build_version) =
            downgrade_index_to_legacy_version(&mut ds, "k_idx", BTREE_ROW_ID_DOMAIN_VERSION as i32)
                .await;

        let spark_ver = apply_legacy_spark_empty_field_update(
            std::path::Path::new(dir.as_str()),
            &mut ds,
            "k_idx",
            build_version,
            "id < 3",
            "g",
            "42",
        )
        .await;
        // Precondition: stored transaction has both field lists empty.
        let stored_tx = ds
            .read_transaction_by_version(spark_ver)
            .await
            .unwrap()
            .unwrap();
        assert!(matches!(
            stored_tx.operation,
            Operation::Update {
                ref fields_modified,
                ref fields_for_preserving_frag_bitmap,
                update_mode: Some(UpdateMode::RewriteRows),
                ..
            } if fields_modified.is_empty() && fields_for_preserving_frag_bitmap.is_empty()
        ));

        assert_filter_parity(&ds, &["k = 0", "k = 2", "k = 5", "k != 0", "g = 42"]).await;
        let staleness = ds.legacy_row_id_scalar_staleness("k_idx").await.unwrap();
        assert!(
            !staleness.is_empty(),
            "empty-field Spark UPDATE must still fail closed on reads"
        );
        assert!(
            staleness.values().all(|s| !s.confirmed_damaged),
            "empty-field Spark unrelated UPDATE must NOT set confirmed_damaged"
        );
        let plan = plan_optimize_indices(&ds, &OptimizeOptions::default())
            .await
            .unwrap();
        assert!(
            plan.tasks.is_empty(),
            "empty-field Spark unrelated UPDATE must NOT schedule automatic rebuild / writer fence"
        );
        let merge_plan = plan_optimize_indices(&ds, &OptimizeOptions::merge(1))
            .await
            .unwrap();
        assert!(
            merge_plan.tasks.is_empty(),
            "OptimizeOptions::merge(1) must NOT treat query-only withdrawal as unindexed data"
        );
        let version_before = ds.manifest.version;
        let flags_before = ds.manifest.writer_feature_flags;
        let uuid_before = ds.load_indices_by_name("k_idx").await.unwrap()[0].uuid;
        ds.optimize_indices(&OptimizeOptions::default())
            .await
            .unwrap();
        ds.optimize_indices(&OptimizeOptions::merge(1))
            .await
            .unwrap();
        assert_eq!(ds.manifest.version, version_before);
        assert_eq!(ds.manifest.writer_feature_flags, flags_before);
        let after_idx = ds.load_indices_by_name("k_idx").await.unwrap();
        assert_eq!(after_idx[0].uuid, uuid_before);
        assert!(!after_idx[0].results_are_row_addrs());
    }

    // 2. Indexed-column Spark 0.8.0 empty-field UPDATE (`SET k = 999`):
    {
        let dir = TempStrDir::default();
        let mut ds = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            dir.as_str(),
            Some(srid_write_params(1000)),
        )
        .await
        .unwrap();
        ds.create_index(
            &["k"],
            IndexType::BTree,
            Some("k_idx".into()),
            &ScalarIndexParams::for_builtin(BuiltinIndexType::BTree),
            false,
        )
        .await
        .unwrap();
        let (_uuid, build_version) =
            downgrade_index_to_legacy_version(&mut ds, "k_idx", BTREE_ROW_ID_DOMAIN_VERSION as i32)
                .await;

        let spark_ver = apply_legacy_spark_empty_field_update(
            std::path::Path::new(dir.as_str()),
            &mut ds,
            "k_idx",
            build_version,
            "id < 3",
            "k",
            "999",
        )
        .await;
        let stored_tx = ds
            .read_transaction_by_version(spark_ver)
            .await
            .unwrap()
            .unwrap();
        assert!(matches!(
            stored_tx.operation,
            Operation::Update {
                ref fields_modified,
                ref fields_for_preserving_frag_bitmap,
                update_mode: Some(UpdateMode::RewriteRows),
                ..
            } if fields_modified.is_empty() && fields_for_preserving_frag_bitmap.is_empty()
        ));

        assert_filter_parity(&ds, &["k = 999", "k = 0", "k != 999", "k != 0"]).await;
        assert_eq!(query_ids(&ds, "k = 999", true).await.len(), 3);
        assert_eq!(query_ids(&ds, "k = 0", true).await.len(), 0);

        // Exact reads survive compaction as well.
        compact_files(
            &mut ds,
            CompactionOptions {
                target_rows_per_fragment: 1000,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        assert_filter_parity(&ds, &["k = 999", "k = 0", "k != 999", "k != 0"]).await;
        let staleness = ds.legacy_row_id_scalar_staleness("k_idx").await.unwrap();
        assert!(staleness.values().all(|s| !s.confirmed_damaged));
        assert!(
            plan_optimize_indices(&ds, &OptimizeOptions::default())
                .await
                .unwrap()
                .tasks
                .is_empty()
        );
        assert!(
            plan_optimize_indices(&ds, &OptimizeOptions::merge(1))
                .await
                .unwrap()
                .tasks
                .is_empty()
        );

        // Explicit `create_index(..., replace=true)` repairs and upgrades to address-domain v1.
        ds.create_index(
            &["k"],
            IndexType::BTree,
            Some("k_idx".into()),
            &ScalarIndexParams::for_builtin(BuiltinIndexType::BTree),
            true,
        )
        .await
        .unwrap();
        assert!(ds.load_indices_by_name("k_idx").await.unwrap()[0].results_are_row_addrs());
        assert_filter_parity(&ds, &["k = 999", "k = 0", "k != 999", "k != 0"]).await;
    }
}

async fn append_and_cleanup_history(ds: &mut Dataset) {
    let batch = make_kv_batch(&[100], &[100], &[100], &["unrelated words"]);
    ds.append(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        Some(srid_write_params(1000)),
    )
    .await
    .unwrap();
    let policy = CleanupPolicyBuilder::default()
        .retain_n_versions(ds, 1)
        .await
        .unwrap()
        .build();
    ds.cleanup(policy).execute().await.unwrap();
}

async fn update_g(ds: Dataset, predicate: &str) -> Dataset {
    UpdateBuilder::new(Arc::new(ds))
        .update_where(predicate)
        .unwrap()
        .set("g", "42")
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap()
        .new_dataset
        .as_ref()
        .clone()
}

async fn fts_ids(ds: &Dataset, fast_search: bool) -> Vec<i32> {
    let mut scan = ds.scan();
    if fast_search {
        scan.fast_search();
    }
    let batch = scan
        .full_text_search(FullTextSearchQuery::new("blue".into()))
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let mut ids = batch["id"].as_primitive::<Int32Type>().values().to_vec();
    ids.sort_unstable();
    ids
}

/// An unrelated-column update after version cleanup removed the commits
/// between the legacy Inverted build and the update must keep its moved rows
/// covered; an earlier indexed-column change hidden by that cleanup must still
/// withdraw them.
#[tokio::test]
async fn test_legacy_inverted_unrelated_update_after_history_cleanup() {
    let texts = ["blue sky", "red blue car", "green leaf"];
    let params = InvertedIndexParams::default();

    let dir = TempStrDir::default();
    let (mut ds, _) = build_srid_with_legacy_inverted_index(
        std::path::Path::new(dir.as_str()),
        &texts,
        1000,
        &params,
    )
    .await;
    append_and_cleanup_history(&mut ds).await;
    let ds = update_g(ds, "id = 1").await;
    let staleness = ds.legacy_row_id_scalar_staleness("text_idx").await.unwrap();
    assert!(
        staleness.values().all(|s| s.is_clean()),
        "unrelated-column update must not withdraw coverage: {staleness:?}"
    );
    assert_eq!(fts_ids(&ds, true).await, vec![0, 1]);
    assert_eq!(fts_ids(&ds, false).await, vec![0, 1]);

    // The indexed-column change at the cleaned-up version is masked in
    // `last_updated_at` by the later unrelated update, but the pre-image still
    // shows it.
    let dir = TempStrDir::default();
    let (mut ds, build_version) = build_srid_with_legacy_inverted_index(
        std::path::Path::new(dir.as_str()),
        &texts,
        1000,
        &params,
    )
    .await;
    apply_legacy_spark_empty_field_update(
        std::path::Path::new(dir.as_str()),
        &mut ds,
        "text_idx",
        build_version,
        "id = 1",
        "text",
        "'red car'",
    )
    .await;
    append_and_cleanup_history(&mut ds).await;
    let ds = update_g(ds, "id = 1").await;
    let staleness = ds.legacy_row_id_scalar_staleness("text_idx").await.unwrap();
    assert!(
        staleness
            .values()
            .any(|s| !s.withdrawn_fragments.is_empty()),
        "hidden indexed-column change must keep the moved rows withdrawn"
    );
    assert_eq!(fts_ids(&ds, false).await, vec![0]);
}
