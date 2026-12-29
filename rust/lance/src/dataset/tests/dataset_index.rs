// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Index creation, maintenance, and storage tests with shared fixtures for query tests.

mod composition;
mod fts;
mod fts_compound;
mod total_hits;

#[path = "dataset_index_json_recovery.rs"]
mod json_recovery;

use std::collections::{HashMap, HashSet};
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::vec;

use crate::dataset::ROW_ID;
use crate::dataset::builder::DatasetBuilder;
use crate::dataset::tests::dataset_migrations::scan_dataset;
use crate::dataset::transaction::{Operation, Transaction};
use crate::index::vector::VectorIndexParams;
use crate::session::Session;
use crate::utils::test::{copy_test_data_to_tmp, covering};
use crate::{Dataset, Error, Result};
use lance_arrow::FixedSizeListArrayExt;

use crate::dataset::write::{WriteMode, WriteParams};
use crate::index::scalar::load_scalar_segment_params;
use crate::index::{DatasetIndexExt, loading::DatasetIndexInternalExt};
use arrow::array::{AsArray, GenericListBuilder, GenericStringBuilder};
use arrow::datatypes::UInt64Type;
use arrow_array::RecordBatch;
use arrow_array::{
    Array, BooleanArray, GenericStringArray, LargeListArray, ListArray, StructArray, UInt64Array,
};
use arrow_array::{
    ArrayRef, Float32Array, Int32Array, RecordBatchIterator, StringArray,
    builder::StringDictionaryBuilder,
    types::{Float32Type, Int32Type, Int64Type},
};
use arrow_schema::{
    DataType, Field as ArrowField, Field, Fields as ArrowFields, Schema as ArrowSchema,
};
use lance_arrow::ARROW_EXT_NAME_KEY;
use lance_core::cache::{
    CacheBackend, CacheCodec, CacheEntry, InternalCacheKey, LanceCache, QuickCacheBackend,
};
use lance_core::utils::tempfile::TempStrDir;
use lance_datafusion::exec::ExecutionSummaryCounts;
use lance_datagen::{BatchCount, Dimension, RowCount, array, gen_batch};
use lance_file::reader::{FileReader, FileReaderOptions};
use lance_file::version::{ConcreteFileVersion, LanceFileVersion};
use lance_index::metrics::NoOpMetricsCollector;
use lance_index::optimize::OptimizeOptions;
use lance_index::pb::VectorIndexDetails;
use lance_index::scalar::btree::BTreeParameters;
use lance_index::scalar::inverted::{
    DocumentGranularity, InvertedIndex, InvertedListFormatVersion, SCORE_COL,
    query::{BooleanQuery, BoostQuery, MatchQuery, Occur, Operator, PhraseQuery},
    tokenizer::InvertedIndexParams,
};
use lance_index::scalar::json::JsonIndexParameters;
use lance_index::scalar::registry::StoreBoundScalarIndexCacheEntry;
use lance_index::scalar::{FullTextSearchQuery, ScalarIndex};
use lance_index::{FtsPrewarmOptions, PrewarmOptions};
use lance_index::{IndexType, scalar::ScalarIndexParams, vector::DIST_COL};
use lance_io::scheduler::{ScanScheduler, SchedulerConfig};
use lance_io::utils::CachedFileSize;
use lance_linalg::distance::MetricType;

use datafusion::common::{assert_contains, assert_not_contains};
use futures::{StreamExt, TryStreamExt};
use itertools::Itertools;
use lance_arrow::json::ARROW_JSON_EXT_NAME;
use lance_index::scalar::inverted::query::{CombinedFieldsQuery, FtsQuery, MultiMatchQuery};
use lance_testing::datagen::generate_random_array;
use rand::Rng;
use rstest::rstest;

#[rstest]
#[tokio::test]
async fn test_create_index(
    #[values(LanceFileVersion::Legacy, LanceFileVersion::Stable)]
    data_storage_version: LanceFileVersion,
) {
    let test_uri = TempStrDir::default();

    let dimension = 16;
    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "embeddings",
        DataType::FixedSizeList(
            Arc::new(ArrowField::new("item", DataType::Float32, true)),
            dimension,
        ),
        false,
    )]));

    let float_arr = generate_random_array(2560 * dimension as usize);
    let vectors = Arc::new(
        <arrow_array::FixedSizeListArray as FixedSizeListArrayExt>::try_new_from_values(
            float_arr, dimension,
        )
        .unwrap(),
    );
    let batches = vec![RecordBatch::try_new(schema.clone(), vec![vectors.clone()]).unwrap()];

    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema.clone());

    let mut dataset = Dataset::write(
        reader,
        &test_uri,
        Some(WriteParams {
            data_storage_version: Some(data_storage_version),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset.validate().await.unwrap();

    // Make sure valid arguments should create index successfully
    let params = VectorIndexParams::ivf_pq(10, 8, 2, MetricType::L2, 50);
    let index_meta = dataset
        .create_index(&["embeddings"], IndexType::Vector, None, &params, true)
        .await
        .unwrap();
    dataset.validate().await.unwrap();

    // Verify the returned metadata
    assert_eq!(index_meta.name, "embeddings_idx");
    // The version should match the table version it was created from.
    let expected = dataset.manifest.version - 1;
    assert_eq!(index_meta.dataset_version, expected);
    let fragment_bitmap = index_meta.fragment_bitmap.as_ref().unwrap();
    assert_eq!(fragment_bitmap.len(), 1);
    assert!(fragment_bitmap.contains(0));

    // Append should inherit index
    let write_params = WriteParams {
        mode: WriteMode::Append,
        data_storage_version: Some(data_storage_version),
        ..Default::default()
    };
    let batches = vec![RecordBatch::try_new(schema.clone(), vec![vectors.clone()]).unwrap()];
    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema.clone());
    let dataset = Dataset::write(reader, &test_uri, Some(write_params))
        .await
        .unwrap();
    let indices = dataset.load_indices().await.unwrap();
    let actual = indices.first().unwrap().dataset_version;
    let expected = dataset.manifest.version - 2;
    assert_eq!(actual, expected);
    dataset.validate().await.unwrap();
    // Fragment bitmap should show the original fragments, and not include
    // the newly appended fragment.
    let fragment_bitmap = indices.first().unwrap().fragment_bitmap.as_ref().unwrap();
    assert_eq!(fragment_bitmap.len(), 1);
    assert!(fragment_bitmap.contains(0));

    let actual_statistics: serde_json::Value =
        serde_json::from_str(&dataset.index_statistics("embeddings_idx").await.unwrap()).unwrap();
    let actual_statistics = actual_statistics.as_object().unwrap();
    assert_eq!(actual_statistics["index_type"].as_str().unwrap(), "IVF_PQ");

    let deltas = actual_statistics["indices"].as_array().unwrap();
    assert_eq!(deltas.len(), 1);
    assert_eq!(deltas[0]["metric_type"].as_str().unwrap(), "l2");
    assert_eq!(deltas[0]["num_partitions"].as_i64().unwrap(), 10);

    let segment_statistics = dataset
        .index_segment_statistics("embeddings_idx", &[index_meta.uuid])
        .await
        .unwrap();
    let assembled_statistics: serde_json::Value = serde_json::from_str(
        &dataset
            .index_statistics_from_segments("embeddings_idx", segment_statistics)
            .await
            .unwrap(),
    )
    .unwrap();
    assert_eq!(assembled_statistics.as_object().unwrap(), actual_statistics);

    assert!(dataset.index_statistics("non-existent_idx").await.is_err());
    assert!(dataset.index_statistics("").await.is_err());

    // Overwrite should invalidate index
    let write_params = WriteParams {
        mode: WriteMode::Overwrite,
        data_storage_version: Some(data_storage_version),
        ..Default::default()
    };
    let batches = vec![RecordBatch::try_new(schema.clone(), vec![vectors]).unwrap()];
    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema.clone());
    let dataset = Dataset::write(reader, &test_uri, Some(write_params))
        .await
        .unwrap();
    assert!(dataset.manifest.index_section.is_none());
    assert!(dataset.load_indices().await.unwrap().is_empty());
    dataset.validate().await.unwrap();

    let fragment_bitmap = indices.first().unwrap().fragment_bitmap.as_ref().unwrap();
    assert_eq!(fragment_bitmap.len(), 1);
    assert!(fragment_bitmap.contains(0));
}

/// An index that merely *carries* a vector column must not be selected to
/// answer an ANN query against that column.
///
/// Two traps this test is written to avoid:
///   - `early_pruning` raises `minimum_nprobes`, which can mask selection
///     differences behind a full scan of the partitions.
///   - `num_partitions = 1` means the probe path is never reached at all (the
///     fixture uses [`covering::NUM_PARTITIONS`]).
/// Both make a broken selection rule look correct, so this asserts on the
/// plan the scanner actually built, never on query results.
#[tokio::test]
async fn test_covered_vector_column_is_not_selected_for_ann() {
    let test_uri = TempStrDir::default();
    let mut dataset = covering::write_two_vector_column_dataset(&test_uri).await;
    covering::create_ivf_pq_index(&mut dataset, "vec").await;
    covering::declare_covering(&mut dataset, "vec", "payload_vec").await;

    let query = generate_random_array(covering::DIMENSION as usize);

    // An ANN query on the carried column must fall back to a flat scan.
    let mut scan = dataset.scan();
    // `use_index` stays on: the point is that selection declines this
    // index, not that the caller disabled indexing.
    scan.nearest("payload_vec", &query, 10).unwrap();
    let plan = scan.explain_plan(true).await.unwrap();
    assert!(
        plan.contains("KNNVectorDistance"),
        "expected a flat KNN plan for the covered column, got:\n{plan}"
    );
    assert!(
        !plan.contains("ANNIvfPartition"),
        "the covered column must not be served by the ANN index:\n{plan}"
    );

    // The keyed column still uses the index -- without this, the test would
    // pass just as well against an index that was never selected at all.
    let mut scan = dataset.scan();
    scan.nearest("vec", &query, 10).unwrap();
    let plan = scan.explain_plan(true).await.unwrap();
    assert!(
        plan.contains("ANNIvfPartition"),
        "the keyed column must still use the index:\n{plan}"
    );
}

/// A filtered `describe_indices` must still find a covered index by its keyed
/// column. The matcher compares the caller's resolved field slice against the one
/// column named by `for_column`, so a caller that passes all of `index.fields` --
/// carried columns included -- pushes that slice past length one and gets a silent
/// "no match" for every covered index.
#[tokio::test]
async fn test_describe_indices_filters_a_covered_index_by_its_keyed_field() {
    use lance_index::IndexCriteria;

    let test_uri = TempStrDir::default();
    let mut dataset = covering::write_vector_payload_dataset(&test_uri).await;
    covering::create_ivf_pq_index(&mut dataset, "vec").await;

    // Baseline: the plain index is found, so a later miss is about covering.
    let found = dataset
        .describe_indices(Some(IndexCriteria::default().for_column("vec")))
        .await
        .unwrap();
    assert_eq!(found.len(), 1, "precondition: the plain index is findable");

    let (vec_id, _) = covering::declare_covering(&mut dataset, "vec", "payload").await;

    let found = dataset
        .describe_indices(Some(IndexCriteria::default().for_column("vec")))
        .await
        .unwrap();
    assert_eq!(
        found.len(),
        1,
        "a covered index must still be findable by its keyed column"
    );
    assert_eq!(
        found[0].field_ids(),
        &[vec_id as u32],
        "and must advertise only the keyed column"
    );

    // The carried column is not searchable, so it must not match.
    let carried = dataset
        .describe_indices(Some(IndexCriteria::default().for_column("payload")))
        .await
        .unwrap();
    assert!(
        carried.is_empty(),
        "a carried column must not advertise an index"
    );
}

/// An unfiltered `optimize_indices()` is a table-wide request, so a covered index
/// must not abort it -- that would block optimization of every other index on the
/// table over one this build merely cannot rebuild. It is skipped with a warning.
/// Only a caller that names the covered index gets an error (see
/// `test_optimize_indices_rejects_a_covered_index`).
///
/// Both the current and the stale case are covered: erroring on the stale one
/// aborts the loop before the replacements accumulated for the other groups are
/// committed, leaving an unrelated index stale too.
#[rstest]
#[case::current(false)]
#[case::stale(true)]
#[tokio::test]
async fn test_optimize_skips_a_covered_index_without_blocking_others(#[case] stale: bool) {
    let test_uri = TempStrDir::default();
    let mut dataset = covering::write_vector_payload_dataset(&test_uri).await;

    // A covered vector index, and a plain scalar index that optimize may touch.
    covering::create_ivf_pq_index(&mut dataset, "vec").await;
    covering::create_btree_index(&mut dataset, "payload", Some("payload_idx")).await;

    let (_, payload_id) = covering::declare_covering(&mut dataset, "vec", "payload").await;
    let covered_uuid = dataset
        .load_indices()
        .await
        .unwrap()
        .iter()
        .find(|idx| !idx.covering_fields.is_empty())
        .expect("the covered index should exist")
        .uuid;

    if stale {
        // Now *both* groups have an unindexed fragment, so the covered group
        // would genuinely be rebuilt -- this is where the refusal used to fire.
        covering::append_vector_payload_rows(&mut dataset, 256).await;
    }

    dataset
        .optimize_indices(&OptimizeOptions::default())
        .await
        .expect("a covered index must not abort an unfiltered optimize");

    let after = dataset.load_indices().await.unwrap();
    assert!(
        after
            .iter()
            .any(|idx| idx.uuid == covered_uuid && idx.covering_fields == vec![payload_id]),
        "the covered index must be left exactly as it was"
    );

    if stale {
        let payload_idx = after
            .iter()
            .filter(|idx| idx.name == "payload_idx")
            .filter_map(|idx| idx.fragment_bitmap.as_ref())
            .fold(roaring::RoaringBitmap::new(), |mut acc, bitmap| {
                acc |= bitmap;
                acc
            });
        assert!(
            payload_idx.contains(1),
            "the unrelated index must still have been optimized onto the new fragment, got {payload_idx:?}"
        );
    } else {
        assert_eq!(after.len(), 2, "both indices must survive");
    }
}

/// The same skip, for a *scalar* covered index. The rule does not branch on index
/// type, but scalar groups take their own no-work path a few lines below the
/// covering gate, so a covered scalar index reaching that gate first is worth
/// pinning separately from the vector case above.
///
/// The append is what gives this test teeth. Without it the covered group has no
/// work either way, so the scalar no-work path below the gate produces the same
/// observable outcome as the gate itself and the test passes with the gate
/// removed entirely.
#[tokio::test]
async fn test_optimize_skips_a_stale_covered_scalar_index() {
    let test_uri = TempStrDir::default();
    let mut dataset = covering::write_three_int_column_dataset(&test_uri).await;
    covering::create_btree_index(&mut dataset, "a", None).await;
    covering::create_btree_index(&mut dataset, "b", None).await;

    let (_, carried_id) = covering::declare_covering(&mut dataset, "a", "carried").await;
    let covered_uuid = dataset
        .load_indices()
        .await
        .unwrap()
        .iter()
        .find(|idx| !idx.covering_fields.is_empty())
        .expect("the covered index should exist")
        .uuid;

    // Both scalar groups now have an unindexed fragment, so the covered one
    // would genuinely be rebuilt if the gate did not skip it first.
    covering::append_three_int_column_rows(&mut dataset, 64).await;

    dataset
        .optimize_indices(&OptimizeOptions::default())
        .await
        .expect("a stale covered scalar index must not abort optimize");

    let after = dataset.load_indices().await.unwrap();
    assert!(
        after
            .iter()
            .any(|idx| idx.uuid == covered_uuid && idx.covering_fields == vec![carried_id]),
        "the covered scalar index must be left exactly as it was, not rebuilt"
    );
    // The unrelated scalar index was still maintained, so the skip is scoped to
    // the covered group rather than aborting the loop.
    let b_id = dataset.schema().field_id("b").unwrap();
    let b_coverage = after
        .iter()
        .filter(|idx| idx.fields == vec![b_id])
        .filter_map(|idx| idx.fragment_bitmap.as_ref())
        .fold(roaring::RoaringBitmap::new(), |mut acc, bitmap| {
            acc |= bitmap;
            acc
        });
    assert!(
        b_coverage.contains(1),
        "the unrelated scalar index must still have been optimized onto the new fragment, got {b_coverage:?}"
    );
}

/// A caller that names the covered index asked for it specifically, so the
/// refusal is loud rather than a skip.
#[tokio::test]
async fn test_optimize_indices_rejects_a_covered_index() {
    let test_uri = TempStrDir::default();
    let mut dataset = covering::write_vector_payload_dataset(&test_uri).await;
    covering::create_ivf_pq_index(&mut dataset, "vec").await;

    // Nothing writes carried values, so the storage does not contain `payload`
    // -- which is exactly why optimize must refuse: it rebuilds from a scan
    // projecting the keyed field and `_rowid` only, and would republish the
    // declaration on a segment that still has no payload.
    let (vec_id, payload_id) = covering::declare_covering(&mut dataset, "vec", "payload").await;

    // Append AFTER declaring covering, so the group really would be rebuilt.
    // Without it this would assert the refusal against an index optimize had no
    // work for, and would keep passing if the refusal moved behind a no-work
    // check.
    covering::append_vector_payload_rows(&mut dataset, 256).await;

    let before = dataset.load_indices().await.unwrap();
    let before_uuid = before[0].uuid;
    let covered_name = before[0].name.clone();

    // Name the covered index: the refusal is reserved for a caller that targeted
    // it. An unfiltered call skips it instead, which
    // `test_optimize_skips_a_covered_index_without_blocking_others` covers.
    let err = dataset
        .optimize_indices(&OptimizeOptions::default().index_names(vec![covered_name]))
        .await
        .expect_err("optimizing a targeted covered index must be refused");
    assert!(
        err.to_string().contains("declares covering fields"),
        "unexpected message: {err}"
    );

    // Refused, not partially applied: the index is exactly as it was.
    let after = dataset.load_indices().await.unwrap();
    assert_eq!(after.len(), 1);
    assert_eq!(
        after[0].uuid, before_uuid,
        "a refused optimize must not replace the index"
    );
    assert_eq!(after[0].covering_fields, vec![payload_id]);
    assert_eq!(after[0].fields, vec![vec_id, payload_id]);

    // The appended data above is unindexed, so this really is a case optimize
    // would otherwise have merged -- the refusal is not the no-op path.
    assert!(
        after.iter().all(|idx| !idx.covering_fields.is_empty()),
        "precondition: the only index is still the covered one"
    );
}

#[rstest]
#[tokio::test]
async fn test_create_scalar_index(
    #[values(LanceFileVersion::Legacy, LanceFileVersion::Stable)]
    data_storage_version: LanceFileVersion,
    #[values(false, true)] use_stable_row_id: bool,
) {
    let test_uri = TempStrDir::default();

    let data = gen_batch().col("int", array::step::<Int32Type>());
    // Write 64Ki rows.  We should get 16 4Ki pages
    let mut dataset = Dataset::write(
        data.into_reader_rows(RowCount::from(16 * 1024), BatchCount::from(4)),
        &test_uri,
        Some(WriteParams {
            data_storage_version: Some(data_storage_version),
            enable_stable_row_ids: use_stable_row_id,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let index_name = "my_index".to_string();

    dataset
        .create_index(
            &["int"],
            IndexType::Scalar,
            Some(index_name.clone()),
            &ScalarIndexParams::default(),
            false,
        )
        .await
        .unwrap();

    let indices = dataset.load_indices_by_name(&index_name).await.unwrap();

    assert_eq!(indices.len(), 1);
    assert_eq!(indices[0].dataset_version, 1);
    assert_eq!(indices[0].fields, vec![0]);
    assert_eq!(indices[0].name, index_name);

    dataset.index_statistics(&index_name).await.unwrap();
}

#[tokio::test]
async fn test_btree_nullable_filters_match_unindexed_scan() {
    let test_uri = TempStrDir::default();
    let num_rows = 10_000u64;
    let values: Int32Array = (0..num_rows).map(|id| (id % 5 == 0).then_some(7)).collect();
    let flags: BooleanArray = (0..num_rows)
        .map(|id| (id % 3 != 0).then_some(id % 2 == 0))
        .collect();
    let ids = UInt64Array::from_iter_values(0..num_rows);
    let batch = RecordBatch::try_from_iter(vec![
        ("value", Arc::new(values) as ArrayRef),
        ("flag", Arc::new(flags) as ArrayRef),
        ("id", Arc::new(ids) as ArrayRef),
    ])
    .unwrap();
    let schema = batch.schema();
    let reader = RecordBatchIterator::new([Ok(batch)], schema);
    let mut dataset = Dataset::write(
        reader,
        &test_uri,
        Some(WriteParams {
            max_rows_per_file: 2_500,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert!(dataset.get_fragments().len() > 1);

    dataset
        .create_index(
            &["value"],
            IndexType::BTree,
            Some("value_btree".to_string()),
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    dataset
        .create_index(
            &["flag"],
            IndexType::BTree,
            Some("flag_btree".to_string()),
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();

    for predicate in [
        "value = 7",
        "value IN (7, 99)",
        "NOT (value = 99)",
        "NOT (value = 7)",
        "NOT (value = 99 OR value = 7)",
        "NOT (NOT (value = 7))",
        // NULL rows are distinct from a value, and are neither TRUE nor FALSE.
        "value IS NOT DISTINCT FROM 7",
        "value IS DISTINCT FROM 7",
        "value IS DISTINCT FROM 99",
        "NOT (value IS DISTINCT FROM 7)",
        "value IS NOT DISTINCT FROM NULL",
        "(value IN (7, 99)) IS NOT TRUE",
        "(value = 7) IS FALSE",
        "(value != 7) IS NOT FALSE",
        "flag IS TRUE",
        "NOT (flag IS TRUE)",
        "flag IS NOT FALSE",
        // Predicates compared with each other are NULL where either one is.
        "(value > 6) != (value < 7)",
        "(value > 6) = (value < 7)",
        "NOT ((value > 6) != (value < 8))",
        "flag != (value = 7)",
        "value = 99 OR value = 7",
        // Float operands are rewritten exactly onto the integer column.
        "value > 6.5",
        "value = 6.5",
        "value BETWEEN 6.5 AND 7.5",
        "value IN (6.5, 7)",
        // So are comparisons of the column cast to a float.
        "CAST(value AS double) > 6.5",
        "TRY_CAST(value AS double) = 7.0",
        "NOT (CAST(value AS double) <= 7.0)",
        "CAST(value AS double) BETWEEN 6.5 AND 7.5",
        "CAST(value AS double) IN (6.5, 7.0)",
    ] {
        let mut indexed_scan = dataset.scan();
        indexed_scan
            .filter(predicate)
            .unwrap()
            .project(&["id"])
            .unwrap();
        let plan = indexed_scan.explain_plan(false).await.unwrap();
        assert!(
            plan.contains("ScalarIndexQuery") && plan.contains("BTree"),
            "Expected BTree scalar index query for {predicate}:\n{plan}"
        );
        let indexed = indexed_scan.try_into_batch().await.unwrap();

        let mut baseline_scan = dataset.scan();
        baseline_scan.use_scalar_index(false);
        baseline_scan
            .filter(predicate)
            .unwrap()
            .project(&["id"])
            .unwrap();
        let baseline = baseline_scan.try_into_batch().await.unwrap();

        let sorted_ids = |batch: &RecordBatch| {
            let mut ids = batch
                .column(0)
                .as_primitive::<UInt64Type>()
                .values()
                .to_vec();
            ids.sort_unstable();
            ids
        };
        assert_eq!(
            sorted_ids(&indexed),
            sorted_ids(&baseline),
            "indexed result differs for {predicate}"
        );
    }
}

/// The FM index reports NULL text rows as FALSE rather than NULL, so a
/// comparison between FM predicates must not be planned by negating them.
#[tokio::test]
async fn test_fm_predicate_equality_keeps_null_rows_null() {
    let test_uri = TempStrDir::default();
    let batch = arrow_array::record_batch!(
        ("t", Utf8, [None, Some("needle"), Some("other")]),
        ("u", Utf8, [Some("other"), Some("needle"), Some("needle")]),
        ("id", UInt64, [0, 1, 2])
    )
    .unwrap();
    let schema = batch.schema();
    let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
    let write_params = WriteParams {
        max_rows_per_file: 2,
        ..Default::default()
    };
    let mut dataset = Dataset::write(reader, &test_uri, Some(write_params))
        .await
        .unwrap();
    let params = ScalarIndexParams::for_builtin(lance_index::scalar::BuiltinIndexType::Fm);
    for column in ["t", "u"] {
        dataset
            .create_index(&[column], IndexType::Fm, None, &params, true)
            .await
            .unwrap();
    }

    // Row 0 is NULL in both comparisons, so neither keeps it.
    for (predicate, expected) in [
        ("contains(t, 'needle') = contains(u, 'needle')", vec![1]),
        ("contains(t, 'needle') != contains(u, 'needle')", vec![2]),
    ] {
        for use_scalar_index in [true, false] {
            let mut scan = dataset.scan();
            scan.use_scalar_index(use_scalar_index)
                .filter(predicate)
                .unwrap()
                .project(&["id"])
                .unwrap();
            let batch = scan.try_into_batch().await.unwrap();
            let mut ids = batch["id"].as_primitive::<UInt64Type>().values().to_vec();
            ids.sort_unstable();
            assert_eq!(
                ids, expected,
                "{predicate}, use_scalar_index={use_scalar_index}"
            );
        }
    }
}

async fn create_bad_file(data_storage_version: LanceFileVersion) -> Result<Dataset> {
    let test_uri = TempStrDir::default();

    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "a.b.c",
        DataType::Int32,
        false,
    )]));

    let batches: Vec<RecordBatch> = (0..20)
        .map(|i| {
            RecordBatch::try_new(
                schema.clone(),
                vec![Arc::new(Int32Array::from_iter_values(i * 20..(i + 1) * 20))],
            )
            .unwrap()
        })
        .collect();
    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema.clone());
    Dataset::write(
        reader,
        &test_uri,
        Some(WriteParams {
            data_storage_version: Some(data_storage_version),
            ..Default::default()
        }),
    )
    .await
}

#[rstest]
#[tokio::test]
async fn test_create_int8_index(
    #[values(LanceFileVersion::Legacy, LanceFileVersion::Stable)]
    data_storage_version: LanceFileVersion,
) {
    use lance_testing::datagen::generate_random_int8_array;

    let test_uri = TempStrDir::default();

    let dimension = 16;
    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "embeddings",
        DataType::FixedSizeList(
            Arc::new(ArrowField::new("item", DataType::Int8, true)),
            dimension,
        ),
        false,
    )]));

    let int8_arr = generate_random_int8_array(2560 * dimension as usize);
    let vectors = Arc::new(
        <arrow_array::FixedSizeListArray as FixedSizeListArrayExt>::try_new_from_values(
            int8_arr, dimension,
        )
        .unwrap(),
    );
    let batches = vec![RecordBatch::try_new(schema.clone(), vec![vectors.clone()]).unwrap()];

    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema.clone());

    let mut dataset = Dataset::write(
        reader,
        &test_uri,
        Some(WriteParams {
            data_storage_version: Some(data_storage_version),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset.validate().await.unwrap();

    // Make sure valid arguments should create index successfully
    let params = VectorIndexParams::ivf_pq(10, 8, 2, MetricType::L2, 50);
    let index_meta = dataset
        .create_index(&["embeddings"], IndexType::Vector, None, &params, true)
        .await
        .unwrap();
    dataset.validate().await.unwrap();

    // Verify the returned metadata
    assert_eq!(index_meta.name, "embeddings_idx");
    // The version should match the table version it was created from.
    let expected = dataset.manifest.version - 1;
    assert_eq!(index_meta.dataset_version, expected);
    let fragment_bitmap = index_meta.fragment_bitmap.as_ref().unwrap();
    assert_eq!(fragment_bitmap.len(), 1);
    assert!(fragment_bitmap.contains(0));

    // Append should inherit index
    let write_params = WriteParams {
        mode: WriteMode::Append,
        data_storage_version: Some(data_storage_version),
        ..Default::default()
    };
    let batches = vec![RecordBatch::try_new(schema.clone(), vec![vectors.clone()]).unwrap()];
    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema.clone());
    let dataset = Dataset::write(reader, &test_uri, Some(write_params))
        .await
        .unwrap();
    let indices = dataset.load_indices().await.unwrap();
    let actual = indices.first().unwrap().dataset_version;
    let expected = dataset.manifest.version - 2;
    assert_eq!(actual, expected);
    dataset.validate().await.unwrap();
    // Fragment bitmap should show the original fragments, and not include
    // the newly appended fragment.
    let fragment_bitmap = indices.first().unwrap().fragment_bitmap.as_ref().unwrap();
    assert_eq!(fragment_bitmap.len(), 1);
    assert!(fragment_bitmap.contains(0));

    let actual_statistics: serde_json::Value =
        serde_json::from_str(&dataset.index_statistics("embeddings_idx").await.unwrap()).unwrap();
    let actual_statistics = actual_statistics.as_object().unwrap();
    assert_eq!(actual_statistics["index_type"].as_str().unwrap(), "IVF_PQ");

    let deltas = actual_statistics["indices"].as_array().unwrap();
    assert_eq!(deltas.len(), 1);
    assert_eq!(deltas[0]["metric_type"].as_str().unwrap(), "l2");
    assert_eq!(deltas[0]["num_partitions"].as_i64().unwrap(), 10);

    assert!(dataset.index_statistics("non-existent_idx").await.is_err());
    assert!(dataset.index_statistics("").await.is_err());

    // Overwrite should invalidate index
    let write_params = WriteParams {
        mode: WriteMode::Overwrite,
        data_storage_version: Some(data_storage_version),
        ..Default::default()
    };
    let batches = vec![RecordBatch::try_new(schema.clone(), vec![vectors]).unwrap()];
    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema.clone());
    let dataset = Dataset::write(reader, &test_uri, Some(write_params))
        .await
        .unwrap();
    assert!(dataset.manifest.index_section.is_none());
    assert!(dataset.load_indices().await.unwrap().is_empty());
    dataset.validate().await.unwrap();

    let fragment_bitmap = indices.first().unwrap().fragment_bitmap.as_ref().unwrap();
    assert_eq!(fragment_bitmap.len(), 1);
    assert!(fragment_bitmap.contains(0));
}

#[rstest]
#[tokio::test]
async fn test_bad_field_name(
    #[values(LanceFileVersion::Legacy, LanceFileVersion::Stable)]
    data_storage_version: LanceFileVersion,
) {
    // don't allow `.` in the field name
    assert!(create_bad_file(data_storage_version).await.is_err());
}

#[tokio::test]
async fn test_open_dataset_not_found() {
    let result = Dataset::open(".").await;
    assert!(matches!(result.unwrap_err(), Error::DatasetNotFound { .. }));
}

#[rstest]
#[tokio::test]
async fn test_search_empty(
    #[values(LanceFileVersion::Legacy, LanceFileVersion::Stable)]
    data_storage_version: LanceFileVersion,
) {
    // Create a table
    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "vec",
        DataType::FixedSizeList(
            Arc::new(ArrowField::new("item", DataType::Float32, true)),
            128,
        ),
        false,
    )]));

    let test_uri = TempStrDir::default();

    let vectors = Arc::new(
        <arrow_array::FixedSizeListArray as FixedSizeListArrayExt>::try_new_from_values(
            Float32Array::from_iter_values(vec![]),
            128,
        )
        .unwrap(),
    );

    let data = RecordBatch::try_new(schema.clone(), vec![vectors]);
    let reader = RecordBatchIterator::new(vec![data.unwrap()].into_iter().map(Ok), schema);
    let dataset = Dataset::write(
        reader,
        &test_uri,
        Some(WriteParams {
            data_storage_version: Some(data_storage_version),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let mut stream = dataset
        .scan()
        .nearest(
            "vec",
            &Float32Array::from_iter_values((0..128).map(|_| 0.1)),
            1,
        )
        .unwrap()
        .try_into_stream()
        .await
        .unwrap();

    while let Some(batch) = stream.next().await {
        let schema = batch.unwrap().schema();
        assert_eq!(schema.fields.len(), 2);
        assert_eq!(
            schema.field_with_name("vec").unwrap(),
            &ArrowField::new(
                "vec",
                DataType::FixedSizeList(
                    Arc::new(ArrowField::new("item", DataType::Float32, true)),
                    128
                ),
                false,
            )
        );
        assert_eq!(
            schema.field_with_name(DIST_COL).unwrap(),
            &ArrowField::new(DIST_COL, DataType::Float32, true)
        );
    }
}

/// Rows deleted after the index was built must never come back from a vector
/// search, also when deletions are the only prefilter and each segment's
/// prefilter is its ownership mask alone. The compacted case retires fragment
/// ids, so the masks have to restrict to the live fragments as well.
#[rstest]
#[tokio::test]
async fn test_vector_search_excludes_rows_deleted_after_indexing(
    #[values(false, true)] use_stable_row_id: bool,
    #[values(false, true)] compact: bool,
) {
    let write_params = WriteParams {
        max_rows_per_file: 300,
        enable_stable_row_ids: use_stable_row_id,
        ..Default::default()
    };
    let rows = |first_id: u64, num_rows: u64| {
        gen_batch()
            .col("id", array::step_custom::<UInt64Type>(first_id, 1))
            .col("vec", array::rand_vec::<Float32Type>(Dimension::from(16)))
            .into_reader_rows(RowCount::from(num_rows), BatchCount::from(1))
    };
    let mut dataset = Dataset::write(rows(0, 1200), "memory://", Some(write_params.clone()))
        .await
        .unwrap();
    let params = VectorIndexParams::ivf_flat(2, MetricType::L2);
    dataset
        .create_index(&["vec"], IndexType::Vector, None, &params, true)
        .await
        .unwrap();
    dataset
        .append(rows(1200, 600), Some(write_params))
        .await
        .unwrap();
    dataset
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();
    assert_eq!(dataset.load_indices().await.unwrap().len(), 2);

    dataset.delete("id % 3 = 0").await.unwrap();
    if compact {
        crate::dataset::optimize::compact_files(
            &mut dataset,
            crate::dataset::optimize::CompactionOptions::default(),
            None,
        )
        .await
        .unwrap();
        dataset.delete("id % 3 = 1 AND id % 2 = 0").await.unwrap();
    }

    let live_ids = dataset
        .scan()
        .project(&["id"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap()["id"]
        .as_primitive::<UInt64Type>()
        .values()
        .iter()
        .copied()
        .collect::<HashSet<_>>();
    let query = Float32Array::from_iter_values((0..16).map(|i| i as f32 / 16.0));
    // Probing every partition with k above the row count returns every row the
    // prefilter lets through, so the result must be exactly the live rows.
    let results = dataset
        .scan()
        .project(&["id"])
        .unwrap()
        .nearest("vec", &query, 2000)
        .unwrap()
        .minimum_nprobes(2)
        .try_into_batch()
        .await
        .unwrap();
    let found_ids = results["id"]
        .as_primitive::<UInt64Type>()
        .values()
        .iter()
        .copied()
        .collect::<HashSet<_>>();
    assert_eq!(found_ids.len(), results.num_rows());
    assert_eq!(found_ids, live_ids);
}

#[rstest]
#[tokio::test]
async fn test_search_empty_after_delete(
    #[values(LanceFileVersion::Legacy, LanceFileVersion::Stable)]
    data_storage_version: LanceFileVersion,
    #[values(false, true)] use_stable_row_id: bool,
) {
    // Create a table
    let test_uri = TempStrDir::default();

    let data = gen_batch().col("vec", array::rand_vec::<Float32Type>(Dimension::from(32)));
    let reader = data.into_reader_rows(RowCount::from(500), BatchCount::from(1));
    let mut dataset = Dataset::write(
        reader,
        &test_uri,
        Some(WriteParams {
            data_storage_version: Some(data_storage_version),
            enable_stable_row_ids: use_stable_row_id,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let params = VectorIndexParams::ivf_pq(1, 8, 1, MetricType::L2, 50);
    dataset
        .create_index(&["vec"], IndexType::Vector, None, &params, true)
        .await
        .unwrap();

    dataset.delete("true").await.unwrap();

    // This behavior will be re-introduced once we work on empty vector index handling.
    // https://github.com/lance-format/lance/issues/4034
    // let indices = dataset.load_indices().await.unwrap();
    // // With the new retention behavior, indices are kept even when all fragments are deleted
    // // This allows the index configuration to persist through data changes
    // assert_eq!(indices.len(), 1);

    // // Verify the index has an empty effective fragment bitmap
    // let index = &indices[0];
    // let effective_bitmap = index
    //     .effective_fragment_bitmap(&dataset.fragment_bitmap)
    //     .unwrap();
    // assert!(effective_bitmap.is_empty());

    let mut stream = dataset
        .scan()
        .nearest(
            "vec",
            &Float32Array::from_iter_values((0..32).map(|_| 0.1)),
            1,
        )
        .unwrap()
        .try_into_stream()
        .await
        .unwrap();

    while let Some(batch) = stream.next().await {
        let schema = batch.unwrap().schema();
        assert_eq!(schema.fields.len(), 2);
        assert_eq!(
            schema.field_with_name("vec").unwrap(),
            &ArrowField::new(
                "vec",
                DataType::FixedSizeList(
                    Arc::new(ArrowField::new("item", DataType::Float32, true)),
                    32
                ),
                false,
            )
        );
        assert_eq!(
            schema.field_with_name(DIST_COL).unwrap(),
            &ArrowField::new(DIST_COL, DataType::Float32, true)
        );
    }

    // predicate with redundant whitespace
    dataset.delete(" True").await.unwrap();

    let mut stream = dataset
        .scan()
        .nearest(
            "vec",
            &Float32Array::from_iter_values((0..32).map(|_| 0.1)),
            1,
        )
        .unwrap()
        .try_into_stream()
        .await
        .unwrap();

    while let Some(batch) = stream.next().await {
        let batch = batch.unwrap();
        let schema = batch.schema();
        assert_eq!(schema.fields.len(), 2);
        assert_eq!(
            schema.field_with_name("vec").unwrap(),
            &ArrowField::new(
                "vec",
                DataType::FixedSizeList(
                    Arc::new(ArrowField::new("item", DataType::Float32, true)),
                    32
                ),
                false,
            )
        );
        assert_eq!(
            schema.field_with_name(DIST_COL).unwrap(),
            &ArrowField::new(DIST_COL, DataType::Float32, true)
        );
        assert_eq!(batch.num_rows(), 0, "Expected no results after delete");
    }
}

#[rstest]
#[tokio::test]
async fn test_num_small_files(
    #[values(LanceFileVersion::Legacy, LanceFileVersion::Stable)]
    data_storage_version: LanceFileVersion,
) {
    let test_uri = TempStrDir::default();
    let dimensions = 16;
    let column_name = "vec";
    let field = ArrowField::new(
        column_name,
        DataType::FixedSizeList(
            Arc::new(ArrowField::new("item", DataType::Float32, true)),
            dimensions,
        ),
        false,
    );

    let schema = Arc::new(ArrowSchema::new(vec![field]));

    let float_arr = generate_random_array(512 * dimensions as usize);
    let vectors =
        arrow_array::FixedSizeListArray::try_new_from_values(float_arr, dimensions).unwrap();

    let record_batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(vectors)]).unwrap();

    let reader = RecordBatchIterator::new(vec![record_batch].into_iter().map(Ok), schema.clone());

    let dataset = Dataset::write(
        reader,
        &test_uri,
        Some(WriteParams {
            data_storage_version: Some(data_storage_version),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset.validate().await.unwrap();

    assert!(dataset.num_small_files(1024).await > 0);
    assert!(dataset.num_small_files(512).await == 0);
}

#[tokio::test]
async fn test_read_struct_of_dictionary_arrays() {
    let test_uri = TempStrDir::default();

    let arrow_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "s",
        DataType::Struct(ArrowFields::from(vec![ArrowField::new(
            "d",
            DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
            true,
        )])),
        true,
    )]));

    let mut batches: Vec<RecordBatch> = Vec::new();
    for _ in 1..2 {
        let mut dict_builder = StringDictionaryBuilder::<Int32Type>::new();
        dict_builder.append("a").unwrap();
        dict_builder.append("b").unwrap();
        dict_builder.append("c").unwrap();
        dict_builder.append("d").unwrap();

        let struct_array = Arc::new(StructArray::from(vec![(
            Arc::new(ArrowField::new(
                "d",
                DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
                true,
            )),
            Arc::new(dict_builder.finish()) as ArrayRef,
        )]));

        let batch = RecordBatch::try_new(arrow_schema.clone(), vec![struct_array.clone()]).unwrap();
        batches.push(batch);
    }

    let batch_reader =
        RecordBatchIterator::new(batches.clone().into_iter().map(Ok), arrow_schema.clone());
    Dataset::write(batch_reader, &test_uri, Some(WriteParams::default()))
        .await
        .unwrap();

    let result = scan_dataset(&test_uri).await.unwrap();

    assert_eq!(batches, result);
}

async fn create_fragmented_fts_index(dataset: &mut Dataset, column: &str, with_position: bool) {
    create_fragmented_fts_index_with_order(dataset, column, with_position, false).await;
}

async fn create_fragmented_fts_index_with_order(
    dataset: &mut Dataset,
    column: &str,
    with_position: bool,
    reverse_segments: bool,
) {
    let mut fragment_groups = dataset
        .get_fragments()
        .iter()
        .map(|fragment| vec![fragment.id() as u32])
        .collect::<Vec<_>>();
    if reverse_segments {
        fragment_groups.reverse();
    }
    create_fragmented_fts_index_with_groups(dataset, column, with_position, fragment_groups).await;
}

pub(super) async fn create_fragmented_fts_index_with_groups(
    dataset: &mut Dataset,
    column: &str,
    with_position: bool,
    fragment_groups: Vec<Vec<u32>>,
) {
    let index_name = format!("{column}_idx");
    let columns = [column];
    let params = InvertedIndexParams::default().with_position(with_position);
    let expected_segments = fragment_groups.len();
    let mut segments = Vec::with_capacity(expected_segments);
    for fragment_ids in fragment_groups {
        let mut builder = dataset
            .create_index_builder(&columns, IndexType::Inverted, &params)
            .name(index_name.clone())
            .fragments(fragment_ids);
        segments.push(builder.execute_uncommitted().await.unwrap());
    }
    dataset
        .commit_existing_index_segments(&index_name, column, segments)
        .await
        .unwrap();

    let segments =
        crate::index::scalar::inverted::load_segments(dataset, column, DocumentGranularity::Row)
            .await
            .unwrap()
            .unwrap();
    assert_eq!(segments.len(), expected_segments);
}

fn compound_match_query(term: &str, column: &str, boost: f32) -> FtsQuery {
    MatchQuery::new(term.to_owned())
        .with_column(Some(column.to_owned()))
        .with_boost(boost)
        .into()
}

async fn compound_fts_results(
    dataset: &Dataset,
    query: FtsQuery,
    limit: Option<i64>,
) -> Vec<(u64, f32)> {
    let mut scan = dataset.scan();
    scan.with_row_id()
        .full_text_search(FullTextSearchQuery::new_query(query))
        .unwrap();
    if let Some(limit) = limit {
        scan.limit(Some(limit), None).unwrap();
    }
    let batch = scan.try_into_batch().await.unwrap();
    let row_ids = batch[ROW_ID].as_primitive::<UInt64Type>().values();
    let scores = batch[SCORE_COL].as_primitive::<Float32Type>().values();
    row_ids
        .iter()
        .copied()
        .zip(scores.iter().copied())
        .collect()
}

fn independent_compound_fts_oracle<'a>(
    dataset: &'a Dataset,
    query: &'a FtsQuery,
) -> Pin<Box<dyn Future<Output = HashMap<u64, f32>> + Send + 'a>> {
    Box::pin(async move {
        match query {
            FtsQuery::Match(_) | FtsQuery::Phrase(_) => {
                compound_fts_results(dataset, query.clone(), None)
                    .await
                    .into_iter()
                    .collect()
            }
            FtsQuery::MultiMatch(query) => {
                let mut result = HashMap::new();
                for match_query in &query.match_queries {
                    let leaf = FtsQuery::Match(match_query.clone());
                    for (row_id, score) in independent_compound_fts_oracle(dataset, &leaf).await {
                        result
                            .entry(row_id)
                            .and_modify(|current| {
                                if score.total_cmp(current).is_gt() {
                                    *current = score;
                                }
                            })
                            .or_insert(score);
                    }
                }
                result
            }
            FtsQuery::Boost(query) => {
                let mut result =
                    independent_compound_fts_oracle(dataset, query.positive.as_ref()).await;
                let negative =
                    independent_compound_fts_oracle(dataset, query.negative.as_ref()).await;
                for (row_id, negative_score) in negative {
                    if let Some(score) = result.get_mut(&row_id) {
                        *score -= query.negative_boost * negative_score;
                    }
                }
                result
            }
            FtsQuery::Boolean(query) => {
                let mut required = None::<HashMap<u64, f32>>;
                for clause in &query.must {
                    let clause = independent_compound_fts_oracle(dataset, clause).await;
                    if let Some(required) = required.as_mut() {
                        required.retain(|row_id, score| {
                            clause.get(row_id).is_some_and(|clause_score| {
                                *score += *clause_score;
                                true
                            })
                        });
                    } else {
                        required = Some(clause);
                    }
                }

                let has_required = required.is_some();
                let mut result = required.unwrap_or_default();
                for clause in &query.should {
                    let clause = independent_compound_fts_oracle(dataset, clause).await;
                    for (row_id, clause_score) in clause {
                        if has_required {
                            if let Some(score) = result.get_mut(&row_id) {
                                *score += clause_score;
                            }
                        } else {
                            *result.entry(row_id).or_insert(0.0) += clause_score;
                        }
                    }
                }

                for clause in &query.must_not {
                    for row_id in independent_compound_fts_oracle(dataset, clause)
                        .await
                        .keys()
                    {
                        result.remove(row_id);
                    }
                }
                result
            }
            // This oracle scores each leaf against its own column's statistics,
            // which is exactly what BM25F does not do. combined_fields never
            // reaches the cross-column compound path.
            FtsQuery::CombinedFields(_) => {
                unreachable!("combined_fields is not a cross-column compound leaf")
            }
        }
    })
}

fn sorted_compound_fts_oracle(result: HashMap<u64, f32>) -> Vec<(u64, f32)> {
    result
        .into_iter()
        .sorted_unstable_by(|(left_row_id, left_score), (right_row_id, right_score)| {
            right_score
                .total_cmp(left_score)
                .then_with(|| left_row_id.cmp(right_row_id))
        })
        .collect()
}

fn assert_scored_rows_close(case_name: &str, actual: &[(u64, f32)], expected: &[(u64, f32)]) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "{case_name} returned a different number of rows"
    );
    for ((actual_row_id, actual_score), (expected_row_id, expected_score)) in
        actual.iter().zip(expected)
    {
        assert_eq!(
            actual_row_id, expected_row_id,
            "{case_name} returned rows in the wrong order"
        );
        let tolerance = 1.0e-5 * expected_score.abs().max(1.0);
        assert!(
            (actual_score - expected_score).abs() <= tolerance,
            "{case_name} returned score {actual_score} for row {actual_row_id}, expected {expected_score}"
        );
    }
}

async fn write_cross_column_compound_dataset() -> Dataset {
    let batch = arrow_array::record_batch!(
        (
            "title",
            Utf8,
            [
                "alpha quick brown fox",
                "alpha quick fox brown",
                "quick brown fox",
                "tie",
                "alpha blocked",
                "noise",
                "alpha quick brown",
                "tie",
                "alpha",
                "noise"
            ]
        ),
        (
            "body",
            Utf8,
            [
                "gamma",
                "gamma gamma optional",
                "gamma",
                "tiebody",
                "gamma blocked",
                "gamma optional",
                "noise",
                "tiebody",
                "optional",
                "blocked"
            ]
        ),
        ("id", Int32, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
    )
    .unwrap();
    let schema = batch.schema();
    let dataset = Dataset::write(
        RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 5,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.get_fragments().len(), 2);
    dataset
}

pub(super) fn nested_fts_batch(
    ids: Vec<u64>,
    a_values: Vec<Option<&str>>,
    b_values: Vec<Option<&str>>,
) -> RecordBatch {
    let a_values = Arc::new(StringArray::from(a_values)) as ArrayRef;
    let b_values = Arc::new(StringArray::from(b_values)) as ArrayRef;
    let struct_array = StructArray::from(vec![
        (
            Arc::new(Field::new("a", DataType::Utf8, true)),
            a_values.clone(),
        ),
        (
            Arc::new(Field::new("b", DataType::Utf8, true)),
            b_values.clone(),
        ),
    ]);
    let struct_type = struct_array.data_type().clone();
    RecordBatch::try_new(
        Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::UInt64, false),
            Field::new("s", struct_type, true),
        ])),
        vec![
            Arc::new(UInt64Array::from(ids)) as ArrayRef,
            Arc::new(struct_array) as ArrayRef,
        ],
    )
    .unwrap()
}

async fn create_restricted_match_index(dataset: &mut Dataset) {
    let params = InvertedIndexParams::default()
        .base_tokenizer("whitespace".to_owned())
        .stem(false)
        .remove_stop_words(false);
    dataset
        .create_index(&["text"], IndexType::Inverted, None, &params, true)
        .await
        .unwrap();
}

async fn restricted_match_dataset(
    fragments: &[Vec<(i32, Option<&str>)>],
    indexed_fragments: usize,
    stable_row_ids: bool,
) -> Dataset {
    assert!(!fragments.is_empty() && indexed_fragments <= fragments.len());
    let mut batches = fragments.iter().map(|rows| {
        arrow_array::record_batch!(
            (
                "id",
                Int32,
                rows.iter().map(|(id, _)| *id).collect::<Vec<_>>()
            ),
            (
                "text",
                Utf8,
                rows.iter().map(|(_, text)| *text).collect::<Vec<_>>()
            )
        )
        .unwrap()
    });
    let initial = batches.next().unwrap();
    let schema = initial.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![initial].into_iter().map(Ok), schema),
        "memory://",
        Some(WriteParams {
            enable_stable_row_ids: stable_row_ids,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    for (position, batch) in batches.enumerate() {
        if position + 1 == indexed_fragments {
            create_restricted_match_index(&mut dataset).await;
        }
        let schema = batch.schema();
        dataset
            .append(
                RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema),
                None,
            )
            .await
            .unwrap();
    }
    if indexed_fragments == fragments.len() {
        create_restricted_match_index(&mut dataset).await;
    }
    assert_eq!(dataset.get_fragments().len(), fragments.len());
    dataset
}

async fn open_dataset_with_fresh_session(uri: &str) -> Dataset {
    DatasetBuilder::from_uri(uri)
        .with_session(Arc::new(Session::new(1 << 20, 1 << 20, Default::default())))
        .load()
        .await
        .unwrap()
}

#[tokio::test]
async fn test_fts_prewarm_with_position_controls_phrase_query_cache() {
    let tmpdir = TempStrDir::default();
    let uri = tmpdir.to_owned();
    drop(tmpdir);

    let doc_col: Arc<dyn Array> = Arc::new(GenericStringArray::<i32>::from(vec![
        "lance search",
        "lance search with tail",
        "phrase query",
    ]));
    let ids = UInt64Array::from_iter_values(0..doc_col.len() as u64);
    let batch = RecordBatch::try_new(
        arrow_schema::Schema::new(vec![
            arrow_schema::Field::new("doc", doc_col.data_type().to_owned(), true),
            arrow_schema::Field::new("id", DataType::UInt64, false),
        ])
        .into(),
        vec![Arc::new(doc_col) as ArrayRef, Arc::new(ids) as ArrayRef],
    )
    .unwrap();
    let schema = batch.schema();
    let batches = RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema);
    let mut dataset = Dataset::write(batches, &uri, None).await.unwrap();
    dataset
        .create_index(
            &["doc"],
            IndexType::Inverted,
            Some("fts_idx".to_owned()),
            &InvertedIndexParams::default().with_position(true),
            true,
        )
        .await
        .unwrap();

    let dataset = open_dataset_with_fresh_session(&uri).await;
    dataset.prewarm_index("fts_idx").await.unwrap();
    let cache_entries_after_prewarm = dataset.index_cache_entry_count().await;
    let result = dataset
        .scan()
        .project(&["id"])
        .unwrap()
        .full_text_search(FullTextSearchQuery::new_query(
            PhraseQuery::new("lance search".to_owned()).into(),
        ))
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(result.num_rows(), 2);
    let cache_entries_after_query = dataset.index_cache_entry_count().await;
    assert!(
        cache_entries_after_query > cache_entries_after_prewarm,
        "phrase query should populate positions cache when prewarm skipped positions"
    );

    let dataset = open_dataset_with_fresh_session(&uri).await;
    dataset
        .prewarm_index_with_options(
            "fts_idx",
            &PrewarmOptions::Fts(FtsPrewarmOptions::new().with_position(true)),
        )
        .await
        .unwrap();
    let cache_entries_after_prewarm = dataset.index_cache_entry_count().await;
    let result = dataset
        .scan()
        .project(&["id"])
        .unwrap()
        .full_text_search(FullTextSearchQuery::new_query(
            PhraseQuery::new("lance search".to_owned()).into(),
        ))
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(result.num_rows(), 2);
    let cache_entries_after_query = dataset.index_cache_entry_count().await;
    assert_eq!(
        cache_entries_after_query, cache_entries_after_prewarm,
        "phrase query should not add cache entries after prewarming positions"
    );
}

#[tokio::test]
async fn test_prewarm_index_with_position_validation() {
    let tmpdir = TempStrDir::default();
    let uri = tmpdir.to_owned();
    drop(tmpdir);

    let doc_col: Arc<dyn Array> = Arc::new(GenericStringArray::<i32>::from(vec![
        "lance search",
        "phrase query",
    ]));
    let ids = UInt64Array::from_iter_values(0..doc_col.len() as u64);
    let batch = RecordBatch::try_new(
        arrow_schema::Schema::new(vec![
            arrow_schema::Field::new("doc", doc_col.data_type().to_owned(), true),
            arrow_schema::Field::new("id", DataType::UInt64, false),
        ])
        .into(),
        vec![Arc::new(doc_col) as ArrayRef, Arc::new(ids) as ArrayRef],
    )
    .unwrap();
    let schema = batch.schema();
    let batches = RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema);
    let mut dataset = Dataset::write(batches, &uri, None).await.unwrap();
    dataset
        .create_index(
            &["doc"],
            IndexType::Inverted,
            Some("fts_idx".to_owned()),
            &InvertedIndexParams::default().with_position(false),
            true,
        )
        .await
        .unwrap();

    let dataset = open_dataset_with_fresh_session(&uri).await;
    let err = dataset
        .prewarm_index_with_options(
            "fts_idx",
            &PrewarmOptions::Fts(FtsPrewarmOptions::new().with_position(true)),
        )
        .await
        .unwrap_err()
        .to_string();
    assert_contains!(
        err,
        "cannot prewarm positions for an inverted index that was built without positions"
    );

    let tmpdir = TempStrDir::default();
    let uri = tmpdir.to_owned();
    drop(tmpdir);

    let batch = RecordBatch::try_from_iter(vec![(
        "id",
        Arc::new(Int32Array::from(vec![1, 2, 3])) as ArrayRef,
    )])
    .unwrap();
    let schema = batch.schema();
    let batches = RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema);
    let mut dataset = Dataset::write(batches, &uri, None).await.unwrap();
    dataset
        .create_index(
            &["id"],
            IndexType::BTree,
            Some("id_idx".to_owned()),
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();

    let dataset = open_dataset_with_fresh_session(&uri).await;
    let err = dataset
        .prewarm_index_with_options("id_idx", &PrewarmOptions::Fts(FtsPrewarmOptions::default()))
        .await
        .unwrap_err()
        .to_string();
    assert_contains!(
        err,
        "FTS prewarm options are only supported for inverted indices"
    );
}

#[tokio::test]
async fn test_fts_best_effort_prewarm_result_reports_dataset_partial_residency() {
    let tmpdir = TempStrDir::default();
    let uri = tmpdir.to_owned();
    drop(tmpdir);

    let doc_col: Arc<dyn Array> = Arc::new(GenericStringArray::<i32>::from_iter_values(
        (0..4096).map(|row| format!("cache pressure token {row}")),
    ));
    let ids = UInt64Array::from_iter_values(0..doc_col.len() as u64);
    let batch = RecordBatch::try_new(
        arrow_schema::Schema::new(vec![
            arrow_schema::Field::new("doc", doc_col.data_type().to_owned(), true),
            arrow_schema::Field::new("id", DataType::UInt64, false),
        ])
        .into(),
        vec![Arc::new(doc_col) as ArrayRef, Arc::new(ids) as ArrayRef],
    )
    .unwrap();
    let schema = batch.schema();
    let batches = RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema);
    let mut dataset = Dataset::write(batches, &uri, None).await.unwrap();
    dataset
        .create_index(
            &["doc"],
            IndexType::Inverted,
            Some("fts_idx".to_owned()),
            &InvertedIndexParams::default(),
            true,
        )
        .await
        .unwrap();

    let session = Arc::new(Session::with_index_cache_backend(
        Arc::new(QuickCacheBackend::with_capacity(8 * 1024)),
        8 * 1024,
        Arc::new(lance_io::storage::StorageRegistry::default()),
    ));
    let dataset = DatasetBuilder::from_uri(&uri)
        .with_session(session)
        .load()
        .await
        .unwrap();
    let options = PrewarmOptions::Fts(FtsPrewarmOptions::default().best_effort());

    dataset
        .prewarm_index_with_options("fts_idx", &options)
        .await
        .unwrap();
    let result = dataset
        .prewarm_index_with_options_result("fts_idx", &options)
        .await
        .unwrap();

    assert!(
        !result.fully_resident,
        "tiny cache should make best-effort dataset prewarm report partial residency"
    );
    let diagnostics = result
        .diagnostics
        .expect("partial dataset prewarm should return aggregate diagnostics");
    assert!(diagnostics.partition_count > 0);
    assert!(!diagnostics.failing_segments.is_empty() || !diagnostics.failing_partitions.is_empty());
    assert!(
        diagnostics
            .failing_partitions
            .iter()
            .all(|partition| partition.segment_id.is_some()),
        "dataset aggregation should attach segment ids to partition diagnostics"
    );
}

#[derive(Debug)]
struct SingleScalarContainerCacheBackend {
    inner: QuickCacheBackend,
    scalar_container_inserts: AtomicUsize,
}

impl SingleScalarContainerCacheBackend {
    fn new(capacity: usize) -> Self {
        Self {
            inner: QuickCacheBackend::with_capacity(capacity),
            scalar_container_inserts: AtomicUsize::new(0),
        }
    }

    fn rejects_scalar_container(entry: &CacheEntry, codec: Option<&CacheCodec>) -> bool {
        // Whole-container entries are stored as Arc<dyn ScalarIndex> by custom plugin
        // paths and as StoreBoundScalarIndexCacheEntry by the default cache path.
        codec.is_none()
            && (entry.as_ref().is::<Arc<dyn ScalarIndex>>()
                || entry.as_ref().is::<Arc<StoreBoundScalarIndexCacheEntry>>())
    }
}

#[lance_derive::async_trait]
impl CacheBackend for SingleScalarContainerCacheBackend {
    async fn get(&self, key: &InternalCacheKey, codec: Option<CacheCodec>) -> Option<CacheEntry> {
        self.inner.get(key, codec).await
    }

    async fn insert(
        &self,
        key: &InternalCacheKey,
        entry: CacheEntry,
        size_bytes: usize,
        codec: Option<CacheCodec>,
    ) {
        if Self::rejects_scalar_container(&entry, codec.as_ref())
            && self
                .scalar_container_inserts
                .fetch_add(1, Ordering::Relaxed)
                > 0
        {
            return;
        }
        self.inner.insert(key, entry, size_bytes, codec).await;
    }

    async fn get_or_insert<'a>(
        &self,
        key: &InternalCacheKey,
        loader: Pin<Box<dyn Future<Output = Result<(CacheEntry, usize)>> + Send + 'a>>,
        codec: Option<CacheCodec>,
    ) -> Result<(CacheEntry, bool)> {
        if codec.is_none() {
            if let Some(entry) = self.inner.get(key, None).await {
                return Ok((entry, true));
            }
            let (entry, size_bytes) = loader.await?;
            if Self::rejects_scalar_container(&entry, None)
                && self
                    .scalar_container_inserts
                    .fetch_add(1, Ordering::Relaxed)
                    > 0
            {
                return Ok((entry, false));
            }
            self.inner
                .insert(key, entry.clone(), size_bytes, codec)
                .await;
            return Ok((entry, false));
        }
        self.inner.get_or_insert(key, loader, codec).await
    }

    async fn invalidate(&self, key: &InternalCacheKey) {
        self.inner.invalidate(key).await;
    }

    async fn clear(&self) {
        self.inner.clear().await;
    }

    async fn num_entries(&self) -> usize {
        self.inner.num_entries().await
    }

    async fn size_bytes(&self) -> usize {
        self.inner.size_bytes().await
    }

    fn approx_num_entries(&self) -> usize {
        self.inner.approx_num_entries()
    }

    fn approx_size_bytes(&self) -> usize {
        self.inner.approx_size_bytes()
    }
}

async fn two_segment_fts_dataset(uri: &str) -> Dataset {
    let schema = Arc::new(arrow_schema::Schema::new(vec![
        arrow_schema::Field::new("doc", DataType::Utf8, true),
        arrow_schema::Field::new("id", DataType::UInt64, false),
    ]));
    let make_batch = |fragment: u64| {
        RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(GenericStringArray::<i32>::from_iter_values(
                    (0..32u64).map(|row| format!("segment {fragment} token {row}")),
                )) as ArrayRef,
                Arc::new(UInt64Array::from_iter_values(
                    (0..32u64).map(|row| fragment * 32 + row),
                )) as ArrayRef,
            ],
        )
        .unwrap()
    };

    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![make_batch(0)].into_iter().map(Ok), schema.clone()),
        uri,
        None,
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &["doc"],
            IndexType::Inverted,
            Some("fts_idx".to_owned()),
            &InvertedIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    dataset
        .append(
            RecordBatchIterator::new(vec![make_batch(1)].into_iter().map(Ok), schema),
            None,
        )
        .await
        .unwrap();
    dataset
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();
    assert_eq!(
        dataset.load_indices_by_name("fts_idx").await.unwrap().len(),
        2
    );
    dataset
}

async fn open_with_single_scalar_container_cache(uri: &str) -> Dataset {
    let session = Arc::new(Session::with_index_cache_backend(
        Arc::new(SingleScalarContainerCacheBackend::new(128 * 1024 * 1024)),
        128 * 1024 * 1024,
        Arc::new(lance_io::storage::StorageRegistry::default()),
    ));
    DatasetBuilder::from_uri(uri)
        .with_session(session)
        .load()
        .await
        .unwrap()
}

#[tokio::test]
async fn test_fts_best_effort_prewarm_reports_missing_scalar_container() {
    let tmpdir = TempStrDir::default();
    let uri = tmpdir.to_owned();
    two_segment_fts_dataset(&uri).await;
    let dataset = open_with_single_scalar_container_cache(&uri).await;
    let options = PrewarmOptions::Fts(FtsPrewarmOptions::default().best_effort());

    let result = dataset
        .prewarm_index_with_options_result("fts_idx", &options)
        .await
        .unwrap();

    assert!(
        !result.fully_resident,
        "dataset prewarm must be partial when a selected segment's scalar index \
         container is not cache-resident"
    );
    let diagnostics = result
        .diagnostics
        .expect("missing scalar container should produce aggregate diagnostics");
    assert_eq!(
        diagnostics.failing_segments.len(),
        1,
        "only the rejected scalar container should be reported as missing"
    );
    assert!(
        diagnostics.failing_partitions.is_empty(),
        "a missing scalar container should not be represented as a partition failure"
    );
    let failure = &diagnostics.failing_segments[0];
    assert!(!failure.scalar_index_container_resident);
    assert!(!failure.scalar_index_container_matches_prewarmed);
}

#[tokio::test]
async fn test_fts_strict_prewarm_fails_missing_scalar_container() {
    let tmpdir = TempStrDir::default();
    let uri = tmpdir.to_owned();
    two_segment_fts_dataset(&uri).await;
    let dataset = open_with_single_scalar_container_cache(&uri).await;
    let options = PrewarmOptions::Fts(FtsPrewarmOptions::default());

    let err = dataset
        .prewarm_index_with_options_result("fts_idx", &options)
        .await
        .expect_err("strict prewarm should fail after final scalar-container audit");
    assert!(
        err.to_string().contains("resident scalar index container"),
        "strict error should describe the missing scalar container: {err}"
    );
}

/// Validates the OSS-741 contract: after FTS prewarm through a serializing
/// cache backend, FTS queries serve results without any further IO. The
/// serializing backend forces every cache hit through the new
/// `CacheCodec` impls, so this also smoke-tests the round-trip path under
/// realistic data shapes (compressed posting blocks + shared position
/// stream when positions are enabled).
#[tokio::test]
async fn test_fts_prewarm_with_serializing_backend_serves_query_with_no_io() {
    use lance_io::assert_io_eq;

    use crate::utils::test::serializing_cache::SerializingCacheBackend;

    let tmpdir = TempStrDir::default();
    let uri = tmpdir.to_owned();
    drop(tmpdir);

    let doc_col: Arc<dyn Array> = Arc::new(GenericStringArray::<i32>::from(vec![
        "lance search engine",
        "lance search with tail",
        "phrase query example",
        "search query terms",
    ]));
    let ids = UInt64Array::from_iter_values(0..doc_col.len() as u64);
    let batch = RecordBatch::try_new(
        arrow_schema::Schema::new(vec![
            arrow_schema::Field::new("doc", doc_col.data_type().to_owned(), true),
            arrow_schema::Field::new("id", DataType::UInt64, false),
        ])
        .into(),
        vec![Arc::new(doc_col) as ArrayRef, Arc::new(ids) as ArrayRef],
    )
    .unwrap();
    let schema = batch.schema();
    let batches = RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema);
    let mut dataset = Dataset::write(batches, &uri, None).await.unwrap();
    dataset
        .create_index(
            &["doc"],
            IndexType::Inverted,
            Some("fts_idx".to_owned()),
            &InvertedIndexParams::default().with_position(true),
            true,
        )
        .await
        .unwrap();

    // Re-open the dataset on a session whose cache backend serializes every
    // entry through its codec. Set a generous capacity so nothing is evicted
    // before we query.
    let backend = Arc::new(SerializingCacheBackend::new());
    let session = Arc::new(Session::with_index_cache_backend(
        backend.clone(),
        128 * 1024 * 1024,
        Arc::new(lance_io::storage::StorageRegistry::default()),
    ));
    let dataset = DatasetBuilder::from_uri(&uri)
        .with_session(session)
        .load()
        .await
        .unwrap();

    // Reset IO counters to isolate prewarm + query traffic from open/load.
    dataset.table_state.storage.as_ref().io_stats_incremental();

    dataset
        .prewarm_index_with_options(
            "fts_idx",
            &PrewarmOptions::Fts(FtsPrewarmOptions::new().with_position(true)),
        )
        .await
        .unwrap();

    // The FTS codec must have been exercised. Posting lists and positions
    // enter the serialized store; non-FTS entries (e.g. the unsized
    // `ScalarIndexCacheKey` for the index itself) legitimately fall through
    // to the in-memory passthrough — those cannot have a codec by design.
    let serialized_after_prewarm = backend.serialized_entry_count().await;
    assert!(
        serialized_after_prewarm > 0,
        "prewarm should have routed FTS entries (PostingList / Positions) through CacheCodec, \
         but the serializing store was empty"
    );

    // After prewarm, a phrase query (which exercises both posting lists and
    // positions, deserializing them from bytes via the codec) must not hit
    // disk.
    dataset.table_state.storage.as_ref().io_stats_incremental();

    // Project `_rowid` so the scan does not need to read a data column from
    // the dataset's parquet/lance files; the index path alone determines
    // whether the FTS cache is doing its job.
    let result = dataset
        .scan()
        .project(&[ROW_ID])
        .unwrap()
        .full_text_search(FullTextSearchQuery::new_query(
            PhraseQuery::new("lance search".to_owned()).into(),
        ))
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(
        result.num_rows(),
        2,
        "phrase query should still return correct results after deserialization"
    );

    let stats = dataset.table_state.storage.as_ref().io_stats_incremental();
    assert_io_eq!(
        stats,
        read_iops,
        0,
        "FTS query should not perform IO after prewarm; the serializing cache \
         backend must serve every posting list and positions entry from memory"
    );
}

/// BTree analogue of `test_fts_prewarm_with_serializing_backend_serves_query_with_no_io`:
/// after prewarming a BTree scalar index through a serializing cache backend,
/// an indexed-filter query serves results without any further IO. The
/// serializing backend forces every cache hit through the `BTreeIndexState`
/// and `FlatIndex` `CacheCodec` impls, so this also smoke-tests those
/// round-trip paths on a multi-page index.
#[tokio::test]
async fn test_btree_prewarm_with_serializing_backend_serves_query_with_no_io() {
    use lance_io::assert_io_eq;

    use crate::utils::test::serializing_cache::SerializingCacheBackend;

    let tmpdir = TempStrDir::default();
    let uri = tmpdir.to_owned();
    drop(tmpdir);

    // Enough rows to span several BTree pages (default page size is 4096) so
    // the query has to consult more than one cached `FlatIndex`.
    let num_rows = 16_384;
    let values = Int32Array::from_iter_values(0..num_rows);
    let ids = UInt64Array::from_iter_values(0..num_rows as u64);
    let batch = RecordBatch::try_new(
        arrow_schema::Schema::new(vec![
            arrow_schema::Field::new("value", DataType::Int32, false),
            arrow_schema::Field::new("id", DataType::UInt64, false),
        ])
        .into(),
        vec![Arc::new(values) as ArrayRef, Arc::new(ids) as ArrayRef],
    )
    .unwrap();
    let schema = batch.schema();
    let batches = RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema);
    let mut dataset = Dataset::write(batches, &uri, None).await.unwrap();
    dataset
        .create_index(
            &["value"],
            IndexType::BTree,
            Some("value_idx".to_owned()),
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();

    // Re-open on a session whose cache backend serializes every entry through
    // its codec, with a generous capacity so nothing is evicted before we query.
    let backend = Arc::new(SerializingCacheBackend::new());
    let session = Arc::new(Session::with_index_cache_backend(
        backend.clone(),
        128 * 1024 * 1024,
        Arc::new(lance_io::storage::StorageRegistry::default()),
    ));
    let dataset = DatasetBuilder::from_uri(&uri)
        .with_session(session)
        .load()
        .await
        .unwrap();

    // Reset IO counters to isolate prewarm + query traffic from open/load.
    dataset.table_state.storage.as_ref().io_stats_incremental();

    dataset.prewarm_index("value_idx").await.unwrap();

    // Prewarm opens the index (serializing `BTreeIndexState`) and loads every
    // page (serializing each `FlatIndex`), so the serialized store must be
    // non-empty. The unsized fallback keys cannot have a codec by design.
    let serialized_after_prewarm = backend.serialized_entry_count().await;
    assert!(
        serialized_after_prewarm > 0,
        "prewarm should have routed the BTree state and pages through CacheCodec, \
         but the serializing store was empty"
    );

    drop(dataset);
    let backend = Arc::new(backend.restart());
    assert_eq!(
        backend.l1_entry_count().await,
        0,
        "restarting must discard the in-memory L1"
    );
    assert_eq!(
        backend.serialized_entry_count().await,
        serialized_after_prewarm,
        "restarting must retain only the serialized entries"
    );
    let session = Arc::new(Session::with_index_cache_backend(
        backend,
        128 * 1024 * 1024,
        Arc::new(lance_io::storage::StorageRegistry::default()),
    ));
    let dataset = DatasetBuilder::from_uri(&uri)
        .with_session(session)
        .load()
        .await
        .unwrap();

    // After recreating the backend, an indexed-filter query must reconstruct
    // the index and every page it touches from serialized bytes, with no disk
    // IO. Project only `_rowid` so the scan does not read a data column.
    dataset.table_state.storage.as_ref().io_stats_incremental();

    let result = dataset
        .scan()
        .project(&[ROW_ID])
        .unwrap()
        .filter("value >= 100 AND value < 200")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(
        result.num_rows(),
        100,
        "indexed filter should still return correct results after deserialization"
    );

    let stats = dataset.table_state.storage.as_ref().io_stats_incremental();
    assert_io_eq!(
        stats,
        read_iops,
        0,
        "BTree filter query should not perform IO after prewarm; the serializing \
         cache backend must serve the index state and every page from memory"
    );
}

/// Bitmap analogue of `test_btree_prewarm_with_serializing_backend_serves_query_with_no_io`:
/// after prewarming a Bitmap scalar index through a serializing cache backend,
/// an indexed-filter query serves results without any further IO. The
/// serializing backend forces every cache hit through the `BitmapIndexState`
/// (top-level state) and `RowAddrTreeMap` (per-value bitmap) `CacheCodec`
/// impls, so this exercises both round-trip paths.
#[tokio::test]
async fn test_bitmap_prewarm_with_serializing_backend_serves_query_with_no_io() {
    use lance_io::assert_io_eq;

    use crate::utils::test::serializing_cache::SerializingCacheBackend;

    let tmpdir = TempStrDir::default();
    let uri = tmpdir.to_owned();
    drop(tmpdir);

    // Low-cardinality column so the index has several per-value bitmaps to
    // round-trip through the per-key codec.
    let num_rows: i32 = 8_000;
    let values = Int32Array::from_iter_values((0..num_rows).map(|i| i % 16));
    let ids = UInt64Array::from_iter_values(0..num_rows as u64);
    let batch = RecordBatch::try_new(
        arrow_schema::Schema::new(vec![
            arrow_schema::Field::new("value", DataType::Int32, false),
            arrow_schema::Field::new("id", DataType::UInt64, false),
        ])
        .into(),
        vec![Arc::new(values) as ArrayRef, Arc::new(ids) as ArrayRef],
    )
    .unwrap();
    let schema = batch.schema();
    let batches = RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema);
    let mut dataset = Dataset::write(batches, &uri, None).await.unwrap();
    dataset
        .create_index(
            &["value"],
            IndexType::Bitmap,
            Some("value_idx".to_owned()),
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();

    let backend = Arc::new(SerializingCacheBackend::new());
    let session = Arc::new(Session::with_index_cache_backend(
        backend.clone(),
        128 * 1024 * 1024,
        Arc::new(lance_io::storage::StorageRegistry::default()),
    ));
    let dataset = DatasetBuilder::from_uri(&uri)
        .with_session(session)
        .load()
        .await
        .unwrap();

    dataset.table_state.storage.as_ref().io_stats_incremental();
    dataset.prewarm_index("value_idx").await.unwrap();

    let serialized_after_prewarm = backend.serialized_entry_count().await;
    assert!(
        serialized_after_prewarm > 0,
        "prewarm should have routed the bitmap state and per-value bitmaps through \
         CacheCodec, but the serializing store was empty"
    );

    dataset.table_state.storage.as_ref().io_stats_incremental();
    let result = dataset
        .scan()
        .project(&[ROW_ID])
        .unwrap()
        .filter("value = 7")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let expected = (num_rows as usize) / 16;
    assert_eq!(
        result.num_rows(),
        expected,
        "indexed bitmap filter should return correct results after deserialization"
    );

    let stats = dataset.table_state.storage.as_ref().io_stats_incremental();
    assert_io_eq!(
        stats,
        read_iops,
        0,
        "Bitmap filter query should not perform IO after prewarm; the serializing \
         cache backend must serve the index state and every per-value bitmap from memory"
    );
}

#[rstest]
#[case::list(false)]
#[case::large_list(true)]
#[tokio::test]
async fn test_label_list_index_types(#[case] large_list: bool) {
    let test_uri = TempStrDir::default();
    let label_values = vec![
        Some(vec![Some(1), Some(2)]),
        Some(vec![Some(2)]),
        Some(vec![Some(1)]),
        Some(vec![Some(3)]),
    ];
    let labels: ArrayRef = if large_list {
        Arc::new(LargeListArray::from_iter_primitive::<Int64Type, _, _>(
            label_values,
        ))
    } else {
        Arc::new(ListArray::from_iter_primitive::<Int64Type, _, _>(
            label_values,
        ))
    };
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        ArrowField::new("labels", labels.data_type().clone(), true),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(Int32Array::from(vec![0, 1, 2, 3])), labels],
    )
    .unwrap();
    let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
    let mut dataset = Dataset::write(reader, &test_uri, None).await.unwrap();

    let expected = dataset
        .scan()
        .project(&["id"])
        .unwrap()
        .filter("array_has_any(labels, [1])")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let expected_ids = expected
        .column(0)
        .as_primitive::<Int32Type>()
        .values()
        .to_vec();
    assert_eq!(expected_ids, vec![0, 2]);

    dataset
        .create_index(
            &["labels"],
            IndexType::LabelList,
            Some("labels_idx".to_owned()),
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();

    let result = dataset
        .scan()
        .project(&["id"])
        .unwrap()
        .filter("array_has_any(labels, [1])")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let result_ids = result
        .column(0)
        .as_primitive::<Int32Type>()
        .values()
        .to_vec();
    assert_eq!(result_ids, expected_ids);

    let plan = dataset
        .scan()
        .filter("array_has_any(labels, [1])")
        .unwrap()
        .explain_plan(false)
        .await
        .unwrap();
    assert!(
        plan.contains("ScalarIndexQuery") && plan.contains("LabelList"),
        "Expected LabelList scalar index query in plan: {plan}"
    );
}

/// DataFusion types the literal list as Int64 and casts a narrower integer column to
/// match, which must not stop the LabelList index from answering. Literals outside the
/// item range must keep falling back to a scan instead of matching NULL items.
#[tokio::test]
async fn test_label_list_index_on_int32_items() {
    let test_uri = TempStrDir::default();
    let labels = ListArray::from_iter_primitive::<Int32Type, _, _>(vec![
        Some(vec![Some(1), Some(2)]),
        Some(vec![Some(3)]),
        Some(vec![Some(2), Some(3)]),
        None,
        Some(vec![None, Some(1)]),
    ]);
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        ArrowField::new("labels", labels.data_type().clone(), true),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![0, 1, 2, 3, 4])),
            Arc::new(labels),
        ],
    )
    .unwrap();
    let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
    let mut dataset = Dataset::write(reader, &test_uri, None).await.unwrap();
    dataset
        .create_index(
            &["labels"],
            IndexType::LabelList,
            Some("labels_idx".to_owned()),
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();

    for (filter, expected_ids, uses_index) in [
        ("array_has(labels, 2)", vec![0, 2], true),
        ("array_has_any(labels, [1, 3])", vec![0, 1, 2, 4], true),
        ("array_has_all(labels, [2, 3])", vec![2], true),
        ("array_has(labels, 3000000000)", vec![], false),
        ("array_has_any(labels, [3, 3000000000])", vec![1, 2], false),
        ("array_has_all(labels, [1, 3000000000])", vec![], false),
    ] {
        let mut scanner = dataset.scan();
        scanner.project(&["id"]).unwrap().filter(filter).unwrap();
        let batch = scanner.try_into_batch().await.unwrap();
        let mut ids = batch
            .column(0)
            .as_primitive::<Int32Type>()
            .values()
            .to_vec();
        ids.sort_unstable();
        assert_eq!(ids, expected_ids, "{filter}");

        let plan = scanner.explain_plan(false).await.unwrap();
        assert_eq!(
            plan.contains("ScalarIndexQuery") && plan.contains("LabelList"),
            uses_index,
            "{filter}: {plan}"
        );
    }
}

#[tokio::test]
async fn test_nested_index_sibling_projection() {
    let nested = StructArray::from(vec![
        (
            Arc::new(Field::new("x", DataType::Int32, true)),
            Arc::new(Int32Array::from(vec![1, 2, 1, 2])) as ArrayRef,
        ),
        (
            Arc::new(Field::new("text", DataType::Utf8, true)),
            Arc::new(StringArray::from(vec!["one", "two", "three", "four"])) as ArrayRef,
        ),
    ]);
    let batch = RecordBatch::try_from_iter([
        (
            "id",
            Arc::new(Int32Array::from(vec![0, 1, 2, 3])) as ArrayRef,
        ),
        ("s", Arc::new(nested) as ArrayRef),
    ])
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &["s.x"],
            IndexType::BTree,
            None,
            &ScalarIndexParams::default(),
            false,
        )
        .await
        .unwrap();
    let mut scan = dataset.scan();
    scan.project(&["s.text"])
        .unwrap()
        .filter("s.x = 1 AND id > 0")
        .unwrap();
    let plan = scan.explain_plan(false).await.unwrap();
    assert!(
        plan.contains("ScalarIndexQuery") && plan.contains("projection=[id]"),
        "{plan}"
    );
    let result = scan.try_into_batch().await.unwrap();
    assert_eq!(result.num_rows(), 1);
    assert_eq!(result.column(0).as_string::<i32>().value(0), "three");
}

#[tokio::test]
async fn test_projected_ngram_recheck_is_materialized_once() {
    let batch = RecordBatch::try_from_iter([
        (
            "id",
            Arc::new(Int32Array::from_iter_values(0..64)) as ArrayRef,
        ),
        (
            "text",
            Arc::new(StringArray::from_iter_values(
                (0..64).map(|i| format!("needle {i}")),
            )) as ArrayRef,
        ),
    ])
    .unwrap();
    let dir = TempStrDir::default();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        &dir,
        Some(WriteParams {
            max_rows_per_file: 32,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &["text"],
            IndexType::NGram,
            None,
            &ScalarIndexParams::default(),
            false,
        )
        .await
        .unwrap();
    let mut scan = dataset.scan();
    scan.project(&["id", "text"])
        .unwrap()
        .filter("contains(text, 'needle') AND id > 0")
        .unwrap();
    let plan = scan.explain_plan(false).await.unwrap();
    assert!(
        plan.contains("ScalarIndexQuery") && plan.contains("projection=[id, text]"),
        "{plan}"
    );
    assert!(!plan.contains("Take:"), "{plan}");
    let result = scan.try_into_batch().await.unwrap();
    assert_eq!(result.num_rows(), 63);
}

#[tokio::test]
async fn test_label_list_refine_projection_with_partial_coverage() {
    let batch = |start: i32| {
        let labels = ListArray::from_iter_primitive::<Int32Type, _, _>([
            Some(vec![Some(7)]),
            Some(vec![Some(9)]),
            Some(vec![Some(7)]),
        ]);
        let batch = RecordBatch::try_from_iter([
            (
                "id",
                Arc::new(Int32Array::from_iter_values(start..start + 3)) as ArrayRef,
            ),
            ("labels", Arc::new(labels) as ArrayRef),
        ])
        .unwrap();
        let schema = batch.schema();
        RecordBatchIterator::new([Ok(batch)], schema)
    };
    let dir = TempStrDir::default();
    let mut dataset = Dataset::write(batch(0), &dir, None).await.unwrap();
    dataset
        .create_index(
            &["labels"],
            IndexType::LabelList,
            None,
            &ScalarIndexParams::default(),
            false,
        )
        .await
        .unwrap();
    dataset.append(batch(3), None).await.unwrap();

    let mut scan = dataset.scan();
    scan.project(&["id"])
        .unwrap()
        .filter("array_has(labels, 7) AND id > 0")
        .unwrap();
    let plan = scan.explain_plan(false).await.unwrap();
    assert!(
        plan.contains("LabelList") && plan.contains("projection=[id], num_fragments=2"),
        "{plan}"
    );
    let result = scan.try_into_batch().await.unwrap();
    let mut ids = result["id"].as_primitive::<Int32Type>().values().to_vec();
    ids.sort_unstable();
    assert_eq!(ids, [2, 3, 5]);
}

/// LabelList analogue: after prewarming, an `array_has_any` query against a
/// `LabelList` index serves results without any further IO. Exercises the
/// `LabelListIndexState` codec (which embeds the inner bitmap state and the
/// list-nulls bitmap) plus the same per-value bitmap codec.
#[tokio::test]
async fn test_label_list_prewarm_with_serializing_backend_serves_query_with_no_io() {
    use lance_io::assert_io_eq;

    use crate::utils::test::serializing_cache::SerializingCacheBackend;

    let tmpdir = TempStrDir::default();
    let uri = tmpdir.to_owned();
    drop(tmpdir);

    use crate::utils::test::{DatagenExt, FragmentCount, FragmentRowCount};

    let mut dataset = gen_batch()
        .col(
            "labels",
            lance_datagen::array::rand_list_any(
                lance_datagen::array::cycle::<arrow::datatypes::Int64Type>(vec![1, 2, 3, 4, 5]),
                false,
            ),
        )
        .into_dataset(&uri, FragmentCount::from(2), FragmentRowCount::from(2000))
        .await
        .unwrap();
    dataset
        .create_index(
            &["labels"],
            IndexType::LabelList,
            Some("labels_idx".to_owned()),
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    let expected = dataset
        .scan()
        .project(&[ROW_ID])
        .unwrap()
        .filter("array_has_any(labels, [3])")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap()
        .num_rows();
    assert!(
        expected > 0,
        "test dataset must contain at least one row whose labels include 3"
    );

    let backend = Arc::new(SerializingCacheBackend::new());
    let session = Arc::new(Session::with_index_cache_backend(
        backend.clone(),
        128 * 1024 * 1024,
        Arc::new(lance_io::storage::StorageRegistry::default()),
    ));
    let dataset = DatasetBuilder::from_uri(&uri)
        .with_session(session)
        .load()
        .await
        .unwrap();

    dataset.table_state.storage.as_ref().io_stats_incremental();
    dataset.prewarm_index("labels_idx").await.unwrap();

    let serialized_after_prewarm = backend.serialized_entry_count().await;
    assert!(
        serialized_after_prewarm > 0,
        "prewarm should have routed the label-list state and per-value bitmaps through \
         CacheCodec, but the serializing store was empty"
    );

    dataset.table_state.storage.as_ref().io_stats_incremental();
    let result = dataset
        .scan()
        .project(&[ROW_ID])
        .unwrap()
        .filter("array_has_any(labels, [3])")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(
        result.num_rows(),
        expected,
        "indexed label-list filter should return correct results after deserialization"
    );

    let stats = dataset.table_state.storage.as_ref().io_stats_incremental();
    assert_io_eq!(
        stats,
        read_iops,
        0,
        "LabelList filter query should not perform IO after prewarm; the serializing \
         cache backend must serve the index state and every per-value bitmap from memory"
    );
}

fn json_batch(values: Vec<&str>) -> RecordBatch {
    let mut metadata = HashMap::new();
    metadata.insert(
        ARROW_EXT_NAME_KEY.to_string(),
        ARROW_JSON_EXT_NAME.to_string(),
    );
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("json", DataType::Utf8, false).with_metadata(metadata),
    ]));
    RecordBatch::try_new(schema, vec![Arc::new(StringArray::from(values))]).unwrap()
}

async fn json_btree_dataset(initial_values: Vec<&str>, path: &str) -> Dataset {
    let initial = json_batch(initial_values);
    let initial_schema = initial.schema();
    let reader = RecordBatchIterator::new([Ok(initial)], initial_schema);
    let mut dataset = Dataset::write(reader, "memory://", None).await.unwrap();
    let params = ScalarIndexParams::new("json".to_string()).with_params(&serde_json::json!({
        "target_index_type": "btree",
        "path": path,
    }));
    dataset
        .create_index(
            &["json"],
            IndexType::Scalar,
            Some("json_idx".to_string()),
            &params,
            false,
        )
        .await
        .unwrap();
    dataset
}

#[tokio::test]
async fn test_compaction_preserves_recorded_json_type() {
    let mut dataset = json_btree_dataset(vec![r#"{"val": 1}"#, r#"{"val": 2}"#], "val").await;
    let appended = json_batch(vec![r#"{"val": 3}"#, r#"{"val": 4}"#]);
    dataset
        .append(
            RecordBatchIterator::new([Ok(appended.clone())], appended.schema()),
            None,
        )
        .await
        .unwrap();
    assert_eq!(dataset.get_fragments().len(), 2);
    dataset
        .optimize_indices(&OptimizeOptions::default())
        .await
        .unwrap();
    let mut indices = dataset.load_indices_by_name("json_idx").await.unwrap();
    let old_segment = indices[0].clone();
    let old_id = old_segment.uuid;
    let mut details: lance_index::pb::JsonIndexDetails =
        indices[0].index_details.as_ref().unwrap().to_msg().unwrap();
    details.target_data_type = lance_index::pb::JsonTargetDataType::Int64 as i32;
    let details = prost_types::Any::from_msg(&details).unwrap();
    indices[0].index_details = Some(Arc::new(details.clone()));
    let transaction = Transaction::new(
        dataset.manifest.version,
        Operation::CreateIndex {
            new_indices: indices,
            removed_indices: vec![old_segment],
        },
        None,
    );
    dataset
        .apply_commit(transaction, &Default::default(), &Default::default())
        .await
        .unwrap();
    crate::dataset::optimize::compact_files(
        &mut dataset,
        crate::dataset::optimize::CompactionOptions::default(),
        None,
    )
    .await
    .unwrap();
    assert_eq!(dataset.get_fragments().len(), 1);
    let indices = dataset.load_indices_by_name("json_idx").await.unwrap();
    assert_eq!(indices[0].index_details.as_deref(), Some(&details));
    assert_ne!(indices[0].uuid, old_id);
    for indexed in [false, true] {
        let mut scan = dataset.scan();
        scan.use_scalar_index(indexed)
            .filter("json_get_int(json, 'val') >= 2")
            .unwrap();
        assert_eq!(scan.try_into_batch().await.unwrap().num_rows(), 3);
    }
}

#[tokio::test]
async fn test_json_btree_index_statistics() {
    let dataset = json_btree_dataset(
        vec![r#"{"val": 1000}"#, r#"{"val": 2000}"#, r#"{"val": 3000}"#],
        "val",
    )
    .await;

    let stats: serde_json::Value =
        serde_json::from_str(&dataset.index_statistics("json_idx").await.unwrap()).unwrap();

    assert_eq!(stats["name"], "json_idx");
    assert_eq!(stats["num_indices"], 1);
    assert_eq!(stats["num_indexed_rows"], 3);
    assert_eq!(stats["num_unindexed_rows"], 0);
    assert_eq!(stats["indices"][0]["min"], "1000");
    assert_eq!(stats["indices"][0]["max"], "3000");
}

#[tokio::test]
async fn test_json_btree_infers_types_across_fragments() {
    use lance_index::pb::{JsonIndexDetails, JsonTargetDataType};

    let batch = json_batch(vec![
        r#"{"absent": null}"#,
        "{}",
        r#"{"number": null}"#,
        r#"{"number": 8, "absent": null}"#,
        r#"{"number": 3}"#,
        r#"{"number": 8}"#,
    ]);
    let schema = batch.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 2,
            enable_stable_row_ids: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.get_fragments().len(), 3);

    for (path, expected_type) in [
        ("absent", JsonTargetDataType::Utf8),
        ("number", JsonTargetDataType::Int64),
    ] {
        let params = ScalarIndexParams::new("json".to_string()).with_params(&serde_json::json!({
            "target_index_type": "btree",
            "path": path,
        }));
        let name = format!("json_{path}");
        dataset
            .create_index(
                &["json"],
                IndexType::Scalar,
                Some(name.clone()),
                &params,
                false,
            )
            .await
            .unwrap();
        let indices = dataset.load_indices_by_name(&name).await.unwrap();
        let details: JsonIndexDetails =
            indices[0].index_details.as_ref().unwrap().to_msg().unwrap();
        assert_eq!(details.target_data_type, expected_type as i32);
    }

    for (path, predicate, expected_ids) in [
        (
            "absent",
            "json_get_string(json, 'absent') IS NULL",
            &[0, 1, 2, 3, 4, 5][..],
        ),
        ("number", "json_get_int(json, 'number') = 8", &[3, 5][..]),
        (
            "number",
            "json_get_int(json, 'number') >= 3 AND json_get_int(json, 'number') < 8",
            &[4][..],
        ),
    ] {
        for indexed in [true, false] {
            let mut scan = dataset.scan();
            scan.with_row_id()
                .filter(predicate)
                .unwrap()
                .use_scalar_index(indexed);
            if indexed {
                let plan = scan.explain_plan(false).await.unwrap();
                assert!(plan.contains(&format!("@json_{path}(")), "{plan}");
            }
            let rows = scan.try_into_batch().await.unwrap();
            let mut ids = rows[ROW_ID].as_primitive::<UInt64Type>().values().to_vec();
            ids.sort_unstable();
            assert_eq!(ids, expected_ids, "{predicate}, indexed={indexed}");
        }
    }
}

/// A JSON-wrapped ngram target always needs a recheck. On legacy (V1) datasets
/// the legacy scanner rechecks by re-materializing the index expression via
/// `JsonQuery::to_expr`, so a filtered contains-scan must plan instead of
/// panicking, and the recheck must drop the ngram false positive.
#[rstest]
#[case::legacy(LanceFileVersion::Legacy)]
#[case::stable(LanceFileVersion::Stable)]
#[tokio::test]
async fn test_json_ngram_recheck_scan(#[case] data_storage_version: LanceFileVersion) {
    let test_uri = TempStrDir::default();
    let batch = json_batch(vec![
        r#"{"tag": "unique-bravo"}"#,
        r#"{"tag": "alpha-charlie"}"#,
        // Holds every trigram of "bravo" but not the word, so only the
        // recheck removes it.
        r#"{"tag": "brazil ravioli avocado"}"#,
    ]);
    let schema = batch.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        &test_uri,
        Some(WriteParams {
            data_storage_version: Some(data_storage_version),
            max_rows_per_file: 1,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let params = ScalarIndexParams::new("json".to_string()).with_params(&serde_json::json!({
        "target_index_type": "ngram",
        "path": "tag",
    }));
    dataset
        .create_index(
            &["json"],
            IndexType::Scalar,
            Some("json_ngram_idx".to_string()),
            &params,
            false,
        )
        .await
        .unwrap();

    let result = dataset
        .scan()
        .filter("contains(json_get_string(json, 'tag'), 'bravo')")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(result.num_rows(), 1);
    assert!(
        result["json"]
            .as_string::<i32>()
            .value(0)
            .contains("unique-bravo")
    );
}

/// The indexed scan must agree with a scan that ignores the index for the same
/// predicate. The expected ids are literal because the full scan is only a
/// second check, not the source of truth.
async fn json_filter_ids(dataset: &Dataset, filter: &str, use_scalar_index: bool) -> Vec<u64> {
    let mut scanner = dataset.scan();
    scanner
        .filter(filter)
        .unwrap()
        .project(&["id"])
        .unwrap()
        .use_scalar_index(use_scalar_index);
    let batch = scanner.try_into_batch().await.unwrap();
    let mut ids = batch["id"].as_primitive::<UInt64Type>().values().to_vec();
    ids.sort_unstable();
    ids
}

/// A typed accessor may only use a JSON index whose target type it produces.
/// The index stores keys of that one type, while accessors coerce values
/// (`json_get_int` rounds nonintegral numbers, `json_get_string` renders numbers
/// as text), so a mismatched accessor would answer a different question. This
/// fixture also checks that an inexact index still accelerates when the types
/// match, and that the legacy recheck evaluates the original predicate instead
/// of an accessor reconstructed from the index expression.
///
/// `record_target_type = false` removes the type from the two BTree targets'
/// details without touching their files, which is the state a writer that
/// predates the field left behind. The whole matrix must behave identically:
/// the planner recovers the type from the target's persisted metadata.
#[rstest]
#[case::legacy_recorded(LanceFileVersion::Legacy, true)]
#[case::legacy_recovered(LanceFileVersion::Legacy, false)]
#[case::stable_recorded(LanceFileVersion::Stable, true)]
#[case::stable_recovered(LanceFileVersion::Stable, false)]
#[tokio::test]
async fn test_json_typed_index_routing_and_recheck(
    #[case] data_storage_version: LanceFileVersion,
    #[case] record_target_type: bool,
) {
    let test_uri = TempStrDir::default();
    let mut metadata = HashMap::new();
    metadata.insert(
        ARROW_EXT_NAME_KEY.to_string(),
        ARROW_JSON_EXT_NAME.to_string(),
    );
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::UInt64, false),
        ArrowField::new("json", DataType::Utf8, false).with_metadata(metadata),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(UInt64Array::from_iter_values(0..6)),
            Arc::new(StringArray::from(vec![
                // `json_get_int` makes "many" null, but `json_get_string` does not.
                r#"{"p":"many","n":1.5,"m":10,"tag":"alpha-charlie"}"#,
                // Both explicit null and a missing path are null for every accessor.
                r#"{"p":null,"n":null,"m":null,"tag":"alpha-charlie"}"#,
                r#"{"p":"7","n":2.5,"m":20,"tag":"unique-bravo"}"#,
                // Ngram false positive that the recheck must drop.
                r#"{"p":"7","n":2.0,"m":30,"tag":"brazil ravioli avocado"}"#,
                r#"{"n":3.0,"tag":"alpha-charlie"}"#,
                // Only the exact typed-null leaf keeps this row: its tag does
                // contain "bravo", but the ngram index cannot supply `p`.
                r#"{"p":"many","n":4.0,"m":40,"tag":"bravo-tango"}"#,
            ])),
        ],
    )
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        &test_uri,
        Some(WriteParams {
            data_storage_version: Some(data_storage_version),
            max_rows_per_file: 1,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    for (name, params) in [
        (
            "json_p_idx",
            ScalarIndexParams::new("json".to_string()).with_params(&serde_json::json!({
                "target_index_type": "btree",
                "target_data_type": "Utf8",
                "path": "p",
            })),
        ),
        (
            "json_n_idx",
            ScalarIndexParams::new("json".to_string()).with_params(&serde_json::json!({
                "target_index_type": "btree",
                "target_data_type": "Float64",
                "path": "n",
            })),
        ),
        (
            "json_m_zonemap_idx",
            ScalarIndexParams::new("json".to_string()).with_params(&serde_json::json!({
                "target_index_type": "zonemap",
                "target_data_type": "Int64",
                // Without a null bitmap the zone map is inexact for nulls and
                // must recheck, which is what distinguishes the original
                // `json_get_int` predicate from the string fallback.
                "target_index_parameters": serde_json::to_string(&serde_json::json!({
                    "rows_per_zone": 1,
                    "store_null_bitmap": false,
                })).unwrap(),
                "path": "m",
            })),
        ),
        (
            "json_tag_ngram_idx",
            ScalarIndexParams::new("json".to_string()).with_params(&serde_json::json!({
                "target_index_type": "ngram",
                "path": "tag",
            })),
        ),
    ] {
        dataset
            .create_index(
                &["json"],
                IndexType::Scalar,
                Some(name.to_string()),
                &params,
                false,
            )
            .await
            .unwrap();
    }

    if !record_target_type {
        for name in ["json_p_idx", "json_n_idx"] {
            json_recovery::forget_json_index_target_type(&mut dataset, name).await;
        }
    }

    for (filter, expected_ids, used_index, unused_indexes, legacy_recheck_accessor) in [
        (
            "json_get_int(json, 'p') IS NULL",
            vec![0, 1, 4, 5],
            None,
            &["json_p_idx"][..],
            None,
        ),
        (
            // The accessor type matches the recorded Utf8 target, so this one
            // must still use the index.
            "json_get_string(json, 'p') IS NULL",
            vec![1, 4],
            Some("json_p_idx"),
            &[][..],
            None,
        ),
        (
            // With one OR side unindexable, the whole OR must fall back to a
            // scan instead of intersecting candidate sets from different
            // value domains.
            "json_get_int(json, 'p') IS NULL OR contains(json_get_string(json, 'tag'), 'bravo')",
            vec![0, 1, 2, 4, 5],
            None,
            &["json_p_idx"][..],
            None,
        ),
        (
            // The ngram branch is inexact, so the legacy scan rechecks. Row 5
            // is only in the tag candidate set; the rejected `p` index must
            // not remove it before the full predicate decides.
            "json_get_int(json, 'p') IS NULL AND contains(json_get_string(json, 'tag'), 'bravo')",
            vec![5],
            Some("json_tag_ngram_idx"),
            &["json_p_idx"][..],
            None,
        ),
        (
            // `json_get_int` rounds 1.5 to 2, while the Float64 index stores
            // 1.5. Routing this to the index either misses row 0 or fails on
            // the mismatched comparison type.
            "json_get_int(json, 'n') = 2",
            vec![0, 3],
            None,
            &["json_n_idx"][..],
            None,
        ),
        (
            // Matching Float64 accessor and target: the index must answer.
            "json_get_float(json, 'n') = 2.0",
            vec![3],
            Some("json_n_idx"),
            &[][..],
            None,
        ),
        (
            // Matching Int64 accessor and target, but an inexact zone map.
            // The legacy recheck must use the original `json_get_int`, not
            // the `json_get_string` fallback `JsonQuery::to_expr` produces
            // for a null predicate.
            "json_get_int(json, 'm') IS NULL",
            vec![1, 4],
            Some("json_m_zonemap_idx"),
            &[][..],
            Some("json_get_int"),
        ),
    ] {
        let actual = json_filter_ids(&dataset, filter, true).await;
        assert_eq!(actual, expected_ids, "indexed scan: {filter}");
        let full = json_filter_ids(&dataset, filter, false).await;
        assert_eq!(full, expected_ids, "full-scan oracle: {filter}");

        let plan = dataset
            .scan()
            .filter(filter)
            .unwrap()
            .explain_plan(false)
            .await
            .unwrap();
        if let Some(index) = used_index {
            assert!(plan.contains(index), "expected {index} in plan: {plan}");
        }
        for index in unused_indexes {
            assert!(
                !plan.contains(index),
                "expected {index} to be rejected in plan: {plan}"
            );
        }
        if data_storage_version == LanceFileVersion::Legacy
            && let Some(accessor) = legacy_recheck_accessor
        {
            let recheck = format!("FilterExec: {accessor}");
            assert!(
                plan.contains(&recheck),
                "legacy recheck must use the original {accessor}: {plan}"
            );
            assert!(
                !plan.contains("FilterExec: json_get_string"),
                "legacy recheck must not use the string fallback: {plan}"
            );
        }
    }
}

#[rstest]
#[case::merge(false)]
#[case::append_rebuild(true)]
#[tokio::test]
async fn test_optimize_json_btree_index(#[case] append_rebuild: bool) {
    let mut dataset = json_btree_dataset(vec![r#"{"val": 1000}"#], "val").await;

    for values in [
        vec![r#"{"val": null}"#, r#"{"val": 2000}"#],
        vec![r#"{"other": 1}"#, r#"{"val": 3000}"#],
    ] {
        let batch = json_batch(values);
        let schema = batch.schema();
        dataset
            .append(RecordBatchIterator::new([Ok(batch)], schema), None)
            .await
            .unwrap();
    }

    let options = if append_rebuild {
        OptimizeOptions::append()
    } else {
        OptimizeOptions::default()
    };
    dataset.optimize_indices(&options).await.unwrap();

    let indexed_fragments = dataset
        .load_indices_by_name("json_idx")
        .await
        .unwrap()
        .iter()
        .flat_map(|index| index.fragment_bitmap.as_ref().unwrap().iter())
        .collect::<HashSet<_>>();
    assert_eq!(indexed_fragments, HashSet::from([0, 1, 2]));

    let result = dataset
        .scan()
        .filter("json_get_int(json, 'val') >= 2000")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(result.num_rows(), 2);

    // Without stable row ids a row id and a row address coincide, so the
    // segments keep the pre-migration version older builds can read.
    for index in dataset.load_indices_by_name("json_idx").await.unwrap() {
        assert_eq!(
            index.index_version,
            lance_index::scalar::json::JSON_ROW_ID_DOMAIN_VERSION as i32
        );
    }
}

fn json_val_batch(values: std::ops::Range<i64>) -> RecordBatch {
    let docs = values
        .map(|val| format!(r#"{{"val": {val}}}"#))
        .collect::<Vec<_>>();
    json_batch(docs.iter().map(String::as_str).collect())
}

/// 12 rows over 3 fragments with stable row ids, so row ids and row addresses
/// differ from the second fragment on.
async fn stable_row_id_json_dataset(uri: &str) -> Dataset {
    let batch = json_val_batch(0..12);
    let schema = batch.schema();
    Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        uri,
        Some(WriteParams {
            max_rows_per_file: 4,
            enable_stable_row_ids: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap()
}

fn json_index_params(target_index_type: &str) -> ScalarIndexParams {
    JsonIndexParameters::new("val", ScalarIndexParams::new(target_index_type.to_string())).into()
}

/// Asserts the JSON index answers `json_get_int(json, 'val') = {val}` for each
/// of `vals` exactly like a scan that ignores it.
async fn assert_json_index_matches_scan(dataset: &Dataset, vals: &[i64]) {
    for val in vals {
        let predicate = format!("json_get_int(json, 'val') = {val}");
        let indexed = dataset
            .scan()
            .filter(&predicate)
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        let mut baseline_scan = dataset.scan();
        baseline_scan.use_scalar_index(false);
        let baseline = baseline_scan
            .filter(&predicate)
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(indexed, baseline, "{predicate}");
    }
}

/// On a stable-row-id dataset a JSON index over a BTree stores row addresses,
/// and keeps doing so through a delete, an append, and an optimize that updates
/// the one existing segment in place. That update must filter the old segment's
/// data by fragment: a row-id filter would treat every address past the first
/// fragment as a deleted row and drop it.
#[tokio::test]
async fn test_json_btree_row_addr_domain_with_stable_row_ids() {
    let mut dataset = stable_row_id_json_dataset("memory://").await;
    dataset
        .create_index(
            &["json"],
            IndexType::Scalar,
            Some("json_idx".to_string()),
            &json_index_params("btree"),
            false,
        )
        .await
        .unwrap();
    let segments = dataset.load_indices_by_name("json_idx").await.unwrap();
    assert_eq!(segments.len(), 1);
    assert_eq!(
        segments[0].index_version,
        lance_index::scalar::json::JSON_ROW_ADDR_DOMAIN_VERSION as i32
    );
    assert!(segments[0].results_are_row_addrs());

    dataset
        .delete("json_get_int(json, 'val') = 5")
        .await
        .unwrap();
    let appended = json_val_batch(12..16);
    let schema = appended.schema();
    dataset
        .append(RecordBatchIterator::new([Ok(appended)], schema), None)
        .await
        .unwrap();
    dataset
        .optimize_indices(&OptimizeOptions::default())
        .await
        .unwrap();

    let segments = dataset.load_indices_by_name("json_idx").await.unwrap();
    assert_eq!(segments.len(), 1, "{segments:?}");
    assert!(segments[0].results_are_row_addrs());
    assert_json_index_matches_scan(&dataset, &[1, 5, 6, 9, 14]).await;
}

/// A JSON segment written before `JSON_ROW_ADDR_DOMAIN_VERSION` is version 0.
/// Optimizing must rebuild it rather than leave it beside (or merge it with)
/// version-1 data, even in append mode, which selects no segment to merge.
///
/// For a BTree target the legacy segment stores row ids. For a ZoneMap target
/// it already stores row addresses, but its version 0 wrapper is classified as
/// row ids, so leaving it beside a fresh version 1 segment would mix domains.
#[rstest]
#[case::btree("btree")]
#[case::zonemap("zonemap")]
#[tokio::test]
async fn test_optimize_rebuilds_legacy_json_segment_with_stable_row_ids(
    #[case] target_index_type: &str,
) {
    use lance_table::format::IndexMetadata;
    use prost::Message;

    let mut dataset = stable_row_id_json_dataset("memory://").await;
    let segment = dataset
        .create_index_builder(
            &["json"],
            IndexType::Scalar,
            &json_index_params(target_index_type),
        )
        .name("json_idx".to_string())
        .execute_uncommitted()
        .await
        .unwrap();
    assert!(segment.results_are_row_addrs());

    // A legacy segment differs from a fresh one only in its versions: the target
    // loads in whichever domain its recorded version names.
    let mut details = lance_index::pb::JsonIndexDetails::decode(
        segment.index_details.as_ref().unwrap().value.as_slice(),
    )
    .unwrap();
    details.target_index_version = None;
    let legacy_segment = IndexMetadata {
        index_version: lance_index::scalar::json::JSON_ROW_ID_DOMAIN_VERSION as i32,
        index_details: Some(Arc::new(prost_types::Any::from_msg(&details).unwrap())),
        ..segment
    };
    assert!(!legacy_segment.results_are_row_addrs());
    dataset
        .commit_existing_index_segments("json_idx", "json", vec![legacy_segment])
        .await
        .unwrap();

    let appended = json_val_batch(12..16);
    let schema = appended.schema();
    dataset
        .append(RecordBatchIterator::new([Ok(appended)], schema), None)
        .await
        .unwrap();
    dataset
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();

    let segments = dataset.load_indices_by_name("json_idx").await.unwrap();
    assert_eq!(segments.len(), 1, "{segments:?}");
    assert!(segments[0].results_are_row_addrs());
    assert_json_index_matches_scan(&dataset, &[1, 6, 9, 14]).await;
}

#[tokio::test]
async fn test_optimize_append_json_btree_preserves_float_type() {
    let mut dataset = json_btree_dataset(vec![r#"{"val": 1.5}"#], "val").await;
    let appended = json_batch(vec![r#"{"val": 2}"#]);
    let schema = appended.schema();
    dataset
        .append(RecordBatchIterator::new([Ok(appended)], schema), None)
        .await
        .unwrap();
    dataset
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();

    let predicate = "json_get_float(json, 'val') = 2.0";
    let indexed = dataset
        .scan()
        .filter(predicate)
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let mut baseline_scan = dataset.scan();
    baseline_scan.use_scalar_index(false);
    let baseline = baseline_scan
        .filter(predicate)
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();

    assert_eq!(baseline.num_rows(), 1);
    assert_eq!(indexed.num_rows(), baseline.num_rows());
}

/// The typed JSONPath functions are evaluated, not routed to a JSON index, and agree
/// with the unindexed scan.
#[tokio::test]
async fn test_json_extract_typed_filters_ignore_json_index() {
    let dataset = json_btree_dataset(
        vec![
            r#"{"val": 1, "user": {"name": "a", "score": 1.5, "ok": true}}"#,
            r#"{"val": 2, "user": {"name": "b", "score": 2.5, "ok": false}}"#,
            r#"{"val": 3, "user": {"name": "c"}}"#,
            r#"{"val": 4}"#,
        ],
        "val",
    )
    .await;

    for (predicate, expected) in [
        ("json_extract_int(json, '$.val') >= 3", 2),
        ("json_extract_string(json, '$.user.name') = 'b'", 1),
        ("json_extract_float(json, '$.user.score') > 2", 1),
        ("json_extract_bool(json, '$.user.ok')", 1),
        ("json_extract_string(json, '$.user.missing') IS NULL", 4),
    ] {
        let mut scan = dataset.scan();
        scan.filter(predicate).unwrap();
        let plan = scan.explain_plan(false).await.unwrap();
        assert!(!plan.contains("ScalarIndexQuery"), "{predicate}: {plan}");
        let batch = scan.try_into_batch().await.unwrap();
        assert_eq!(batch.num_rows(), expected, "{predicate}");
    }
}

/// A JSON-wrapped zonemap answers in row addresses, which differ from stable
/// row ids past fragment 0, so the wrapper must report its target's domain.
#[tokio::test]
async fn test_json_zonemap_index_with_stable_row_ids() {
    let mut dataset = stable_row_id_json_dataset("memory://").await;
    dataset
        .create_index(
            &["json"],
            IndexType::Scalar,
            None,
            &json_index_params("zonemap"),
            false,
        )
        .await
        .unwrap();

    let mut scan = dataset.scan();
    scan.filter("json_get_int(json, 'val') >= 6").unwrap();
    let plan = scan.explain_plan(false).await.unwrap();
    assert!(plan.contains("ScalarIndexQuery"), "{plan}");
    let indexed = scan.try_into_batch().await.unwrap();
    assert_eq!(indexed.num_rows(), 6);
}

/// A JSON index stores decoded keys. Test both the physical plan and the result
/// of comparing the original serialized text, including rows outside the index.
/// Regression test for https://github.com/lance-format/lance/issues/8806.
#[tokio::test]
async fn test_json_extract_matches_unindexed_results() {
    let batch = json_batch(vec![
        r#"{"payload":{"commits":[{"sha":"ab"},{"sha":"other"}]},"user":{"age":2},"user.age":9,"b":true,"f":2.0}"#,
        r#"{"payload":{"commits":[{"sha":"ab!"}]},"user":{"age":10},"user.age":2,"b":false,"f":2}"#,
        r#"{"payload":{"commits":[{"sha":null}]},"user":{"age":null},"b":null}"#,
        r#"{"payload":{"commits":[]}}"#,
    ]);
    let schema = batch.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        "memory://",
        Some(WriteParams {
            enable_stable_row_ids: true,
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    for (path, index) in [
        ("$.payload.commits[0].sha", "sha_idx"),
        ("$.user.age", "age_idx"),
        ("$.b", "bool_idx"),
        ("$.f", "float_idx"),
    ] {
        let params = ScalarIndexParams::new("json".to_string()).with_params(&serde_json::json!({
            "target_index_type": "btree",
            "path": path,
        }));
        dataset
            .create_index(
                &["json"],
                IndexType::Scalar,
                Some(index.into()),
                &params,
                false,
            )
            .await
            .unwrap();
    }
    // The unindexed fragment also contains a numeric string on the indexed integer path.
    let tail = json_batch(vec![
        r#"{"payload":{"commits":[{"sha":"ab"}]},"user":{"age":"2"},"b":true}"#,
    ]);
    dataset
        .append(
            RecordBatchIterator::new([Ok(tail.clone())], tail.schema()),
            None,
        )
        .await
        .unwrap();

    let sha = "json_extract(json, '$.payload.commits[0].sha')";
    let age = "json_extract(json, '$.user.age')";
    let flag = "json_extract(json, '$.b')";
    let float = "json_extract(json, '$.f')";
    for (predicate, index, expected_ids) in [
        (format!(r#"{sha} = '"ab"'"#), Some("sha_idx"), vec![0, 4]),
        // Four elements keep this as an IN expression after DataFusion simplification.
        (
            format!(r#"{sha} IN ('"ab"', '"ab!"', '"x"', '"y"')"#),
            Some("sha_idx"),
            vec![0, 1, 4],
        ),
        (format!("{age} = '2'"), Some("age_idx"), vec![0]),
        // JSON whitespace decodes to the same value but does not match its serialized text.
        (format!("{age} = ' 2'"), None, vec![]),
        (format!("{flag} = 'true'"), Some("bool_idx"), vec![0, 4]),
        // A closing quote sorts after '!', reversing the decoded string order.
        (format!(r#"{sha} < '"ab"'"#), None, vec![1]),
        (
            format!(r#"{sha} BETWEEN '"ab!"' AND '"ab"'"#),
            None,
            vec![0, 1, 4],
        ),
        (format!("{age} > '10'"), None, vec![0, 2]),
        // JSON null serializes as 'null'; the missing path yields SQL NULL.
        (format!("{age} = 'null'"), None, vec![2]),
        (format!("{age} IS NULL"), None, vec![3]),
        (format!("NOT ({age} = '2')"), None, vec![1, 2, 4]),
        (
            format!("NOT ({age} = '2' OR {flag} = 'true')"),
            None,
            vec![1, 2],
        ),
        (
            format!("{age} NOT IN ('2', '10', '20', '30')"),
            None,
            vec![2, 4],
        ),
        // Wrong JSON type for the index, including a match in the unindexed fragment.
        (format!(r#"{age} = '"2"'"#), None, vec![4]),
        (
            format!(r#"{age} IN ('2', '"2"', '10', '20')"#),
            None,
            vec![0, 1, 4],
        ),
        // One Float64 key represents both serialized spellings.
        (format!("{float} = '2.0'"), None, vec![0]),
        (format!("{float} = '2'"), None, vec![1]),
        (
            "json_get_int(json, 'user.age') = 2".to_owned(),
            None,
            vec![1],
        ),
    ] {
        for indexed in [false, true] {
            let mut scan = dataset.scan();
            scan.with_row_id()
                .use_scalar_index(indexed)
                .filter(&predicate)
                .unwrap();
            let plan = scan.explain_plan(false).await.unwrap();
            if let Some(expected) = index.filter(|_| indexed) {
                assert!(plan.contains(expected), "{predicate}: {plan}");
            } else {
                assert!(!plan.contains("ScalarIndexQuery"), "{predicate}: {plan}");
            }
            let rows = scan.try_into_batch().await.unwrap();
            let mut ids = rows[ROW_ID].as_primitive::<UInt64Type>().values().to_vec();
            ids.sort_unstable();
            assert_eq!(ids, expected_ids, "{predicate}, indexed={indexed}");
        }
    }
}

/// Regression test for https://github.com/lance-format/lance/issues/9257.
#[tokio::test]
async fn test_nested_json_path_typed_accessor_matches_unindexed_results() {
    let path = "$.user.age";
    let dataset = json_btree_dataset(
        vec![r#"{"user": {"age": 30}}"#, r#"{"user": {"age": 40}}"#],
        path,
    )
    .await;
    let predicate = format!("json_get_int(json, '{path}') = 30");

    let indexed = dataset
        .scan()
        .filter(&predicate)
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let mut baseline_scan = dataset.scan();
    baseline_scan.use_scalar_index(false);
    let baseline = baseline_scan
        .filter(&predicate)
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();

    assert_eq!(baseline.num_rows(), 0);
    assert_eq!(indexed.num_rows(), baseline.num_rows());
}

async fn prepare_json_dataset() -> (Dataset, String) {
    let text_col = Arc::new(StringArray::from(vec![
        r#"{
          "Title": "HarryPotter Chapter One",
          "Content": "Mr. and Mrs. Dursley, of number four, Privet Drive, were proud to say...",
          "Author": "J.K. Rowling",
          "Price": 128,
          "Language": ["english", "chinese"]
      }"#,
        r#"{
         "Title": "Fairy Talest",
         "Content": "Once upon a time, on a bitterly cold New Year's Eve, a little girl...",
         "Author": "ANDERSEN",
         "Price": 50,
         "Language": ["english", "chinese"]
      }"#,
    ]));
    let json_col = "json_field".to_string();

    // Prepare dataset
    let mut metadata = HashMap::new();
    metadata.insert(
        ARROW_EXT_NAME_KEY.to_string(),
        ARROW_JSON_EXT_NAME.to_string(),
    );
    let batch = RecordBatch::try_new(
        arrow_schema::Schema::new(vec![
            Field::new(&json_col, DataType::Utf8, false).with_metadata(metadata),
        ])
        .into(),
        vec![text_col.clone()],
    )
    .unwrap();
    let schema = batch.schema();
    let stream = RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema);
    let dataset = Dataset::write(stream, "memory://test/table", None)
        .await
        .unwrap();

    (dataset, json_col)
}

#[tokio::test]
async fn test_json_inverted_fuzziness_query() {
    let (mut dataset, json_col) = prepare_json_dataset().await;

    // Create inverted index for json col
    dataset
        .create_index(
            &[&json_col],
            IndexType::Inverted,
            None,
            &InvertedIndexParams::default().lance_tokenizer("json".to_string()),
            true,
        )
        .await
        .unwrap();

    // Match query with fuzziness
    let query = FullTextSearchQuery {
        query: FtsQuery::Match(
            MatchQuery::new("Content,str,Dursley".to_string()).with_column(Some(json_col.clone())),
        ),
        limit: None,
        wand_factor: None,
    };
    let batch = dataset
        .scan()
        .full_text_search(query)
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(1, batch.num_rows());

    let query = FullTextSearchQuery {
        query: FtsQuery::Match(
            MatchQuery::new("Content,str,Bursley".to_string()).with_column(Some(json_col.clone())),
        ),
        limit: None,
        wand_factor: None,
    };
    let batch = dataset
        .scan()
        .full_text_search(query)
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(0, batch.num_rows());

    let query = FullTextSearchQuery {
        query: FtsQuery::Match(
            MatchQuery::new("Content,str,Bursley".to_string())
                .with_column(Some(json_col.clone()))
                .with_fuzziness(Some(1)),
        ),
        limit: None,
        wand_factor: None,
    };
    let batch = dataset
        .scan()
        .full_text_search(query)
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(1, batch.num_rows());

    let query = FullTextSearchQuery {
        query: FtsQuery::Match(
            MatchQuery::new("Content,str,ABursley".to_string())
                .with_column(Some(json_col.clone()))
                .with_fuzziness(Some(1)),
        ),
        limit: None,
        wand_factor: None,
    };
    let batch = dataset
        .scan()
        .full_text_search(query)
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(0, batch.num_rows());

    let query = FullTextSearchQuery {
        query: FtsQuery::Match(
            MatchQuery::new("Content,str,ABursley".to_string())
                .with_column(Some(json_col.clone()))
                .with_fuzziness(Some(2)),
        ),
        limit: None,
        wand_factor: None,
    };
    let batch = dataset
        .scan()
        .full_text_search(query)
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(1, batch.num_rows());

    let query = FullTextSearchQuery {
        query: FtsQuery::Match(
            MatchQuery::new("Dontent,str,Bursley".to_string())
                .with_column(Some(json_col.clone()))
                .with_fuzziness(Some(2)),
        ),
        limit: None,
        wand_factor: None,
    };
    let batch = dataset
        .scan()
        .full_text_search(query)
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(0, batch.num_rows());
}

#[tokio::test]
async fn test_json_inverted_match_query() {
    let (mut dataset, json_col) = prepare_json_dataset().await;

    // Create inverted index for json col, with max token len 10 and enable stemming,
    // lower case, and remove stop words
    dataset
        .create_index(
            &[&json_col],
            IndexType::Inverted,
            None,
            &InvertedIndexParams::default()
                .lance_tokenizer("json".to_string())
                .max_token_length(Some(10))
                .stem(true)
                .lower_case(true)
                .remove_stop_words(true),
            true,
        )
        .await
        .unwrap();

    // Match query with token length exceed max token length
    let query = FullTextSearchQuery {
        query: FtsQuery::Match(
            MatchQuery::new("Title,str,harrypotter".to_string())
                .with_column(Some(json_col.clone())),
        ),
        limit: None,
        wand_factor: None,
    };
    let batch = dataset
        .scan()
        .full_text_search(query)
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(0, batch.num_rows());

    // Match query with stemming
    let query = FullTextSearchQuery {
        query: FtsQuery::Match(
            MatchQuery::new("Content,str,onc".to_string()).with_column(Some(json_col.clone())),
        ),
        limit: None,
        wand_factor: None,
    };
    let batch = dataset
        .scan()
        .full_text_search(query)
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(1, batch.num_rows());

    // Match query with lower case
    let query = FullTextSearchQuery {
        query: FtsQuery::Match(
            MatchQuery::new("Content,str,DURSLEY".to_string()).with_column(Some(json_col.clone())),
        ),
        limit: None,
        wand_factor: None,
    };
    let batch = dataset
        .scan()
        .full_text_search(query)
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(1, batch.num_rows());

    // Match query with stop word
    let query = FullTextSearchQuery {
        query: FtsQuery::Match(
            MatchQuery::new("Content,str,and".to_string()).with_column(Some(json_col.clone())),
        ),
        limit: None,
        wand_factor: None,
    };
    let batch = dataset
        .scan()
        .full_text_search(query)
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(0, batch.num_rows());
}

#[tokio::test]
async fn test_json_inverted_flat_match_query() {
    let (mut dataset, json_col) = prepare_json_dataset().await;

    // Create inverted index for json col
    dataset
        .create_index(
            &[&json_col],
            IndexType::Inverted,
            None,
            &InvertedIndexParams::default()
                .lance_tokenizer("json".to_string())
                .stem(false),
            true,
        )
        .await
        .unwrap();

    // Append data
    let text_col = Arc::new(StringArray::from(vec![
        r#"{
          "Title": "HarryPotter Chapter Two",
          "Content": "Nearly ten years had passed since the Dursleys had woken up...",
          "Author": "J.K. Rowling",
          "Price": 128,
          "Language": ["english", "chinese"]
        }"#,
    ]));

    let mut metadata = HashMap::new();
    metadata.insert(
        ARROW_EXT_NAME_KEY.to_string(),
        ARROW_JSON_EXT_NAME.to_string(),
    );
    let batch = RecordBatch::try_new(
        arrow_schema::Schema::new(vec![
            Field::new(&json_col, DataType::Utf8, false).with_metadata(metadata),
        ])
        .into(),
        vec![text_col.clone()],
    )
    .unwrap();
    let schema = batch.schema();
    let stream = RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema);
    dataset.append(stream, None).await.unwrap();

    // Test match query
    let query = FullTextSearchQuery {
        query: FtsQuery::Match(
            MatchQuery::new("Title,str,harrypotter".to_string())
                .with_column(Some(json_col.clone())),
        ),
        limit: None,
        wand_factor: None,
    };
    let batch = dataset
        .scan()
        .full_text_search(query)
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(2, batch.num_rows());
}

/// An index created with no rows to train on must still tokenize the column as
/// JSON, for the rows it has not indexed yet and for those `optimize_indices` adds.
#[rstest]
#[case::empty_table(true)]
#[case::untrained(false)]
#[tokio::test]
async fn test_json_inverted_created_without_training_rows(#[case] empty_table: bool) {
    let batch = json_batch(vec![
        r#"{"title":"red fox"}"#,
        r#"{"title":"blue bird"}"#,
        r#"{"title":"grey fox"}"#,
        r#"{"body":"fox"}"#,
    ]);
    let schema = batch.schema();
    let initial = if empty_table {
        batch.slice(0, 0)
    } else {
        batch.clone()
    };
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(initial)], schema.clone()),
        "memory://",
        None,
    )
    .await
    .unwrap();

    dataset
        .create_index_builder(
            &["json"],
            IndexType::Inverted,
            &InvertedIndexParams::default(),
        )
        .name("json_idx".into())
        .train(empty_table)
        .await
        .unwrap();
    if empty_table {
        dataset
            .append(RecordBatchIterator::new([Ok(batch)], schema), None)
            .await
            .unwrap();
    }

    for is_optimized in [false, true] {
        if is_optimized {
            dataset
                .optimize_indices(&OptimizeOptions::default())
                .await
                .unwrap();
        }
        let unindexed = dataset.unindexed_fragments("json_idx").await.unwrap();
        assert_eq!(unindexed.is_empty(), is_optimized);

        let query = MatchQuery::new("title,str,fox".into()).with_column(Some("json".into()));
        let hits = dataset
            .scan()
            .with_row_id()
            .full_text_search(FullTextSearchQuery::new_query(FtsQuery::Match(query)))
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        let mut ids = hits[ROW_ID].as_primitive::<UInt64Type>().values().to_vec();
        ids.sort_unstable();
        assert_eq!(ids, [0, 2], "is_optimized={is_optimized}");
    }
}

#[tokio::test]
async fn test_json_inverted_segment_merge() {
    let batch = json_batch(vec![
        r#"{"title":"red fox"}"#,
        r#"{"title":"fox red"}"#,
        r#"{"title":"red fox jumps"}"#,
        r#"{"body":"red fox"}"#,
    ]);
    let schema = batch.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        "memory://",
        Some(WriteParams {
            enable_stable_row_ids: true,
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let params = InvertedIndexParams::default()
        .lance_tokenizer("json".into())
        .with_position(true);
    let mut segments = Vec::new();
    for fragment in [0, 1] {
        let mut builder = dataset
            .create_index_builder(&["json"], IndexType::Inverted, &params)
            .name("json_idx".into())
            .fragments(vec![fragment]);
        segments.push(builder.execute_uncommitted().await.unwrap());
    }
    let merged = dataset
        .merge_existing_index_segments(segments)
        .await
        .unwrap();
    dataset
        .commit_existing_index_segments("json_idx", "json", vec![merged])
        .await
        .unwrap();

    let query = PhraseQuery::new("title,str,red fox".into()).with_column(Some("json".into()));
    let hits = dataset
        .scan()
        .with_row_id()
        .full_text_search(FullTextSearchQuery::new_query(FtsQuery::Phrase(query)))
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let mut ids = hits[ROW_ID].as_primitive::<UInt64Type>().values().to_vec();
    ids.sort_unstable();
    assert_eq!(ids, [0, 2]);
}

#[tokio::test]
async fn test_json_inverted_phrase_query() {
    // Prepare json dataset
    let (mut dataset, json_col) = prepare_json_dataset().await;

    // Create inverted index for json col
    dataset
        .create_index(
            &[&json_col],
            IndexType::Inverted,
            None,
            &InvertedIndexParams::default()
                .lance_tokenizer("json".to_string())
                .stem(false)
                .with_position(true),
            true,
        )
        .await
        .unwrap();

    // Test phrase query
    let query = FullTextSearchQuery {
        query: FtsQuery::Phrase(
            PhraseQuery::new("Title,str,harrypotter one chapter".to_string())
                .with_column(Some(json_col.clone())),
        ),
        limit: None,
        wand_factor: None,
    };
    let batch = dataset
        .scan()
        .full_text_search(query)
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(0, batch.num_rows());

    let query = FullTextSearchQuery {
        query: FtsQuery::Phrase(
            PhraseQuery::new("Title,str,harrypotter chapter one".to_string())
                .with_column(Some(json_col.clone())),
        ),
        limit: None,
        wand_factor: None,
    };
    let batch = dataset
        .scan()
        .full_text_search(query)
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(1, batch.num_rows());
}

#[tokio::test]
async fn test_json_inverted_multimatch_query() {
    // Prepare json dataset
    let (mut dataset, json_col) = prepare_json_dataset().await;

    // Create inverted index for json col
    dataset
        .create_index(
            &[&json_col],
            IndexType::Inverted,
            None,
            &InvertedIndexParams::default()
                .lance_tokenizer("json".to_string())
                .stem(false),
            true,
        )
        .await
        .unwrap();

    // Test multi match query
    let query = FullTextSearchQuery {
        query: FtsQuery::MultiMatch(MultiMatchQuery {
            match_queries: vec![
                MatchQuery::new("Title,str,harrypotter".to_string())
                    .with_column(Some(json_col.clone())),
                MatchQuery::new("Language,str,english".to_string())
                    .with_column(Some(json_col.clone())),
            ],
        }),
        limit: None,
        wand_factor: None,
    };
    let batch = dataset
        .scan()
        .full_text_search(query)
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(2, batch.num_rows());
}

#[tokio::test]
async fn test_json_inverted_boolean_query() {
    // Prepare json dataset
    let (mut dataset, json_col) = prepare_json_dataset().await;

    // Create inverted index for json col
    dataset
        .create_index(
            &[&json_col],
            IndexType::Inverted,
            None,
            &InvertedIndexParams::default()
                .lance_tokenizer("json".to_string())
                .stem(false),
            true,
        )
        .await
        .unwrap();

    // Test boolean query
    let query = FullTextSearchQuery {
        query: FtsQuery::Boolean(BooleanQuery {
            should: vec![],
            must: vec![
                FtsQuery::Match(
                    MatchQuery::new("Language,str,english".to_string())
                        .with_column(Some(json_col.clone())),
                ),
                FtsQuery::Match(
                    MatchQuery::new("Title,str,harrypotter".to_string())
                        .with_column(Some(json_col.clone())),
                ),
            ],
            must_not: vec![],
        }),
        limit: None,
        wand_factor: None,
    };
    let batch = dataset
        .scan()
        .full_text_search(query)
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(1, batch.num_rows());
}

/// A negated filter answered by the index on a legacy-storage dataset with
/// stable row ids, restricted to one fragment: the index's block list spans
/// every fragment, so it is longer than the scanned fragment.
#[tokio::test]
async fn test_not_equal_filter_on_fragment_subset_legacy_stable_row_ids() {
    let reader = gen_batch()
        .col("c", array::cycle::<UInt64Type>(vec![0, 1]))
        .into_reader_rows(RowCount::from(100), BatchCount::from(1));
    let mut dataset = Dataset::write(
        reader,
        "memory://",
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::Legacy),
            enable_stable_row_ids: true,
            max_rows_per_file: 10,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &["c"],
            IndexType::BTree,
            None,
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();

    let mut scan = dataset.scan();
    scan.with_fragments(vec![dataset.get_fragment(0).unwrap().metadata().clone()])
        .filter("c != 0")
        .unwrap();
    let plan = scan.explain_plan(false).await.unwrap();
    assert_contains!(&plan, "MaterializeIndex");
    assert_eq!(scan.try_into_batch().await.unwrap().num_rows(), 5);
}

#[tokio::test]
async fn test_index_take_batch_size() -> Result<()> {
    use tempfile::tempdir;
    let temp_dir = tempdir()?;

    let dataset_path = temp_dir.path().join("ints_dataset");
    let values: Vec<i32> = (0..1024).collect();
    let array = Int32Array::from(values);
    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "ints",
        DataType::Int32,
        false,
    )]));
    let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(array)])?;
    let write_params = WriteParams {
        mode: WriteMode::Create,
        max_rows_per_file: 100,
        ..Default::default()
    };
    let batch_reader = RecordBatchIterator::new(vec![Ok(batch)], schema.clone());
    Dataset::write(
        batch_reader,
        dataset_path.to_str().unwrap(),
        Some(write_params),
    )
    .await?;
    let mut dataset = Dataset::open(dataset_path.to_str().unwrap()).await?;
    dataset
        .create_index(
            &["ints"],
            IndexType::Scalar,
            None,
            &ScalarIndexParams::default(),
            false,
        )
        .await?;

    let mut scanner = dataset.scan();
    scanner.batch_size(50).filter("ints > 0")?.with_row_id();
    let batches: Vec<RecordBatch> = scanner.try_into_stream().await?.try_collect().await?;
    let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
    assert_eq!(1023, total_rows);
    assert_eq!(21, batches.len());

    let mut scanner = dataset.scan();
    scanner
        .batch_size(50)
        .filter("ints > 0")?
        .limit(Some(1024), None)?
        .with_row_id();
    let batches: Vec<RecordBatch> = scanner.try_into_stream().await?.try_collect().await?;
    let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
    assert_eq!(1023, total_rows);
    assert_eq!(21, batches.len());

    let dataset_path2 = temp_dir.path().join("strings_dataset");
    let strings: Vec<String> = (0..1024).map(|i| format!("string-{}", i)).collect();
    let string_array = StringArray::from(strings);
    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "strings",
        DataType::Utf8,
        false,
    )]));
    let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(string_array)])?;
    let write_params = WriteParams {
        mode: WriteMode::Create,
        max_rows_per_file: 100,
        ..Default::default()
    };
    let batch_reader = RecordBatchIterator::new(vec![Ok(batch)], schema.clone());
    Dataset::write(
        batch_reader,
        dataset_path2.to_str().unwrap(),
        Some(write_params),
    )
    .await?;
    let mut dataset2 = Dataset::open(dataset_path2.to_str().unwrap()).await?;
    dataset2
        .create_index(
            &["strings"],
            IndexType::Scalar,
            None,
            &ScalarIndexParams::default(),
            false,
        )
        .await?;

    let mut scanner = dataset2.scan();
    scanner
        .batch_size(50)
        .filter("contains(strings, 'ing')")?
        .limit(Some(1024), None)?
        .with_row_id();
    let batches: Vec<RecordBatch> = scanner.try_into_stream().await?.try_collect().await?;
    let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
    assert_eq!(1024, total_rows);
    assert_eq!(21, batches.len());

    Ok(())
}

#[tokio::test]
async fn test_auto_infer_lance_tokenizer() {
    let (mut dataset, json_col) = prepare_json_dataset().await;

    // Create inverted index for json col. Expect auto-infer 'json' for lance tokenizer.
    dataset
        .create_index(
            &[&json_col],
            IndexType::Inverted,
            None,
            &InvertedIndexParams::default(),
            true,
        )
        .await
        .unwrap();

    // Match query succeed only when lance tokenizer is 'json'
    let query = FullTextSearchQuery {
        query: FtsQuery::Match(
            MatchQuery::new("Content,str,once".to_string()).with_column(Some(json_col.clone())),
        ),
        limit: None,
        wand_factor: None,
    };
    let batch = dataset
        .scan()
        .full_text_search(query)
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(1, batch.num_rows());
}

#[tokio::test]
async fn test_index_inherits_dataset_file_version() {
    // Test that index files use the same format version as the dataset
    let test_uri = TempStrDir::default();

    let dimension = 16;
    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "embeddings",
        DataType::FixedSizeList(
            Arc::new(ArrowField::new("item", DataType::Float32, true)),
            dimension,
        ),
        false,
    )]));

    let float_arr = generate_random_array(512 * dimension as usize);
    let vectors = Arc::new(
        <arrow_array::FixedSizeListArray as FixedSizeListArrayExt>::try_new_from_values(
            float_arr, dimension,
        )
        .unwrap(),
    );
    let batches = vec![RecordBatch::try_new(schema.clone(), vec![vectors.clone()]).unwrap()];

    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema.clone());

    // Create dataset with V2_1 file version
    let dataset_version = LanceFileVersion::V2_1;
    let mut dataset = Dataset::write(
        reader,
        &test_uri,
        Some(WriteParams {
            data_storage_version: Some(dataset_version),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    // Create a vector index
    let params = VectorIndexParams::ivf_pq(10, 8, 2, MetricType::L2, 50);
    let index_meta = dataset
        .create_index(&["embeddings"], IndexType::Vector, None, &params, true)
        .await
        .unwrap();

    // Get the index directory
    let index_dir = dataset.indices_dir().join(index_meta.uuid.to_string());

    // Open the index file and check its version
    let index_path = index_dir.clone().join("index.idx");
    let scheduler = ScanScheduler::new(
        dataset.table_state.storage.clone(),
        SchedulerConfig::max_bandwidth(&dataset.table_state.storage),
    );

    let file_handle = scheduler
        .open_file(&index_path, &CachedFileSize::unknown())
        .await
        .unwrap();

    let index_reader = FileReader::try_open(
        file_handle,
        None,
        Arc::default(),
        &LanceCache::no_cache(),
        FileReaderOptions::default(),
    )
    .await
    .unwrap();

    // Verify that the index file uses the same version as the dataset
    assert_eq!(
        index_reader.metadata().version(),
        dataset_version.resolve(),
        "Index file should use the same format version as the dataset"
    );

    // Also check the auxiliary file if it exists
    let aux_path = index_dir.clone().join("auxiliary.idx");
    if dataset
        .table_state
        .storage
        .exists(&aux_path)
        .await
        .unwrap_or(false)
    {
        let aux_handle = scheduler
            .open_file(&aux_path, &CachedFileSize::unknown())
            .await
            .unwrap();

        let aux_reader = FileReader::try_open(
            aux_handle,
            None,
            Arc::default(),
            &LanceCache::no_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();

        assert_eq!(
            aux_reader.metadata().version(),
            dataset_version.resolve(),
            "Auxiliary index file should use the same format version as the dataset"
        );
    }
}

#[tokio::test]
async fn test_legacy_dataset_uses_v2_0_for_indexes() {
    // Test that datasets with legacy format still use V2_0 for indexes (not legacy)
    let test_uri = TempStrDir::default();

    let dimension = 16;
    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "embeddings",
        DataType::FixedSizeList(
            Arc::new(ArrowField::new("item", DataType::Float32, true)),
            dimension,
        ),
        false,
    )]));

    let float_arr = generate_random_array(512 * dimension as usize);
    let vectors = Arc::new(
        <arrow_array::FixedSizeListArray as FixedSizeListArrayExt>::try_new_from_values(
            float_arr, dimension,
        )
        .unwrap(),
    );
    let batches = vec![RecordBatch::try_new(schema.clone(), vec![vectors.clone()]).unwrap()];

    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema.clone());

    // Create dataset with legacy file version
    let mut dataset = Dataset::write(
        reader,
        &test_uri,
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::Legacy),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    // Create a vector index
    let params = VectorIndexParams::ivf_pq(10, 8, 2, MetricType::L2, 50);
    let index_meta = dataset
        .create_index(&["embeddings"], IndexType::Vector, None, &params, true)
        .await
        .unwrap();

    // Get the index directory
    let index_dir = dataset.indices_dir().join(index_meta.uuid.to_string());

    // Open the index file and check its version
    let index_path = index_dir.clone().join("index.idx");
    let scheduler = ScanScheduler::new(
        dataset.table_state.storage.clone(),
        SchedulerConfig::max_bandwidth(&dataset.table_state.storage),
    );

    let file_handle = scheduler
        .open_file(&index_path, &CachedFileSize::unknown())
        .await
        .unwrap();

    let index_reader = FileReader::try_open(
        file_handle,
        None,
        Arc::default(),
        &LanceCache::no_cache(),
        FileReaderOptions::default(),
    )
    .await
    .unwrap();

    // Verify that the index file uses V2_0 (not legacy)
    assert_eq!(
        index_reader.metadata().version(),
        ConcreteFileVersion::V2_0,
        "Index files should never use legacy format, even for legacy datasets"
    );
}

#[tokio::test]
async fn test_manifest_read_recovers_from_stale_size() {
    // A cached `ManifestLocation.size` can lag the real object: a reader may pick
    // up a size from a stale listing/hint while another writer is committing
    // concurrently. Reading the manifest (or its index section) with that stale
    // size must not fail with a spurious "file size is too small" error. The
    // reader should drop the cached size, fetch the true size, and succeed.
    use crate::session::Session;
    use lance_table::io::commit::ManifestLocation;
    use lance_table::io::manifest::read_manifest_indexes;

    let test_uri = TempStrDir::default();
    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "id",
        DataType::Int32,
        false,
    )]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(Int32Array::from((0..100).collect::<Vec<i32>>()))],
    )
    .unwrap();
    let reader = RecordBatchIterator::new(vec![Ok(batch)], schema.clone());

    let mut dataset = Dataset::write(reader, &test_uri, None).await.unwrap();
    dataset
        .create_index(
            &["id"],
            IndexType::BTree,
            Some("id_idx".to_string()),
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();

    let real_location = dataset.manifest_location().clone();
    assert!(real_location.size.is_some());

    // A deliberately-too-small size stands in for a stale cached size. Without the
    // retry, both reads below decode a bogus footer offset and fail with
    // "file size is too small".
    let stale_location = ManifestLocation {
        size: Some(1),
        ..real_location.clone()
    };

    let session = Session::default();
    let manifest = Dataset::load_manifest(
        dataset.table_state.storage.as_ref(),
        &stale_location,
        test_uri.as_ref(),
        &session,
    )
    .await
    .expect("load_manifest should recover from a stale manifest size");
    assert_eq!(manifest.version, real_location.version);

    let indices = read_manifest_indexes(
        dataset.table_state.storage.as_ref(),
        &stale_location,
        &manifest,
    )
    .await
    .expect("read_manifest_indexes should recover from a stale manifest size");
    assert_eq!(indices.len(), 1);
    assert_eq!(indices[0].name, "id_idx");

    // Long enough for a footer, but what ends there is not one: this is not a damaged file.
    let short_location = ManifestLocation {
        size: real_location.size.map(|size| size - 1),
        ..real_location.clone()
    };
    let manifest = Dataset::load_manifest(
        dataset.table_state.storage.as_ref(),
        &short_location,
        test_uri.as_ref(),
        &session,
    )
    .await
    .expect("load_manifest should recover from a stale manifest size");
    assert_eq!(manifest.version, real_location.version);
}

#[rstest]
#[case::btree("btree", Some(2))]
#[case::bitmap("bitmap", None)]
#[tokio::test]
async fn test_load_scalar_segment_params(#[case] index_type: &str, #[case] zone_size: Option<u64>) {
    let test_uri = TempStrDir::default();
    let batch = arrow_array::record_batch!(
        (
            "value",
            Int32,
            [Some(1), None, Some(3), Some(2), None, Some(4)]
        ),
        ("payload", Int32, [10, 20, 30, 40, 50, 60])
    )
    .unwrap();
    let reader = RecordBatchIterator::new([Ok(batch.clone())], batch.schema());
    let mut dataset = Dataset::write(
        reader,
        &test_uri,
        Some(WriteParams {
            max_rows_per_file: 3,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.fragments().len(), 2);

    let mut params = ScalarIndexParams::new(index_type.to_string());
    if zone_size.is_some() {
        params = params.with_params(&BTreeParameters {
            zone_size,
            ..Default::default()
        });
    }
    dataset
        .create_index(&["value"], IndexType::Scalar, None, &params, false)
        .await
        .unwrap();
    drop(dataset);

    let mut dataset = Dataset::open(test_uri.as_str()).await.unwrap();
    let indices = dataset.load_indices().await.unwrap();
    let recovered = load_scalar_segment_params(&dataset, &indices[0])
        .await
        .unwrap();
    assert_eq!(recovered.index_type, index_type);
    if let Some(zone_size) = zone_size {
        let recovered_btree: BTreeParameters =
            serde_json::from_str(recovered.params.as_deref().unwrap()).unwrap();
        assert_eq!(recovered_btree.zone_size, Some(zone_size));
    } else {
        assert_eq!(recovered.params, None);
    }
    let opened = dataset
        .open_scalar_index("value", &indices[0].uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    assert_eq!(recovered, opened.derive_index_params().unwrap());

    let mut covered = indices[0].clone();
    let payload_id = dataset.schema().field_id("payload").unwrap();
    covered.fields.push(payload_id);
    covered.covering_fields.push(payload_id);
    assert_eq!(
        load_scalar_segment_params(&dataset, &covered)
            .await
            .unwrap(),
        recovered
    );

    dataset
        .create_index(&["value"], IndexType::Scalar, None, &recovered, true)
        .await
        .unwrap();
    let result = dataset
        .scan()
        .filter("value = 3 OR value IS NULL")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(result.num_rows(), 3);
    assert_eq!(result["value"].null_count(), 2);
}

#[rstest]
#[case::no_key(vec![], false, "one keyed field")]
#[case::multiple_keys(vec![0, 1], false, "one keyed field")]
#[case::vector(vec![0], true, "vector index")]
#[tokio::test]
async fn test_load_scalar_segment_params_rejects_invalid_metadata(
    #[case] fields: Vec<i32>,
    #[case] is_vector: bool,
    #[case] message: &str,
) {
    let batch =
        arrow_array::record_batch!(("value", Int32, [1, 2]), ("other", Int32, [3, 4])).unwrap();
    let reader = RecordBatchIterator::new([Ok(batch.clone())], batch.schema());
    let mut dataset = Dataset::write(reader, "memory://", None).await.unwrap();
    let mut segment = dataset
        .create_index(
            &["value"],
            IndexType::Bitmap,
            None,
            &ScalarIndexParams::new("bitmap".to_string()),
            false,
        )
        .await
        .unwrap();
    segment.fields = fields;
    if is_vector {
        segment.index_details = Some(Arc::new(
            prost_types::Any::from_msg(&VectorIndexDetails::default()).unwrap(),
        ));
    }
    let error = load_scalar_segment_params(&dataset, &segment)
        .await
        .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }));
    assert_contains!(error.to_string(), message);
}

/// Both parameter loaders must match the fully opened segment's params,
/// including `custom_stop_words`, without populating the index cache.
#[rstest]
#[case::row(DocumentGranularity::Row, InvertedListFormatVersion::V2)]
#[case::list_element_v2(DocumentGranularity::ListElement, InvertedListFormatVersion::V2)]
#[case::list_element_v3(DocumentGranularity::ListElement, InvertedListFormatVersion::V3)]
#[tokio::test]
async fn test_load_segment_params_full_fidelity(
    #[case] granularity: DocumentGranularity,
    #[case] format_version: InvertedListFormatVersion,
) {
    let mut text = GenericListBuilder::<i32, _>::new(GenericStringBuilder::<i32>::new());
    text.values().append_value("the quick brown fox");
    text.values().append_null();
    text.append(true);
    text.append(false);
    text.append(true);
    text.values().append_value("lazy dogs sleep");
    text.append(true);
    let batch =
        RecordBatch::try_from_iter([("text", Arc::new(text.finish()) as ArrayRef)]).unwrap();
    let schema = batch.schema();
    let stream = RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema);
    let mut dataset = Dataset::write(
        stream,
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.fragments().len(), 2);

    let params = InvertedIndexParams::default()
        .custom_stop_words(Some(vec!["quick".to_string()]))
        .document_granularity(granularity)
        .format_version(format_version);
    dataset
        .create_index(&["text"], IndexType::Inverted, None, &params, true)
        .await
        .unwrap();

    let segments = crate::index::scalar::load_segments(&dataset, "text", granularity)
        .await
        .unwrap()
        .expect("FTS index segments");
    dataset.session().index_cache.clear().await;
    let cache_entries = dataset.index_cache_entry_count().await;
    let read = crate::index::scalar::load_segment_params(&dataset, &segments[0])
        .await
        .unwrap();
    let recovered = load_scalar_segment_params(&dataset, &segments[0])
        .await
        .unwrap();
    assert_eq!(dataset.index_cache_entry_count().await, cache_entries);

    let generic = dataset
        .open_generic_index("text", &segments[0].uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    let opened = generic
        .as_any()
        .downcast_ref::<InvertedIndex>()
        .expect("inverted index");
    // The typed loader reads only the physical tokenizer parameters.
    assert_eq!(&read.document_granularity(granularity), opened.params());
    let derived = opened.derive_index_params().unwrap();
    assert_eq!(recovered.index_type, derived.index_type);
    let recovered_json: serde_json::Value =
        serde_json::from_str(recovered.params.as_deref().unwrap()).unwrap();
    assert_eq!(
        recovered_json["document_granularity"],
        serde_json::to_value(granularity).unwrap()
    );
    assert_eq!(
        recovered_json["format_version"],
        format_version.index_version()
    );
    assert_eq!(
        recovered_json,
        serde_json::from_str::<serde_json::Value>(derived.params.as_deref().unwrap()).unwrap()
    );
    assert!(dataset.index_cache_entry_count().await > cache_entries);
}

#[rstest]
#[case::legacy("0.27.0/legacy_fts_index")]
#[case::v1("v3.0.1/fts_v1")]
#[case::v2("v4.0.1/fts_v2")]
#[tokio::test]
async fn test_load_scalar_segment_params_legacy_fts(
    #[case] fixture_path: &str,
    #[values(false, true)] omit_details: bool,
) {
    let test_dir = copy_test_data_to_tmp(fixture_path).unwrap();
    let dataset = Dataset::open(&test_dir.path_str()).await.unwrap();
    let indices = dataset.load_indices().await.unwrap();
    assert_eq!(indices.len(), 1);
    let mut segment = indices[0].clone();
    if omit_details {
        segment.index_details = None;
    }
    let recovered = load_scalar_segment_params(&dataset, &segment)
        .await
        .unwrap();

    let opened = dataset
        .open_scalar_index("text", &indices[0].uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    let derived = opened.derive_index_params().unwrap();
    assert_eq!(recovered.index_type, derived.index_type);
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(recovered.params.as_deref().unwrap()).unwrap(),
        serde_json::from_str::<serde_json::Value>(derived.params.as_deref().unwrap()).unwrap()
    );
}

/// Compaction of a covered index must succeed. `remap_index` rejected any
/// index with more than one field, so this failed outright -- a covered
/// dataset could be created but never compacted.
#[tokio::test]
async fn test_compaction_withdraws_a_covered_index_without_failing() {
    use crate::dataset::optimize::{CompactionOptions, compact_files};

    let test_uri = TempStrDir::default();
    let dimension = 16;

    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new(
            "vec",
            DataType::FixedSizeList(
                Arc::new(ArrowField::new("item", DataType::Float32, true)),
                dimension,
            ),
            false,
        ),
        ArrowField::new("payload", DataType::Int32, false),
    ]));

    let make_batch = |offset: i32| {
        let vectors = Arc::new(
            <arrow_array::FixedSizeListArray as FixedSizeListArrayExt>::try_new_from_values(
                generate_random_array(256 * dimension as usize),
                dimension,
            )
            .unwrap(),
        );
        let payload = Arc::new(Int32Array::from_iter_values(offset..offset + 256));
        RecordBatch::try_new(schema.clone(), vec![vectors, payload]).unwrap()
    };

    // Two fragments, so compaction has something to compact.
    let reader = RecordBatchIterator::new(vec![Ok(make_batch(0))], schema.clone());
    let mut dataset = Dataset::write(reader, &test_uri, None).await.unwrap();
    let reader = RecordBatchIterator::new(vec![Ok(make_batch(256))], schema.clone());
    dataset.append(reader, None).await.unwrap();

    let params = VectorIndexParams::ivf_pq(4, 8, 2, MetricType::L2, 50);
    dataset
        .create_index(&["vec"], IndexType::Vector, None, &params, true)
        .await
        .unwrap();

    let vec_id = dataset.schema().field_id("vec").unwrap();
    let payload_id = dataset.schema().field_id("payload").unwrap();
    let current = dataset.load_indices().await.unwrap();
    let mut covered = current[0].clone();
    covered.fields = vec![vec_id, payload_id];
    covered.covering_fields = vec![payload_id];

    let transaction = Transaction::new(
        dataset.manifest.version,
        Operation::CreateIndex {
            new_indices: vec![covered],
            removed_indices: current.to_vec(),
        },
        None,
    );
    dataset
        .apply_commit(transaction, &Default::default(), &Default::default())
        .await
        .unwrap();

    let fragments_before: Vec<u64> = dataset.fragments().iter().map(|f| f.id).collect();
    assert!(
        fragments_before.len() > 1,
        "precondition: there must be something to compact"
    );

    // Compaction of the table must not be blocked by an index it cannot remap.
    compact_files(&mut dataset, CompactionOptions::default(), None)
        .await
        .expect("compaction of a covered index must succeed");

    let fragments_after: Vec<u64> = dataset.fragments().iter().map(|f| f.id).collect();
    assert_ne!(
        fragments_after, fragments_before,
        "compaction rewrote nothing, so the remap path never ran"
    );

    // The entry survives untouched -- withdrawal skips remapping rather than
    // deleting metadata -- but it now covers none of the rewritten fragments, so
    // no query can be answered from a payload the storage never held.
    let after = dataset.load_indices().await.unwrap();
    assert_eq!(after.len(), 1);
    assert_eq!(after[0].covering_fields, vec![payload_id]);
    let live: roaring::RoaringBitmap = dataset.fragments().iter().map(|f| f.id as u32).collect();
    let effective = after[0].effective_fragment_bitmap(&live);
    assert!(
        effective.is_none_or(|bitmap| bitmap.is_empty()),
        "a withdrawn covered index must stop covering fragments, got {:?}",
        after[0].fragment_bitmap
    );
}

/// An append that leaves the index stale must be visible in the plan: the
/// query and index name stay the same, so row-level coverage is the only
/// signal that explains why the filtered read got slower.
#[tokio::test]
async fn test_scalar_index_plan_reports_row_coverage() {
    let test_uri = TempStrDir::default();
    let mut dataset = covering::write_three_int_column_dataset(&test_uri).await;
    covering::create_btree_index(&mut dataset, "a", Some("a_idx")).await;

    let mut scan = dataset.scan();
    scan.filter("a = 7").unwrap();
    let full = scan.explain_plan(false).await.unwrap();
    assert!(full.contains("ScalarIndexQuery"), "{full}");
    assert!(full.contains("indexed_rows=64/64"), "{full}");

    covering::append_three_int_column_rows(&mut dataset, 64).await;
    let mut scan = dataset.scan();
    scan.filter("a = 7").unwrap();
    let stale = scan.explain_plan(false).await.unwrap();
    assert!(stale.contains("ScalarIndexQuery"), "{stale}");
    assert!(stale.contains("indexed_rows=64/128"), "{stale}");
    assert!(stale.contains("num_fragments=2"), "{stale}");

    let analyzed = scan.analyze_plan().await.unwrap();
    assert!(analyzed.contains("indexed_rows=64/128"), "{analyzed}");
}

async fn scan_ids_sorted(dataset: &Dataset, filter: &str, use_scalar_index: bool) -> Vec<i32> {
    let mut scan = dataset.scan();
    scan.project(&["id"])
        .unwrap()
        .filter(filter)
        .unwrap()
        .use_scalar_index(use_scalar_index);
    let batch = scan.try_into_batch().await.unwrap();
    let mut ids: Vec<i32> = batch["id"].as_primitive::<Int32Type>().values().to_vec();
    ids.sort_unstable();
    ids
}

fn make_utf8_list_batch(start_id: i32) -> RecordBatch {
    let mut builder =
        arrow_array::builder::ListBuilder::new(arrow_array::builder::StringBuilder::new());
    // 0: NULL list
    builder.append_null();
    // 1: empty list []
    builder.append(true);
    // 2: [NULL]
    builder.values().append_null();
    builder.append(true);
    // 3: [NULL, "a"]
    builder.values().append_null();
    builder.values().append_value("a");
    builder.append(true);
    // 4: ["a", "b"]
    builder.values().append_value("a");
    builder.values().append_value("b");
    builder.append(true);
    // 5: ["c"]
    builder.values().append_value("c");
    builder.append(true);
    // 6: NULL list
    builder.append_null();

    let tags = Arc::new(builder.finish());
    let ids = Arc::new(Int32Array::from_iter_values(start_id..start_id + 7));
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        ArrowField::new("tags", tags.data_type().clone(), true),
    ]));
    RecordBatch::try_new(schema, vec![ids, tags]).unwrap()
}

fn make_large_int64_list_batch(start_id: i32) -> RecordBatch {
    let mut builder =
        arrow_array::builder::LargeListBuilder::new(arrow_array::builder::Int64Builder::new());
    // 0: NULL list
    builder.append_null();
    // 1: []
    builder.append(true);
    // 2: [NULL]
    builder.values().append_null();
    builder.append(true);
    // 3: [NULL, 1]
    builder.values().append_null();
    builder.values().append_value(1);
    builder.append(true);
    // 4: [1, 2]
    builder.values().append_value(1);
    builder.values().append_value(2);
    builder.append(true);
    // 5: [3]
    builder.values().append_value(3);
    builder.append(true);
    // 6: NULL list
    builder.append_null();

    let tags = Arc::new(builder.finish());
    let ids = Arc::new(Int32Array::from_iter_values(start_id..start_id + 7));
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        ArrowField::new("tags", tags.data_type().clone(), true),
    ]));
    RecordBatch::try_new(schema, vec![ids, tags]).unwrap()
}

#[rstest]
#[case::utf8_list_row_id(false, false)]
#[case::utf8_list_stable_row_ids(false, true)]
#[case::large_int64_list_row_id(true, false)]
#[case::large_int64_list_stable_row_ids(true, true)]
#[tokio::test]
async fn test_label_list_is_null_e2e_compound_deletes_partial_and_multisegment(
    #[case] large_int: bool,
    #[case] stable_row_ids: bool,
) {
    let test_uri = TempStrDir::default();
    let batch0 = if large_int {
        make_large_int64_list_batch(0)
    } else {
        make_utf8_list_batch(0)
    };
    let write_params = WriteParams {
        enable_stable_row_ids: stable_row_ids,
        max_rows_per_file: 4,
        ..Default::default()
    };
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch0.clone())], batch0.schema()),
        &*test_uri,
        Some(write_params.clone()),
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &["tags"],
            IndexType::LabelList,
            Some("tags_idx".to_string()),
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();

    let filters: Vec<(&str, bool)> = if large_int {
        vec![
            ("tags IS NULL", true),
            ("tags IS NOT NULL", true),
            ("array_has(tags, 1) AND tags IS NOT NULL", true),
            ("NOT array_has_any(tags, [1]) AND tags IS NOT NULL", true),
            ("NOT array_has_any(tags, [1]) OR tags IS NULL", true),
            // De Morgan rewrites `NOT (tags IS NULL AND id > 1)` to `tags IS NOT NULL OR id <= 1`,
            // which cannot use a scalar index because `id` is unindexed; still verify exact results.
            ("NOT (tags IS NULL AND id > 1)", false),
            (
                "NOT (NOT array_has_any(tags, [1]) AND tags IS NOT NULL)",
                true,
            ),
            ("tags IS NULL OR array_has_all(tags, [1, 2])", true),
            ("tags IS NOT NULL AND id >= 2", true),
        ]
    } else {
        vec![
            ("tags IS NULL", true),
            ("tags IS NOT NULL", true),
            ("array_has(tags, 'a') AND tags IS NOT NULL", true),
            ("NOT array_has_any(tags, ['a']) AND tags IS NOT NULL", true),
            ("NOT array_has_any(tags, ['a']) OR tags IS NULL", true),
            ("NOT (tags IS NULL AND id > 1)", false),
            (
                "NOT (NOT array_has_any(tags, ['a']) AND tags IS NOT NULL)",
                true,
            ),
            ("tags IS NULL OR array_has_all(tags, ['a', 'b'])", true),
            ("tags IS NOT NULL AND id >= 2", true),
        ]
    };

    // 1. Fully covered index: verify ScalarIndexQuery plan + exact match with flat scan.
    for &(filter, expect_index) in &filters {
        let mut scan = dataset.scan();
        scan.project(&["id"]).unwrap().filter(filter).unwrap();
        let plan = scan.explain_plan(false).await.unwrap();
        if expect_index {
            assert!(
                plan.contains("ScalarIndexQuery") && plan.contains("LabelList"),
                "expected LabelList ScalarIndexQuery for filter `{filter}`, got:\n{plan}"
            );
        }
        if filter == "tags IS NULL" || filter == "tags IS NOT NULL" {
            assert!(
                plan.contains("refine_filter=--"),
                "fully covered `{filter}` should not need a refine_filter:\n{plan}"
            );
        }
        assert_eq!(
            scan_ids_sorted(&dataset, filter, true).await,
            scan_ids_sorted(&dataset, filter, false).await,
            "mismatch on fully covered filter `{filter}`"
        );
    }

    // 2. Deleted rows: delete one NULL-list row (id=0) and one non-NULL-list row (id=4).
    dataset.delete("id IN (0, 4)").await.unwrap();
    for filter in ["tags IS NULL", "tags IS NOT NULL"] {
        assert_eq!(
            scan_ids_sorted(&dataset, filter, true).await,
            scan_ids_sorted(&dataset, filter, false).await,
            "mismatch after deletes for `{filter}`"
        );
    }

    // 3. Partial index coverage: append unindexed rows containing NULL, [], [NULL], and labels.
    let batch1 = if large_int {
        make_large_int64_list_batch(10)
    } else {
        make_utf8_list_batch(10)
    };
    dataset
        .append(
            RecordBatchIterator::new(vec![Ok(batch1.clone())], batch1.schema()),
            Some(write_params),
        )
        .await
        .unwrap();
    for &(filter, expect_index) in &filters {
        let mut scan = dataset.scan();
        scan.project(&["id"]).unwrap().filter(filter).unwrap();
        let plan = scan.explain_plan(false).await.unwrap();
        if expect_index {
            assert!(
                plan.contains("ScalarIndexQuery"),
                "partial coverage `{filter}` should still plan ScalarIndexQuery:\n{plan}"
            );
        }
        assert_eq!(
            scan_ids_sorted(&dataset, filter, true).await,
            scan_ids_sorted(&dataset, filter, false).await,
            "mismatch on partial coverage filter `{filter}`"
        );
    }

    // 4. Multi-segment index: append-optimize to create a second LabelList segment.
    dataset
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();
    let segs = dataset.load_indices_by_name("tags_idx").await.unwrap();
    assert!(
        segs.len() >= 2,
        "expected multi-segment LabelList index, got {}",
        segs.len()
    );
    for &(filter, expect_index) in &filters {
        let mut scan = dataset.scan();
        scan.project(&["id"]).unwrap().filter(filter).unwrap();
        let plan = scan.explain_plan(false).await.unwrap();
        if expect_index {
            assert!(
                plan.contains("ScalarIndexQuery") && plan.contains("LabelList"),
                "multi-segment `{filter}` should plan ScalarIndexQuery:\n{plan}"
            );
        }
        assert_eq!(
            scan_ids_sorted(&dataset, filter, true).await,
            scan_ids_sorted(&dataset, filter, false).await,
            "mismatch on multi-segment filter `{filter}`"
        );
    }
}

#[tokio::test]
async fn test_label_list_non_nullable_v0_merge_supports_is_null() {
    use crate::dataset::transaction::Operation;
    use lance_select::RowSetOps;

    let test_uri = TempStrDir::default();
    let make_non_null_batch = |start: i32| {
        let mut builder =
            arrow_array::builder::ListBuilder::new(arrow_array::builder::StringBuilder::new());
        for i in 0..4 {
            builder
                .values()
                .append_value(if i % 2 == 0 { "a" } else { "b" });
            builder.append(true);
        }
        let tags = Arc::new(builder.finish());
        let ids = Arc::new(Int32Array::from_iter_values(start..start + 4));
        let schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int32, false),
            ArrowField::new("tags", tags.data_type().clone(), false),
        ]));
        RecordBatch::try_new(schema, vec![ids, tags]).unwrap()
    };

    let b0 = make_non_null_batch(0);
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(b0.clone())], b0.schema()),
        &*test_uri,
        None,
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &["tags"],
            IndexType::LabelList,
            Some("tags_idx".to_string()),
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();

    // Mark the non-nullable segment as v0, append new data, and merge via optimize_indices.
    let old = dataset.load_indices_by_name("tags_idx").await.unwrap();
    let mut v0 = old.clone();
    v0[0].index_version = 0;
    Dataset::commit(
        &*test_uri,
        Operation::CreateIndex {
            new_indices: v0,
            removed_indices: old,
        },
        Some(dataset.manifest.version),
        None,
        None,
        dataset.session(),
        false,
    )
    .await
    .unwrap();
    dataset = Dataset::open(&*test_uri).await.unwrap();

    let b1 = make_non_null_batch(4);
    dataset
        .append(
            RecordBatchIterator::new(vec![Ok(b1.clone())], b1.schema()),
            None,
        )
        .await
        .unwrap();
    dataset
        .optimize_indices(&OptimizeOptions::merge(1))
        .await
        .unwrap();

    let merged = dataset.load_indices_by_name("tags_idx").await.unwrap();
    assert_eq!(merged.len(), 1);
    assert!(merged[0].index_version >= 1);

    // Direct search on the merged v1 segment succeeds with an exact empty null bitmap.
    let opened = crate::index::scalar::open_scalar_index(
        &dataset,
        "tags",
        &merged[0],
        &NoOpMetricsCollector,
    )
    .await
    .unwrap();
    let lance_index::scalar::SearchResult::Exact(set) = opened
        .search(
            &lance_index::scalar::LabelListQuery::IsNull,
            &NoOpMetricsCollector,
        )
        .await
        .unwrap()
    else {
        panic!("expected Exact result for LabelListQuery::IsNull on merged v1 segment");
    };
    assert!(set.true_rows().is_empty());
    assert!(set.null_rows().is_empty());

    // End-to-end scans also match flat scan identically (DataFusion constant-folds
    // IS NULL / IS NOT NULL on non-nullable columns).
    for filter in ["tags IS NULL", "tags IS NOT NULL"] {
        assert_eq!(
            scan_ids_sorted(&dataset, filter, true).await,
            scan_ids_sorted(&dataset, filter, false).await,
        );
    }
}

#[tokio::test]
async fn test_label_list_non_nullable_v0_merge_existing_segments_upgrades_to_v1() {
    use crate::dataset::transaction::Operation;
    use lance_select::RowSetOps;

    let test_uri = TempStrDir::default();
    let make_non_null_batch = |start: i32| {
        let mut builder =
            arrow_array::builder::ListBuilder::new(arrow_array::builder::StringBuilder::new());
        for i in 0..4 {
            builder
                .values()
                .append_value(if i % 2 == 0 { "a" } else { "b" });
            builder.append(true);
        }
        let tags = Arc::new(builder.finish());
        let ids = Arc::new(Int32Array::from_iter_values(start..start + 4));
        let schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int32, false),
            ArrowField::new("tags", tags.data_type().clone(), false),
        ]));
        RecordBatch::try_new(schema, vec![ids, tags]).unwrap()
    };

    let b0 = make_non_null_batch(0);
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(b0.clone())], b0.schema()),
        &*test_uri,
        None,
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &["tags"],
            IndexType::LabelList,
            Some("tags_idx".to_string()),
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();

    let b1 = make_non_null_batch(4);
    dataset
        .append(
            RecordBatchIterator::new(vec![Ok(b1.clone())], b1.schema()),
            None,
        )
        .await
        .unwrap();
    dataset
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();

    // Mark both non-nullable segments as legacy v0 and merge them directly via
    // `merge_existing_index_segments` (no `optimize_indices` rebuild fallback).
    let old = dataset.load_indices_by_name("tags_idx").await.unwrap();
    assert_eq!(old.len(), 2);
    let mut v0 = old.clone();
    for seg in &mut v0 {
        seg.index_version = 0;
    }
    Dataset::commit(
        &*test_uri,
        Operation::CreateIndex {
            new_indices: v0,
            removed_indices: old,
        },
        Some(dataset.manifest.version),
        None,
        None,
        dataset.session(),
        false,
    )
    .await
    .unwrap();
    let mut dataset = Dataset::open(&*test_uri).await.unwrap();
    let segments = dataset.load_indices_by_name("tags_idx").await.unwrap();
    let merged = dataset
        .merge_existing_index_segments(segments)
        .await
        .unwrap();
    assert_eq!(merged.index_version, 1);

    dataset
        .commit_existing_index_segments("tags_idx", "tags", vec![merged])
        .await
        .unwrap();

    let committed = dataset.load_indices_by_name("tags_idx").await.unwrap();
    assert_eq!(committed.len(), 1);
    assert_eq!(committed[0].index_version, 1);

    let opened = crate::index::scalar::open_scalar_index(
        &dataset,
        "tags",
        &committed[0],
        &NoOpMetricsCollector,
    )
    .await
    .unwrap();
    let lance_index::scalar::SearchResult::Exact(set) = opened
        .search(
            &lance_index::scalar::LabelListQuery::IsNull,
            &NoOpMetricsCollector,
        )
        .await
        .unwrap()
    else {
        panic!("expected Exact result for LabelListQuery::IsNull on merged non-nullable v1");
    };
    assert!(set.true_rows().is_empty());
    assert!(set.null_rows().is_empty());

    for filter in [
        "array_has_any(tags, ['a'])",
        "tags IS NULL",
        "tags IS NOT NULL",
    ] {
        assert_eq!(
            scan_ids_sorted(&dataset, filter, true).await,
            scan_ids_sorted(&dataset, filter, false).await,
            "mismatch on `{filter}`"
        );
    }
}
