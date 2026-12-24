// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::BTreeSet;
use std::panic::AssertUnwindSafe;
use std::sync::{Arc, Mutex};

use arrow::datatypes::Int32Type;
use arrow_array::cast::AsArray;
use arrow_array::types::{Float32Type, UInt32Type, UInt64Type};
use arrow_array::{
    Array, Decimal32Array, Decimal64Array, Int32Array, PrimitiveArray, RecordBatch,
    RecordBatchIterator, StringArray,
};
use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
use futures::stream::StreamExt;
use futures::{FutureExt, TryStreamExt};
use lance_core::utils::tempfile::TempStrDir;
use lance_datagen::{BatchCount, ByteCount, Dimension, RowCount, array, gen_batch};
use lance_file::version::LanceFileVersion;
use lance_index::IndexType;
use lance_index::optimize::OptimizeOptions;
use lance_index::scalar::{BuiltinIndexType, ScalarIndexParams};
use lance_linalg::distance::MetricType;
use rstest::rstest;

use crate::dataset::optimize::{CompactionOptions, compact_files};
use crate::dataset::scanner::test_dataset::{
    append_scalar_filter_test_data, assert_plan_equals, make_scalar_filter_test_dataset,
};
use crate::dataset::scanner::{ColumnOrdering, MaterializationStyle, RowAddrMask, RowAddrTreeMap};
use crate::dataset::{Dataset, WriteParams};
use crate::index::DatasetIndexExt;
use crate::index::vector::VectorIndexParams;
use crate::utils::test::{DatagenExt, FragmentCount, FragmentRowCount};

struct ScalarIndexTestFixture {
    _test_dir: TempStrDir,
    dataset: Dataset,
    sample_query: Arc<dyn Array>,
    delete_query: Arc<dyn Array>,
    // The original version of the data, two fragments, rows 0-1000
    original_version: u64,
    // The original version of the data, 1 row deleted, compacted to a single fragment
    compact_version: u64,
    // The original version of the data + an extra 1000 unindexed
    append_version: u64,
    // The original version of the data + an extra 1000 rows, with indices updated so all rows indexed
    updated_version: u64,
    // The original version of the data with 1 deleted row
    delete_version: u64,
    // The original version of the data + an extra 1000 uindexed + 1 deleted row
    append_then_delete_version: u64,
}

#[derive(Debug, PartialEq)]
struct ScalarTestParams {
    use_index: bool,
    use_projection: bool,
    use_deleted_data: bool,
    use_new_data: bool,
    with_row_id: bool,
    use_compaction: bool,
    use_updated: bool,
}

impl ScalarIndexTestFixture {
    async fn new(data_storage_version: LanceFileVersion, use_stable_row_ids: bool) -> Self {
        let test_dir = TempStrDir::default();
        let test_uri = &test_dir;

        // Write 1000 rows.  Train indices.  Then write 1000 new rows with the same vector data.
        // Then delete a row from the trained data.
        //
        // The first row where indexed == 50 is our sample query.
        // The first row where indexed == 75 is our deleted row (and delete query)
        let data = gen_batch()
            .col(
                "vector",
                array::rand_vec::<Float32Type>(Dimension::from(32)),
            )
            .col("indexed", array::step::<Int32Type>())
            .col("not_indexed", array::step::<Int32Type>())
            .into_batch_rows(RowCount::from(1000))
            .unwrap();

        // Write as two batches so we can later compact
        let mut dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(data.clone())], data.schema().clone()),
            test_uri,
            Some(WriteParams {
                max_rows_per_file: 500,
                data_storage_version: Some(data_storage_version),
                enable_stable_row_ids: use_stable_row_ids,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        dataset
            .create_index(
                &["vector"],
                IndexType::Vector,
                None,
                &VectorIndexParams::ivf_pq(2, 8, 2, MetricType::L2, 2),
                false,
            )
            .await
            .unwrap();

        dataset
            .create_index(
                &["indexed"],
                IndexType::Scalar,
                None,
                &ScalarIndexParams::default(),
                false,
            )
            .await
            .unwrap();

        let original_version = dataset.version().version;
        let sample_query = data["vector"].as_fixed_size_list().value(50);
        let delete_query = data["vector"].as_fixed_size_list().value(75);

        // APPEND DATA

        // Re-use the vector column in the new batch but add 1000 to the indexed/not_indexed columns so
        // they are distinct.  This makes our checks easier.
        let new_indexed =
            arrow_arith::numeric::add(&data["indexed"], &Int32Array::new_scalar(1000)).unwrap();
        let new_not_indexed =
            arrow_arith::numeric::add(&data["indexed"], &Int32Array::new_scalar(1000)).unwrap();
        let append_data = RecordBatch::try_new(
            data.schema(),
            vec![data["vector"].clone(), new_indexed, new_not_indexed],
        )
        .unwrap();

        dataset
            .append(
                RecordBatchIterator::new(vec![Ok(append_data)], data.schema()),
                Some(WriteParams {
                    data_storage_version: Some(data_storage_version),
                    ..Default::default()
                }),
            )
            .await
            .unwrap();

        let append_version = dataset.version().version;

        // UPDATE

        dataset
            .optimize_indices(&OptimizeOptions::merge(1))
            .await
            .unwrap();
        let updated_version = dataset.version().version;

        // APPEND -> DELETE

        dataset.checkout_version(append_version).await.unwrap();
        dataset.restore().await.unwrap();

        dataset.delete("not_indexed = 75").await.unwrap();

        let append_then_delete_version = dataset.version().version;

        // DELETE

        let mut dataset = dataset.checkout_version(original_version).await.unwrap();
        dataset.restore().await.unwrap();

        dataset.delete("not_indexed = 75").await.unwrap();

        let delete_version = dataset.version().version;

        // COMPACT (this should materialize the deletion)
        compact_files(&mut dataset, CompactionOptions::default(), None)
            .await
            .unwrap();
        let compact_version = dataset.version().version;
        dataset.checkout_version(original_version).await.unwrap();
        dataset.restore().await.unwrap();

        Self {
            _test_dir: test_dir,
            dataset,
            sample_query,
            delete_query,
            original_version,
            compact_version,
            append_version,
            updated_version,
            delete_version,
            append_then_delete_version,
        }
    }

    fn sample_query(&self) -> &PrimitiveArray<Float32Type> {
        self.sample_query.as_primitive::<Float32Type>()
    }

    fn delete_query(&self) -> &PrimitiveArray<Float32Type> {
        self.delete_query.as_primitive::<Float32Type>()
    }

    async fn get_dataset(&self, params: &ScalarTestParams) -> Dataset {
        let version = if params.use_compaction {
            // These combinations should not be possible
            if params.use_deleted_data || params.use_new_data || params.use_updated {
                panic!("There is no test data combining new/deleted/updated data with compaction");
            } else {
                self.compact_version
            }
        } else if params.use_updated {
            // These combinations should not be possible
            if params.use_deleted_data || params.use_new_data || params.use_compaction {
                panic!("There is no test data combining updated data with new/deleted/compaction");
            } else {
                self.updated_version
            }
        } else {
            match (params.use_new_data, params.use_deleted_data) {
                (false, false) => self.original_version,
                (false, true) => self.delete_version,
                (true, false) => self.append_version,
                (true, true) => self.append_then_delete_version,
            }
        };
        self.dataset.checkout_version(version).await.unwrap()
    }

    async fn run_query(
        &self,
        query: &str,
        vector: Option<&PrimitiveArray<Float32Type>>,
        params: &ScalarTestParams,
    ) -> (String, RecordBatch) {
        let dataset = self.get_dataset(params).await;
        let mut scan = dataset.scan();
        if let Some(vector) = vector {
            scan.nearest("vector", vector, 10).unwrap();
        }
        if params.use_projection {
            scan.project(&["indexed"]).unwrap();
        }
        if params.with_row_id {
            scan.with_row_id();
        }
        scan.scan_in_order(true);
        scan.use_index(params.use_index);
        scan.filter(query).unwrap();
        scan.prefilter(true);

        let plan = scan.explain_plan(true).await.unwrap();
        let batch = scan.try_into_batch().await.unwrap();

        if params.use_projection {
            // 1 projected column
            let mut expected_columns = 1;
            if vector.is_some() {
                // distance column if included always (TODO: it shouldn't)
                expected_columns += 1;
            }
            if params.with_row_id {
                expected_columns += 1;
            }
            assert_eq!(batch.num_columns(), expected_columns);
        } else {
            let mut expected_columns = 3;
            if vector.is_some() {
                // distance column
                expected_columns += 1;
            }
            if params.with_row_id {
                expected_columns += 1;
            }
            // vector, indexed, not_indexed, _distance
            assert_eq!(batch.num_columns(), expected_columns);
        }

        (plan, batch)
    }

    fn assert_none<F: Fn(i32) -> bool>(&self, batch: &RecordBatch, predicate: F, message: &str) {
        let indexed = batch["indexed"].as_primitive::<Int32Type>();
        if indexed.iter().map(|val| val.unwrap()).any(predicate) {
            panic!("{}", message);
        }
    }

    fn assert_one<F: Fn(i32) -> bool>(&self, batch: &RecordBatch, predicate: F, message: &str) {
        let indexed = batch["indexed"].as_primitive::<Int32Type>();
        if !indexed.iter().map(|val| val.unwrap()).any(predicate) {
            panic!("{}", message);
        }
    }

    fn uses_legacy_scan(&self) -> bool {
        self.dataset
            .manifest()
            .data_storage_format
            .lance_file_format()
            == lance_file::version::ConcreteFileVersion::V1
    }

    async fn check_vector_scalar_indexed_and_refine(&self, params: &ScalarTestParams) {
        let (query_plan, batch) = self
            .run_query(
                "indexed != 50 AND ((not_indexed < 100) OR (not_indexed >= 1000 AND not_indexed < 1100))",
                Some(self.sample_query()),
                params,
            )
            .await;
        // Materialization is always required if there is a refine
        if self.uses_legacy_scan() {
            assert!(query_plan.contains("MaterializeIndex"));
        }
        // The result should not include the sample query
        self.assert_none(
            &batch,
            |val| val == 50,
            "The query contained 50 even though it was filtered",
        );
        if !params.use_new_data {
            // Refine should have been applied
            self.assert_none(
                &batch,
                |val| (100..1000).contains(&val) || (val >= 1100),
                "The non-indexed refine filter was not applied",
            );
        }

        // If there is new data then the dupe of row 50 should be in the results
        if params.use_new_data || params.use_updated {
            self.assert_one(
                &batch,
                |val| val == 1050,
                "The query did not contain 1050 from the new data",
            );
        }
    }

    async fn check_vector_scalar_indexed_only(&self, params: &ScalarTestParams) {
        let (query_plan, batch) = self
            .run_query("indexed != 50", Some(self.sample_query()), params)
            .await;
        if self.uses_legacy_scan() {
            if params.use_index {
                // An ANN search whose prefilter is fully satisfied by the index should be
                // able to use a ScalarIndexQuery
                assert!(query_plan.contains("ScalarIndexQuery"));
            } else {
                // A KNN search requires materialization of the index
                assert!(query_plan.contains("MaterializeIndex"));
            }
        }
        // The result should not include the sample query
        self.assert_none(
            &batch,
            |val| val == 50,
            "The query contained 50 even though it was filtered",
        );
        // If there is new data then the dupe of row 50 should be in the results
        if params.use_new_data {
            self.assert_one(
                &batch,
                |val| val == 1050,
                "The query did not contain 1050 from the new data",
            );
            if !params.use_new_data {
                // Let's also make sure our filter can target something in the new data only
                let (_, batch) = self
                    .run_query("indexed == 1050", Some(self.sample_query()), params)
                    .await;
                assert_eq!(batch.num_rows(), 1);
            }
        }
        if params.use_deleted_data {
            let (_, batch) = self
                .run_query("indexed == 75", Some(self.delete_query()), params)
                .await;
            if !params.use_new_data {
                assert_eq!(batch.num_rows(), 0);
            }
        }
    }

    async fn check_vector_queries(&self, params: &ScalarTestParams) {
        self.check_vector_scalar_indexed_only(params).await;
        self.check_vector_scalar_indexed_and_refine(params).await;
    }

    async fn check_simple_indexed_only(&self, params: &ScalarTestParams) {
        let (query_plan, batch) = self.run_query("indexed != 50", None, params).await;
        // Materialization is always required for non-vector search
        if self.uses_legacy_scan() {
            assert!(query_plan.contains("MaterializeIndex"));
        } else {
            assert!(query_plan.contains("LanceRead"));
        }
        // The result should not include the targeted row
        self.assert_none(
            &batch,
            |val| val == 50,
            "The query contained 50 even though it was filtered",
        );
        let mut expected_num_rows = if params.use_new_data || params.use_updated {
            1999
        } else {
            999
        };
        if params.use_deleted_data || params.use_compaction {
            expected_num_rows -= 1;
        }
        assert_eq!(batch.num_rows(), expected_num_rows);

        // Let's also make sure our filter can target something in the new data only
        if params.use_new_data || params.use_updated {
            let (_, batch) = self.run_query("indexed == 1050", None, params).await;
            assert_eq!(batch.num_rows(), 1);
        }

        // Also make sure we don't return deleted data
        if params.use_deleted_data || params.use_compaction {
            let (_, batch) = self.run_query("indexed == 75", None, params).await;
            assert_eq!(batch.num_rows(), 0);
        }
    }

    async fn check_simple_indexed_and_refine(&self, params: &ScalarTestParams) {
        let (query_plan, batch) = self.run_query(
            "indexed != 50 AND ((not_indexed < 100) OR (not_indexed >= 1000 AND not_indexed < 1100))",
            None,
            params
        ).await;
        // Materialization is always required for non-vector search
        if self.uses_legacy_scan() {
            assert!(query_plan.contains("MaterializeIndex"));
        } else {
            assert!(query_plan.contains("LanceRead"));
        }
        // The result should not include the targeted row
        self.assert_none(
            &batch,
            |val| val == 50,
            "The query contained 50 even though it was filtered",
        );
        // The refine should be applied
        self.assert_none(
            &batch,
            |val| (100..1000).contains(&val) || (val >= 1100),
            "The non-indexed refine filter was not applied",
        );

        let mut expected_num_rows = if params.use_new_data || params.use_updated {
            199
        } else {
            99
        };
        if params.use_deleted_data || params.use_compaction {
            expected_num_rows -= 1;
        }
        assert_eq!(batch.num_rows(), expected_num_rows);
    }

    async fn check_simple_queries(&self, params: &ScalarTestParams) {
        self.check_simple_indexed_only(params).await;
        self.check_simple_indexed_and_refine(params).await;
    }
}

// There are many different ways that a query can be run and they all have slightly different
// effects on the plan that gets built.  This test attempts to run the same queries in various
// different configurations to ensure that we get consistent results.  Only the file version and
// row id mode change the fixture; every other parameter is a dataset version or scan option, so
// they share one fixture.
#[rstest]
#[tokio::test]
async fn test_secondary_index_scans(
    #[values(LanceFileVersion::Legacy, LanceFileVersion::Stable)]
    data_storage_version: LanceFileVersion,
    #[values(false, true)] use_stable_row_ids: bool,
) {
    let fixture = Box::pin(ScalarIndexTestFixture::new(
        data_storage_version,
        use_stable_row_ids,
    ))
    .await;

    for use_deleted_data in [false, true] {
        for use_new_data in [false, true] {
            // Don't test compaction in conjunction with deletion and new data, it's too
            // many combinations with no clear benefit.  Feel free to update if there is
            // a need
            // TODO: enable compaction for stable row id once supported.
            let compaction_choices = if use_deleted_data || use_new_data || use_stable_row_ids {
                vec![false]
            } else {
                vec![false, true]
            };
            for use_compaction in compaction_choices {
                let updated_choices = if use_deleted_data || use_new_data || use_compaction {
                    vec![false]
                } else {
                    vec![false, true]
                };
                for use_updated in updated_choices {
                    for (with_row_id, use_index, use_projection) in
                        itertools::iproduct!([false, true], [false, true], [false, true])
                    {
                        let params = ScalarTestParams {
                            use_index,
                            use_projection,
                            use_deleted_data,
                            use_new_data,
                            with_row_id,
                            use_compaction,
                            use_updated,
                        };
                        // The checks' own messages do not name the parameters.
                        let checked = AssertUnwindSafe(async {
                            fixture.check_vector_queries(&params).await;
                            fixture.check_simple_queries(&params).await;
                        })
                        .catch_unwind()
                        .await;
                        if checked.is_err() {
                            panic!("failed with {params:?}");
                        }
                    }
                }
            }
        }
    }
}

#[tokio::test]
async fn can_filter_row_id() {
    let dataset = lance_datagen::gen_batch()
        .col("x", array::step::<Int32Type>())
        .into_ram_dataset(FragmentCount::from(1), FragmentRowCount::from(1000))
        .await
        .unwrap();

    let mut scan = dataset.scan();
    scan.with_row_id();
    scan.project::<&str>(&[]).unwrap();
    scan.filter("_rowid == 50").unwrap();
    let batch = scan.try_into_batch().await.unwrap();
    assert_eq!(batch.num_rows(), 1);
    assert_eq!(batch.column(0).as_primitive::<UInt64Type>().values()[0], 50);
}

#[rstest]
#[tokio::test]
async fn test_index_take_batch_size() {
    let fixture = Box::pin(ScalarIndexTestFixture::new(LanceFileVersion::Stable, false)).await;
    let stream = fixture
        .dataset
        .scan()
        .filter("indexed > 0")
        .unwrap()
        .batch_size(16)
        .try_into_stream()
        .await
        .unwrap();
    let batches = stream.collect::<Vec<_>>().await;
    assert_eq!(batches.len(), 1000_usize.div_ceil(16));
}

#[rstest]
#[case::indexed_hit("target", 2, false)]
#[case::indexed_miss("missing", 0, false)]
#[case::partially_indexed_hit("target", 4, true)]
#[case::partially_indexed_miss("missing", 0, true)]
#[tokio::test]
async fn test_redundant_in_conjunction_index_plan(
    #[case] clip: &str,
    #[case] rows: usize,
    #[case] has_unindexed: bool,
) {
    let batch = arrow_array::record_batch!(
        (
            "clip",
            Utf8,
            [
                Some("target"),
                Some("target"),
                Some("other"),
                None,
                Some("target"),
                Some("target")
            ]
        ),
        (
            "month",
            Utf8,
            [
                Some("202608"),
                Some("202609"),
                Some("202607"),
                Some("202608"),
                None,
                Some("202601")
            ]
        )
    )
    .unwrap();
    let schema = batch.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch.clone())], schema.clone()),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 3,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.get_fragments().len(), 2);
    for (column, index_type, builtin) in [
        ("clip", IndexType::BTree, BuiltinIndexType::BTree),
        ("month", IndexType::Bitmap, BuiltinIndexType::Bitmap),
    ] {
        dataset
            .create_index(
                &[column],
                index_type,
                None,
                &ScalarIndexParams::for_builtin(builtin),
                false,
            )
            .await
            .unwrap();
    }
    if has_unindexed {
        dataset
            .append(
                RecordBatchIterator::new(vec![Ok(batch)], schema),
                Some(WriteParams {
                    max_rows_per_file: 3,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
        assert_eq!(dataset.get_fragments().len(), 4);
    }
    let copies = if has_unindexed { 2 } else { 1 };
    let narrow = format!("clip = '{clip}' AND month IN ('202607','202608','202609')");
    let redundant = format!(
        "clip IS NOT NULL AND month IN ('202601','202602','202603','202604','202605','202606','202607','202608','202609','202610') AND {narrow}"
    );
    let mut narrow_scan = dataset.scan();
    narrow_scan.filter(&narrow).unwrap();
    let narrow_plan = narrow_scan.explain_plan(false).await.unwrap();
    assert!(narrow_plan.contains("ScalarIndexQuery"), "{narrow_plan}");
    let mut redundant_scan = dataset.scan();
    redundant_scan.filter(&redundant).unwrap();
    let redundant_plan = redundant_scan.explain_plan(false).await.unwrap();
    assert!(!redundant_plan.contains("202601"), "{redundant_plan}");
    let scalar_query = |plan: &str| {
        plan.lines()
            .find(|line| line.contains("ScalarIndexQuery:"))
            .unwrap()
            .trim()
            .to_string()
    };
    assert_eq!(scalar_query(&narrow_plan), scalar_query(&redundant_plan));
    let expected = narrow_scan.try_into_batch().await.unwrap();
    assert_eq!(expected.num_rows(), rows);
    assert_eq!(redundant_scan.try_into_batch().await.unwrap(), expected);
    let mut unindexed = dataset.scan();
    unindexed
        .use_scalar_index(false)
        .filter(&redundant)
        .unwrap();
    assert_eq!(unindexed.try_into_batch().await.unwrap(), expected);

    let wide = format!(
        "clip = '{clip}' AND month IN ('202601','202602','202603','202604','202605','202606','202607','202608','202609','202610')"
    );
    let mut work = Vec::with_capacity(3);
    for filter in [&narrow, &redundant, &wide] {
        // Compare cold-cache scans, otherwise a preceding scan could hide
        // extra bitmap posting loads in the redundant predicate.
        dataset.session.index_cache.clear().await;
        let stats = Arc::new(Mutex::new(None));
        let captured = stats.clone();
        let mut scan = dataset.scan();
        scan.filter(filter)
            .unwrap()
            .scan_stats_callback(Arc::new(move |summary| {
                *captured.lock().unwrap() = Some(summary.clone());
            }));
        scan.try_into_batch().await.unwrap();
        let summary = stats.lock().unwrap().take().unwrap();
        work.push((summary.index_comparisons, summary.parts_loaded));
    }
    assert_eq!(
        work[0], work[1],
        "narrow and redundant queries must do the same index work"
    );
    if clip == "target" {
        assert!(work[0].0 > 0 && work[0].1 > 0, "{work:?}");
        assert!(
            work[2].0 > work[0].0,
            "wide-only query must compare more keys: {work:?}"
        );
        assert!(
            work[2].1 > work[0].1,
            "wide-only query must load more postings: {work:?}"
        );
    }

    // Empty intersections must keep their indexable predicates. Introducing
    // a NULL guard adds residual filtering and disables an enclosing OR's
    // index plan, even though every original predicate has an exact index.
    let disjoint = "month IN ('202601') AND clip = 'other' AND month IN ('202602')";
    for (filter, expected_rows) in [
        (disjoint.to_string(), 0),
        (
            format!("({disjoint}) OR clip = '{clip}'"),
            if clip == "target" { 4 * copies } else { 0 },
        ),
    ] {
        let mut scan = dataset.scan();
        scan.filter(&filter).unwrap();
        let plan = scan.explain_plan(false).await.unwrap();
        assert!(plan.contains("ScalarIndexQuery:"), "{plan}");
        assert!(plan.contains("[month = 202601]"), "{plan}");
        assert!(plan.contains("[month = 202602]"), "{plan}");
        assert!(plan.contains("refine_filter=--"), "{plan}");
        let result = scan.try_into_batch().await.unwrap();
        assert_eq!(result.num_rows(), expected_rows);
        let mut unindexed = dataset.scan();
        unindexed.use_scalar_index(false).filter(&filter).unwrap();
        assert_eq!(unindexed.try_into_batch().await.unwrap(), result);
    }

    // Merging the repeated clip predicate must not expose the month
    // contradiction to NULL-unsafe constant folding. In particular, NOT
    // must not turn UNKNOWN into TRUE and admit the row with a NULL month.
    let filter = "NOT (((month NOT IN ('202601') AND clip IN ('target')) \
                  AND month IN ('202601')) AND clip IN ('target'))";
    let mut reference_scan = dataset.scan();
    reference_scan.filter("month IS NOT NULL").unwrap();
    let expected = reference_scan.try_into_batch().await.unwrap();
    assert_eq!(expected.num_rows(), 5 * copies);
    for filter in [
        filter,
        "NOT (((month IN ('202601','202607','202608','202609') AND clip = 'target') \
            AND array_has(['x','y','z','w'], month)) AND clip = 'target')",
        "NOT (((month IN ('202601','202607','202608','202609') AND clip = 'target') \
            AND (month LIKE 'x' OR month LIKE 'y')) AND clip = 'target')",
        "NOT (((month IN ('202601','202607','202608','202609') AND clip = 'target') \
            AND (month NOT IN ('202601','202607','202608','202609') OR FALSE)) AND clip = 'target')",
        "((month NOT IN ('202601','202607') OR clip = 'missing') \
            OR (month NOT IN ('202608','202609') AND TRUE)) OR clip = 'missing'",
        "NOT (((month IN ('202601','202607','202608','202609') AND clip = 'target') \
            AND coalesce(month) NOT IN ('202601','202607','202608','202609')) AND clip = 'target')",
        "NOT (((month IN ('202601','202607','202608','202609') AND clip = 'target') \
            AND arrow_cast(month, 'LargeUtf8') NOT IN ('202601','202607','202608','202609')) AND clip = 'target')",
        "NOT (((month IN ('202601','202607','202608','202609') AND clip = 'target') \
            AND ((month NOT IN ('202601','202607','202608','202609')) = TRUE)) AND clip = 'target')",
        "((((month IN ('202601','202607','202608','202609') AND clip = 'target') \
            AND ((month IN ('202601','202607','202608','202609')) = FALSE)) AND clip = 'target')) IS FALSE",
    ] {
        for use_index in [true, false] {
            let mut scan = dataset.scan();
            scan.use_scalar_index(use_index).filter(filter).unwrap();
            assert_eq!(scan.try_into_batch().await.unwrap(), expected, "{filter}");
        }
    }
}

#[tokio::test]
async fn test_inexact_scalar_index_plans() {
    let data = gen_batch()
        .col("ngram", array::rand_utf8(ByteCount::from(5), false))
        .col("exact", array::rand_type(&DataType::UInt32))
        .col("no_index", array::rand_type(&DataType::UInt32))
        .into_reader_rows(RowCount::from(32), BatchCount::from(2));

    let mut dataset = Dataset::write(data, "memory://test", None).await.unwrap();
    dataset
        .create_index(
            &["ngram"],
            IndexType::NGram,
            None,
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    dataset
        .create_index(
            &["exact"],
            IndexType::BTree,
            None,
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();

    // Simple in-exact filter
    assert_plan_equals(
        &dataset,
        |scanner| scanner.filter("contains(ngram, 'test string')"),
        "LanceRead: uri=..., projection=[ngram, exact, no_index], num_fragments=1, \
         range_before=None, range_after=None, row_id=false, row_addr=false, \
         full_filter=contains(ngram, Utf8(\"test string\")), refine_filter=--
           ScalarIndexQuery: query=[contains(ngram, Utf8(\"test string\"))]@ngram_idx(NGram), indexed_rows=64/64",
    )
    .await
    .unwrap();

    // Combined with exact filter
    assert_plan_equals(
        &dataset,
        |scanner| scanner.filter("contains(ngram, 'test string') and exact < 50"),
        "LanceRead: uri=..., projection=[ngram, exact, no_index], num_fragments=1, \
        range_before=None, range_after=None, row_id=false, row_addr=false, \
        full_filter=contains(ngram, Utf8(\"test string\")) AND exact < UInt32(50), \
        refine_filter=--
          ScalarIndexQuery: query=AND([contains(ngram, Utf8(\"test string\"))]@ngram_idx(NGram),[exact < 50]@exact_idx(BTree)), indexed_rows=64/64",
    )
    .await
    .unwrap();

    // All three filters
    assert_plan_equals(
        &dataset,
        |scanner| {
            scanner.filter("contains(ngram, 'test string') and exact < 50 AND no_index > 100")
        },
        "ProjectionExec: expr=[ngram@0 as ngram, exact@1 as exact, no_index@2 as no_index]
  LanceRead: uri=..., projection=[ngram, exact, no_index], num_fragments=1, range_before=None, \
  range_after=None, row_id=true, row_addr=false, full_filter=contains(ngram, Utf8(\"test string\")) AND exact < UInt32(50) AND no_index > UInt32(100), \
  refine_filter=no_index > UInt32(100)
ScalarIndexQuery: query=AND([contains(ngram, Utf8(\"test string\"))]@ngram_idx(NGram),[exact < 50]@exact_idx(BTree)), indexed_rows=64/64",
    )
    .await
    .unwrap();
}

#[tokio::test]
async fn test_inexact_scalar_index_late_materialization() {
    // Each fragment is a single zone with a match, so every row stays a candidate.
    let data = gen_batch()
        .col("key", array::step::<Int32Type>())
        .col("wide", array::rand_fixedbin(ByteCount::from(1024), false))
        .into_reader_rows(RowCount::from(2048), BatchCount::from(1));
    let params = WriteParams {
        max_rows_per_file: 1024,
        ..Default::default()
    };
    let mut dataset = Dataset::write(data, "memory://", Some(params))
        .await
        .unwrap();
    dataset
        .create_index(
            &["key"],
            IndexType::ZoneMap,
            None,
            &ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap),
            true,
        )
        .await
        .unwrap();

    let filter = "key IN (7, 1500)";
    let read = async |style| {
        let mut scan = dataset.scan();
        scan.project(&["wide"]).unwrap().filter(filter).unwrap();
        scan.materialization_style(style);
        let plan = scan.explain_plan(false).await.unwrap();
        assert!(plan.contains("ScalarIndexQuery"), "{plan}");
        let store = &dataset.table_state.storage;
        store.io_stats_incremental();
        let batch = scan.try_into_batch().await.unwrap();
        (batch, store.io_stats_incremental().read_bytes)
    };
    let (expected, eager_bytes) = read(MaterializationStyle::AllEarly).await;
    let (batch, late_bytes) = read(MaterializationStyle::Heuristic).await;
    assert_eq!(batch.num_rows(), 2);
    assert_eq!(batch, expected);
    // Only the matching rows' wide values are read, not every candidate's.
    assert!(late_bytes * 10 < eager_bytes, "{late_bytes} {eager_bytes}");

    // A sort key stays in the read, since the sort would take it for every match.
    let mut scan = dataset.scan();
    let ordering = ColumnOrdering::asc_nulls_first("wide".to_string());
    scan.filter(filter).unwrap();
    scan.order_by(Some(vec![ordering])).unwrap();
    scan.limit(Some(1), None).unwrap();
    let plan = scan.explain_plan(false).await.unwrap();
    assert!(!plan.contains("source=stream"), "{plan}");
}

#[rstest]
#[case::range(
    "NOT (colour = 'c41') OR (seq >= 0 AND seq < 2)",
    vec![0, 1, 2, 4, 5, 7]
)]
#[case::equality("NOT (colour = 'c41') OR seq = 0", vec![0, 2, 4, 5, 7])]
#[case::inequality("colour <> 'c41' OR seq = 0", vec![0, 2, 4, 5, 7])]
#[case::not("NOT (colour = 'c41')", vec![2, 5, 7])]
#[tokio::test]
async fn test_not_or_zone_map(
    #[case] filter: &str,
    #[case] mut expected_ids: Vec<i32>,
    #[values(None, Some(1), Some(8))] limit: Option<i64>,
) {
    let batch = arrow_array::record_batch!(
        ("id", Int32, [0, 1, 2, 3, 4, 5, 6, 7]),
        (
            "colour",
            Utf8,
            [
                None,
                Some("c41"),
                Some("c42"),
                None,
                Some("c41"),
                Some("c42"),
                None,
                Some("c42")
            ]
        ),
        (
            "seq",
            Int32,
            [
                Some(0),
                Some(1),
                Some(2),
                Some(3),
                Some(0),
                Some(1),
                None,
                None
            ]
        )
    )
    .unwrap();
    let schema = batch.schema();
    let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
    let mut dataset = Dataset::write(
        reader,
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 4,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.get_fragments().len(), 2);
    for (column, index_type, builtin) in [
        ("colour", IndexType::Bitmap, BuiltinIndexType::Bitmap),
        ("seq", IndexType::ZoneMap, BuiltinIndexType::ZoneMap),
    ] {
        dataset
            .create_index(
                &[column],
                index_type,
                None,
                &ScalarIndexParams::for_builtin(builtin),
                false,
            )
            .await
            .unwrap();
    }

    if let Some(limit) = limit {
        expected_ids.truncate(limit as usize);
    }
    let mut full_scan = dataset.scan();
    full_scan.use_scalar_index(false).filter(filter).unwrap();
    full_scan.limit(limit, None).unwrap();
    let full_batch = full_scan.try_into_batch().await.unwrap();
    let full_ids = full_batch["id"].as_primitive::<Int32Type>().values();
    assert_eq!(full_ids.as_ref(), expected_ids.as_slice());

    let mut indexed_scan = dataset.scan();
    indexed_scan.filter(filter).unwrap();
    // Neither limit can be served from the guaranteed matches alone: eight rows
    // exceed them, and in the `OR` cases the first match (id 0) is a candidate
    // that only a recheck confirms.
    indexed_scan.limit(limit, None).unwrap();
    let plan = indexed_scan.explain_plan(false).await.unwrap();
    assert!(plan.contains("ScalarIndexQuery"), "{plan}");
    if filter.contains("seq") {
        assert!(plan.contains("ZoneMap"), "{plan}");
    }
    let indexed_batch = indexed_scan.try_into_batch().await.unwrap();
    assert_eq!(
        indexed_batch["id"].as_primitive::<Int32Type>().values(),
        full_ids
    );
}

#[tokio::test]
async fn test_fm_index_with_stable_row_ids() {
    let batch = arrow_array::record_batch!(
        (
            "text",
            Utf8,
            [
                "alpha",
                "needle in first",
                "beta",
                "first needle suffix",
                "delta",
                "needle in second",
                "epsilon",
                "second needle suffix"
            ]
        ),
        ("id", Int32, [0, 1, 2, 3, 4, 5, 6, 7])
    )
    .unwrap();
    let schema = batch.schema();
    let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
    let write_params = WriteParams {
        max_rows_per_file: 4,
        enable_stable_row_ids: true,
        ..Default::default()
    };
    let mut dataset = Dataset::write(
        reader,
        "memory://test_fm_index_with_stable_row_ids",
        Some(write_params),
    )
    .await
    .unwrap();
    assert_eq!(dataset.get_fragments().len(), 2);

    let params = ScalarIndexParams::for_builtin(lance_index::scalar::BuiltinIndexType::Fm);
    dataset
        .create_index(&["text"], IndexType::Fm, None, &params, true)
        .await
        .unwrap();

    let mut indexed_scan = dataset.scan();
    indexed_scan.filter("contains(text, 'needle')").unwrap();
    let indexed_plan = indexed_scan.explain_plan(false).await.unwrap();
    assert!(
        indexed_plan.contains("ScalarIndexQuery") && indexed_plan.contains("Fm"),
        "expected the FM index in the plan, got:\n{indexed_plan}"
    );
    let indexed = indexed_scan.try_into_batch().await.unwrap();

    let unindexed = dataset
        .scan()
        .use_scalar_index(false)
        .filter("contains(text, 'needle')")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let indexed_ids = indexed["id"]
        .as_primitive::<Int32Type>()
        .values()
        .iter()
        .copied()
        .collect::<BTreeSet<_>>();
    let unindexed_ids = unindexed["id"]
        .as_primitive::<Int32Type>()
        .values()
        .iter()
        .copied()
        .collect::<BTreeSet<_>>();

    assert_eq!(unindexed_ids, BTreeSet::from([1, 3, 5, 7]));
    assert_eq!(indexed_ids, unindexed_ids);
}

#[tokio::test]
async fn test_ngram_regex_index_scan() {
    use arrow::array::AsArray;

    // A small, fixed corpus written across multiple fragments so the ngram
    // index spans fragment boundaries.
    let values = [
        "rhino",       // 0
        "rhinos nose", // 1
        "cat",         // 2
        "dog",         // 3
        "cat dog",     // 4
        "elephant",    // 5
        "catalog",     // 6
        "scatter",     // 7
        "rhino horn",  // 8
        "mouse",       // 9
        "category",    // 10
        "dogma",       // 11
    ];
    let array = StringArray::from_iter_values(values);
    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "s",
        DataType::Utf8,
        false,
    )]));
    let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(array)]).unwrap();
    let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
    let write_params = WriteParams {
        max_rows_per_file: 4, // 12 rows -> 3 fragments
        ..Default::default()
    };
    let mut dataset = Dataset::write(reader, "memory://test_ngram_regex", Some(write_params))
        .await
        .unwrap();
    dataset
        .create_index(
            &["s"],
            IndexType::NGram,
            None,
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    assert!(
        dataset.get_fragments().len() > 1,
        "expected a multi-fragment dataset"
    );

    // Scan with `filter` and return the matched `s` values, sorted.
    async fn matched(dataset: &Dataset, filter: &str) -> Vec<String> {
        let mut scan = dataset.scan();
        scan.filter(filter).unwrap();
        let batches = scan
            .try_into_stream()
            .await
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        let mut out = Vec::new();
        for batch in batches {
            let col = batch.column_by_name("s").unwrap().as_string::<i32>();
            out.extend(col.iter().flatten().map(|s| s.to_string()));
        }
        out.sort();
        out
    }

    // `regexp_like`: a plain literal substring.
    assert_eq!(
        matched(&dataset, "regexp_like(s, 'rhino')").await,
        ["rhino", "rhino horn", "rhinos nose"]
    );
    // `regexp_match` (coerced to `IsNotNull(regexp_match(...))`) accelerates too.
    assert_eq!(
        matched(&dataset, "regexp_match(s, 'rhino')").await,
        ["rhino", "rhino horn", "rhinos nose"]
    );
    // Anchored: recheck must drop trigram false positives -- the `cat`
    // trigram also occurs in cat dog / catalog / scatter / category.
    assert_eq!(matched(&dataset, "regexp_like(s, 'cat$')").await, ["cat"]);
    // AND across `.*`: row 8 ("rhino horn") shares the rhino trigrams but
    // lacks the nose trigrams, so only "rhinos nose" survives.
    assert_eq!(
        matched(&dataset, "regexp_like(s, 'rhino.*nose')").await,
        ["rhinos nose"]
    );
    // Alternation.
    assert_eq!(
        matched(&dataset, "regexp_like(s, '(catalog|elephant)')").await,
        ["catalog", "elephant"]
    );
    // A non-accelerable pattern (no trigram derivable) still returns correct
    // results via a full recheck.
    assert_eq!(matched(&dataset, "regexp_like(s, 'o.m')").await, ["dogma"]);
    // The three-argument `regexp_like` flags path.
    assert_eq!(
        matched(&dataset, "regexp_like(s, 'RHINO', 'i')").await,
        ["rhino", "rhino horn", "rhinos nose"]
    );

    // Infix LIKE is accelerated through the same machinery (a plain-literal
    // `regexp_like` is rewritten to LIKE before it reaches the index).
    assert_eq!(
        matched(&dataset, "s LIKE '%rhino%'").await,
        ["rhino", "rhino horn", "rhinos nose"]
    );
    // Prefix LIKE: recheck drops "scatter", which contains the `cat` trigram
    // but does not start with "cat".
    assert_eq!(
        matched(&dataset, "s LIKE 'cat%'").await,
        ["cat", "cat dog", "catalog", "category"]
    );

    // The ngram index is actually engaged for every accelerated form.
    for filter in [
        "regexp_like(s, 'rhino')",
        "regexp_match(s, 'rhino')",
        "s LIKE '%rhino%'",
    ] {
        let mut scan = dataset.scan();
        scan.filter(filter).unwrap();
        let plan = scan.create_plan().await.unwrap();
        let plan_str = format!(
            "{}",
            datafusion::physical_plan::displayable(plan.as_ref()).indent(true)
        );
        assert!(
            plan_str.contains("ScalarIndexQuery") && plan_str.contains("NGram"),
            "expected ngram index usage for `{filter}`, got plan:\n{plan_str}"
        );
    }

    // The plan names the trigrams the index is asked for.
    let mut scan = dataset.scan();
    scan.filter("regexp_match(s, 'rhino.*(horn|nose)')")
        .unwrap();
    let plan = scan.explain_plan(true).await.unwrap();
    assert!(
        plan.contains("trigrams=(hin AND ino AND rhi AND ((hor AND orn) OR (nos AND ose)))"),
        "{plan}"
    );

    // contains with >= 3 characters (uses index)
    assert_eq!(
        matched(&dataset, "contains(s, 'rhino')").await,
        ["rhino", "rhino horn", "rhinos nose"]
    );
    assert_eq!(
        matched(&dataset, "contains(s, 'cat')").await,
        ["cat", "cat dog", "catalog", "category", "scatter"]
    );

    // contains with < 3 characters (must NOT use index, i.e., falls back to full scan, and returns correct results)
    assert_eq!(
        matched(&dataset, "contains(s, 'ca')").await,
        ["cat", "cat dog", "catalog", "category", "scatter"]
    );
    assert_eq!(
        matched(&dataset, "contains(s, 'a')").await,
        [
            "cat", "cat dog", "catalog", "category", "dogma", "elephant", "scatter"
        ]
    );

    // Verify index is used for contains >= 3 characters, but NOT used for < 3 characters
    for filter in ["contains(s, 'rhino')", "contains(s, 'cat')"] {
        let mut scan = dataset.scan();
        scan.filter(filter).unwrap();
        let plan = scan.create_plan().await.unwrap();
        let plan_str = format!(
            "{}",
            datafusion::physical_plan::displayable(plan.as_ref()).indent(true)
        );
        assert!(
            plan_str.contains("ScalarIndexQuery") && plan_str.contains("NGram"),
            "expected ngram index usage for `{filter}`, got plan:\n{plan_str}"
        );
    }
    for filter in ["contains(s, 'ca')", "contains(s, 'a')"] {
        let mut scan = dataset.scan();
        scan.filter(filter).unwrap();
        let plan = scan.create_plan().await.unwrap();
        let plan_str = format!(
            "{}",
            datafusion::physical_plan::displayable(plan.as_ref()).indent(true)
        );
        assert!(
            !plan_str.contains("ScalarIndexQuery"),
            "expected NO ngram index usage for `{filter}`, got plan:\n{plan_str}"
        );
    }
}

#[rstest]
#[tokio::test]
async fn test_regex_operators(#[values(false, true)] indexed: bool) {
    let batch = arrow_array::record_batch!((
        "s",
        Utf8,
        [
            Some("rhino"),
            Some("Rhinos nose"),
            Some("rhino horn"),
            Some("catalog"),
            None
        ]
    ))
    .unwrap();
    let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
    let mut dataset = Dataset::write(reader, "memory://", None).await.unwrap();
    if indexed {
        dataset
            .create_index(
                &["s"],
                IndexType::NGram,
                None,
                &ScalarIndexParams::default(),
                true,
            )
            .await
            .unwrap();
    }

    for (filter, expected, accelerated) in [
        ("s ~ 'rhino.*(horn|nose)'", vec!["rhino horn"], true),
        // `regexp_like` is simplified to `~` before it reaches the index.
        (
            "regexp_like(s, 'rhino.*(horn|nose)')",
            vec!["rhino horn"],
            true,
        ),
        (
            "s ~* 'RHINO.*(horn|nose)'",
            vec!["Rhinos nose", "rhino horn"],
            false,
        ),
        ("s !~ 'rhino'", vec!["Rhinos nose", "catalog"], false),
        ("s !~* 'rhino'", vec!["catalog"], false),
    ] {
        let mut scan = dataset.scan();
        scan.filter(filter).unwrap();
        let plan = scan.explain_plan(true).await.unwrap();
        if accelerated || !indexed {
            assert_eq!(plan.contains("ScalarIndexQuery"), indexed, "{plan}");
        }
        let batch = scan.try_into_batch().await.unwrap();
        let mut matched = batch["s"]
            .as_string::<i32>()
            .iter()
            .flatten()
            .collect::<Vec<_>>();
        matched.sort();
        assert_eq!(matched, expected, "{filter}");
    }
}

#[tokio::test]
async fn test_ngram_regex_non_accelerable_recheck() {
    // `a.b` yields no trigram, so the index returns "recheck everything".
    // This must still produce ALL correct matches across fragments, not an
    // empty set (a regression test for the AtLeast recheck path, which a
    // single-match case would not catch).
    let unit = ["acb", "dog", "axb", "cat", "qqq", "rhino"];
    let values: Vec<&str> = unit.iter().copied().cycle().take(60).collect();
    let array = StringArray::from_iter_values(values);
    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "text",
        DataType::Utf8,
        false,
    )]));
    let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(array)]).unwrap();
    let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
    let write_params = WriteParams {
        max_rows_per_file: 20, // 60 rows -> 3 fragments
        ..Default::default()
    };
    let mut dataset = Dataset::write(reader, "memory://test_ngram_regex_ne", Some(write_params))
        .await
        .unwrap();
    dataset
        .create_index(
            &["text"],
            IndexType::NGram,
            None,
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();

    async fn count(dataset: &Dataset, filter: &str) -> usize {
        let mut scan = dataset.scan();
        scan.filter(filter).unwrap();
        let batches = scan
            .try_into_stream()
            .await
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        batches.iter().map(|b| b.num_rows()).sum()
    }

    // "acb" and "axb" each appear 10 times in the 60 rows -> 20 matches.
    assert_eq!(count(&dataset, "regexp_match(text, 'a.b')").await, 20);
    assert_eq!(count(&dataset, "regexp_like(text, 'a.b')").await, 20);
}

/// Classes and case folds go through the index without losing a match.
#[rstest]
#[case::long_s("regexp_match(s, '(?i)strasse')", "Stra\u{17f}se")]
#[case::kelvin_sign("regexp_match(s, 'kelvin', 'i')", "\u{212a}ELVIN")]
#[case::accent("regexp_match(s, '[e\u{e9}]cole')", "\u{e9}cole")]
#[case::either_case("regexp_match(s, '[Cc]ataract')", "cataract")]
#[case::digit("regexp_match(s, 'ab[0-3]cd')", "ab2cd")]
#[case::repeated_group("regexp_match(s, '(ab|cd){2,}e')", "cdabcde")]
#[case::ilike("s ILIKE '%CATALOG%'", "Catalog")]
#[tokio::test]
async fn test_ngram_regex_classes(#[case] filter: &str, #[case] expected: &str) {
    let batch = arrow_array::record_batch!((
        "s",
        Utf8,
        [
            "Stra\u{17f}se",
            "\u{212a}ELVIN",
            "\u{e9}cole",
            "Catalog",
            "ab2cd",
            "cdabcde",
            "strap",
            "kelp",
            "colon",
            "cataract",
            "ab7cd",
            "abe"
        ]
    ))
    .unwrap();
    let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
    let mut dataset = Dataset::write(reader, "memory://", None).await.unwrap();
    dataset
        .create_index(
            &["s"],
            IndexType::NGram,
            None,
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();

    let mut scan = dataset.scan();
    scan.filter(filter).unwrap();
    let plan = scan.explain_plan(true).await.unwrap();
    assert!(plan.contains("ScalarIndexQuery"), "{plan}");
    let batch = scan.try_into_batch().await.unwrap();
    assert_eq!(
        batch["s"].as_string::<i32>().iter().collect::<Vec<_>>(),
        [Some(expected)]
    );
}

#[rstest]
#[case::short_unicode("éé", vec![0, 1], false)]
#[case::tokenizable_unicode("ééb", vec![0], true)]
#[case::punctuation("_k7", vec![5, 6, 7, 8], true)]
#[case::all_windows_filtered("_k7_", vec![8], true)]
#[case::partly_tokenizable("_k77", vec![6], true)]
#[case::only_punctuation("!!!", vec![9], true)]
#[case::no_matches("_x7", vec![], true)]
#[case::missing_trigram("ababaz9", vec![], true)]
#[case::repeated_trigrams("abababa", vec![13], true)]
#[tokio::test]
async fn test_ngram_contains_indexed_scan_matches_full_scan(
    #[case] needle: &str,
    #[case] expected_ids: Vec<u32>,
    #[case] is_index_used: bool,
    #[values(false, true)] has_stable_row_ids: bool,
) {
    let batch = arrow_array::record_batch!(
        (
            "id",
            UInt32,
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
        ),
        (
            "text",
            Utf8,
            vec![
                Some("ééb"),
                Some("aéé"),
                Some("abc"),
                Some("dog"),
                Some("éab"),
                Some("user_k7"),
                Some("user_k77"),
                Some("_k7"),
                Some("_k7_"),
                Some("!!!"),
                Some(""),
                None,
                Some("ababa"),
                Some("abababa"),
                Some("ABABABA"),
            ]
        )
    )
    .unwrap();
    let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
    let write_params = WriteParams {
        max_rows_per_file: 4,
        enable_stable_row_ids: has_stable_row_ids,
        ..Default::default()
    };
    let mut dataset = Dataset::write(reader, "memory://", Some(write_params))
        .await
        .unwrap();
    assert_eq!(dataset.get_fragments().len(), 4);
    dataset
        .create_index(
            &["text"],
            IndexType::NGram,
            None,
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();

    let filter = format!("contains(text, '{needle}')");
    let mut indexed_scan = dataset.scan();
    indexed_scan.filter(&filter).unwrap();
    let plan = indexed_scan.explain_plan(false).await.unwrap();
    assert_eq!(plan.contains("ScalarIndexQuery"), is_index_used, "{plan}");
    if is_index_used {
        assert!(plan.contains("NGram"), "{plan}");
    }

    let indexed = indexed_scan.try_into_batch().await.unwrap();
    let unindexed = dataset
        .scan()
        .use_scalar_index(false)
        .filter(&filter)
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(
        unindexed["id"].as_primitive::<UInt32Type>().values(),
        &expected_ids,
    );
    assert_eq!(indexed, unindexed);
}

#[tokio::test]
async fn test_like_prefix_with_btree_index() {
    // Create dataset with string data that has various prefixes
    // Avoid LIKE special characters (%, _) in data to keep tests simple
    let data = gen_batch()
        .col(
            "name",
            array::cycle_utf8_literals(&[
                "apple",
                "application",
                "app",
                "banana",
                "band",
                "testns1",
                "testns2",
                "test",
                "testing",
                "zoo",
            ]),
        )
        .col("id", array::step::<Int32Type>())
        .into_reader_rows(RowCount::from(100), BatchCount::from(1));

    let mut dataset = Dataset::write(data, "memory://test_like", None)
        .await
        .unwrap();

    // Create BTree index on string column
    dataset
        .create_index(
            &["name"],
            IndexType::BTree,
            None,
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();

    // Test 1: Verify LIKE 'app%' uses scalar index and returns correct results
    assert_plan_equals(
        &dataset,
        |scanner| scanner.filter("name LIKE 'app%'"),
        "LanceRead: uri=..., projection=[name, id], num_fragments=1, \
         range_before=None, range_after=None, row_id=false, row_addr=false, \
         full_filter=name LIKE Utf8(\"app%\"), refine_filter=--
           ScalarIndexQuery: query=[name LIKE 'app%']@name_idx(BTree), indexed_rows=100/100",
    )
    .await
    .unwrap();

    // Verify correct results for LIKE 'app%'
    let results = dataset
        .scan()
        .filter("name LIKE 'app%'")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let names: Vec<&str> = results
        .column_by_name("name")
        .unwrap()
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap()
        .iter()
        .map(|s| s.unwrap())
        .collect();
    // Should match: apple, application, app (repeated in cycle)
    assert!(names.iter().all(|n| n.starts_with("app")));
    assert!(!names.is_empty());

    // Test 2: Verify starts_with() uses scalar index (simple prefix without special chars)
    // Note: DataFusion optimizes starts_with() to LIKE before our index planning
    assert_plan_equals(
        &dataset,
        |scanner| scanner.filter("starts_with(name, 'ban')"),
        "LanceRead: uri=..., projection=[name, id], num_fragments=1, \
         range_before=None, range_after=None, row_id=false, row_addr=false, \
         full_filter=name LIKE Utf8(\"ban%\"), refine_filter=--
           ScalarIndexQuery: query=[name LIKE 'ban%']@name_idx(BTree), indexed_rows=100/100",
    )
    .await
    .unwrap();

    // Verify correct results for starts_with
    let results = dataset
        .scan()
        .filter("starts_with(name, 'ban')")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let names: Vec<&str> = results
        .column_by_name("name")
        .unwrap()
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap()
        .iter()
        .map(|s| s.unwrap())
        .collect();
    // Should match: banana, band
    assert!(names.iter().all(|n| n.starts_with("ban")));
    assert!(!names.is_empty());

    // Test 3: LIKE with pattern requiring refine (e.g., 'test%2')
    assert_plan_equals(
        &dataset,
        |scanner| scanner.filter("name LIKE 'test%2'"),
        "ProjectionExec: expr=[name@0 as name, id@1 as id]
  LanceRead: uri=..., projection=[name, id], num_fragments=1, \
range_before=None, range_after=None, row_id=true, row_addr=false, \
full_filter=name LIKE Utf8(\"test%2\"), refine_filter=name LIKE Utf8(\"test%2\")
ScalarIndexQuery: query=[name LIKE 'test%']@name_idx(BTree), indexed_rows=100/100",
    )
    .await
    .unwrap();

    // Verify correct results for LIKE 'test%2' (needs refine)
    let results = dataset
        .scan()
        .filter("name LIKE 'test%2'")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let names: Vec<&str> = results
        .column_by_name("name")
        .unwrap()
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap()
        .iter()
        .map(|s| s.unwrap())
        .collect();
    // Should match: testns2 (ends with '2')
    assert!(
        names
            .iter()
            .all(|n| n.starts_with("test") && n.ends_with("2"))
    );

    // Test 4: LIKE starting with wildcard should NOT use scalar index for pruning
    // Verify by checking the plan does NOT have ScalarIndexQuery
    let mut scanner = dataset.scan();
    scanner.filter("name LIKE '%app%'").unwrap();
    let plan = scanner.create_plan().await.unwrap();
    let plan_str = format!("{:?}", plan);
    assert!(
        !plan_str.contains("ScalarIndexQuery"),
        "LIKE '%app%' should not use scalar index, but got: {}",
        plan_str
    );

    // Verify correct results for LIKE '%app%'
    let results = dataset
        .scan()
        .filter("name LIKE '%app%'")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let names: Vec<&str> = results
        .column_by_name("name")
        .unwrap()
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap()
        .iter()
        .map(|s| s.unwrap())
        .collect();
    // Should match: apple, application, app (contain 'app')
    assert!(names.iter().all(|n| n.contains("app")));

    // Test 5: NOT LIKE should NOT use scalar index
    let mut scanner = dataset.scan();
    scanner.filter("name NOT LIKE 'app%'").unwrap();
    let plan = scanner.create_plan().await.unwrap();
    let plan_str = format!("{:?}", plan);
    assert!(
        !plan_str.contains("ScalarIndexQuery"),
        "NOT LIKE should not use scalar index, but got: {}",
        plan_str
    );
}

#[tokio::test]
async fn test_like_prefix_correctness_with_btree_index() {
    // Create dataset with deterministic string data for exact result verification
    let names: Vec<&str> = vec![
        "alpha", "alphabet", "beta", "gamma", "delta", "epsilon", "eta", "theta", "iota", "kappa",
    ];
    let data = RecordBatch::try_new(
        Arc::new(ArrowSchema::new(vec![
            ArrowField::new("name", DataType::Utf8, false),
            ArrowField::new("id", DataType::Int32, false),
        ])),
        vec![
            Arc::new(StringArray::from(names.clone())),
            Arc::new(Int32Array::from_iter_values(0..10)),
        ],
    )
    .unwrap();

    let reader = RecordBatchIterator::new(
        vec![Ok(data)],
        Arc::new(ArrowSchema::new(vec![
            ArrowField::new("name", DataType::Utf8, false),
            ArrowField::new("id", DataType::Int32, false),
        ])),
    );

    let mut dataset = Dataset::write(reader, "memory://test_like_correctness", None)
        .await
        .unwrap();

    // Create BTree index
    dataset
        .create_index(
            &["name"],
            IndexType::BTree,
            None,
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();

    // Test with index
    let with_index = dataset
        .scan()
        .filter("name LIKE 'alpha%'")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();

    // Test without index (for comparison)
    let without_index = dataset
        .scan()
        .use_scalar_index(false)
        .filter("name LIKE 'alpha%'")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();

    // Both should return same results: alpha, alphabet
    assert_eq!(with_index.num_rows(), without_index.num_rows());
    assert_eq!(with_index.num_rows(), 2);

    let with_index_names: BTreeSet<String> = with_index
        .column_by_name("name")
        .unwrap()
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap()
        .iter()
        .map(|s| s.unwrap().to_string())
        .collect();

    let without_index_names: BTreeSet<String> = without_index
        .column_by_name("name")
        .unwrap()
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap()
        .iter()
        .map(|s| s.unwrap().to_string())
        .collect();

    assert_eq!(with_index_names, without_index_names);
    assert_eq!(
        with_index_names,
        BTreeSet::from(["alpha".to_string(), "alphabet".to_string()])
    );

    // Test starts_with correctness
    let starts_with_result = dataset
        .scan()
        .filter("starts_with(name, 'e')")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();

    let starts_with_names: BTreeSet<String> = starts_with_result
        .column_by_name("name")
        .unwrap()
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap()
        .iter()
        .map(|s| s.unwrap().to_string())
        .collect();

    // Should match: epsilon, eta
    assert_eq!(
        starts_with_names,
        BTreeSet::from(["epsilon".to_string(), "eta".to_string()])
    );
}

#[tokio::test]
async fn test_like_prefix_with_zone_map() {
    use lance_index::scalar::BuiltinIndexType;

    // Create dataset with string data that has various prefixes
    let data = gen_batch()
        .col(
            "name",
            array::cycle_utf8_literals(&[
                "apple",
                "application",
                "app",
                "banana",
                "band",
                "testns1",
                "testns2",
                "test",
                "testing",
                "zoo",
            ]),
        )
        .col("id", array::step::<Int32Type>())
        .into_reader_rows(RowCount::from(100), BatchCount::from(1));

    let mut dataset = Dataset::write(data, "memory://test_like_zonemap", None)
        .await
        .unwrap();

    // Create ZoneMap index on string column
    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap);
    dataset
        .create_index(
            &["name"],
            IndexType::Scalar,
            Some("name_zonemap".to_string()),
            &params,
            true,
        )
        .await
        .unwrap();

    // Test 1: Verify LIKE 'app%' uses zone map index
    let mut scanner = dataset.scan();
    scanner.filter("name LIKE 'app%'").unwrap();
    let plan = scanner.create_plan().await.unwrap();
    let plan_str = format!("{:?}", plan);
    // Zone map uses ScalarIndexExec with LikePrefix query
    assert!(
        plan_str.contains("ScalarIndexExec") && plan_str.contains("LikePrefix"),
        "LIKE 'app%' should use zone map index with LikePrefix, but got: {}",
        plan_str
    );

    // Verify correct results for LIKE 'app%'
    let results = dataset
        .scan()
        .filter("name LIKE 'app%'")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let names: Vec<&str> = results
        .column_by_name("name")
        .unwrap()
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap()
        .iter()
        .map(|s| s.unwrap())
        .collect();
    assert!(names.iter().all(|n| n.starts_with("app")));
    assert!(!names.is_empty());

    // Test 2: Verify starts_with() uses zone map index
    let mut scanner = dataset.scan();
    scanner.filter("starts_with(name, 'ban')").unwrap();
    let plan = scanner.create_plan().await.unwrap();
    let plan_str = format!("{:?}", plan);
    assert!(
        plan_str.contains("ScalarIndexExec") && plan_str.contains("LikePrefix"),
        "starts_with should use zone map index with LikePrefix, but got: {}",
        plan_str
    );

    // Verify correct results
    let results = dataset
        .scan()
        .filter("starts_with(name, 'ban')")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let names: Vec<&str> = results
        .column_by_name("name")
        .unwrap()
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap()
        .iter()
        .map(|s| s.unwrap())
        .collect();
    assert!(names.iter().all(|n| n.starts_with("ban")));

    // Test 3: LIKE with refine pattern still uses zone map for prefix pruning
    let mut scanner = dataset.scan();
    scanner.filter("name LIKE 'test%2'").unwrap();
    let plan = scanner.create_plan().await.unwrap();
    let plan_str = format!("{:?}", plan);
    assert!(
        plan_str.contains("ScalarIndexExec") && plan_str.contains("LikePrefix"),
        "LIKE 'test%2' should use zone map index for prefix, but got: {}",
        plan_str
    );

    // Test 4: LIKE starting with wildcard should NOT use zone map
    let mut scanner = dataset.scan();
    scanner.filter("name LIKE '%app%'").unwrap();
    let plan = scanner.create_plan().await.unwrap();
    let plan_str = format!("{:?}", plan);
    assert!(
        !plan_str.contains("LikePrefix"),
        "LIKE '%app%' should not use LikePrefix index, but got: {}",
        plan_str
    );
}

/// Regression for over-matching on the zone-map recheck path: a literal prefix
/// containing LIKE metacharacters (`_`, `%`) must be matched literally, not as
/// wildcards. The indexed (recheck) result must equal the unindexed ground truth.
#[tokio::test]
async fn test_like_prefix_zone_map_escapes_metacharacters() {
    use lance_index::scalar::BuiltinIndexType;

    let names: Vec<&str> = vec!["a_b", "a_c", "axb", "a1c", "b%c", "bxc", "bcc", "zoo"];
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("name", DataType::Utf8, false),
        ArrowField::new("id", DataType::Int32, false),
    ]));
    let data = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(StringArray::from(names.clone())),
            Arc::new(Int32Array::from_iter_values(0..names.len() as i32)),
        ],
    )
    .unwrap();
    let reader = RecordBatchIterator::new(vec![Ok(data)], schema.clone());
    let mut dataset = Dataset::write(reader, "memory://test_like_zonemap_escape", None)
        .await
        .unwrap();

    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap);
    dataset
        .create_index(
            &["name"],
            IndexType::Scalar,
            Some("name_zonemap".to_string()),
            &params,
            true,
        )
        .await
        .unwrap();

    let collect_names = |batch: &RecordBatch| -> BTreeSet<String> {
        batch
            .column_by_name("name")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap()
            .iter()
            .map(|s| s.unwrap().to_string())
            .collect()
    };

    // Ensure the predicate actually exercises the zone-map LikePrefix recheck path.
    let mut scanner = dataset.scan();
    scanner.filter("starts_with(name, 'a_')").unwrap();
    let plan_str = format!("{:?}", scanner.create_plan().await.unwrap());
    assert!(
        plan_str.contains("LikePrefix"),
        "expected a zone-map LikePrefix plan, got: {plan_str}"
    );

    // `_` and `%` in the prefix are literal characters; the indexed result must match
    // the unindexed evaluation for each predicate (no wildcard over-match).
    for predicate in ["starts_with(name, 'a_')", "starts_with(name, 'b%')"] {
        let with_index = dataset
            .scan()
            .filter(predicate)
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        let without_index = dataset
            .scan()
            .use_scalar_index(false)
            .filter(predicate)
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(
            collect_names(&with_index),
            collect_names(&without_index),
            "indexed result over-matched for predicate `{predicate}`"
        );
    }

    // Explicit expectation so the intended (non-over-matching) result is obvious.
    let result = dataset
        .scan()
        .filter("starts_with(name, 'a_')")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(
        collect_names(&result),
        BTreeSet::from(["a_b".to_string(), "a_c".to_string()])
    );
}

/// A bitmap index cannot answer prefix queries, so `LIKE 'prefix%'` / `starts_with`
/// must fall back to ordinary filtering (returning correct results) instead of being
/// planned as a `LikePrefix` index scan that bitmap search would reject.
#[tokio::test]
async fn test_like_prefix_bitmap_falls_back_to_filter() {
    use lance_index::scalar::BuiltinIndexType;

    let names: Vec<&str> = vec!["apple", "app", "application", "banana", "band", "zoo"];
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("name", DataType::Utf8, false),
        ArrowField::new("id", DataType::Int32, false),
    ]));
    let data = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(StringArray::from(names.clone())),
            Arc::new(Int32Array::from_iter_values(0..names.len() as i32)),
        ],
    )
    .unwrap();
    let reader = RecordBatchIterator::new(vec![Ok(data)], schema.clone());
    let mut dataset = Dataset::write(reader, "memory://test_like_bitmap_fallback", None)
        .await
        .unwrap();

    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::Bitmap);
    dataset
        .create_index(
            &["name"],
            IndexType::Scalar,
            Some("name_bitmap".to_string()),
            &params,
            true,
        )
        .await
        .unwrap();

    // The predicate must not be planned as a LikePrefix index scan (bitmap rejects it).
    let mut scanner = dataset.scan();
    scanner.filter("name LIKE 'app%'").unwrap();
    let plan_str = format!("{:?}", scanner.create_plan().await.unwrap());
    assert!(
        !plan_str.contains("LikePrefix"),
        "bitmap LIKE must not use a LikePrefix index scan, got: {plan_str}"
    );

    let collect_names = |batch: &RecordBatch| -> BTreeSet<String> {
        batch
            .column_by_name("name")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap()
            .iter()
            .map(|s| s.unwrap().to_string())
            .collect()
    };

    // And it must execute successfully with correct results (previously errored).
    let result = dataset
        .scan()
        .filter("name LIKE 'app%'")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(
        collect_names(&result),
        BTreeSet::from([
            "apple".to_string(),
            "app".to_string(),
            "application".to_string(),
        ])
    );

    let result = dataset
        .scan()
        .filter("starts_with(name, 'ban')")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(
        collect_names(&result),
        BTreeSet::from(["banana".to_string(), "band".to_string()])
    );
}

/// Build an in-memory dataset with a single `Dictionary(Int16, Utf8)` column.
/// The dictionary cycles through "a", "b", "c" so each value appears in a
/// predictable, repeated pattern.
async fn dictionary_string_dataset() -> Dataset {
    use arrow_array::{Int16Array, Int16DictionaryArray};

    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "etld",
        DataType::Dictionary(Box::new(DataType::Int16), Box::new(DataType::Utf8)),
        false,
    )]));

    let dictionary = Arc::new(StringArray::from(vec!["a", "b", "c"]));
    let indices = Int16Array::from((0..30).map(|i| i % 3).collect::<Vec<_>>());
    let dict_array = Int16DictionaryArray::try_new(indices, dictionary).unwrap();

    let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(dict_array)]).unwrap();
    let reader = RecordBatchIterator::new(vec![Ok(batch)], schema.clone());
    Dataset::write(reader, "memory://test_dict_filter", None)
        .await
        .unwrap()
}

/// Regression test for filtering a dictionary-encoded string column via the
/// SQL string path (`Scanner::filter`). This used to fail to plan with
/// "could not convert to literal of type 'Dictionary(Int16, Utf8)'".
#[tokio::test]
async fn test_filter_on_dictionary_string_column() {
    let dataset = dictionary_string_dataset().await;

    // Equality predicate.
    let count = dataset
        .scan()
        .filter("etld = 'a'")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap()
        .num_rows();
    assert_eq!(count, 10);

    // IN-list predicate.
    let count = dataset
        .scan()
        .filter("etld IN ('a', 'b')")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap()
        .num_rows();
    assert_eq!(count, 20);
}

/// An `IN`/`=` predicate on a dictionary column with a scalar index should be
/// pushed down to the index rather than falling back to a full scan.
#[tokio::test]
async fn test_dictionary_string_column_uses_scalar_index() {
    use lance_index::scalar::BuiltinIndexType;

    let mut dataset = dictionary_string_dataset().await;
    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::Bitmap);
    dataset
        .create_index(&["etld"], IndexType::Scalar, None, &params, true)
        .await
        .unwrap();

    let mut scanner = dataset.scan();
    scanner.filter("etld IN ('a', 'b')").unwrap();
    let plan = scanner.create_plan().await.unwrap();
    let plan_str = format!("{:?}", plan);
    assert!(
        plan_str.contains("ScalarIndexExec") || plan_str.contains("MaterializeIndex"),
        "IN on a dictionary column should use the scalar index, but got: {}",
        plan_str
    );

    let count = dataset
        .scan()
        .filter("etld IN ('a', 'b')")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap()
        .num_rows();
    assert_eq!(count, 20);
}

/// A LIKE prefix on a dictionary column must return the same rows through a
/// BTree index as through a scan.
#[tokio::test]
async fn test_like_prefix_on_dictionary_column_with_btree_index() {
    use arrow_array::{DictionaryArray, types::Int16Type};

    let fruits: DictionaryArray<Int16Type> = [
        Some("apple"),
        Some("apricot"),
        None,
        Some("banana"),
        Some("app"),
    ]
    .into_iter()
    .cycle()
    .take(30)
    .collect();
    let batch = RecordBatch::try_new(
        Arc::new(ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int32, false),
            ArrowField::new("fruit", fruits.data_type().clone(), true),
        ])),
        vec![
            Arc::new(Int32Array::from_iter_values(0..30)),
            Arc::new(fruits),
        ],
    )
    .unwrap();
    let schema = batch.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 10,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &["fruit"],
            IndexType::BTree,
            None,
            &ScalarIndexParams::for_builtin(BuiltinIndexType::BTree),
            false,
        )
        .await
        .unwrap();

    for filter in [
        "fruit LIKE 'ap%'",
        "fruit LIKE 'appl%'",
        "fruit LIKE 'b%'",
        "fruit LIKE 'c%'",
    ] {
        let mut full_scan = dataset.scan();
        full_scan
            .use_scalar_index(false)
            .filter(filter)
            .unwrap()
            .project(&["id"])
            .unwrap();
        let full = full_scan.try_into_batch().await.unwrap();
        let full_ids: Vec<i32> = full["id"].as_primitive::<Int32Type>().values().to_vec();

        let mut indexed_scan = dataset.scan();
        indexed_scan
            .filter(filter)
            .unwrap()
            .project(&["id"])
            .unwrap();
        let plan = indexed_scan.explain_plan(false).await.unwrap();
        assert!(
            plan.contains("ScalarIndexQuery") && plan.contains("BTree"),
            "filter {filter} must go through the BTree index: {plan}"
        );
        let indexed = indexed_scan.try_into_batch().await.unwrap();
        let indexed_ids: Vec<i32> = indexed["id"].as_primitive::<Int32Type>().values().to_vec();
        assert_eq!(
            indexed_ids, full_ids,
            "indexed and unindexed scans disagree for filter {filter}"
        );
    }
}

#[tokio::test]
async fn test_like_prefix_with_segmented_zone_map() {
    use lance_index::scalar::BuiltinIndexType;

    let data = gen_batch()
        .col(
            "name",
            array::cycle_utf8_literals(&[
                "apple",
                "application",
                "app",
                "banana",
                "band",
                "testns1",
                "testns2",
                "test",
                "testing",
                "zoo",
            ]),
        )
        .col("id", array::step::<Int32Type>())
        .into_reader_rows(RowCount::from(150), BatchCount::from(6));

    let write_params = WriteParams {
        max_rows_per_file: 25,
        max_rows_per_group: 10,
        ..Default::default()
    };

    let mut dataset = Dataset::write(
        data,
        "memory://test_like_segmented_zonemap",
        Some(write_params),
    )
    .await
    .unwrap();

    let fragments = dataset.get_fragments();
    assert!(fragments.len() > 1, "expected multiple fragments");

    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap);
    let mut segments = Vec::with_capacity(fragments.len());
    for fragment in &fragments {
        let mut builder = dataset.create_index_builder(&["name"], IndexType::Scalar, &params);
        builder = builder
            .name("name_zonemap".to_string())
            .fragments(vec![fragment.id() as u32]);
        segments.push(builder.execute_uncommitted().await.unwrap());
    }

    dataset
        .commit_existing_index_segments("name_zonemap", "name", segments)
        .await
        .unwrap();

    let committed = dataset.load_indices_by_name("name_zonemap").await.unwrap();
    assert_eq!(committed.len(), fragments.len());

    let mut scanner = dataset.scan();
    scanner.filter("name LIKE 'app%'").unwrap();
    let plan = scanner.create_plan().await.unwrap();
    let plan_str = format!("{:?}", plan);
    assert!(
        plan_str.contains("ScalarIndexExec") && plan_str.contains("LikePrefix"),
        "segmented zonemap should use LikePrefix pruning, but got: {}",
        plan_str
    );

    let with_index = dataset
        .scan()
        .filter("name LIKE 'app%'")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let without_index = dataset
        .scan()
        .use_scalar_index(false)
        .filter("name LIKE 'app%'")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();

    let with_index_ids = with_index
        .column_by_name("id")
        .unwrap()
        .as_primitive::<Int32Type>()
        .values()
        .iter()
        .copied()
        .collect::<BTreeSet<_>>();
    let without_index_ids = without_index
        .column_by_name("id")
        .unwrap()
        .as_primitive::<Int32Type>()
        .values()
        .iter()
        .copied()
        .collect::<BTreeSet<_>>();
    assert_eq!(with_index_ids, without_index_ids);
    assert!(!with_index_ids.is_empty());

    let names = with_index
        .column_by_name("name")
        .unwrap()
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap()
        .iter()
        .map(|value| value.unwrap())
        .collect::<Vec<_>>();
    assert!(names.iter().all(|name| name.starts_with("app")));
}

#[tokio::test]
async fn test_like_prefix_with_segmented_btree() {
    let data = gen_batch()
        .col(
            "name",
            array::cycle_utf8_literals(&[
                "apple",
                "application",
                "app",
                "banana",
                "band",
                "testns1",
                "testns2",
                "test",
                "testing",
                "zoo",
            ]),
        )
        .col("id", array::step::<Int32Type>())
        .into_reader_rows(RowCount::from(150), BatchCount::from(6));

    let write_params = WriteParams {
        max_rows_per_file: 25,
        max_rows_per_group: 10,
        ..Default::default()
    };

    let mut dataset = Dataset::write(
        data,
        "memory://test_like_segmented_btree",
        Some(write_params),
    )
    .await
    .unwrap();

    let fragments = dataset.get_fragments();
    assert!(fragments.len() > 1, "expected multiple fragments");

    let params = ScalarIndexParams::for_builtin(lance_index::scalar::BuiltinIndexType::BTree);
    let mut segments = Vec::with_capacity(fragments.len());
    for fragment in &fragments {
        let mut builder = dataset.create_index_builder(&["name"], IndexType::BTree, &params);
        builder = builder
            .name("name_btree".to_string())
            .fragments(vec![fragment.id() as u32]);
        segments.push(builder.execute_uncommitted().await.unwrap());
    }

    dataset
        .commit_existing_index_segments("name_btree", "name", segments)
        .await
        .unwrap();

    let committed = dataset.load_indices_by_name("name_btree").await.unwrap();
    assert_eq!(committed.len(), fragments.len());

    let mut scanner = dataset.scan();
    scanner.filter("name LIKE 'app%'").unwrap();
    let plan = scanner.create_plan().await.unwrap();
    let plan_str = format!("{:?}", plan);
    assert!(
        plan_str.contains("ScalarIndexExec") && plan_str.contains("LikePrefix(Utf8(\"app\"))"),
        "segmented btree should use scalar index pruning, but got: {}",
        plan_str
    );

    let with_index = dataset
        .scan()
        .filter("name LIKE 'app%'")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let without_index = dataset
        .scan()
        .use_scalar_index(false)
        .filter("name LIKE 'app%'")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();

    let with_index_ids = with_index
        .column_by_name("id")
        .unwrap()
        .as_primitive::<Int32Type>()
        .values()
        .iter()
        .copied()
        .collect::<BTreeSet<_>>();
    let without_index_ids = without_index
        .column_by_name("id")
        .unwrap()
        .as_primitive::<Int32Type>()
        .values()
        .iter()
        .copied()
        .collect::<BTreeSet<_>>();
    assert_eq!(with_index_ids, without_index_ids);
    assert!(!with_index_ids.is_empty());

    let names = with_index
        .column_by_name("name")
        .unwrap()
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap()
        .iter()
        .map(|value| value.unwrap())
        .collect::<Vec<_>>();
    assert!(names.iter().all(|name| name.starts_with("app")));
}

#[tokio::test]
async fn test_like_prefix_correctness_with_zone_map() {
    use lance_index::scalar::BuiltinIndexType;

    // Create dataset with deterministic string data for exact result verification
    let names: Vec<&str> = vec![
        "alpha", "alphabet", "beta", "gamma", "delta", "epsilon", "eta", "theta", "iota", "kappa",
    ];
    let data = RecordBatch::try_new(
        Arc::new(ArrowSchema::new(vec![
            ArrowField::new("name", DataType::Utf8, false),
            ArrowField::new("id", DataType::Int32, false),
        ])),
        vec![
            Arc::new(StringArray::from(names.clone())),
            Arc::new(Int32Array::from_iter_values(0..10)),
        ],
    )
    .unwrap();

    let reader = RecordBatchIterator::new(
        vec![Ok(data)],
        Arc::new(ArrowSchema::new(vec![
            ArrowField::new("name", DataType::Utf8, false),
            ArrowField::new("id", DataType::Int32, false),
        ])),
    );

    let mut dataset = Dataset::write(reader, "memory://test_like_correctness_zonemap", None)
        .await
        .unwrap();

    // Create ZoneMap index
    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap);
    dataset
        .create_index(
            &["name"],
            IndexType::Scalar,
            Some("name_zonemap".to_string()),
            &params,
            true,
        )
        .await
        .unwrap();

    // Test with zone map index
    let with_index = dataset
        .scan()
        .filter("name LIKE 'alpha%'")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();

    // Test without index (for comparison)
    let without_index = dataset
        .scan()
        .use_scalar_index(false)
        .filter("name LIKE 'alpha%'")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();

    // Both should return same results: alpha, alphabet
    assert_eq!(with_index.num_rows(), without_index.num_rows());
    assert_eq!(with_index.num_rows(), 2);

    let with_index_names: BTreeSet<String> = with_index
        .column_by_name("name")
        .unwrap()
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap()
        .iter()
        .map(|s| s.unwrap().to_string())
        .collect();

    let without_index_names: BTreeSet<String> = without_index
        .column_by_name("name")
        .unwrap()
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap()
        .iter()
        .map(|s| s.unwrap().to_string())
        .collect();

    assert_eq!(with_index_names, without_index_names);
    assert_eq!(
        with_index_names,
        BTreeSet::from(["alpha".to_string(), "alphabet".to_string()])
    );

    // Test starts_with correctness with zone map
    let starts_with_result = dataset
        .scan()
        .filter("starts_with(name, 'e')")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();

    let starts_with_names: BTreeSet<String> = starts_with_result
        .column_by_name("name")
        .unwrap()
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap()
        .iter()
        .map(|s| s.unwrap().to_string())
        .collect();

    // Should match: epsilon, eta
    assert_eq!(
        starts_with_names,
        BTreeSet::from(["epsilon".to_string(), "eta".to_string()])
    );
}

/// Zone map pruning over NaN-bearing float zones returns exactly what the
/// unindexed scan returns, for every filter shape, while really going
/// through the index.
#[tokio::test]
async fn test_zonemap_nan_scan_matches_unindexed_scan() {
    use arrow_array::Float32Array;

    let pos_nan = f32::from_bits(0x7FC0_0000);
    let pos_nan_payload = f32::from_bits(0x7FFF_FFFF);
    let neg_nan = f32::from_bits(0xFFC0_0000);
    let neg_nan_payload = f32::from_bits(0xFFFF_FFFF);

    // One fragment (= one zone) per value class: all positive NaNs, all
    // negative NaNs, NaN plus null, finite plus NaN, finite only.
    let values: Vec<Option<f32>> = vec![
        Some(pos_nan),
        Some(pos_nan_payload),
        Some(neg_nan),
        Some(neg_nan_payload),
        Some(neg_nan),
        None,
        Some(1.0),
        Some(pos_nan),
        Some(-5.0),
        Some(7.0),
    ];
    let ids: Vec<i32> = (0..values.len() as i32).collect();
    let batch = RecordBatch::try_new(
        Arc::new(ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int32, false),
            ArrowField::new("val", DataType::Float32, true),
        ])),
        vec![
            Arc::new(Int32Array::from(ids)),
            Arc::new(Float32Array::from(values)),
        ],
    )
    .unwrap();
    let schema = batch.schema();
    let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
    let mut dataset = Dataset::write(
        reader,
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.get_fragments().len(), 5);
    dataset
        .create_index(
            &["val"],
            IndexType::ZoneMap,
            None,
            &ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap),
            false,
        )
        .await
        .unwrap();

    for filter in [
        "val < 0.0",
        "val > 0.0",
        "val >= 0.0 AND val <= 5.0",
        "val <= -1.0",
        "val > 100.0",
        "val = 7.0",
        "val IS NULL",
    ] {
        let mut full_scan = dataset.scan();
        full_scan
            .use_scalar_index(false)
            .filter(filter)
            .unwrap()
            .project(&["id"])
            .unwrap();
        let full = full_scan.try_into_batch().await.unwrap();
        let full_ids: Vec<i32> = full["id"].as_primitive::<Int32Type>().values().to_vec();

        let mut indexed_scan = dataset.scan();
        indexed_scan
            .filter(filter)
            .unwrap()
            .project(&["id"])
            .unwrap();
        let plan = indexed_scan.explain_plan(false).await.unwrap();
        assert!(
            plan.contains("ScalarIndexQuery") && plan.contains("ZoneMap"),
            "filter {filter} must go through the zone map index: {plan}"
        );
        let indexed = indexed_scan.try_into_batch().await.unwrap();
        let indexed_ids: Vec<i32> = indexed["id"].as_primitive::<Int32Type>().values().to_vec();
        assert_eq!(
            indexed_ids, full_ids,
            "indexed and unindexed scans disagree for filter {filter}"
        );
    }
}

/// A negated FM predicate is NULL on NULL text rows, so neither a scan nor a
/// delete may select those rows.
#[tokio::test]
async fn test_fm_negated_contains_skips_null_rows() {
    let test_uri = TempStrDir::default();
    let batch = arrow_array::record_batch!(
        ("t", Utf8, [None, Some("needle"), Some("other")]),
        ("id", UInt64, [0, 1, 2])
    )
    .unwrap();
    let schema = batch.schema();
    let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
    let mut dataset = Dataset::write(reader, &test_uri, None).await.unwrap();
    let params = ScalarIndexParams::for_builtin(lance_index::scalar::BuiltinIndexType::Fm);
    dataset
        .create_index(&["t"], IndexType::Fm, None, &params, true)
        .await
        .unwrap();

    for (predicate, expected) in [
        ("contains(t, 'needle')", vec![1]),
        ("NOT contains(t, 'needle')", vec![2]),
        ("contains(t, 'needle') = false", vec![2]),
        ("NOT (contains(t, 'needle') OR contains(t, 'zzz'))", vec![2]),
        (
            "NOT (contains(t, 'needle') AND contains(t, 'eed'))",
            vec![2],
        ),
        ("NOT (NOT contains(t, 'needle'))", vec![1]),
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

    dataset.delete("NOT contains(t, 'needle')").await.unwrap();
    let mut scan = dataset.scan();
    let batch = scan
        .project(&["id"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(batch["id"].as_primitive::<UInt64Type>().values(), &[0, 1]);
}

#[tokio::test]
async fn test_fm_index_contains_empty_needle() {
    // Every non-null string contains the empty string, so no text index can
    // narrow `contains(text, '')` down; it must be left to a full scan.
    let batch = arrow_array::record_batch!(
        ("text", Utf8, [Some("alpha"), Some(""), None, Some("beta")]),
        ("id", Int32, [0, 1, 2, 3])
    )
    .unwrap();
    let schema = batch.schema();
    let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
    let mut dataset = Dataset::write(reader, "memory://", None).await.unwrap();
    let params = ScalarIndexParams::for_builtin(lance_index::scalar::BuiltinIndexType::Fm);
    dataset
        .create_index(&["text"], IndexType::Fm, None, &params, true)
        .await
        .unwrap();

    for (filter, uses_index, expected_ids) in [
        ("contains(text, '')", false, vec![0, 1, 3]),
        ("NOT contains(text, '')", false, vec![]),
        // A one-character needle is still answered by the index.
        ("contains(text, 'a')", true, vec![0, 3]),
    ] {
        let mut scan = dataset.scan();
        scan.filter(filter).unwrap();
        let plan = scan.explain_plan(false).await.unwrap();
        let batch = scan.try_into_batch().await.unwrap();
        let ids = batch["id"].as_primitive::<Int32Type>().values().to_vec();
        assert_eq!(ids, expected_ids, "wrong rows for {filter}");
        assert_eq!(
            plan.contains("ScalarIndexQuery"),
            uses_index,
            "unexpected plan for {filter}:\n{plan}"
        );
    }
}

#[rstest]
#[case::known_names(false)]
#[case::unknown_name(true)]
#[tokio::test]
async fn test_ignored_scalar_indices(#[case] include_unknown_name: bool) {
    use lance_index::scalar::BuiltinIndexType;

    let data = gen_batch()
        .col("a", array::step::<Int32Type>())
        .col("b", array::step::<Int32Type>())
        .into_reader_rows(RowCount::from(100), BatchCount::from(1));
    let mut dataset = Dataset::write(data, "memory://", None).await.unwrap();

    dataset
        .create_index(
            &["a"],
            IndexType::Scalar,
            Some("a_zonemap".to_string()),
            &ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap),
            false,
        )
        .await
        .unwrap();
    dataset
        .create_index(
            &["b"],
            IndexType::BTree,
            Some("b_btree".to_string()),
            &ScalarIndexParams::default(),
            false,
        )
        .await
        .unwrap();

    let mut default_scan = dataset.scan();
    default_scan.filter("a < 50 AND b < 50").unwrap();
    let default_plan = default_scan.explain_plan(true).await.unwrap();
    assert!(
        default_plan.contains("@a_zonemap(ZoneMap)"),
        "{default_plan}"
    );
    assert!(default_plan.contains("@b_btree(BTree)"), "{default_plan}");

    let mut ignore_a = dataset.scan();
    ignore_a
        .filter("a < 50 AND b < 50")
        .unwrap()
        .with_ignored_scalar_indices(if include_unknown_name {
            vec!["a_zonemap", "missing_index"]
        } else {
            vec!["a_zonemap"]
        });
    let ignore_a_plan = ignore_a.explain_plan(true).await.unwrap();
    assert!(
        !ignore_a_plan.contains("@a_zonemap(ZoneMap)"),
        "{ignore_a_plan}"
    );
    assert!(ignore_a_plan.contains("@b_btree(BTree)"), "{ignore_a_plan}");

    let result = ignore_a.try_into_batch().await.unwrap();
    assert_eq!(result.num_rows(), 50);

    let mut ignore_both = dataset.scan();
    ignore_both
        .filter("a < 50 AND b < 50")
        .unwrap()
        .with_ignored_scalar_indices(["a_zonemap", "b_btree"]);
    let ignore_both_plan = ignore_both.explain_plan(true).await.unwrap();
    assert!(
        !ignore_both_plan.contains("ScalarIndexQuery"),
        "{ignore_both_plan}"
    );
    let result = ignore_both.try_into_batch().await.unwrap();
    assert_eq!(result.num_rows(), 50);
}

/// A LIKE whose escape consumes an ordinary character (`a\b%` means "starts
/// with ab") or that runs escapes together (`\\\%` is the literal `\%`) must
/// return the same rows through an index as without one. The BTree answer
/// has no recheck, and a multi-fragment zone map prunes before its recheck.
#[rstest]
#[case::btree(IndexType::BTree, ScalarIndexParams::default())]
#[case::zonemap(
    IndexType::Scalar,
    ScalarIndexParams::for_builtin(lance_index::scalar::BuiltinIndexType::ZoneMap)
)]
#[tokio::test]
async fn test_like_prefix_escapes_match_unindexed_scan(
    #[case] index_type: IndexType,
    #[case] params: ScalarIndexParams,
) {
    // Two rows per fragment: the first holds only the "ab" rows, so a zone map
    // pruning on the wrong prefix skips it before its recheck can see them.
    let names = ["ab1", "ab2", r"a\b1", r"\%", r"\%x", "zz"];
    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "name",
        DataType::Utf8,
        false,
    )]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(StringArray::from(names.to_vec()))],
    )
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        "memory://test_like_prefix_escapes",
        Some(WriteParams {
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.get_fragments().len(), 3);
    dataset
        .create_index(&["name"], index_type, None, &params, true)
        .await
        .unwrap();

    let matched = async |filter: &str, use_index: bool| -> BTreeSet<String> {
        let batch = dataset
            .scan()
            .use_scalar_index(use_index)
            .filter(filter)
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        batch["name"]
            .as_string::<i32>()
            .iter()
            .map(|name| name.unwrap().to_string())
            .collect()
    };
    for (filter, expected) in [
        (r"name LIKE 'a\b%'", vec!["ab1", "ab2"]),
        (r"name LIKE '\\\%'", vec![r"\%"]),
    ] {
        let expected: BTreeSet<String> = expected.into_iter().map(String::from).collect();
        assert_eq!(
            matched(filter, false).await,
            expected,
            "{filter} without index"
        );
        assert_eq!(matched(filter, true).await, expected, "{filter} with index");
    }
}

#[rstest]
#[case::no_ignored_indices(vec![], false, 5)]
#[case::remaining_index(vec!["a_btree"], false, 5)]
#[case::all_ignored(vec!["a_btree", "b_btree"], false, 15)]
#[case::explicit_rows(vec!["a_btree", "b_btree"], true, 2)]
#[case::unknown_name(vec!["missing_index"], false, 5)]
#[tokio::test]
async fn test_fast_search_ignored_scalar_indices(
    #[case] ignored_names: Vec<&str>,
    #[case] restrict_rows: bool,
    #[case] expected_rows: usize,
) {
    let (_tmp_dir, schema, mut dataset) =
        make_scalar_filter_test_dataset(LanceFileVersion::Stable).await;
    for column in ["a", "b"] {
        dataset
            .create_index(
                &[column],
                IndexType::BTree,
                Some(format!("{column}_btree")),
                &ScalarIndexParams::default(),
                false,
            )
            .await
            .unwrap();
    }
    append_scalar_filter_test_data(&mut dataset, schema, 100, 110).await;

    let mut scanner = dataset.scan();
    scanner
        .filter("a >= 95 AND b >= 95")
        .unwrap()
        .with_ignored_scalar_indices(ignored_names)
        .fast_search();
    if restrict_rows {
        // The caller's selection must survive fallback, and its rows must
        // still be refined by the original expression (which excludes 90).
        scanner.with_row_id_prefilter(RowAddrMask::from_allowed(RowAddrTreeMap::from_iter([
            90u64, 97, 99,
        ])));
    }
    let batch = scanner.try_into_batch().await.unwrap();
    assert_eq!(batch.num_rows(), expected_rows);
    if restrict_rows {
        let values = batch["a"].as_primitive::<Int32Type>();
        assert_eq!(values.values().as_ref(), &[97, 99]);
    }
}

/// Arrow's `NullArray` has no validity buffer, so its `null_count()` is 0 and
/// `nulls()` is `None` although every value is NULL. A zone map over a
/// Null-typed column must still record those rows as NULL, or `IS NULL`
/// returns nothing and `IS NOT NULL` returns every row.
#[rstest]
#[tokio::test]
async fn test_zonemap_on_null_type_column_matches_unindexed_scan(
    #[values(false, true)] store_null_bitmap: bool,
    #[values(false, true)] use_seeds: bool,
    #[values(false, true)] use_stable_row_ids: bool,
    #[values(LanceFileVersion::V2_0, LanceFileVersion::Stable)] version: LanceFileVersion,
) {
    use arrow_array::NullArray;

    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        ArrowField::new("v", DataType::Null, true),
    ]));
    let make_batch = |ids: std::ops::Range<i32>| {
        let len = ids.len();
        RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from_iter_values(ids)),
                Arc::new(NullArray::new(len)),
            ],
        )
        .unwrap()
    };
    let write_params = |mode| WriteParams {
        max_rows_per_file: 4,
        mode,
        enable_stable_row_ids: use_stable_row_ids,
        data_storage_version: Some(version),
        ..Default::default()
    };
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(make_batch(0..10))], schema.clone()),
        "memory://",
        Some(write_params(crate::dataset::WriteMode::Create)),
    )
    .await
    .unwrap();
    let params =
        ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap).with_params(&serde_json::json!({
            "rows_per_zone": 3,
            "use_seeds": use_seeds,
            "store_null_bitmap": store_null_bitmap,
        }));
    dataset
        .create_index(&["v"], IndexType::ZoneMap, None, &params, false)
        .await
        .unwrap();

    // `expect_index` is false where the zone map covers no fragment. The
    // negated forms are exact, and so planned on the index, only with the
    // null bitmap.
    async fn check(dataset: &Dataset, stage: &str, expect_index: bool, store_null_bitmap: bool) {
        for filter in ["v IS NULL", "v IS NOT NULL", "NOT (v IS NULL)"] {
            let mut full_scan = dataset.scan();
            full_scan
                .use_scalar_index(false)
                .filter(filter)
                .unwrap()
                .project(&["id"])
                .unwrap();
            let full = full_scan.try_into_batch().await.unwrap();
            let mut full_ids = full["id"].as_primitive::<Int32Type>().values().to_vec();
            full_ids.sort_unstable();

            let mut indexed_scan = dataset.scan();
            indexed_scan
                .filter(filter)
                .unwrap()
                .project(&["id"])
                .unwrap();
            let plan = indexed_scan.explain_plan(false).await.unwrap();
            if expect_index && (store_null_bitmap || filter == "v IS NULL") {
                assert!(
                    plan.contains("ScalarIndexQuery") && plan.contains("ZoneMap"),
                    "{stage}: filter {filter} must go through the zone map index: {plan}"
                );
            }
            let indexed = indexed_scan.try_into_batch().await.unwrap();
            let mut indexed_ids = indexed["id"].as_primitive::<Int32Type>().values().to_vec();
            indexed_ids.sort_unstable();
            assert_eq!(
                indexed_ids, full_ids,
                "{stage}: indexed and unindexed scans disagree for filter {filter}"
            );
            let count = dataset.count_rows(Some(filter.to_string())).await.unwrap();
            assert_eq!(
                count,
                full_ids.len(),
                "{stage}: count_rows disagrees for filter {filter}"
            );
        }
    }

    check(&dataset, "fresh", true, store_null_bitmap).await;

    // New rows are added to the index by an incremental update.
    dataset.delete("id = 1 OR id = 6").await.unwrap();
    dataset
        .append(
            RecordBatchIterator::new(vec![Ok(make_batch(10..16))], schema.clone()),
            Some(write_params(crate::dataset::WriteMode::Append)),
        )
        .await
        .unwrap();
    check(&dataset, "unindexed append", true, store_null_bitmap).await;
    dataset
        .optimize_indices(&OptimizeOptions::default())
        .await
        .unwrap();
    check(&dataset, "optimized", true, store_null_bitmap).await;

    // Compaction rewrites every fragment, which the zone map then no longer
    // covers; the next optimize indexes the rewritten fragment.
    compact_files(&mut dataset, CompactionOptions::default(), None)
        .await
        .unwrap();
    check(&dataset, "compacted", false, store_null_bitmap).await;
    dataset
        .optimize_indices(&OptimizeOptions::default())
        .await
        .unwrap();
    check(&dataset, "compacted and optimized", true, store_null_bitmap).await;
}

/// A row deleted before a zone map is built on a
/// Null-typed column leaves a gap in the first zone's offsets. That zone stores
/// the number of rows it has as its null count, the stats API reports that
/// count, and an append plus `optimize_indices` keeps it, while the indexed
/// scans match the unindexed ones.
#[rstest]
#[tokio::test]
async fn test_zonemap_on_null_type_column_keeps_null_count_of_gapped_zone(
    #[values(false, true)] store_null_bitmap: bool,
) {
    use arrow_array::NullArray;

    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        ArrowField::new("v", DataType::Null, true),
    ]));
    let make_batch = |ids: std::ops::Range<i32>| {
        let len = ids.len();
        RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from_iter_values(ids)),
                Arc::new(NullArray::new(len)),
            ],
        )
        .unwrap()
    };
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(make_batch(0..6))], schema.clone()),
        "memory://",
        None,
    )
    .await
    .unwrap();
    dataset.delete("id = 1").await.unwrap();
    let params =
        ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap).with_params(&serde_json::json!({
            "rows_per_zone": 4,
            "store_null_bitmap": store_null_bitmap,
        }));
    dataset
        .create_index(
            &["v"],
            IndexType::ZoneMap,
            Some("v_idx".into()),
            &params,
            false,
        )
        .await
        .unwrap();

    async fn first_zone(dataset: &Dataset) -> (u32, u64) {
        let zones = dataset.statistics().zone_statistics("v_idx").await.unwrap();
        let null_count = zones["null_count"].as_primitive::<UInt32Type>().value(0);
        let length = zones["zone_length"].as_primitive::<UInt64Type>().value(0);
        (null_count, length)
    }

    async fn check(dataset: &Dataset, stage: &str, expected_nulls: usize) {
        for (filter, expected) in [
            ("v IS NULL", expected_nulls),
            ("v IS NOT NULL", 0),
            ("NOT (v IS NULL)", 0),
        ] {
            let mut full_scan = dataset.scan();
            full_scan.use_scalar_index(false).filter(filter).unwrap();
            let full = full_scan.try_into_batch().await.unwrap();
            let mut full_ids = full["id"].as_primitive::<Int32Type>().values().to_vec();
            full_ids.sort_unstable();
            assert_eq!(full_ids.len(), expected, "{stage}: full scan for {filter}");

            let mut indexed_scan = dataset.scan();
            indexed_scan.filter(filter).unwrap();
            let indexed = indexed_scan.try_into_batch().await.unwrap();
            let mut indexed_ids = indexed["id"].as_primitive::<Int32Type>().values().to_vec();
            indexed_ids.sort_unstable();
            assert_eq!(indexed_ids, full_ids, "{stage}: indexed scan for {filter}");
            assert_eq!(
                dataset.count_rows(Some(filter.to_string())).await.unwrap(),
                expected,
                "{stage}: count_rows for {filter}"
            );
        }
    }

    assert_eq!(first_zone(&dataset).await, (3, 4));
    check(&dataset, "fresh", 5).await;

    dataset
        .append(
            RecordBatchIterator::new(vec![Ok(make_batch(6..9))], schema.clone()),
            None,
        )
        .await
        .unwrap();
    dataset
        .optimize_indices(&OptimizeOptions::default())
        .await
        .unwrap();
    assert_eq!(first_zone(&dataset).await, (3, 4));
    check(&dataset, "optimized", 8).await;
}

/// Index files follow the dataset's data storage version, so a 2.3 dataset can
/// index its Decimal32 and Decimal64 columns. Each index must return the rows an
/// unindexed scan returns.
#[rstest]
#[tokio::test]
async fn test_decimal32_and_decimal64_scalar_indices_match_unindexed_scan(
    #[values(DataType::Decimal32(9, 2), DataType::Decimal64(18, 2))] data_type: DataType,
    #[values(
        BuiltinIndexType::BTree,
        BuiltinIndexType::Bitmap,
        BuiltinIndexType::ZoneMap
    )]
    index_type: BuiltinIndexType,
) {
    let units = (0..60_i64)
        .map(|i| (i % 10 != 0).then_some(i * 7 - 200))
        .collect::<Vec<_>>();
    let values: Arc<dyn Array> = match data_type {
        DataType::Decimal32(precision, scale) => Arc::new(
            Decimal32Array::from_iter(units.iter().map(|v| v.map(|v| v as i32)))
                .with_precision_and_scale(precision, scale)
                .unwrap(),
        ),
        DataType::Decimal64(precision, scale) => Arc::new(
            Decimal64Array::from_iter(units.iter().copied())
                .with_precision_and_scale(precision, scale)
                .unwrap(),
        ),
        _ => unreachable!(),
    };
    let batch = RecordBatch::try_from_iter([
        (
            "id",
            Arc::new(Int32Array::from_iter_values(0..60)) as Arc<dyn Array>,
        ),
        ("d", values),
    ])
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
        "memory://",
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_3),
            max_rows_per_file: 20,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &["d"],
            IndexType::Scalar,
            None,
            &ScalarIndexParams::for_builtin(index_type.clone()),
            true,
        )
        .await
        .unwrap();

    let mut scan = dataset.scan();
    scan.filter("d < 0").unwrap();
    let plan = scan.explain_plan(false).await.unwrap();
    assert!(plan.contains("ScalarIndexQuery"), "{index_type:?}: {plan}");

    let matched = async |filter: &str, use_index: bool| -> Vec<i32> {
        let batch = dataset
            .scan()
            .use_scalar_index(use_index)
            .filter(filter)
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        let mut ids = batch["id"].as_primitive::<Int32Type>().values().to_vec();
        ids.sort_unstable();
        ids
    };
    let in_range = |low: i64, high: i64| -> Vec<i32> {
        (0..60)
            .filter(|&i| units[i as usize].is_some_and(|v| (low..=high).contains(&v)))
            .collect()
    };
    for (filter, expected) in [
        ("d = -0.53", in_range(-53, -53)),
        ("d = 0.05", vec![]),
        ("d < 0", in_range(i64::MIN, -1)),
        ("d >= 1.5", in_range(150, i64::MAX)),
        ("d BETWEEN -1 AND 0.5", in_range(-100, 50)),
        (
            "d IN (-0.53, 1.71)",
            [in_range(-53, -53), in_range(171, 171)].concat(),
        ),
        ("d IS NULL", (0..60).step_by(10).collect()),
    ] {
        assert_eq!(
            matched(filter, false).await,
            expected,
            "{filter} without index"
        );
        assert_eq!(
            matched(filter, true).await,
            expected,
            "{filter} with {index_type:?}"
        );
    }
}

#[tokio::test]
async fn test_fm_and_json_fm_cold_index_statistics() {
    use crate::dataset::builder::DatasetBuilder;
    use crate::session::Session;
    use lance_arrow::ARROW_EXT_NAME_KEY;
    use lance_arrow::json::ARROW_JSON_EXT_NAME;
    use std::collections::HashMap;

    let tmp_dir = TempStrDir::default();
    let plain_uri = format!("{}/plain_fm.lance", tmp_dir.as_str());
    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "text",
        DataType::Utf8,
        false,
    )]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(StringArray::from(vec![
            "svalbard archipelago",
            "arctic ocean",
            "united states",
        ]))],
    )
    .unwrap();
    let mut plain_ds = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        &plain_uri,
        None,
    )
    .await
    .unwrap();
    let fm_params = ScalarIndexParams::for_builtin(BuiltinIndexType::Fm);
    plain_ds
        .create_index(
            &["text"],
            IndexType::Fm,
            Some("fm_idx".to_string()),
            &fm_params,
            false,
        )
        .await
        .unwrap();

    let cold_plain = DatasetBuilder::from_uri(&plain_uri)
        .with_session(Arc::new(Session::new(0, 0, Default::default())))
        .load()
        .await
        .unwrap();
    let plain_stats: serde_json::Value =
        serde_json::from_str(&cold_plain.index_statistics("fm_idx").await.unwrap()).unwrap();
    assert_eq!(plain_stats["name"], "fm_idx");
    assert_eq!(plain_stats["num_indices"], 1);
    assert_eq!(plain_stats["num_indexed_rows"], 3);
    assert_eq!(plain_stats["indices"][0]["type"], "Fm");
    assert_eq!(plain_stats["indices"][0]["total_docs"], 3);
    assert!(
        plain_stats["indices"][0]["total_bwt_len"]
            .as_u64()
            .unwrap_or(0)
            > 0,
        "expected positive total_bwt_len in cold plain FM statistics: {plain_stats}"
    );

    let json_uri = format!("{}/json_fm.lance", tmp_dir.as_str());
    let mut metadata = HashMap::new();
    metadata.insert(
        ARROW_EXT_NAME_KEY.to_string(),
        ARROW_JSON_EXT_NAME.to_string(),
    );
    let json_schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("json", DataType::Utf8, false).with_metadata(metadata),
    ]));
    let json_data = RecordBatch::try_new(
        json_schema.clone(),
        vec![Arc::new(StringArray::from(vec![
            r#"{"title": "svalbard archipelago"}"#,
            r#"{"title": "arctic ocean"}"#,
            r#"{"title": "united states"}"#,
        ]))],
    )
    .unwrap();
    let mut json_ds = Dataset::write(
        RecordBatchIterator::new([Ok(json_data)], json_schema),
        &json_uri,
        None,
    )
    .await
    .unwrap();
    let json_fm_params =
        ScalarIndexParams::new("json".to_string()).with_params(&serde_json::json!({
            "target_index_type": "fm",
            "path": "title",
        }));
    json_ds
        .create_index(
            &["json"],
            IndexType::Scalar,
            Some("json_fm_idx".to_string()),
            &json_fm_params,
            false,
        )
        .await
        .unwrap();

    let cold_json = DatasetBuilder::from_uri(&json_uri)
        .with_session(Arc::new(Session::new(0, 0, Default::default())))
        .load()
        .await
        .unwrap();
    let json_stats: serde_json::Value =
        serde_json::from_str(&cold_json.index_statistics("json_fm_idx").await.unwrap()).unwrap();
    assert_eq!(json_stats["name"], "json_fm_idx");
    assert_eq!(json_stats["num_indices"], 1);
    assert_eq!(json_stats["num_indexed_rows"], 3);
    assert_eq!(json_stats["indices"][0]["type"], "Fm");
    assert_eq!(json_stats["indices"][0]["total_docs"], 3);
    assert!(
        json_stats["indices"][0]["total_bwt_len"]
            .as_u64()
            .unwrap_or(0)
            > 0,
        "expected positive total_bwt_len in cold JSON-wrapped FM statistics: {json_stats}"
    );
}
