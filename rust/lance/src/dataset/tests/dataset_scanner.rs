// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashMap;
use std::sync::Arc;
use std::vec;

use crate::index::vector::VectorIndexParams;
use crate::io::exec::fts::FlatMatchFilterExec;
use datafusion::common::tree_node::{Transformed, TreeNode};
use datafusion::physical_plan::ExecutionPlan;
use lance_arrow::json::{ARROW_JSON_EXT_NAME, JsonArray, is_arrow_json_field, json_field};
use lance_arrow::{ARROW_EXT_NAME_KEY, FixedSizeListArrayExt, RecordBatchExt};

use crate::index::DatasetIndexExt;
use crate::index::frag_reuse_with_stable_row_ids::is_hidden_by_frag_reuse;
use arrow::compute::concat_batches;
use arrow::datatypes::Int32Type;
use arrow_array::cast::AsArray;
use arrow_array::{Array, ArrayRef, FixedSizeListArray, LargeListArray, ListArray, StructArray};
use arrow_array::{Decimal128Array, Float32Array, Int32Array, RecordBatch, RecordBatchIterator};
use arrow_array::{Int64Array, StringArray, UInt32Array, UInt64Array, record_batch};
use arrow_buffer::{NullBuffer, OffsetBuffer, ScalarBuffer};
use arrow_schema::{DataType, Field as ArrowField, Fields, Schema as ArrowSchema, SchemaRef};
use arrow_select::take::take_record_batch;
use futures::TryStreamExt;
use lance_arrow::SchemaExt;
use lance_core::cache::LanceCache;
use lance_core::utils::tracing::TRACE_EXECUTION;
use lance_datafusion::exec::{ExecutionSummaryCounts, execute_plan};
use lance_encoding::decoder::DecoderPlugins;
use lance_file::reader::{FileReader, FileReaderOptions, describe_encoding};
use lance_file::version::LanceFileVersion;
use lance_index::frag_reuse::FRAG_REUSE_INDEX_NAME;
use lance_index::optimize::OptimizeOptions;
use lance_index::scalar::inverted::{
    SCORE_FIELD,
    query::{FtsQuery, MatchQuery, Operator, PhraseQuery},
    tokenizer::InvertedIndexParams,
};
use lance_index::scalar::{FullTextSearchQuery, ScalarIndexParams};
use lance_index::{IndexType, vector::DIST_COL};
use lance_io::scheduler::{ScanScheduler, SchedulerConfig};
use lance_io::utils::CachedFileSize;
use lance_linalg::distance::MetricType;
use uuid::Uuid;

use crate::dataset::index::frag_reuse::cleanup_frag_reuse_index;
use crate::dataset::optimize::remapping::remap_column_index;
use crate::dataset::optimize::{CompactionOptions, compact_files};
use crate::dataset::scanner::{ColumnOrdering, DatasetRecordBatchStream, QueryFilter};
use crate::dataset::transaction::{Operation, RewriteGroup, Transaction};
use crate::dataset::write::CommitBuilder;
use crate::dataset::write::WriteParams;
use crate::dataset::{ColumnAlteration, NewColumnTransform};
use crate::index::frag_reuse::frag_reuse_entry_appending;
use crate::index::frag_reuse_reader::tests::prepare_partition;
use crate::{Dataset, Error};
use lance_index::vector::ivf::IvfBuildParams;
use lance_index::vector::pq::PQBuildParams;
use lance_index::vector::{DEFAULT_QUERY_PARALLELISM, Query};
use lance_table::format::Fragment;
use pretty_assertions::assert_eq;
use rstest::rstest;
use tracing_mock::{expect, subscriber};

/// `_rowaddr` and row counts come back from a scan that a scalar index serves, on the
/// fragments the index covers and on the one appended after it was built.
#[rstest]
#[tokio::test]
async fn test_scalar_indexed_scan_row_address(
    #[values(LanceFileVersion::Legacy, LanceFileVersion::Stable)] version: LanceFileVersion,
    #[values(IndexType::BTree, IndexType::ZoneMap)] index_type: IndexType,
    #[values(false, true)] enable_stable_row_ids: bool,
    #[values(false, true)] append: bool,
) {
    use arrow::datatypes::UInt64Type;
    use lance_core::ROW_ADDR;
    use lance_core::utils::address::RowAddress;

    let batch = record_batch!(("i", Int32, (0..20).collect::<Vec<_>>())).unwrap();
    let schema = batch.schema();
    let params = WriteParams {
        max_rows_per_file: 10,
        data_storage_version: Some(version),
        enable_stable_row_ids,
        ..Default::default()
    };
    let reader = RecordBatchIterator::new([Ok(batch)], schema.clone());
    let mut dataset = Dataset::write(reader, "memory://", Some(params))
        .await
        .unwrap();
    dataset
        .create_index(
            &["i"],
            index_type,
            None,
            &ScalarIndexParams::for_builtin(index_type.try_into().unwrap()),
            true,
        )
        .await
        .unwrap();
    if append {
        let batch = record_batch!(("i", Int32, (20..30).collect::<Vec<_>>())).unwrap();
        let reader = RecordBatchIterator::new([Ok(batch)], schema);
        dataset.append(reader, None).await.unwrap();
    }

    let filter = "i >= 5";
    let end = if append { 30 } else { 20 };
    assert_eq!(
        dataset.count_rows(Some(filter.to_string())).await.unwrap(),
        end as usize - 5
    );

    let mut scanner = dataset.scan();
    scanner.with_row_address().filter(filter).unwrap();
    let batch = scanner.try_into_batch().await.unwrap();
    let values = batch["i"].as_primitive::<Int32Type>().values();
    let addrs = batch[ROW_ADDR].as_primitive::<UInt64Type>().values();
    let mut actual = values
        .iter()
        .copied()
        .zip(addrs.iter().copied())
        .collect::<Vec<_>>();
    actual.sort_unstable();
    let expected = (5..end)
        .map(|i| {
            let addr = RowAddress::new_from_parts(i as u32 / 10, i as u32 % 10);
            (i, u64::from(addr))
        })
        .collect::<Vec<_>>();
    assert_eq!(actual, expected);
}

#[rstest]
#[case::struct_null_check(false, "c IS NOT NULL", vec![0, 1, 2])]
#[case::struct_value(false, "c.t > 0", vec![1, 2])]
#[case::struct_null(false, "c IS NULL", vec![3])]
#[case::list_null_check(true, "c IS NOT NULL", vec![0, 1, 2])]
#[case::list_null(true, "c IS NULL", vec![3])]
#[tokio::test]
async fn test_partial_projection_with_filter_on_same_column(
    #[case] is_list: bool,
    #[case] filter: &str,
    #[case] expected_indices: Vec<u32>,
) {
    let children = record_batch!(
        ("t", Int32, [-1, 2, 3, 4]),
        ("b", Utf8, [Some("x"), Some("y"), None, Some("z")])
    )
    .unwrap();
    let item = StructArray::new(
        children.schema().fields().clone(),
        children.columns().to_vec(),
        Some(NullBuffer::from(vec![true, true, true, false])),
    );
    let c: ArrayRef = if is_list {
        Arc::new(ListArray::new(
            Arc::new(ArrowField::new("item", item.data_type().clone(), true)),
            OffsetBuffer::from_lengths([1, 0, 2, 1]),
            Arc::new(item),
            Some(NullBuffer::from(vec![true, true, true, false])),
        ))
    } else {
        Arc::new(item)
    };
    let batch = record_batch!(("k", Int32, [0, 1, 2, 3]))
        .unwrap()
        .try_with_column(ArrowField::new("c", c.data_type().clone(), true), c)
        .unwrap();
    let dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.get_fragments().len(), 2);

    let leaf = if is_list { "c.item.b" } else { "c.b" };
    let projection = dataset.schema().project(&["k", leaf]).unwrap();
    let expected_schema = ArrowSchema::from(&projection);
    let expected = batch.project_by_schema(&expected_schema).unwrap();
    let expected = take_record_batch(&expected, &UInt32Array::from(expected_indices)).unwrap();

    let mut scan = dataset.scan();
    scan.project_with_schema(&projection).unwrap();
    scan.filter(filter).unwrap();
    let result = scan.try_into_batch().await.unwrap();
    assert_eq!(result.schema().as_ref(), &expected_schema, "{filter}");
    assert_eq!(result, expected, "{filter}");
}

#[rstest]
#[case::disjoint_lists("x NOT IN (1, 2) OR x NOT IN (3, 4)", vec![1, 2, 3])]
#[case::negated_disjoint_lists("NOT (x IN (1, 2) AND x IN (3, 4))", vec![1, 2, 3])]
#[case::column_items("x IN (y, 100) AND x IN (z, 200)", vec![1])]
#[case::wrapped_equal_true("NOT ((x IN (1, 2) AND x IN (3, 4)) = TRUE)", vec![1, 2, 3])]
#[case::wrapped_in_true("(x NOT IN (1, 2) OR x NOT IN (3, 4)) IN (TRUE)", vec![1, 2, 3])]
#[tokio::test]
async fn test_filter_and_delete_with_two_in_lists(
    #[case] filter: &str,
    #[case] matching: Vec<i32>,
    #[values(false, true)] indexed: bool,
) {
    // SQL leaves the row whose `x` is NULL out of every filter.
    let batch = record_batch!(
        ("id", Int32, [1, 2, 3, 4]),
        ("x", Int32, [Some(1), Some(3), Some(5), None]),
        ("y", Int32, [1, 3, 9, 9]),
        ("z", Int32, [1, 9, 5, 9])
    )
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
        "memory://",
        None,
    )
    .await
    .unwrap();
    if indexed {
        dataset
            .create_index(
                &["x"],
                IndexType::BTree,
                None,
                &ScalarIndexParams::default(),
                false,
            )
            .await
            .unwrap();
    }

    let mut scan = dataset.scan();
    scan.filter(filter).unwrap();
    let result = scan.try_into_batch().await.unwrap();
    let ids = result["id"].as_primitive::<Int32Type>().values().to_vec();
    assert_eq!(ids, matching);

    dataset.delete(filter).await.unwrap();
    let kept = dataset.scan().try_into_batch().await.unwrap();
    let ids = kept["id"].as_primitive::<Int32Type>().values().to_vec();
    let expected = (1..=4)
        .filter(|id| !matching.contains(id))
        .collect::<Vec<_>>();
    assert_eq!(ids, expected);
}

/// A scan reports the most bytes its plan held reserved in DataFusion's memory
/// pool, to its stats callback and in its `lance::execution` event: a sort
/// reserves memory there, a plain scan reserves nothing.
#[rstest]
#[case::sorted(true)]
#[case::unsorted(false)]
#[tokio::test]
async fn test_scan_reports_peak_reserved_bytes(#[case] sorted: bool) {
    let batch = record_batch!(("k", Int32, [3, 1, 2, 0])).unwrap();
    let dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.get_fragments().len(), 2);
    let scan = || {
        let mut scan = dataset.scan();
        if sorted {
            scan.order_by(Some(vec![ColumnOrdering::asc_nulls_first("k".to_string())]))
                .unwrap();
        }
        scan
    };

    let summary = Arc::new(std::sync::Mutex::new(None));
    let mut reported_scan = scan();
    reported_scan.scan_stats_callback(Arc::new({
        let summary = Arc::clone(&summary);
        move |counts: &ExecutionSummaryCounts| *summary.lock().unwrap() = Some(counts.clone())
    }));
    let result = reported_scan.try_into_batch().await.unwrap();
    assert_eq!(result.num_rows(), 4);
    let peak = summary
        .lock()
        .unwrap()
        .take()
        .unwrap()
        .peak_reserved_bytes();
    assert_eq!(peak.map(|bytes| bytes > 0), Some(sorted), "{peak:?}");

    let peak_field = expect::field("peak_reserved_bytes");
    let peak_field = if sorted {
        peak_field
    } else {
        peak_field.with_value(&0usize)
    };
    let (subscriber, handle) = subscriber::mock()
        .with_filter(|metadata| metadata.target() == TRACE_EXECUTION)
        .event(expect::event().with_fields(peak_field))
        .run_with_handle();
    // While exactly one dispatcher is registered, tracing caches a callsite's
    // interest from the default dispatcher of the thread that fires it first,
    // so a scan finishing in a parallel test could disable the event for this
    // mock. A second live dispatcher makes tracing consult every registered one.
    let _second_dispatcher = tracing::Dispatch::new(tracing_subscriber::registry());
    let guard = tracing::subscriber::set_default(subscriber);
    scan().try_into_batch().await.unwrap();
    drop(guard);
    handle.assert_finished();
}

/// A null struct must not read back as a valid struct with null children.
///
/// A scan merges the per-column batches with `lance_arrow::merge`, which used to read an all-null
/// validity buffer as "this side carries no validity" and drop it. A filter that selects only null
/// rows leaves exactly that shape, so the scan reported those rows as valid while `IS NULL`
/// counted them as null. The dataset is created empty and then appended to because that is the
/// path this was found on, and the version is pinned because 2.0 does not encode struct validity.
#[tokio::test]
async fn test_filtered_scan_preserves_nullable_struct_validity() {
    let struct_fields = Fields::from(vec![
        ArrowField::new("a", DataType::Int64, true),
        ArrowField::new("b", DataType::Utf8, true),
    ]);
    let item_field = Arc::new(ArrowField::new(
        "item",
        DataType::Struct(struct_fields.clone()),
        true,
    ));
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::UInt64, false),
        ArrowField::new("s", DataType::Struct(struct_fields.clone()), true),
        ArrowField::new("l", DataType::List(item_field.clone()), true),
    ]));

    let empty = RecordBatch::new_empty(schema.clone());
    let reader = RecordBatchIterator::new([Ok(empty)], schema.clone());
    let mut dataset = Dataset::write(
        reader,
        "memory://",
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_1),
            ..WriteParams::default()
        }),
    )
    .await
    .unwrap();

    // Rows 100 and 177 are null in both nested columns while their children still carry values,
    // so losing the top-level validity turns them into valid values instead of null ones.
    let validity = NullBuffer::from(vec![false, true, false]);
    let structs = StructArray::new(
        struct_fields.clone(),
        vec![
            Arc::new(Int64Array::from(vec![Some(10), Some(11), Some(12)])),
            Arc::new(StringArray::from(vec![Some("x"), Some("y"), Some("z")])),
        ],
        Some(validity.clone()),
    );
    let items = StructArray::new(
        struct_fields.clone(),
        vec![
            Arc::new(Int64Array::from(vec![Some(20), Some(21), Some(22)])),
            Arc::new(StringArray::from(vec![Some("p"), Some("q"), Some("r")])),
        ],
        None,
    );
    let lists = ListArray::new(
        item_field,
        OffsetBuffer::new(ScalarBuffer::from(vec![0, 1, 2, 3])),
        Arc::new(items),
        Some(validity),
    );
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(UInt64Array::from(vec![100, 116, 177])),
            Arc::new(structs),
            Arc::new(lists),
        ],
    )
    .unwrap();
    dataset
        .append(
            Box::new(RecordBatchIterator::new([Ok(batch)], schema)),
            None,
        )
        .await
        .unwrap();

    for (id, expected_is_null) in [(100, true), (116, false), (177, true)] {
        let mut scan = dataset.scan();
        scan.filter(&format!("id = {id}")).unwrap();
        let batch = scan.try_into_batch().await.unwrap();
        let structs = batch["s"].as_struct();
        assert_eq!(structs.is_null(0), expected_is_null, "s, row id {id}");
        // A null struct masks its children, so both levels have to agree.
        assert_eq!(
            structs.column(0).is_null(0),
            expected_is_null,
            "s.a, row id {id}"
        );
        assert_eq!(
            batch["l"].as_list::<i32>().is_null(0),
            expected_is_null,
            "l, row id {id}"
        );
    }

    assert_eq!(
        dataset
            .count_rows(Some("s IS NULL".to_owned()))
            .await
            .unwrap(),
        2
    );
    assert_eq!(
        dataset
            .count_rows(Some("l IS NULL".to_owned()))
            .await
            .unwrap(),
        2
    );

    // A struct column added as all-nulls reaches the same merge through schema evolution, where
    // every row is null and there is no other side to recover the validity from.
    dataset
        .add_columns(
            NewColumnTransform::AllNulls(Arc::new(ArrowSchema::new(vec![ArrowField::new(
                "t",
                DataType::Struct(struct_fields),
                true,
            )]))),
            None,
            None,
        )
        .await
        .unwrap();
    let mut scan = dataset.scan();
    scan.filter("id = 116").unwrap();
    let batch = scan.try_into_batch().await.unwrap();
    assert!(batch["t"].as_struct().is_null(0));
    assert_eq!(
        dataset
            .count_rows(Some("t IS NULL".to_owned()))
            .await
            .unwrap(),
        3
    );
}

#[tokio::test]
async fn test_scan_wide_fixed_size_list_at_batch_boundary() {
    const DIM_A: usize = 140_000;
    const DIM_B: usize = 4_096;
    const SHORT_ROWS: usize = 68;
    const LONG_ROWS: usize = 128;

    fn make_batch(schema: SchemaRef, rows: usize, base: usize) -> RecordBatch {
        let values_a = Float32Array::from_iter_values(
            (0..rows * DIM_A).map(|idx| ((idx + base) % 1009) as f32 / 1009.0),
        );
        let values_b = Float32Array::from_iter_values(
            (0..rows * DIM_B).map(|idx| ((idx + base) % 251) as f32 / 251.0),
        );
        let arr_a = FixedSizeListArray::try_new_from_values(values_a, DIM_A as i32).unwrap();
        let arr_b = FixedSizeListArray::try_new_from_values(values_b, DIM_B as i32).unwrap();
        RecordBatch::try_new(schema, vec![Arc::new(arr_a), Arc::new(arr_b)]).unwrap()
    }

    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new(
            "a",
            DataType::FixedSizeList(
                Arc::new(ArrowField::new("item", DataType::Float32, true)),
                DIM_A as i32,
            ),
            true,
        ),
        ArrowField::new(
            "b",
            DataType::FixedSizeList(
                Arc::new(ArrowField::new("item", DataType::Float32, true)),
                DIM_B as i32,
            ),
            true,
        ),
    ]));

    let expected = make_batch(schema.clone(), LONG_ROWS, 17);
    let batches = vec![make_batch(schema.clone(), SHORT_ROWS, 0), expected.clone()];
    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema.clone());
    let write_params = WriteParams {
        data_storage_version: Some(LanceFileVersion::V2_1),
        ..WriteParams::default()
    };
    let dir = tempfile::tempdir().unwrap();
    let dataset = Dataset::write(reader, dir.path().to_str().unwrap(), Some(write_params))
        .await
        .unwrap();

    // The first column splits into 9 read chunks. The second column is a
    // higher-priority request that can reserve the remaining buffer while the
    // first column is still awaited.
    for use_row_target in [true, false] {
        let mut scanner = dataset.scan();
        scanner.io_buffer_size(70 * 1024 * 1024);
        if use_row_target {
            // Keep the whole output in one batch to exercise the original deadlock.
            scanner.batch_size(SHORT_ROWS + LONG_ROWS);
        }
        scanner
            .limit(Some(LONG_ROWS as i64), Some(SHORT_ROWS as i64))
            .unwrap();
        tokio::time::timeout(std::time::Duration::from_secs(20), async {
            let mut stream = scanner.try_into_stream().await.unwrap();
            let mut rows = 0;
            while let Some(batch) = stream.try_next().await.unwrap() {
                let count = batch.num_rows();
                if use_row_target {
                    assert_eq!(count, LONG_ROWS);
                } else {
                    assert!((1..LONG_ROWS).contains(&count));
                }
                assert_eq!(batch, expected.slice(rows, count));
                rows += count;
            }
            assert_eq!(rows, LONG_ROWS);
        })
        .await
        .expect("wide scan timed out");
    }
}

#[tokio::test]
async fn test_vector_filter_fts_search() {
    let dataset = prepare_query_filter_dataset().await;
    let schema: ArrowSchema = dataset.schema().into();

    let query_vector = Arc::new(Float32Array::from(vec![300f32, 300f32, 300f32, 300f32]));
    let vector_query = Query {
        column: "vector".to_string(),
        key: query_vector,
        k: 5,
        lower_bound: None,
        upper_bound: None,
        minimum_nprobes: 20,
        maximum_nprobes: None,
        search_effort: 0.5,
        ef: None,
        refine_factor: None,
        metric_type: Some(MetricType::L2),
        use_index: true,
        query_parallelism: DEFAULT_QUERY_PARALLELISM,
        dist_q_c: 0.0,
        approx_mode: Default::default(),
        segment_ef: Default::default(),
        rq_graph_scoring: Default::default(),
    };

    // Refine the approximate IVF-PQ distances so adjacent vectors have a
    // deterministic distance order for the strict assertion below.
    let mut case1_vector_query = vector_query.clone();
    case1_vector_query.refine_factor = Some(1);

    // Case 1: search with prefilter=true, query_filter=vector([300,300,300,300]).
    // Both rows have the same BM25 score, so the row address orders them.
    let mut scanner = dataset.scan();
    let stream = scanner
        .full_text_search(FullTextSearchQuery::new("text".to_string()))
        .unwrap()
        .prefilter(true)
        .filter_query(QueryFilter::Vector(case1_vector_query))
        .unwrap()
        .try_into_stream()
        .await
        .unwrap();
    check_results(
        stream,
        schema.try_with_column(SCORE_FIELD.clone()).unwrap().into(),
        &[299, 300],
    )
    .await;

    // Case 2: search with prefilter=true, query_filter=vector([300,300,300,300]), filter="category='geography'"
    let mut scanner = dataset.scan();
    let stream = scanner
        .full_text_search(FullTextSearchQuery::new("text".to_string()))
        .unwrap()
        .prefilter(true)
        .filter("category='geography'")
        .unwrap()
        .filter_query(QueryFilter::Vector(vector_query.clone()))
        .unwrap()
        .try_into_stream()
        .await
        .unwrap();
    check_results(
        stream,
        schema.try_with_column(SCORE_FIELD.clone()).unwrap().into(),
        &[300],
    )
    .await;

    // Case 3: search with prefilter=true, phrase query, query_filter=vector([300,300,300,300])
    let mut scanner = dataset.scan();
    let stream = scanner
        .full_text_search(FullTextSearchQuery::new_query(FtsQuery::Phrase(
            PhraseQuery::new("text".to_string()).with_column(Some("text".to_string())),
        )))
        .unwrap()
        .prefilter(true)
        .filter_query(QueryFilter::Vector(vector_query.clone()))
        .unwrap()
        .try_into_stream()
        .await
        .unwrap();
    check_results(
        stream,
        schema.try_with_column(SCORE_FIELD.clone()).unwrap().into(),
        &[299, 300],
    )
    .await;

    // Case 4: search with prefilter=true, phrase query, query_filter=vector([300,300,300,300]), filter="category='geography'"
    let mut scanner = dataset.scan();
    let stream = scanner
        .full_text_search(FullTextSearchQuery::new_query(FtsQuery::Phrase(
            PhraseQuery::new("text".to_string()).with_column(Some("text".to_string())),
        )))
        .unwrap()
        .prefilter(true)
        .filter_query(QueryFilter::Vector(vector_query.clone()))
        .unwrap()
        .filter("category='geography'")
        .unwrap()
        .try_into_stream()
        .await
        .unwrap();
    check_results(
        stream,
        schema.try_with_column(SCORE_FIELD.clone()).unwrap().into(),
        &[300],
    )
    .await;

    // Case 5: search with prefilter=false, phrase query, query_filter=vector([300,300,300,300])
    let mut scanner = dataset.scan();
    let stream = scanner
        .full_text_search(FullTextSearchQuery::new_query(FtsQuery::Phrase(
            PhraseQuery::new("text".to_string()).with_column(Some("text".to_string())),
        )))
        .unwrap()
        .prefilter(false)
        .filter_query(QueryFilter::Vector(vector_query.clone()))
        .unwrap()
        .try_into_stream()
        .await
        .unwrap();
    check_results(
        stream,
        schema.try_with_column(SCORE_FIELD.clone()).unwrap().into(),
        &[300, 299, 255, 254, 253],
    )
    .await;

    // Case 6: search with prefilter=false, phrase query, query_filter=vector([300,300,300,300]), filter="category='geography'"
    let mut scanner = dataset.scan();
    let stream = scanner
        .full_text_search(FullTextSearchQuery::new_query(FtsQuery::Phrase(
            PhraseQuery::new("text".to_string()).with_column(Some("text".to_string())),
        )))
        .unwrap()
        .prefilter(false)
        .filter("category='geography'")
        .unwrap()
        .filter_query(QueryFilter::Vector(vector_query.clone()))
        .unwrap()
        .try_into_stream()
        .await
        .unwrap();
    check_results(
        stream,
        schema.try_with_column(SCORE_FIELD.clone()).unwrap().into(),
        &[300, 255],
    )
    .await;

    // The scan's limit pages the results above. It must not cut the FTS
    // matches down before the vector query bounds them.
    let phrase_query = FullTextSearchQuery::new_query(FtsQuery::Phrase(
        PhraseQuery::new("text".to_string()).with_column(Some("text".to_string())),
    ));
    // Case 7: Case 3 with limit 2
    let mut scanner = dataset.scan();
    let stream = scanner
        .full_text_search(phrase_query.clone())
        .unwrap()
        .prefilter(true)
        .filter_query(QueryFilter::Vector(vector_query.clone()))
        .unwrap()
        .limit(Some(2), None)
        .unwrap()
        .try_into_stream()
        .await
        .unwrap();
    check_results(
        stream,
        schema.try_with_column(SCORE_FIELD.clone()).unwrap().into(),
        &[299, 300],
    )
    .await;

    // Case 8: Case 5 with limit 3
    let mut scanner = dataset.scan();
    let stream = scanner
        .full_text_search(phrase_query.clone())
        .unwrap()
        .prefilter(false)
        .filter_query(QueryFilter::Vector(vector_query.clone()))
        .unwrap()
        .limit(Some(3), None)
        .unwrap()
        .try_into_stream()
        .await
        .unwrap();
    check_results(
        stream,
        schema.try_with_column(SCORE_FIELD.clone()).unwrap().into(),
        &[300, 299, 255],
    )
    .await;

    // Case 9: Case 3 with limit 0
    let batch = dataset
        .scan()
        .full_text_search(phrase_query)
        .unwrap()
        .prefilter(true)
        .filter_query(QueryFilter::Vector(vector_query))
        .unwrap()
        .limit(Some(0), None)
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(batch.num_rows(), 0);
}

/// Rows the flat scorer reads come back in score order, so a limit keeps the
/// best ones: candidates of a vector filter, and text without an index.
#[rstest]
#[tokio::test]
async fn test_flat_fts_results_ranked_by_score(
    #[values(false, true)] indexed: bool,
    #[values(None, Some(2))] limit: Option<i64>,
) {
    // Every document has six words, so the ones that repeat "lance" more often
    // score higher. Row 5 does not match.
    let texts = [1, 3, 2, 5, 4, 0].map(|matches| {
        [vec!["lance"; matches], vec!["filler"; 6 - matches]]
            .concat()
            .join(" ")
    });
    let vectors = FixedSizeListArray::try_new_from_values(
        Float32Array::from_iter_values((0..6).flat_map(|i| [i as f32; 2])),
        2,
    )
    .unwrap();
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        ArrowField::new("vector", vectors.data_type().clone(), false),
        ArrowField::new("text", DataType::Utf8, false),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from_iter_values(0..6)),
            Arc::new(vectors),
            Arc::new(StringArray::from_iter_values(texts)),
        ],
    )
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        "memory://",
        None,
    )
    .await
    .unwrap();
    if indexed {
        dataset
            .create_index(
                &["text"],
                IndexType::Inverted,
                None,
                &InvertedIndexParams::default().with_position(true),
                true,
            )
            .await
            .unwrap();
    }

    // The four vectors nearest to the origin belong to rows 0 to 3.
    let vector_filter = Query {
        column: "vector".to_string(),
        key: Arc::new(Float32Array::from(vec![0.0, 0.0])),
        k: 4,
        lower_bound: None,
        upper_bound: None,
        minimum_nprobes: 1,
        maximum_nprobes: None,
        search_effort: 0.5,
        ef: None,
        refine_factor: None,
        metric_type: Some(MetricType::L2),
        use_index: true,
        query_parallelism: DEFAULT_QUERY_PARALLELISM,
        dist_q_c: 0.0,
        approx_mode: Default::default(),
        segment_ef: Default::default(),
        rq_graph_scoring: Default::default(),
    };
    let match_query =
        FtsQuery::Match(MatchQuery::new("lance".to_string()).with_column(Some("text".to_string())));
    // Only documents with at least two adjacent matches hold the phrase.
    let phrase_query = FtsQuery::Phrase(
        PhraseQuery::new("lance lance".to_string()).with_column(Some("text".to_string())),
    );
    let cases: [(FtsQuery, bool, &[i32]); 4] = [
        (match_query.clone(), false, &[3, 4, 1, 2, 0]),
        (match_query, true, &[3, 1, 2, 0]),
        (phrase_query.clone(), false, &[3, 4, 1, 2]),
        (phrase_query, true, &[3, 1, 2]),
    ];
    for (query, filtered, ranked) in cases {
        let mut scanner = dataset.scan();
        scanner
            .full_text_search(FullTextSearchQuery::new_query(query.clone()))
            .unwrap()
            .prefilter(true)
            .limit(limit, None)
            .unwrap();
        if filtered {
            scanner
                .filter_query(QueryFilter::Vector(vector_filter.clone()))
                .unwrap();
        }
        let result = scanner.try_into_batch().await.unwrap();
        let count = limit.map_or(ranked.len(), |limit| limit as usize);
        assert_eq!(
            result["id"].as_primitive::<Int32Type>().values(),
            &ranked[..count],
            "query={query:?}, vector filter={filtered}"
        );
    }
}

#[tokio::test]
async fn test_fts_filter_vector_search() {
    let dataset = prepare_query_filter_dataset().await;
    let schema: ArrowSchema = dataset.schema().into();

    // Assert filtering and exact distance order without depending on PQ's
    // approximate distances, which can tie for adjacent vectors.
    // Case 1: search with prefilter=true, query_filter=match("text")
    let query_vector = Float32Array::from(vec![300f32, 300f32, 300f32, 300f32]);
    let mut scanner = dataset.scan();
    let stream = scanner
        .nearest("vector", &query_vector, 5)
        .unwrap()
        .refine(1)
        .prefilter(true)
        .filter_query(QueryFilter::Fts(FullTextSearchQuery::new(
            "text".to_string(),
        )))
        .unwrap()
        .try_into_stream()
        .await
        .unwrap();
    check_results(
        stream,
        schema
            .try_with_column(ArrowField::new(DIST_COL, DataType::Float32, true))
            .unwrap()
            .into(),
        &[300, 299, 255, 254, 253],
    )
    .await;

    // Case 2: search with prefilter=true, query_filter=match("text"), filter="category='geography'"
    let mut scanner = dataset.scan();
    let stream = scanner
        .nearest("vector", &query_vector, 5)
        .unwrap()
        .refine(1)
        .prefilter(true)
        .filter("category='geography'")
        .unwrap()
        .filter_query(QueryFilter::Fts(FullTextSearchQuery::new(
            "text".to_string(),
        )))
        .unwrap()
        .try_into_stream()
        .await
        .unwrap();
    check_results(
        stream,
        schema
            .try_with_column(ArrowField::new(DIST_COL, DataType::Float32, true))
            .unwrap()
            .into(),
        &[300, 255, 252, 249, 246],
    )
    .await;

    // Case 3: search with prefilter=false, query_filter=match("text")
    let mut scanner = dataset.scan();
    let stream = scanner
        .nearest("vector", &query_vector, 5)
        .unwrap()
        .refine(1)
        .prefilter(false)
        .filter_query(QueryFilter::Fts(FullTextSearchQuery::new(
            "text".to_string(),
        )))
        .unwrap()
        .try_into_stream()
        .await
        .unwrap();
    check_results(
        stream,
        schema
            .try_with_column(ArrowField::new(DIST_COL, DataType::Float32, true))
            .unwrap()
            .into(),
        &[300, 299],
    )
    .await;

    // Case 4: search with prefilter=false, query_filter=match("text"), filter="category='geography'"
    let mut scanner = dataset.scan();
    let stream = scanner
        .nearest("vector", &query_vector, 5)
        .unwrap()
        .refine(1)
        .prefilter(false)
        .filter("category='geography'")
        .unwrap()
        .filter_query(QueryFilter::Fts(FullTextSearchQuery::new(
            "text".to_string(),
        )))
        .unwrap()
        .try_into_stream()
        .await
        .unwrap();
    check_results(
        stream,
        schema
            .try_with_column(ArrowField::new(DIST_COL, DataType::Float32, true))
            .unwrap()
            .into(),
        &[300],
    )
    .await;

    // Case 5: search with prefilter=false, query_filter=phrase("text")
    let mut scanner = dataset.scan();
    let stream = scanner
        .nearest("vector", &query_vector, 5)
        .unwrap()
        .prefilter(false)
        .filter_query(QueryFilter::Fts(FullTextSearchQuery::new_query(
            FtsQuery::Phrase(
                PhraseQuery::new("text".to_string()).with_column(Some("text".to_string())),
            ),
        )))
        .unwrap()
        .try_into_stream()
        .await;
    assert!(stream.is_err());

    // Case 6: search with prefilter=false, query_filter=phrase("text")
    let mut scanner = dataset.scan();
    let stream = scanner
        .nearest("vector", &query_vector, 5)
        .unwrap()
        .prefilter(false)
        .filter("category='geography'")
        .unwrap()
        .filter_query(QueryFilter::Fts(FullTextSearchQuery::new_query(
            FtsQuery::Phrase(
                PhraseQuery::new("text".to_string()).with_column(Some("text".to_string())),
            ),
        )))
        .unwrap()
        .try_into_stream()
        .await;
    assert!(stream.is_err());

    // Case 7: postfilter FTS filter with .limit(): the limit applies to the
    // rows the FTS filter keeps. The five nearest rows to [298; 4] are ids
    // 296..=300; 296..=298 hold "noop" text and are dropped by the filter. A
    // limit pushed below the filter would only let 298 and one of the tied
    // 297/299 reach it.
    let postfilter_query_vector = Float32Array::from(vec![298f32, 298f32, 298f32, 298f32]);
    let mut scanner = dataset.scan();
    let stream = scanner
        .nearest("vector", &postfilter_query_vector, 5)
        .unwrap()
        .refine(1)
        .prefilter(false)
        .filter_query(QueryFilter::Fts(FullTextSearchQuery::new(
            "text".to_string(),
        )))
        .unwrap()
        .limit(Some(2), None)
        .unwrap()
        .try_into_stream()
        .await
        .unwrap();
    check_results(
        stream,
        schema
            .try_with_column(ArrowField::new(DIST_COL, DataType::Float32, true))
            .unwrap()
            .into(),
        &[299, 300],
    )
    .await;

    // The scan's limit pages the results above. It must not cut the FTS
    // matches down before the vector search picks its neighbours from them.
    // Case 8: Case 1 with limit 3
    let mut scanner = dataset.scan();
    let stream = scanner
        .nearest("vector", &query_vector, 5)
        .unwrap()
        .refine(1)
        .prefilter(true)
        .filter_query(QueryFilter::Fts(FullTextSearchQuery::new(
            "text".to_string(),
        )))
        .unwrap()
        .limit(Some(3), None)
        .unwrap()
        .try_into_stream()
        .await
        .unwrap();
    check_results(
        stream,
        schema
            .try_with_column(ArrowField::new(DIST_COL, DataType::Float32, true))
            .unwrap()
            .into(),
        &[300, 299, 255],
    )
    .await;

    // Case 9: Case 1 with limit 0
    let batch = dataset
        .scan()
        .nearest("vector", &query_vector, 5)
        .unwrap()
        .refine(1)
        .prefilter(true)
        .filter_query(QueryFilter::Fts(FullTextSearchQuery::new(
            "text".to_string(),
        )))
        .unwrap()
        .limit(Some(0), None)
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(batch.num_rows(), 0);
}

/// A post-filter reads the JSONB a vector search carries, not JSON text.
#[rstest]
#[case::without_docs(&["id"])]
#[case::with_docs(&["id", "docs"])]
#[tokio::test]
async fn test_fts_json_postfilter_vector_search(#[case] projection: &[&str]) {
    let docs_field =
        ArrowField::new("docs", DataType::Utf8, true).with_metadata(HashMap::from([(
            ARROW_EXT_NAME_KEY.to_string(),
            ARROW_JSON_EXT_NAME.to_string(),
        )]));
    let docs: ArrayRef = Arc::new(StringArray::from(vec![
        Some(r#"{"t":"target"}"#),
        Some(r#"{"t":"other"}"#),
        Some(r#"{"t":"other target"}"#),
        None,
    ]));
    let vectors = FixedSizeListArray::try_new_from_values(
        Float32Array::from_iter_values((0..4).flat_map(|i| [i as f32; 2])),
        2,
    )
    .unwrap();
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        ArrowField::new("vector", vectors.data_type().clone(), false),
        docs_field,
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from_iter_values(0..4)),
            Arc::new(vectors),
            docs,
        ],
    )
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        "memory://",
        None,
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &["docs"],
            IndexType::Inverted,
            None,
            &InvertedIndexParams::default()
                .lance_tokenizer("json".to_string())
                .stem(false),
            true,
        )
        .await
        .unwrap();

    for prefilter in [true, false] {
        let query = MatchQuery::new("t,str,target".to_owned()).with_column(Some("docs".to_owned()));
        let mut scanner = dataset.scan();
        scanner
            .project(projection)
            .unwrap()
            .nearest("vector", &Float32Array::from(vec![0.0, 0.0]), 4)
            .unwrap()
            .prefilter(prefilter)
            .filter_query(QueryFilter::Fts(FullTextSearchQuery::new_query(
                FtsQuery::Match(query),
            )))
            .unwrap();
        let plan = scanner.explain_plan(false).await.unwrap();
        assert_eq!(plan.contains("FlatMatchFilter:"), !prefilter, "{plan}");
        let result = scanner.try_into_batch().await.unwrap();
        let mut ids = result["id"].as_primitive::<Int32Type>().values().to_vec();
        ids.sort_unstable();
        assert_eq!(ids, [0, 2], "prefilter={prefilter}\n{plan}");
    }
}

/// A NULL JSON row is no document on either path, also with a tokenizer that
/// reads the JSON as plain text: it would find `{}` in an empty object, and an
/// empty token in empty text. Same for JSON inside a struct (`info.docs`).
#[rstest]
#[case::json("json", "t,str,x", &[0])]
#[case::raw_text("text", "{}", &[0])]
#[case::raw_text_empty_query("text", "", &[])]
#[tokio::test]
async fn test_fts_json_postfilter_skips_null_rows(
    #[case] tokenizer: &str,
    #[case] text: &str,
    #[case] expected: &[i32],
    #[values(false, true)] nested: bool,
) {
    let docs_field =
        ArrowField::new("docs", DataType::Utf8, true).with_metadata(HashMap::from([(
            ARROW_EXT_NAME_KEY.to_string(),
            ARROW_JSON_EXT_NAME.to_string(),
        )]));
    let docs: ArrayRef = Arc::new(StringArray::from(vec![
        Some(if tokenizer == "json" {
            r#"{"t":"x"}"#
        } else {
            "{}"
        }),
        None,
        Some(r#"{"t":"y"}"#),
    ]));
    let (column, docs_field, docs) = if nested {
        let fields = Fields::from(vec![docs_field]);
        let info: ArrayRef = Arc::new(StructArray::new(fields.clone(), vec![docs], None));
        let info_field = ArrowField::new("info", DataType::Struct(fields), true);
        ("info.docs", info_field, info)
    } else {
        ("docs", docs_field, docs)
    };
    let vectors = FixedSizeListArray::try_new_from_values(
        Float32Array::from_iter_values((0..3).flat_map(|i| [i as f32; 2])),
        2,
    )
    .unwrap();
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        ArrowField::new("vector", vectors.data_type().clone(), false),
        docs_field,
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from_iter_values(0..3)),
            Arc::new(vectors),
            docs,
        ],
    )
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        "memory://",
        None,
    )
    .await
    .unwrap();
    let mut params = InvertedIndexParams::default()
        .lance_tokenizer(tokenizer.to_string())
        .stem(false);
    if tokenizer == "text" {
        params = params.base_tokenizer("raw".to_string());
    }
    dataset
        .create_index(&[column], IndexType::Inverted, None, &params, true)
        .await
        .unwrap();

    // The prefiltered search reads the index, which skips NULL rows; the
    // post-filter must agree with it.
    for prefilter in [true, false] {
        let query = MatchQuery::new(text.to_owned()).with_column(Some(column.to_owned()));
        let mut scanner = dataset.scan();
        scanner
            .project(&["id"])
            .unwrap()
            .nearest("vector", &Float32Array::from(vec![0.0, 0.0]), 3)
            .unwrap()
            .prefilter(prefilter)
            .filter_query(QueryFilter::Fts(FullTextSearchQuery::new_query(
                FtsQuery::Match(query),
            )))
            .unwrap();
        let plan = scanner.explain_plan(false).await.unwrap();
        assert_eq!(plan.contains("FlatMatchFilter:"), !prefilter, "{plan}");
        let result = scanner.try_into_batch().await.unwrap();
        let ids = result["id"].as_primitive::<Int32Type>().values().to_vec();
        assert_eq!(
            ids, expected,
            "nested={nested} prefilter={prefilter}\n{plan}"
        );
    }
}

#[rstest]
#[case::list(false)]
#[case::large_list(true)]
#[tokio::test]
async fn test_fts_list_postfilter_vector_search(#[case] is_large_list: bool) {
    async fn indexed_ids(dataset: &Dataset, query: FullTextSearchQuery) -> Vec<i32> {
        let result = dataset
            .scan()
            .project(&["id"])
            .unwrap()
            .full_text_search(query)
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        let mut ids = result["id"]
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap()
            .values()
            .to_vec();
        ids.sort_unstable();
        ids
    }

    async fn postfilter_ids(dataset: &Dataset, query: FullTextSearchQuery) -> Vec<i32> {
        let query_vector = Float32Array::from(vec![0.0, 0.0]);
        let mut scanner = dataset.scan();
        scanner
            .nearest("vector", &query_vector, 5)
            .unwrap()
            .prefilter(false)
            .filter_query(QueryFilter::Fts(query))
            .unwrap();
        let plan = scanner.explain_plan(false).await.unwrap();
        let post_filter_position = plan
            .find("FlatMatchFilter: column=docs")
            .expect("expected FTS to run as a flat match filter");
        let vector_search_position = plan
            .find("ANNSubIndex")
            .expect("expected the query to use the vector index");
        assert!(
            post_filter_position < vector_search_position,
            "expected FTS to wrap the vector search as a post-filter, got:\n{plan}"
        );
        let original = scanner.create_plan().await.unwrap();
        let original_schema = original.schema();
        let mut rebuilt_filters = 0;
        let rebuilt = original
            .transform_up(|plan| {
                if let Some(filter) = plan.downcast_ref::<FlatMatchFilterExec>() {
                    rebuilt_filters += 1;
                    let filter = FlatMatchFilterExec::try_new(
                        filter.children()[0].clone(),
                        filter.dataset().clone(),
                        filter.query().clone(),
                        filter.params().clone(),
                        filter.document_binding(),
                        filter.preset_segments().map(|segments| segments.to_vec()),
                    )?;
                    return Ok(Transformed::yes(Arc::new(filter) as Arc<dyn ExecutionPlan>));
                }
                Ok(Transformed::no(plan))
            })
            .unwrap()
            .data;
        assert_eq!(rebuilt_filters, 1);
        assert_eq!(rebuilt.schema(), original_schema);
        let batches: Vec<RecordBatch> = execute_plan(rebuilt, Default::default())
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let result = concat_batches(&original_schema, &batches).unwrap();
        let mut ids = result["id"]
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap()
            .values()
            .to_vec();
        ids.sort_unstable();
        ids
    }

    fn match_query(terms: &str, operator: Operator) -> FullTextSearchQuery {
        FullTextSearchQuery::new_query(FtsQuery::Match(
            MatchQuery::new(terms.to_owned())
                .with_column(Some("docs".to_owned()))
                .with_operator(operator),
        ))
    }

    let item_field = Arc::new(ArrowField::new("item", DataType::Utf8, true));
    let values = Arc::new(StringArray::from(vec![
        Some("target"),
        Some("alpha"),
        Some("beta"),
        Some(""),
        None,
        Some("target"),
    ])) as ArrayRef;
    let validity = Some(NullBuffer::from(vec![true, true, true, true, false]));
    let docs: ArrayRef = if is_large_list {
        Arc::new(LargeListArray::new(
            item_field.clone(),
            OffsetBuffer::new(ScalarBuffer::from(vec![0_i64, 2, 3, 3, 6, 6])),
            values,
            validity,
        ))
    } else {
        Arc::new(ListArray::new(
            item_field,
            OffsetBuffer::new(ScalarBuffer::from(vec![0_i32, 2, 3, 3, 6, 6])),
            values,
            validity,
        ))
    };
    let vectors = FixedSizeListArray::try_new_from_values(
        Float32Array::from(vec![0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0]),
        2,
    )
    .unwrap();
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        ArrowField::new("vector", vectors.data_type().clone(), false),
        ArrowField::new("docs", docs.data_type().clone(), true),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from_iter_values(0..5)),
            Arc::new(vectors),
            docs,
        ],
    )
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.get_fragments().len(), 3);

    dataset
        .create_index(
            &["docs"],
            IndexType::Inverted,
            None,
            &InvertedIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    dataset
        .create_index(
            &["vector"],
            IndexType::Vector,
            None,
            &VectorIndexParams::ivf_flat(1, MetricType::L2),
            true,
        )
        .await
        .unwrap();

    let query = match_query("target", Operator::Or);
    assert_eq!(indexed_ids(&dataset, query.clone()).await, [0, 3]);
    assert_eq!(postfilter_ids(&dataset, query).await, [0, 3]);

    let query = match_query("target alpha", Operator::And);
    assert_eq!(indexed_ids(&dataset, query.clone()).await, [0]);
    assert_eq!(postfilter_ids(&dataset, query).await, [0]);

    let query = match_query("target missing", Operator::And);
    assert!(indexed_ids(&dataset, query.clone()).await.is_empty());
    assert!(postfilter_ids(&dataset, query).await.is_empty());

    dataset
        .create_index(
            &["docs"],
            IndexType::Inverted,
            None,
            &InvertedIndexParams::default().base_tokenizer("raw".to_owned()),
            true,
        )
        .await
        .unwrap();
    let query = match_query("target", Operator::Or);
    assert_eq!(indexed_ids(&dataset, query.clone()).await, [3]);
    assert_eq!(postfilter_ids(&dataset, query).await, [3]);

    dataset
        .create_index(
            &["docs"],
            IndexType::Inverted,
            None,
            &InvertedIndexParams::code()
                .split_identifiers(true)
                .preserve_original(true),
            true,
        )
        .await
        .unwrap();
    let query = match_query("targetAlpha", Operator::And);
    assert_eq!(indexed_ids(&dataset, query.clone()).await, [0]);
    assert_eq!(postfilter_ids(&dataset, query).await, [0]);

    let fuzzy_query = FullTextSearchQuery::new_query(FtsQuery::Match(
        MatchQuery::new("targets".to_owned())
            .with_column(Some("docs".to_owned()))
            .with_fuzziness(Some(1)),
    ));
    let query_vector = Float32Array::from(vec![0.0, 0.0]);
    let mut scanner = dataset.scan();
    scanner
        .nearest("vector", &query_vector, 5)
        .unwrap()
        .prefilter(false)
        .filter_query(QueryFilter::Fts(fuzzy_query))
        .unwrap();
    let error = scanner.try_into_batch().await.unwrap_err();
    assert!(matches!(&error, Error::NotSupported { .. }));
    assert!(
        error
            .to_string()
            .contains("Fuzzy MatchQuery is not supported when FTS is used as a post-filter"),
        "unexpected error: {error}"
    );
}

/// The text of a post-filter can sit in a struct the vector search carries
/// completely, partly, or not at all.
#[rstest]
#[case::without_struct(&["id"])]
#[case::sibling_only(&["id", "docs.title"])]
#[case::whole_struct(&["id", "docs"])]
#[tokio::test]
async fn test_fts_nested_postfilter_vector_search(#[case] projection: &[&str]) {
    // Only `body` is searched, so a match in `title` must not count.
    let titles: ArrayRef = Arc::new(StringArray::from(vec!["a", "target", "c", "target"]));
    let bodies: ArrayRef = Arc::new(StringArray::from(vec![
        Some("target"),
        Some("other"),
        Some("other target"),
        None,
    ]));
    let docs = StructArray::from(vec![
        (
            Arc::new(ArrowField::new("title", DataType::Utf8, true)),
            titles,
        ),
        (
            Arc::new(ArrowField::new("body", DataType::Utf8, true)),
            bodies,
        ),
    ]);
    let docs_field = ArrowField::new("docs", docs.data_type().clone(), true);
    let docs: ArrayRef = Arc::new(docs);
    let vectors = FixedSizeListArray::try_new_from_values(
        Float32Array::from_iter_values((0..4).flat_map(|i| [i as f32; 2])),
        2,
    )
    .unwrap();
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        ArrowField::new("vector", vectors.data_type().clone(), false),
        docs_field,
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from_iter_values(0..4)),
            Arc::new(vectors),
            docs,
        ],
    )
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        "memory://",
        None,
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &["docs.body"],
            IndexType::Inverted,
            None,
            &InvertedIndexParams::default(),
            true,
        )
        .await
        .unwrap();

    for prefilter in [true, false] {
        let query = MatchQuery::new("target".to_owned()).with_column(Some("docs.body".to_owned()));
        let mut scanner = dataset.scan();
        scanner
            .project(projection)
            .unwrap()
            .nearest("vector", &Float32Array::from(vec![0.0, 0.0]), 4)
            .unwrap()
            .prefilter(prefilter)
            .filter_query(QueryFilter::Fts(FullTextSearchQuery::new_query(
                FtsQuery::Match(query),
            )))
            .unwrap();
        let plan = scanner.explain_plan(false).await.unwrap();
        assert_eq!(plan.contains("FlatMatchFilter:"), !prefilter, "{plan}");
        let result = scanner.try_into_batch().await.unwrap();
        let mut ids = result["id"].as_primitive::<Int32Type>().values().to_vec();
        ids.sort_unstable();
        assert_eq!(ids, [0, 2], "prefilter={prefilter}\n{plan}");
    }
}

#[tokio::test]
async fn test_scan_limit_offset_preserves_json_extension_metadata() {
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        json_field("meta", true),
    ]));

    let json_array = JsonArray::try_from_iter((0..50).map(|i| Some(format!(r#"{{"i":{i}}}"#))))
        .unwrap()
        .into_inner();
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from_iter_values(0..50)),
            Arc::new(json_array),
        ],
    )
    .unwrap();

    let reader = RecordBatchIterator::new(vec![Ok(batch)], schema.clone());
    let dataset = Dataset::write(reader, "memory://", None).await.unwrap();

    let mut scanner = dataset.scan();
    scanner.limit(Some(10), None).unwrap();
    let batch_no_offset = scanner.try_into_batch().await.unwrap();
    assert!(is_arrow_json_field(
        batch_no_offset.schema().field_with_name("meta").unwrap()
    ));

    let mut scanner = dataset.scan();
    scanner.limit(Some(10), Some(10)).unwrap();
    let batch_with_offset = scanner.try_into_batch().await.unwrap();
    assert!(is_arrow_json_field(
        batch_with_offset.schema().field_with_name("meta").unwrap()
    ));
    assert_eq!(batch_no_offset.schema(), batch_with_offset.schema());
}

#[tokio::test]
async fn test_scan_nested_arrow_json_extension_v2() {
    let mut json_metadata = HashMap::new();
    json_metadata.insert(
        ARROW_EXT_NAME_KEY.to_string(),
        ARROW_JSON_EXT_NAME.to_string(),
    );
    let item_fields = Fields::from(vec![
        Arc::new(ArrowField::new("uri", DataType::Utf8, false)),
        Arc::new(ArrowField::new("extra", DataType::Utf8, true).with_metadata(json_metadata)),
    ]);
    let item = Arc::new(ArrowField::new(
        "item",
        DataType::Struct(item_fields.clone()),
        true,
    ));
    let media_field = ArrowField::new("media", DataType::List(item.clone()), true);
    let schema = Arc::new(ArrowSchema::new(vec![media_field]));

    for version in [
        LanceFileVersion::V2_1,
        LanceFileVersion::V2_2,
        LanceFileVersion::V2_3,
    ] {
        let values = StructArray::new(
            item_fields.clone(),
            vec![
                Arc::new(StringArray::from(vec![Some("a.jpg"), Some("b.jpg")])) as Arc<dyn Array>,
                Arc::new(StringArray::from(vec![
                    Some(r#"{"codec":"h264"}"#),
                    None::<&str>,
                ])) as Arc<dyn Array>,
            ],
            None,
        );
        let media = ListArray::new(
            item.clone(),
            OffsetBuffer::new(ScalarBuffer::from(vec![0, 1, 2])),
            Arc::new(values),
            None,
        );
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(media)]).unwrap();
        let reader = RecordBatchIterator::new(vec![Ok(batch)].into_iter(), schema.clone());
        let write_params = WriteParams {
            data_storage_version: Some(version),
            ..WriteParams::default()
        };
        let uri = format!("memory://{}", Uuid::new_v4());
        let dataset = Dataset::write(reader, &uri, Some(write_params))
            .await
            .unwrap();

        let batch = dataset.scan().try_into_batch().await.unwrap();
        let batch_schema = batch.schema();
        let DataType::List(item) = batch_schema.field(0).data_type() else {
            panic!("expected media list field");
        };
        let DataType::Struct(fields) = item.data_type() else {
            panic!("expected media item struct");
        };
        assert!(is_arrow_json_field(&fields[1]));

        let media: &ListArray = batch.column(0).as_list();
        let items = media.values().as_struct();
        let extra = items
            .column(1)
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        assert!(extra.value(0).contains("h264"));
        assert!(extra.is_null(1));
    }
}

#[tokio::test]
async fn test_scan_miniblock_dictionary_out_of_line_bitpacking_does_not_panic() {
    let rows: usize = 10_000;
    let unique_values: usize = 2_000;
    let batch_size: usize = 8_192;

    let mut field_meta = HashMap::new();
    field_meta.insert(
        "lance-encoding:structural-encoding".to_string(),
        "miniblock".to_string(),
    );
    field_meta.insert(
        "lance-encoding:dict-size-ratio".to_string(),
        "0.99".to_string(),
    );

    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("d", DataType::UInt64, false).with_metadata(field_meta),
    ]));

    let values = (0..rows)
        .map(|i| (i % unique_values) as u64)
        .collect::<Vec<_>>();
    let batch =
        RecordBatch::try_new(schema.clone(), vec![Arc::new(UInt64Array::from(values))]).unwrap();

    let uri = format!("memory://{}", Uuid::new_v4());
    let reader = RecordBatchIterator::new(vec![Ok(batch)].into_iter(), schema.clone());

    let write_params = WriteParams {
        data_storage_version: Some(LanceFileVersion::V2_2),
        ..WriteParams::default()
    };
    let dataset = Dataset::write(reader, &uri, Some(write_params))
        .await
        .unwrap();

    let field_id = dataset.schema().field("d").unwrap().id as u32;
    let fragment = dataset.get_fragment(0).unwrap();
    let data_file = fragment.data_file_for_field(field_id).unwrap();
    let field_pos = data_file
        .fields
        .iter()
        .position(|id| *id == field_id as i32)
        .unwrap();
    let column_idx = data_file.column_indices[field_pos] as usize;

    let file_path = dataset.data_dir().join(data_file.path.as_str());
    let scheduler = ScanScheduler::new(
        dataset.table_state.storage.clone(),
        SchedulerConfig::max_bandwidth(&dataset.table_state.storage),
    );
    let file_scheduler = scheduler
        .open_file(&file_path, &CachedFileSize::unknown())
        .await
        .unwrap();

    let cache = LanceCache::with_capacity(8 * 1024 * 1024);
    let file_reader = FileReader::try_open(
        file_scheduler,
        None,
        Arc::<DecoderPlugins>::default(),
        &cache,
        FileReaderOptions::default(),
    )
    .await
    .unwrap();

    let col_meta = &file_reader.metadata().column_metadatas[column_idx];
    let encoding = describe_encoding(col_meta.pages.first().unwrap());
    assert!(
        encoding.contains("OutOfLineBitpacking") && encoding.contains("dictionary"),
        "Expected a mini-block dictionary page with out-of-line bitpacking, got: {encoding}"
    );

    let mut scanner = dataset.scan();
    scanner.batch_size(batch_size);
    scanner.project(&["d"]).unwrap();

    let mut stream = scanner.try_into_stream().await.unwrap();
    let batch = stream.try_next().await.unwrap().unwrap();
    assert_eq!(batch.num_columns(), 1);
}

async fn prepare_query_filter_dataset() -> Dataset {
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        ArrowField::new(
            "vector",
            DataType::FixedSizeList(
                Arc::new(ArrowField::new("item", DataType::Float32, true)),
                4,
            ),
            true,
        ),
        ArrowField::new("text", DataType::Utf8, false),
        ArrowField::new("category", DataType::Utf8, false),
    ]));

    // Prepare dataset
    let mut vectors = vec![];
    for i in 1..=300 {
        vectors.extend(vec![i as f32; 4]);
    }

    // id 256..298 has noop, others has text
    let mut text = vec![];
    for i in 1..=255 {
        text.push(format!("text {}", i));
    }
    for i in 256..=298 {
        text.push(format!("noop {}", i));
    }
    text.extend(vec!["text 299".to_string(), "text 300".to_string()]);

    let mut category = vec![];
    for i in 1..=300 {
        if i % 3 == 1 {
            category.push("literature".to_string());
        } else if i % 3 == 2 {
            category.push("science".to_string());
        } else {
            category.push("geography".to_string());
        }
    }

    let vectors = Float32Array::from(vectors);
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from_iter_values(1..=300)),
            Arc::new(FixedSizeListArray::try_new_from_values(vectors, 4).unwrap()),
            Arc::new(StringArray::from(text)),
            Arc::new(StringArray::from(category)),
        ],
    )
    .unwrap();

    let reader = RecordBatchIterator::new(vec![Ok(batch)], schema.clone());
    let mut dataset = Dataset::write(reader, "memory://", None).await.unwrap();

    // Create index
    let params = VectorIndexParams::with_ivf_pq_params(
        MetricType::L2,
        IvfBuildParams::new(2),
        PQBuildParams::new(4, 8),
    );
    dataset
        .create_index(&["vector"], IndexType::Vector, None, &params, true)
        .await
        .unwrap();

    dataset
        .create_index(
            &["text"],
            IndexType::Inverted,
            None,
            &InvertedIndexParams::default().with_position(true),
            true,
        )
        .await
        .unwrap();

    dataset
}

async fn check_results(
    stream: DatasetRecordBatchStream,
    expected_schema: SchemaRef,
    expected_ids: &[i32],
) {
    let results = stream.try_collect::<Vec<_>>().await.unwrap();
    let batch = concat_batches(&results[0].schema(), &results).unwrap();
    assert_eq!(batch.schema(), expected_schema);

    let ids = batch
        .column_by_name("id")
        .unwrap()
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap();
    assert_eq!(ids.values(), expected_ids);
}

/// Filter strings compare a decimal column with fractional literals exactly, as
/// TPC-H Q6 does, and a scalar index on the column answers them. Rows appended
/// after the index was built are answered by the scan.
#[tokio::test]
async fn test_decimal_column_filters_with_fractional_literals() {
    // Hundredths, NULL on every 7th row
    let discount = |id: i32| (id % 7 != 0).then_some(i128::from(id % 10));
    let batch = |ids: std::ops::Range<i32>| {
        let discounts = Decimal128Array::from_iter(ids.clone().map(discount))
            .with_precision_and_scale(15, 2)
            .unwrap();
        RecordBatch::try_from_iter(vec![
            (
                "id",
                Arc::new(Int32Array::from_iter_values(ids.clone())) as ArrayRef,
            ),
            ("discount", Arc::new(discounts) as ArrayRef),
            (
                "quantity",
                Arc::new(Int32Array::from_iter_values(ids)) as ArrayRef,
            ),
        ])
        .unwrap()
    };
    let reader = |ids| {
        let batch = batch(ids);
        RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema())
    };
    let params = WriteParams {
        max_rows_per_file: 20,
        ..Default::default()
    };
    let mut dataset = Dataset::write(reader(0..40), "memory://", Some(params))
        .await
        .unwrap();
    dataset
        .create_index(
            &["discount"],
            IndexType::BTree,
            None,
            &ScalarIndexParams::default(),
            false,
        )
        .await
        .unwrap();
    dataset.append(reader(40..60), None).await.unwrap();

    // Whether a row with this discount (in hundredths) and quantity matches
    type Matches = fn(Option<i128>, i32) -> bool;
    let cases: [(&str, Matches); 6] = [
        (
            "discount BETWEEN 0.05 AND 0.07 AND quantity < 24",
            |d, q| d.is_some_and(|d| (5..=7).contains(&d)) && q < 24,
        ),
        ("discount < 0.055", |d, _| d.is_some_and(|d| d <= 5)),
        ("discount > 0.055", |d, _| d.is_some_and(|d| d >= 6)),
        ("discount = 0.055", |_, _| false),
        ("discount != 0.055", |d, _| d.is_some()),
        ("discount IN (0.05, 0.070)", |d, _| {
            d == Some(5) || d == Some(7)
        }),
    ];
    for (filter, predicate) in cases {
        let expected = (0..60)
            .filter(|&id| predicate(discount(id), id))
            .collect::<Vec<_>>();
        let plan = dataset
            .scan()
            .filter(filter)
            .unwrap()
            .explain_plan(false)
            .await
            .unwrap();
        assert!(
            plan.contains("ScalarIndexQuery"),
            "`{filter}` should use the scalar index, got plan:\n{plan}"
        );
        for use_scalar_index in [true, false] {
            let mut scanner = dataset.scan();
            scanner
                .project(&["id"])
                .unwrap()
                .filter(filter)
                .unwrap()
                .use_scalar_index(use_scalar_index);
            let batch = scanner.try_into_batch().await.unwrap();
            let mut ids = batch["id"].as_primitive::<Int32Type>().values().to_vec();
            ids.sort_unstable();
            assert_eq!(ids, expected, "`{filter}`, index: {use_scalar_index}");
        }
    }

    // Write predicates take the same literals
    let deleted = (0..60)
        .filter(|&id| discount(id).is_some_and(|d| d <= 5))
        .count();
    dataset.delete("discount < 0.055").await.unwrap();
    assert_eq!(dataset.count_rows(None).await.unwrap(), 60 - deleted);
}

/// label, confidence, area
type Detection = (&'static str, f32, f32);
type Detections = Option<Vec<Option<Detection>>>;
type DetectionCheck = fn(i32, &Detections) -> bool;

const DETECTION_ROWS: i32 = 2000;

/// Row `id` of the `any_element` fixture: (width, detections). Rows 0 to 5 are
/// the edge cases; the rest are generated, with null lists and null detections.
fn detection_row(id: i32) -> (i32, Detections) {
    let det = |label: &'static str, confidence: f32, area: f32| Some((label, confidence, area));
    match id {
        // A low-confidence car next to a high-confidence person.
        0 => (
            3840,
            Some(vec![det("car", 0.30, 20000.0), det("person", 0.95, 5000.0)]),
        ),
        // Confidence exactly at the boundary.
        1 => (3840, Some(vec![det("car", 0.90, 20000.0)])),
        // The area condition holds on another detection.
        2 => (
            3840,
            Some(vec![det("car", 0.95, 9999.0), det("person", 0.1, 20000.0)]),
        ),
        // `carrot` is not `car`.
        3 => (3840, Some(vec![det("carrot", 0.99, 20000.0)])),
        4 => (3840, Some(vec![])),
        5 => (3840, None),
        _ => {
            let i = id as usize;
            let width = [1280, 1920, 2560, 3840][i % 4];
            if i % 97 == 13 {
                return (width, None);
            }
            let detections = (0..(i * 7) % 6)
                .map(|j| {
                    if (i + 3 * j).is_multiple_of(23) {
                        return None;
                    }
                    let label = ["car", "person", "truck", "carrot"][(i * 5 + j * 3) % 4];
                    let confidence = ((i * 37 + j * 11) % 101) as f32 / 100.0;
                    let area = ((i * 13 + j * 29) % 41) as f32 * 500.0;
                    det(label, confidence, area)
                })
                .collect();
            (width, Some(detections))
        }
    }
}

/// SQL three-valued `any_element` over a fixture row: a null detection makes
/// every comparison NULL.
fn any_detection(detections: &Detections, predicate: impl Fn(&Detection) -> bool) -> Option<bool> {
    let detections = detections.as_ref()?;
    let mut is_unknown = false;
    for detection in detections {
        match detection {
            Some(detection) if predicate(detection) => return Some(true),
            Some(_) => {}
            None => is_unknown = true,
        }
    }
    if is_unknown { None } else { Some(false) }
}

fn detection_batch(ids: std::ops::Range<i32>) -> RecordBatch {
    let fields = Fields::from(vec![
        ArrowField::new("label", DataType::Utf8, true),
        ArrowField::new("confidence", DataType::Float32, true),
        ArrowField::new("area", DataType::Float32, true),
    ]);
    let item = Arc::new(ArrowField::new(
        "item",
        DataType::Struct(fields.clone()),
        true,
    ));
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        ArrowField::new("width", DataType::Int32, false),
        ArrowField::new("detections", DataType::List(item.clone()), true),
    ]));
    let (mut labels, mut confidences, mut areas) = (vec![], vec![], vec![]);
    let (mut is_valid, mut lengths, mut is_list_valid, mut widths) =
        (vec![], vec![], vec![], vec![]);
    for id in ids.clone() {
        let (width, detections) = detection_row(id);
        widths.push(width);
        is_list_valid.push(detections.is_some());
        let detections = detections.unwrap_or_default();
        lengths.push(detections.len());
        for detection in detections {
            is_valid.push(detection.is_some());
            // A null detection hides values that would match every filter.
            let (label, confidence, area) = detection.unwrap_or(("car", 0.99, 99999.0));
            labels.push(label);
            confidences.push(confidence);
            areas.push(area);
        }
    }
    let elements = StructArray::try_new(
        fields,
        vec![
            Arc::new(StringArray::from(labels)) as ArrayRef,
            Arc::new(Float32Array::from(confidences)),
            Arc::new(Float32Array::from(areas)),
        ],
        Some(NullBuffer::from(is_valid)),
    )
    .unwrap();
    let detections = ListArray::try_new(
        item,
        OffsetBuffer::from_lengths(lengths),
        Arc::new(elements),
        Some(NullBuffer::from(is_list_valid)),
    )
    .unwrap();
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from_iter_values(ids)),
            Arc::new(Int32Array::from(widths)),
            Arc::new(detections),
        ],
    )
    .unwrap()
}

/// Three fragments with a BTree on `width`, and with `element_index` a
/// list-element index on `detections`, then a fourth fragment the indices do
/// not cover.
async fn detection_dataset(element_index: bool, enable_stable_row_ids: bool) -> Dataset {
    detection_dataset_with(element_index, enable_stable_row_ids, false).await
}

/// [`detection_dataset`]; with `tagged`, a stable partition of the three
/// fragments is committed before the indices exist, which gives the table a
/// tagged fragment reuse history.
async fn detection_dataset_with(
    element_index: bool,
    enable_stable_row_ids: bool,
    tagged: bool,
) -> Dataset {
    let params = WriteParams {
        max_rows_per_file: 500,
        enable_stable_row_ids,
        ..Default::default()
    };
    let indexed = detection_batch(0..1500);
    let schema = indexed.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(indexed)], schema.clone()),
        "memory://",
        Some(params.clone()),
    )
    .await
    .unwrap();
    if tagged {
        stable_partition(&mut dataset).await;
    }
    dataset
        .create_index(
            &["width"],
            IndexType::BTree,
            None,
            &ScalarIndexParams::default(),
            false,
        )
        .await
        .unwrap();
    if element_index {
        dataset
            .create_index(
                &["detections"],
                IndexType::Scalar,
                None,
                &ScalarIndexParams::new("listelement".to_string())
                    .with_params(&serde_json::json!({"keys": ["label", "confidence"]})),
                false,
            )
            .await
            .unwrap();
    }
    dataset
        .append(
            RecordBatchIterator::new(vec![Ok(detection_batch(1500..DETECTION_ROWS))], schema),
            Some(params),
        )
        .await
        .unwrap();
    // A partition leaves two fragments for the three it rewrote.
    assert_eq!(dataset.get_fragments().len(), if tagged { 3 } else { 4 });
    dataset
}

/// Partitions every live fragment into two destinations through the commit
/// path, recording a stable-partition transition (a tagged history).
async fn stable_partition(dataset: &mut Dataset) {
    let reserve = Transaction::new(
        dataset.manifest.version,
        Operation::ReserveFragments { num_fragments: 2 },
        None,
    );
    dataset
        .apply_commit(reserve, &Default::default(), &Default::default())
        .await
        .unwrap();
    let dest_base_id = dataset.manifest.max_fragment_id().unwrap() - 1;
    let old_fragments: Vec<Fragment> = dataset.fragments().iter().cloned().collect();
    let source_ids: Vec<u64> = old_fragments.iter().map(|fragment| fragment.id).collect();
    let (transition, new_fragments) = prepare_partition(dataset, &source_ids, dest_base_id).await;
    let read_version = dataset.manifest.version;
    let frag_reuse_index = Some(
        frag_reuse_entry_appending(dataset, vec![transition])
            .await
            .unwrap(),
    );
    *dataset = CommitBuilder::new(Arc::new(dataset.clone()))
        .execute(Transaction::new(
            read_version,
            Operation::Rewrite {
                groups: vec![RewriteGroup {
                    old_fragments,
                    new_fragments,
                }],
                rewritten_indices: vec![],
                frag_reuse_index,
            },
            None,
        ))
        .await
        .unwrap();
}

async fn any_element_ids(dataset: &Dataset, filter: &str, use_scalar_index: bool) -> Vec<i32> {
    scan_any_element_ids(dataset, filter, use_scalar_index, false).await
}

/// With `fast_search`, only the fragments the indices cover are read.
async fn scan_any_element_ids(
    dataset: &Dataset,
    filter: &str,
    use_scalar_index: bool,
    fast_search: bool,
) -> Vec<i32> {
    let mut scanner = dataset.scan();
    scanner
        .project(&["id"])
        .unwrap()
        .filter(filter)
        .unwrap()
        .use_scalar_index(use_scalar_index);
    if fast_search {
        scanner.fast_search();
    }
    let batch = scanner.try_into_batch().await.unwrap();
    let mut ids = batch["id"].as_primitive::<Int32Type>().values().to_vec();
    ids.sort_unstable();
    ids
}

/// The ids of the fixture rows `keep` selects.
fn detection_ids(keep: impl Fn(i32, &Detections) -> bool) -> Vec<i32> {
    (0..DETECTION_ROWS)
        .filter(|id| {
            let (width, detections) = detection_row(*id);
            keep(width, &detections)
        })
        .collect()
}

const CAR_ABOVE_09: &str = "any_element(detections, 'label = ''car'' AND confidence > 0.9')";

fn is_car_above_09(detection: &Detection) -> bool {
    detection.0 == "car" && detection.1 > 0.9
}

/// `exact`: whether a list-element index on `(label, confidence)` answers the
/// filter without a recheck.
#[rstest]
#[case::same_element(
    CAR_ABOVE_09,
    |_, d: &Detections| any_detection(d, is_car_above_09) == Some(true),
    true
)]
#[case::inclusive_range(
    "any_element(detections, 'label = ''car'' AND confidence >= 0.9')",
    |_, d: &Detections| any_detection(d, |d| d.0 == "car" && d.1 >= 0.9) == Some(true),
    true
)]
#[case::upper_range(
    "any_element(detections, 'label = ''car'' AND confidence < 0.2')",
    |_, d: &Detections| any_detection(d, |d| d.0 == "car" && d.1 < 0.2) == Some(true),
    true
)]
#[case::between(
    "any_element(detections, 'label = ''person'' AND confidence BETWEEN 0.25 AND 0.5')",
    |_, d: &Detections| any_detection(d, |d| d.0 == "person" && (0.25..=0.5).contains(&d.1)) == Some(true),
    true
)]
#[case::first_key_only(
    "any_element(detections, 'label = ''carrot''')",
    |_, d: &Detections| any_detection(d, |d| d.0 == "carrot") == Some(true),
    true
)]
#[case::in_list(
    "any_element(detections, 'label IN (''truck'', ''carrot'') AND confidence > 0.95')",
    |_, d: &Detections| any_detection(d, |d| (d.0 == "truck" || d.0 == "carrot") && d.1 > 0.95) == Some(true),
    true
)]
#[case::three_conditions(
    "any_element(detections, 'label = ''car'' AND confidence > 0.9 AND area > 10000')",
    |_, d: &Detections| any_detection(d, |d| is_car_above_09(d) && d.2 > 10000.0) == Some(true),
    false
)]
#[case::negated(
    "NOT any_element(detections, 'label = ''car'' AND confidence > 0.9')",
    |_, d: &Detections| any_detection(d, is_car_above_09) == Some(false),
    true
)]
#[case::and_indexed_column(
    "any_element(detections, 'label = ''car'' AND confidence > 0.9') AND width > 1920",
    |w, d: &Detections| any_detection(d, is_car_above_09) == Some(true) && w > 1920,
    true
)]
#[case::or_indexed_column(
    "any_element(detections, 'label = ''car'' AND confidence > 0.9') OR width = 1280",
    |w, d: &Detections| any_detection(d, is_car_above_09) == Some(true) || w == 1280,
    true
)]
#[case::lambda(
    "array_any_match(detections, d -> d.label = 'car' AND d.confidence > 0.9)",
    |_, d: &Detections| any_detection(d, is_car_above_09) == Some(true),
    true
)]
#[case::lambda_alias_and_subscript(
    "any_match(detections, (x) -> x['label'] IN ('truck', 'carrot') AND x.confidence > 0.95)",
    |_, d: &Detections| any_detection(d, |d| (d.0 == "truck" || d.0 == "carrot") && d.1 > 0.95) == Some(true),
    true
)]
#[case::lambda_negated_and_indexed_column(
    "NOT array_any_match(detections, d -> d.label = 'car' AND d.confidence > 0.9) AND width > 1920",
    |w, d: &Detections| any_detection(d, is_car_above_09) == Some(false) && w > 1920,
    true
)]
#[tokio::test]
async fn test_any_element_filter(
    #[case] filter: &str,
    #[case] keep: DetectionCheck,
    #[case] exact: bool,
    #[values(false, true)] element_index: bool,
) {
    let dataset = detection_dataset(element_index, false).await;
    let expected = detection_ids(keep);
    assert!(!expected.is_empty(), "`{filter}` should match some rows");
    for use_scalar_index in [true, false] {
        assert_eq!(
            any_element_ids(&dataset, filter, use_scalar_index).await,
            expected,
            "`{filter}`, index: {use_scalar_index}"
        );
    }
    assert_eq!(
        dataset.count_rows(Some(filter.to_string())).await.unwrap(),
        expected.len()
    );
    if element_index {
        let mut scanner = dataset.scan();
        scanner.project(&["id"]).unwrap().filter(filter).unwrap();
        let plan = scanner.explain_plan(true).await.unwrap();
        assert!(
            plan.contains("ListElement(detections"),
            "`{filter}`: {plan}"
        );
        assert_eq!(!plan.contains("recheck"), exact, "`{filter}`: {plan}");
    }
}

#[rstest]
#[tokio::test]
async fn test_any_element_edge_rows(#[values(false, true)] element_index: bool) {
    let dataset = detection_dataset(element_index, false).await;
    let matched = any_element_ids(&dataset, CAR_ABOVE_09, true).await;
    // Only row 2 has a car above 0.9 among the edge cases.
    for id in [0, 1, 3, 4, 5] {
        assert!(
            !matched.contains(&id),
            "row {id} must not match `{CAR_ABOVE_09}`"
        );
    }
    assert!(matched.contains(&2));
    // The empty list is FALSE, so NOT selects it; the null list is NULL, so
    // neither does.
    let negated = any_element_ids(&dataset, &format!("NOT {CAR_ABOVE_09}"), true).await;
    assert!(negated.contains(&4) && !negated.contains(&5));
}

/// A predicate with no condition on the first key cannot seek the index, so
/// `any_element` evaluates it on every row.
#[tokio::test]
async fn test_element_index_declines_without_first_key() {
    let dataset = detection_dataset(true, false).await;
    let filter = "any_element(detections, 'confidence > 0.95')";
    assert_eq!(
        any_element_ids(&dataset, filter, true).await,
        detection_ids(|_, d| any_detection(d, |d| d.1 > 0.95) == Some(true))
    );
    let mut scanner = dataset.scan();
    scanner.project(&["id"]).unwrap().filter(filter).unwrap();
    let plan = scanner.explain_plan(true).await.unwrap();
    assert!(!plan.contains("ListElement("), "{plan}");
}

/// With `fast_search` the unindexed fragment is skipped, until
/// `optimize_indices` adds it to the index.
#[tokio::test]
async fn test_element_index_fast_search_and_update() {
    let mut dataset = detection_dataset(true, false).await;
    let expected = detection_ids(|_, d| any_detection(d, is_car_above_09) == Some(true));
    let indexed_only = expected
        .iter()
        .copied()
        .filter(|id| *id < 1500)
        .collect::<Vec<_>>();
    assert_ne!(indexed_only, expected, "the appended rows should match too");
    assert_eq!(
        scan_any_element_ids(&dataset, CAR_ABOVE_09, true, true).await,
        indexed_only
    );

    dataset
        .optimize_indices(&OptimizeOptions::default())
        .await
        .unwrap();
    assert_eq!(
        scan_any_element_ids(&dataset, CAR_ABOVE_09, true, true).await,
        expected
    );
    let negated = format!("NOT {CAR_ABOVE_09}");
    assert_eq!(
        scan_any_element_ids(&dataset, &negated, true, true).await,
        detection_ids(|_, d| any_detection(d, is_car_above_09) == Some(false))
    );
}

/// After deletes and compaction, the index answers alone (`fast_search`) for
/// the rewritten fragments: compaction remaps its row addresses, with or
/// without stable row ids.
#[rstest]
#[tokio::test]
async fn test_element_index_delete_and_compaction(
    #[values(false, true)] enable_stable_row_ids: bool,
) {
    let mut dataset = detection_dataset(true, enable_stable_row_ids).await;
    dataset
        .optimize_indices(&OptimizeOptions::default())
        .await
        .unwrap();
    let matching = detection_ids(|_, d| any_detection(d, is_car_above_09) == Some(true));
    // Updating the index keeps the rows it already held, which are addresses
    // even when the table has stable row ids.
    assert_eq!(
        scan_any_element_ids(&dataset, CAR_ABOVE_09, true, true).await,
        matching
    );
    let deleted = matching.iter().copied().step_by(2).collect::<Vec<_>>();
    let deleted_list = deleted
        .iter()
        .map(|id| id.to_string())
        .collect::<Vec<_>>()
        .join(", ");
    dataset
        .delete(&format!(
            "id IN ({deleted_list}) OR (id >= 100 AND id < 600)"
        ))
        .await
        .unwrap();
    let is_kept = |id: &i32| !deleted.contains(id) && !(100..600).contains(id);
    let expected = matching.into_iter().filter(is_kept).collect::<Vec<_>>();
    assert_eq!(
        scan_any_element_ids(&dataset, CAR_ABOVE_09, true, true).await,
        expected
    );

    let metrics = compact_files(&mut dataset, CompactionOptions::default(), None)
        .await
        .unwrap();
    assert!(metrics.fragments_removed > 0);
    assert_eq!(
        scan_any_element_ids(&dataset, CAR_ABOVE_09, true, true).await,
        expected
    );
    assert_eq!(
        scan_any_element_ids(&dataset, CAR_ABOVE_09, false, false).await,
        expected
    );
    let negated = format!("NOT {CAR_ABOVE_09}");
    assert_eq!(
        scan_any_element_ids(&dataset, &negated, true, true).await,
        detection_ids(|_, d| any_detection(d, is_car_above_09) == Some(false))
            .into_iter()
            .filter(|id| !(100..600).contains(id))
            .collect::<Vec<_>>()
    );
}

/// Compacts with `defer_index_remap`, which on a table with stable row IDs
/// records the row-address moves in a fragment reuse index instead of
/// remapping the indices. The list-element index applies that index, so
/// readers keep using it.
async fn compact_with_frag_reuse(dataset: &mut Dataset) {
    let metrics = compact_files(
        dataset,
        CompactionOptions {
            defer_index_remap: true,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    assert!(metrics.fragments_removed > 0);
    assert!(dataset.manifest.uses_stable_row_ids());
    assert!(
        dataset
            .load_index_by_name(FRAG_REUSE_INDEX_NAME)
            .await
            .unwrap()
            .is_some()
    );
    // `load_indices_by_name` already drops the segments hidden by the fragment
    // reuse index, so only the unfiltered list can show one. Commit validation
    // (`validate_frag_reuse_with_stable_row_ids`) makes the hidden assert
    // defense in depth.
    let segments = crate::index::loading::load_all_indices_by_name(dataset, "detections_idx")
        .await
        .unwrap();
    assert!(!segments.is_empty(), "the manifest must keep the index");
    for segment in &segments {
        assert!(
            !is_hidden_by_frag_reuse(segment),
            "segment {} is hidden by the fragment reuse index",
            segment.uuid
        );
    }
    let uuids = |segments: &[lance_table::format::IndexMetadata]| {
        let mut uuids = segments
            .iter()
            .map(|segment| segment.uuid)
            .collect::<Vec<_>>();
        uuids.sort();
        uuids
    };
    let read = dataset
        .load_indices_by_name("detections_idx")
        .await
        .unwrap();
    assert_eq!(
        uuids(&read),
        uuids(&segments),
        "readers must keep every segment"
    );
}

/// Filters asked of a list-element index that applies a fragment reuse
/// index, with the rows each keeps and whether the index answers it without a
/// recheck: a match, its negation, which keeps neither the NULL lists nor the
/// lists with a NULL detection, and one with a condition on a non-key field.
fn frag_reuse_filters() -> [(String, DetectionCheck, bool); 3] {
    [
        (
            CAR_ABOVE_09.to_string(),
            |_, d| any_detection(d, is_car_above_09) == Some(true),
            true,
        ),
        (
            format!("NOT {CAR_ABOVE_09}"),
            |_, d| any_detection(d, is_car_above_09) == Some(false),
            true,
        ),
        (
            "any_element(detections, 'label = ''car'' AND confidence > 0.9 AND area > 10000')"
                .to_string(),
            |_, d| any_detection(d, |d| is_car_above_09(d) && d.2 > 10000.0) == Some(true),
            false,
        ),
    ]
}

/// Asserts, for each of [`frag_reuse_filters`], that the list-element index
/// alone (`fast_search`) keeps the fixture's answer over `indexed`, and
/// that the index with a scan of the unindexed fragments, and a scan alone,
/// keep the rows of `live`. The index-only answer excludes the rows it does
/// not cover, at the append step. `fast_search` skips unindexed fragments only
/// while the plan uses the index, which the plan assert checks.
async fn assert_frag_reuse_answers(dataset: &Dataset, live: &[i32], indexed: &[i32], step: &str) {
    let keeps = |ids: &[i32], keep: DetectionCheck| {
        ids.iter()
            .copied()
            .filter(|id| {
                let (width, detections) = detection_row(*id);
                keep(width, &detections)
            })
            .collect::<Vec<_>>()
    };
    for (filter, keep, exact) in frag_reuse_filters() {
        let expected_indexed = keeps(indexed, keep);
        let expected_live = keeps(live, keep);
        assert!(
            !expected_indexed.is_empty(),
            "{step}: `{filter}` should match"
        );
        if indexed.len() < live.len() {
            assert!(
                expected_live.len() > expected_indexed.len(),
                "{step}: appended rows must match `{filter}`"
            );
        }
        let plan = explain(dataset, &filter).await;
        assert!(
            plan.contains("ListElement(detections"),
            "{step}: `{filter}`: {plan}"
        );
        assert_eq!(
            !plan.contains("recheck"),
            exact,
            "{step}: `{filter}`: {plan}"
        );
        assert_eq!(
            scan_any_element_ids(dataset, &filter, true, true).await,
            expected_indexed,
            "{step}: `{filter}`, index only"
        );
        for use_scalar_index in [true, false] {
            assert_eq!(
                any_element_ids(dataset, &filter, use_scalar_index).await,
                expected_live,
                "{step}: `{filter}`, index: {use_scalar_index}"
            );
        }
    }
}

/// On a table with stable row IDs, a compaction may defer the index remap:
/// the list-element index then answers through the fragment reuse index,
/// alone (`fast_search`) for the rewritten fragments, and its answers match a
/// scan after the compaction, after `optimize_indices`, and after an append.
#[tokio::test]
async fn test_element_index_applies_frag_reuse_with_stable_row_ids() {
    let mut dataset = detection_dataset(true, true).await;
    dataset
        .optimize_indices(&OptimizeOptions::default())
        .await
        .unwrap();
    dataset.delete("id >= 100 AND id < 600").await.unwrap();
    let mut live = (0..DETECTION_ROWS)
        .filter(|id| !(100..600).contains(id))
        .collect::<Vec<_>>();

    compact_with_frag_reuse(&mut dataset).await;
    assert_eq!(
        scan_any_element_ids(&dataset, CAR_ABOVE_09, true, true).await,
        live.iter()
            .copied()
            .filter(|id| any_detection(&detection_row(*id).1, is_car_above_09) == Some(true))
            .collect::<Vec<_>>()
    );
    assert_frag_reuse_answers(&dataset, &live, &live, "deferred compaction").await;

    dataset
        .optimize_indices(&OptimizeOptions::default())
        .await
        .unwrap();
    assert_frag_reuse_answers(&dataset, &live, &live, "optimize_indices").await;

    let appended = DETECTION_ROWS..DETECTION_ROWS + 300;
    let batch = detection_batch(appended.clone());
    let schema = batch.schema();
    dataset
        .append(RecordBatchIterator::new(vec![Ok(batch)], schema), None)
        .await
        .unwrap();
    // The appended rows are not indexed: only a scan sees them.
    let indexed = live.clone();
    live.extend(appended);
    assert_frag_reuse_answers(&dataset, &live, &indexed, "append").await;
}

/// The `detections` column of `detection_batch(ids)` with its element fields
/// named `names` in place, values unmoved.
fn detections_named(ids: std::ops::Range<i32>, names: [&str; 3]) -> RecordBatch {
    let batch = detection_batch(ids);
    let list = batch["detections"].as_list::<i32>();
    let elements = list.values().as_struct();
    let fields = elements
        .fields()
        .iter()
        .zip(names)
        .map(|(field, name)| field.as_ref().clone().with_name(name))
        .collect::<Fields>();
    let elements = StructArray::try_new(
        fields.clone(),
        elements.columns().to_vec(),
        elements.nulls().cloned(),
    )
    .unwrap();
    let item = Arc::new(ArrowField::new("item", DataType::Struct(fields), true));
    let detections = ListArray::try_new(
        item.clone(),
        list.offsets().clone(),
        Arc::new(elements),
        list.nulls().cloned(),
    )
    .unwrap();
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        ArrowField::new("width", DataType::Int32, false),
        ArrowField::new("detections", DataType::List(item), true),
    ]));
    RecordBatch::try_new(
        schema,
        vec![
            batch["id"].clone(),
            batch["width"].clone(),
            Arc::new(detections),
        ],
    )
    .unwrap()
}

async fn explain(dataset: &Dataset, filter: &str) -> String {
    let mut scanner = dataset.scan();
    scanner.project(&["id"]).unwrap().filter(filter).unwrap();
    scanner.explain_plan(true).await.unwrap()
}

/// The index follows its key fields by ID. Swapping the names of `confidence`
/// (a key) and `area` (not a key), both floats, must not let `confidence`
/// conditions use the index; `area` conditions now do. An update after the swap,
/// through an index opened before it, reads the key from its new name.
///
/// With `has_frag_reuse`, the table has stable row IDs and a compaction first
/// records its row-address moves in a fragment reuse index, which the index
/// applies whenever it is loaded, the reload after the renames included.
#[rstest]
#[tokio::test]
async fn test_element_index_follows_renamed_key_fields(
    #[values(false, true)] has_frag_reuse: bool,
) {
    let mut dataset = detection_dataset(true, has_frag_reuse).await;
    if has_frag_reuse {
        dataset
            .optimize_indices(&OptimizeOptions::default())
            .await
            .unwrap();
        compact_with_frag_reuse(&mut dataset).await;
    }
    let fields_before = crate::index::loading::load_all_indices_by_name(&dataset, "detections_idx")
        .await
        .unwrap()
        .into_iter()
        .map(|segment| segment.fields)
        .collect::<Vec<_>>();
    // Open the index before the renames, so it is cached under the old names.
    assert_eq!(
        any_element_ids(&dataset, CAR_ABOVE_09, true).await,
        detection_ids(|_, d| any_detection(d, is_car_above_09) == Some(true))
    );
    for (from, to) in [
        ("confidence", "tmp"),
        ("area", "confidence"),
        ("tmp", "area"),
    ] {
        dataset
            .alter_columns(&[
                ColumnAlteration::new(format!("detections.item.{from}")).rename(to.to_string())
            ])
            .await
            .unwrap();
    }
    let fields_after = crate::index::loading::load_all_indices_by_name(&dataset, "detections_idx")
        .await
        .unwrap()
        .into_iter()
        .map(|segment| segment.fields)
        .collect::<Vec<_>>();
    assert_eq!(
        fields_after, fields_before,
        "renames changed dependency IDs"
    );
    let batch = detections_named(
        DETECTION_ROWS..DETECTION_ROWS + 400,
        ["label", "area", "confidence"],
    );
    let schema = batch.schema();
    dataset
        .append(RecordBatchIterator::new(vec![Ok(batch)], schema), None)
        .await
        .unwrap();
    dataset
        .optimize_indices(&OptimizeOptions::default())
        .await
        .unwrap();

    // Every row keeps the generated confidence in the field now named `area`
    // and the generated area in the one now named `confidence`.
    let all_ids = |keep: &dyn Fn(&Detections) -> bool| {
        (0..DETECTION_ROWS + 400)
            .filter(|id| keep(&detection_row(*id).1))
            .collect::<Vec<_>>()
    };
    let key_filter = "any_element(detections, 'label = ''car'' AND area > 0.9')";
    let expected = all_ids(&|d| any_detection(d, is_car_above_09) == Some(true));
    for (use_scalar_index, fast_search) in [(true, false), (true, true), (false, false)] {
        assert_eq!(
            scan_any_element_ids(&dataset, key_filter, use_scalar_index, fast_search).await,
            expected,
            "index: {use_scalar_index}, fast_search: {fast_search}"
        );
    }
    let plan = explain(&dataset, key_filter).await;
    assert!(
        plan.contains("ListElement(detections") && !plan.contains("recheck"),
        "{plan}"
    );

    let non_key_filter = "any_element(detections, 'label = ''car'' AND confidence > 15000')";
    let expected = all_ids(&|d| any_detection(d, |d| d.0 == "car" && d.2 > 15000.0) == Some(true));
    assert!(!expected.is_empty());
    for use_scalar_index in [true, false] {
        assert_eq!(
            any_element_ids(&dataset, non_key_filter, use_scalar_index).await,
            expected,
            "index: {use_scalar_index}"
        );
    }
    let plan = explain(&dataset, non_key_filter).await;
    assert!(plan.contains("recheck"), "{plan}");
}

/// The history the table carries when its list-element key field is dropped.
#[derive(Clone, Copy, Debug)]
enum KeyDropHistory {
    None,
    /// A tagged fragment reuse history, recorded before the indices exist.
    Tagged,
    /// Stable row IDs with a deferred compaction already recorded.
    StableRowIds,
    /// A tagged history whose deferred compaction ran while the key still
    /// resolved, so the segment kept provenance until the key was dropped.
    TaggedAfterDefer,
}

async fn frag_reuse_entry_version(dataset: &Dataset) -> Option<i32> {
    crate::index::loading::load_all_indices(dataset)
        .await
        .unwrap()
        .iter()
        .find(|index| index.name == FRAG_REUSE_INDEX_NAME)
        .map(|index| index.index_version)
}

/// The number of versions in a v0 (stable row ID) history.
async fn stable_history_len(dataset: &Dataset) -> usize {
    let entry = crate::index::loading::load_all_indices(dataset)
        .await
        .unwrap()
        .iter()
        .find(|index| index.name == FRAG_REUSE_INDEX_NAME)
        .cloned()
        .unwrap();
    assert_eq!(entry.index_version, 0, "the history is not the v0 form");
    crate::index::frag_reuse::load_frag_reuse_index_details(dataset, &entry)
        .await
        .unwrap()
        .versions
        .len()
}

/// Dropping an indexed nested key removes the index through ordinary schema
/// dependency checks, before or after deferred compaction. Queries scan and
/// later compaction and cleanup need no remap of the removed index.
#[rstest]
#[tokio::test]
async fn test_element_index_dropped_key_field(
    #[values(
        KeyDropHistory::None,
        KeyDropHistory::Tagged,
        KeyDropHistory::StableRowIds,
        KeyDropHistory::TaggedAfterDefer
    )]
    history: KeyDropHistory,
) {
    let mut dataset = match history {
        KeyDropHistory::None => detection_dataset(true, false).await,
        KeyDropHistory::Tagged => {
            let mut dataset = detection_dataset_with(true, false, true).await;
            assert!(frag_reuse_entry_version(&dataset).await.unwrap() >= 1);
            // Only the list-element index may pin the history.
            dataset.drop_index("width_idx").await.unwrap();
            dataset
        }
        KeyDropHistory::StableRowIds => {
            let mut dataset = detection_dataset(true, true).await;
            // Allowed: the key field still resolves.
            compact_with_frag_reuse(&mut dataset).await;
            // Leave the compacted fragment a rewrite candidate after the drop.
            dataset.delete("id % 4 = 0").await.unwrap();
            dataset
        }
        KeyDropHistory::TaggedAfterDefer => {
            let mut dataset = detection_dataset_with(true, false, true).await;
            dataset.drop_index("width_idx").await.unwrap();
            // Only indexed fragments remain, so every source is covered.
            dataset.delete("id >= 1500").await.unwrap();
            // The key still resolves: the segment keeps its provenance.
            let metrics = compact_files(
                &mut dataset,
                CompactionOptions {
                    defer_index_remap: true,
                    target_rows_per_fragment: 1000,
                    ..Default::default()
                },
                None,
            )
            .await
            .unwrap();
            assert!(metrics.fragments_removed > 0);
            assert!(frag_reuse_entry_version(&dataset).await.unwrap() >= 1);
            dataset
        }
    };
    dataset
        .drop_columns(&["detections.item.confidence"])
        .await
        .unwrap();
    assert!(
        crate::index::loading::load_all_indices_by_name(&dataset, "detections_idx")
            .await
            .unwrap()
            .is_empty(),
        "the dropped key's segment remains in the manifest"
    );
    let filter = "any_element(detections, 'label = ''carrot''')";
    let mut expected = detection_ids(|_, d| any_detection(d, |d| d.0 == "carrot") == Some(true));
    match history {
        KeyDropHistory::StableRowIds => expected.retain(|id| id % 4 != 0),
        KeyDropHistory::TaggedAfterDefer => expected.retain(|id| *id < 1500),
        KeyDropHistory::None | KeyDropHistory::Tagged => {}
    }
    assert_eq!(any_element_ids(&dataset, filter, true).await, expected);
    assert!(!explain(&dataset, filter).await.contains("ListElement("));
    dataset
        .optimize_indices(&OptimizeOptions::default())
        .await
        .unwrap();
    assert_eq!(any_element_ids(&dataset, filter, true).await, expected);

    match history {
        KeyDropHistory::None => {}
        KeyDropHistory::TaggedAfterDefer => {
            // The removed index no longer pins its retired provenance.
            cleanup_frag_reuse_index(&mut dataset).await.unwrap();
            assert_eq!(frag_reuse_entry_version(&dataset).await, None);
            // Give the eager compaction something to rewrite.
            dataset.delete("id % 4 = 0").await.unwrap();
            expected.retain(|id| id % 4 != 0);
            let metrics = compact_files(
                &mut dataset,
                CompactionOptions {
                    defer_index_remap: false,
                    target_rows_per_fragment: 2000,
                    ..Default::default()
                },
                None,
            )
            .await
            .unwrap();
            assert!(metrics.fragments_removed > 0);
            assert_eq!(any_element_ids(&dataset, filter, true).await, expected);
        }
        KeyDropHistory::Tagged => {
            let metrics = compact_files(
                &mut dataset,
                CompactionOptions {
                    defer_index_remap: true,
                    target_rows_per_fragment: 1000,
                    ..Default::default()
                },
                None,
            )
            .await
            .unwrap();
            assert!(metrics.fragments_removed > 0);
            cleanup_frag_reuse_index(&mut dataset).await.unwrap();
            assert_eq!(frag_reuse_entry_version(&dataset).await, None);
            compact_files(
                &mut dataset,
                CompactionOptions {
                    defer_index_remap: false,
                    ..Default::default()
                },
                None,
            )
            .await
            .unwrap();
            assert_eq!(any_element_ids(&dataset, filter, true).await, expected);
        }
        KeyDropHistory::StableRowIds => {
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
            assert!(metrics.fragments_removed > 0);
            // The independent width index can still pin the stable history.
            remap_column_index(&mut dataset, &["width"], None)
                .await
                .unwrap();
            assert!(stable_history_len(&dataset).await > 0);
            cleanup_frag_reuse_index(&mut dataset).await.unwrap();
            // The entry stays, empty.
            assert_eq!(stable_history_len(&dataset).await, 0);
            assert_eq!(any_element_ids(&dataset, filter, true).await, expected);
        }
    }
}

/// label, confidence, area, each possibly NULL.
type NullableDetection = (Option<&'static str>, Option<f32>, Option<f32>);

/// Elements on which three-valued predicates are UNKNOWN in different ways,
/// one list per row, repeated over two fragments.
fn null_detection_rows() -> Vec<Option<Vec<Option<NullableDetection>>>> {
    let det = |l, c, a| Some((l, c, a));
    let base = vec![
        Some(vec![det(None, None, Some(200.0))]),
        Some(vec![det(Some("dog"), Some(0.95), Some(200.0))]),
        Some(vec![det(Some("car"), Some(0.95), Some(200.0))]),
        Some(vec![det(Some("dog"), None, Some(200.0))]),
        Some(vec![det(None, Some(0.5), Some(200.0))]),
        Some(vec![det(None, Some(0.95), Some(200.0))]),
        Some(vec![det(Some("car"), None, Some(200.0))]),
        Some(vec![]),
        None,
        Some(vec![
            det(None, None, Some(200.0)),
            det(Some("car"), Some(0.95), Some(200.0)),
        ]),
        Some(vec![det(Some("cat"), Some(0.95), Some(200.0)), None]),
        Some(vec![det(Some("car"), Some(0.95), None)]),
        Some(vec![det(Some("car"), Some(0.95), Some(50.0))]),
    ];
    let mut rows = base.clone();
    rows.extend(base);
    rows
}

async fn null_detection_dataset(element_index: bool) -> Dataset {
    let rows = null_detection_rows();
    let fields = Fields::from(vec![
        ArrowField::new("label", DataType::Utf8, true),
        ArrowField::new("confidence", DataType::Float32, true),
        ArrowField::new("area", DataType::Float32, true),
    ]);
    let (mut labels, mut confidences, mut areas, mut is_valid) = (vec![], vec![], vec![], vec![]);
    let (mut lengths, mut is_list_valid) = (vec![], vec![]);
    for row in &rows {
        is_list_valid.push(row.is_some());
        let row = row.clone().unwrap_or_default();
        lengths.push(row.len());
        for detection in row {
            is_valid.push(detection.is_some());
            let (label, confidence, area) =
                detection.unwrap_or((Some("car"), Some(0.99), Some(999.0)));
            labels.push(label);
            confidences.push(confidence);
            areas.push(area);
        }
    }
    let elements = StructArray::try_new(
        fields.clone(),
        vec![
            Arc::new(StringArray::from(labels)) as ArrayRef,
            Arc::new(Float32Array::from(confidences)),
            Arc::new(Float32Array::from(areas)),
        ],
        Some(NullBuffer::from(is_valid)),
    )
    .unwrap();
    let item = Arc::new(ArrowField::new("item", DataType::Struct(fields), true));
    let detections = ListArray::try_new(
        item.clone(),
        OffsetBuffer::from_lengths(lengths),
        Arc::new(elements),
        Some(NullBuffer::from(is_list_valid)),
    )
    .unwrap();
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        ArrowField::new("detections", DataType::List(item), true),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from_iter_values(0..rows.len() as i32)),
            Arc::new(detections),
        ],
    )
    .unwrap();
    let params = WriteParams {
        max_rows_per_file: rows.len() / 2,
        ..Default::default()
    };
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        "memory://",
        Some(params),
    )
    .await
    .unwrap();
    assert_eq!(dataset.get_fragments().len(), 2);
    if element_index {
        dataset
            .create_index(
                &["detections"],
                IndexType::Scalar,
                None,
                &ScalarIndexParams::new("listelement".to_string())
                    .with_params(&serde_json::json!({"keys": ["label", "confidence"]})),
                false,
            )
            .await
            .unwrap();
    }
    dataset
}

/// SQL three-valued AND.
fn and3(conditions: &[Option<bool>]) -> Option<bool> {
    if conditions.contains(&Some(false)) {
        Some(false)
    } else if conditions.contains(&None) {
        None
    } else {
        Some(true)
    }
}

fn eq3<T: PartialEq>(value: Option<T>, wanted: T) -> Option<bool> {
    value.map(|value| value == wanted)
}

fn gt3(value: Option<f32>, bound: f32) -> Option<bool> {
    value.map(|value| value > bound)
}

/// SQL three-valued `any_element`: NULL for a NULL list; TRUE if an element is
/// TRUE; otherwise NULL if one is UNKNOWN (a NULL element is); otherwise FALSE.
fn any3(
    list: &Option<Vec<Option<NullableDetection>>>,
    predicate: &dyn Fn(&NullableDetection) -> Option<bool>,
) -> Option<bool> {
    let list = list.as_ref()?;
    let results = list
        .iter()
        .map(|element| element.as_ref().and_then(predicate))
        .collect::<Vec<_>>();
    if results.contains(&Some(true)) {
        Some(true)
    } else if results.contains(&None) {
        None
    } else {
        Some(false)
    }
}

/// `exact`: whether the index answers the predicate, NULL rows included,
/// without a recheck. When it cannot, `NOT` must not take its answer as exact.
#[rstest]
#[case::two_null_keys(
    "label = ''car'' AND confidence > 0.9",
    |d: &NullableDetection| and3(&[eq3(d.0, "car"), gt3(d.1, 0.9)]),
    true
)]
#[case::null_in_list(
    "label IN (''car'', NULL)",
    |d: &NullableDetection| match d.0 {
        Some("car") => Some(true),
        _ => None,
    },
    false
)]
#[case::residual_conjunct(
    "label = ''car'' AND confidence > 0.9 AND area > 100",
    |d: &NullableDetection| and3(&[eq3(d.0, "car"), gt3(d.1, 0.9), gt3(d.2, 100.0)]),
    false
)]
#[tokio::test]
async fn test_any_element_three_valued_not(
    #[case] predicate: &str,
    #[case] element: fn(&NullableDetection) -> Option<bool>,
    #[case] exact: bool,
    #[values(false, true)] element_index: bool,
) {
    let dataset = null_detection_dataset(element_index).await;
    let rows = null_detection_rows();
    let call = format!("any_element(detections, '{predicate}')");
    for (filter, keep) in [
        (call.clone(), Some(true)),
        (format!("NOT {call}"), Some(false)),
    ] {
        let expected = (0..rows.len() as i32)
            .filter(|id| any3(&rows[*id as usize], &element) == keep)
            .collect::<Vec<_>>();
        assert!(!expected.is_empty(), "`{filter}` should match some rows");
        for use_scalar_index in [true, false] {
            assert_eq!(
                any_element_ids(&dataset, &filter, use_scalar_index).await,
                expected,
                "`{filter}`, index: {use_scalar_index}"
            );
        }
        assert_eq!(
            dataset.count_rows(Some(filter.clone())).await.unwrap(),
            expected.len(),
            "count_rows(`{filter}`)"
        );
    }
    if element_index {
        let plan = explain(&dataset, &call).await;
        assert!(plan.contains("ListElement(detections"), "{plan}");
        assert_eq!(!plan.contains("recheck"), exact, "{plan}");
    }
}

/// An overlay replaces a car list with a carrot list after the index was
/// built. Optimizing must drop the old posting, whatever the row-id domain.
#[rstest]
#[tokio::test]
async fn test_element_index_overlay_optimize(#[values(false, true)] enable_stable_row_ids: bool) {
    let mut dataset = detection_dataset(true, enable_stable_row_ids).await;
    let field_id = dataset.schema().field("detections").unwrap().id;
    let filter = "any_element(detections, 'label = ''car''')";
    assert!(any_element_ids(&dataset, filter, true).await.contains(&500));
    // Row 500 is offset 0 of fragment 1; row 3's list holds only a carrot.
    dataset = super::dataset_overlay_index_masking::commit_overlay(
        dataset,
        "det_overlay",
        1,
        &[field_id],
        lance_table::format::overlay::OverlayCoverage::dense(roaring::RoaringBitmap::from_iter([
            0,
        ])),
        vec![detection_batch(3..4)["detections"].clone()],
    )
    .await;
    let expected = any_element_ids(&dataset, filter, false).await;
    assert!(!expected.contains(&500));
    assert_eq!(any_element_ids(&dataset, filter, true).await, expected);

    // Scalar expression projections also need the full list when the
    // snapshot contains an overlay, not just the filter read.
    let counts = dataset
        .scan()
        .project_with_transform(&[
            ("id", "id"),
            ("n", "count_elements(detections, 'label = ''car''')"),
        ])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let ids = counts["id"].as_primitive::<Int32Type>();
    let values = counts["n"].as_any().downcast_ref::<Int64Array>().unwrap();
    assert_eq!(ids.len(), DETECTION_ROWS as usize);
    for (&id, value) in ids.values().iter().zip(values.iter()) {
        let original = if id == 500 { 3 } else { id };
        let expected = detection_row(original).1.map(|detections| {
            detections
                .iter()
                .filter(|d| d.is_some_and(|d| d.0 == "car"))
                .count() as i64
        });
        assert_eq!(value, expected, "row {id}");
    }
    dataset
        .optimize_indices(&OptimizeOptions::default())
        .await
        .unwrap();
    assert_eq!(any_element_ids(&dataset, filter, false).await, expected);
    assert_eq!(
        any_element_ids(&dataset, filter, true).await,
        expected,
        "a stale car posting survived optimize"
    );
}

/// A predicate that names a column outside the element, or calls a function
/// that is not immutable (compiled predicates are reused across queries, so
/// `now()` would freeze), is rejected before any data is read.
#[rstest]
#[case::outside_column("any_element(detections, 'width > 1')", "width")]
#[case::stable_function("any_element(detections, 'now() IS NOT NULL')", "calls now()")]
#[tokio::test]
async fn test_any_element_rejects_invalid_predicates(
    #[case] filter: &str,
    #[case] reason: &str,
    #[values(false, true)] element_index: bool,
) {
    let dataset = detection_dataset(element_index, false).await;
    let mut scanner = dataset.scan();
    scanner.filter(filter).unwrap();
    let err = scanner.try_into_batch().await.unwrap_err();
    assert!(matches!(err, Error::InvalidInput { .. }), "{err:?}");
    let message = err.to_string();
    assert!(
        message.contains("any_element") && message.contains(reason),
        "{message}"
    );
    let err = dataset
        .count_rows(Some(filter.to_string()))
        .await
        .unwrap_err();
    assert!(err.to_string().contains(reason), "{err}");
}

/// A lambda filter that `any_element` cannot express is rejected when the
/// filter is parsed, with a message that says why.
#[rstest]
#[case::outside_column(
    "array_any_match(detections, d -> d.label = 'car' AND width > 1)",
    "`width` is outside the element"
)]
#[case::other_lambda_function(
    "cardinality(array_transform(detections, d -> d.confidence > 0.5)) > 0",
    "only accept lambdas as array_any_match"
)]
#[tokio::test]
async fn test_lambda_filter_rejects_unsupported_forms(#[case] filter: &str, #[case] reason: &str) {
    let dataset = detection_dataset(false, false).await;
    let mut scanner = dataset.scan();
    scanner.filter(filter).unwrap();
    let err = scanner.try_into_batch().await.unwrap_err();
    assert!(matches!(err, Error::InvalidInput { .. }), "{err:?}");
    assert!(err.to_string().contains(reason), "{err}");
    let err = dataset
        .count_rows(Some(filter.to_string()))
        .await
        .unwrap_err();
    assert!(err.to_string().contains(reason), "{err}");
}

#[tokio::test]
async fn test_filter_elements_projection_filter_and_update() {
    let input = detection_batch(0..32);
    let directory = tempfile::tempdir().unwrap();
    let uri = directory.path().to_str().unwrap();
    let dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(input.clone())], input.schema()),
        uri,
        Some(WriteParams {
            max_rows_per_file: 8,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.get_fragments().len(), 4);
    let cars = "filter_elements(detections, 'label = ''car'' AND confidence > 0.9')";
    let expected_indices = |id| {
        detection_row(id).1.map(|detections| {
            detections
                .iter()
                .enumerate()
                .filter_map(|(i, detection)| {
                    detection
                        .filter(|(label, confidence, _)| *label == "car" && *confidence > 0.9)
                        .map(|_| i as u32)
                })
                .collect::<Vec<_>>()
        })
    };
    let check = |output: &RecordBatch, updated: bool| {
        let ids = output["id"].as_primitive::<Int32Type>();
        let lists = output["detections"].as_list::<i32>();
        let original = input["detections"].as_list::<i32>();
        assert_eq!(output.num_rows(), 32);
        for (row, id) in ids.values().iter().enumerate() {
            let source = original.value(*id as usize);
            if updated && *id >= 16 {
                assert_eq!(lists.is_null(row), original.is_null(*id as usize));
                assert_eq!(lists.value(row).as_ref(), source.as_ref());
            } else if let Some(indices) = expected_indices(*id) {
                assert!(lists.is_valid(row));
                let expected =
                    arrow_select::take::take(source.as_ref(), &UInt32Array::from(indices), None)
                        .unwrap();
                assert_eq!(lists.value(row).as_ref(), expected.as_ref());
            } else {
                assert!(lists.is_null(row));
            }
        }
    };
    let projected = dataset
        .scan()
        .project_with_transform(&[("id", "id"), ("detections", cars)])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    check(&projected, false);

    let filtered = dataset
        .scan()
        .project(&["id"])
        .unwrap()
        .filter("array_length(array_filter(detections, d -> d.label = 'car' AND d.confidence > 0.9)) > 0")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let expected_ids = (0..32)
        .filter(|id| expected_indices(*id).is_some_and(|indices| !indices.is_empty()))
        .collect::<Vec<_>>();
    assert_eq!(
        filtered["id"].as_primitive::<Int32Type>().values().as_ref(),
        expected_ids
    );

    let updated = crate::dataset::UpdateBuilder::new(Arc::new(dataset))
        .update_where("id < 16")
        .unwrap()
        .set("detections", cars)
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap();
    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(
        reopened.version().version,
        updated.new_dataset.version().version
    );
    check(&reopened.scan().try_into_batch().await.unwrap(), true);
}

/// A nested struct can be NULL in the scanner's input while one of its children
/// still holds a live value. A normal write pushes a struct's NULL down into its
/// children, so this fixture uses the overlay read path: the overlay stages
/// `info.details.label` while `info.details` has only `label`, then schema
/// evolution adds `tag`. On read, the overlay restores `details`' NULL validity
/// and splices the staged `label` into the base struct, leaving the base `tag`
/// live below the NULL struct.
///
/// `any_element` evaluates its predicate against that input, so a field below a
/// NULL struct must read as NULL. Before `any_element` pushed each struct's
/// nulls down recursively, `details.tag = 'car'` selected row 0 even though
/// `details` is NULL, and `details.tag IS NULL` missed it.
#[tokio::test]
async fn test_any_element_nested_hidden_values_under_null_struct() {
    use crate::dataset::transaction::{DataOverlayGroup, Operation};
    use crate::dataset::{NewColumnTransform, WriteDestination};
    use arrow_array::UInt64Array;
    use lance_core::ROW_ADDR;
    use lance_core::utils::address::RowAddress;

    let label = ArrowField::new("label", DataType::Utf8, true);
    let details_fields = Fields::from(vec![label.clone()]);
    let info_fields = Fields::from(vec![ArrowField::new(
        "details",
        DataType::Struct(details_fields.clone()),
        true,
    )]);
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        ArrowField::new("info", DataType::Struct(info_fields.clone()), true),
    ]));
    // Rows 0..4 are fragment 0 and 4..8 are fragment 1. `tag` is added after the
    // overlay, so the overlay file holds only `label`.
    let labels = ["car", "car", "car", "car", "x", "x", "x", "x"];
    let tags: [Option<&str>; 8] = [
        Some("car"),
        Some("car"),
        Some("car"),
        Some("truck"),
        Some("car"),
        Some("dog"),
        Some("car"),
        None,
    ];
    let details = StructArray::try_new(
        details_fields,
        vec![Arc::new(StringArray::from(labels.to_vec())) as ArrayRef],
        None,
    )
    .unwrap();
    let info =
        StructArray::try_new(info_fields, vec![Arc::new(details) as ArrayRef], None).unwrap();
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from_iter_values(0..8)) as ArrayRef,
            Arc::new(info) as ArrayRef,
        ],
    )
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 4,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.get_fragments().len(), 2);

    // Nulls at each level for the overlaid rows: row 0 has a NULL `details`
    // under a valid `info`; row 1 has a NULL `info`; row 2 has only `label`
    // NULL, leaving `tag` visible.
    let label_id = dataset.schema().field("info.details.label").unwrap().id;
    let overlay_schema = dataset.schema().project_by_ids(&[label_id], true);
    let fragment = dataset.get_fragment(0).unwrap();
    let mut writer = fragment.write_overlay(&overlay_schema).await.unwrap();
    let overlay_label = ArrowField::new("label", DataType::Utf8, true);
    let overlay_details = StructArray::try_new(
        Fields::from(vec![overlay_label.clone()]),
        vec![Arc::new(StringArray::from(vec![None::<&str>, None, None])) as ArrayRef],
        Some(NullBuffer::from(vec![false, false, true])),
    )
    .unwrap();
    let overlay_info = StructArray::try_new(
        Fields::from(vec![ArrowField::new(
            "details",
            DataType::Struct(Fields::from(vec![overlay_label])),
            true,
        )]),
        vec![Arc::new(overlay_details) as ArrayRef],
        Some(NullBuffer::from(vec![true, false, true])),
    )
    .unwrap();
    let addresses: ArrayRef = Arc::new(UInt64Array::from_iter_values(
        (0..3).map(|offset| u64::from(RowAddress::new_from_parts(0, offset))),
    ));
    writer
        .write_batch(
            &RecordBatch::try_from_iter_with_nullable([
                (ROW_ADDR, addresses, false),
                ("info", Arc::new(overlay_info) as ArrayRef, true),
            ])
            .unwrap(),
        )
        .await
        .unwrap();
    let group = writer.finish().await.unwrap().unwrap();
    let read_version = dataset.version().version;
    dataset = Dataset::commit(
        WriteDestination::Dataset(Arc::new(dataset)),
        Operation::DataOverlay {
            groups: vec![DataOverlayGroup {
                fragment_id: 0,
                overlays: group.overlays,
            }],
        },
        Some(read_version),
        None,
        None,
        Arc::new(Default::default()),
        false,
    )
    .await
    .unwrap();

    // Add the sibling `tag` after the overlay. The overlay file still holds only
    // `label`; the base read supplies `tag` for the scanner's `info` column.
    let tag = ArrowField::new("tag", DataType::Utf8, true);
    let new_details_fields = Fields::from(vec![tag]);
    let new_info_fields = Fields::from(vec![ArrowField::new(
        "details",
        DataType::Struct(new_details_fields.clone()),
        true,
    )]);
    let new_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "info",
        DataType::Struct(new_info_fields.clone()),
        true,
    )]));
    let new_details = StructArray::try_new(
        new_details_fields,
        vec![Arc::new(StringArray::from(tags.to_vec())) as ArrayRef],
        None,
    )
    .unwrap();
    let new_info = StructArray::try_new(
        new_info_fields,
        vec![Arc::new(new_details) as ArrayRef],
        None,
    )
    .unwrap();
    let new_batch =
        RecordBatch::try_new(new_schema.clone(), vec![Arc::new(new_info) as ArrayRef]).unwrap();
    dataset
        .add_columns(
            NewColumnTransform::Reader(Box::new(RecordBatchIterator::new(
                vec![Ok(new_batch)],
                new_schema,
            ))),
            None,
            None,
        )
        .await
        .unwrap();
    assert_eq!(dataset.get_fragments().len(), 2);
    assert_eq!(
        dataset.get_fragment(0).unwrap().metadata().overlays.len(),
        1
    );

    // Prove the scanner input carries `tag` below a NULL `details` and a NULL
    // `info`: the filter below can only tell the fix from the bug if it does.
    let mut scanner = dataset.scan();
    scanner.project(&["id", "info"]).unwrap();
    let out = scanner.try_into_batch().await.unwrap();
    let infos = out["info"].as_struct();
    let details = infos.column(0).as_struct();
    let tag_column = details.column(1).as_string::<i32>();
    assert!(infos.is_valid(0) && infos.is_null(1));
    assert!(details.is_null(0) && details.is_null(1) && details.is_valid(2));
    assert!(tag_column.is_valid(0) && tag_column.value(0) == "car");
    assert!(tag_column.is_valid(1) && tag_column.value(1) == "car");
    assert!(details.column(0).as_string::<i32>().is_null(0));

    // `any_element` needs a list; `make_array` wraps the scanned struct as a
    // one-element list without rebuilding it, so the hidden `tag` stays live.
    //
    // Expected ids by hand: hidden `tag` under NULL `details` (row 0) and NULL
    // `info` (row 1) must not match `= 'car'`; row 2's `tag` is visible; row 3
    // is a truck; rows 4 and 6 are cars in the second fragment; row 5 is a dog;
    // row 7's `tag` is NULL. For `IS NULL`, a NULL element reads as NULL in every
    // field, so row 1 matches, as does row 0's hidden `tag` and row 7's NULL.
    for (filter, expected) in [
        (
            r#"any_element(make_array(info), 'details.tag = ''car''')"#,
            vec![2, 4, 6],
        ),
        (
            r#"any_element(make_array(info), 'details.tag IS NULL')"#,
            vec![0, 1, 7],
        ),
        (
            r#"any_element(make_array(info), 'details.label IS NULL')"#,
            vec![0, 1, 2],
        ),
        (
            r#"any_element(make_array(info), 'details IS NULL')"#,
            vec![0, 1],
        ),
    ] {
        assert!(!expected.is_empty(), "`{filter}` should match some rows");
        let mut scanner = dataset.scan();
        scanner.project(&["id"]).unwrap().filter(filter).unwrap();
        let batch = scanner.try_into_batch().await.unwrap();
        let mut ids = batch["id"].as_primitive::<Int32Type>().values().to_vec();
        ids.sort_unstable();
        assert_eq!(ids, expected, "`{filter}`");
        assert_eq!(
            dataset.count_rows(Some(filter.to_string())).await.unwrap(),
            expected.len(),
            "count_rows(`{filter}`)"
        );
    }
}

/// A fragment-scoped flat (unindexed) full-text search with a scoped BTree
/// scalar-index prefilter combines through `PrefilterUnionExec`, whose output
/// is row-id domain. The flat FTS node (`FlatMatchQueryExec`) must recognize
/// that and skip re-converting it, or it misreads stable row ids as physical
/// offsets and fails a live fragment.
#[tokio::test]
async fn test_stable_flat_fts_scoped_scalar_prefilter() {
    let batch = record_batch!(
        ("id", Int32, (0..9).collect::<Vec<_>>()),
        ("text", Utf8, vec!["token"; 9])
    )
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        "memory://",
        Some(WriteParams {
            enable_stable_row_ids: true,
            max_rows_per_file: 3,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &["id"],
            IndexType::BTree,
            None,
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();

    let query = FullTextSearchQuery::new("token".to_owned())
        .with_column("text".to_owned())
        .unwrap();
    let mut baseline = dataset.scan();
    baseline
        .with_fragments(vec![dataset.fragments()[1].clone()])
        .use_scalar_index(false)
        .filter("id >= 3 AND id < 6")
        .unwrap();
    baseline.full_text_search(query.clone()).unwrap();
    assert_eq!(baseline.try_into_batch().await.unwrap().num_rows(), 3);

    let mut scanner = dataset.scan();
    scanner
        .with_fragments(vec![dataset.fragments()[1].clone()])
        .prefilter(true)
        .filter("id >= 3 AND id < 6")
        .unwrap();
    scanner.full_text_search(query).unwrap();
    assert_eq!(scanner.try_into_batch().await.unwrap().num_rows(), 3);
}

#[rstest]
#[case::decimal_to_integer("CAST(price AS INT) = 5", vec![1, 2])]
#[case::arrow_cast("arrow_cast(price, 'Int32') = 5", vec![1, 2])]
#[case::cast_input_needs_simplifying("CAST(coalesce(price, 0) AS INT) != 5", vec![3])]
#[case::try_cast_overflow("TRY_CAST(big AS INT) != 5", vec![3])]
#[tokio::test]
async fn test_filter_and_delete_with_value_changing_cast(
    #[case] filter: &str,
    #[case] matching: Vec<i32>,
    #[values(
        (LanceFileVersion::Legacy, false),
        (LanceFileVersion::V2_1, false),
        (LanceFileVersion::V2_1, true)
    )]
    version_and_indexed: (LanceFileVersion, bool),
) {
    let (version, indexed) = version_and_indexed;
    // 5.30, 5.00 and 6.75; the second value of `big` does not fit an INT.
    let price = Decimal128Array::from(vec![530, 500, 675])
        .with_precision_and_scale(10, 2)
        .unwrap();
    let batch = RecordBatch::try_from_iter([
        ("id", Arc::new(Int32Array::from(vec![1, 2, 3])) as ArrayRef),
        ("price", Arc::new(price) as ArrayRef),
        (
            "big",
            Arc::new(Int64Array::from(vec![5, 3_000_000_000, 7])) as ArrayRef,
        ),
    ])
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
        "memory://",
        Some(WriteParams {
            data_storage_version: Some(version),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    if indexed {
        for column in ["price", "big"] {
            dataset
                .create_index(
                    &[column],
                    IndexType::BTree,
                    None,
                    &ScalarIndexParams::default(),
                    false,
                )
                .await
                .unwrap();
        }
    }

    let mut scan = dataset.scan();
    scan.filter(filter).unwrap();
    let result = scan.try_into_batch().await.unwrap();
    let ids = result["id"].as_primitive::<Int32Type>().values().to_vec();
    assert_eq!(ids, matching);

    dataset.delete(filter).await.unwrap();
    let kept = dataset.scan().try_into_batch().await.unwrap();
    let ids = kept["id"].as_primitive::<Int32Type>().values().to_vec();
    let expected = (1..=3)
        .filter(|id| !matching.contains(id))
        .collect::<Vec<_>>();
    assert_eq!(ids, expected);
}

#[rstest]
#[case::not_equal("CAST(big AS INT) != 5")]
#[case::equal("CAST(big AS INT) = 3000000000")]
#[case::fewer_digits("CAST(price AS DECIMAL(5, 2)) != 5")]
#[tokio::test]
async fn test_filter_and_delete_with_overflowing_cast_fail(
    #[case] filter: &str,
    #[values(false, true)] indexed: bool,
) {
    // `big` and `price` each hold one value that does not fit the cast type.
    let price = Decimal128Array::from(vec![530, 500, 1_234_567])
        .with_precision_and_scale(10, 2)
        .unwrap();
    let batch = RecordBatch::try_from_iter([
        ("id", Arc::new(Int32Array::from(vec![1, 2, 3])) as ArrayRef),
        ("price", Arc::new(price) as ArrayRef),
        (
            "big",
            Arc::new(Int64Array::from(vec![5, 3_000_000_000, 7])) as ArrayRef,
        ),
    ])
    .unwrap();
    // Without simplification the cast reports the overflow.
    let planner = lance_datafusion::planner::Planner::new(batch.schema());
    let unsimplified = planner
        .create_physical_expr(&planner.parse_filter(filter).unwrap())
        .unwrap();
    assert!(unsimplified.evaluate(&batch).is_err());

    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
        "memory://",
        None,
    )
    .await
    .unwrap();
    if indexed {
        for column in ["price", "big"] {
            dataset
                .create_index(
                    &[column],
                    IndexType::BTree,
                    None,
                    &ScalarIndexParams::default(),
                    false,
                )
                .await
                .unwrap();
        }
    }

    let mut scan = dataset.scan();
    scan.filter(filter).unwrap();
    let result = scan.try_into_batch().await;
    assert!(result.is_err(), "{result:?}");

    assert!(dataset.delete(filter).await.is_err());
    assert_eq!(dataset.count_rows(None).await.unwrap(), 3);
}
