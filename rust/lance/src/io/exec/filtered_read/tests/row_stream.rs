// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use arrow_array::types::Int32Type;
use arrow_array::{Float32Array, LargeBinaryArray, StringArray, UInt64Array};
use arrow_schema::{DataType, Field as ArrowField, Fields, Schema as ArrowSchema};
use datafusion::datasource::memory::MemorySourceConfig;
use datafusion::physical_expr::{LexOrdering, PhysicalSortExpr, expressions::col};
use datafusion::physical_plan::ExecutionPlanProperties;
use datafusion::physical_plan::sorts::sort::SortExec;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::prelude::SessionConfig;
use lance_datafusion::exec::OneShotExec;
use rstest::rstest;

use crate::blob::{BlobArrayBuilder, blob_field};
use crate::dataset::fragment::tests::demand_row_ids::{fixture as row_id_fixture, lineage_reads};
use crate::dataset::{Dataset, WriteParams};
use crate::utils::test::NoContextTestFixture;
use lance_core::datatypes::BlobHandling;

struct TakeFixture {
    dataset: Arc<Dataset>,
    _tmp_dir: TempStrDir,
}

/// 30 rows across 3 fragments with columns i, s, and struct{x, y}
async fn take_fixture_with_metadata(
    stable_row_ids: bool,
    metadata: HashMap<String, String>,
) -> TakeFixture {
    let struct_fields = Fields::from(vec![
        Arc::new(ArrowField::new("x", DataType::Int32, false)),
        Arc::new(ArrowField::new("y", DataType::Int32, false)),
    ]);
    let schema = Arc::new(ArrowSchema::new_with_metadata(
        vec![
            ArrowField::new("i", DataType::Int32, false),
            ArrowField::new("s", DataType::Utf8, false),
            ArrowField::new("struct", DataType::Struct(struct_fields.clone()), false),
        ],
        metadata,
    ));
    let batches: Vec<RecordBatch> = (0..3)
        .map(|batch_id| {
            let value_range = batch_id * 10..batch_id * 10 + 10;
            RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int32Array::from_iter_values(value_range.clone())),
                    Arc::new(StringArray::from_iter_values(
                        value_range.clone().map(|v| format!("s-{v}")),
                    )),
                    Arc::new(arrow_array::StructArray::new(
                        struct_fields.clone(),
                        vec![
                            Arc::new(Int32Array::from_iter(value_range.clone())),
                            Arc::new(Int32Array::from_iter(value_range)),
                        ],
                        None,
                    )),
                ],
            )
            .unwrap()
        })
        .collect();

    let tmp_dir = TempStrDir::default();
    let uri = tmp_dir.as_str();
    let params = WriteParams {
        max_rows_per_file: 10,
        enable_stable_row_ids: stable_row_ids,
        ..Default::default()
    };
    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema);
    Dataset::write(reader, uri, Some(params)).await.unwrap();
    TakeFixture {
        dataset: Arc::new(Dataset::open(uri).await.unwrap()),
        _tmp_dir: tmp_dir,
    }
}

async fn take_fixture(stable_row_ids: bool) -> TakeFixture {
    take_fixture_with_metadata(stable_row_ids, HashMap::new()).await
}

/// Wrap batches of (payload, key) rows into an input plan
fn rows_input(batches: Vec<RecordBatch>) -> Arc<dyn ExecutionPlan> {
    let schema = batches[0].schema();
    let stream = futures::stream::iter(batches.into_iter().map(Ok));
    let stream = Box::pin(RecordBatchStreamAdapter::new(schema, stream));
    Arc::new(OneShotExec::new(stream))
}

fn take_plan(
    dataset: &Arc<Dataset>,
    input: Arc<dyn ExecutionPlan>,
    columns: &[&str],
) -> Result<FilteredReadExec> {
    let projection = dataset
        .empty_projection()
        .union_columns(columns, OnMissing::Error)
        .unwrap();
    FilteredReadExec::try_new(
        dataset.clone(),
        FilteredReadOptions::new(projection),
        Some(input),
    )
}

fn take_plan_sized(
    dataset: &Arc<Dataset>,
    input: Arc<dyn ExecutionPlan>,
    columns: &[&str],
    batch_size: u32,
) -> Result<FilteredReadExec> {
    let projection = dataset
        .empty_projection()
        .union_columns(columns, OnMissing::Error)
        .unwrap();
    FilteredReadExec::try_new(
        dataset.clone(),
        FilteredReadOptions::new(projection).with_batch_size(batch_size),
        Some(input),
    )
}

async fn run(plan: &FilteredReadExec) -> Vec<RecordBatch> {
    plan.execute(0, Arc::new(TaskContext::default()))
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap()
}

#[rstest]
#[case::row_ids(true)]
#[case::row_addresses(false)]
#[tokio::test]
async fn row_stream_loads_only_for_id_mapping(#[case] stable_ids: bool) {
    let (_dir, dataset) = row_id_fixture(true).await;
    let dataset = Arc::new(dataset);
    let fragments = dataset.get_fragments();
    let keys = [Some(14_u64), None, Some(2), Some(13), Some(2)].map(|id| {
        id.map(|id| {
            if stable_ids {
                id
            } else {
                RowAddress::new_from_parts(fragments[id as usize / 12].id() as u32, id as u32 % 12)
                    .into()
            }
        })
    });
    let key_column = if stable_ids { ROW_ID } else { ROW_ADDR };
    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        key_column,
        DataType::UInt64,
        true,
    )]));
    let input =
        RecordBatch::try_new(schema, vec![Arc::new(UInt64Array::from(keys.to_vec()))]).unwrap();
    let input = rows_input(vec![input]);
    let options = FilteredReadOptions::basic_full_read(&dataset);
    let plan = FilteredReadExec::try_new(dataset.clone(), options, Some(input)).unwrap();
    dataset.table_state.storage.io_stats_incremental();
    let batches = run(&plan).await;
    let batch = concat_batches(&plan.schema(), &batches).unwrap();
    assert_eq!(
        batch["i"].as_primitive::<Int32Type>().values().as_ref(),
        [14, 2, 2]
    );
    let stats = dataset.table_state.storage.io_stats_incremental();
    for fragment in fragments {
        assert_eq!(
            lineage_reads(&stats, &fragment) > 0,
            stable_ids,
            "{stats:?}"
        );
    }
}

#[rstest]
#[case::unique(vec![Some(14_u64), None, Some(2), Some(13)], vec![(2, 2), (14, 0)])]
#[case::duplicate(vec![Some(14_u64), None, Some(2), Some(13), Some(2)], vec![(2, 2), (2, 4), (14, 0)])]
#[tokio::test]
async fn unordered_row_stream_keeps_occurrence_payload(
    #[case] keys: Vec<Option<u64>>,
    #[case] expected: Vec<(i32, u32)>,
) {
    let (_dir, dataset) = row_id_fixture(true).await;
    let dataset = Arc::new(dataset);
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new(ROW_ID, DataType::UInt64, true),
        ArrowField::new("occurrence", DataType::UInt32, false),
    ]));
    let input = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(UInt64Array::from(keys.clone())),
            Arc::new(UInt32Array::from_iter_values(0..keys.len() as u32)),
        ],
    )
    .unwrap();
    let mut options = FilteredReadOptions::basic_full_read(&dataset);
    options.unordered_row_stream = true;
    let read = FilteredReadExec::try_new(dataset, options, Some(rows_input(vec![input]))).unwrap();
    assert_eq!(read.maintains_input_order(), [false]);
    assert!(read.properties().output_ordering().is_none());
    let batches = run(&read).await;
    let result = concat_batches(&read.schema(), &batches).unwrap();
    let mut pairs: Vec<_> = result["i"]
        .as_primitive::<Int32Type>()
        .values()
        .iter()
        .copied()
        .zip(
            result["occurrence"]
                .as_primitive::<arrow_array::types::UInt32Type>()
                .values()
                .iter()
                .copied(),
        )
        .collect();
    pairs.sort_unstable();
    assert_eq!(pairs, expected);
}

#[rstest]
#[case::retain_ordering(true, false)]
#[case::remap_and_keep_prefix(false, false)]
#[case::retain_key_ordering(true, true)]
#[case::drop_missing_leading_key(false, true)]
#[tokio::test]
async fn row_stream_preserves_ordering_properties(
    #[case] retain_row_id: bool,
    #[case] order_by_row_id_first: bool,
) {
    let fixture = take_fixture(false).await;
    let batch = arrow_array::record_batch!(
        ("_rowid", UInt64, [2, 0, 1]),
        ("payload", Float32, [1.0, 3.0, 2.0])
    )
    .unwrap();
    let input = rows_input(vec![batch]);
    let columns = if order_by_row_id_first {
        [ROW_ID, "payload"]
    } else {
        ["payload", ROW_ID]
    };
    let ordering = LexOrdering::new(
        columns
            .iter()
            .map(|name| PhysicalSortExpr::new_default(col(name, &input.schema()).unwrap())),
    )
    .unwrap();
    let sorted = Arc::new(SortExec::new(ordering, input.clone()));
    let mut projection = fixture
        .dataset
        .empty_projection()
        .union_column("i", OnMissing::Error)
        .unwrap();
    projection.with_row_id = retain_row_id;
    let plan = Arc::new(
        FilteredReadExec::try_new(
            fixture.dataset.clone(),
            FilteredReadOptions::new(projection),
            Some(sorted),
        )
        .unwrap(),
    );
    assert_eq!(plan.maintains_input_order(), vec![true]);

    let expected = LexOrdering::new(
        columns
            .iter()
            .take_while(|name| **name != ROW_ID || retain_row_id)
            .map(|name| PhysicalSortExpr::new_default(col(name, &plan.schema()).unwrap()))
            .collect::<Vec<_>>(),
    );
    assert_eq!(plan.properties().output_ordering(), expected.as_ref());

    // Replacing the input must not leave stale ordering properties.
    let rebuilt = plan
        .replace_children(
            vec![input],
            ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
        )
        .unwrap();
    assert!(rebuilt.output_ordering().is_none());
    assert_eq!(rebuilt.maintains_input_order(), vec![true]);

    let scan = FilteredReadExec::try_new(
        fixture.dataset.clone(),
        FilteredReadOptions::basic_full_read(&fixture.dataset),
        None,
    )
    .unwrap();
    assert!(scan.maintains_input_order().is_empty());
    assert!(scan.properties().output_ordering().is_none());
}

#[rstest]
#[case::aligned(false, HashMap::new())]
#[case::reordered(
    true,
    HashMap::from([("input_only".to_string(), "true".to_string())])
)]
#[tokio::test]
async fn row_stream_output_preserves_plan_schema_metadata(
    #[case] reordered: bool,
    #[case] input_metadata: HashMap<String, String>,
) {
    let dataset_metadata = HashMap::from([(
        "embedding_functions".to_string(),
        "[{\"name\":\"test\"}]".to_string(),
    )]);
    let fixture = take_fixture_with_metadata(false, dataset_metadata.clone()).await;
    let addr = |frag: u64, off: u64| (frag << 32) | off;
    let keys = if reordered {
        vec![addr(1, 0), addr(0, 0)]
    } else {
        vec![addr(0, 0), addr(0, 1)]
    };
    let input_schema = Arc::new(ArrowSchema::new_with_metadata(
        vec![
            ArrowField::new("payload", DataType::Float32, false),
            ArrowField::new(ROW_ADDR, DataType::UInt64, false),
        ],
        input_metadata,
    ));
    let input = RecordBatch::try_new(
        input_schema,
        vec![
            Arc::new(Float32Array::from(vec![0.5, 1.5])),
            Arc::new(UInt64Array::from(keys)),
        ],
    )
    .unwrap();

    let plan = take_plan(&fixture.dataset, rows_input(vec![input]), &["i"]).unwrap();
    let expected_schema = plan.schema();
    assert_eq!(expected_schema.metadata(), &dataset_metadata);
    let batches = run(&plan).await;

    assert!(!batches.is_empty());
    assert!(
        batches
            .iter()
            .all(|batch| batch.schema() == expected_schema),
        "row-stream output did not match the plan schema for reordered={reordered}"
    );
}

/// A sparse plan constructs fragment handles only for the fragments
/// it selects, keeping their candidate-list position as priority —
/// no metadata is loaded or retained for unselected fragments
#[tokio::test]
async fn sparse_plan_scopes_only_selected_fragments() {
    let fixture = take_fixture(false).await;
    let dataset = &fixture.dataset;
    let descriptors = dataset.fragments().clone();
    assert_eq!(descriptors.len(), 3);

    let mut rows = BTreeMap::new();
    rows.insert(2u32, vec![0u64..5]);
    let plan = FilteredReadInternalPlan {
        ranges_exclude_deletions: false,
        rows,
        all_live_rows: false,
        physical_selection: None,
        filters: HashMap::new(),
        scan_range_after_filter: None,
    };
    let options = FilteredReadOptions::basic_full_read(dataset);
    let scheduler = FilteredReadStream::make_scan_scheduler(dataset, &options);
    let base_schedulers = FilteredReadStream::make_base_schedulers(dataset, &options);

    let scoped = FilteredReadStream::plan_to_scoped_fragments(
        &plan,
        &descriptors,
        dataset,
        &options,
        scheduler,
        base_schedulers,
        true,
    )
    .unwrap();
    assert_eq!(scoped.len(), 1);
    assert_eq!(scoped[0].fragment.id(), 2);
    assert_eq!(scoped[0].priority, 2);
}

/// Fragment reads planned for one scan carry the same base scheduler
/// cache, so files on another base (a shallow clone) share one
/// scheduler instead of building one per opened file
#[tokio::test]
async fn scoped_fragments_share_one_scheduler_per_base() {
    let fixture = take_fixture(false).await;
    let mut source = fixture.dataset.as_ref().clone();
    source
        .tags()
        .create("to_clone", source.version().version)
        .await
        .unwrap();
    let clone_dir = TempStrDir::default();
    let cloned = Arc::new(
        source
            .shallow_clone(&clone_dir, "to_clone", None)
            .await
            .unwrap(),
    );
    let descriptors = cloned.fragments().clone();
    assert_eq!(descriptors.len(), 3);
    assert!(
        descriptors
            .iter()
            .all(|frag| frag.files.iter().all(|file| file.base_id.is_some()))
    );

    let rows = descriptors
        .iter()
        .map(|frag| (frag.id as u32, vec![0u64..10]))
        .collect::<BTreeMap<_, _>>();
    let plan = FilteredReadInternalPlan {
        ranges_exclude_deletions: false,
        rows,
        all_live_rows: false,
        physical_selection: None,
        filters: HashMap::new(),
        scan_range_after_filter: None,
    };
    let options = FilteredReadOptions::basic_full_read(&cloned);
    let scheduler = FilteredReadStream::make_scan_scheduler(&cloned, &options);
    let base_schedulers = FilteredReadStream::make_base_schedulers(&cloned, &options);
    let scoped = FilteredReadStream::plan_to_scoped_fragments(
        &plan,
        &descriptors,
        &cloned,
        &options,
        scheduler,
        base_schedulers.clone(),
        true,
    )
    .unwrap();
    assert_eq!(scoped.len(), 3);

    for scoped_fragment in &scoped {
        scoped_fragment
            .fragment
            .open(cloned.schema(), scoped_fragment.frag_read_config())
            .await
            .unwrap();
    }
    assert_eq!(base_schedulers.num_cached_bases(), 1);
}

/// Output preserves the input's row order, duplicates, and payload
#[rstest]
#[case::by_row_addr(false, ROW_ADDR)]
#[case::by_row_id(false, ROW_ID)]
#[case::stable_by_row_addr(true, ROW_ADDR)]
#[case::stable_by_row_id(true, ROW_ID)]
#[tokio::test]
async fn take_preserves_order_dups_and_payload(#[case] stable_row_ids: bool, #[case] key: &str) {
    let fixture = take_fixture(stable_row_ids).await;

    // Stable row ids are assigned sequentially on write, so the id of
    // row `i` is `i`; without them id == address
    let addr = |frag: u64, off: u64| (frag << 32) | off;
    let keys: Vec<u64> = if key == ROW_ID && stable_row_ids {
        vec![21, 3, 15, 21, 0]
    } else {
        vec![
            addr(2, 1), // i = 21
            addr(0, 3), // i = 3
            addr(1, 5), // i = 15
            addr(2, 1), // i = 21 (duplicate)
            addr(0, 0), // i = 0
        ]
    };
    let expected_i: Vec<i32> = vec![21, 3, 15, 21, 0];

    let input_schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("payload", DataType::Float32, false),
        ArrowField::new(key, DataType::UInt64, true),
    ]));
    let payload: Vec<f32> = (0..keys.len()).map(|v| v as f32 * 0.5).collect();
    let batch = RecordBatch::try_new(
        input_schema.clone(),
        vec![
            Arc::new(Float32Array::from(payload.clone())),
            Arc::new(UInt64Array::from(keys.clone())),
        ],
    )
    .unwrap();
    let batches = vec![batch.slice(0, 3), batch.slice(3, 2)];

    let plan = take_plan(&fixture.dataset, rows_input(batches), &["s", "i"]).unwrap();
    assert!(plan.row_stream_input().is_some());
    // Input columns, then new fields; the unrequested key is stripped
    assert_eq!(
        plan.schema()
            .fields()
            .iter()
            .map(|f| f.name().clone())
            .collect::<Vec<_>>(),
        vec!["payload", "i", "s"]
    );

    let result = run(&plan).await;
    assert_eq!(result.len(), 1);
    assert_eq!(result[0].num_rows(), 5);
    let result = concat_batches(&plan.schema(), &result).unwrap();

    let i_col = result.column_by_name("i").unwrap();
    assert_eq!(
        i_col.as_primitive::<arrow::datatypes::Int32Type>().values(),
        &expected_i[..]
    );
    let s_col = result.column_by_name("s").unwrap().as_string::<i32>();
    for (row, i) in expected_i.iter().enumerate() {
        assert_eq!(s_col.value(row), format!("s-{i}"));
    }
    let payload_col = result
        .column_by_name("payload")
        .unwrap()
        .as_primitive::<Float32Type>();
    assert_eq!(payload_col.values(), &payload[..]);
}

#[tokio::test]
async fn blob_take_reserves_one_complete_duplicate_expanded_output() {
    let tmp_dir = TempStrDir::default();
    let first_payload = vec![0x11; 1024];
    let second_payload = vec![0x22; 1024];
    let mut blobs = BlobArrayBuilder::new(2);
    blobs.push_bytes(&first_payload).unwrap();
    blobs.push_bytes(&second_payload).unwrap();
    let schema = Arc::new(ArrowSchema::new(vec![blob_field("blob", false)]));
    let batch = RecordBatch::try_new(schema.clone(), vec![blobs.finish().unwrap()]).unwrap();
    let dataset = Arc::new(
        Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            tmp_dir.as_str(),
            Some(WriteParams {
                data_storage_version: Some(lance_file::version::LanceFileVersion::V2_2),
                max_rows_per_file: 1,
                ..Default::default()
            }),
        )
        .await
        .unwrap(),
    );

    let first = 0_u64;
    let second = 1_u64 << 32;
    let mut keys = vec![first; 100];
    keys.push(second);
    let input_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        ROW_ADDR,
        DataType::UInt64,
        false,
    )]));
    let input =
        RecordBatch::try_new(input_schema, vec![Arc::new(UInt64Array::from(keys))]).unwrap();
    let projection = dataset
        .empty_projection()
        .union_columns(["blob"], OnMissing::Error)
        .unwrap()
        .with_blob_handling(BlobHandling::AllBinary);
    let plan = FilteredReadExec::try_new(
        dataset,
        FilteredReadOptions::new(projection)
            .with_batch_size(101)
            .with_materialization_readahead_bytes(512),
        Some(rows_input(vec![input])),
    )
    .unwrap();

    let batches = tokio::time::timeout(std::time::Duration::from_secs(10), async {
        run(&plan).await
    })
    .await
    .expect("row-stream blob materialization must make progress");
    let output = concat_batches(&plan.schema(), &batches).unwrap();
    assert!(
        plan.materialization_context.peak_reserved_bytes() >= (101 * first_payload.len()) as u64
    );
    let blobs = output
        .column_by_name("blob")
        .unwrap()
        .as_any()
        .downcast_ref::<LargeBinaryArray>()
        .unwrap();
    assert_eq!(blobs.len(), 101);
    assert!(
        blobs
            .iter()
            .take(100)
            .all(|value| value == Some(first_payload.as_slice()))
    );
    assert_eq!(blobs.value(100), second_payload.as_slice());
}

/// An ordered take reads ahead as many batches as the scan decodes
/// concurrently within the session's limit, and never fewer than the
/// default
#[rstest]
#[case::default_minimum(1, 16, ROW_STREAM_CONCURRENT_BATCHES)]
#[case::configured(8, 16, 8)]
#[case::session_limit(8, 6, 6)]
#[tokio::test]
async fn take_reads_ahead_by_decode_parallelism(
    #[case] parallelism: usize,
    #[case] target_partitions: usize,
    #[case] expected: usize,
) {
    let fixture = take_fixture(false).await;
    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        ROW_ADDR,
        DataType::UInt64,
        true,
    )]));
    let pulled = Arc::new(AtomicUsize::new(0));
    let batches = (0..10).map({
        let (schema, pulled) = (schema.clone(), pulled.clone());
        move |offset| {
            pulled.fetch_add(1, Ordering::Relaxed);
            let keys = Arc::new(UInt64Array::from(vec![offset]));
            Ok(RecordBatch::try_new(schema.clone(), vec![keys])?)
        }
    });
    let input = RecordBatchStreamAdapter::new(schema, futures::stream::iter(batches));
    let projection = fixture
        .dataset
        .empty_projection()
        .union_column("i", OnMissing::Error)
        .unwrap();
    let options = FilteredReadOptions::new(projection)
        .with_batch_size(1)
        .with_threading_mode(FilteredReadThreadingMode::OnePartitionMultipleThreads(
            parallelism,
        ));
    let plan = FilteredReadExec::try_new(
        fixture.dataset.clone(),
        options,
        Some(Arc::new(OneShotExec::new(Box::pin(input)))),
    )
    .unwrap();

    let config = SessionConfig::new().with_target_partitions(target_partitions);
    let context = Arc::new(TaskContext::default().with_session_config(config));
    let mut output = plan.execute(0, context).unwrap();
    output.try_next().await.unwrap().unwrap();
    assert_eq!(pulled.load(Ordering::Relaxed), expected);
}

/// Tiny input batches merge up to the target and oversized ones pass
/// through whole, preserving order across the boundaries
#[tokio::test]
async fn take_coalesces_input_to_batch_size() {
    let fixture = take_fixture(false).await;

    let addr = |frag: u64, off: u64| (frag << 32) | off;
    let keys: Vec<u64> = vec![
        addr(2, 3), // i = 23
        addr(0, 1), // i = 1
        addr(1, 4), // i = 14
        addr(0, 7), // i = 7
        addr(2, 0), // i = 20
        addr(1, 1), // i = 11
        addr(0, 2), // i = 2
    ];
    let expected_i: Vec<i32> = vec![23, 1, 14, 7, 20, 11, 2];
    let input_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        ROW_ADDR,
        DataType::UInt64,
        true,
    )]));
    let batch = RecordBatch::try_new(
        input_schema.clone(),
        vec![Arc::new(UInt64Array::from(keys.clone()))],
    )
    .unwrap();

    let assert_batches =
        |result: Vec<RecordBatch>, schema: SchemaRef, expected_sizes: Vec<usize>| {
            assert_eq!(
                result.iter().map(|b| b.num_rows()).collect::<Vec<_>>(),
                expected_sizes
            );
            let merged = concat_batches(&schema, &result).unwrap();
            let i_col = merged.column_by_name("i").unwrap();
            assert_eq!(
                i_col.as_primitive::<arrow::datatypes::Int32Type>().values(),
                &expected_i[..]
            );
        };

    // Seven one-row batches merge whenever the buffer reaches 3 rows
    let tiny = (0..7).map(|i| batch.slice(i, 1)).collect::<Vec<_>>();
    let plan = take_plan_sized(&fixture.dataset, rows_input(tiny), &["i"], 3).unwrap();
    assert_batches(run(&plan).await, plan.schema(), vec![3, 3, 1]);

    // One oversized batch passes through whole — never split
    let plan =
        take_plan_sized(&fixture.dataset, rows_input(vec![batch.clone()]), &["i"], 3).unwrap();
    assert_batches(run(&plan).await, plan.schema(), vec![7]);

    // A large batch flushes the partial buffer and passes through
    let mixed = vec![batch.slice(0, 2), batch.slice(2, 5)];
    let plan = take_plan_sized(&fixture.dataset, rows_input(mixed), &["i"], 3).unwrap();
    assert_batches(run(&plan).await, plan.schema(), vec![2, 5]);

    // A batch that would push the buffer past the target flushes it
    // first, so merged batches never exceed the target
    let pairs = vec![
        batch.slice(0, 2),
        batch.slice(2, 2),
        batch.slice(4, 2),
        batch.slice(6, 1),
    ];
    let plan = take_plan_sized(&fixture.dataset, rows_input(pairs), &["i"], 3).unwrap();
    assert_batches(run(&plan).await, plan.schema(), vec![2, 2, 3]);

    // Mixed sizes: small batches merge without overshooting, and a
    // batch at the target after a partial buffer passes through whole
    let mixed = vec![
        batch.slice(0, 1),
        batch.slice(1, 1),
        batch.slice(2, 2),
        batch.slice(4, 3),
    ];
    let plan = take_plan_sized(&fixture.dataset, rows_input(mixed), &["i"], 3).unwrap();
    assert_batches(run(&plan).await, plan.schema(), vec![2, 2, 3]);
}

/// Storage-ordered input exercises the aligned fast path
#[rstest]
#[case::by_row_addr(ROW_ADDR)]
#[case::by_row_id(ROW_ID)]
#[tokio::test]
async fn take_aligned_input_fast_path(#[case] key: &str) {
    let fixture = take_fixture(false).await;

    let addr = |frag: u64, off: u64| (frag << 32) | off;
    let keys: Vec<u64> = vec![
        addr(0, 0), // i = 0
        addr(0, 3), // i = 3
        addr(1, 5), // i = 15
        addr(2, 1), // i = 21
        addr(2, 9), // i = 29
    ];
    let expected_i: Vec<i32> = vec![0, 3, 15, 21, 29];

    let input_schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("payload", DataType::Float32, false),
        ArrowField::new(key, DataType::UInt64, true),
    ]));
    let payload: Vec<f32> = (0..keys.len()).map(|v| v as f32 * 0.5).collect();
    let batch = RecordBatch::try_new(
        input_schema,
        vec![
            Arc::new(Float32Array::from(payload.clone())),
            Arc::new(UInt64Array::from(keys)),
        ],
    )
    .unwrap();

    let plan = take_plan(&fixture.dataset, rows_input(vec![batch]), &["i"]).unwrap();
    let result = concat_batches(&plan.schema(), &run(&plan).await).unwrap();
    assert_eq!(result.num_rows(), 5);
    let i_col = result.column_by_name("i").unwrap();
    assert_eq!(
        i_col.as_primitive::<arrow::datatypes::Int32Type>().values(),
        &expected_i[..]
    );
    let payload_col = result
        .column_by_name("payload")
        .unwrap()
        .as_primitive::<Float32Type>();
    assert_eq!(payload_col.values(), &payload[..]);
}

#[rstest]
#[case::by_row_addr(false, ROW_ADDR, false)]
#[case::by_row_id(false, ROW_ID, false)]
#[case::stable_by_row_addr(true, ROW_ADDR, false)]
#[case::explicit_scope(false, ROW_ADDR, true)]
#[tokio::test]
async fn take_skips_unrequested_fragment_metadata(
    #[case] stable_row_ids: bool,
    #[case] key: &str,
    #[case] explicit_scope: bool,
) {
    let fixture = take_fixture(stable_row_ids).await;
    let mut dataset = fixture.dataset.as_ref().clone();
    let manifest = Arc::make_mut(&mut dataset.manifest);
    let unrelated = &mut Arc::make_mut(&mut manifest.fragments)[1];
    // Looking up this fragment's physical row count would open its file.
    unrelated.physical_rows = None;
    unrelated.files[0].path = "must-not-open.lance".to_string();
    let dataset = Arc::new(dataset);

    let input = arrow_array::record_batch!((
        key,
        UInt64,
        vec![
            u64::from(RowAddress::new_from_parts(2, 1)),
            u64::from(RowAddress::new_from_parts(0, 3)),
        ]
    ))
    .unwrap();
    let projection = dataset
        .empty_projection()
        .union_columns(["i"], OnMissing::Error)
        .unwrap();
    let mut options = FilteredReadOptions::new(projection);
    if explicit_scope {
        let fragments = dataset.fragments().iter().rev().cloned().collect();
        options = options.with_fragments(Arc::new(fragments));
    }
    let plan = FilteredReadExec::try_new(dataset, options, Some(rows_input(vec![input]))).unwrap();
    let result = concat_batches(&plan.schema(), &run(&plan).await).unwrap();

    assert_eq!(
        result["i"]
            .as_primitive::<arrow::datatypes::Int32Type>()
            .values(),
        &[21, 3]
    );
}

/// A fragment-scoped take reads from the scoped fragments only; keys
/// pointing outside the scope drop like stale rows
#[rstest]
#[case::by_row_addr(false, ROW_ADDR)]
#[case::by_row_id(false, ROW_ID)]
#[case::stable_by_row_addr(true, ROW_ADDR)]
#[case::stable_by_row_id(true, ROW_ID)]
#[tokio::test]
async fn take_scoped_to_fragments(#[case] stable_row_ids: bool, #[case] key: &str) {
    let fixture = take_fixture(stable_row_ids).await;
    let subset = Arc::new(vec![fixture.dataset.fragments()[1].clone()]);

    let addr = |frag: u64, off: u64| (frag << 32) | off;
    // i = 12 inside the scoped fragment, i = 3 outside the scope
    let keys: Vec<u64> = if key == ROW_ID && stable_row_ids {
        vec![12, 3]
    } else {
        vec![addr(1, 2), addr(0, 3)]
    };
    let input_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        key,
        DataType::UInt64,
        true,
    )]));
    let batch =
        RecordBatch::try_new(input_schema, vec![Arc::new(UInt64Array::from(keys))]).unwrap();

    let projection = fixture
        .dataset
        .empty_projection()
        .union_columns(["i"], OnMissing::Error)
        .unwrap();
    let plan = FilteredReadExec::try_new(
        fixture.dataset.clone(),
        FilteredReadOptions::new(projection).with_fragments(subset),
        Some(rows_input(vec![batch])),
    )
    .unwrap();

    let result = concat_batches(&plan.schema(), &run(&plan).await).unwrap();
    assert_eq!(result.num_rows(), 1);
    let i_col = result
        .column_by_name("i")
        .unwrap()
        .as_primitive::<arrow::datatypes::Int32Type>();
    assert_eq!(i_col.value(0), 12);
}

/// A physical selection further narrows row-stream keys within each fragment.
#[rstest]
#[case::by_row_addr(false, ROW_ADDR)]
#[case::by_row_id(false, ROW_ID)]
#[case::stable_by_row_addr(true, ROW_ADDR)]
#[case::stable_by_row_id(true, ROW_ID)]
#[tokio::test]
async fn take_intersects_physical_selection(#[case] stable_row_ids: bool, #[case] key: &str) {
    let fixture = take_fixture(stable_row_ids).await;
    let addr = |frag: u64, off: u64| (frag << 32) | off;
    // Rows 3 and 21 are inside the physical selection. Row 8 is in a
    // selected fragment but outside its range, and row 15 is in an
    // unselected fragment.
    let keys: Vec<u64> = if key == ROW_ID && stable_row_ids {
        vec![3, 8, 21, 15]
    } else {
        vec![addr(0, 3), addr(0, 8), addr(2, 1), addr(1, 5)]
    };
    let input_schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("score", DataType::Float32, false),
        ArrowField::new(key, DataType::UInt64, true),
    ]));
    let input = RecordBatch::try_new(
        input_schema,
        vec![
            Arc::new(Float32Array::from(vec![0.9, 0.8, 0.7, 0.6])),
            Arc::new(UInt64Array::from(keys)),
        ],
    )
    .unwrap();

    let mut physical_rows = RowAddrTreeMap::new();
    physical_rows.insert_range(addr(0, 2)..addr(0, 5));
    physical_rows.insert_range(addr(2, 0)..addr(2, 2));
    let projection = fixture
        .dataset
        .empty_projection()
        .union_columns(["i"], OnMissing::Error)
        .unwrap();
    let plan = FilteredReadExec::try_new(
        fixture.dataset.clone(),
        FilteredReadOptions::new(projection)
            .with_physical_row_addr_prefilter(Arc::new(physical_rows)),
        Some(rows_input(vec![input])),
    )
    .unwrap();

    let result = concat_batches(&plan.schema(), &run(&plan).await).unwrap();
    assert_eq!(
        result
            .column_by_name("i")
            .unwrap()
            .as_primitive::<arrow::datatypes::Int32Type>()
            .values(),
        &[3, 21]
    );
    assert_eq!(
        result
            .column_by_name("score")
            .unwrap()
            .as_primitive::<Float32Type>()
            .values(),
        &[0.9, 0.7]
    );
}

#[rstest]
#[case::sparse(false, true)]
#[case::dense(true, true)]
#[case::stale_offsets(false, false)]
#[tokio::test]
async fn take_physical_selection_with_deletions(
    #[case] is_dense: bool,
    #[case] has_allowlist: bool,
) {
    const ROWS_PER_FRAGMENT: u32 = 11_000;
    let batch = arrow_array::record_batch!((
        "i",
        Int32,
        (0..3 * ROWS_PER_FRAGMENT as i32).collect::<Vec<_>>()
    ))
    .unwrap();
    let schema = batch.schema();
    let reader = RecordBatchIterator::new([Ok(batch)], schema);
    let params = WriteParams {
        max_rows_per_file: ROWS_PER_FRAGMENT as usize,
        ..Default::default()
    };
    let mut dataset = Dataset::write(reader, "memory://", Some(params))
        .await
        .unwrap();
    dataset
        .delete("i = 2 OR (i >= 22000 AND i % 2 = 0)")
        .await
        .unwrap();
    let dataset = Arc::new(dataset);
    let fragments = dataset.get_fragments();
    for (fragment, is_bitmap) in [(&fragments[0], false), (&fragments[2], true)] {
        let deleted = fragment.get_deletion_vector().await.unwrap().unwrap();
        assert!(matches!(
            (deleted.as_ref(), is_bitmap),
            (DeletionVector::Set(_), false) | (DeletionVector::Bitmap(_), true)
        ));
    }

    let addr = |fragment, offset| u64::from(RowAddress::new_from_parts(fragment, offset));
    let addresses = [
        Some(addr(2, 3)),
        Some(addr(0, 3)),
        Some(addr(0, 2)), // deleted from a set
        None,
        Some(addr(1, 1)),                 // outside fragment scope
        Some(addr(0, 8)),                 // outside the allowlist
        Some(addr(2, ROWS_PER_FRAGMENT)), // stale offset in a live fragment
        Some(addr(9, 0)),                 // stale fragment
        Some(addr(0, 3)),                 // duplicate
    ];
    let end = if is_dense { ROWS_PER_FRAGMENT } else { 7 };
    let offsets = (0..end).rev();
    let set_offsets = 100..if is_dense { 356 } else { 100 };
    let keys: Vec<_> = addresses
        .into_iter()
        .chain(offsets.clone().map(|offset| Some(addr(2, offset))))
        .chain(set_offsets.clone().map(|offset| Some(addr(0, offset))))
        .collect();
    let scores = (0..keys.len() as u32).collect::<Vec<_>>();
    let input =
        arrow_array::record_batch!((ROW_ADDR, UInt64, keys), ("score", UInt32, scores)).unwrap();
    let projection = dataset
        .empty_projection()
        .union_columns(["i"], OnMissing::Error)
        .unwrap();
    let scope = vec![
        dataset.fragments()[2].clone(),
        dataset.fragments()[0].clone(),
    ];
    let mut options = FilteredReadOptions::new(projection)
        .with_batch_size(2 * ROWS_PER_FRAGMENT)
        .with_fragments(Arc::new(scope));
    if has_allowlist {
        let mut allowed = RowAddrTreeMap::from_iter([addr(1, 1)]);
        allowed.insert_range(addr(0, 2)..addr(0, 6));
        allowed.insert_range(addr(0, 100)..addr(0, 356));
        allowed.insert_range(addr(2, 1)..addr(2, ROWS_PER_FRAGMENT));
        options = options.with_physical_row_addr_prefilter(Arc::new(allowed));
    }
    let plan = FilteredReadExec::try_new(dataset, options, Some(rows_input(vec![input]))).unwrap();
    let result = concat_batches(&plan.schema(), &run(&plan).await).unwrap();
    let mut expected_prefix = vec![(22_003, 0), (3, 1)];
    if !has_allowlist {
        expected_prefix.push((8, 5));
    }
    expected_prefix.push((3, 8));
    let expected_i = expected_prefix
        .iter()
        .map(|&(value, _)| value)
        .chain(
            offsets
                .clone()
                .filter(|offset| offset % 2 == 1)
                .map(|offset| 22_000 + offset as i32),
        )
        .chain(set_offsets.clone().map(|offset| offset as i32))
        .collect::<Vec<_>>();
    let expected_scores = expected_prefix
        .iter()
        .map(|&(_, score)| score)
        .chain(
            offsets
                .enumerate()
                .filter(|(_, offset)| offset % 2 == 1)
                .map(|(index, _)| (addresses.len() + index) as u32),
        )
        .chain(
            (addresses.len() as u32 + end)
                ..(addresses.len() as u32 + end + set_offsets.len() as u32),
        )
        .collect::<Vec<_>>();
    assert_eq!(
        result["i"]
            .as_primitive::<arrow_array::types::Int32Type>()
            .values(),
        &expected_i
    );
    assert_eq!(
        result["score"]
            .as_primitive::<arrow_array::types::UInt32Type>()
            .values(),
        &expected_scores
    );
}

/// A batch whose keys span the whole id range but hit only two rows:
/// the span prefilter must not misread coverage as membership
#[tokio::test]
async fn take_stable_ids_wide_key_span() {
    let fixture = take_fixture(true).await;
    // Last row of the last fragment, first row of the first: every
    // fragment's span overlaps, only two rows match
    let keys: Vec<u64> = vec![29, 0];
    let input_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        ROW_ID,
        DataType::UInt64,
        true,
    )]));
    let batch =
        RecordBatch::try_new(input_schema, vec![Arc::new(UInt64Array::from(keys))]).unwrap();

    let plan = take_plan(&fixture.dataset, rows_input(vec![batch]), &["i"]).unwrap();
    let result = concat_batches(&plan.schema(), &run(&plan).await).unwrap();
    let i_col = result
        .column_by_name("i")
        .unwrap()
        .as_primitive::<arrow::datatypes::Int32Type>();
    assert_eq!(i_col.values(), &[29, 0]);
}

/// Identity flags: requested-but-missing columns are synthesized,
/// carried ones kept, unrequested carried ones stripped
#[rstest]
#[case::unstable(false)]
#[case::stable(true)]
#[tokio::test]
async fn take_identity_flags(#[case] stable_row_ids: bool) {
    let fixture = take_fixture(stable_row_ids).await;
    let addr = |frag: u64, off: u64| (frag << 32) | off;

    let ids: Vec<u64> = if stable_row_ids {
        vec![21, 3]
    } else {
        vec![addr(2, 1), addr(0, 3)]
    };
    let expected_addrs: Vec<u64> = vec![addr(2, 1), addr(0, 3)];
    let expected_i: Vec<i32> = vec![21, 3];
    let id_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        ROW_ID,
        DataType::UInt64,
        true,
    )]));
    let id_batch =
        RecordBatch::try_new(id_schema, vec![Arc::new(UInt64Array::from(ids.clone()))]).unwrap();

    // Keep the carried _rowid and synthesize _rowaddr
    let projection = fixture
        .dataset
        .empty_projection()
        .union_columns(["i"], OnMissing::Error)
        .unwrap()
        .with_row_id()
        .with_row_addr();
    let plan = FilteredReadExec::try_new(
        fixture.dataset.clone(),
        FilteredReadOptions::new(projection),
        Some(rows_input(vec![id_batch.clone()])),
    )
    .unwrap();
    assert_eq!(
        plan.schema()
            .fields()
            .iter()
            .map(|f| f.name().clone())
            .collect::<Vec<_>>(),
        vec![ROW_ID, "i", ROW_ADDR]
    );
    let result = concat_batches(&plan.schema(), &run(&plan).await).unwrap();
    let id_col = result
        .column_by_name(ROW_ID)
        .unwrap()
        .as_primitive::<arrow::datatypes::UInt64Type>();
    assert_eq!(id_col.values(), &ids[..]);
    let addr_col = result
        .column_by_name(ROW_ADDR)
        .unwrap()
        .as_primitive::<arrow::datatypes::UInt64Type>();
    assert_eq!(addr_col.values(), &expected_addrs[..]);
    let i_col = result
        .column_by_name("i")
        .unwrap()
        .as_primitive::<arrow::datatypes::Int32Type>();
    assert_eq!(i_col.values(), &expected_i[..]);

    // Synthesize _rowaddr but strip the unrequested carried _rowid
    let projection = fixture
        .dataset
        .empty_projection()
        .union_columns(["i"], OnMissing::Error)
        .unwrap()
        .with_row_addr();
    let plan = FilteredReadExec::try_new(
        fixture.dataset.clone(),
        FilteredReadOptions::new(projection),
        Some(rows_input(vec![id_batch.clone()])),
    )
    .unwrap();
    assert_eq!(
        plan.schema()
            .fields()
            .iter()
            .map(|f| f.name().clone())
            .collect::<Vec<_>>(),
        vec!["i", ROW_ADDR]
    );
    let result = concat_batches(&plan.schema(), &run(&plan).await).unwrap();
    let addr_col = result
        .column_by_name(ROW_ADDR)
        .unwrap()
        .as_primitive::<arrow::datatypes::UInt64Type>();
    assert_eq!(addr_col.values(), &expected_addrs[..]);

    // Address-keyed input, synthesize _rowid (the reverse direction)
    let addr_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        ROW_ADDR,
        DataType::UInt64,
        true,
    )]));
    let addr_batch = RecordBatch::try_new(
        addr_schema,
        vec![Arc::new(UInt64Array::from(expected_addrs.clone()))],
    )
    .unwrap();
    let projection = fixture
        .dataset
        .empty_projection()
        .union_columns(["i"], OnMissing::Error)
        .unwrap()
        .with_row_id();
    let plan = FilteredReadExec::try_new(
        fixture.dataset.clone(),
        FilteredReadOptions::new(projection),
        Some(rows_input(vec![addr_batch])),
    )
    .unwrap();
    assert_eq!(
        plan.schema()
            .fields()
            .iter()
            .map(|f| f.name().clone())
            .collect::<Vec<_>>(),
        vec!["i", ROW_ID]
    );
    let result = concat_batches(&plan.schema(), &run(&plan).await).unwrap();
    let id_col = result
        .column_by_name(ROW_ID)
        .unwrap()
        .as_primitive::<arrow::datatypes::UInt64Type>();
    assert_eq!(id_col.values(), &ids[..]);

    // Fetch nothing, synthesize only (the AddRowAddrExec shape)
    let projection = fixture
        .dataset
        .empty_projection()
        .with_row_id()
        .with_row_addr();
    let plan = FilteredReadExec::try_new(
        fixture.dataset.clone(),
        FilteredReadOptions::new(projection),
        Some(rows_input(vec![id_batch])),
    )
    .unwrap();
    assert_eq!(
        plan.schema()
            .fields()
            .iter()
            .map(|f| f.name().clone())
            .collect::<Vec<_>>(),
        vec![ROW_ID, ROW_ADDR]
    );
    let result = concat_batches(&plan.schema(), &run(&plan).await).unwrap();
    let addr_col = result
        .column_by_name(ROW_ADDR)
        .unwrap()
        .as_primitive::<arrow::datatypes::UInt64Type>();
    assert_eq!(addr_col.values(), &expected_addrs[..]);
}

#[rstest]
#[case::created("_row_created_at_version")]
#[case::updated("_row_last_updated_at_version")]
#[tokio::test]
async fn take_version_columns(
    #[case] version: &str,
    #[values(false, true)] with_data: bool,
    #[values(false, true)] all_null: bool,
    #[values(ROW_ID, ROW_ADDR)] key: &str,
) {
    let fixture = take_fixture(true).await;
    let ids = if all_null {
        vec![None, None]
    } else {
        vec![Some(21_u64), None, Some(3), Some(999), Some(21)]
    };
    let keys = ids
        .into_iter()
        .map(|id| {
            id.map(|id| {
                if key == ROW_ID {
                    id
                } else {
                    u64::from(lance_core::utils::address::RowAddress::new_from_parts(
                        (id / 10) as u32,
                        (id % 10) as u32,
                    ))
                }
            })
        })
        .collect::<Vec<_>>();
    let input = RecordBatch::try_new(
        Arc::new(ArrowSchema::new(vec![ArrowField::new(
            key,
            DataType::UInt64,
            true,
        )])),
        vec![Arc::new(UInt64Array::from(keys))],
    )
    .unwrap();
    let columns = if with_data {
        vec!["i", version]
    } else {
        vec![version]
    };
    let plan = take_plan(&fixture.dataset, rows_input(vec![input]), &columns).unwrap();
    let result = concat_batches(&plan.schema(), &run(&plan).await).unwrap();
    let expected_rows = if all_null { 0 } else { 3 };
    assert_eq!(result.num_rows(), expected_rows);
    assert_eq!(result.num_columns(), 1 + usize::from(with_data));
    assert_eq!(result.schema(), plan.schema());
    assert_eq!(
        result[version]
            .as_primitive::<UInt64Type>()
            .values()
            .as_ref(),
        vec![1; expected_rows]
    );
    if with_data {
        let expected: &[i32] = if all_null { &[] } else { &[21, 3, 21] };
        assert_eq!(
            result["i"]
                .as_primitive::<arrow_array::types::Int32Type>()
                .values()
                .as_ref(),
            expected
        );
    }
}

/// New sub-fields merge into an existing struct column
#[tokio::test]
async fn take_merges_nested_struct() {
    let fixture = take_fixture(false).await;

    let data = fixture
        .dataset
        .scan()
        .project(&["struct"])
        .unwrap()
        .with_row_id()
        .try_into_batch()
        .await
        .unwrap();
    // Rebuild the input with only struct.y so struct.x must be taken
    let full_struct = data.column_by_name("struct").unwrap().as_struct();
    let y_only = arrow_array::StructArray::new(
        Fields::from(vec![Arc::new(ArrowField::new("y", DataType::Int32, false))]),
        vec![full_struct.column_by_name("y").unwrap().clone()],
        None,
    );
    let input_schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("struct", y_only.data_type().clone(), false),
        ArrowField::new(ROW_ID, DataType::UInt64, true),
    ]));
    let data = RecordBatch::try_new(
        input_schema,
        vec![
            Arc::new(y_only),
            data.column_by_name(ROW_ID).unwrap().clone(),
        ],
    )
    .unwrap();

    let projection = fixture
        .dataset
        .empty_projection()
        .union_column("struct.x", OnMissing::Error)
        .unwrap();
    let plan = FilteredReadExec::try_new(
        fixture.dataset.clone(),
        FilteredReadOptions::new(projection),
        Some(rows_input(vec![data])),
    )
    .unwrap();

    let expected_struct_type = DataType::Struct(Fields::from(vec![
        Arc::new(ArrowField::new("x", DataType::Int32, false)),
        Arc::new(ArrowField::new("y", DataType::Int32, false)),
    ]));
    assert_eq!(
        plan.schema().field_with_name("struct").unwrap().data_type(),
        &expected_struct_type
    );

    let result = concat_batches(&plan.schema(), &run(&plan).await).unwrap();
    assert_eq!(result.num_rows(), 30);
    let struct_col = result.column_by_name("struct").unwrap().as_struct();
    assert_eq!(
        struct_col.column_by_name("x").unwrap(),
        struct_col.column_by_name("y").unwrap()
    );
}

/// Input rows whose key no longer exists (deleted rows) are dropped
#[rstest]
#[case::by_row_addr(false, ROW_ADDR)]
#[case::by_row_id(false, ROW_ID)]
#[case::stable_by_row_addr(true, ROW_ADDR)]
#[case::stable_by_row_id(true, ROW_ID)]
#[tokio::test]
async fn take_drops_stale_keys(#[case] stable_row_ids: bool, #[case] key: &str) {
    let fixture = take_fixture(stable_row_ids).await;
    let mut dataset = fixture.dataset.as_ref().clone();
    dataset.delete("i = 15").await.unwrap();
    let dataset = Arc::new(dataset);

    let addr = |frag: u64, off: u64| (frag << 32) | off;
    // The pre-delete identifiers of rows 15 (now deleted) and 16
    let keys: Vec<u64> = if key == ROW_ID && stable_row_ids {
        vec![15, 16]
    } else {
        vec![addr(1, 5), addr(1, 6)]
    };
    let input_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        key,
        DataType::UInt64,
        true,
    )]));
    let batch = RecordBatch::try_new(
        input_schema.clone(),
        vec![Arc::new(UInt64Array::from(keys))],
    )
    .unwrap();

    // The input knows its exact row count; the take can only bound its own
    let input = MemorySourceConfig::try_new_exec(&[vec![batch]], input_schema, None).unwrap();
    let plan = take_plan(&dataset, input, &["i"]).unwrap();
    assert_eq!(
        StatisticsContext::new()
            .compute(&plan, &StatisticsArgs::new())
            .unwrap()
            .num_rows,
        Precision::Inexact(2)
    );
    let result = concat_batches(&plan.schema(), &run(&plan).await).unwrap();
    assert_eq!(result.num_rows(), 1);
    let i_col = result
        .column_by_name("i")
        .unwrap()
        .as_primitive::<arrow::datatypes::Int32Type>();
    assert_eq!(i_col.value(0), 16);
}

/// Keys of a fully deleted fragment (gone from the manifest) are
/// dropped like stale rows
#[rstest]
#[case::by_row_addr(false, ROW_ADDR)]
#[case::by_row_id(false, ROW_ID)]
#[case::stable_by_row_addr(true, ROW_ADDR)]
#[case::stable_by_row_id(true, ROW_ID)]
#[tokio::test]
async fn take_drops_keys_of_deleted_fragment(#[case] stable_row_ids: bool, #[case] key: &str) {
    let fixture = take_fixture(stable_row_ids).await;
    let mut dataset = fixture.dataset.as_ref().clone();
    dataset.delete("i >= 10 and i < 20").await.unwrap();
    let dataset = Arc::new(dataset);

    let addr = |frag: u64, off: u64| (frag << 32) | off;
    // The pre-delete identifiers of row 15 (fragment 1, now gone
    // from the manifest) and row 20 (fragment 2, still live)
    let keys: Vec<u64> = if key == ROW_ID && stable_row_ids {
        vec![15, 20]
    } else {
        vec![addr(1, 5), addr(2, 0)]
    };
    let input_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        key,
        DataType::UInt64,
        true,
    )]));
    let batch =
        RecordBatch::try_new(input_schema, vec![Arc::new(UInt64Array::from(keys))]).unwrap();

    let plan = take_plan(&dataset, rows_input(vec![batch]), &["i"]).unwrap();
    let result = concat_batches(&plan.schema(), &run(&plan).await).unwrap();
    assert_eq!(result.num_rows(), 1);
    let i_col = result
        .column_by_name("i")
        .unwrap()
        .as_primitive::<arrow::datatypes::Int32Type>();
    assert_eq!(i_col.value(0), 20);
}

/// After delete + compaction the stable row-id sequences are no
/// longer simple contiguous ranges; ids must still resolve to the
/// moved rows and deleted ids must still drop
#[tokio::test]
async fn take_stable_ids_after_compaction() {
    use crate::dataset::optimize::{CompactionOptions, compact_files};

    let fixture = take_fixture(true).await;
    let mut dataset = fixture.dataset.as_ref().clone();
    // Punch holes, then rewrite all fragments into one
    dataset.delete("i % 3 = 0").await.unwrap();
    compact_files(&mut dataset, CompactionOptions::default(), None)
        .await
        .unwrap();
    let dataset = Arc::new(dataset);
    assert_eq!(dataset.get_fragments().len(), 1);

    // Survivors in scattered order, plus a compacted-away id (15)
    let keys: Vec<u64> = vec![25, 1, 15, 14];
    let input_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        ROW_ID,
        DataType::UInt64,
        true,
    )]));
    let batch =
        RecordBatch::try_new(input_schema, vec![Arc::new(UInt64Array::from(keys))]).unwrap();

    let plan = take_plan(&dataset, rows_input(vec![batch]), &["i"]).unwrap();
    let result = concat_batches(&plan.schema(), &run(&plan).await).unwrap();
    let i_col = result
        .column_by_name("i")
        .unwrap()
        .as_primitive::<arrow::datatypes::Int32Type>();
    assert_eq!(i_col.values(), &[25, 1, 14]);
}

/// with_deleted_rows is rejected for a row-stream read
#[rstest]
#[case::unstable(false)]
#[case::stable(true)]
#[tokio::test]
async fn take_rejects_with_deleted_rows(#[case] stable_row_ids: bool) {
    let fixture = take_fixture(stable_row_ids).await;
    let input_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        ROW_ADDR,
        DataType::UInt64,
        true,
    )]));
    let batch =
        RecordBatch::try_new(input_schema, vec![Arc::new(UInt64Array::from(vec![0_u64]))]).unwrap();
    let projection = fixture
        .dataset
        .empty_projection()
        .union_columns(["i"], OnMissing::Error)
        .unwrap();
    let err = FilteredReadExec::try_new(
        fixture.dataset,
        FilteredReadOptions::new(projection)
            .with_deleted_rows()
            .unwrap(),
        Some(rows_input(vec![batch])),
    )
    .unwrap_err();
    assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
    assert!(err.to_string().contains("with_deleted_rows"));
}

/// Construction errors: no key column, nothing to read
#[tokio::test]
async fn take_construction_errors() {
    let fixture = take_fixture(false).await;
    let no_key_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "payload",
        DataType::UInt64,
        true,
    )]));
    let batch = RecordBatch::try_new(
        no_key_schema,
        vec![Arc::new(UInt64Array::from(vec![0_u64]))],
    )
    .unwrap();
    let err = take_plan(&fixture.dataset, rows_input(vec![batch]), &["s"]).unwrap_err();
    assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
    assert!(err.to_string().contains("must have a column"));

    // Taking fields the input already has: nothing to read
    let with_s_schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new(ROW_ADDR, DataType::UInt64, true),
        ArrowField::new("s", DataType::Utf8, false),
    ]));
    let with_s_batch = RecordBatch::try_new(
        with_s_schema,
        vec![
            Arc::new(UInt64Array::from(vec![0_u64])),
            Arc::new(StringArray::from(vec!["x"])),
        ],
    )
    .unwrap();
    let err = take_plan(&fixture.dataset, rows_input(vec![with_s_batch]), &["s"]).unwrap_err();
    assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
    assert!(err.to_string().contains("nothing to read"));
}

/// with_new_children re-derives the row-stream source and preserves the schema
#[tokio::test]
async fn take_with_new_children() {
    let fixture = take_fixture(false).await;
    let input_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        ROW_ID,
        DataType::UInt64,
        true,
    )]));
    let batch = RecordBatch::try_new(
        input_schema,
        vec![Arc::new(UInt64Array::from(vec![0_u64, 1]))],
    )
    .unwrap();
    let input = rows_input(vec![batch]);
    let plan: Arc<dyn ExecutionPlan> =
        Arc::new(take_plan(&fixture.dataset, input.clone(), &["s"]).unwrap());
    let rebuilt = plan
        .clone()
        .replace_children(
            vec![input],
            ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
        )
        .unwrap();
    assert_eq!(plan.schema(), rebuilt.schema());
    assert!(
        rebuilt
            .downcast_ref::<FilteredReadExec>()
            .unwrap()
            .row_stream_input()
            .is_some()
    );
}

/// Take-mode nodes can be created and executed without an active
/// tokio runtime (required for DataFusion foreign table providers)
#[test]
fn no_context_take_rows() {
    use lance_datafusion::datagen::DatafusionDatagenExt;
    use lance_datagen::{BatchCount, RowCount};

    let fixture = NoContextTestFixture::new();
    let dataset = Arc::new(fixture.dataset);
    let input = lance_datagen::gen_batch()
        .col(ROW_ID, lance_datagen::array::step::<UInt64Type>())
        .into_df_exec(RowCount::from(50), BatchCount::from(2));
    let plan = take_plan(&dataset, input, &["text"]).unwrap();
    plan.execute(0, Arc::new(TaskContext::default())).unwrap();
}

/// Reads `ids` by `_rowid` from a table whose fragments 0 and 1 (`i` in 0..10 and 10..20)
/// both hold row IDs 0..10, returning `i`.
async fn take_from_duplicated_ids(
    ids: Vec<u64>,
    edit: impl AsyncFnOnce(&mut Dataset),
    configure: impl FnOnce(&Dataset, FilteredReadOptions) -> FilteredReadOptions,
) -> DataFusionResult<Vec<i32>> {
    let fixture = take_fixture(true).await;
    let mut dataset = fixture.dataset.as_ref().clone();
    edit(&mut dataset).await;
    let mut manifest = dataset.manifest.as_ref().clone();
    let mut fragments = manifest.fragments.as_ref().clone();
    fragments[1].row_id_meta = fragments[0].row_id_meta.clone();
    manifest.fragments = Arc::new(fragments);
    dataset.manifest = Arc::new(manifest);
    let dataset = Arc::new(dataset);

    let input = arrow_array::record_batch!((ROW_ID, UInt64, ids)).unwrap();
    let projection = dataset
        .empty_projection()
        .union_columns(["i"], OnMissing::Error)
        .unwrap();
    let options = configure(&dataset, FilteredReadOptions::new(projection));
    let plan = FilteredReadExec::try_new(dataset, options, Some(rows_input(vec![input]))).unwrap();
    let batches: Vec<RecordBatch> = plan
        .execute(0, Arc::new(TaskContext::default()))?
        .try_collect()
        .await?;
    Ok(batches
        .iter()
        .flat_map(|batch| batch["i"].as_primitive::<Int32Type>().values().to_vec())
        .collect())
}

fn scope_to(positions: &[usize], dataset: &Dataset) -> Arc<Vec<Fragment>> {
    let fragments = dataset.fragments();
    Arc::new(positions.iter().map(|&i| fragments[i].clone()).collect())
}

/// A row ID live in two of the fragments being read is corruption, not a row to pick.
#[rstest]
#[case::whole_table(vec![25, 3], None)]
#[case::beside_an_unknown_id(vec![3, 1_000], None)]
#[case::scoped_to_both(vec![3], Some(vec![0, 1]))]
#[tokio::test]
async fn take_rejects_id_live_in_two_read_fragments(
    #[case] ids: Vec<u64>,
    #[case] scope: Option<Vec<usize>>,
) {
    let error = take_from_duplicated_ids(
        ids,
        async |_| {},
        |dataset, options| match scope {
            Some(scope) => options.with_fragments(scope_to(&scope, dataset)),
            None => options,
        },
    )
    .await
    .unwrap_err();
    let error = Error::from(error);
    assert!(matches!(error, Error::Internal { .. }), "{error:?}");
    assert!(
        error
            .to_string()
            .contains("stable row id 3 is live in multiple fragments"),
        "{error}"
    );
}

/// Only one copy is in the fragments being read, so there is nothing to choose between.
#[tokio::test]
async fn take_ignores_copies_outside_the_read_fragments() {
    let scoped = take_from_duplicated_ids(
        vec![25, 3],
        async |_| {},
        |dataset, options| options.with_fragments(scope_to(&[1, 2], dataset)),
    );
    assert_eq!(scoped.await.unwrap(), [25, 13]);

    let selected = take_from_duplicated_ids(
        vec![25, 3],
        async |_| {},
        |_, options| {
            let mut rows = RowAddrTreeMap::new();
            rows.insert_fragment(1);
            rows.insert_fragment(2);
            options.with_physical_row_addr_prefilter(Arc::new(rows))
        },
    );
    assert_eq!(selected.await.unwrap(), [25, 13]);
}

/// An update leaves its old copy behind, deleted.
#[tokio::test]
async fn take_reads_the_live_copy_of_an_updated_row() {
    let rows = take_from_duplicated_ids(
        vec![3, 25],
        async |dataset| {
            dataset.delete("i < 5").await.unwrap();
        },
        |_, options| options,
    );
    assert_eq!(rows.await.unwrap(), [13, 25]);
}

/// A scope can hold fragments as an older version described them. The read follows those
/// descriptors, not the ones in the dataset's manifest.
#[tokio::test]
async fn take_follows_the_scoped_fragment_descriptors() {
    let fixture = take_fixture(true).await;
    let old_fragment = fixture.dataset.fragments()[1].clone();
    let mut dataset = fixture.dataset.as_ref().clone();
    dataset.delete("i = 15").await.unwrap();
    let dataset = Arc::new(dataset);

    let input = arrow_array::record_batch!((ROW_ID, UInt64, [16, 15])).unwrap();
    let projection = dataset
        .empty_projection()
        .union_columns(["i"], OnMissing::Error)
        .unwrap();
    let options = FilteredReadOptions::new(projection).with_fragments(Arc::new(vec![old_fragment]));
    let plan = FilteredReadExec::try_new(dataset, options, Some(rows_input(vec![input]))).unwrap();
    let batches = run(&plan).await;
    let result = concat_batches(&plan.schema(), &batches).unwrap();
    assert_eq!(result["i"].as_primitive::<Int32Type>().values(), &[16, 15]);
}

/// The scope and the physical selection both narrow a read by stable ID, whatever the scope's order.
#[rstest]
#[case::reordered(&[2, 0], false, &[21, 3, 8, 3])]
#[case::repeated(&[2, 0, 2], false, &[21, 3, 8, 3])]
#[case::with_selection(&[2, 0], true, &[21, 3, 3])]
#[case::empty(&[], false, &[])]
#[tokio::test]
async fn take_stable_ids_with_scope_and_selection(
    #[case] scope: &[usize],
    #[case] has_selection: bool,
    #[case] expected: &[i32],
) {
    let fixture = take_fixture(true).await;
    let keys = vec![
        Some(21),
        None,
        Some(3),
        Some(u64::MAX),
        Some(8),
        Some(15),
        Some(1_000),
        Some(3),
    ];
    let input = arrow_array::record_batch!((ROW_ID, UInt64, keys)).unwrap();
    let projection = fixture
        .dataset
        .empty_projection()
        .union_columns(["i"], OnMissing::Error)
        .unwrap();
    let mut options =
        FilteredReadOptions::new(projection).with_fragments(scope_to(scope, &fixture.dataset));
    if has_selection {
        // Leaves out ID 8, and allows ID 15, whose fragment is out of scope.
        let addr = |fragment, offset| u64::from(RowAddress::new_from_parts(fragment, offset));
        let mut rows = RowAddrTreeMap::from_iter([addr(1, 5), addr(2, 1)]);
        rows.insert_range(addr(0, 2)..addr(0, 5));
        options = options.with_physical_row_addr_prefilter(Arc::new(rows));
    }
    let plan = FilteredReadExec::try_new(
        fixture.dataset.clone(),
        options,
        Some(rows_input(vec![input])),
    )
    .unwrap();
    let result = concat_batches(&plan.schema(), &run(&plan).await).unwrap();
    assert_eq!(
        result["i"].as_primitive::<Int32Type>().values().as_ref(),
        expected
    );
}
