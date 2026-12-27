// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashMap;
use std::io;
use std::sync::Mutex;

use arrow_array::cast::AsArray;
use arrow_array::types::{Int32Type, UInt64Type};
use arrow_array::{
    ArrayRef, DictionaryArray, Int32Array, Int64Array, LargeBinaryArray, ListArray, NullArray,
    StringArray, record_batch,
};
use arrow_schema::{ArrowError, Field, Fields};
use datafusion::execution::disk_manager::{DiskManagerBuilder, DiskManagerMode};
use datafusion::execution::memory_pool::{
    FairSpillPool, GreedyMemoryPool, MemoryPool, PeakRecordingPool,
};
use datafusion::execution::runtime_env::RuntimeEnvBuilder;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use futures::TryStreamExt;
use lance_arrow::ARROW_EXT_NAME_KEY;
use lance_arrow::json::ARROW_JSON_EXT_NAME;
use lance_core::ROW_LAST_UPDATED_AT_VERSION;
use lance_core::utils::tempfile::TempStrDir;
use lance_file::version::LanceFileVersion;
use lance_table::format::RowIdMeta;
use lance_table::rowids::{RowIdSequence, write_row_ids};
use rstest::rstest;

use super::*;
use crate::{BlobArrayBuilder, Dataset, blob_field, dataset::WriteParams};

fn reader(
    schema: SchemaRef,
    batches: Vec<std::result::Result<RecordBatch, ArrowError>>,
) -> Box<dyn RecordBatchReader + Send> {
    Box::new(RecordBatchIterator::new(batches, schema))
}

fn stream_from_batches(schema: SchemaRef, batches: Vec<RecordBatch>) -> SendableRecordBatchStream {
    Box::pin(RecordBatchStreamAdapter::new(
        schema,
        stream::iter(batches.into_iter().map(Ok)),
    ))
}

#[rstest]
#[case::empty(false)]
#[case::spill(true)]
#[tokio::test]
async fn test_parallel_narrow_sort_preserves_global_order(#[case] spill: bool) {
    let batch = record_batch!(("key", Int32, [Some(3), None, Some(1), Some(3)])).unwrap();
    let schema = batch.schema();
    let batches = if spill {
        (0..64)
            .map(|_| {
                RecordBatch::try_new(
                    schema.clone(),
                    vec![Arc::new(Int32Array::from_iter(
                        [Some(3), None, Some(1), Some(3)]
                            .into_iter()
                            .cycle()
                            .take(256),
                    ))],
                )
                .unwrap()
            })
            .collect::<Vec<_>>()
    } else {
        vec![]
    };
    let mut outputs = Vec::new();
    for partitions in [1, 4] {
        let input = Arc::new(OneShotExec::new(stream_from_batches(
            schema.clone(),
            batches.clone(),
        )));
        let plan = sort_by_column(input, "key", 1024, partitions).unwrap();
        assert_eq!(plan.properties().output_partitioning().partition_count(), 1);
        let context = new_session_context(&LanceExecutionOptions {
            use_spilling: true,
            mem_pool_size: Some(64 * 1024),
            batch_size: Some(16),
            ..Default::default()
        });
        let mut state = context.state();
        state
            .config_mut()
            .options_mut()
            .execution
            .sort_spill_reservation_bytes = 1024;
        state.config_mut().options_mut().execution.batch_size =
            ConfigNonZeroUsize::try_new(16).unwrap();
        let mut output = plan.execute(0, state.task_ctx()).unwrap();
        let mut keys = Vec::new();
        while let Some(batch) = output.try_next().await.unwrap() {
            keys.extend(batch["key"].as_primitive::<Int32Type>().iter());
        }
        assert_eq!(
            keys.len(),
            batches.iter().map(RecordBatch::num_rows).sum::<usize>()
        );
        assert!(keys.windows(2).all(|pair| pair[0] <= pair[1]));
        if spill {
            let mut counts = ExecutionSummaryCounts::default();
            collect_spill_metrics(plan.as_ref(), &mut counts, ExternalJoinKind::Update, "test");
            assert!(counts.all_counts.get("spill_count").copied().unwrap_or(0) > 0);
        }
        outputs.push(keys);
    }
    assert_eq!(outputs[0], outputs[1]);
}

fn options(max_hash_rows: usize, max_hash_bytes: usize) -> UpdateColumnsOptions {
    UpdateColumnsOptions {
        max_hash_rows,
        max_hash_bytes,
        ..Default::default()
    }
}

fn update_batch<const N: usize>(keys: [i32; N], values: [Option<i32>; N]) -> RecordBatch {
    RecordBatch::try_new(
        Arc::new(ArrowSchema::new(vec![
            Field::new("key", DataType::Int32, true),
            Field::new("value", DataType::Int32, true),
        ])),
        vec![
            Arc::new(Int32Array::from(keys.to_vec())),
            Arc::new(Int32Array::from(values.to_vec())),
        ],
    )
    .unwrap()
}

fn list_batch(keys: Vec<i32>, is_update: bool) -> RecordBatch {
    const VALUES_PER_ROW: usize = 128;
    let lists = ListArray::from_iter_primitive::<Int32Type, _, _>(keys.iter().map(|key| {
        let value = if is_update { *key } else { -1 };
        Some((0..VALUES_PER_ROW).map(|_| Some(value)).collect::<Vec<_>>())
    }));
    let schema = Arc::new(ArrowSchema::new(vec![
        Field::new("key", DataType::Int32, false),
        Field::new("payload", lists.data_type().clone(), true),
    ]));
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from(keys)) as ArrayRef,
            Arc::new(lists),
        ],
    )
    .unwrap()
}

#[tokio::test]
async fn test_prepare_rhs_limits_and_empty_batches() {
    let defaults = UpdateColumnsOptions::default();
    assert_eq!(defaults.max_hash_rows, 250_000);
    assert_eq!(defaults.max_hash_bytes, 1024 * 1024 * 1024);

    let batch = record_batch!(("key", Int32, [1, 2]), ("value", Int32, [10, 20])).unwrap();
    let schema = batch.schema();

    let prepared = prepare_rhs(
        reader(schema.clone(), vec![Ok(batch.clone())]),
        "key",
        &options(2, usize::MAX),
    )
    .await
    .unwrap();
    assert!(matches!(
        prepared,
        PreparedRhs::InMemory(batches, stats, None)
            if batches.len() == 1
                && stats.rows_at_selection == 2
                && stats.estimated_bytes_at_selection > 0
    ));

    let prepared = prepare_rhs(
        reader(schema.clone(), vec![Ok(batch.clone())]),
        "key",
        &options(1, usize::MAX),
    )
    .await
    .unwrap();
    assert!(matches!(
        prepared,
        PreparedRhs::External(_, stats)
            if stats.rows_at_selection == 2
                && stats.estimated_bytes_at_selection > 0
    ));

    let prepared = prepare_rhs(
        reader(schema.clone(), vec![Ok(batch)]),
        "key",
        &options(usize::MAX, 1),
    )
    .await
    .unwrap();
    assert!(matches!(
        prepared,
        PreparedRhs::External(_, stats)
            if stats.rows_at_selection == 2
                && stats.estimated_bytes_at_selection > 1
    ));

    let prepared = prepare_rhs(reader(schema.clone(), vec![]), "key", &options(1, 1))
        .await
        .unwrap();
    assert!(matches!(
        prepared,
        PreparedRhs::Empty(RhsPreparationStats {
            rows_at_selection: 0,
            estimated_bytes_at_selection: 0
        })
    ));

    let empty = RecordBatch::new_empty(schema.clone());
    let prepared = prepare_rhs(
        reader(schema, vec![Ok(empty)]),
        "key",
        &options(1, usize::MAX),
    )
    .await
    .unwrap();
    assert!(matches!(
        prepared,
        PreparedRhs::Empty(RhsPreparationStats {
            rows_at_selection: 0,
            estimated_bytes_at_selection: 0
        })
    ));
}

#[test]
fn test_record_strategy_selection() {
    let mut counts = ExecutionSummaryCounts::default();
    record_strategy_selection(
        &mut counts,
        "sort_merge",
        RhsPreparationStats {
            rows_at_selection: 1_003_520,
            estimated_bytes_at_selection: 96_337_920,
        },
    );

    assert_eq!(counts.all_counts["update_join_strategy_sort_merge"], 1);
    assert_eq!(
        counts.all_counts["update_join_rhs_rows_at_selection"],
        1_003_520
    );
    assert_eq!(
        counts.all_counts["update_join_rhs_estimated_bytes_at_selection"],
        96_337_920
    );
}

#[test]
fn test_external_input_batch_cap_tracks_pool_size() {
    const MIB: usize = 1024 * 1024;

    assert_eq!(external_input_batch_cap(150 * MIB), 150 * MIB / 8);
    assert_eq!(external_input_batch_cap(200 * MIB), 25 * MIB);
    assert_eq!(external_input_batch_cap(0), 1);
}

#[rstest]
#[case::spilled_keys(4, 512, 10, true, 1)]
#[case::in_memory(4, 512, 10, false, 4)]
#[case::budget_cap(8, 240, 10, false, 6)]
#[case::worker_cap(32, 2048, 10, false, 8)]
#[case::serial_request(1, 512, 10, false, 1)]
#[case::tiny_budget(4, 1, 10, false, 1)]
fn test_narrow_sort_partitions(
    #[case] requested: usize,
    #[case] pool_size: usize,
    #[case] reservation_bytes: usize,
    #[case] requires_serial: bool,
    #[case] expected: usize,
) {
    assert_eq!(
        narrow_sort_partitions(
            requested,
            pool_size,
            reservation_bytes,
            requires_serial,
            &DataType::UInt64
        ),
        expected
    );
}

#[rstest]
#[case::string(DataType::Utf8)]
#[case::binary(DataType::LargeBinary)]
#[case::wide_fixed_binary(DataType::FixedSizeBinary(1024 * 1024))]
fn test_narrow_sort_variable_width_keys_stay_serial(#[case] key_type: DataType) {
    assert_eq!(
        narrow_sort_partitions(6, 256 * MIB, 10 * MIB, false, &key_type),
        1
    );
}

#[test]
fn test_external_execution_defaults_and_explicit_pool() {
    const MIB: u64 = 1024 * 1024;

    let defaults = UpdateColumnsOptions::from_public_with_cgroup_limit(
        UpdateJoinOptions::default().with_strategy(UpdateJoinStrategy::SortMerge),
        None,
    );
    assert_eq!(defaults.execution_batch_size, 256);
    assert_eq!(defaults.execution_options.batch_size, Some(256));
    let expected = std::env::var("LANCE_MEM_POOL_SIZE")
        .ok()
        .and_then(|value| value.parse::<u64>().ok())
        .unwrap_or(256 * MIB);
    assert_eq!(defaults.execution_options.mem_pool_size, Some(expected));
    assert_eq!(
        defaults.execution_options.target_partition,
        Some(get_num_compute_intensive_cpus())
    );

    let configured = UpdateColumnsOptions::from_public(
        UpdateJoinOptions::default()
            .with_strategy(UpdateJoinStrategy::SortMerge)
            .with_external_memory_pool_bytes(384 * MIB),
    );
    assert_eq!(configured.execution_options.mem_pool_size, Some(384 * MIB));

    let runtime = RuntimeEnvBuilder::new()
        .with_memory_pool(Arc::new(GreedyMemoryPool::new(64 * MIB as usize)))
        .build_arc()
        .unwrap();
    let shared = UpdateColumnsOptions::from_public_with_cgroup_limit(
        UpdateJoinOptions::default().with_runtime_env(runtime),
        None,
    );
    assert_eq!(shared.execution_options.mem_pool_size, Some(64 * MIB));
}

#[rstest]
#[case::small("8388608")]
#[case::large("1073741824")]
#[case::invalid("invalid")]
fn test_external_pool_environment_override(#[case] value: &str) {
    // A subprocess avoids changing the environment of concurrently running tests.
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "dataset::update_join::tests::test_external_execution_defaults_and_explicit_pool",
        ])
        .env("LANCE_MEM_POOL_SIZE", value)
        .output()
        .unwrap();
    assert!(
        output.status.success() && String::from_utf8_lossy(&output.stdout).contains("1 passed"),
        "LANCE_MEM_POOL_SIZE={value}: {}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

#[tokio::test]
async fn test_explicit_strategy_overrides_auto_thresholds() {
    let batch = record_batch!(("key", Int32, [1, 2]), ("value", Int32, [10, 20])).unwrap();
    let schema = batch.schema();

    let mut force_hash = options(0, 0);
    force_hash.strategy = UpdateJoinStrategy::Hash;
    let prepared = prepare_rhs(
        reader(schema.clone(), vec![Ok(batch.clone())]),
        "key",
        &force_hash,
    )
    .await
    .unwrap();
    assert!(matches!(prepared, PreparedRhs::InMemory(_, _, None)));

    let mut force_sort_merge = options(usize::MAX, usize::MAX);
    force_sort_merge.strategy = UpdateJoinStrategy::SortMerge;
    let prepared = prepare_rhs(reader(schema, vec![Ok(batch)]), "key", &force_sort_merge)
        .await
        .unwrap();
    assert!(matches!(prepared, PreparedRhs::External(_, _)));
}

#[rstest]
#[case::no_batches(Vec::new(), false)]
#[case::zero_row_batches(vec![RecordBatch::new_empty(update_batch([], []).schema())], false)]
#[case::all_null_rows_with_skip_null(vec![update_batch([1, 2], [None, None])], true)]
#[tokio::test]
async fn test_empty_rhs_is_noop(#[case] update_batches: Vec<RecordBatch>, #[case] skip_null: bool) {
    let test_dir = TempStrDir::default();
    let input = record_batch!(("key", Int32, [1, 2]), ("value", Int32, [10, 20])).unwrap();
    let dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(input.clone())], input.schema()),
        test_dir.as_ref(),
        None,
    )
    .await
    .unwrap();
    let update_schema = input.schema();
    let mut fragment = dataset.get_fragment(0).unwrap();
    let original_fragment = fragment.metadata().clone();

    let result = update_columns_with_options(
        &mut fragment,
        reader(update_schema, update_batches.into_iter().map(Ok).collect()),
        "key",
        "key",
        UpdateColumnsOptions {
            skip_null,
            ..Default::default()
        },
    )
    .await
    .unwrap();

    assert_eq!(result.fragment, original_fragment);
    assert!(result.fields_modified.is_empty());
    assert!(result.matched_offsets.is_empty());
}

#[tokio::test]
async fn test_external_rhs_replays_prefetch_before_remainder_error() {
    let batch = record_batch!(("key", Int32, [1]), ("value", Int32, [10])).unwrap();
    let schema = batch.schema();
    let error = ArrowError::ExternalError(Box::new(io::Error::other("remaining input failed")));
    let prepared = prepare_rhs(
        reader(schema, vec![Ok(batch.clone()), Err(error)]),
        "key",
        &options(0, usize::MAX),
    )
    .await
    .unwrap();
    let PreparedRhs::External(mut replayed, _) = prepared else {
        panic!("row limit should select external preparation");
    };
    assert_eq!(replayed.next().await.unwrap().unwrap(), batch);
    let error = replayed.next().await.unwrap().unwrap_err();
    assert!(error.to_string().contains("remaining input failed"));
}

#[tokio::test]
async fn test_deduplicate_across_batches_with_null_payloads() {
    let first = record_batch!(
        ("key", Int32, [None, None, Some(1), Some(1)]),
        ("value", Int32, [Some(10), None, None, Some(11)])
    )
    .unwrap();
    let second = record_batch!(
        ("key", Int32, [Some(1), Some(2), Some(2)]),
        ("value", Int32, [Some(12), Some(20), Some(21)])
    )
    .unwrap();
    let schema = first.schema();
    let deduplicated = deduplicate_sorted_stream(
        stream_from_batches(schema.clone(), vec![first, second]),
        "key",
    )
    .unwrap()
    .try_collect::<Vec<_>>()
    .await
    .unwrap();
    let result = arrow::compute::concat_batches(&schema, &deduplicated).unwrap();
    assert_eq!(
        result.column_by_name("key").unwrap().as_ref(),
        &Int32Array::from(vec![None, Some(1), Some(2)])
    );
    assert_eq!(
        result.column_by_name("value").unwrap().as_ref(),
        &Int32Array::from(vec![Some(10), None, Some(20)])
    );
}

#[tokio::test]
async fn test_patch_cursor_merges_across_batch_boundaries() {
    let address = |offset| u64::from(RowAddress::new_from_parts(7, offset));
    let first_patch = record_batch!(
        (ROW_ADDR, UInt64, [address(1), address(3)]),
        ("value", Int32, [101, 103])
    )
    .unwrap();
    let second_patch =
        record_batch!((ROW_ADDR, UInt64, [address(4)]), ("value", Int32, [104])).unwrap();
    let patch_schema = first_patch.schema();
    let mut cursor = SortedPatchCursor::try_new(
        stream_from_batches(patch_schema, vec![first_patch, second_patch]),
        7,
        false,
    )
    .await
    .unwrap();
    let first_original = record_batch!(
        ("value", Int32, [10, 11, 12]),
        (ROW_ADDR, UInt64, [address(0), address(1), address(2)])
    )
    .unwrap();
    let second_original = record_batch!(
        ("value", Int32, [13, 14, 15]),
        (ROW_ADDR, UInt64, [address(3), address(4), address(5)])
    )
    .unwrap();
    let mut matched = RoaringBitmap::new();
    let (first, first_matched, _) = cursor
        .merge_batch(&first_original, &mut matched, usize::MAX, 0)
        .await
        .unwrap();
    let (second, second_matched, _) = cursor
        .merge_batch(&second_original, &mut matched, usize::MAX, 0)
        .await
        .unwrap();
    cursor.ensure_exhausted().unwrap();
    assert_eq!(first_matched, vec![false, true, false]);
    assert_eq!(second_matched, vec![true, true, false]);
    assert_eq!(
        first.column_by_name("value").unwrap().as_ref(),
        &Int32Array::from(vec![10, 101, 12])
    );
    assert_eq!(
        second.column_by_name("value").unwrap().as_ref(),
        &Int32Array::from(vec![103, 104, 15])
    );
    assert_eq!(matched.iter().collect::<Vec<_>>(), vec![1, 3, 4]);
}

#[tokio::test]
async fn test_patch_cursor_rejects_invalid_addresses() {
    let address = |fragment_id, offset| u64::from(RowAddress::new_from_parts(fragment_id, offset));
    let duplicate = record_batch!(
        (ROW_ADDR, UInt64, [address(7, 1), address(7, 1)]),
        ("value", Int32, [10, 11])
    )
    .unwrap();
    let Err(error) = SortedPatchCursor::try_new(
        stream_from_batches(duplicate.schema(), vec![duplicate]),
        7,
        false,
    )
    .await
    else {
        panic!("duplicate patch addresses should fail");
    };
    assert!(error.to_string().contains("duplicate address"));

    let wrong_fragment =
        record_batch!((ROW_ADDR, UInt64, [address(8, 1)]), ("value", Int32, [10])).unwrap();
    let Err(error) = SortedPatchCursor::try_new(
        stream_from_batches(wrong_fragment.schema(), vec![wrong_fragment]),
        7,
        false,
    )
    .await
    else {
        panic!("wrong-fragment patch addresses should fail");
    };
    assert!(error.to_string().contains("expected fragment 7"));

    let nullable_schema = Arc::new(ArrowSchema::new(vec![
        Field::new(ROW_ADDR, DataType::UInt64, true),
        Field::new("value", DataType::Int32, true),
    ]));
    let null_address = RecordBatch::try_new(
        nullable_schema.clone(),
        vec![
            Arc::new(UInt64Array::from(vec![None])),
            Arc::new(Int32Array::from(vec![10])),
        ],
    )
    .unwrap();
    let Err(error) = SortedPatchCursor::try_new(
        stream_from_batches(nullable_schema, vec![null_address]),
        7,
        false,
    )
    .await
    else {
        panic!("null patch addresses should fail");
    };
    assert!(error.to_string().contains("address is null"));

    let out_of_order = record_batch!(
        (ROW_ADDR, UInt64, [address(7, 2), address(7, 1)]),
        ("value", Int32, [20, 10])
    )
    .unwrap();
    let Err(error) = SortedPatchCursor::try_new(
        stream_from_batches(out_of_order.schema(), vec![out_of_order]),
        7,
        false,
    )
    .await
    else {
        panic!("out-of-order patch addresses should fail");
    };
    assert!(error.to_string().contains("out of order"));
}

#[tokio::test]
async fn test_patch_cursor_rejects_preceding_and_leftover_patches() {
    let address = |offset| u64::from(RowAddress::new_from_parts(7, offset));
    let patch = record_batch!(
        (ROW_ADDR, UInt64, [address(0), address(2)]),
        ("value", Int32, [100, 102])
    )
    .unwrap();
    let mut cursor =
        SortedPatchCursor::try_new(stream_from_batches(patch.schema(), vec![patch]), 7, false)
            .await
            .unwrap();
    let original = record_batch!(("value", Int32, [11]), (ROW_ADDR, UInt64, [address(1)])).unwrap();
    let error = cursor
        .merge_batch(&original, &mut RoaringBitmap::new(), usize::MAX, 0)
        .await
        .unwrap_err();
    assert!(error.to_string().contains("precedes the current live"));

    let patch = record_batch!((ROW_ADDR, UInt64, [address(2)]), ("value", Int32, [102])).unwrap();
    let cursor =
        SortedPatchCursor::try_new(stream_from_batches(patch.schema(), vec![patch]), 7, false)
            .await
            .unwrap();
    let error = cursor.ensure_exhausted().unwrap_err();
    assert!(
        error
            .to_string()
            .contains("after the updater was exhausted")
    );
}

#[rstest]
#[case::legacy(LanceFileVersion::Legacy)]
#[case::current(LanceFileVersion::Stable)]
#[tokio::test]
async fn test_hash_and_external_updates_match_for_unsorted_keys(
    #[case] file_version: LanceFileVersion,
) {
    let test_dir = TempStrDir::default();
    let input = record_batch!(
        ("key", Int32, [4, 1, 3, 1, 2]),
        ("value", Int32, [40, 10, 30, 11, 20])
    )
    .unwrap();
    let dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(input.clone())], input.schema()),
        test_dir.as_ref(),
        Some(WriteParams {
            data_storage_version: Some(file_version),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let first_update =
        record_batch!(("rhs_key", Int32, [3, 1]), ("value", Int32, [300, 100])).unwrap();
    let second_update =
        record_batch!(("rhs_key", Int32, [4, 2]), ("value", Int32, [400, 200])).unwrap();
    let update_schema = first_update.schema();

    let run = |mut fragment: FileFragment, options| {
        let update_schema = update_schema.clone();
        let first_update = first_update.clone();
        let second_update = second_update.clone();
        async move {
            update_columns_with_options(
                &mut fragment,
                reader(update_schema, vec![Ok(first_update), Ok(second_update)]),
                "key",
                "rhs_key",
                options,
            )
            .await
            .unwrap()
        }
    };
    let hash_result = run(
        dataset.get_fragment(0).unwrap(),
        options(usize::MAX, usize::MAX),
    )
    .await;
    let external_result = run(dataset.get_fragment(0).unwrap(), options(0, usize::MAX)).await;
    assert_eq!(
        hash_result.matched_offsets.iter().collect::<Vec<_>>(),
        vec![0, 1, 2, 3, 4]
    );
    assert_eq!(hash_result.matched_offsets, external_result.matched_offsets);

    let hash_fragment = FileFragment::new(Arc::new(dataset.clone()), hash_result.fragment);
    let external_fragment = FileFragment::new(Arc::new(dataset.clone()), external_result.fragment);
    let hash_batch = hash_fragment.scan().try_into_batch().await.unwrap();
    let external_batch = external_fragment.scan().try_into_batch().await.unwrap();
    assert_eq!(hash_batch, external_batch);
    assert_eq!(
        external_batch.column_by_name("value").unwrap().as_ref(),
        &Int32Array::from(vec![400, 100, 300, 100, 200])
    );
}

#[rstest]
#[case::hash(false)]
#[case::external(true)]
#[tokio::test]
async fn test_update_preserves_blob_v2_fallback_values(#[case] is_external: bool) {
    let test_dir = TempStrDir::default();
    let mut original_blobs = BlobArrayBuilder::new(3);
    original_blobs.push_bytes(b"one").unwrap();
    original_blobs.push_bytes(b"two").unwrap();
    original_blobs.push_null().unwrap();
    let schema = Arc::new(ArrowSchema::new(vec![
        Field::new("key", DataType::Int32, false),
        blob_field("payload", true),
    ]));
    let input = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![1, 2, 3])),
            original_blobs.finish().unwrap(),
        ],
    )
    .unwrap();
    let dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(input)], schema),
        test_dir.as_ref(),
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let mut updated_blob = BlobArrayBuilder::new(1);
    updated_blob.push_bytes(b"NEW").unwrap();
    let update_schema = Arc::new(ArrowSchema::new(vec![
        Field::new("key", DataType::Int32, false),
        blob_field("payload", true),
    ]));
    let update = RecordBatch::try_new(
        update_schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![2])),
            updated_blob.finish().unwrap(),
        ],
    )
    .unwrap();
    let mut fragment = dataset.get_fragment(0).unwrap();
    let result = update_columns_with_options(
        &mut fragment,
        reader(update_schema, vec![Ok(update)]),
        "key",
        "key",
        if is_external {
            options(0, usize::MAX)
        } else {
            options(usize::MAX, usize::MAX)
        },
    )
    .await
    .unwrap();
    assert_eq!(result.matched_offsets.iter().collect::<Vec<_>>(), vec![1]);
    let fragment_id = result.fragment.id;
    let updated_dataset = Dataset::commit(
        test_dir.as_ref(),
        crate::dataset::transaction::Operation::Update {
            removed_fragment_ids: vec![],
            updated_fragments: vec![result.fragment],
            new_fragments: vec![],
            fields_modified: result.fields_modified,
            compacted_sstables: vec![],
            fields_for_preserving_frag_bitmap: vec![],
            update_mode: Some(crate::dataset::transaction::UpdateMode::RewriteColumns),
            inserted_rows_filter: None,
            mem_wal_dir_id: None,
            updated_fragment_offsets: Some(crate::dataset::transaction::UpdatedFragmentOffsets(
                HashMap::from([(fragment_id, result.matched_offsets)]),
            )),
        },
        Some(dataset.version().version),
        None,
        None,
        Default::default(),
        true,
    )
    .await
    .unwrap();
    let mut scanner = updated_dataset.scan();
    scanner.blob_handling(BlobHandling::AllBinary);
    let batch = scanner.try_into_batch().await.unwrap();
    let payload = batch
        .column_by_name("payload")
        .unwrap()
        .as_any()
        .downcast_ref::<LargeBinaryArray>()
        .unwrap();
    assert_eq!(payload.value(0), b"one");
    assert_eq!(payload.value(1), b"NEW");
    assert!(payload.is_null(2));
}

#[rstest]
#[case::hash(false)]
#[case::external(true)]
#[tokio::test]
async fn test_duplicate_rhs_keys_are_applied_consistently(#[case] is_external: bool) {
    let test_dir = TempStrDir::default();
    let input = record_batch!(
        ("key", Int32, [2, 1, 2, 1]),
        ("value", Int32, [-1, -1, -1, -1])
    )
    .unwrap();
    let dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(input.clone())], input.schema()),
        test_dir.as_ref(),
        None,
    )
    .await
    .unwrap();
    let first_update =
        record_batch!(("rhs_key", Int32, [1, 2]), ("value", Int32, [100, 200])).unwrap();
    let second_update =
        record_batch!(("rhs_key", Int32, [2, 1]), ("value", Int32, [201, 101])).unwrap();
    let mut fragment = dataset.get_fragment(0).unwrap();
    let result = update_columns_with_options(
        &mut fragment,
        reader(
            first_update.schema(),
            vec![Ok(first_update), Ok(second_update)],
        ),
        "key",
        "rhs_key",
        if is_external {
            options(0, usize::MAX)
        } else {
            options(usize::MAX, usize::MAX)
        },
    )
    .await
    .unwrap();
    assert_eq!(
        result.matched_offsets.iter().collect::<Vec<_>>(),
        vec![0, 1, 2, 3]
    );

    let updated_fragment = FileFragment::new(Arc::new(dataset), result.fragment);
    let batch = updated_fragment.scan().try_into_batch().await.unwrap();
    let values = batch
        .column_by_name("value")
        .unwrap()
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap();
    assert_eq!(values.value(0), values.value(2));
    assert_eq!(values.value(1), values.value(3));
    assert!([200, 201].contains(&values.value(0)));
    assert!([100, 101].contains(&values.value(1)));
}

#[rstest]
#[case::hash(false)]
#[case::external(true)]
#[tokio::test]
async fn test_join_key_can_also_be_an_updated_column(#[case] is_external: bool) {
    let test_dir = TempStrDir::default();
    let input = record_batch!(("key", Int32, [1, 2]), ("value", Int32, [10, 20])).unwrap();
    let dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(input.clone())], input.schema()),
        test_dir.as_ref(),
        None,
    )
    .await
    .unwrap();
    let update = record_batch!(
        ("rhs_key", Int32, [2, 1]),
        ("key", Int32, [22, 11]),
        ("value", Int32, [200, 100])
    )
    .unwrap();
    let mut fragment = dataset.get_fragment(0).unwrap();
    let result = update_columns_with_options(
        &mut fragment,
        reader(update.schema(), vec![Ok(update)]),
        "key",
        "rhs_key",
        if is_external {
            options(0, usize::MAX)
        } else {
            options(usize::MAX, usize::MAX)
        },
    )
    .await
    .unwrap();
    let updated_fragment = FileFragment::new(Arc::new(dataset), result.fragment);
    let batch = updated_fragment.scan().try_into_batch().await.unwrap();
    assert_eq!(
        batch.column_by_name("key").unwrap().as_ref(),
        &Int32Array::from(vec![11, 22])
    );
    assert_eq!(
        batch.column_by_name("value").unwrap().as_ref(),
        &Int32Array::from(vec![100, 200])
    );
}

fn point_fields() -> Fields {
    Fields::from(vec![
        Field::new("x", DataType::Int32, true),
        Field::new("y", DataType::Int32, true),
    ])
}

fn points(xs: Vec<Option<i32>>, ys: Vec<Option<i32>>, validity: Vec<bool>) -> ArrayRef {
    Arc::new(StructArray::new(
        point_fields(),
        vec![
            Arc::new(Int32Array::from(xs)),
            Arc::new(Int32Array::from(ys)),
        ],
        Some(validity.into()),
    ))
}

async fn row_last_updated_versions(dataset: &Dataset) -> Vec<u64> {
    let mut scanner = dataset.scan();
    scanner.project(&[ROW_LAST_UPDATED_AT_VERSION]).unwrap();
    let batch = scanner.try_into_batch().await.unwrap();
    batch[ROW_LAST_UPDATED_AT_VERSION]
        .as_primitive::<UInt64Type>()
        .values()
        .to_vec()
}

#[rstest]
#[tokio::test]
async fn test_update_skip_null(
    #[values(false, true)] is_external: bool,
    #[values(false, true)] skip_null: bool,
) {
    let test_dir = TempStrDir::default();
    let schema = Arc::new(ArrowSchema::new(vec![
        Field::new("key", DataType::Int32, false),
        Field::new("name", DataType::Utf8, true),
        Field::new("point", DataType::Struct(point_fields()), true),
    ]));
    // Fragment 0 holds keys 0..4 and fragment 1 keys 4..8; only fragment 0 is updated.
    let input = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from_iter_values(0..8)),
            Arc::new(StringArray::from_iter_values(
                (0..8).map(|i| format!("old{i}")),
            )),
            points(
                (0..8).map(Some).collect(),
                (0..8).map(Some).collect(),
                vec![true; 8],
            ),
        ],
    )
    .unwrap();
    let dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(input)], schema.clone()),
        test_dir.as_ref(),
        Some(WriteParams {
            max_rows_per_file: 4,
            enable_stable_row_ids: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let original_versions = row_last_updated_versions(&dataset).await;

    // Key 0: null name, non-null point with a null child. Key 1: new name, top-level null
    // point. Key 2 (second batch): every updated column is null. Key 3 is not in the stream.
    let first_update = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![1, 0])),
            Arc::new(StringArray::from(vec![Some("new1"), None])),
            points(vec![None, Some(10)], vec![None, None], vec![false, true]),
        ],
    )
    .unwrap();
    let second_update = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![2])),
            Arc::new(StringArray::from(vec![None::<&str>])),
            points(vec![None], vec![None], vec![false]),
        ],
    )
    .unwrap();
    let mut fragment = dataset.get_fragment(0).unwrap();
    let result = update_columns_with_options(
        &mut fragment,
        reader(schema, vec![Ok(first_update), Ok(second_update)]),
        "key",
        "key",
        UpdateColumnsOptions {
            skip_null,
            ..if is_external {
                options(0, usize::MAX)
            } else {
                options(usize::MAX, usize::MAX)
            }
        },
    )
    .await
    .unwrap();
    let expected_matched: &[u32] = if skip_null { &[0, 1] } else { &[0, 1, 2] };
    assert_eq!(
        result.matched_offsets.iter().collect::<Vec<_>>(),
        expected_matched
    );

    let fragment_id = result.fragment.id;
    let dataset = Dataset::commit(
        test_dir.as_ref(),
        crate::dataset::transaction::Operation::Update {
            removed_fragment_ids: vec![],
            updated_fragments: vec![result.fragment],
            new_fragments: vec![],
            fields_modified: result.fields_modified,
            compacted_sstables: vec![],
            fields_for_preserving_frag_bitmap: vec![],
            update_mode: Some(crate::dataset::transaction::UpdateMode::RewriteColumns),
            inserted_rows_filter: None,
            mem_wal_dir_id: None,
            updated_fragment_offsets: Some(crate::dataset::transaction::UpdatedFragmentOffsets(
                HashMap::from([(fragment_id, result.matched_offsets)]),
            )),
        },
        Some(dataset.version().version),
        None,
        None,
        Default::default(),
        true,
    )
    .await
    .unwrap();

    let mut expected_versions = original_versions;
    for &offset in expected_matched {
        expected_versions[offset as usize] = dataset.version().version;
    }
    assert_eq!(row_last_updated_versions(&dataset).await, expected_versions);

    let batch = dataset.scan().try_into_batch().await.unwrap();
    let (name_0, name_2) = if skip_null {
        (Some("old0"), Some("old2"))
    } else {
        (None, None)
    };
    assert_eq!(
        batch["name"].as_ref(),
        &StringArray::from(vec![
            name_0,
            Some("new1"),
            name_2,
            Some("old3"),
            Some("old4"),
            Some("old5"),
            Some("old6"),
            Some("old7"),
        ])
    );
    // A non-null struct replaces the old one as a whole, null children included.
    let tail = (3..8).map(Some);
    let expected_point = if skip_null {
        points(
            [Some(10), Some(1), Some(2)]
                .into_iter()
                .chain(tail.clone())
                .collect(),
            [None, Some(1), Some(2)].into_iter().chain(tail).collect(),
            vec![true; 8],
        )
    } else {
        let mut validity = vec![true; 8];
        validity[1] = false;
        validity[2] = false;
        points(
            [Some(10), None, None]
                .into_iter()
                .chain(tail.clone())
                .collect(),
            [None, None, None].into_iter().chain(tail).collect(),
            validity,
        )
    };
    assert_eq!(batch["point"].as_ref(), expected_point.as_ref());
}

#[rstest]
#[tokio::test]
async fn test_skip_null_validates_only_updated_blob_references(
    #[values(false, true)] is_external: bool,
) {
    let test_dir = TempStrDir::default();
    let external_dir = TempStrDir::default();
    let outside_uri = |name: &str| {
        let path = std::path::Path::new(external_dir.as_ref()).join(name);
        std::fs::write(&path, name.as_bytes()).unwrap();
        format!("file://{}", path.display())
    };
    let schema = Arc::new(ArrowSchema::new(vec![
        Field::new("key", DataType::Int32, false),
        Field::new("value", DataType::Int32, true),
        blob_field("payload", true),
    ]));
    // Row 0 references a file outside the registered bases, admitted when it was written.
    let mut original_blobs = BlobArrayBuilder::new(2);
    original_blobs.push_uri(outside_uri("admitted")).unwrap();
    original_blobs.push_bytes(b"inline").unwrap();
    let input = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![0, 1])),
            Arc::new(Int32Array::from(vec![0, 1])),
            original_blobs.finish().unwrap(),
        ],
    )
    .unwrap();
    let dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(input)], schema.clone()),
        test_dir.as_ref(),
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            allow_external_blob_outside_bases: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let dataset = crate::dataset::blob::test_util::with_legacy_blob_reads(&dataset).await;
    let update_options = || UpdateColumnsOptions {
        skip_null: true,
        ..if is_external {
            options(0, usize::MAX)
        } else {
            options(usize::MAX, usize::MAX)
        }
    };

    // A scalar change with a null blob keeps the admitted reference without validating it.
    let mut retained_blobs = BlobArrayBuilder::new(1);
    retained_blobs.push_null().unwrap();
    let retain = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![0])),
            Arc::new(Int32Array::from(vec![10])),
            retained_blobs.finish().unwrap(),
        ],
    )
    .unwrap();
    let mut fragment = dataset.get_fragment(0).unwrap();
    let result = update_columns_with_options(
        &mut fragment,
        reader(schema.clone(), vec![Ok(retain)]),
        "key",
        "key",
        update_options(),
    )
    .await
    .unwrap();
    assert_eq!(result.matched_offsets.iter().collect::<Vec<_>>(), vec![0]);
    let dataset = Dataset::commit(
        test_dir.as_ref(),
        crate::dataset::transaction::Operation::Update {
            removed_fragment_ids: vec![],
            updated_fragments: vec![result.fragment],
            new_fragments: vec![],
            fields_modified: result.fields_modified,
            compacted_sstables: vec![],
            fields_for_preserving_frag_bitmap: vec![],
            update_mode: Some(crate::dataset::transaction::UpdateMode::RewriteColumns),
            inserted_rows_filter: None,
            mem_wal_dir_id: None,
            updated_fragment_offsets: None,
        },
        Some(dataset.version().version),
        None,
        None,
        Default::default(),
        true,
    )
    .await
    .unwrap();
    let legacy_reader = crate::dataset::blob::test_util::with_legacy_blob_reads(&dataset).await;
    let mut scanner = legacy_reader.scan();
    scanner.blob_handling(BlobHandling::AllBinary);
    let batch = scanner.try_into_batch().await.unwrap();
    assert_eq!(
        batch.column_by_name("value").unwrap().as_ref(),
        &Int32Array::from(vec![10, 1])
    );
    let payload = batch.column_by_name("payload").unwrap().as_binary::<i64>();
    assert_eq!(payload.value(0), b"admitted");
    assert_eq!(payload.value(1), b"inline");

    // A newly supplied reference outside the registered bases is still rejected.
    let mut replacement_blobs = BlobArrayBuilder::new(1);
    replacement_blobs
        .push_uri(outside_uri("replacement"))
        .unwrap();
    let replace = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![0])),
            Arc::new(Int32Array::from(vec![20])),
            replacement_blobs.finish().unwrap(),
        ],
    )
    .unwrap();
    let mut fragment = dataset.get_fragment(0).unwrap();
    let err = update_columns_with_options(
        &mut fragment,
        reader(schema, vec![Ok(replace)]),
        "key",
        "key",
        update_options(),
    )
    .await
    .unwrap_err();
    assert!(
        err.to_string()
            .contains("is outside registered external bases"),
        "{err}"
    );
}

#[rstest]
#[tokio::test]
async fn test_skip_null_validates_blob_references_per_column(
    #[values(false, true)] is_external: bool,
) {
    let test_dir = TempStrDir::default();
    let external_dir = TempStrDir::default();
    let outside_uri = |name: &str| {
        let path = std::path::Path::new(external_dir.as_ref()).join(name);
        std::fs::write(&path, name.as_bytes()).unwrap();
        format!("file://{}", path.display())
    };
    let schema = Arc::new(ArrowSchema::new(vec![
        Field::new("key", DataType::Int32, false),
        blob_field("a", true),
        blob_field("b", true),
    ]));
    let blobs = |values: [Blob; 2]| {
        let mut builder = BlobArrayBuilder::new(2);
        for value in values {
            match value {
                Blob::Null => builder.push_null().unwrap(),
                Blob::Bytes(bytes) => builder.push_bytes(bytes).unwrap(),
                Blob::Uri(uri) => builder.push_uri(uri).unwrap(),
            }
        }
        builder.finish().unwrap()
    };
    // Every stored reference lies outside the registered bases, admitted when it was written.
    let input = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![0, 1])),
            blobs([Blob::Uri(outside_uri("a0")), Blob::Uri(outside_uri("a1"))]),
            blobs([Blob::Uri(outside_uri("b0")), Blob::Uri(outside_uri("b1"))]),
        ],
    )
    .unwrap();
    let dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(input)], schema.clone()),
        test_dir.as_ref(),
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            allow_external_blob_outside_bases: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let dataset = crate::dataset::blob::test_util::with_legacy_blob_reads(&dataset).await;
    let update = |a: [Blob; 2], b: [Blob; 2]| {
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from(vec![0, 1])), blobs(a), blobs(b)],
        )
        .unwrap();
        let mut fragment = dataset.get_fragment(0).unwrap();
        let schema = schema.clone();
        async move {
            update_columns_with_options(
                &mut fragment,
                reader(schema, vec![Ok(batch)]),
                "key",
                "key",
                UpdateColumnsOptions {
                    skip_null: true,
                    ..if is_external {
                        options(0, usize::MAX)
                    } else {
                        options(usize::MAX, usize::MAX)
                    }
                },
            )
            .await
        }
    };

    // Nulls alternate between the columns, so each column keeps a different stored reference.
    let result = update(
        [Blob::Null, Blob::Bytes(b"a1-new")],
        [Blob::Bytes(b"b0-new"), Blob::Null],
    )
    .await
    .unwrap();
    assert_eq!(
        result.matched_offsets.iter().collect::<Vec<_>>(),
        vec![0, 1]
    );
    let updated = Dataset::commit(
        test_dir.as_ref(),
        crate::dataset::transaction::Operation::Update {
            removed_fragment_ids: vec![],
            updated_fragments: vec![result.fragment],
            new_fragments: vec![],
            fields_modified: result.fields_modified,
            compacted_sstables: vec![],
            fields_for_preserving_frag_bitmap: vec![],
            update_mode: Some(crate::dataset::transaction::UpdateMode::RewriteColumns),
            inserted_rows_filter: None,
            mem_wal_dir_id: None,
            updated_fragment_offsets: None,
        },
        Some(dataset.version().version),
        None,
        None,
        Default::default(),
        true,
    )
    .await
    .unwrap();
    let legacy_reader = crate::dataset::blob::test_util::with_legacy_blob_reads(&updated).await;
    let mut scanner = legacy_reader.scan();
    scanner.blob_handling(BlobHandling::AllBinary);
    let batch = scanner.try_into_batch().await.unwrap();
    let a = batch.column_by_name("a").unwrap().as_binary::<i64>();
    let b = batch.column_by_name("b").unwrap().as_binary::<i64>();
    assert_eq!((a.value(0), a.value(1)), (&b"a0"[..], &b"a1-new"[..]));
    assert_eq!((b.value(0), b.value(1)), (&b"b0-new"[..], &b"b1"[..]));

    // In the same column, a retained reference passes while a new one outside the registered
    // bases is still rejected.
    let err = update(
        [Blob::Null, Blob::Uri(outside_uri("a1-replacement"))],
        [Blob::Bytes(b"b0-new"), Blob::Null],
    )
    .await
    .unwrap_err();
    assert!(
        err.to_string()
            .contains("is outside registered external bases"),
        "{err}"
    );
}

enum Blob {
    Null,
    Bytes(&'static [u8]),
    Uri(String),
}

#[tokio::test]
async fn test_external_update_offsets_are_fragment_local() {
    let test_dir = TempStrDir::default();
    let input = record_batch!(
        ("key", Int32, [0, 1, 2, 3, 4, 5]),
        ("value", Int32, [10, 11, 12, 13, 14, 15])
    )
    .unwrap();
    let dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(input.clone())], input.schema()),
        test_dir.as_ref(),
        Some(WriteParams {
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.get_fragments().len(), 3);

    let update = record_batch!(
        ("key", Int32, [5, 3, 2, 0]),
        ("value", Int32, [500, 300, 200, 100])
    )
    .unwrap();
    let mut fragment = dataset.get_fragment(1).unwrap();
    let original_fragment_id = fragment.metadata().id;
    let result = update_columns_with_options(
        &mut fragment,
        reader(update.schema(), vec![Ok(update)]),
        "key",
        "key",
        options(0, usize::MAX),
    )
    .await
    .unwrap();
    assert_eq!(result.fragment.id, original_fragment_id);
    assert_eq!(
        result.matched_offsets.iter().collect::<Vec<_>>(),
        vec![0, 1]
    );
    let updated_fragment = FileFragment::new(Arc::new(dataset), result.fragment);
    let batch = updated_fragment.scan().try_into_batch().await.unwrap();
    assert_eq!(
        batch.column_by_name("value").unwrap().as_ref(),
        &Int32Array::from(vec![200, 300])
    );
}

#[tokio::test]
async fn test_external_update_nulls_deletions_and_row_address() {
    let test_dir = TempStrDir::default();
    let input = record_batch!(
        ("key", Int32, [Some(4), None, Some(3), Some(1), Some(2)]),
        (
            "value",
            Int32,
            [Some(40), Some(10), Some(30), Some(11), Some(20)]
        )
    )
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(input.clone())], input.schema()),
        test_dir.as_ref(),
        None,
    )
    .await
    .unwrap();
    dataset.delete("key = 3").await.unwrap();

    let update = record_batch!(
        ("rhs_key", Int32, [None, Some(2), Some(3), Some(9)]),
        ("value", Int32, [Some(100), None, Some(300), Some(900)])
    )
    .unwrap();
    let mut fragment = dataset.get_fragment(0).unwrap();
    let result = update_columns_with_options(
        &mut fragment,
        reader(update.schema(), vec![Ok(update)]),
        "key",
        "rhs_key",
        options(0, usize::MAX),
    )
    .await
    .unwrap();
    assert_eq!(
        result.matched_offsets.iter().collect::<Vec<_>>(),
        vec![1, 4]
    );
    let updated_fragment = FileFragment::new(Arc::new(dataset.clone()), result.fragment);
    let batch = updated_fragment.scan().try_into_batch().await.unwrap();
    assert_eq!(
        batch.column_by_name("value").unwrap().as_ref(),
        &Int32Array::from(vec![Some(40), Some(100), Some(11), None])
    );

    let row_address_update = record_batch!(
        (
            ROW_ADDR,
            UInt64,
            [
                u64::from(RowAddress::new_from_parts(0, 3)),
                u64::from(RowAddress::new_from_parts(0, 0))
            ]
        ),
        ("value", Int32, [Some(333), Some(444)])
    )
    .unwrap();
    let mut fragment = dataset.get_fragment(0).unwrap();
    let result = update_columns_with_options(
        &mut fragment,
        reader(row_address_update.schema(), vec![Ok(row_address_update)]),
        ROW_ADDR,
        ROW_ADDR,
        options(0, usize::MAX),
    )
    .await
    .unwrap();
    assert_eq!(
        result.matched_offsets.iter().collect::<Vec<_>>(),
        vec![0, 3]
    );
}

#[tokio::test]
async fn test_external_update_requires_spilling_and_valid_key_types() {
    let input = record_batch!(("key", Int32, [1]), ("value", Int32, [10])).unwrap();
    let dataset = runtime_test_dataset(input).await;
    let update = record_batch!(("key", Int32, [1]), ("value", Int32, [20])).unwrap();
    let runtime = RuntimeEnvBuilder::new()
        .with_disk_manager_builder(
            DiskManagerBuilder::default().with_mode(DiskManagerMode::Disabled),
        )
        .build_arc()
        .unwrap();
    let error = dataset
        .get_fragment(0)
        .unwrap()
        .update_columns_with_options(
            reader(update.schema(), vec![Ok(update)]),
            "key",
            "key",
            UpdateJoinOptions::default()
                .with_hash_thresholds(0, usize::MAX)
                .with_runtime_env(runtime),
        )
        .await
        .unwrap_err();
    assert!(matches!(error, Error::NotSupported { .. }));
    assert!(
        error
            .to_string()
            .contains("requires DataFusion spill support")
    );

    let mismatched = record_batch!(("other_key", UInt64, [1]), ("value", Int32, [20])).unwrap();
    let error = update_columns_with_options(
        &mut dataset.get_fragment(0).unwrap(),
        reader(mismatched.schema(), vec![Ok(mismatched)]),
        "key",
        "other_key",
        options(0, usize::MAX),
    )
    .await
    .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }));
    assert!(error.to_string().contains("left key 'key' has type Int32"));
    assert!(
        error
            .to_string()
            .contains("right key 'other_key' has type UInt64")
    );
}

#[tokio::test]
async fn test_external_update_non_monotonic_stable_row_ids() {
    let test_dir = TempStrDir::default();
    let input = record_batch!(("value", Int32, [0, 1, 2, 3, 4])).unwrap();
    let dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(input.clone())], input.schema()),
        test_dir.as_ref(),
        Some(WriteParams {
            enable_stable_row_ids: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let stable_row_ids = [50, 10, 40, 20, 30];
    let sequence = RowIdSequence::from(stable_row_ids.as_slice());
    let mut metadata = dataset.get_fragment(0).unwrap().metadata().clone();
    metadata.row_id_meta = Some(RowIdMeta::Inline(write_row_ids(&sequence).into()));
    let mut fragment = FileFragment::new(Arc::new(dataset.clone()), metadata);

    let update = record_batch!(
        (ROW_ID, UInt64, [20, 50, 30]),
        ("value", Int32, [200, 500, 300])
    )
    .unwrap();
    let result = update_columns_with_options(
        &mut fragment,
        reader(update.schema(), vec![Ok(update)]),
        ROW_ID,
        ROW_ID,
        options(0, usize::MAX),
    )
    .await
    .unwrap();
    assert_eq!(
        result.matched_offsets.iter().collect::<Vec<_>>(),
        vec![0, 3, 4]
    );
    let updated_fragment = FileFragment::new(Arc::new(dataset), result.fragment);
    let batch = updated_fragment.scan().try_into_batch().await.unwrap();
    assert_eq!(
        batch.column_by_name("value").unwrap().as_ref(),
        &Int32Array::from(vec![500, 1, 2, 200, 300])
    );
}

#[tokio::test]
async fn test_external_update_arrow_json_payload() {
    let test_dir = TempStrDir::default();
    let mut json_metadata = HashMap::new();
    json_metadata.insert(
        ARROW_EXT_NAME_KEY.to_string(),
        ARROW_JSON_EXT_NAME.to_string(),
    );
    let schema = Arc::new(ArrowSchema::new(vec![
        Field::new("key", DataType::Int64, false),
        Field::new("meta", DataType::Utf8, true).with_metadata(json_metadata.clone()),
    ]));
    let input = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int64Array::from(vec![2, 1, 3])),
            Arc::new(StringArray::from(vec![
                r#"{"old":2}"#,
                r#"{"old":1}"#,
                r#"{"old":3}"#,
            ])),
        ],
    )
    .unwrap();
    let dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(input)], schema),
        test_dir.as_ref(),
        None,
    )
    .await
    .unwrap();
    let update_schema = Arc::new(ArrowSchema::new(vec![
        Field::new("rhs_key", DataType::Int64, false),
        Field::new("meta", DataType::Utf8, true).with_metadata(json_metadata),
    ]));
    let update = RecordBatch::try_new(
        update_schema.clone(),
        vec![
            Arc::new(Int64Array::from(vec![3, 1])),
            Arc::new(StringArray::from(vec![
                r#"{"updated":3}"#,
                r#"{"updated":1}"#,
            ])),
        ],
    )
    .unwrap();
    let mut fragment = dataset.get_fragment(0).unwrap();
    let result = update_columns_with_options(
        &mut fragment,
        reader(update_schema, vec![Ok(update)]),
        "key",
        "rhs_key",
        options(0, usize::MAX),
    )
    .await
    .unwrap();
    let updated_fragment = FileFragment::new(Arc::new(dataset), result.fragment);
    let batch = updated_fragment.scan().try_into_batch().await.unwrap();
    let meta = batch
        .column_by_name("meta")
        .unwrap()
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    assert_eq!(meta.value(0), r#"{"old":2}"#);
    assert_eq!(meta.value(1), r#"{"updated":1}"#);
    assert_eq!(meta.value(2), r#"{"updated":3}"#);
}

#[tokio::test]
async fn test_external_update_spills_and_cleans_up() {
    const ROWS: i32 = 65_536;
    const MATCHED_ROWS: i32 = 512;
    const ROWS_PER_BATCH: i32 = 1_024;
    const MIB: u64 = 1024 * 1024;

    let input_batches = (0..MATCHED_ROWS)
        .step_by(ROWS_PER_BATCH as usize)
        .map(|start| {
            list_batch(
                (start..(start + ROWS_PER_BATCH).min(MATCHED_ROWS)).collect(),
                false,
            )
        })
        .collect::<Vec<_>>();
    let input_schema = input_batches[0].schema();
    let test_dir = TempStrDir::default();
    let dataset = Dataset::write(
        RecordBatchIterator::new(input_batches.into_iter().map(Ok), input_schema),
        test_dir.as_ref(),
        None,
    )
    .await
    .unwrap();
    let update_batches = (0..ROWS)
        .step_by(ROWS_PER_BATCH as usize)
        .map(|start| list_batch((start..start + ROWS_PER_BATCH).rev().collect(), true))
        .collect::<Vec<_>>();
    let update_schema = update_batches[0].schema();

    let reported_spills = Arc::new(Mutex::new((0usize, 0usize, 0usize, 0usize, 0usize)));
    let callback_spills = reported_spills.clone();
    let execution_options = LanceExecutionOptions {
        use_spilling: true,
        mem_pool_size: Some(8 * MIB),
        max_temp_directory_size: Some(1024 * MIB),
        batch_size: Some(EXECUTION_BATCH_SIZE),
        target_partition: Some(1),
        execution_stats_callback: Some(Arc::new(move |counts| {
            let mut reported = callback_spills.lock().unwrap();
            reported.0 += counts.all_counts.get("spill_count").copied().unwrap_or(0);
            reported.1 += counts.all_counts.get("spilled_bytes").copied().unwrap_or(0);
            reported.2 += [
                "update_join_rhs_payload_materialization_spilled_bytes",
                "update_join_rhs_sort_spilled_bytes",
                "update_join_rhs_materialization_spilled_bytes",
                "update_join_join_pipeline_spilled_bytes",
                "update_join_patch_materialization_spilled_bytes",
                "update_join_patch_mapping_sort_spilled_bytes",
                "update_join_patch_mapping_materialization_spilled_bytes",
                "update_join_patch_sort_spilled_bytes",
            ]
            .iter()
            .filter_map(|name| counts.all_counts.get(*name))
            .sum::<usize>();
            reported.3 += counts
                .all_counts
                .get("update_join_rhs_payload_materialization_spilled_bytes")
                .copied()
                .unwrap_or(0);
            reported.4 += counts
                .all_counts
                .get("update_join_rhs_sort_spilled_bytes")
                .copied()
                .unwrap_or(0);
        })),
        skip_logging: true,
    };
    let session = new_session_context(&execution_options);
    let mut fragment = dataset.get_fragment(0).unwrap();
    let result = update_columns_with_options(
        &mut fragment,
        reader(
            update_schema.clone(),
            update_batches.iter().cloned().map(Ok).collect(),
        ),
        "key",
        "key",
        UpdateColumnsOptions {
            execution_options,
            strategy: UpdateJoinStrategy::SortMerge,
            session_context: Some(session.clone()),
            ..Default::default()
        },
    )
    .await
    .unwrap();
    let reported_spills = *reported_spills.lock().unwrap();
    assert!(reported_spills.0 > 0, "no sort spill files were reported");
    assert!(reported_spills.1 > 0, "no spilled bytes were reported");
    assert_eq!(
        reported_spills.1, reported_spills.2,
        "stage-labelled spill bytes did not sum to the total"
    );
    assert!(
        reported_spills.3 > 0,
        "wide RHS payload materialization did not spill"
    );
    assert!(
        reported_spills.4 < reported_spills.3,
        "narrow RHS sort spilled {} bytes, expected less than the {}-byte wide payload",
        reported_spills.4,
        reported_spills.3
    );

    let updated_fragment = FileFragment::new(Arc::new(dataset.clone()), result.fragment);
    let batch = updated_fragment.scan().try_into_batch().await.unwrap();
    assert_eq!(batch.num_rows(), MATCHED_ROWS as usize);
    let payload = batch
        .column_by_name("payload")
        .unwrap()
        .as_any()
        .downcast_ref::<ListArray>()
        .unwrap();
    let first = payload.value(0);
    let first = first.as_any().downcast_ref::<Int32Array>().unwrap();
    let last = payload.value(MATCHED_ROWS as usize - 1);
    let last = last.as_any().downcast_ref::<Int32Array>().unwrap();
    assert_eq!(first.value(0), 0);
    assert_eq!(last.value(0), MATCHED_ROWS - 1);

    let progress = session.runtime_env().disk_manager.spilling_progress();
    assert_eq!(progress.active_files_count, 0);
    assert_eq!(progress.current_bytes, 0);

    let low_disk_options = LanceExecutionOptions {
        use_spilling: true,
        mem_pool_size: Some(8 * MIB),
        max_temp_directory_size: Some(1),
        batch_size: Some(EXECUTION_BATCH_SIZE),
        target_partition: Some(1),
        ..Default::default()
    };
    let low_disk_session = new_session_context(&low_disk_options);
    let mut fragment = dataset.get_fragment(0).unwrap();
    let original_metadata = fragment.metadata().clone();
    let error = update_columns_with_options(
        &mut fragment,
        reader(update_schema, update_batches.into_iter().map(Ok).collect()),
        "key",
        "key",
        UpdateColumnsOptions {
            execution_options: low_disk_options,
            strategy: UpdateJoinStrategy::SortMerge,
            session_context: Some(low_disk_session.clone()),
            ..Default::default()
        },
    )
    .await
    .unwrap_err();
    assert!(
        matches!(error, Error::Arrow { .. }),
        "unexpected low-disk error: {error:?}"
    );
    assert!(error.to_string().contains("exceeded the allowable limit"));
    assert_eq!(fragment.metadata(), &original_metadata);
    let progress = low_disk_session
        .runtime_env()
        .disk_manager
        .spilling_progress();
    assert_eq!(progress.active_files_count, 0);
    assert_eq!(progress.current_bytes, 0);
}

#[tokio::test]
async fn test_external_update_small_input_accepts_low_temp_limit() {
    const MIB: u64 = 1024 * 1024;

    let input = record_batch!(("key", Int32, [1, 2]), ("value", Int32, [10, 20])).unwrap();
    let test_dir = TempStrDir::default();
    let dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(input.clone())], input.schema()),
        test_dir.as_ref(),
        None,
    )
    .await
    .unwrap();
    let update = record_batch!(("key", Int32, [1]), ("value", Int32, [100])).unwrap();
    let execution_options = LanceExecutionOptions {
        use_spilling: true,
        mem_pool_size: Some(8 * MIB),
        max_temp_directory_size: Some(1),
        batch_size: Some(EXECUTION_BATCH_SIZE),
        target_partition: Some(1),
        ..Default::default()
    };
    let session = new_session_context(&execution_options);
    let mut fragment = dataset.get_fragment(0).unwrap();
    let result = update_columns_with_options(
        &mut fragment,
        reader(update.schema(), vec![Ok(update)]),
        "key",
        "key",
        UpdateColumnsOptions {
            execution_options,
            strategy: UpdateJoinStrategy::SortMerge,
            session_context: Some(session.clone()),
            ..Default::default()
        },
    )
    .await
    .unwrap();
    assert_eq!(result.matched_offsets.iter().collect::<Vec<_>>(), vec![0]);
    let updated_fragment = FileFragment::new(Arc::new(dataset), result.fragment);
    let batch = updated_fragment.scan().try_into_batch().await.unwrap();
    assert_eq!(
        batch.column_by_name("value").unwrap().as_ref(),
        &Int32Array::from(vec![100, 20])
    );
    let progress = session.runtime_env().disk_manager.spilling_progress();
    assert_eq!(progress.active_files_count, 0);
    assert_eq!(progress.current_bytes, 0);
}

#[test]
fn test_update_join_cgroup_scaling_and_explicit_override() {
    const MIB: u64 = 1024 * 1024;
    const GIB: u64 = 1024 * MIB;

    // 512 MiB cgroup -> 128 MiB default pool and 128 MiB default hash byte threshold.
    let tight = UpdateColumnsOptions::from_public_with_cgroup_limit(
        UpdateJoinOptions::default(),
        Some(512 * MIB),
    );
    assert_eq!(tight.execution_options.mem_pool_size(), 128 * MIB);
    assert_eq!(tight.max_hash_bytes, (128 * MIB) as usize);

    // 8 GiB cgroup -> 256 MiB default pool and full 1 GiB default hash byte threshold.
    let ample = UpdateColumnsOptions::from_public_with_cgroup_limit(
        UpdateJoinOptions::default(),
        Some(8 * GIB),
    );
    assert_eq!(ample.execution_options.mem_pool_size(), 256 * MIB);
    assert_eq!(ample.max_hash_bytes, GIB as usize);

    // Explicit `with_hash_thresholds` is honored even under a tight cgroup.
    let explicit = UpdateColumnsOptions::from_public_with_cgroup_limit(
        UpdateJoinOptions::default().with_hash_thresholds(50_000, 300 * MIB as usize),
        Some(512 * MIB),
    );
    assert_eq!(explicit.max_hash_rows, 50_000);
    assert_eq!(explicit.max_hash_bytes, 300 * MIB as usize);
}

#[tokio::test]
async fn test_update_join_legacy_v1_rejects_oversized_row_group_before_payload_decode() {
    use arrow_array::LargeBinaryArray;
    use lance_file::version::LanceFileVersion;

    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int64, false),
        ArrowField::new("payload", DataType::LargeBinary, false),
    ]));
    // 16 × 256 KiB = 4 MiB V1 row group (2x = 8 MiB > 1 MiB pool).
    let ids = Int64Array::from((0..16i64).collect::<Vec<_>>());
    let payloads = LargeBinaryArray::from_iter_values((0..16u8).map(|i| vec![i; 256 * 1024]));
    let batch =
        RecordBatch::try_new(schema.clone(), vec![Arc::new(ids), Arc::new(payloads)]).unwrap();

    let test_dir = TempStrDir::default();
    let write_params = WriteParams {
        data_storage_version: Some(LanceFileVersion::Legacy),
        ..Default::default()
    };
    let dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema.clone()),
        test_dir.as_ref(),
        Some(write_params),
    )
    .await
    .unwrap();

    for strategy in [UpdateJoinStrategy::Hash, UpdateJoinStrategy::SortMerge] {
        let update_batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int64Array::from(vec![0i64])),
                Arc::new(LargeBinaryArray::from_iter_values(vec![vec![
                    0xFFu8;
                    256 * 1024
                ]])),
            ],
        )
        .unwrap();
        let mut fragment = dataset.get_fragment(0).unwrap();
        let opts = UpdateJoinOptions::default()
            .with_strategy(strategy)
            .with_external_memory_pool_bytes(1024 * 1024);
        let err = update_columns(
            &mut fragment,
            reader(schema.clone(), vec![Ok(update_batch)]),
            "id",
            "id",
            opts,
        )
        .await
        .unwrap_err();
        assert!(
            matches!(err, Error::NotSupported { .. }),
            "expected NotSupported for oversized V1 row group under {strategy:?}, got {err:?}"
        );
    }

    // Original V1 dataset remains intact and readable.
    let intact = dataset.scan().try_into_batch().await.unwrap();
    assert_eq!(intact.num_rows(), 16);
}

#[tokio::test]
async fn test_update_join_v20_and_v22_narrow_to_wide_compressible_with_deletions() {
    use arrow_array::LargeBinaryArray;
    use arrow_array::cast::AsArray;
    use lance_file::version::LanceFileVersion;

    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int64, false),
        ArrowField::new("payload", DataType::LargeBinary, true),
    ]));

    // 128 narrow (0 B) rows followed by 12 wide (512 KiB repetitive/compressible) rows.
    let total_rows = 140i64;
    let ids = Int64Array::from((0..total_rows).collect::<Vec<_>>());
    let payloads = LargeBinaryArray::from_iter_values((0..total_rows).map(|i| {
        if i < 128 {
            Vec::new()
        } else {
            vec![(i % 251) as u8; 512 * 1024]
        }
    }));
    let batch =
        RecordBatch::try_new(schema.clone(), vec![Arc::new(ids), Arc::new(payloads)]).unwrap();

    for version in [LanceFileVersion::V2_0, LanceFileVersion::V2_2] {
        for strategy in [UpdateJoinStrategy::Hash, UpdateJoinStrategy::SortMerge] {
            let test_dir = TempStrDir::default();
            let write_params = WriteParams {
                data_storage_version: Some(version),
                ..Default::default()
            };
            let mut dataset = Dataset::write(
                RecordBatchIterator::new(vec![Ok(batch.clone())], schema.clone()),
                test_dir.as_ref(),
                Some(write_params),
            )
            .await
            .unwrap();
            // Delete across narrow, transition boundary, and wide rows.
            dataset
                .delete("id IN (0, 10, 127, 128, 130, 139)")
                .await
                .unwrap();

            let update_batch = RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int64Array::from(vec![5i64, 129, 135])),
                    Arc::new(LargeBinaryArray::from_iter_values(vec![
                        vec![0xAAu8; 64],
                        vec![0xBBu8; 512 * 1024],
                        vec![0xCCu8; 512 * 1024],
                    ])),
                ],
            )
            .unwrap();

            let mut fragment = dataset.get_fragment(0).unwrap();
            let opts = UpdateJoinOptions::default()
                .with_strategy(strategy)
                .with_external_memory_pool_bytes(8 * 1024 * 1024);
            let res = update_columns(
                &mut fragment,
                reader(schema.clone(), vec![Ok(update_batch)]),
                "id",
                "id",
                opts,
            )
            .await
            .unwrap();

            let updated_frag = FileFragment::new(Arc::new(dataset), res.fragment);
            let out = updated_frag.scan().try_into_batch().await.unwrap();
            assert_eq!(
                out.num_rows(),
                134,
                "version={version:?} strategy={strategy:?}"
            );
            let out_ids = out
                .column_by_name("id")
                .unwrap()
                .as_primitive::<arrow_array::types::Int64Type>();
            let out_vals = out.column_by_name("payload").unwrap().as_binary::<i64>();
            for r in 0..out.num_rows() {
                let id = out_ids.value(r);
                let val = out_vals.value(r);
                match id {
                    5 => assert_eq!(val, vec![0xAAu8; 64].as_slice()),
                    129 => assert_eq!(val, vec![0xBBu8; 512 * 1024].as_slice()),
                    135 => assert_eq!(val, vec![0xCCu8; 512 * 1024].as_slice()),
                    id if id < 128 => assert!(val.is_empty()),
                    id => assert_eq!(val, vec![(id % 251) as u8; 512 * 1024].as_slice()),
                }
            }
            assert_eq!(
                res.matched_offsets.iter().collect::<Vec<_>>(),
                vec![5, 129, 135]
            );
        }
    }
}

#[tokio::test]
async fn test_update_join_v20_multi_column_wide_and_skip_null_with_deletions() {
    use arrow_array::LargeBinaryArray;
    use arrow_array::cast::AsArray;
    use lance_file::version::LanceFileVersion;

    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int64, false),
        ArrowField::new("c0", DataType::LargeBinary, true),
        ArrowField::new("c1", DataType::LargeBinary, true),
        ArrowField::new("c2", DataType::LargeBinary, true),
        ArrowField::new("c3", DataType::LargeBinary, true),
    ]));
    let cell = 256 * 1024usize;
    let rows = 12i64;
    let mut cols: Vec<ArrayRef> = vec![Arc::new(Int64Array::from((0..rows).collect::<Vec<_>>()))];
    for c in 0..4u8 {
        cols.push(Arc::new(LargeBinaryArray::from_iter_values(
            (0..rows).map(|r| vec![(c * 31 + r as u8) % 251; cell]),
        )));
    }
    let batch = RecordBatch::try_new(schema.clone(), cols).unwrap();

    for strategy in [UpdateJoinStrategy::Hash, UpdateJoinStrategy::SortMerge] {
        let test_dir = TempStrDir::default();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch.clone())], schema.clone()),
            test_dir.as_ref(),
            Some(WriteParams {
                data_storage_version: Some(LanceFileVersion::V2_0),
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        dataset.delete("id IN (1, 6, 11)").await.unwrap();

        // Update rows 2 and 8 with skip_null=true (c1 null on row 2, c3 null on row 8).
        let update_batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int64Array::from(vec![2i64, 8])),
                Arc::new(LargeBinaryArray::from_iter(vec![
                    Some(vec![0xE1u8; cell]),
                    Some(vec![0xE2u8; cell]),
                ])),
                Arc::new(LargeBinaryArray::from_iter(vec![
                    None,
                    Some(vec![0xE3u8; cell]),
                ])),
                Arc::new(LargeBinaryArray::from_iter(vec![
                    Some(vec![0xE4u8; cell]),
                    Some(vec![0xE5u8; cell]),
                ])),
                Arc::new(LargeBinaryArray::from_iter(vec![
                    Some(vec![0xE6u8; cell]),
                    None,
                ])),
            ],
        )
        .unwrap();

        let mut fragment = dataset.get_fragment(0).unwrap();
        let opts = UpdateJoinOptions::default()
            .with_strategy(strategy)
            .with_skip_null(true)
            .with_external_memory_pool_bytes(8 * 1024 * 1024);
        let res = update_columns(
            &mut fragment,
            reader(schema.clone(), vec![Ok(update_batch)]),
            "id",
            "id",
            opts,
        )
        .await
        .unwrap();

        let updated_frag = FileFragment::new(Arc::new(dataset), res.fragment);
        let out = updated_frag.scan().try_into_batch().await.unwrap();
        assert_eq!(out.num_rows(), 9);
        let out_ids = out
            .column_by_name("id")
            .unwrap()
            .as_primitive::<arrow_array::types::Int64Type>();
        for r in 0..out.num_rows() {
            let id = out_ids.value(r);
            let c0 = out
                .column_by_name("c0")
                .unwrap()
                .as_binary::<i64>()
                .value(r);
            let c1 = out
                .column_by_name("c1")
                .unwrap()
                .as_binary::<i64>()
                .value(r);
            let c2 = out
                .column_by_name("c2")
                .unwrap()
                .as_binary::<i64>()
                .value(r);
            let c3 = out
                .column_by_name("c3")
                .unwrap()
                .as_binary::<i64>()
                .value(r);
            if id == 2 {
                assert_eq!(c0, vec![0xE1u8; cell].as_slice());
                // skip_null preserved original c1 for row 2!
                assert_eq!(c1, vec![31 + 2; cell].as_slice());
                assert_eq!(c2, vec![0xE4u8; cell].as_slice());
                assert_eq!(c3, vec![0xE6u8; cell].as_slice());
            } else if id == 8 {
                assert_eq!(c0, vec![0xE2u8; cell].as_slice());
                assert_eq!(c1, vec![0xE3u8; cell].as_slice());
                assert_eq!(c2, vec![0xE5u8; cell].as_slice());
                // skip_null preserved original c3 for row 8!
                assert_eq!(c3, vec![93 + 8; cell].as_slice());
            } else {
                assert_eq!(c0, vec![(id as u8) % 251; cell].as_slice());
                assert_eq!(c1, vec![(31 + id as u8) % 251; cell].as_slice());
                assert_eq!(c2, vec![(62 + id as u8) % 251; cell].as_slice());
                assert_eq!(c3, vec![(93 + id as u8) % 251; cell].as_slice());
            }
        }
        assert_eq!(res.matched_offsets.iter().collect::<Vec<_>>(), vec![2, 8]);
    }
}

#[tokio::test]
async fn test_update_join_legacy_v1_rejects_widening_update_before_materialization() {
    use arrow_array::LargeBinaryArray;
    use lance_file::version::LanceFileVersion;

    // 64 narrow rows (16 B each = 1 KiB total input, easily passing the input guard)
    // sharing one join key `id = 1`, matched against a single 256 KiB RHS value
    // (64 * 256 KiB = 16 MiB output > 4 MiB pool budget).
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int64, false),
        ArrowField::new("payload", DataType::LargeBinary, true),
    ]));
    let num_rows = 64usize;
    let lhs = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int64Array::from(vec![1i64; num_rows])),
            Arc::new(LargeBinaryArray::from_iter_values(
                (0..num_rows).map(|i| vec![i as u8; 16]),
            )),
        ],
    )
    .unwrap();
    let rhs = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int64Array::from(vec![1i64])),
            Arc::new(LargeBinaryArray::from_iter_values(vec![vec![
                0xABu8;
                256 * 1024
            ]])),
        ],
    )
    .unwrap();

    for strategy in [UpdateJoinStrategy::Hash, UpdateJoinStrategy::SortMerge] {
        let test_dir = TempStrDir::default();
        let dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(lhs.clone())], schema.clone()),
            test_dir.as_ref(),
            Some(WriteParams {
                data_storage_version: Some(LanceFileVersion::Legacy),
                max_rows_per_group: num_rows,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        let mut fragment = dataset.get_fragment(0).unwrap();
        let opts = UpdateJoinOptions::default()
            .with_strategy(strategy)
            .with_external_memory_pool_bytes(8 * 1024 * 1024);
        let err = update_columns(
            &mut fragment,
            reader(schema.clone(), vec![Ok(rhs.clone())]),
            "id",
            "id",
            opts,
        )
        .await
        .unwrap_err();
        assert!(
            matches!(err, Error::NotSupported { .. }),
            "strategy={strategy:?} expected NotSupported for widening Legacy V1 update, got {err:?}"
        );
        // Original V1 fragment remains completely intact and readable.
        let intact = dataset
            .get_fragment(0)
            .unwrap()
            .scan()
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(intact.num_rows(), num_rows);
    }
}

#[tokio::test]
async fn test_update_join_v20_list_large_binary_multi_file_and_reader_options() {
    use arrow_array::{LargeBinaryArray, ListArray};
    use arrow_buffer::OffsetBuffer;
    use lance_file::reader::FileReaderOptions;
    use lance_file::version::LanceFileVersion;

    let item_field = Arc::new(ArrowField::new("item", DataType::LargeBinary, true));
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int64, false),
        ArrowField::new("blobs", DataType::List(item_field.clone()), true),
        ArrowField::new("tag", DataType::Utf8, true),
    ]));

    let rows = 8usize;
    let item_bytes = 256 * 1024usize;
    let make_list = |seed: u8| -> ArrayRef {
        let values = Arc::new(LargeBinaryArray::from_iter_values(
            (0..rows).map(|r| vec![seed.wrapping_add(r as u8); item_bytes]),
        ));
        let offsets = OffsetBuffer::new((0..=rows as i32).collect::<Vec<_>>().into());
        Arc::new(ListArray::new(item_field.clone(), offsets, values, None))
    };

    let base = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int64Array::from((0..rows as i64).collect::<Vec<_>>())),
            make_list(1),
            Arc::new(StringArray::from_iter_values(
                (0..rows).map(|r| format!("v0-{r}")),
            )),
        ],
    )
    .unwrap();

    let test_dir = TempStrDir::default();
    let ds = Dataset::write(
        RecordBatchIterator::new(vec![Ok(base)], schema.clone()),
        test_dir.as_ref(),
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_0),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    // First rewrite `tag` so the fragment becomes multi-file (2 active data files).
    let tag_schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int64, false),
        ArrowField::new("tag", DataType::Utf8, true),
    ]));
    let tag_upd = RecordBatch::try_new(
        tag_schema.clone(),
        vec![
            Arc::new(Int64Array::from(vec![0i64, 3])),
            Arc::new(StringArray::from(vec!["v1-0", "v1-3"])),
        ],
    )
    .unwrap();
    let mut frag = ds.get_fragment(0).unwrap();
    let r1 = update_columns(
        &mut frag,
        reader(tag_schema, vec![Ok(tag_upd)]),
        "id",
        "id",
        UpdateJoinOptions::default(),
    )
    .await
    .unwrap();
    assert!(r1.fragment.files.len() >= 2);
    let frag_id = r1.fragment.id;
    let ds = Dataset::commit(
        test_dir.as_ref(),
        crate::dataset::transaction::Operation::Update {
            removed_fragment_ids: vec![],
            updated_fragments: vec![r1.fragment],
            new_fragments: vec![],
            fields_modified: r1.fields_modified,
            compacted_sstables: vec![],
            fields_for_preserving_frag_bitmap: vec![],
            update_mode: Some(crate::dataset::transaction::UpdateMode::RewriteColumns),
            inserted_rows_filter: None,
            mem_wal_dir_id: None,
            updated_fragment_offsets: Some(crate::dataset::transaction::UpdatedFragmentOffsets(
                HashMap::from([(frag_id, r1.matched_offsets)]),
            )),
        },
        Some(ds.version().version),
        None,
        None,
        Default::default(),
        true,
    )
    .await
    .unwrap();

    // Reopen with custom FileReaderOptions (`validate_on_decode: true`) and rewrite BOTH
    // `blobs` (V2.0 List<LargeBinary>) and `tag` across the multi-file fragment under a small pool.
    let mut custom_opts = FileReaderOptions::default();
    custom_opts.decoder_config.validate_on_decode = true;
    let ds = ds.with_file_reader_options(Some(custom_opts));
    assert!(
        ds.file_reader_options()
            .unwrap()
            .decoder_config
            .validate_on_decode
    );

    let upd_item = Arc::new(LargeBinaryArray::from_iter_values(vec![vec![
        0xEEu8;
        item_bytes
    ]]));
    let upd_list = Arc::new(ListArray::new(
        item_field.clone(),
        OffsetBuffer::new(vec![0i32, 1].into()),
        upd_item,
        None,
    ));
    let upd2 = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int64Array::from(vec![5i64])),
            upd_list,
            Arc::new(StringArray::from(vec!["v2-5"])),
        ],
    )
    .unwrap();

    let mut frag2 = ds.get_fragment(0).unwrap();
    let r2 = update_columns(
        &mut frag2,
        reader(schema, vec![Ok(upd2)]),
        "id",
        "id",
        UpdateJoinOptions::default()
            .with_strategy(UpdateJoinStrategy::Hash)
            .with_external_memory_pool_bytes(4 * 1024 * 1024),
    )
    .await
    .unwrap();

    let updated_frag = FileFragment::new(Arc::new(ds), r2.fragment);
    let out = updated_frag.scan().try_into_batch().await.unwrap();
    assert_eq!(out.num_rows(), rows);
    let out_lists = out.column_by_name("blobs").unwrap().as_list::<i32>();
    let out_tags = out.column_by_name("tag").unwrap().as_string::<i32>();
    for r in 0..rows {
        let elem = out_lists.value(r);
        let bin = elem.as_binary::<i64>().value(0);
        if r == 5 {
            assert_eq!(bin, vec![0xEEu8; item_bytes].as_slice());
            assert_eq!(out_tags.value(r), "v2-5");
        } else {
            assert_eq!(bin, vec![1u8.wrapping_add(r as u8); item_bytes].as_slice());
        }
    }
}

#[tokio::test]
async fn test_update_join_legacy_v1_deletion_restoration_and_skip_null_opposite_wide() {
    use arrow_array::LargeBinaryArray;
    use lance_file::version::LanceFileVersion;

    // Part A: 1,024-row narrow Legacy V1 row group with 1,023 deleted rows (rows 0..1023
    // deleted, only row 1023 live). Widening the 1 surviving row to 1 MiB would cause V1
    // BlankPolicy::Take to copy it into all 1,023 deleted slots (~1 GiB > 4 MiB pool).
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int64, false),
        ArrowField::new("payload", DataType::LargeBinary, true),
    ]));
    let num_rows = 1024usize;
    let lhs = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int64Array::from((0..num_rows as i64).collect::<Vec<_>>())),
            Arc::new(LargeBinaryArray::from_iter_values(
                (0..num_rows).map(|i| vec![i as u8; 16]),
            )),
        ],
    )
    .unwrap();
    let rhs = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int64Array::from(vec![(num_rows - 1) as i64])),
            Arc::new(LargeBinaryArray::from_iter_values(vec![vec![
                0xCDu8;
                1024 * 1024
            ]])),
        ],
    )
    .unwrap();

    for strategy in [UpdateJoinStrategy::Hash, UpdateJoinStrategy::SortMerge] {
        let test_dir = TempStrDir::default();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(lhs.clone())], schema.clone()),
            test_dir.as_ref(),
            Some(WriteParams {
                data_storage_version: Some(LanceFileVersion::Legacy),
                max_rows_per_group: num_rows,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        dataset
            .delete(&format!("id < {}", num_rows - 1))
            .await
            .unwrap();

        let mut fragment = dataset.get_fragment(0).unwrap();
        let opts = UpdateJoinOptions::default()
            .with_strategy(strategy)
            .with_external_memory_pool_bytes(8 * 1024 * 1024);
        let err = update_columns(
            &mut fragment,
            reader(schema.clone(), vec![Ok(rhs.clone())]),
            "id",
            "id",
            opts,
        )
        .await
        .unwrap_err();
        assert!(
            matches!(err, Error::NotSupported { .. }),
            "Part A strategy={strategy:?} expected NotSupported for V1 deletion restoration widening, got {err:?}"
        );
        // Verify original V1 fragment remains intact and readable.
        let intact = dataset
            .get_fragment(0)
            .unwrap()
            .scan()
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(intact.num_rows(), 1);
        assert_eq!(
            intact
                .column_by_name("payload")
                .unwrap()
                .as_binary::<i64>()
                .value(0)
                .len(),
            16
        );
    }

    // Part B: `skip_null = true` with wide columns on opposite sides:
    // col `a` is 192 KiB on LHS and null on RHS; col `b` is 16 B on LHS and 192 KiB on RHS.
    // Combined per-row output is 384 KiB (16 rows = 6 MiB > 5 MiB pool), whereas taking
    // max(lhs_row, rhs_row) per row would undercount as 3 MiB <= 5 MiB.
    let opp_schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int64, false),
        ArrowField::new("a", DataType::LargeBinary, true),
        ArrowField::new("b", DataType::LargeBinary, true),
    ]));
    let opp_rows = 16usize;
    let wide = 192 * 1024usize;
    let opp_lhs = RecordBatch::try_new(
        opp_schema.clone(),
        vec![
            Arc::new(Int64Array::from(vec![7i64; opp_rows])),
            Arc::new(LargeBinaryArray::from_iter_values(
                (0..opp_rows).map(|i| vec![i as u8; wide]),
            )),
            Arc::new(LargeBinaryArray::from_iter_values(
                (0..opp_rows).map(|i| vec![i as u8; 16]),
            )),
        ],
    )
    .unwrap();
    let opp_rhs = RecordBatch::try_new(
        opp_schema.clone(),
        vec![
            Arc::new(Int64Array::from(vec![7i64])),
            Arc::new(LargeBinaryArray::from_iter(vec![None::<&[u8]>])),
            Arc::new(LargeBinaryArray::from_iter_values(vec![vec![0xEFu8; wide]])),
        ],
    )
    .unwrap();

    for strategy in [UpdateJoinStrategy::Hash, UpdateJoinStrategy::SortMerge] {
        let test_dir = TempStrDir::default();
        let dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(opp_lhs.clone())], opp_schema.clone()),
            test_dir.as_ref(),
            Some(WriteParams {
                data_storage_version: Some(LanceFileVersion::Legacy),
                max_rows_per_group: opp_rows,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        let mut fragment = dataset.get_fragment(0).unwrap();
        let opts = UpdateJoinOptions::default()
            .with_strategy(strategy)
            .with_skip_null(true)
            .with_external_memory_pool_bytes(5 * 1024 * 1024);
        let err = update_columns(
            &mut fragment,
            reader(opp_schema.clone(), vec![Ok(opp_rhs.clone())]),
            "id",
            "id",
            opts,
        )
        .await
        .unwrap_err();
        assert!(
            matches!(err, Error::NotSupported { .. }),
            "Part B strategy={strategy:?} expected NotSupported for skip_null opposite-side widening, got {err:?}"
        );
        let intact = dataset
            .get_fragment(0)
            .unwrap()
            .scan()
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(intact.num_rows(), opp_rows);
    }
}

#[tokio::test]
async fn test_v20_zstd_small_batch_size_bytes_plain_scan_and_update() {
    use arrow_array::LargeBinaryArray;
    use lance_file::reader::FileReaderOptions;
    use lance_file::version::LanceFileVersion;

    let mut field_meta = HashMap::new();
    field_meta.insert("lance-encoding:compression".to_string(), "zstd".to_string());
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int64, false),
        ArrowField::new("payload", DataType::LargeBinary, true).with_metadata(field_meta),
    ]));
    let rows = 32usize;
    let cell = 4 * 1024usize;
    let init = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int64Array::from((0..rows as i64).collect::<Vec<_>>())),
            Arc::new(LargeBinaryArray::from_iter_values(
                (0..rows).map(|r| vec![(r as u8).wrapping_add(1); cell]),
            )),
        ],
    )
    .unwrap();

    let test_dir = TempStrDir::default();
    let ds = Dataset::write(
        RecordBatchIterator::new(vec![Ok(init)], schema.clone()),
        test_dir.as_ref(),
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_0),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    // 1. Plain scan with small `batch_size_bytes(4096)` must succeed on V2.0 Zstd.
    let mut scan = ds.scan();
    scan.batch_size_bytes(4096);
    let plain_batches: Vec<RecordBatch> = scan
        .try_into_stream()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    let plain_rows: usize = plain_batches.iter().map(RecordBatch::num_rows).sum();
    assert_eq!(plain_rows, rows);

    // 2. Update with dataset-level `FileReaderOptions { batch_size_bytes: Some(4096), .. }`
    //    must also succeed under both Hash and SortMerge strategies.
    let ds_small_opt = ds.with_file_reader_options(Some(FileReaderOptions {
        batch_size_bytes: Some(4096),
        ..Default::default()
    }));
    let upd = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int64Array::from(vec![3i64, 17])),
            Arc::new(LargeBinaryArray::from_iter_values(vec![
                vec![0xAAu8; cell],
                vec![0xBBu8; cell],
            ])),
        ],
    )
    .unwrap();

    for strategy in [UpdateJoinStrategy::Hash, UpdateJoinStrategy::SortMerge] {
        let mut frag = ds_small_opt.get_fragment(0).unwrap();
        let res = update_columns(
            &mut frag,
            reader(schema.clone(), vec![Ok(upd.clone())]),
            "id",
            "id",
            UpdateJoinOptions::default()
                .with_strategy(strategy)
                .with_external_memory_pool_bytes(16 * 1024 * 1024),
        )
        .await
        .unwrap();
        let updated_frag = FileFragment::new(Arc::new(ds_small_opt.clone()), res.fragment);
        let out = updated_frag.scan().try_into_batch().await.unwrap();
        assert_eq!(out.num_rows(), rows);
        let payloads = out.column_by_name("payload").unwrap().as_binary::<i64>();
        assert_eq!(payloads.value(3), vec![0xAAu8; cell].as_slice());
        assert_eq!(payloads.value(17), vec![0xBBu8; cell].as_slice());
        assert_eq!(payloads.value(0), vec![1u8; cell].as_slice());
    }
}

#[tokio::test]
async fn test_v20_multi_page_compressed_list_large_binary_windowed_update() {
    use arrow_array::{LargeBinaryArray, ListArray};
    use arrow_buffer::OffsetBuffer;
    use lance_file::version::LanceFileVersion;

    // Multi-page Zstd-compressed V2.0 List<LargeBinary>: 128 lists × 256 short items each
    // (32,768 child items across multiple parent/child pages) updated under a small 4 MiB
    // pool. Exercises sliding child-metadata windows AND leak-free LivePayloadGuard release
    // across parent page evictions.
    let mut item_meta = HashMap::new();
    item_meta.insert("lance-encoding:compression".to_string(), "zstd".to_string());
    let item_field =
        Arc::new(ArrowField::new("item", DataType::LargeBinary, true).with_metadata(item_meta));
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int64, false),
        ArrowField::new("blobs", DataType::List(item_field.clone()), true),
    ]));

    let num_lists = 128usize;
    let items_per_list = 256usize;
    let mut all_items = Vec::with_capacity(num_lists * items_per_list);
    let mut offsets = Vec::with_capacity(num_lists + 1);
    offsets.push(0i32);
    for l in 0..num_lists {
        for j in 0..items_per_list {
            all_items.push(vec![((l + j) & 0xFF) as u8; 16]);
        }
        offsets.push(((l + 1) * items_per_list) as i32);
    }
    let init = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int64Array::from((0..num_lists as i64).collect::<Vec<_>>())),
            Arc::new(ListArray::new(
                item_field.clone(),
                OffsetBuffer::new(offsets.into()),
                Arc::new(LargeBinaryArray::from_iter_values(all_items)),
                None,
            )),
        ],
    )
    .unwrap();

    let test_dir = TempStrDir::default();
    let ds = Dataset::write(
        RecordBatchIterator::new(vec![Ok(init)], schema.clone()),
        test_dir.as_ref(),
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_0),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let upd = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int64Array::from(vec![0i64, 63, 127])),
            Arc::new(ListArray::new(
                item_field.clone(),
                OffsetBuffer::new(vec![0i32, 1, 2, 3].into()),
                Arc::new(LargeBinaryArray::from_iter_values(vec![
                    vec![0xA1u8; 32],
                    vec![0xA2u8; 32],
                    vec![0xA3u8; 32],
                ])),
                None,
            )),
        ],
    )
    .unwrap();

    let mut frag = ds.get_fragment(0).unwrap();
    let res = update_columns(
        &mut frag,
        reader(schema, vec![Ok(upd)]),
        "id",
        "id",
        UpdateJoinOptions::default()
            .with_strategy(UpdateJoinStrategy::Hash)
            .with_external_memory_pool_bytes(4 * 1024 * 1024),
    )
    .await
    .unwrap();
    let updated_frag = FileFragment::new(Arc::new(ds), res.fragment);
    let out = updated_frag.scan().try_into_batch().await.unwrap();
    assert_eq!(out.num_rows(), num_lists);
    let lists = out.column_by_name("blobs").unwrap().as_list::<i32>();
    assert_eq!(
        lists.value(0).as_binary::<i64>().value(0),
        vec![0xA1u8; 32].as_slice()
    );
    assert_eq!(
        lists.value(63).as_binary::<i64>().value(0),
        vec![0xA2u8; 32].as_slice()
    );
    assert_eq!(
        lists.value(127).as_binary::<i64>().value(0),
        vec![0xA3u8; 32].as_slice()
    );
    assert_eq!(lists.value(10).as_binary::<i64>().len(), items_per_list);
}

#[tokio::test]
async fn test_update_join_sort_merge_enforces_codec_pool_on_compressed_v20_join_key() {
    use arrow_array::LargeBinaryArray;
    use arrow_array::types::Int64Type;
    use lance_file::version::LanceFileVersion;

    let mut zstd_meta = HashMap::new();
    zstd_meta.insert("lance-encoding:compression".to_string(), "zstd".to_string());
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("k", DataType::LargeBinary, false).with_metadata(zstd_meta),
        ArrowField::new("val", DataType::Int64, true),
    ]));
    // 64 rows x 8 KiB = 512 KiB uncompressed key page -> Zstd window >= 512 KiB (> 128 KiB pool).
    let rows = 64usize;
    let key_len = 8 * 1024usize;
    let make_key = |r: usize| -> Vec<u8> {
        let mut v = vec![((r * 13) % 251) as u8; key_len];
        v[0..8].copy_from_slice(&(r as u64).to_le_bytes());
        v
    };
    let init = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(LargeBinaryArray::from_iter_values((0..rows).map(make_key))),
            Arc::new(Int64Array::from((0..rows as i64).collect::<Vec<_>>())),
        ],
    )
    .unwrap();

    let test_dir = TempStrDir::default();
    let ds = Dataset::write(
        RecordBatchIterator::new(vec![Ok(init)], schema.clone()),
        test_dir.as_ref(),
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_0),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let upd = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(LargeBinaryArray::from_iter_values(vec![
                make_key(5),
                make_key(42),
            ])),
            Arc::new(Int64Array::from(vec![5000i64, 42000])),
        ],
    )
    .unwrap();

    // 1. Fitting explicit pool succeeds cleanly under SortMerge.
    let mut frag_ok = ds.get_fragment(0).unwrap();
    let res = update_columns(
        &mut frag_ok,
        reader(schema.clone(), vec![Ok(upd.clone())]),
        "k",
        "k",
        UpdateJoinOptions::default()
            .with_strategy(UpdateJoinStrategy::SortMerge)
            .with_external_memory_pool_bytes(16 * 1024 * 1024),
    )
    .await
    .unwrap();
    let updated_frag = FileFragment::new(Arc::new(ds.clone()), res.fragment);
    let out = updated_frag.scan().try_into_batch().await.unwrap();
    let vals = out
        .column_by_name("val")
        .unwrap()
        .as_primitive::<Int64Type>();
    assert_eq!(vals.value(5), 5000);
    assert_eq!(vals.value(42), 42000);
    assert_eq!(vals.value(0), 0);

    // 2. Explicit tiny pool (128 KiB < 512 KiB Zstd window) rejects during `scan_left_encoded_keys`
    //    instead of bypassing the codec pool limit.
    let mut frag_tight = ds.get_fragment(0).unwrap();
    let err = update_columns(
        &mut frag_tight,
        reader(schema, vec![Ok(upd)]),
        "k",
        "k",
        UpdateJoinOptions::default()
            .with_strategy(UpdateJoinStrategy::SortMerge)
            .with_external_memory_pool_bytes(128 * 1024),
    )
    .await
    .unwrap_err();
    assert!(
        matches!(err, Error::NotSupported { .. })
            || err.to_string().contains("exceeds memory budget")
            || err.to_string().contains("exceeds shared memory budget"),
        "expected NotSupported / budget rejection when compressed V2.0 join key exceeds SortMerge codec pool, got {err:?}"
    );
}

const MIB: usize = 1024 * 1024;
const AMPLE_DISK: u64 = 1024 * 1024 * 1024;
const SPILL_REFUSING_DISK: u64 = 1;

fn bounded_runtime(memory_limit: usize, disk_limit: u64) -> Arc<RuntimeEnv> {
    let pool = GreedyMemoryPool::new(memory_limit);
    RuntimeEnvBuilder::new()
        .with_memory_pool(Arc::new(PeakRecordingPool::new(Arc::new(pool))))
        .with_max_temp_directory_size(disk_limit)
        .build_arc()
        .unwrap()
}

async fn runtime_test_dataset(input: RecordBatch) -> Dataset {
    let schema = input.schema();
    Dataset::write(
        RecordBatchIterator::new([Ok(input)], schema),
        "memory://",
        None,
    )
    .await
    .unwrap()
}

async fn update_with_caller_runtime(
    strategy: UpdateJoinStrategy,
    memory_limit: usize,
    disk_limit: u64,
) -> Result<usize> {
    // Match keys from all four update batches and leave the last fragment row untouched.
    let input = list_batch(vec![0, 1024, 2048, 3072, 4095, 4096], false);
    let schema = input.schema();
    let dataset = runtime_test_dataset(input).await;
    let runtime = bounded_runtime(memory_limit, disk_limit);
    let pool = runtime.memory_pool.clone();
    let first = list_batch((0..1024).rev().collect(), true);
    let payload = first["payload"].get_buffer_memory_size();
    let metadata = first.num_rows() * (size_of::<u64>() + size_of::<i64>());
    let rest = (1024..4096).step_by(1024).map(move |start| {
        if strategy == UpdateJoinStrategy::SortMerge && start == 1024 {
            // Before sorting starts, both sides of the first split must be charged.
            assert!(pool.reserved() >= payload + metadata);
        }
        Ok(list_batch((start..start + 1024).rev().collect(), true))
    });
    let batches = std::iter::once(Ok(first)).chain(rest);
    let result = dataset
        .get_fragment(0)
        .unwrap()
        .update_columns_with_options(
            RecordBatchIterator::new(batches, schema),
            "key",
            "key",
            UpdateJoinOptions::default()
                .with_strategy(strategy)
                .with_runtime_env(runtime.clone()),
        )
        .await;
    assert_eq!(runtime.memory_pool.reserved(), 0);
    assert_eq!(runtime.disk_manager.used_disk_space(), 0);
    let result = result?;
    assert_eq!(
        result.matched_offsets.iter().collect::<Vec<_>>(),
        [0, 1, 2, 3, 4]
    );
    let updated = FileFragment::new(Arc::new(dataset), result.fragment)
        .scan()
        .try_into_batch()
        .await?;
    let expected = list_batch(vec![0, 1024, 2048, 3072, 4095, -1], true);
    assert_eq!(updated["payload"].as_ref(), expected["payload"].as_ref());
    Ok(PeakRecordingPool::from_pool(runtime.memory_pool.as_ref())
        .unwrap()
        .max_reserved())
}

#[rstest]
#[case::sort_merge(UpdateJoinStrategy::SortMerge, 8 * MIB)]
#[case::hash_fallback(UpdateJoinStrategy::Auto, 2 * MIB)]
#[tokio::test]
async fn test_external_update_uses_caller_runtime(
    #[case] strategy: UpdateJoinStrategy,
    #[case] memory_limit: usize,
    #[values(AMPLE_DISK, SPILL_REFUSING_DISK)] disk_limit: u64,
) {
    let result = update_with_caller_runtime(strategy, memory_limit, disk_limit).await;
    if disk_limit == SPILL_REFUSING_DISK {
        let error = result.unwrap_err();
        assert!(matches!(error, Error::Arrow { .. }), "{error:?}");
        assert!(
            error.to_string().contains("exceeded the allowable limit"),
            "{error}"
        );
    } else {
        result.unwrap();
    }
}

#[tokio::test]
async fn test_hash_update_reserves_from_caller_runtime() {
    // A one-byte spill limit rules out a successful sort-merge fallback for this input.
    let peak = update_with_caller_runtime(UpdateJoinStrategy::Auto, 8 * MIB, SPILL_REFUSING_DISK)
        .await
        .unwrap();
    assert!(
        peak > 2 * MIB,
        "the hash input alone occupies 2 MiB, peak was {peak}"
    );
}

#[tokio::test]
async fn test_forced_hash_update_fails_when_caller_pool_refuses() {
    let error = update_with_caller_runtime(UpdateJoinStrategy::Hash, 2 * MIB, AMPLE_DISK)
        .await
        .unwrap_err();
    assert!(matches!(error, Error::IO { .. }), "{error:?}");
    let message = error.to_string();
    assert!(
        message.contains("Resources exhausted") && message.contains(HASH_UPDATE_MEMORY_CONSUMER),
        "{message}"
    );
}

#[rstest]
#[case::full_replay_reservation(true)]
#[case::keep_previous_grant(false)]
#[tokio::test]
async fn test_refused_hash_update_keeps_prefetched_batches_reserved(#[case] fits: bool) {
    let batches = [0, 1, 2].map(|key| binary_row(key, 4096));
    let mut memory = RetainedBatchMemory::default();
    memory.record_batch(&batches[0]);
    let batch_bytes = memory.total();

    // Either pool can hold one hash batch. Only the larger one can cover both batches
    // after the second hash reservation fails and Auto switches to replay.
    let limit = if fits {
        2 * batch_bytes
    } else {
        batch_bytes * 3 / 2
    };
    let runtime = bounded_runtime(limit, AMPLE_DISK);
    let pool = runtime.memory_pool.clone();
    let options =
        UpdateColumnsOptions::from(UpdateJoinOptions::default().with_runtime_env(runtime));
    let prepared = prepare_rhs(
        reader(
            batches[0].schema(),
            batches.iter().cloned().map(Ok).collect(),
        ),
        "key",
        &options,
    )
    .await
    .unwrap();
    let PreparedRhs::External(mut stream, stats) = prepared else {
        panic!("a refused reservation must select the external plan");
    };
    assert_eq!(stats.rows_at_selection, 2);
    let peak = PeakRecordingPool::from_pool(pool.as_ref())
        .unwrap()
        .max_reserved();
    assert_eq!(pool.reserved(), peak);
    if fits {
        assert_eq!(peak, 2 * batch_bytes);
    } else {
        assert!((batch_bytes..=limit).contains(&peak));
    }
    // Each poll releases the previous batch's charge. The third batch comes from the reader.
    for (batch, remaining) in batches.iter().zip([peak, batch_bytes, 0]) {
        assert_eq!(&stream.try_next().await.unwrap().unwrap(), batch);
        assert_eq!(pool.reserved(), remaining);
    }
    assert!(stream.try_next().await.unwrap().is_none());
}

async fn update_wide_rows(
    options: UpdateJoinOptions,
    rows: i32,
    wide_rows: i32,
    wide_bytes: usize,
) -> Result<()> {
    // Opposite key orders make the final sort restore fragment order.
    let batch = |is_update: bool| {
        let keys = Int32Array::from_iter_values(
            (0..rows).map(|row| if is_update { row } else { rows - 1 - row }),
        );
        let payload = LargeBinaryArray::from_iter_values((0..rows).map(|row| {
            let fill = if is_update { (row + 1) as u8 } else { 0 };
            vec![fill; if row < wide_rows { wide_bytes } else { 0 }]
        }));
        RecordBatch::try_from_iter([
            ("key", Arc::new(keys) as ArrayRef),
            ("payload", Arc::new(payload) as ArrayRef),
        ])
        .unwrap()
    };
    let dataset = runtime_test_dataset(batch(false)).await;
    let update = batch(true);
    let result = dataset
        .get_fragment(0)
        .unwrap()
        .update_columns_with_options(
            RecordBatchIterator::new([Ok(update.clone())], update.schema()),
            "key",
            "key",
            options.with_strategy(UpdateJoinStrategy::SortMerge),
        )
        .await?;
    assert_eq!(result.matched_offsets.len(), rows as u64);
    let updated = FileFragment::new(Arc::new(dataset), result.fragment)
        .scan()
        .try_into_batch()
        .await
        .unwrap();
    let payloads = updated["payload"].as_binary::<i64>();
    let expected = update["payload"].as_binary::<i64>();
    assert!(payloads.iter().eq(expected.iter().rev()));
    Ok(())
}

#[rstest]
#[case::budget_fits_remaining_pool(Some(4 * MIB))]
#[case::whole_pool_planned(None)]
#[tokio::test]
async fn test_update_budget_leaves_room_for_other_pool_users(#[case] budget: Option<usize>) {
    let runtime = bounded_runtime(16 * MIB, AMPLE_DISK);
    let other = MemoryConsumer::new("other").register(&runtime.memory_pool);
    other.try_grow(12 * MIB).unwrap();

    let mut options = UpdateJoinOptions::default().with_runtime_env(runtime.clone());
    if let Some(bytes) = budget {
        options = options.with_external_memory_pool_bytes(bytes as u64);
    }
    let result = update_wide_rows(options, 64, 64, 64 * 1024).await;
    if budget.is_some() {
        result.unwrap();
    } else {
        let error = result.unwrap_err();
        assert!(matches!(error, Error::IO { .. }), "{error:?}");
        assert!(error.to_string().contains("Resources exhausted"), "{error}");
    }
    assert_eq!(runtime.memory_pool.reserved(), 12 * MIB);
    assert_eq!(runtime.disk_manager.used_disk_space(), 0);
}

enum PoolUsers {
    Private,
    Holding(usize),
    /// Registration alone reduces the sort's share in a fair pool.
    FairSpillers(usize),
}

#[rstest]
#[case::private_pool(MIB, None, PoolUsers::Private, 5000, 1, 250 * 1024)]
#[case::same_size_caller_pool(MIB, None, PoolUsers::Holding(0), 5000, 1, 250 * 1024)]
#[case::small_update(64 * MIB, None, PoolUsers::Holding(40 * MIB), 10, 1, 64 * 1024)]
#[case::budget_exceeds_free(16 * MIB, Some(8 * MIB), PoolUsers::Holding(13 * MIB), 64, 64, 64 * 1024)]
#[case::fair_pool_with_budget(16 * MIB, Some(2 * MIB), PoolUsers::FairSpillers(7), 40, 40, 256 * 1024)]
#[case::many_wide_rows_private_pool(MIB, None, PoolUsers::Private, 500, 8, 250 * 1024)]
#[case::many_wide_rows_caller_pool(MIB, None, PoolUsers::Holding(0), 500, 8, 250 * 1024)]
#[tokio::test]
async fn test_final_sort_fits_wide_rows(
    #[case] pool_size: usize,
    #[case] budget: Option<usize>,
    #[case] users: PoolUsers,
    #[case] rows: i32,
    #[case] wide_rows: i32,
    #[case] wide_bytes: usize,
) {
    let mut options = UpdateJoinOptions::default();
    let mut others = Vec::new();
    match users {
        PoolUsers::Private => {
            options = options.with_external_memory_pool_bytes(pool_size as u64);
        }
        PoolUsers::Holding(bytes) => {
            let runtime = bounded_runtime(pool_size, AMPLE_DISK);
            let other = MemoryConsumer::new("other").register(&runtime.memory_pool);
            other.try_grow(bytes).unwrap();
            others.push(other);
            options = options.with_runtime_env(runtime);
        }
        PoolUsers::FairSpillers(count) => {
            let pool: Arc<dyn MemoryPool> = Arc::new(FairSpillPool::new(pool_size));
            others.extend((0..count).map(|_| {
                MemoryConsumer::new("other")
                    .with_can_spill(true)
                    .register(&pool)
            }));
            let runtime = RuntimeEnvBuilder::new().with_memory_pool(pool);
            options = options.with_runtime_env(runtime.build_arc().unwrap());
        }
    }
    if let Some(bytes) = budget {
        options = options.with_external_memory_pool_bytes(bytes as u64);
    }
    update_wide_rows(options, rows, wide_rows, wide_bytes)
        .await
        .unwrap();
}

#[tokio::test]
async fn test_concurrent_updates_share_pool_with_budgets() {
    const UPDATES: usize = 3;
    let runtime = bounded_runtime(UPDATES * 4 * MIB, AMPLE_DISK);
    let options = UpdateJoinOptions::default()
        .with_runtime_env(runtime.clone())
        .with_external_memory_pool_bytes((4 * MIB) as u64);
    let updates =
        (0..UPDATES).map(|_| tokio::spawn(update_wide_rows(options.clone(), 64, 64, 64 * 1024)));
    for result in futures::future::join_all(updates).await {
        result.unwrap().unwrap();
    }
    assert_eq!(runtime.memory_pool.reserved(), 0);
    assert_eq!(runtime.disk_manager.used_disk_space(), 0);
}

#[test]
fn test_budgeted_pool_caps_and_rolls_back() {
    let shared: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(100));
    let budgeted: Arc<dyn MemoryPool> = Arc::new(BudgetedMemoryPool::new(shared.clone(), 60));
    let other = MemoryConsumer::new("other").register(&shared);
    let update = MemoryConsumer::new("update").register(&budgeted);

    update.try_grow(60).unwrap();
    let sort = MemoryConsumer::new("sort").register(&budgeted);
    let error = sort.try_grow(1).unwrap_err();
    assert!(
        matches!(error, DataFusionError::ResourcesExhausted(_)),
        "{error}"
    );
    assert!(error.to_string().contains("60 byte budget"), "{error}");
    assert_eq!(shared.reserved(), 60);

    update.free();
    other.try_grow(90).unwrap();
    let error = update.try_grow(20).unwrap_err();
    assert!(matches!(error, DataFusionError::ResourcesExhausted(_)));
    assert!(error.to_string().contains("update"), "{error}");
    assert_eq!((budgeted.reserved(), shared.reserved()), (0, 90));
    update.try_grow(10).unwrap();
    assert_eq!((budgeted.reserved(), shared.reserved()), (10, 100));
}

fn binary_row(key: i32, len: usize) -> RecordBatch {
    let payload = vec![key as u8; len];
    RecordBatch::try_from_iter([
        ("key", Arc::new(Int32Array::from(vec![key])) as ArrayRef),
        (
            "payload",
            Arc::new(LargeBinaryArray::from_iter_values([payload.as_slice()])) as ArrayRef,
        ),
    ])
    .unwrap()
}

#[tokio::test]
async fn test_hash_reservation_counts_array_structures() {
    const ROWS: usize = 8;
    const COLUMNS: usize = 64;
    let column = Arc::new(Int32Array::from_iter_values(0..ROWS as i32)) as ArrayRef;
    let names = std::iter::once("key".to_string()).chain((0..COLUMNS).map(|i| format!("v{i}")));
    let batch = RecordBatch::try_from_iter(names.map(|name| (name, column.clone()))).unwrap();

    let runtime = bounded_runtime(MIB, AMPLE_DISK);
    let prepared = prepare_rhs(
        reader(
            batch.schema(),
            (0..ROWS).map(|row| Ok(batch.slice(row, 1))).collect(),
        ),
        "key",
        &UpdateColumnsOptions::from(
            UpdateJoinOptions::default()
                .with_strategy(UpdateJoinStrategy::Hash)
                .with_runtime_env(runtime),
        ),
    )
    .await
    .unwrap();
    let PreparedRhs::InMemory(_, stats, Some(reservation)) = prepared else {
        panic!("a forced hash update must reserve its batches");
    };
    // Each sliced payload column has its own array and Arc header. Both the input
    // and the joiner's projection hold a reference to it.
    let per_column = size_of::<Int32Array>() + 2 * size_of::<usize>() + 2 * size_of::<ArrayRef>();
    assert!(reservation.size() >= stats.estimated_bytes_at_selection + ROWS * COLUMNS * per_column);
}

/// The hash build is queued behind another blocking task when the update is dropped.
#[test]
fn test_cancelled_hash_update_stays_reserved_until_worker_finishes() {
    let tokio_runtime = tokio::runtime::Builder::new_current_thread()
        .max_blocking_threads(1)
        .enable_all()
        .build()
        .unwrap();
    tokio_runtime.block_on(async {
        let dataset = runtime_test_dataset(binary_row(0, 16)).await;
        let runtime = bounded_runtime(2 * MIB, AMPLE_DISK);
        let update_batch = binary_row(0, 256 * 1024);
        let payload = Arc::downgrade(&update_batch["payload"]);
        let schema = update_batch.schema();

        let (worker_busy, wait_worker_busy) = tokio::sync::oneshot::channel();
        let (release_worker, worker_released) = std::sync::mpsc::channel::<()>();
        let mut batch = Some(update_batch);
        let mut occupy = Some((worker_busy, worker_released));
        let batches = std::iter::from_fn(move || {
            if let Some(batch) = batch.take() {
                return Some(Ok(batch));
            }
            if let Some((busy, released)) = occupy.take() {
                tokio::task::spawn_blocking(move || {
                    let _ = busy.send(());
                    let _ = released.recv();
                });
            }
            None
        });
        let mut fragment = dataset.get_fragment(0).unwrap();
        let mut update = Box::pin(
            fragment.update_columns_with_options(
                RecordBatchIterator::new(batches, schema),
                "key",
                "key",
                UpdateJoinOptions::default()
                    .with_strategy(UpdateJoinStrategy::Hash)
                    .with_runtime_env(runtime.clone()),
            ),
        );
        tokio::select! {
            biased;
            _ = &mut update => panic!("the update finished without its worker"),
            busy = wait_worker_busy => busy.unwrap(),
        }
        assert!(futures::poll!(&mut update).is_pending());

        drop(update);
        assert!(payload.upgrade().is_some());
        assert!(runtime.memory_pool.reserved() >= 256 * 1024);

        release_worker.send(()).unwrap();
        tokio::task::spawn_blocking(|| {}).await.unwrap();
        assert!(payload.upgrade().is_none());
        assert_eq!(runtime.memory_pool.reserved(), 0);
    });
}

/// The update is dropped while its reader is blocked and payloads are already spilled.
#[tokio::test]
async fn test_cancelled_sort_merge_update_releases_spill() {
    let dataset = runtime_test_dataset(binary_row(0, 16)).await;
    // This budget runs the external plan on a blocking thread with a 1 MiB payload stage limit.
    let runtime = bounded_runtime(8 * MIB, AMPLE_DISK);
    let (reader_blocked, wait_reader_blocked) = tokio::sync::oneshot::channel();
    let (release_reader, reader_released) = std::sync::mpsc::channel::<()>();
    let (extra_read, wait_extra_read) = tokio::sync::oneshot::channel();
    let batches = (0..5)
        .map(|key| Ok(binary_row(key, 256 * 1024)))
        .chain(std::iter::once_with(move || {
            let _ = reader_blocked.send(());
            let _ = reader_released.recv();
            Ok(binary_row(5, 16))
        }))
        .chain(std::iter::once_with(move || {
            let _ = extra_read.send(());
            Ok(binary_row(6, 16))
        }));
    let mut fragment = dataset.get_fragment(0).unwrap();
    let mut update = Box::pin(
        fragment.update_columns_with_options(
            RecordBatchIterator::new(batches, binary_row(0, 16).schema()),
            "key",
            "key",
            UpdateJoinOptions::default()
                .with_strategy(UpdateJoinStrategy::SortMerge)
                .with_runtime_env(runtime.clone()),
        ),
    );
    tokio::select! {
        biased;
        _ = &mut update => panic!("the update finished while its reader was blocked"),
        blocked = wait_reader_blocked => blocked.unwrap(),
    }
    assert!(runtime.disk_manager.used_disk_space() > 0);
    assert!(runtime.disk_manager.spilling_progress().active_files_count > 0);
    assert!(runtime.memory_pool.reserved() > 0);

    // Cancellation must free both resources while the reader is still blocked.
    drop(update);
    tokio::time::timeout(std::time::Duration::from_secs(10), async {
        while runtime.disk_manager.spilling_progress().active_files_count > 0
            || runtime.disk_manager.used_disk_space() > 0
            || runtime.memory_pool.reserved() > 0
        {
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("a cancelled update must release its spill files and reservations");
    release_reader.send(()).unwrap();
    // Wait for the iterator to drop the sender without requesting another batch.
    tokio::time::timeout(std::time::Duration::from_secs(10), wait_extra_read)
        .await
        .expect("the cancelled reader must be dropped")
        .expect_err("the cancelled update requested another batch");
}

#[rstest]
#[case::private_pool(UpdateJoinStrategy::SortMerge, 1, false, MIB)]
#[case::shared_pool(UpdateJoinStrategy::SortMerge, 1, true, MIB)]
#[case::hash_fallback(UpdateJoinStrategy::Auto, 16_384, true, MIB)]
#[case::parallel_eligible_pool(UpdateJoinStrategy::SortMerge, 1, false, 256 * MIB)]
#[tokio::test]
async fn test_narrow_update_leaves_room_to_sort_wide_fragment_keys(
    #[case] strategy: UpdateJoinStrategy,
    #[case] update_rows: usize,
    #[case] use_caller_runtime: bool,
    #[case] budget: usize,
) {
    // Force the fragment sort to spill while the join holds space for one distinct key.
    const WIDE_KEYS: u32 = 512;
    let wide = (0..WIDE_KEYS).rev().map(|index| {
        let mut key = vec![b'y'; 3500];
        key[1..5].copy_from_slice(&index.to_be_bytes());
        key
    });
    let batch = |keys: LargeBinaryArray, value: i32| {
        let values = Int32Array::from(vec![value; keys.len()]);
        RecordBatch::try_from_iter([
            ("key", Arc::new(keys) as ArrayRef),
            ("value", Arc::new(values) as ArrayRef),
        ])
        .unwrap()
    };
    // Match the last key in sort order so the join consumes the full fragment.
    let keys = LargeBinaryArray::from_iter_values(wide.chain([b"z".to_vec()]));
    let dataset = runtime_test_dataset(batch(keys, 5)).await;
    let keys = LargeBinaryArray::from_iter_values(std::iter::repeat_n(b"z", update_rows));
    let update = batch(keys, 100);
    let runtime = use_caller_runtime.then(|| bounded_runtime(budget, AMPLE_DISK));
    let mut options = UpdateJoinOptions::default()
        .with_strategy(strategy)
        .with_external_memory_pool_bytes(budget as u64);
    if let Some(runtime) = &runtime {
        options = options.with_runtime_env(runtime.clone());
    }
    let mut options = UpdateColumnsOptions::from(options);
    options.execution_options.target_partition = Some(6);
    let reported = Arc::new(Mutex::new(None));
    let metrics = reported.clone();
    options.execution_options.execution_stats_callback = Some(Arc::new(move |counts| {
        *metrics.lock().unwrap() = Some(counts.all_counts.clone());
    }));
    let result = update_columns_with_options(
        &mut dataset.get_fragment(0).unwrap(),
        reader(update.schema(), vec![Ok(update)]),
        "key",
        "key",
        options,
    )
    .await
    .unwrap();
    let counts = reported.lock().unwrap().take().unwrap();
    assert_eq!(counts["input_rows"], WIDE_KEYS as usize + 2);
    if budget == MIB {
        assert!(counts["update_join_join_pipeline_spilled_bytes"] > 0);
    }
    assert_eq!(counts["update_join_sort_partitions"], 1);
    assert_eq!(
        result.matched_offsets.iter().collect::<Vec<_>>(),
        [WIDE_KEYS]
    );
    if let Some(runtime) = runtime {
        assert_eq!(runtime.memory_pool.reserved(), 0);
        assert_eq!(runtime.disk_manager.used_disk_space(), 0);
    }
    let updated = FileFragment::new(Arc::new(dataset), result.fragment)
        .scan()
        .project(&["value"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let expected = std::iter::repeat_n(5, WIDE_KEYS as usize).chain([100]);
    assert_eq!(
        updated["value"].as_ref(),
        &Int32Array::from_iter_values(expected)
    );
}

#[tokio::test]
async fn test_wide_key_sort_merge_stays_within_budget() {
    const ROWS: i32 = 256;
    // The encoded keys exceed both the 128 KiB input cap and the stage limit.
    let batch = |ids: Vec<i32>, values: Vec<i32>| {
        let keys = StringArray::from_iter_values(ids.iter().map(|key| format!("{key:0>1900}")));
        RecordBatch::try_from_iter([
            ("key", Arc::new(keys) as ArrayRef),
            ("value", Arc::new(Int32Array::from(values)) as ArrayRef),
        ])
        .unwrap()
    };
    let dataset =
        runtime_test_dataset(batch((0..ROWS).rev().collect(), vec![-1; ROWS as usize])).await;
    let runtime = bounded_runtime(2 * MIB, AMPLE_DISK);
    let update = batch((0..ROWS).collect(), (0..ROWS).collect());
    let result = dataset
        .get_fragment(0)
        .unwrap()
        .update_columns_with_options(
            RecordBatchIterator::new([Ok(update.clone())], update.schema()),
            "key",
            "key",
            UpdateJoinOptions::default()
                .with_strategy(UpdateJoinStrategy::SortMerge)
                .with_external_memory_pool_bytes(MIB as u64)
                .with_runtime_env(runtime.clone()),
        )
        .await
        .unwrap();
    assert_eq!(result.matched_offsets.len(), ROWS as u64);
    let peak = PeakRecordingPool::from_pool(runtime.memory_pool.as_ref())
        .unwrap()
        .max_reserved();
    assert!(
        (1..=MIB).contains(&peak),
        "the update reserved {peak} bytes of its 1 MiB"
    );
    assert_eq!(runtime.memory_pool.reserved(), 0);
    assert_eq!(runtime.disk_manager.used_disk_space(), 0);
    let updated = FileFragment::new(Arc::new(dataset), result.fragment)
        .scan()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(
        updated["value"].as_ref(),
        &Int32Array::from_iter_values((0..ROWS).rev())
    );
}

#[rstest]
#[tokio::test]
async fn test_small_wide_slices_leave_room_for_sorts(
    #[values(UpdateJoinStrategy::Auto, UpdateJoinStrategy::SortMerge)] strategy: UpdateJoinStrategy,
) {
    const UPDATE_ROWS: usize = 905;
    let batch = |keys: Vec<i32>, offset: i32| {
        let columns = (0..64).map(|column| {
            let values = keys.iter().map(|key| key + column + offset);
            (
                format!("v{column}"),
                Arc::new(Int32Array::from_iter_values(values)) as ArrayRef,
            )
        });
        let key = Arc::new(Int32Array::from(keys.clone())) as ArrayRef;
        RecordBatch::try_from_iter(std::iter::once(("key".to_string(), key)).chain(columns))
            .unwrap()
    };
    let dataset = runtime_test_dataset(batch(vec![0, 452, 904, 905], -10_000)).await;
    let runtime = bounded_runtime(8 * MIB, AMPLE_DISK);
    let disk = runtime.disk_manager.clone();
    let update = batch((0..UPDATE_ROWS as i32).rev().collect(), 0);
    let schema = update.schema();
    let result = dataset
        .get_fragment(0)
        .unwrap()
        .update_columns_with_options(
            RecordBatchIterator::new(
                (0..UPDATE_ROWS).map(move |row| {
                    if row + 1 == UPDATE_ROWS {
                        // The shared buffers fit, but retaining all the slice structures does not.
                        assert!(disk.used_disk_space() > 0, "expected a payload spill");
                    }
                    Ok(update.slice(row, 1))
                }),
                schema,
            ),
            "key",
            "key",
            UpdateJoinOptions::default()
                .with_strategy(strategy)
                .with_runtime_env(runtime.clone()),
        )
        .await
        .unwrap();
    assert_eq!(
        result.matched_offsets.iter().collect::<Vec<_>>(),
        vec![0, 1, 2]
    );
    let updated = FileFragment::new(Arc::new(dataset), result.fragment)
        .scan()
        .try_into_batch()
        .await
        .unwrap();
    for col in 0..64 {
        let values = updated
            .column_by_name(&format!("v{col}"))
            .unwrap()
            .as_primitive::<Int32Type>();
        assert_eq!(
            values.values().as_ref(),
            &[col, 452 + col, 904 + col, 905 + col - 10_000]
        );
    }
    assert_eq!(runtime.memory_pool.reserved(), 0);
    assert_eq!(runtime.disk_manager.used_disk_space(), 0);
}

#[rstest]
#[case::single_batch(&[0], 1)]
#[case::unequal_batches(&[0, 256 * 1024], 1)]
#[case::largest_in_middle(&[0, 3000, 3000, 0], 50)]
#[tokio::test]
async fn test_join_stays_within_its_reservation(
    #[case] key_padding: &[usize],
    #[case] rows_per_batch: usize,
    #[values(false, true)] is_right_spilled: bool,
) {
    let batches = |value_name: &str| {
        key_padding
            .iter()
            .enumerate()
            .map(|(batch, &padding)| {
                let rows = batch * rows_per_batch..(batch + 1) * rows_per_batch;
                let suffix = "x".repeat(padding);
                let keys = rows.clone().map(|row| format!("{row:04}{suffix}"));
                RecordBatch::try_from_iter([
                    (
                        "key",
                        Arc::new(LargeBinaryArray::from_iter_values(keys)) as ArrayRef,
                    ),
                    (
                        value_name,
                        Arc::new(UInt64Array::from_iter_values(rows.map(|row| row as u64))) as _,
                    ),
                ])
                .unwrap()
            })
            .collect::<Vec<_>>()
    };
    let (left, right) = (batches("left"), batches("right"));
    let right = stream_from_batches(right[0].schema(), right);
    let (right, largest_buffered_bytes) = track_largest_buffered_bytes(right, "key").unwrap();
    // The unequal batches fit together, but charging twice for the larger one would fail.
    let runtime = bounded_runtime(MIB, AMPLE_DISK);
    let stage_limit = if is_right_spilled { 1 } else { usize::MAX };
    let (right, metrics) = materialize_stream(right, runtime.clone(), stage_limit, "test")
        .await
        .unwrap();
    assert_eq!(
        metrics.clone_inner().spill_count(),
        Some(usize::from(is_right_spilled))
    );

    let state = SessionStateBuilder::new()
        .with_runtime_env(runtime.clone())
        .build();
    let reserved = reserve_join(
        MemoryConsumer::new("join").register(&runtime.memory_pool),
        *largest_buffered_bytes.lock().unwrap(),
        right,
        is_right_spilled,
        &state,
    )
    .unwrap();
    let join_runtime = reserved.context.runtime_env();
    let key = || Arc::new(Column::new("key", 0)) as Arc<dyn PhysicalExpr>;
    let join = SortMergeJoinExec::try_new(
        Arc::new(OneShotExec::new(stream_from_batches(
            left[0].schema(),
            left,
        ))),
        Arc::new(OneShotExec::new(reserved.right)),
        vec![(key(), key())],
        None,
        JoinType::Inner,
        vec![SortOptions::default()],
        NullEquality::NullEqualsNull,
    )
    .unwrap();
    let mut joined = join.execute(0, reserved.context).unwrap();
    let mut rows = 0;
    while let Some(batch) = joined.try_next().await.unwrap() {
        assert_eq!(batch["left"].as_ref(), batch["right"].as_ref());
        rows += batch.num_rows();
    }
    assert_eq!(rows, key_padding.len() * rows_per_batch);

    let metrics = join.metrics().unwrap();
    assert_eq!(metrics.spill_count(), Some(0));
    let peak = metrics.sum_by_name("peak_mem_used").unwrap().as_usize();
    let bytes = reserved.reservation.size();
    assert_eq!(runtime.memory_pool.reserved(), bytes);
    if is_right_spilled {
        assert!(
            (bytes / 2 + 1..=bytes).contains(&peak),
            "the join used {peak} of {bytes} reserved bytes"
        );
    } else {
        assert_eq!(peak, bytes, "in-memory batches need no spill copy padding");
    }
    assert!(matches!(
        join_runtime.memory_pool.memory_limit(),
        MemoryLimit::Finite(limit) if limit == bytes
    ));
    assert!(Arc::ptr_eq(
        &join_runtime.cache_manager,
        &runtime.cache_manager
    ));
}

#[tokio::test]
async fn test_cancelled_isolated_update_finishes_spawned_cleanup() {
    // Model ObjectWriter's drop path, which spawns a multipart abort on the current runtime.
    struct SpawnCleanupOnDrop(Option<tokio::sync::oneshot::Sender<tokio::runtime::Id>>);
    impl Drop for SpawnCleanupOnDrop {
        fn drop(&mut self) {
            let cleaned = self.0.take().unwrap();
            tokio::runtime::Handle::current().spawn(async move {
                tokio::task::yield_now().await;
                let _ = cleaned.send(tokio::runtime::Handle::current().id());
            });
        }
    }

    let (started, is_started) = tokio::sync::oneshot::channel();
    let (cleaned, is_cleaned) = tokio::sync::oneshot::channel();
    let update = tokio::spawn(run_isolated(async move {
        let _writer = SpawnCleanupOnDrop(Some(cleaned));
        started.send(()).unwrap();
        std::future::pending::<Result<()>>().await
    }));
    is_started.await.unwrap();
    update.abort();
    let cleanup_runtime = tokio::time::timeout(std::time::Duration::from_secs(10), is_cleaned)
        .await
        .expect("cancellation must drop the pending update")
        .expect("the cleanup task must run");
    assert_eq!(cleanup_runtime, tokio::runtime::Handle::current().id());
}

#[rstest]
#[case::null(Arc::new(NullArray::new(1024)))]
#[case::dictionary_with_null_value(Arc::new(DictionaryArray::new(
    Int32Array::from(vec![0, 0]),
    Arc::new(Int32Array::from(vec![None])),
)))]
#[case::dictionary_with_null_key(Arc::new(DictionaryArray::new(
    Int32Array::from(vec![None, Some(0)]),
    Arc::new(Int32Array::from(vec![1])),
)))]
#[case::dictionary_with_all_valid_value_bitmap(Arc::new(DictionaryArray::new(
    Int32Array::from(vec![None, Some(0)]),
    Arc::new(Int32Array::from(vec![None, Some(1)]).slice(1, 1)),
)))]
#[case::primitive(Arc::new(Int32Array::from(vec![None, Some(1)])))]
#[tokio::test]
async fn test_hash_reservation_covers_allocated_null_masks(#[case] payload: ArrayRef) {
    let mask = payload.logical_nulls().unwrap();
    let mask_bytes = match payload.nulls() {
        Some(nulls) if nulls.buffer().ptr_eq(mask.buffer()) => 0,
        _ => mask.buffer().capacity(),
    };
    let keys = Arc::new(Int32Array::from_iter_values(0..payload.len() as i32)) as ArrayRef;
    // A second non-null payload keeps these rows eligible after skip_null filtering.
    let batch = RecordBatch::try_from_iter_with_nullable([
        ("key", keys.clone(), false),
        ("payload", payload, true),
        ("other", keys, false),
    ])
    .unwrap();
    let mut reserved = [0, 0];
    for (reserved, skip_null) in reserved.iter_mut().zip([false, true]) {
        let options = UpdateColumnsOptions {
            strategy: UpdateJoinStrategy::Hash,
            skip_null,
            runtime_env: Some(bounded_runtime(MIB, AMPLE_DISK)),
            ..Default::default()
        };
        let batches = vec![Ok(batch.clone())];
        let prepared = prepare_rhs(reader(batch.schema(), batches), "key", &options)
            .await
            .unwrap();
        let PreparedRhs::InMemory(_, _, Some(reservation)) = prepared else {
            panic!("a hash update must hold a reservation");
        };
        *reserved = reservation.size();
    }
    let handles = batch.num_columns() * size_of::<Option<NullBuffer>>();
    assert_eq!(reserved[1] - reserved[0], handles + mask_bytes);
}
