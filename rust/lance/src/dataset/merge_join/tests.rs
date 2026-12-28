// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashMap;
use std::sync::Mutex;

use arrow_array::types::{Int32Type, UInt64Type};
use arrow_array::{
    BinaryViewArray, FixedSizeListArray, Float32Array, Float64Array, Int32Array, Int64Array,
    ListArray, StringArray, StringViewArray, StructArray,
};
use arrow_buffer::OffsetBuffer;
use arrow_schema::{Field, Fields};
use datafusion::execution::memory_pool::MemoryConsumer;
use futures::TryStreamExt;
use lance_arrow::ARROW_EXT_NAME_KEY;
use lance_arrow::json::ARROW_JSON_EXT_NAME;
use lance_core::utils::tempfile::TempStrDir;
use lance_file::version::LanceFileVersion;
use lance_table::format::RowIdMeta;
use lance_table::rowids::{RowIdSequence, write_row_ids};
use rstest::rstest;

use super::*;
use crate::dataset::{WriteMode, WriteParams};

const MIB: u64 = 1024 * 1024;

fn make_reader(schema: SchemaRef, batches: Vec<RecordBatch>) -> Box<dyn RecordBatchReader + Send> {
    Box::new(RecordBatchIterator::new(
        batches.into_iter().map(Ok),
        schema,
    ))
}

fn strategy_options(strategy: MergeJoinStrategy) -> MergeJoinOptions {
    let mut opts = MergeJoinOptions::from_cgroup_limit(None);
    opts.strategy = strategy;
    opts
}

fn count_lance_data_files(dir: &str) -> usize {
    let data_dir = std::path::Path::new(dir).join("data");
    if !data_dir.exists() {
        return 0;
    }
    std::fs::read_dir(data_dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("lance"))
        .count()
}

#[test]
fn test_cgroup_pool_init_and_hash_limit_order() {
    const MIB: u64 = 1024 * 1024;
    assert_eq!(cgroup_default_pool_size(None), 256 * MIB);
    assert_eq!(cgroup_default_pool_size(Some(4096 * MIB)), 256 * MIB);
    assert_eq!(cgroup_default_pool_size(Some(512 * MIB)), 128 * MIB);
    assert_eq!(cgroup_default_pool_size(Some(64 * MIB)), 32 * MIB);

    // Verify `from_cgroup_limit(Some(512 MiB))` writes `134_217_728` into
    // `execution_options.mem_pool_size` so DataFusion's RuntimeEnv enforces it.
    if std::env::var_os("LANCE_MEM_POOL_SIZE").is_none() {
        let opts = MergeJoinOptions::from_cgroup_limit(Some(512 * MIB));
        assert_eq!(opts.execution_options.target_partition, Some(1));
        assert_eq!(opts.execution_options.mem_pool_size, Some(134_217_728));
        assert_eq!(opts.max_hash_bytes, 134_217_728);

        let session = new_session_context(&opts.execution_options);
        let pool = session.runtime_env().memory_pool.clone();
        let res = MemoryConsumer::new("verify-pool").register(&pool);
        assert!(res.try_grow(134_217_728).is_ok());
        assert!(res.try_grow(1).is_err());
        res.free();

        // When executed inside a live 512 MiB cgroup with LANCE_MEM_POOL_SIZE unset,
        // verify `resolve_default()` reads the real cgroup limit and enforces 134_217_728.
        if constrained_cgroup_limit_bytes(cgroup_memory_limit_bytes()) == Some(512 * MIB) {
            let live_opts = MergeJoinOptions::resolve_default();
            assert_eq!(live_opts.execution_options.target_partition, Some(1));
            assert_eq!(live_opts.execution_options.mem_pool_size, Some(134_217_728));
            assert_eq!(live_opts.max_hash_bytes, 134_217_728);
            let live_session = new_session_context(&live_opts.execution_options);
            let live_pool = live_session.runtime_env().memory_pool.clone();
            let live_res = MemoryConsumer::new("verify-live-512m-pool").register(&live_pool);
            assert!(live_res.try_grow(134_217_728).is_ok());
            assert!(live_res.try_grow(1).is_err());
            live_res.free();
        }
    }
}

#[rstest]
#[tokio::test]
async fn test_hash_vs_external_parity_matrix(
    #[values(MergeJoinStrategy::Hash, MergeJoinStrategy::SortMerge)] strategy: MergeJoinStrategy,
    #[values(
        LanceFileVersion::Legacy,
        LanceFileVersion::V2_0,
        LanceFileVersion::Stable
    )]
    version: LanceFileVersion,
    #[values(false, true)] enable_stable_row_ids: bool,
) {
    let dir = TempStrDir::default();
    let left_schema = Arc::new(ArrowSchema::new(vec![
        Field::new("key", DataType::Utf8, true),
        Field::new("x", DataType::Int32, false),
    ]));
    let b1 = RecordBatch::try_new(
        left_schema.clone(),
        vec![
            Arc::new(StringArray::from(vec![
                Some("k1"),
                Some("k2"),
                None,
                Some("k3"),
            ])),
            Arc::new(Int32Array::from(vec![10, 20, 30, 40])),
        ],
    )
    .unwrap();
    let b2 = RecordBatch::try_new(
        left_schema.clone(),
        vec![
            Arc::new(StringArray::from(vec![
                Some("k2"),
                Some("k4"),
                Some("k1"),
                None,
            ])),
            Arc::new(Int32Array::from(vec![50, 60, 70, 80])),
        ],
    )
    .unwrap();
    let write_params = WriteParams {
        mode: WriteMode::Append,
        data_storage_version: Some(version),
        max_rows_per_file: 4,
        max_rows_per_group: 4,
        enable_stable_row_ids,
        ..Default::default()
    };
    Dataset::write(
        make_reader(left_schema.clone(), vec![b1]),
        dir.as_ref(),
        Some(write_params.clone()),
    )
    .await
    .unwrap();
    Dataset::write(
        make_reader(left_schema, vec![b2]),
        dir.as_ref(),
        Some(write_params),
    )
    .await
    .unwrap();

    let mut ds = Dataset::open(dir.as_ref()).await.unwrap();
    // Delete one row in fragment 0 to exercise deletion restoration on all versions.
    ds.delete("x = 20").await.unwrap();
    let pre_merge_version = ds.version().version;

    let right_schema = Arc::new(ArrowSchema::new(vec![
        Field::new("rkey", DataType::Utf8, true),
        Field::new("tag", DataType::Utf8, true),
    ]));
    let rb1 = RecordBatch::try_new(
        right_schema.clone(),
        vec![
            Arc::new(StringArray::from(vec![Some("k2"), None])),
            Arc::new(StringArray::from(vec![Some("two"), Some("null_hit")])),
        ],
    )
    .unwrap();
    let rb2 = RecordBatch::try_new(
        right_schema.clone(),
        vec![
            Arc::new(StringArray::from(vec![Some("k1"), Some("k99")])),
            Arc::new(StringArray::from(vec![Some("one"), Some("unused")])),
        ],
    )
    .unwrap();

    merge_dataset_with_options(
        &mut ds,
        make_reader(right_schema, vec![rb1, rb2]),
        "key",
        "rkey",
        strategy_options(strategy),
    )
    .await
    .unwrap();
    ds.validate().await.unwrap();
    assert_eq!(ds.version().version, pre_merge_version + 1);

    let actual = ds.scan().try_into_batch().await.unwrap();
    assert_eq!(
        actual["x"].as_primitive::<Int32Type>(),
        &Int32Array::from(vec![10, 30, 40, 50, 60, 70, 80])
    );
    assert_eq!(
        actual["tag"].as_string::<i32>(),
        &StringArray::from(vec![
            Some("one"),
            Some("null_hit"),
            None,
            Some("two"),
            None,
            Some("one"),
            Some("null_hit"),
        ])
    );

    // Historical version checkout remains untouched.
    let prev = ds.checkout_version(pre_merge_version).await.unwrap();
    assert!(prev.schema().field("tag").is_none());
    let prev_batch = prev.scan().try_into_batch().await.unwrap();
    assert_eq!(prev_batch.num_rows(), 7);
}

#[rstest]
#[tokio::test]
async fn test_float_signed_zero_and_nan_bit_patterns_parity(
    #[values(MergeJoinStrategy::Hash, MergeJoinStrategy::SortMerge)] strategy: MergeJoinStrategy,
) {
    let nan_a = f64::from_bits(0x7ff8_0000_0000_0001);
    let nan_b = f64::from_bits(0x7ff8_0000_0000_0002);
    let left_schema = Arc::new(ArrowSchema::new(vec![Field::new(
        "k",
        DataType::Float64,
        true,
    )]));
    let left = RecordBatch::try_new(
        left_schema.clone(),
        vec![Arc::new(Float64Array::from(vec![
            Some(-0.0),
            Some(0.0),
            Some(nan_a),
            Some(nan_b),
            None,
        ]))],
    )
    .unwrap();

    let dir = TempStrDir::default();
    let mut ds = Dataset::write(make_reader(left_schema, vec![left]), dir.as_ref(), None)
        .await
        .unwrap();

    let right_schema = Arc::new(ArrowSchema::new(vec![
        Field::new("rk", DataType::Float64, true),
        Field::new("v", DataType::Utf8, true),
    ]));
    // Distinct signed zeros and distinct NaN bit patterns are all distinct keys under
    // Arrow 59.3.3 `RowConverter`; leave -0.0 out of RHS to prove +0.0 does not match -0.0.
    let right = RecordBatch::try_new(
        right_schema.clone(),
        vec![
            Arc::new(Float64Array::from(vec![
                Some(0.0),
                Some(nan_a),
                Some(nan_b),
                None,
            ])),
            Arc::new(StringArray::from(vec![
                Some("pos_zero"),
                Some("nan_a"),
                Some("nan_b"),
                Some("null"),
            ])),
        ],
    )
    .unwrap();

    merge_dataset_with_options(
        &mut ds,
        make_reader(right_schema.clone(), vec![right]),
        "k",
        "rk",
        strategy_options(strategy),
    )
    .await
    .unwrap();

    let actual = ds.scan().try_into_batch().await.unwrap();
    assert_eq!(
        actual["v"].as_string::<i32>(),
        &StringArray::from(vec![
            None,
            Some("pos_zero"),
            Some("nan_a"),
            Some("nan_b"),
            Some("null"),
        ])
    );

    // Identical NaN bit pattern must be rejected as a duplicate RHS key in both strategies.
    let dup_schema = Arc::new(ArrowSchema::new(vec![
        Field::new("rk", DataType::Float64, true),
        Field::new("v2", DataType::Utf8, true),
    ]));
    let dup_right = RecordBatch::try_new(
        dup_schema.clone(),
        vec![
            Arc::new(Float64Array::from(vec![Some(nan_a), Some(nan_a)])),
            Arc::new(StringArray::from(vec![Some("a"), Some("b")])),
        ],
    )
    .unwrap();
    let err = merge_dataset_with_options(
        &mut ds,
        make_reader(dup_schema, vec![dup_right]),
        "k",
        "rk",
        strategy_options(strategy),
    )
    .await
    .unwrap_err();
    assert!(matches!(err, Error::InvalidInput { .. }), "{err:?}");
    assert!(
        err.to_string()
            .contains("Duplicate right-side join key in column 'rk':"),
        "{err}"
    );
}

#[rstest]
#[case::hash_dup_int(MergeJoinStrategy::Hash, Some(1), false)]
#[case::ext_dup_int(MergeJoinStrategy::SortMerge, Some(1), false)]
#[case::ext_dup_unmatched(MergeJoinStrategy::SortMerge, Some(999), false)]
#[case::ext_dup_null(MergeJoinStrategy::SortMerge, None, false)]
#[case::ext_dup_empty_dataset(MergeJoinStrategy::SortMerge, Some(7), true)]
#[tokio::test]
async fn test_duplicate_rhs_keys_rejected_before_mutation(
    #[case] strategy: MergeJoinStrategy,
    #[case] dup_key: Option<i32>,
    #[case] empty_dataset: bool,
) {
    let dir = TempStrDir::default();
    let left_schema = Arc::new(ArrowSchema::new(vec![Field::new(
        "id",
        DataType::Int32,
        true,
    )]));
    let init_batches = if empty_dataset {
        vec![]
    } else {
        vec![
            RecordBatch::try_new(
                left_schema.clone(),
                vec![Arc::new(Int32Array::from(vec![Some(1), Some(2), None]))],
            )
            .unwrap(),
        ]
    };
    let mut ds = Dataset::write(make_reader(left_schema, init_batches), dir.as_ref(), None)
        .await
        .unwrap();
    let initial_version = ds.version().version;
    let initial_files = count_lance_data_files(dir.as_ref());

    let right_schema = Arc::new(ArrowSchema::new(vec![
        Field::new("right_id", DataType::Int32, true),
        Field::new("val", DataType::Int32, true),
    ]));
    let b1 = RecordBatch::try_new(
        right_schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![dup_key])),
            Arc::new(Int32Array::from(vec![10])),
        ],
    )
    .unwrap();
    let b2 = RecordBatch::try_new(
        right_schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![dup_key])),
            Arc::new(Int32Array::from(vec![20])),
        ],
    )
    .unwrap();

    let mut opts = strategy_options(strategy);
    let session = new_session_context(&opts.execution_options);
    opts.session_context = Some(session.clone());

    let err = merge_dataset_with_options(
        &mut ds,
        make_reader(right_schema, vec![b1, b2]),
        "id",
        "right_id",
        opts,
    )
    .await
    .unwrap_err();
    assert!(matches!(err, Error::InvalidInput { .. }), "{err:?}");
    let expected_key = dup_key.map_or_else(|| "NULL".to_string(), |k| k.to_string());
    assert!(
        err.to_string().contains(&format!(
            "Duplicate right-side join key in column 'right_id': {expected_key} "
        )),
        "{err}"
    );
    assert_eq!(ds.version().version, initial_version);
    assert_eq!(count_lance_data_files(dir.as_ref()), initial_files);
    let progress = session.runtime_env().disk_manager.spilling_progress();
    assert_eq!(progress.active_files_count, 0);
    assert_eq!(progress.current_bytes, 0);
}

#[rstest]
#[tokio::test]
async fn test_empty_dataset_preserves_schema_evolution_and_empty_rhs_error(
    #[values(MergeJoinStrategy::Hash, MergeJoinStrategy::SortMerge)] strategy: MergeJoinStrategy,
) {
    let dir = TempStrDir::default();
    let left_schema = Arc::new(ArrowSchema::new(vec![Field::new(
        "id",
        DataType::Int32,
        false,
    )]));
    let mut ds = Dataset::write(make_reader(left_schema, vec![]), dir.as_ref(), None)
        .await
        .unwrap();
    assert!(ds.fragments().is_empty());

    // Empty RHS (0 batches) returns "HashJoiner: No data".
    let right_schema = Arc::new(ArrowSchema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new("extra", DataType::Utf8, true),
    ]));
    let err = merge_dataset_with_options(
        &mut ds,
        make_reader(right_schema.clone(), vec![]),
        "id",
        "id",
        strategy_options(strategy),
    )
    .await
    .unwrap_err();
    assert!(err.to_string().contains("HashJoiner: No data"), "{err}");

    // Zero-fragment dataset with mismatched key type still succeeds (preserving existing contract).
    let right_batch = RecordBatch::try_new(
        right_schema.clone(),
        vec![
            Arc::new(StringArray::from(vec!["a", "b"])),
            Arc::new(StringArray::from(vec!["x", "y"])),
        ],
    )
    .unwrap();
    merge_dataset_with_options(
        &mut ds,
        make_reader(right_schema, vec![right_batch]),
        "id",
        "id",
        strategy_options(strategy),
    )
    .await
    .unwrap();
    assert!(ds.schema().field("extra").is_some());
    assert_eq!(ds.version().version, 2);
}

#[rstest]
#[tokio::test]
async fn test_row_id_row_addr_and_reordered_fragments(
    #[values(MergeJoinStrategy::Hash, MergeJoinStrategy::SortMerge)] strategy: MergeJoinStrategy,
) {
    let dir = TempStrDir::default();
    let schema = Arc::new(ArrowSchema::new(vec![Field::new(
        "v",
        DataType::Int32,
        false,
    )]));
    let params = WriteParams {
        mode: WriteMode::Append,
        max_rows_per_file: 3,
        enable_stable_row_ids: true,
        ..Default::default()
    };
    let mut ds = Dataset::write(
        make_reader(
            schema.clone(),
            vec![
                RecordBatch::try_new(
                    schema.clone(),
                    vec![Arc::new(Int32Array::from(vec![10, 20, 30, 40, 50, 60]))],
                )
                .unwrap(),
            ],
        ),
        dir.as_ref(),
        Some(params),
    )
    .await
    .unwrap();

    // Assign non-monotonic stable row IDs to fragment 0 so `_rowid != _rowaddr`.
    let mut manifest = ds.manifest.as_ref().clone();
    let mut frags = (*manifest.fragments).clone();
    assert_eq!(frags.len(), 2);
    let seq = RowIdSequence::from([500u64, 100, 300].as_slice());
    frags[0].row_id_meta = Some(RowIdMeta::Inline(write_row_ids(&seq).into()));
    // Reverse fragment order in manifest view to test non-ascending manifest ordering.
    frags.reverse();
    manifest.fragments = Arc::new(frags);
    let ds_reordered = ds.with_manifest_view(Arc::new(manifest));

    let scanned = ds_reordered
        .scan()
        .with_row_id()
        .with_row_address()
        .try_into_batch()
        .await
        .unwrap();
    let rids = scanned[ROW_ID].as_primitive::<UInt64Type>();
    let vs = scanned["v"].as_primitive::<Int32Type>();
    // Join using `right_on == ROW_ID` to ensure `validate_writable` does not reject `right_on`.
    let right_schema = Arc::new(ArrowSchema::new(vec![
        Field::new(ROW_ID, DataType::UInt64, false),
        Field::new("v_plus_1", DataType::Int32, false),
    ]));
    let right_batch = RecordBatch::try_new(
        right_schema.clone(),
        vec![
            Arc::new(UInt64Array::from_iter_values(
                rids.values().iter().rev().copied(),
            )),
            Arc::new(Int32Array::from_iter_values(
                vs.values().iter().rev().map(|v| v + 1),
            )),
        ],
    )
    .unwrap();

    let original_frag_ids: Vec<u64> = ds_reordered
        .get_fragments()
        .iter()
        .map(|f| f.id() as u64)
        .collect();
    let (updated_frags, _new_schema) = merge_fragments_with_options(
        MergeTarget::Dataset(&ds_reordered),
        &ds_reordered.get_fragments(),
        make_reader(right_schema, vec![right_batch]),
        ROW_ID,
        ROW_ID,
        strategy_options(strategy),
    )
    .await
    .unwrap();
    // Verify original manifest fragment order was preserved.
    let returned_frag_ids: Vec<u64> = updated_frags.iter().map(|f| f.id).collect();
    assert_eq!(returned_frag_ids, original_frag_ids);

    // Also test normal Dataset::merge on ROW_ADDR with `right_on == ROW_ADDR`.
    let scanned_normal = ds.scan().with_row_address().try_into_batch().await.unwrap();
    let addrs = scanned_normal[ROW_ADDR].as_primitive::<UInt64Type>();
    let vs = scanned_normal["v"].as_primitive::<Int32Type>();
    let right_addr_schema = Arc::new(ArrowSchema::new(vec![
        Field::new(ROW_ADDR, DataType::UInt64, false),
        Field::new("v_times_2", DataType::Int32, false),
    ]));
    let right_addr = RecordBatch::try_new(
        right_addr_schema.clone(),
        vec![
            Arc::new(UInt64Array::from_iter_values(
                addrs.values().iter().rev().copied(),
            )),
            Arc::new(Int32Array::from_iter_values(
                vs.values().iter().rev().map(|v| v * 2),
            )),
        ],
    )
    .unwrap();
    merge_dataset_with_options(
        &mut ds,
        make_reader(right_addr_schema, vec![right_addr]),
        ROW_ADDR,
        ROW_ADDR,
        strategy_options(strategy),
    )
    .await
    .unwrap();
    let out = ds.scan().try_into_batch().await.unwrap();
    assert_eq!(
        out["v_times_2"].as_primitive::<Int32Type>(),
        &Int32Array::from(vec![20, 40, 60, 80, 100, 120])
    );
}

#[rstest]
#[tokio::test]
async fn test_types_views_nested_json_and_drop_columns(
    #[values(MergeJoinStrategy::Hash, MergeJoinStrategy::SortMerge)] strategy: MergeJoinStrategy,
) {
    let dir = TempStrDir::default();
    let schema = Arc::new(ArrowSchema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("drop_me", DataType::Int32, true),
    ]));
    let mut ds = Dataset::write(
        make_reader(
            schema.clone(),
            vec![
                RecordBatch::try_new(
                    schema,
                    vec![
                        Arc::new(Int64Array::from(vec![1, 2, 3])),
                        Arc::new(Int32Array::from(vec![Some(10), None, Some(30)])),
                    ],
                )
                .unwrap(),
            ],
        ),
        dir.as_ref(),
        None,
    )
    .await
    .unwrap();
    ds.drop_columns(&["drop_me"]).await.unwrap();
    let max_fid_before = ds.manifest.max_field_id();

    let mut json_meta = HashMap::new();
    json_meta.insert(
        ARROW_EXT_NAME_KEY.to_string(),
        ARROW_JSON_EXT_NAME.to_string(),
    );
    let struct_fields = Fields::from(vec![Field::new("a", DataType::Int32, true)]);
    let right_schema = Arc::new(ArrowSchema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("lb", DataType::LargeBinary, true),
        Field::new("uv", DataType::Utf8View, true),
        Field::new("bv", DataType::BinaryView, true),
        Field::new("st", DataType::Struct(struct_fields.clone()), true),
        Field::new(
            "ls",
            DataType::List(Arc::new(Field::new("item", DataType::Int32, true))),
            true,
        ),
        Field::new("js", DataType::Utf8, true).with_metadata(json_meta),
    ]));
    let list_arr = ListArray::new(
        Arc::new(Field::new("item", DataType::Int32, true)),
        OffsetBuffer::new(vec![0, 2, 2].into()),
        Arc::new(Int32Array::from(vec![7, 8])),
        None,
    );
    let struct_arr = StructArray::try_new(
        struct_fields,
        vec![Arc::new(Int32Array::from(vec![Some(42), None]))],
        None,
    )
    .unwrap();
    let right = RecordBatch::try_new(
        right_schema.clone(),
        vec![
            Arc::new(Int64Array::from(vec![3, 1])),
            Arc::new(LargeBinaryArray::from(vec![
                Some(b"three".as_slice()),
                Some(b"one".as_slice()),
            ])),
            Arc::new(StringViewArray::from(vec![Some("sv3"), Some("sv1")])),
            Arc::new(BinaryViewArray::from(vec![
                Some(b"bv3".as_slice()),
                Some(b"bv1".as_slice()),
            ])),
            Arc::new(struct_arr),
            Arc::new(list_arr),
            Arc::new(StringArray::from(vec![r#"{"k":3}"#, r#"{"k":1}"#])),
        ],
    )
    .unwrap();

    merge_dataset_with_options(
        &mut ds,
        make_reader(right_schema, vec![right]),
        "id",
        "id",
        strategy_options(strategy),
    )
    .await
    .unwrap();
    ds.validate().await.unwrap();
    assert!(ds.schema().field("lb").unwrap().id > max_fid_before);

    let actual = ds.scan().try_into_batch().await.unwrap();
    let lb = actual["lb"].as_binary::<i64>();
    assert_eq!(lb.value(0), b"one");
    assert!(lb.is_null(1));
    assert_eq!(lb.value(2), b"three");
    assert_eq!(actual["js"].as_string::<i32>().value(0), r#"{"k":1}"#);
    assert!(actual["js"].as_string::<i32>().is_null(1));
    assert_eq!(actual["js"].as_string::<i32>().value(2), r#"{"k":3}"#);
}

#[rstest]
#[tokio::test]
async fn test_v2_0_vs_v2_1_nullable_struct_validation(
    #[values(MergeJoinStrategy::Hash, MergeJoinStrategy::SortMerge)] strategy: MergeJoinStrategy,
    #[values(LanceFileVersion::V2_0, LanceFileVersion::V2_1)] version: LanceFileVersion,
) {
    let dir = TempStrDir::default();
    let left_schema = Arc::new(ArrowSchema::new(vec![Field::new(
        "id",
        DataType::Int32,
        false,
    )]));
    let mut ds = Dataset::write(
        make_reader(
            left_schema.clone(),
            vec![
                RecordBatch::try_new(left_schema, vec![Arc::new(Int32Array::from(vec![1, 2]))])
                    .unwrap(),
            ],
        ),
        dir.as_ref(),
        Some(WriteParams {
            data_storage_version: Some(version),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let struct_fields = Fields::from(vec![Field::new("a", DataType::Int32, true)]);
    let right_schema = Arc::new(ArrowSchema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("st", DataType::Struct(struct_fields.clone()), true),
    ]));
    let right = RecordBatch::try_new(
        right_schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![1])),
            Arc::new(
                StructArray::try_new(
                    struct_fields,
                    vec![Arc::new(Int32Array::from(vec![Some(10)]))],
                    None,
                )
                .unwrap(),
            ),
        ],
    )
    .unwrap();

    let res = merge_dataset_with_options(
        &mut ds,
        make_reader(right_schema, vec![right]),
        "id",
        "id",
        strategy_options(strategy),
    )
    .await;
    if version == LanceFileVersion::V2_0 {
        assert!(res.is_err(), "V2.0 must reject nullable struct nulls");
    } else {
        res.unwrap();
        ds.validate().await.unwrap();
    }
}

#[rstest]
#[tokio::test]
async fn test_v2_partially_deleted_wide_fixed_size_list_trailing_and_middle(
    #[values(MergeJoinStrategy::Hash, MergeJoinStrategy::SortMerge)] strategy: MergeJoinStrategy,
) {
    // 1 live row + 255 trailing deleted rows (and a second fragment with 1 live + 100
    // middle deleted + 1 live) merging a nullable FixedSizeList<Float32, 8192> (32 KiB/row,
    // which uses `BlankPlan::Take` in V2!) under a tight output budget so trailing & middle
    // deletions MUST be split into bounded blank-only chunks before allocation.
    const DIM: i32 = 8192;
    let dir = TempStrDir::default();
    let left_schema = Arc::new(ArrowSchema::new(vec![Field::new(
        "id",
        DataType::Int32,
        false,
    )]));
    let b1 = RecordBatch::try_new(
        left_schema.clone(),
        vec![Arc::new(Int32Array::from_iter_values(0..256))],
    )
    .unwrap();
    let b2 = RecordBatch::try_new(
        left_schema.clone(),
        vec![Arc::new(Int32Array::from_iter_values(1000..1102))],
    )
    .unwrap();
    let params = WriteParams {
        mode: WriteMode::Append,
        max_rows_per_file: 256,
        ..Default::default()
    };
    Dataset::write(
        make_reader(left_schema.clone(), vec![b1]),
        dir.as_ref(),
        Some(params.clone()),
    )
    .await
    .unwrap();
    Dataset::write(
        make_reader(left_schema, vec![b2]),
        dir.as_ref(),
        Some(params),
    )
    .await
    .unwrap();

    let mut ds = Dataset::open(dir.as_ref()).await.unwrap();
    // Fragment 0: keep row 0, delete trailing rows 1..=255.
    // Fragment 1: keep row 1000 and 1101, delete middle rows 1001..=1100.
    ds.delete("(id >= 1 AND id <= 255) OR (id >= 1001 AND id <= 1100)")
        .await
        .unwrap();
    assert_eq!(ds.count_rows(None).await.unwrap(), 3);

    let fsl_field = Arc::new(Field::new("item", DataType::Float32, true));
    let right_schema = Arc::new(ArrowSchema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("vec", DataType::FixedSizeList(fsl_field.clone(), DIM), true),
    ]));
    let make_vec = |val: f32| -> ArrayRef {
        let values = Float32Array::from_iter_values(std::iter::repeat_n(val, DIM as usize));
        Arc::new(
            FixedSizeListArray::try_new(fsl_field.clone(), DIM, Arc::new(values), None).unwrap(),
        )
    };
    let b_r1 = RecordBatch::try_new(
        right_schema.clone(),
        vec![Arc::new(Int32Array::from(vec![0])), make_vec(1.5)],
    )
    .unwrap();
    let b_r2 = RecordBatch::try_new(
        right_schema.clone(),
        vec![Arc::new(Int32Array::from(vec![1000])), make_vec(2.5)],
    )
    .unwrap();
    let b_r3 = RecordBatch::try_new(
        right_schema.clone(),
        vec![Arc::new(Int32Array::from(vec![1101])), make_vec(3.5)],
    )
    .unwrap();

    // Pool = 1 MiB -> output_batch_budget = 128 KiB -> max_blank_rows = 4 (splitting the 255
    // trailing deletions into 64 bounded chunks instead of 1 single 8 MiB batch!).
    let mut opts = strategy_options(strategy);
    opts.execution_options.mem_pool_size = Some(1024 * 1024);
    merge_dataset_with_options(
        &mut ds,
        make_reader(right_schema, vec![b_r1, b_r2, b_r3]),
        "id",
        "id",
        opts,
    )
    .await
    .unwrap();
    ds.validate().await.unwrap();

    let actual = ds.scan().try_into_batch().await.unwrap();
    assert_eq!(actual.num_rows(), 3);
    let vecs = actual["vec"].as_fixed_size_list();
    assert_eq!(
        vecs.value(0)
            .as_primitive::<arrow_array::types::Float32Type>()
            .value(0),
        1.5
    );
    assert_eq!(
        vecs.value(1)
            .as_primitive::<arrow_array::types::Float32Type>()
            .value(0),
        2.5
    );
    assert_eq!(
        vecs.value(2)
            .as_primitive::<arrow_array::types::Float32Type>()
            .value(0),
        3.5
    );
}

#[rstest]
#[tokio::test]
async fn test_legacy_v1_partial_deletion_oversized_and_full_deletion_error(
    #[values(MergeJoinStrategy::Hash, MergeJoinStrategy::SortMerge)] strategy: MergeJoinStrategy,
) {
    let dir = TempStrDir::default();
    let left_schema = Arc::new(ArrowSchema::new(vec![Field::new(
        "id",
        DataType::Int32,
        false,
    )]));
    let mut ds = Dataset::write(
        make_reader(
            left_schema.clone(),
            vec![
                RecordBatch::try_new(
                    left_schema,
                    vec![Arc::new(Int32Array::from_iter_values(0..32))],
                )
                .unwrap(),
            ],
        ),
        dir.as_ref(),
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::Legacy),
            max_rows_per_group: 16,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    // Row group 0 (0..16): 1 live row (0) + 15 deleted rows (1..16).
    // Row group 1 (16..32): all live.
    ds.delete("id >= 1 AND id < 16").await.unwrap();
    let initial_files = count_lance_data_files(dir.as_ref());

    // Row 0 has a 128 KiB payload -> 16 restored rows in V1 = 2 MiB > 1 MiB pool -> reject
    // BEFORE allocating!
    let right_schema = Arc::new(ArrowSchema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("payload", DataType::LargeBinary, true),
    ]));
    let big = vec![7u8; 128 * 1024];
    let right = RecordBatch::try_new(
        right_schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![0])),
            Arc::new(LargeBinaryArray::from(vec![Some(big.as_slice())])),
        ],
    )
    .unwrap();
    let mut opts = strategy_options(strategy);
    opts.execution_options.mem_pool_size = Some(1024 * 1024);
    let err = merge_dataset_with_options(
        &mut ds,
        make_reader(right_schema.clone(), vec![right]),
        "id",
        "id",
        opts,
    )
    .await
    .unwrap_err();
    assert!(matches!(err, Error::NotSupported { .. }), "{err:?}");
    assert!(
        err.to_string()
            .contains("Legacy V1 merge row group requires"),
        "{err}"
    );
    assert_eq!(count_lance_data_files(dir.as_ref()), initial_files);

    // Now delete row 0 as well so row group 0 is fully deleted -> preserves existing V1
    // compaction error message.
    ds.delete("id = 0").await.unwrap();
    let small_right = RecordBatch::try_new(
        right_schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![16])),
            Arc::new(LargeBinaryArray::from(vec![Some(b"ok".as_slice())])),
        ],
    )
    .unwrap();
    let err = merge_dataset_with_options(
        &mut ds,
        make_reader(right_schema, vec![small_right]),
        "id",
        "id",
        strategy_options(strategy),
    )
    .await
    .unwrap_err();
    assert!(
        err.to_string().contains("missing too many rows in merge"),
        "{err}"
    );
}

#[tokio::test]
async fn test_forced_external_multi_spill_runs_duplicate_left_keys_and_oversized_row() {
    const MIB: u64 = 1024 * 1024;
    let dir = TempStrDir::default();
    let left_schema = Arc::new(ArrowSchema::new(vec![
        Field::new("key", DataType::Int64, false),
        Field::new("seq", DataType::Int32, false),
    ]));
    // 64 left rows across 4 fragments with repeated keys (each key 0..16 matched 4 times!)
    // plus key 100 matched once with a single row larger than `wide_sort_output_budget`.
    let mut keys = Vec::new();
    let mut seqs = Vec::new();
    for rep in 0..4 {
        for k in 0..16i64 {
            keys.push(k);
            seqs.push(rep * 100 + k as i32);
        }
    }
    keys.push(100);
    seqs.push(9999);
    let left_batch = RecordBatch::try_new(
        left_schema.clone(),
        vec![
            Arc::new(Int64Array::from(keys.clone())),
            Arc::new(Int32Array::from(seqs)),
        ],
    )
    .unwrap();
    let mut ds = Dataset::write(
        make_reader(left_schema, vec![left_batch]),
        dir.as_ref(),
        Some(WriteParams {
            max_rows_per_file: 16,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert!(ds.fragments().len() >= 4);

    // Pool = 4 MiB -> materialization_memory_limit = 512 KiB, wide_sort_output_budget = 256 KiB.
    // Keys 0..16 each have 192 KiB payload (64 matched copies = 12 MiB >> 4 MiB pool, forcing
    // multiple final-sort spill runs!). Key 100 has a 320 KiB payload (> 256 KiB
    // wide_sort_output_budget, <= 512 KiB materialization_memory_limit) to verify
    // `HardCapBatchSizeExec` single-row pass-through.
    let right_schema = Arc::new(ArrowSchema::new(vec![
        Field::new("key", DataType::Int64, false),
        Field::new("blob", DataType::LargeBinary, true),
    ]));
    let mut right_batches = Vec::new();
    for k in (0..16i64).rev() {
        let payload = vec![(k as u8).wrapping_add(1); 192 * 1024];
        right_batches.push(
            RecordBatch::try_new(
                right_schema.clone(),
                vec![
                    Arc::new(Int64Array::from(vec![k])),
                    Arc::new(LargeBinaryArray::from(vec![Some(payload.as_slice())])),
                ],
            )
            .unwrap(),
        );
    }
    let oversized_single = vec![0xAAu8; 320 * 1024];
    right_batches.push(
        RecordBatch::try_new(
            right_schema.clone(),
            vec![
                Arc::new(Int64Array::from(vec![100])),
                Arc::new(LargeBinaryArray::from(vec![Some(
                    oversized_single.as_slice(),
                )])),
            ],
        )
        .unwrap(),
    );

    let metrics = Arc::new(Mutex::new(HashMap::<String, usize>::new()));
    let metrics_cb = metrics.clone();
    let execution_options = LanceExecutionOptions {
        use_spilling: true,
        mem_pool_size: Some(4 * MIB),
        max_temp_directory_size: Some(256 * MIB),
        batch_size: Some(EXECUTION_BATCH_SIZE),
        target_partition: Some(1),
        execution_stats_callback: Some(Arc::new(move |counts| {
            let mut guard = metrics_cb.lock().unwrap();
            for (k, v) in &counts.all_counts {
                *guard.entry(k.clone()).or_default() += *v;
            }
        })),
        skip_logging: true,
    };
    let session = new_session_context(&execution_options);
    let opts = MergeJoinOptions {
        execution_options,
        strategy: MergeJoinStrategy::SortMerge,
        max_hash_bytes: 0,
        execution_batch_size: EXECUTION_BATCH_SIZE,
        sort_spill_reservation_bytes: None,
        session_context: Some(session.clone()),
    };

    merge_dataset_with_options(
        &mut ds,
        make_reader(right_schema, right_batches),
        "key",
        "key",
        opts,
    )
    .await
    .unwrap();
    ds.validate().await.unwrap();

    {
        let recorded = metrics.lock().unwrap();
        let patch_sort_spills = recorded
            .get("merge_join_patch_sort_spill_count")
            .copied()
            .unwrap_or(0);
        assert!(
            patch_sort_spills > 1,
            "expected multiple final-sort spill runs, got {patch_sort_spills}; metrics={recorded:?}"
        );
        assert!(
            recorded
                .get("merge_join_rhs_payload_materialization_spilled_bytes")
                .copied()
                .unwrap_or(0)
                > 0
        );
        assert_eq!(
            recorded.get("merge_join_wide_sort_batch_size").copied(),
            Some(1)
        );
    }

    // Verify all spill files were cleaned up.
    let progress = session.runtime_env().disk_manager.spilling_progress();
    assert_eq!(progress.active_files_count, 0);
    assert_eq!(progress.current_bytes, 0);

    // Verify complete bit-for-bit output parity.
    let out_batches = ds
        .scan()
        .try_into_stream()
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    let mut seen_rows = 0usize;
    for batch in out_batches {
        let k_arr = batch["key"].as_primitive::<arrow_array::types::Int64Type>();
        let b_arr = batch["blob"].as_binary::<i64>();
        for i in 0..batch.num_rows() {
            let k = k_arr.value(i);
            let val = b_arr.value(i);
            if k == 100 {
                assert_eq!(val.len(), 320 * 1024);
                assert!(val.iter().all(|&b| b == 0xAA));
            } else {
                assert_eq!(val.len(), 192 * 1024);
                let expected_byte = (k as u8).wrapping_add(1);
                assert!(val.iter().all(|&b| b == expected_byte));
            }
            seen_rows += 1;
        }
    }
    assert_eq!(seen_rows, keys.len());
}

#[tokio::test]
async fn test_spilling_disabled_and_temp_quota_failure_cleanup() {
    const MIB: u64 = 1024 * 1024;
    let dir = TempStrDir::default();
    let left_schema = Arc::new(ArrowSchema::new(vec![Field::new(
        "id",
        DataType::Int32,
        false,
    )]));
    let mut ds = Dataset::write(
        make_reader(
            left_schema.clone(),
            vec![
                RecordBatch::try_new(left_schema, vec![Arc::new(Int32Array::from(vec![1, 2]))])
                    .unwrap(),
            ],
        ),
        dir.as_ref(),
        None,
    )
    .await
    .unwrap();
    let initial_files = count_lance_data_files(dir.as_ref());

    let right_schema = Arc::new(ArrowSchema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("payload", DataType::LargeBinary, true),
    ]));
    let big = vec![1u8; 256 * 1024];
    let mk_batches = || {
        (0..8i32)
            .map(|id| {
                RecordBatch::try_new(
                    right_schema.clone(),
                    vec![
                        Arc::new(Int32Array::from(vec![id])),
                        Arc::new(LargeBinaryArray::from(vec![Some(big.as_slice())])),
                    ],
                )
                .unwrap()
            })
            .collect::<Vec<_>>()
    };

    // Spilling disabled -> NotSupported.
    let mut no_spill = strategy_options(MergeJoinStrategy::SortMerge);
    no_spill.execution_options.use_spilling = false;
    let err = merge_dataset_with_options(
        &mut ds,
        make_reader(right_schema.clone(), mk_batches()),
        "id",
        "id",
        no_spill,
    )
    .await
    .unwrap_err();
    assert!(matches!(err, Error::NotSupported { .. }), "{err:?}");

    // Tight temp-directory quota -> fails cleanly with 0 leaked data or spill files.
    let low_disk = LanceExecutionOptions {
        use_spilling: true,
        mem_pool_size: Some(2 * MIB),
        max_temp_directory_size: Some(1),
        batch_size: Some(EXECUTION_BATCH_SIZE),
        target_partition: Some(1),
        ..Default::default()
    };
    let session = new_session_context(&low_disk);
    let opts = MergeJoinOptions {
        execution_options: low_disk,
        strategy: MergeJoinStrategy::SortMerge,
        max_hash_bytes: 0,
        execution_batch_size: EXECUTION_BATCH_SIZE,
        sort_spill_reservation_bytes: None,
        session_context: Some(session.clone()),
    };
    let err = merge_dataset_with_options(
        &mut ds,
        make_reader(right_schema.clone(), mk_batches()),
        "id",
        "id",
        opts,
    )
    .await
    .unwrap_err();
    assert!(
        err.to_string().contains("exceeded the allowable limit"),
        "{err}"
    );
    assert_eq!(ds.version().version, 1);
    assert_eq!(count_lance_data_files(dir.as_ref()), initial_files);
    let progress = session.runtime_env().disk_manager.spilling_progress();
    assert_eq!(progress.active_files_count, 0);
    assert_eq!(progress.current_bytes, 0);
}

#[rstest]
#[tokio::test]
async fn test_pre_commit_cleanup_first_file_mid_fragment_and_finish_failure(
    #[values(MergeJoinStrategy::Hash, MergeJoinStrategy::SortMerge)] strategy: MergeJoinStrategy,
) {
    let dir = TempStrDir::default();
    let left_schema = Arc::new(ArrowSchema::new(vec![Field::new(
        "id",
        DataType::Int32,
        false,
    )]));
    // 2 fragments of 4 rows each (0..4 and 4..8).
    let mut ds = Dataset::write(
        make_reader(
            left_schema.clone(),
            vec![
                RecordBatch::try_new(
                    left_schema,
                    vec![Arc::new(Int32Array::from_iter_values(0..8))],
                )
                .unwrap(),
            ],
        ),
        dir.as_ref(),
        Some(WriteParams {
            max_rows_per_file: 4,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(ds.fragments().len(), 2);
    let initial_files = count_lance_data_files(dir.as_ref());

    // Case 1: Mid-fragment failure (fragment 0 matches 0..4 and finishes writing its new
    // data file; fragment 1 has unmatched id=7 on a non-nullable column -> fails).
    let right_schema = Arc::new(ArrowSchema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("req", DataType::Int32, false),
    ]));
    let right_mid = RecordBatch::try_new(
        right_schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![0, 1, 2, 3, 4, 5, 6])),
            Arc::new(Int32Array::from(vec![10, 11, 12, 13, 14, 15, 16])),
        ],
    )
    .unwrap();
    let mut opts = strategy_options(strategy);
    let session = new_session_context(&opts.execution_options);
    opts.session_context = Some(session.clone());
    let err = merge_dataset_with_options(
        &mut ds,
        make_reader(right_schema.clone(), vec![right_mid]),
        "id",
        "id",
        opts,
    )
    .await
    .unwrap_err();
    assert!(
        err.to_string().contains("non-nullable") || err.to_string().contains("null"),
        "{err}"
    );
    assert_eq!(ds.version().version, 1);
    assert_eq!(
        count_lance_data_files(dir.as_ref()),
        initial_files,
        "fragment 0's staged file and fragment 1's unfinished writer must both be cleaned up"
    );
    let progress = session.runtime_env().disk_manager.spilling_progress();
    assert_eq!(progress.active_files_count, 0);
    assert_eq!(progress.current_bytes, 0);

    // Case 2: First-fragment failure after writing batch 0 (execution_batch_size=2 on
    // fragment 0: rows 0..2 write a file, rows 2..4 fail on unmatched id=3) via
    // `FileFragment::merge_columns`.
    let right_first = RecordBatch::try_new(
        right_schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![0, 1, 2])),
            Arc::new(Int32Array::from(vec![10, 11, 12])),
        ],
    )
    .unwrap();
    let mut frag0 = ds.get_fragment(0).unwrap();
    let mut opts2 = strategy_options(strategy);
    opts2.execution_batch_size = 2;
    let err = merge_fragment_with_options(
        &mut frag0,
        make_reader(right_schema.clone(), vec![right_first]),
        "id",
        "id",
        opts2,
    )
    .await
    .unwrap_err();
    assert!(
        err.to_string().contains("non-nullable") || err.to_string().contains("null"),
        "{err}"
    );
    assert_eq!(
        count_lance_data_files(dir.as_ref()),
        initial_files,
        "first-fragment unfinished writer must be cleaned up on FileFragment::merge_columns error"
    );

    // Case 3: Post-write fragment finalization returns an error while still holding `self.writer`
    // (injected via a corrupt deletion vector referencing row 4 on a 4-row fragment so both
    // `Hash` and `SortMerge` scan valid live rows [0, 1, 2], open & write the new data file
    // for physical rows 0..4, and then fail at EOF when out-of-bounds row 4 remains
    // unaccounted for, verifying pre-commit cleanup of the unfinished writer).
    let mut bad_meta = ds.get_fragment(0).unwrap().metadata().clone();
    let bitmap = roaring::RoaringBitmap::from_iter([3u32, 4u32]);
    let mut encoded = Vec::with_capacity(bitmap.serialized_size());
    bitmap.serialize_into(&mut encoded).unwrap();
    bad_meta.deletion_file = Some(lance_table::format::DeletionFile {
        read_version: ds.version().version,
        id: 424242,
        file_type: lance_table::format::DeletionFileType::Bitmap,
        num_deleted_rows: Some(2),
        base_id: None,
        path: None,
        inline: Some(encoded.into()),
    });
    let mut bad_frag = FileFragment::new(Arc::new(ds.clone()), bad_meta);
    let right_all_frag0 = RecordBatch::try_new(
        right_schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![0, 1, 2, 3])),
            Arc::new(Int32Array::from(vec![10, 11, 12, 13])),
        ],
    )
    .unwrap();
    let err = merge_fragment_with_options(
        &mut bad_frag,
        make_reader(right_schema, vec![right_all_frag0]),
        "id",
        "id",
        strategy_options(strategy),
    )
    .await
    .unwrap_err();
    assert!(
        err.to_string()
            .contains("deleted rows were still unaccounted for"),
        "expected unaccounted deletion failure before commit, got {err}"
    );
    assert_eq!(
        count_lance_data_files(dir.as_ref()),
        initial_files,
        "Updater::finish() failure must clean up the unfinished data file"
    );
}

#[tokio::test]
async fn test_file_fragment_merge_columns_external_and_caller_commit() {
    let dir = TempStrDir::default();
    let left_schema = Arc::new(ArrowSchema::new(vec![Field::new(
        "id",
        DataType::Int32,
        false,
    )]));
    let ds = Dataset::write(
        make_reader(
            left_schema.clone(),
            vec![
                RecordBatch::try_new(left_schema, vec![Arc::new(Int32Array::from(vec![1, 2, 3]))])
                    .unwrap(),
            ],
        ),
        dir.as_ref(),
        None,
    )
    .await
    .unwrap();

    let right_schema = Arc::new(ArrowSchema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("label", DataType::Utf8, true),
    ]));
    let right = RecordBatch::try_new(
        right_schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![3, 1])),
            Arc::new(StringArray::from(vec!["three", "one"])),
        ],
    )
    .unwrap();

    let mut frag = ds.get_fragment(0).unwrap();
    let mut opts = strategy_options(MergeJoinStrategy::SortMerge);
    let session = new_session_context(&opts.execution_options);
    opts.session_context = Some(session.clone());
    let (new_frag, new_schema) = merge_fragment_with_options(
        &mut frag,
        make_reader(right_schema, vec![right]),
        "id",
        "id",
        opts,
    )
    .await
    .unwrap();
    let progress = session.runtime_env().disk_manager.spilling_progress();
    assert_eq!(progress.active_files_count, 0);
    assert_eq!(progress.current_bytes, 0);

    let committed = Dataset::commit(
        dir.as_ref(),
        Operation::Merge {
            fragments: vec![new_frag],
            schema: new_schema,
            preserves_nullability: true,
        },
        Some(ds.manifest.version),
        None,
        None,
        Default::default(),
        false,
    )
    .await
    .unwrap();
    let actual = committed.scan().try_into_batch().await.unwrap();
    assert_eq!(
        actual["label"].as_string::<i32>(),
        &StringArray::from(vec![Some("one"), None, Some("three")])
    );
}

#[test]
#[ignore = "Requires running inside a live 512 MiB cgroup with LANCE_MEM_POOL_SIZE unset"]
fn test_live_512mib_cgroup_resolve_default_enforces_pool_and_hash_limit() {
    assert!(
        std::env::var_os("LANCE_MEM_POOL_SIZE").is_none(),
        "LANCE_MEM_POOL_SIZE must be unset for live cgroup verification"
    );
    let raw_limit = cgroup_memory_limit_bytes();
    assert_eq!(
        raw_limit,
        Some(512 * MIB),
        "expected live cgroup limit of exactly 512 MiB, observed {raw_limit:?}"
    );
    assert_eq!(
        constrained_cgroup_limit_bytes(raw_limit),
        Some(512 * MIB),
        "512 MiB cgroup limit must classify as constrained"
    );

    let live_opts = MergeJoinOptions::resolve_default();
    assert_eq!(live_opts.execution_options.target_partition, Some(1));
    assert_eq!(live_opts.execution_options.mem_pool_size, Some(134_217_728));
    assert_eq!(live_opts.max_hash_bytes, 134_217_728);

    let live_session = new_session_context(&live_opts.execution_options);
    let live_pool = live_session.runtime_env().memory_pool.clone();
    let live_res = MemoryConsumer::new("verify-live-512m-pool").register(&live_pool);
    assert!(
        live_res.try_grow(134_217_728).is_ok(),
        "live DataFusion MemoryPool must accept exact 134_217_728-byte reservation"
    );
    assert!(
        live_res.try_grow(1).is_err(),
        "live DataFusion MemoryPool must reject reservation beyond 134_217_728 bytes"
    );
    live_res.free();
}

#[rstest]
#[tokio::test]
async fn test_unmatched_wide_fixed_size_list_chunks_within_budget(
    #[values(MergeJoinStrategy::Hash, MergeJoinStrategy::SortMerge)] strategy: MergeJoinStrategy,
) {
    let dir = TempStrDir::default();
    let num_rows = 16usize;
    let left_schema = Arc::new(ArrowSchema::new(vec![Field::new(
        "id",
        DataType::Int64,
        false,
    )]));
    let left_batch = RecordBatch::try_new(
        left_schema.clone(),
        vec![Arc::new(Int64Array::from_iter_values(0..num_rows as i64))],
    )
    .unwrap();
    let mut ds = Dataset::write(
        make_reader(left_schema, vec![left_batch]),
        dir.as_ref(),
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::Stable),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    // 65,536 Float32 values = 256 KiB per NULL row allocated by Arrow `interleave`.
    let dim = 65_536i32;
    let item_field = Arc::new(Field::new("item", DataType::Float32, true));
    let right_schema = Arc::new(ArrowSchema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new(
            "vec",
            DataType::FixedSizeList(item_field.clone(), dim),
            true,
        ),
    ]));
    let out_schema = Arc::new(ArrowSchema::new(vec![Field::new(
        "vec",
        DataType::FixedSizeList(item_field.clone(), dim),
        true,
    )]));
    assert!(
        schema_null_output_row_bytes(out_schema.as_ref()) >= 256 * 1024,
        "NULL FixedSizeList<Float32, 65536> must charge at least 256 KiB per row"
    );

    // Direct cursor chunk-splitting check: 16 unmatched rows with 512 KiB budget must split
    // to <= 2 rows per chunk BEFORE calling `interleave`.
    if matches!(strategy, MergeJoinStrategy::SortMerge) {
        let patch_schema = Arc::new(ArrowSchema::new(vec![
            Field::new(ROW_ADDR, DataType::UInt64, false),
            Field::new(
                "vec",
                DataType::FixedSizeList(item_field.clone(), dim),
                true,
            ),
        ]));
        let empty_stream = Box::pin(RecordBatchStreamAdapter::new(
            patch_schema,
            stream::empty::<datafusion::error::Result<RecordBatch>>(),
        ));
        let mut cursor = SortedMergePatchCursor::try_new(empty_stream, out_schema.clone())
            .await
            .unwrap();
        let addrs = UInt64Array::from_iter_values(0..num_rows as u64);
        let (chunk, next_pos, _) = cursor
            .materialize_next_v2_chunk(&ds, 0, &addrs, 0, 512 * 1024, Some(256 * 1024))
            .await
            .unwrap();
        assert!(
            chunk.num_rows() <= 2 && next_pos <= 2,
            "all-unmatched wide FixedSizeList chunk must split within 512 KiB budget, got {} rows",
            chunk.num_rows()
        );
        assert_eq!(chunk.column(0).null_count(), chunk.num_rows());
    }

    // Full merge with unmatched key `999`: all 16 live left rows are unmatched -> NULL vectors.
    let vals = Float32Array::from(vec![1.0f32; dim as usize]);
    let fsl = FixedSizeListArray::try_new(item_field, dim, Arc::new(vals), None).unwrap();
    let right_batch = RecordBatch::try_new(
        right_schema.clone(),
        vec![Arc::new(Int64Array::from(vec![999])), Arc::new(fsl)],
    )
    .unwrap();

    let mut opts = strategy_options(strategy);
    opts.execution_options.mem_pool_size = Some(4 * MIB);
    merge_dataset_with_options(
        &mut ds,
        make_reader(right_schema, vec![right_batch]),
        "id",
        "id",
        opts,
    )
    .await
    .unwrap();

    ds.validate().await.unwrap();
    let merged = ds.scan().try_into_batch().await.unwrap();
    assert_eq!(merged.num_rows(), num_rows);
    assert_eq!(merged["vec"].null_count(), num_rows);
}

#[tokio::test]
async fn test_legacy_v1_external_rejects_oversized_group_incrementally() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let dir = TempStrDir::default();
    let num_rows = 16usize;
    let left_schema = Arc::new(ArrowSchema::new(vec![Field::new(
        "id",
        DataType::Int64,
        false,
    )]));
    let left_batch = RecordBatch::try_new(
        left_schema.clone(),
        vec![Arc::new(Int64Array::from_iter_values(0..num_rows as i64))],
    )
    .unwrap();
    let mut ds = Dataset::write(
        make_reader(left_schema, vec![left_batch]),
        dir.as_ref(),
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::Legacy),
            max_rows_per_group: 64,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    // Direct cursor proof: 16 one-row patch batches of 256 KiB each (4 MiB total) with a
    // 1 MiB pool must reject incrementally after pulling at most ~5 batches (never all 16).
    let payload_schema = Arc::new(ArrowSchema::new(vec![Field::new(
        "payload",
        DataType::LargeBinary,
        true,
    )]));
    let patch_schema = Arc::new(ArrowSchema::new(vec![
        Field::new(ROW_ADDR, DataType::UInt64, false),
        Field::new("payload", DataType::LargeBinary, true),
    ]));
    let pulled = Arc::new(AtomicUsize::new(0));
    let pulled_clone = pulled.clone();
    let patch_schema_stream = patch_schema.clone();
    let patch_stream = Box::pin(RecordBatchStreamAdapter::new(
        patch_schema,
        stream::iter((0..num_rows as u64).map(move |row| {
            pulled_clone.fetch_add(1, Ordering::SeqCst);
            let data = vec![(row as u8).wrapping_add(1); 256 * 1024];
            Ok(RecordBatch::try_new(
                patch_schema_stream.clone(),
                vec![
                    Arc::new(UInt64Array::from(vec![row])),
                    Arc::new(LargeBinaryArray::from(vec![Some(data.as_slice())])),
                ],
            )?)
        })),
    ));
    let mut cursor = SortedMergePatchCursor::try_new(patch_stream, payload_schema)
        .await
        .unwrap();
    let addrs = UInt64Array::from_iter_values(0..num_rows as u64);
    let err = cursor
        .materialize_legacy_v1_batch(&ds, 0, &addrs, 0, 1024 * 1024)
        .await
        .expect_err("oversized Legacy V1 row group must be rejected");
    assert!(
        matches!(err, Error::NotSupported { .. }),
        "expected NotSupported, got {err:?}"
    );
    let batches_pulled = pulled.load(Ordering::SeqCst);
    assert!(
        batches_pulled <= 5,
        "cursor must fail fast before retaining all 16 batches, pulled {batches_pulled}"
    );

    // End-to-end External merge rejection on the same Legacy V1 dataset with 2 MiB budget.
    let right_schema = Arc::new(ArrowSchema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("payload", DataType::LargeBinary, true),
    ]));
    let right_batches = (0..num_rows as i64)
        .map(|k| {
            let data = vec![(k as u8).wrapping_add(1); 256 * 1024];
            RecordBatch::try_new(
                right_schema.clone(),
                vec![
                    Arc::new(Int64Array::from(vec![k])),
                    Arc::new(LargeBinaryArray::from(vec![Some(data.as_slice())])),
                ],
            )
            .unwrap()
        })
        .collect::<Vec<_>>();
    let mut opts = strategy_options(MergeJoinStrategy::SortMerge);
    opts.execution_options.mem_pool_size = Some(2 * MIB);
    let err = merge_dataset_with_options(
        &mut ds,
        make_reader(right_schema, right_batches),
        "id",
        "id",
        opts,
    )
    .await
    .expect_err("Legacy V1 External merge exceeding 2 MiB budget must return NotSupported");
    assert!(
        matches!(err, Error::NotSupported { .. }),
        "expected NotSupported, got {err:?}"
    );
}

#[rstest]
#[tokio::test]
async fn test_lance_blob_payload_and_key_parity(
    #[values(MergeJoinStrategy::Hash, MergeJoinStrategy::SortMerge)] strategy: MergeJoinStrategy,
    #[values(LanceFileVersion::V2_0, LanceFileVersion::Stable)] version: LanceFileVersion,
) {
    let mut blob_meta = HashMap::new();
    blob_meta.insert(lance_arrow::BLOB_META_KEY.to_string(), "true".to_string());

    // Part A: Real Lance Blob payload column on Hash & External (V2_0 Blob v1 & Stable Blob v2).
    let dir_payload = TempStrDir::default();
    let left_schema = Arc::new(ArrowSchema::new(vec![Field::new(
        "id",
        DataType::Int64,
        false,
    )]));
    let left_batch = RecordBatch::try_new(
        left_schema.clone(),
        vec![Arc::new(Int64Array::from(vec![1, 2, 3, 4]))],
    )
    .unwrap();
    let mut ds_payload = Dataset::write(
        make_reader(left_schema, vec![left_batch]),
        dir_payload.as_ref(),
        Some(WriteParams {
            data_storage_version: Some(version),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let right_schema = Arc::new(ArrowSchema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("blob_col", DataType::LargeBinary, true).with_metadata(blob_meta.clone()),
    ]));
    let wide_blob = vec![0x5Au8; 32 * 1024];
    let right_batch = RecordBatch::try_new(
        right_schema.clone(),
        vec![
            Arc::new(Int64Array::from(vec![4, 1, 3])),
            Arc::new(LargeBinaryArray::from(vec![
                Some(b"".as_slice()),
                Some(b"blob-one".as_slice()),
                Some(wide_blob.as_slice()),
            ])),
        ],
    )
    .unwrap();

    merge_dataset_with_options(
        &mut ds_payload,
        make_reader(right_schema, vec![right_batch]),
        "id",
        "id",
        strategy_options(strategy),
    )
    .await
    .unwrap();

    assert!(ds_payload.schema().field("blob_col").unwrap().is_blob());
    ds_payload.validate().await.unwrap();
    let ds_payload = Arc::new(ds_payload);
    let blobs = ds_payload
        .take_blobs_by_indices(&[0, 1, 2, 3], "blob_col")
        .await
        .unwrap();
    assert_eq!(
        blobs[0].as_ref().unwrap().read().await.unwrap().as_ref(),
        b"blob-one"
    );
    assert!(blobs[1].is_none(), "unmatched row must produce NULL blob");
    assert_eq!(
        blobs[2].as_ref().unwrap().read().await.unwrap().as_ref(),
        wide_blob.as_slice()
    );
    assert_eq!(
        blobs[3].as_ref().unwrap().read().await.unwrap().as_ref(),
        b""
    );

    // Part B: Real Lance Blob merge key column on Hash & External (including NULL-equals-NULL).
    let dir_key = TempStrDir::default();
    let blob_key_schema = Arc::new(ArrowSchema::new(vec![
        Field::new("blob_key", DataType::LargeBinary, true).with_metadata(blob_meta),
        Field::new("seq", DataType::Int32, false),
    ]));
    let blob_key_batch = RecordBatch::try_new(
        blob_key_schema.clone(),
        vec![
            Arc::new(LargeBinaryArray::from(vec![
                Some(b"k1".as_slice()),
                None,
                Some(b"".as_slice()),
                Some(b"k2".as_slice()),
            ])),
            Arc::new(Int32Array::from(vec![10, 20, 30, 40])),
        ],
    )
    .unwrap();
    let mut ds_key = Dataset::write(
        make_reader(blob_key_schema, vec![blob_key_batch]),
        dir_key.as_ref(),
        Some(WriteParams {
            data_storage_version: Some(version),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert!(ds_key.schema().field("blob_key").unwrap().is_blob());

    let rhs_key_schema = Arc::new(ArrowSchema::new(vec![
        Field::new("blob_key", DataType::LargeBinary, true),
        Field::new("label", DataType::Utf8, true),
    ]));
    let rhs_key_batch = RecordBatch::try_new(
        rhs_key_schema.clone(),
        vec![
            Arc::new(LargeBinaryArray::from(vec![
                Some(b"".as_slice()),
                None,
                Some(b"k1".as_slice()),
            ])),
            Arc::new(StringArray::from(vec![
                Some("empty"),
                Some("null-match"),
                Some("one"),
            ])),
        ],
    )
    .unwrap();

    merge_dataset_with_options(
        &mut ds_key,
        make_reader(rhs_key_schema, vec![rhs_key_batch]),
        "blob_key",
        "blob_key",
        strategy_options(strategy),
    )
    .await
    .unwrap();

    ds_key.validate().await.unwrap();
    let merged_key = ds_key
        .scan()
        .project(&["seq", "label"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(
        merged_key["label"].as_string::<i32>(),
        &StringArray::from(vec![Some("one"), Some("null-match"), Some("empty"), None])
    );
}

#[tokio::test]
async fn test_hash_blob_key_lookup_chunks_by_blob_size_budget() {
    let mut blob_meta = HashMap::new();
    blob_meta.insert(lance_arrow::BLOB_META_KEY.to_string(), "true".to_string());

    let dir = TempStrDir::default();
    let left_schema = Arc::new(ArrowSchema::new(vec![
        Field::new("blob_key", DataType::LargeBinary, true).with_metadata(blob_meta),
        Field::new("seq", DataType::Int32, false),
    ]));
    // 6 rows: 4 x 64 KiB blobs + 1 NULL + 1 empty = 256 KiB total.
    let k0 = vec![0x11u8; 64 * 1024];
    let k1 = vec![0x22u8; 64 * 1024];
    let k2 = vec![0x33u8; 64 * 1024];
    let k3 = vec![0x44u8; 64 * 1024];
    let left_batch = RecordBatch::try_new(
        left_schema.clone(),
        vec![
            Arc::new(LargeBinaryArray::from(vec![
                Some(k0.as_slice()),
                Some(k1.as_slice()),
                None,
                Some(k2.as_slice()),
                Some(b"".as_slice()),
                Some(k3.as_slice()),
            ])),
            Arc::new(Int32Array::from(vec![0, 1, 2, 3, 4, 5])),
        ],
    )
    .unwrap();
    let ds = Dataset::write(
        make_reader(left_schema, vec![left_batch]),
        dir.as_ref(),
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::Stable),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let rhs_schema = Arc::new(ArrowSchema::new(vec![
        Field::new("blob_key", DataType::LargeBinary, true),
        Field::new("tag", DataType::Utf8, true),
    ]));
    let rhs_batch = RecordBatch::try_new(
        rhs_schema.clone(),
        vec![
            Arc::new(LargeBinaryArray::from(vec![
                Some(k0.as_slice()),
                None,
                Some(b"".as_slice()),
                Some(k3.as_slice()),
            ])),
            Arc::new(StringArray::from(vec![
                Some("m0"),
                Some("m_null"),
                Some("m_empty"),
                Some("m3"),
            ])),
        ],
    )
    .unwrap();
    let joiner = HashJoiner::try_new(make_reader(rhs_schema, vec![rhs_batch]), "blob_key")
        .await
        .unwrap();

    // Budget = 64 KiB -> each 64 KiB blob must be read and looked up in its own chunk
    // (>= 4 chunks across the 4 x 64 KiB blobs) rather than one 256 KiB builder.
    let addrs = UInt64Array::from_iter_values(0..6u64);
    let (indices, chunk_count) =
        lookup_blob_key_indices_bounded(&ds, &joiner, &addrs, "blob_key", 64 * 1024)
            .await
            .unwrap();
    assert!(
        chunk_count >= 4,
        "expected >= 4 bounded blob-key lookup chunks under 64 KiB budget, got {chunk_count}"
    );
    let out = joiner
        .collect_indices(&ds, Arc::new(indices))
        .await
        .unwrap();
    assert_eq!(
        out["tag"].as_string::<i32>(),
        &StringArray::from(vec![
            Some("m0"),
            None,
            Some("m_null"),
            None,
            Some("m_empty"),
            Some("m3"),
        ])
    );
}

#[test]
fn test_selection_workspace_budget_for_composite_types() {
    use arrow_array::{BooleanArray, FixedSizeListArray, ListArray};
    use arrow_buffer::OffsetBuffer;

    let n = 32_768usize;
    let bool_values: ArrayRef = Arc::new(BooleanArray::from(vec![true; n]));
    let list_bool = ListArray::new(
        Arc::new(Field::new("item", DataType::Boolean, true)),
        OffsetBuffer::new(vec![0i32, n as i32].into()),
        bool_values.clone(),
        None,
    );
    // Output is ~4 KiB, but Arrow `interleave` allocates 32,768 * 16 B = 512 KiB of child indices.
    let list_ws = selection_workspace_bytes(&list_bool, 0, 1);
    assert_eq!(list_ws, n * std::mem::size_of::<(usize, usize)>());
    assert!(array_range_peak_bytes(&list_bool, 0, 1) >= 512 * 1024 + 4096);

    // Primitive `List<Int32>` uses Arrow's direct slice copy without child-index expansion.
    let int_values: ArrayRef = Arc::new(Int32Array::from(vec![7i32; n]));
    let list_int = ListArray::new(
        Arc::new(Field::new("item", DataType::Int32, true)),
        OffsetBuffer::new(vec![0i32, n as i32].into()),
        int_values,
        None,
    );
    assert_eq!(selection_workspace_bytes(&list_int, 0, 1), 0);

    // `FixedSizeList<Boolean, 32768>` expands child indices on BOTH matched and NULL rows.
    let fsl_bool = FixedSizeListArray::try_new(
        Arc::new(Field::new("item", DataType::Boolean, true)),
        n as i32,
        bool_values,
        None,
    )
    .unwrap();
    assert_eq!(
        selection_workspace_bytes(&fsl_bool, 0, 1),
        n * std::mem::size_of::<(usize, usize)>()
    );
    assert!(
        null_output_row_bytes(fsl_bool.data_type()) >= n * std::mem::size_of::<(usize, usize)>()
    );

    // `FixedSizeList<Float32, 1536>` accounts for `take`'s `u32` child index expansion.
    let fsl_f32_dt =
        DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), 1536);
    assert!(null_output_row_bytes(&fsl_f32_dt) >= 1536 * (4 + std::mem::size_of::<u32>()));
}

#[tokio::test]
async fn test_merge_list_boolean_reproducer_bounded_hash_and_external() {
    use arrow_array::{BooleanArray, FixedSizeListArray, ListArray};
    use arrow_buffer::OffsetBuffer;

    let n = 32_768usize;
    // At <= 16 rows per chunk (asserted below) this spans 8 chunks, with deleted rows inside them.
    let num_left = 128usize;
    let list_bool_field = Field::new(
        "mask",
        DataType::List(Arc::new(Field::new("item", DataType::Boolean, true))),
        true,
    );
    let fsl_bool_field = Field::new(
        "fixed_mask",
        DataType::FixedSizeList(
            Arc::new(Field::new("item", DataType::Boolean, true)),
            n as i32,
        ),
        true,
    );
    let rhs_schema = Arc::new(ArrowSchema::new(vec![
        Field::new("id", DataType::Int32, false),
        list_bool_field,
        fsl_bool_field,
    ]));

    let bool_pattern: Vec<bool> = (0..n).map(|i| i % 3 == 0).collect();
    let list_bool = Arc::new(ListArray::new(
        Arc::new(Field::new("item", DataType::Boolean, true)),
        OffsetBuffer::new(vec![0i32, n as i32].into()),
        Arc::new(BooleanArray::from(bool_pattern.clone())),
        None,
    ));
    let fsl_bool = Arc::new(
        FixedSizeListArray::try_new(
            Arc::new(Field::new("item", DataType::Boolean, true)),
            n as i32,
            Arc::new(BooleanArray::from(bool_pattern)),
            None,
        )
        .unwrap(),
    );
    let rhs_batch = RecordBatch::try_new(
        rhs_schema.clone(),
        vec![Arc::new(Int32Array::from(vec![0i32])), list_bool, fsl_bool],
    )
    .unwrap();

    // Verify per-row peak cost forces <= 16 rows/chunk under a 16 MiB budget
    // (128 MiB pool / 8), preventing Arrow `interleave`'s 512 MiB temporary workspace.
    let payload_only = rhs_batch.project(&[1, 2]).unwrap();
    let row_peak = full_batch_row_bytes(&payload_only, 0);
    let budget = 16 * 1024 * 1024usize;
    assert!(
        row_peak >= 2 * n * std::mem::size_of::<(usize, usize)>(),
        "expected >= 1 MiB/row peak workspace across both Boolean list columns, got {row_peak}"
    );
    assert!(
        budget / row_peak <= 16,
        "expected <= 16 rows per 16 MiB chunk, got {}",
        budget / row_peak
    );

    for strategy in [MergeJoinStrategy::Hash, MergeJoinStrategy::SortMerge] {
        let dir = TempStrDir::default();
        let left_schema = Arc::new(ArrowSchema::new(vec![Field::new(
            "id",
            DataType::Int32,
            false,
        )]));
        let left_batch = RecordBatch::try_new(
            left_schema.clone(),
            vec![Arc::new(Int32Array::from(vec![0i32; num_left]))],
        )
        .unwrap();
        let mut ds = Dataset::write(
            make_reader(left_schema, vec![left_batch]),
            dir.as_ref(),
            Some(WriteParams {
                data_storage_version: Some(LanceFileVersion::Stable),
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        // Exercise deleted-row restoration alongside Boolean FixedSizeList & List columns.
        ds.delete("id = 0 AND _rowid % 64 = 0").await.unwrap();
        let expected_live = ds.count_rows(None).await.unwrap();
        assert_eq!(expected_live, num_left - num_left / 64);

        let mut opts = MergeJoinOptions::resolve_default();
        opts.strategy = strategy;
        opts.execution_options.mem_pool_size = Some(128 * 1024 * 1024);

        merge_dataset_with_options(
            &mut ds,
            make_reader(rhs_schema.clone(), vec![rhs_batch.clone()]),
            "id",
            "id",
            opts,
        )
        .await
        .unwrap();

        ds.validate().await.unwrap();
        assert_eq!(ds.count_rows(None).await.unwrap(), expected_live);
        let sample = ds
            .scan()
            .limit(Some(4), None)
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        let masks = sample["mask"].as_list::<i32>();
        let fixed_masks = sample["fixed_mask"].as_fixed_size_list();
        for row in 0..sample.num_rows() {
            let m = masks.value(row);
            let fm = fixed_masks.value(row);
            assert_eq!(m.len(), n);
            assert_eq!(fm.len(), n);
            let mb = m.as_boolean();
            let fmb = fm.as_boolean();
            assert!(mb.value(0));
            assert!(!mb.value(1));
            assert!(fmb.value(0));
            assert!(!fmb.value(1));
        }
    }
}

#[tokio::test]
async fn test_legacy_v1_list_boolean_with_many_deletions_is_not_falsely_rejected() {
    use arrow_array::{BooleanArray, ListArray};
    use arrow_buffer::OffsetBuffer;

    // 1 live List<Boolean> (32,768 elements = ~4 KiB) + 255 deleted rows in a Legacy V1 row group:
    // Phase 1 live interleave needs ~516 KiB once; Phase 2 V1 `take_list` copies ~1 MiB of packed
    // booleans across all 256 rows (no child-index expansion). Both fit easily under a 16 MiB pool.
    let n = 32_768usize;
    let rhs_schema = Arc::new(ArrowSchema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new(
            "mask",
            DataType::List(Arc::new(Field::new("item", DataType::Boolean, true))),
            true,
        ),
    ]));
    let list_bool = Arc::new(ListArray::new(
        Arc::new(Field::new("item", DataType::Boolean, true)),
        OffsetBuffer::new(vec![0i32, n as i32].into()),
        Arc::new(BooleanArray::from(vec![true; n])),
        None,
    ));
    let rhs_batch = RecordBatch::try_new(
        rhs_schema.clone(),
        vec![Arc::new(Int32Array::from(vec![0i32])), list_bool],
    )
    .unwrap();

    for strategy in [MergeJoinStrategy::Hash, MergeJoinStrategy::SortMerge] {
        let dir = TempStrDir::default();
        let left_schema = Arc::new(ArrowSchema::new(vec![Field::new(
            "id",
            DataType::Int32,
            false,
        )]));
        let left_batch = RecordBatch::try_new(
            left_schema.clone(),
            vec![Arc::new(Int32Array::from((0..256i32).collect::<Vec<_>>()))],
        )
        .unwrap();
        let mut ds = Dataset::write(
            make_reader(left_schema, vec![left_batch]),
            dir.as_ref(),
            Some(WriteParams {
                data_storage_version: Some(LanceFileVersion::Legacy),
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        ds.delete("id > 0").await.unwrap();
        assert_eq!(ds.count_rows(None).await.unwrap(), 1);

        let mut opts = MergeJoinOptions::resolve_default();
        opts.strategy = strategy;
        opts.execution_options.mem_pool_size = Some(16 * 1024 * 1024);

        merge_dataset_with_options(
            &mut ds,
            make_reader(rhs_schema.clone(), vec![rhs_batch.clone()]),
            "id",
            "id",
            opts,
        )
        .await
        .unwrap();

        assert_eq!(ds.count_rows(None).await.unwrap(), 1);
        let out = ds.scan().try_into_batch().await.unwrap();
        assert_eq!(out["mask"].as_list::<i32>().value(0).len(), n);
    }
}

#[tokio::test]
async fn test_auto_strategy_is_byte_budgeted_without_arbitrary_row_cliff() {
    let n = 260_000usize;
    let schema = Arc::new(ArrowSchema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("val", DataType::Int64, false),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int64Array::from_iter_values(0..n as i64)),
            Arc::new(Int64Array::from_iter_values(0..n as i64)),
        ],
    )
    .unwrap();

    // Under default 256 MiB budget, 260k narrow rows (~37 MB estimated) stay on Hash.
    let opts = MergeJoinOptions::from_cgroup_limit(None);
    let prepared = prepare_rhs(
        make_reader(schema.clone(), vec![batch.clone()]),
        "id",
        &opts,
    )
    .await
    .unwrap();
    assert!(
        matches!(prepared, PreparedRhs::InMemory(_, _)),
        "260k narrow rows fitting in hash_byte_budget should stay on in-memory Hash"
    );

    // Under a tight 16 MiB budget, the same 260k rows (~37 MB estimated) switch to External.
    let mut tight = opts;
    tight.max_hash_bytes = 16 * 1024 * 1024;
    let prepared_tight = prepare_rhs(make_reader(schema, vec![batch]), "id", &tight)
        .await
        .unwrap();
    assert!(
        matches!(prepared_tight, PreparedRhs::External(_, _)),
        "260k narrow rows exceeding hash_byte_budget must switch to External"
    );
}

#[tokio::test]
async fn test_auto_strategy_switches_to_external_for_expanding_dictionary_struct_keys() {
    use arrow_array::{DictionaryArray, StructArray};

    // 300,000 struct keys with a shared 4 KiB dictionary string + unique int32:
    // compressed Arrow buffers are ~2.4 MiB, but `HashJoiner` expands the 4 KiB string into
    // every `OwnedRow` (> 1.1 GiB). `prepare_rhs` must detect this and select External.
    let n = 300_000usize;
    let dict_values: ArrayRef = Arc::new(StringArray::from(vec!["x".repeat(4096)]));
    let dict_keys = Int32Array::from(vec![0i32; n]);
    let dict_array: ArrayRef = Arc::new(DictionaryArray::new(dict_keys, dict_values));
    let id_array: ArrayRef = Arc::new(Int32Array::from_iter_values(0..n as i32));
    let key_fields = vec![
        Arc::new(Field::new("prefix", dict_array.data_type().clone(), false)),
        Arc::new(Field::new("seq", DataType::Int32, false)),
    ];
    let struct_key: ArrayRef = Arc::new(StructArray::new(
        key_fields.clone().into(),
        vec![dict_array, id_array],
        None,
    ));
    let schema = Arc::new(ArrowSchema::new(vec![
        Field::new("k", DataType::Struct(key_fields.into()), false),
        Field::new("v", DataType::Int32, false),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![struct_key, Arc::new(Int32Array::from(vec![1i32; n]))],
    )
    .unwrap();

    let opts = MergeJoinOptions::from_cgroup_limit(None);
    let prepared = prepare_rhs(make_reader(schema, vec![batch]), "k", &opts)
        .await
        .unwrap();
    assert!(
        matches!(prepared, PreparedRhs::External(_, _)),
        "expanding dictionary struct key (> 1.1 GiB after OwnedRow expansion) must switch to External"
    );
}

#[tokio::test]
async fn test_legacy_v1_zero_deletions_and_sequential_multi_col_interleave_not_falsely_rejected() {
    use arrow_array::{BooleanArray, FixedSizeListArray, ListArray, UInt8Array};
    use arrow_buffer::OffsetBuffer;

    // Case 1: Deletion-free Legacy V1 row group of 1,024 x FixedSizeList<UInt8, 4096> (~4 MiB output).
    // `add_blanks` is a no-op when `deleted_in_group == 0`, so unused 16 MiB `take` child indices
    // must NOT be charged against the 16 MiB pool budget.
    {
        let n = 1024usize;
        let width = 4096i32;
        let fsl_field = Field::new(
            "bytes",
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::UInt8, false)), width),
            true,
        );
        let rhs_schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false),
            fsl_field,
        ]));
        let rhs_batch = RecordBatch::try_new(
            rhs_schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![0i32])),
                Arc::new(
                    FixedSizeListArray::try_new(
                        Arc::new(Field::new("item", DataType::UInt8, false)),
                        width,
                        Arc::new(UInt8Array::from(vec![7u8; width as usize])),
                        None,
                    )
                    .unwrap(),
                ),
            ],
        )
        .unwrap();

        for strategy in [MergeJoinStrategy::Hash, MergeJoinStrategy::SortMerge] {
            let dir = TempStrDir::default();
            let left_schema = Arc::new(ArrowSchema::new(vec![Field::new(
                "id",
                DataType::Int32,
                false,
            )]));
            let left_batch = RecordBatch::try_new(
                left_schema.clone(),
                vec![Arc::new(Int32Array::from(vec![0i32; n]))],
            )
            .unwrap();
            let mut ds = Dataset::write(
                make_reader(left_schema, vec![left_batch]),
                dir.as_ref(),
                Some(WriteParams {
                    data_storage_version: Some(LanceFileVersion::Legacy),
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
            let mut opts = MergeJoinOptions::resolve_default();
            opts.strategy = strategy;
            opts.execution_options.mem_pool_size = Some(16 * 1024 * 1024);
            merge_dataset_with_options(
                &mut ds,
                make_reader(rhs_schema.clone(), vec![rhs_batch.clone()]),
                "id",
                "id",
                opts,
            )
            .await
            .unwrap();
            assert_eq!(ds.count_rows(None).await.unwrap(), n);
        }
    }

    // Case 2: External Legacy V1 with 10 live rows and TWO List<Boolean> (65,536 elements each).
    // `interleave_payload_with_nulls` interleaves one column at a time (peak 10 MiB workspace,
    // NOT 20 MiB), so this must succeed under a 16 MiB pool budget.
    {
        let n_elems = 65_536usize;
        let num_live = 10usize;
        let list_dt = DataType::List(Arc::new(Field::new("item", DataType::Boolean, true)));
        let rhs_schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("m1", list_dt.clone(), true),
            Field::new("m2", list_dt, true),
        ]));
        let make_list = || {
            Arc::new(ListArray::new(
                Arc::new(Field::new("item", DataType::Boolean, true)),
                OffsetBuffer::new(vec![0i32, n_elems as i32].into()),
                Arc::new(BooleanArray::from(vec![true; n_elems])),
                None,
            )) as ArrayRef
        };
        let rhs_batch = RecordBatch::try_new(
            rhs_schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![0i32])),
                make_list(),
                make_list(),
            ],
        )
        .unwrap();

        let dir = TempStrDir::default();
        let left_schema = Arc::new(ArrowSchema::new(vec![Field::new(
            "id",
            DataType::Int32,
            false,
        )]));
        let left_batch = RecordBatch::try_new(
            left_schema.clone(),
            vec![Arc::new(Int32Array::from(vec![0i32; num_live]))],
        )
        .unwrap();
        let mut ds = Dataset::write(
            make_reader(left_schema, vec![left_batch]),
            dir.as_ref(),
            Some(WriteParams {
                data_storage_version: Some(LanceFileVersion::Legacy),
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let mut opts = MergeJoinOptions::resolve_default();
        opts.strategy = MergeJoinStrategy::SortMerge;
        opts.execution_options.mem_pool_size = Some(16 * 1024 * 1024);
        merge_dataset_with_options(
            &mut ds,
            make_reader(rhs_schema, vec![rhs_batch]),
            "id",
            "id",
            opts,
        )
        .await
        .unwrap();
        assert_eq!(ds.count_rows(None).await.unwrap(), num_live);
    }

    // Case 3: Both Hash V1 and External V1 with 1 live row, 511 deleted rows, and TWO
    // FixedSizeList<UInt8, 4096> payload columns. `add_blanks` processes one column at a time
    // (4 MiB output + 8 MiB single-column take workspace = 12 MiB <= 16 MiB pool).
    {
        let width = 4096i32;
        let fsl_dt =
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::UInt8, false)), width);
        let rhs_schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("b1", fsl_dt.clone(), true),
            Field::new("b2", fsl_dt, true),
        ]));
        let make_fsl = || {
            Arc::new(
                FixedSizeListArray::try_new(
                    Arc::new(Field::new("item", DataType::UInt8, false)),
                    width,
                    Arc::new(UInt8Array::from(vec![3u8; width as usize])),
                    None,
                )
                .unwrap(),
            ) as ArrayRef
        };
        let rhs_batch = RecordBatch::try_new(
            rhs_schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![0i32])),
                make_fsl(),
                make_fsl(),
            ],
        )
        .unwrap();

        for strategy in [MergeJoinStrategy::Hash, MergeJoinStrategy::SortMerge] {
            let dir = TempStrDir::default();
            let left_schema = Arc::new(ArrowSchema::new(vec![Field::new(
                "id",
                DataType::Int32,
                false,
            )]));
            let left_batch = RecordBatch::try_new(
                left_schema.clone(),
                vec![Arc::new(Int32Array::from((0..512i32).collect::<Vec<_>>()))],
            )
            .unwrap();
            let mut ds = Dataset::write(
                make_reader(left_schema, vec![left_batch]),
                dir.as_ref(),
                Some(WriteParams {
                    data_storage_version: Some(LanceFileVersion::Legacy),
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
            ds.delete("id > 0").await.unwrap();
            let mut opts = MergeJoinOptions::resolve_default();
            opts.strategy = strategy;
            opts.execution_options.mem_pool_size = Some(16 * 1024 * 1024);
            merge_dataset_with_options(
                &mut ds,
                make_reader(rhs_schema.clone(), vec![rhs_batch.clone()]),
                "id",
                "id",
                opts,
            )
            .await
            .unwrap();
            assert_eq!(ds.count_rows(None).await.unwrap(), 1);
        }
    }
}

#[tokio::test]
async fn test_shared_buffer_keys_sliced_ree_keys_and_stage2_dict_key_chunking() {
    use arrow_array::{DictionaryArray, RunArray, StructArray};

    // 1. 300 batches reusing one shared 1,000 x 4 KiB string array inside `Struct<Utf8, Int32>`:
    // `MemoryAccumulator` counts the shared string buffer once (~4 MiB), but `HashJoiner` expands
    // 300,000 independent `OwnedRow` keys (> 1.1 GiB). `prepare_rhs` must select External.
    let shared_strings: ArrayRef = Arc::new(StringArray::from(
        (0..1000)
            .map(|i| format!("{i:04}{}", "a".repeat(4092)))
            .collect::<Vec<_>>(),
    ));
    let key_fields = vec![
        Arc::new(Field::new("s", DataType::Utf8, false)),
        Arc::new(Field::new("b", DataType::Int32, false)),
    ];
    let schema = Arc::new(ArrowSchema::new(vec![
        Field::new("k", DataType::Struct(key_fields.clone().into()), false),
        Field::new("v", DataType::Int32, false),
    ]));
    let batches: Vec<RecordBatch> = (0..300)
        .map(|batch_idx| {
            let struct_key: ArrayRef = Arc::new(StructArray::new(
                key_fields.clone().into(),
                vec![
                    shared_strings.clone(),
                    Arc::new(Int32Array::from(vec![batch_idx; 1000])),
                ],
                None,
            ));
            RecordBatch::try_new(
                schema.clone(),
                vec![
                    struct_key,
                    Arc::new(Int32Array::from(vec![batch_idx; 1000])),
                ],
            )
            .unwrap()
        })
        .collect();
    let opts = MergeJoinOptions::from_cgroup_limit(None);
    let prepared = prepare_rhs(make_reader(schema, batches), "k", &opts)
        .await
        .unwrap();
    assert!(
        matches!(prepared, PreparedRhs::External(_, _)),
        "shared Arrow string buffers expanded across 300 batches must switch to External"
    );

    // 2. Sliced RunEndEncoded key starting in a wide-string run must respect `run_array.offset()`.
    let run_ends = Int32Array::from(vec![100, 100_100]);
    let run_values = StringArray::from(vec!["a".to_string(), "w".repeat(4096)]);
    let ree = RunArray::try_new(&run_ends, &run_values).unwrap();
    let sliced_ree = ree.slice(100, 50_000);
    let estimated = expanded_key_bytes(&sliced_ree);
    assert!(
        estimated >= 50_000 * 4096,
        "sliced REE starting in 4 KiB run must price >= 200 MB, got {estimated}"
    );

    // 3. Stage-2 external chunking must price Dictionary keys by expanded value bytes (not index
    // width), splitting a 2,000-row x 4 KiB dictionary batch under a 1 MiB input cap.
    let dict_vals: ArrayRef = Arc::new(StringArray::from(vec!["d".repeat(4096)]));
    let dict_keys = Int32Array::from(vec![0i32; 2000]);
    let dict_arr: ArrayRef = Arc::new(DictionaryArray::new(dict_keys, dict_vals));
    let dict_schema = Arc::new(ArrowSchema::new(vec![
        Field::new("k", dict_arr.data_type().clone(), false),
        Field::new("v", DataType::Int32, false),
    ]));
    let dict_batch = RecordBatch::try_new(
        dict_schema.clone(),
        vec![dict_arr, Arc::new(Int32Array::from(vec![1i32; 2000]))],
    )
    .unwrap();
    let session = new_session_context(&opts.execution_options);
    let split = materialize_split_rhs_stream(
        reader_to_stream(make_reader(dict_schema, vec![dict_batch])),
        0,
        &[1],
        "__k".to_string(),
        "__r".to_string(),
        session.runtime_env(),
        1024 * 1024, // 1 MiB input_batch_cap -> 2,000 x 4 KiB (~8 MiB) must split into >= 8 chunks
        64 * 1024 * 1024,
        false,
        None,
    )
    .await
    .unwrap();
    let mut narrow_stream = split.narrow_keys.into_stream().unwrap();
    let mut chunk_count = 0usize;
    let mut total_rows = 0usize;
    while let Some(b) = narrow_stream.next().await {
        let b = b.unwrap();
        chunk_count += 1;
        total_rows += b.num_rows();
        assert!(
            b.num_rows() <= 260,
            "Stage-2 dict key chunk must stay <= ~1 MiB (<= 260 rows), got {} rows",
            b.num_rows()
        );
    }
    assert_eq!(total_rows, 2000);
    assert!(
        chunk_count >= 8,
        "expected >= 8 Stage-2 chunks for 8 MiB expanded dict keys under 1 MiB cap, got {chunk_count}"
    );

    // 4. `List<Boolean>` join keys must be priced using `arrow_row` block-framed length (~5 KiB
    // per 512-boolean row, not 64 packed bytes) so Auto selects External and Stage 2 splits.
    let list_bool_len = 512usize;
    let list_bool_rows = 300usize;
    let offsets: Vec<i32> = (0..=list_bool_rows)
        .map(|i| (i * list_bool_len) as i32)
        .collect();
    let list_bool = arrow_array::ListArray::new(
        Arc::new(Field::new("item", DataType::Boolean, true)),
        arrow_buffer::OffsetBuffer::new(offsets.into()),
        Arc::new(arrow_array::BooleanArray::from(vec![
            true;
            list_bool_rows
                * list_bool_len
        ])),
        None,
    );
    let actual_encoded = encode_key_column(&(Arc::new(list_bool.clone()) as ArrayRef)).unwrap();
    let actual_bytes = actual_encoded
        .as_binary::<i64>()
        .value_offsets()
        .last()
        .copied()
        .unwrap_or(0) as usize;
    let estimated_bytes = expanded_key_bytes(&list_bool);
    assert!(
        estimated_bytes >= actual_bytes,
        "expanded_key_bytes ({estimated_bytes}) must upper-bound arrow_row List<Boolean> length ({actual_bytes})"
    );

    // 5. Compacting a sliced dictionary key drops unreferenced dictionary values before RowConverter.
    let big_dict_vals: ArrayRef = Arc::new(StringArray::from(
        (0..10_000)
            .map(|i| format!("val-{i:06}"))
            .collect::<Vec<_>>(),
    ));
    let big_dict_keys = Int32Array::from_iter_values(0..10_000i32);
    let big_dict: ArrayRef = Arc::new(DictionaryArray::new(big_dict_keys, big_dict_vals));
    let tiny_slice = big_dict.slice(5_000, 3);
    let compacted = compact_key_dictionaries(tiny_slice.clone()).unwrap();
    assert_eq!(compacted.as_any_dictionary().values().len(), 3);
    assert_eq!(
        encode_key_column(&tiny_slice).unwrap().as_ref(),
        encode_key_column(&compacted).unwrap().as_ref()
    );

    // 6. Legacy V1 phase 2 includes the live input batch alongside restored output: 48 MiB of
    // live fixed-width values + 1 deleted row exceeds a 64 MiB budget (>= 96 MiB simultaneous).
    let peak_with_del = legacy_v1_peak_bytes(48 * 1024 * 1024, 0, 4096, &[0], &[0], 12_288, 1);
    assert!(
        peak_with_del > 64 * 1024 * 1024,
        "Legacy V1 phase 2 with 48 MiB live batch + 1 deleted row must exceed 64 MiB, got {peak_with_del}"
    );

    // 7. 33-byte UTF-8 keys pad to 70 bytes in arrow_row (32-byte block alignment) — verify exact
    // upper bound against live RowConverter output.
    let utf8_33: ArrayRef = Arc::new(StringArray::from(vec!["a".repeat(33); 100]));
    let utf8_33_actual = encode_key_column(&utf8_33)
        .unwrap()
        .as_binary::<i64>()
        .value_offsets()
        .last()
        .copied()
        .unwrap_or(0) as usize;
    let utf8_33_est = expanded_key_bytes(utf8_33.as_ref());
    assert_eq!(utf8_33_actual, 100 * 70);
    assert!(
        utf8_33_est >= utf8_33_actual,
        "33-byte UTF-8 estimate ({utf8_33_est}) must >= arrow_row actual ({utf8_33_actual})"
    );

    // 8. Null dictionary keys emit the encoded null of the value type (e.g. 4,097 B for
    // FixedSizeBinary(4096)), not 1 byte.
    let fsb_vals: ArrayRef = Arc::new(
        arrow_array::FixedSizeBinaryArray::try_from_iter(std::iter::once(vec![0u8; 4096])).unwrap(),
    );
    let null_dict_keys = Int32Array::from(vec![None; 10]);
    let null_dict: ArrayRef = Arc::new(DictionaryArray::new(null_dict_keys, fsb_vals));
    let null_dict_actual = encode_key_column(&null_dict)
        .unwrap()
        .as_binary::<i64>()
        .value_offsets()
        .last()
        .copied()
        .unwrap_or(0) as usize;
    let null_dict_est = expanded_key_bytes(null_dict.as_ref());
    assert_eq!(null_dict_actual, 10 * 4097);
    assert!(
        null_dict_est >= null_dict_actual,
        "null FixedSizeBinary(4096) dict key estimate ({null_dict_est}) must >= actual ({null_dict_actual})"
    );

    // 9. `HashJoiner` compacts sliced dictionary join keys before concurrent `RowConverter`
    // encoding and produces exact lookup matches across batches sharing a large dictionary.
    let shared_vals: ArrayRef = Arc::new(StringArray::from(
        (0..4096)
            .map(|i| format!("shared-dict-key-{i:06}-{}", "z".repeat(20)))
            .collect::<Vec<_>>(),
    ));
    let dict_join_schema = Arc::new(ArrowSchema::new(vec![
        Field::new(
            "k",
            DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
            false,
        ),
        Field::new("v", DataType::Int32, false),
    ]));
    let mut dict_batches = Vec::new();
    for batch_idx in 0..8usize {
        let start = (batch_idx * 32) as i32;
        let keys = Int32Array::from_iter_values(start..start + 32);
        let vals = Int32Array::from_iter_values((start * 10)..(start * 10 + 32));
        dict_batches.push(
            RecordBatch::try_new(
                dict_join_schema.clone(),
                vec![
                    Arc::new(DictionaryArray::new(keys, shared_vals.clone())),
                    Arc::new(vals),
                ],
            )
            .unwrap(),
        );
    }
    let joiner = HashJoiner::try_new(make_reader(dict_join_schema, dict_batches), "k")
        .await
        .unwrap();
    let probe_keys: ArrayRef = Arc::new(DictionaryArray::new(
        Int32Array::from(vec![0, 32, 224, 255, 4000]),
        shared_vals,
    ));
    let resolved = joiner.lookup_indices(probe_keys).unwrap();
    assert_eq!(resolved, vec![(0, 0), (1, 0), (7, 0), (7, 31), (8, 0)]);

    // 10. Legacy V1 `take_bytes` allocates a temporary `Vec<(usize, usize)>` (16 B per valid
    // output row) when any output row is null. With 2 live Utf8 rows ("x", null) and 1,000,000
    // deletions, peak exceeds 16 MiB (16 MB source_ranges + 5 MB output + 4 MB indices).
    let utf8_schema = Arc::new(ArrowSchema::new(vec![Field::new(
        "s",
        DataType::Utf8,
        true,
    )]));
    let utf8_batch = RecordBatch::try_new(
        utf8_schema.clone(),
        vec![Arc::new(StringArray::from(vec![Some("x"), None]))],
    )
    .unwrap();
    let v1_err = check_legacy_v1_hash_budget(
        &[utf8_batch],
        &[(0, 0), (0, 1)],
        1_000_000,
        16 * 1024 * 1024,
        utf8_schema.as_ref(),
    )
    .unwrap_err();
    assert!(
        v1_err
            .to_string()
            .contains("exceeding the merge memory budget"),
        "expected Legacy V1 Utf8 take_bytes workspace guard to reject 1M deletions under 16 MiB, got: {v1_err}"
    );

    // 11. `encoder_repdef_workspace_bytes` bounds primitive-child `List<Int8>` chunks (where
    // Arrow `interleave` allocates 0 child indices, but `RepDefBuilder::serialize` still
    // allocates u16 repetition/definition buffers per child item).
    let list_i8 = arrow_array::ListArray::new(
        Arc::new(Field::new("item", DataType::Int8, true)),
        arrow_buffer::OffsetBuffer::new(vec![0i32, 32_768].into()),
        Arc::new(arrow_array::Int8Array::from(vec![7i8; 32_768])),
        None,
    );
    let list_i8_peak = array_range_peak_bytes(&list_i8, 0, 1);
    assert!(
        list_i8_peak >= 32_768 * 14,
        "List<Int8> row peak ({list_i8_peak}) must include encoder rep/def workspace (>= {})",
        32_768 * 14
    );

    // 12. Empty-list markers above a structural `FixedSizeList<Struct, 1024>` are multiplied by
    // the FSL dimension in `RepDefBuilder::to_serializer` (`specials *= fsl.dimension`), so
    // 128 empty inner lists per row must price >= 128 * 1024 * 14 B even with 0 leaf values.
    let struct_fields = arrow_schema::Fields::from(vec![Field::new("a", DataType::Int32, true)]);
    let empty_struct_arr: ArrayRef = Arc::new(arrow_array::StructArray::new(
        struct_fields.clone(),
        vec![Arc::new(Int32Array::from(Vec::<i32>::new()))],
        None,
    ));
    let fsl_field = Arc::new(Field::new(
        "item",
        DataType::FixedSizeList(
            Arc::new(Field::new("item", DataType::Struct(struct_fields), true)),
            1024,
        ),
        true,
    ));
    let empty_fsl: ArrayRef = Arc::new(
        arrow_array::FixedSizeListArray::try_new(
            Arc::new(Field::new(
                "item",
                empty_struct_arr.data_type().clone(),
                true,
            )),
            1024,
            empty_struct_arr,
            None,
        )
        .unwrap(),
    );
    let inner_empty_lists = Arc::new(arrow_array::ListArray::new(
        fsl_field,
        arrow_buffer::OffsetBuffer::new(vec![0i32; 129].into()),
        empty_fsl,
        None,
    ));
    let outer_list = arrow_array::ListArray::new(
        Arc::new(Field::new(
            "item",
            inner_empty_lists.data_type().clone(),
            true,
        )),
        arrow_buffer::OffsetBuffer::new(vec![0i32, 128].into()),
        inner_empty_lists,
        None,
    );
    let empty_above_fsl_peak = array_range_peak_bytes(&outer_list, 0, 1);
    assert!(
        empty_above_fsl_peak >= 128 * 1024 * 14,
        "128 empty lists above dimension-1024 FSL<Struct> must price >= {}, got {empty_above_fsl_peak}",
        128 * 1024 * 14
    );

    // 13. Unmatched NULL rows for `List<FixedSizeList<Struct, 8192>>` must also price the
    // expanded `u16` rep/def markers (`8192 * 14 B` per null row).
    let list_of_fsl_dt = DataType::List(Arc::new(Field::new(
        "item",
        DataType::FixedSizeList(
            Arc::new(Field::new(
                "item",
                DataType::Struct(arrow_schema::Fields::from(vec![Field::new(
                    "a",
                    DataType::Int32,
                    true,
                )])),
                true,
            )),
            8_192,
        ),
        true,
    )));
    let null_list_fsl_cost = null_output_row_bytes(&list_of_fsl_dt);
    assert!(
        null_list_fsl_cost >= 8_192 * 14,
        "unmatched NULL List<FSL<Struct, 8192>> row must price >= {}, got {null_list_fsl_cost}",
        8_192 * 14
    );

    // 14. Nested `List<List<Int8>>` with 32,768 empty inner lists must include the 8 B
    // normalized `i64` offsets per inner list in `array_range_peak_bytes` (>= 26 B/inner list),
    // preventing 25 repeated matches from exceeding a 16 MiB chunk budget.
    let inner_empty_i8 = Arc::new(arrow_array::ListArray::new(
        Arc::new(Field::new("item", DataType::Int8, true)),
        arrow_buffer::OffsetBuffer::new(vec![0i32; 32_769].into()),
        Arc::new(arrow_array::Int8Array::from(Vec::<i8>::new())),
        None,
    ));
    let nested_empty_lists = arrow_array::ListArray::new(
        Arc::new(Field::new("item", inner_empty_i8.data_type().clone(), true)),
        arrow_buffer::OffsetBuffer::new(vec![0i32, 32_768].into()),
        inner_empty_i8,
        None,
    );
    let nested_empty_peak = array_range_peak_bytes(&nested_empty_lists, 0, 1);
    assert!(
        nested_empty_peak >= 32_768 * 26,
        "List<List<Int8>> with 32,768 empty inner lists must include normalized i64 offsets (>= {}), got {nested_empty_peak}",
        32_768 * 26
    );
    assert!(
        nested_empty_peak * 25 > 16 * 1024 * 1024,
        "25 repeated matches of 32,768 empty inner lists must exceed a 16 MiB chunk budget"
    );

    // 15. Nullable `FixedSizeBinary(1)` live rows and unmatched NULL rows must include the 2 B
    // `u16` definition level so 65,536 rows x 64 columns exceed an 8 MiB chunk budget.
    let fsb1 = arrow_array::FixedSizeBinaryArray::try_from_sparse_iter_with_size(
        [Some([7u8]), None].into_iter(),
        1,
    )
    .unwrap();
    let fsb1_live_row = array_range_peak_bytes(&fsb1, 0, 1);
    assert!(
        fsb1_live_row >= 3,
        "nullable FixedSizeBinary(1) live row must price >= 3 B (1 B value + 2 B def), got {fsb1_live_row}"
    );
    assert!(
        fsb1_live_row * 64 * 65_536 > 8 * 1024 * 1024,
        "64 nullable FixedSizeBinary(1) columns x 65,536 rows must exceed an 8 MiB budget"
    );
    let fsb1_null_row = null_output_row_bytes(&DataType::FixedSizeBinary(1));
    assert!(
        fsb1_null_row >= 3,
        "unmatched NULL FixedSizeBinary(1) row must price >= 3 B, got {fsb1_null_row}"
    );
}

#[rstest]
#[tokio::test]
async fn test_merge_list_boolean_reproducer_flushes_bounded_encoder_pages(
    #[values(MergeJoinStrategy::Hash, MergeJoinStrategy::SortMerge)] strategy: MergeJoinStrategy,
) {
    // Reproduces the `lance-gatekeeper` writer-page accumulation scenario: 1 RHS row of
    // 32,768 `List<Boolean>` values (4,108 B) matched to every LHS row. The packed bits are
    // small, but the `u16` rep/def levels are 4 B per boolean, and they previously buffered
    // into a single page. 256 rows (32 MiB of rep/def levels) already need several bounded pages.
    let dir = TempStrDir::default();

    let num_lhs_rows = 256usize;
    let list_len = 32_768usize;
    let lhs_schema = Arc::new(ArrowSchema::new(vec![Field::new(
        "id",
        DataType::Int32,
        false,
    )]));
    let lhs_batch = RecordBatch::try_new(
        lhs_schema.clone(),
        vec![Arc::new(Int32Array::from(vec![0i32; num_lhs_rows]))],
    )
    .unwrap();
    let mut ds = Dataset::write(
        make_reader(lhs_schema, vec![lhs_batch]),
        dir.as_ref(),
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_1),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let mask_field = Arc::new(Field::new(
        "mask",
        DataType::List(Arc::new(Field::new("item", DataType::Boolean, true))),
        true,
    ));
    let rhs_schema = Arc::new(ArrowSchema::new(vec![
        Field::new("id", DataType::Int32, false),
        mask_field.as_ref().clone(),
    ]));
    let list_arr = arrow_array::ListArray::new(
        Arc::new(Field::new("item", DataType::Boolean, true)),
        arrow_buffer::OffsetBuffer::new(vec![0i32, list_len as i32].into()),
        Arc::new(arrow_array::BooleanArray::from(vec![true; list_len])),
        None,
    );
    let rhs_batch = RecordBatch::try_new(
        rhs_schema.clone(),
        vec![Arc::new(Int32Array::from(vec![0i32])), Arc::new(list_arr)],
    )
    .unwrap();

    let mut opts = MergeJoinOptions::resolve_default();
    opts.strategy = strategy;
    opts.execution_options.mem_pool_size = Some(128 * 1024 * 1024);
    merge_dataset_with_options(
        &mut ds,
        make_reader(rhs_schema, vec![rhs_batch]),
        "id",
        "id",
        opts,
    )
    .await
    .unwrap();

    ds.validate().await.unwrap();
    assert_eq!(ds.count_rows(None).await.unwrap(), num_lhs_rows);
    let frag = &ds.get_fragments()[0];
    let new_data_file = frag
        .metadata()
        .files
        .iter()
        .last()
        .expect("merged column data file");
    let data_path = ds.data_dir().join(new_data_file.path.as_str());
    let store = ds.storage(None).await.unwrap();
    let scheduler = lance_io::scheduler::ScanScheduler::new(
        store.clone(),
        lance_io::scheduler::SchedulerConfig::max_bandwidth(store.as_ref()),
    );
    let file_scheduler = scheduler
        .open_file(&data_path, &lance_io::utils::CachedFileSize::unknown())
        .await
        .unwrap();
    let reader = lance_file::reader::FileReader::try_open(
        file_scheduler,
        None,
        Arc::default(),
        &lance_core::cache::LanceCache::no_cache(),
        lance_file::reader::FileReaderOptions::default(),
    )
    .await
    .unwrap();
    let page_count = reader.metadata().column_metadatas[0].pages.len();
    // One `u16` repetition level and one definition level per boolean.
    let rep_def_bytes = num_lhs_rows * list_len * 2 * std::mem::size_of::<u16>();
    let min_pages = rep_def_bytes / (8 * 1024 * 1024);
    assert!(
        page_count >= min_pages,
        "expected List<Boolean> writer to flush >= {min_pages} bounded pages (<= 8 MiB rep/def each), got {page_count}"
    );
}

#[tokio::test]
async fn test_merge_with_transaction_properties() {
    let lhs_schema = Arc::new(ArrowSchema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("a", DataType::Int32, false),
    ]));
    let lhs_batch = RecordBatch::try_new(
        lhs_schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![1, 2, 3])),
            Arc::new(Int32Array::from(vec![10, 20, 30])),
        ],
    )
    .unwrap();
    let test_dir = TempStrDir::default();
    let mut ds = Dataset::write(make_reader(lhs_schema, vec![lhs_batch]), &test_dir, None)
        .await
        .unwrap();

    let rhs_schema = Arc::new(ArrowSchema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("b", DataType::Int32, false),
    ]));
    let rhs_batch = RecordBatch::try_new(
        rhs_schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![1, 2, 3])),
            Arc::new(Int32Array::from(vec![100, 200, 300])),
        ],
    )
    .unwrap();

    let props = HashMap::from([("op".to_string(), "merge-cols".to_string())]);
    ds.merge_with_transaction_properties(
        make_reader(rhs_schema, vec![rhs_batch]),
        "id",
        "id",
        Some(props.clone()),
    )
    .await
    .unwrap();

    let txn = ds.read_transaction().await.unwrap().unwrap();
    assert_eq!(txn.transaction_properties.as_deref(), Some(&props));
}

/// Both merge strategies accept prepared Blob v2 values and store the column under the
/// logical type. The row with id 3 has no match.
#[rstest]
#[tokio::test]
async fn test_merge_prepared_blob_v2_with_both_strategies(
    #[values(false, true)] use_external: bool,
    #[values(false, true)] nested: bool,
) -> Result<()> {
    let left_schema = Arc::new(ArrowSchema::new(vec![Field::new(
        "id",
        DataType::Int32,
        false,
    )]));
    let left = RecordBatch::try_new(
        left_schema.clone(),
        vec![Arc::new(Int32Array::from(vec![0, 1, 2, 3]))],
    )?;
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(left)], left_schema),
        "memory://",
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await?;

    let mut blobs = crate::BlobDescriptorArrayBuilder::new("blob");
    blobs.push_inline(b"abc".as_slice())?;
    blobs.push_inline(b"".as_slice())?;
    blobs.push_null()?;
    let (mut field, mut values) = blobs.finish()?.into_parts();
    if nested {
        let meta = arrow_array::StructArray::from(vec![(Arc::new(field), values)]);
        field = Field::new("meta", meta.data_type().clone(), true);
        values = Arc::new(meta);
    }
    let right_schema = Arc::new(ArrowSchema::new(vec![
        Field::new("id", DataType::Int32, false),
        field,
    ]));
    let right = RecordBatch::try_new(
        right_schema.clone(),
        vec![Arc::new(Int32Array::from(vec![0, 1, 2])), values],
    )?;
    let mut options = MergeJoinOptions::resolve_default();
    options.max_hash_bytes = if use_external { 1 } else { usize::MAX };
    merge_dataset_with_options(
        &mut dataset,
        make_reader(right_schema, vec![right]),
        "id",
        "id",
        options,
    )
    .await?;

    let column = if nested { "meta.blob" } else { "blob" };
    let stored = dataset.schema().field(column).unwrap();
    let children = stored.children.iter().map(|child| child.name.as_str());
    assert_eq!(children.collect::<Vec<_>>(), ["data", "uri"]);
    let mut payloads = Vec::new();
    for blob in Arc::new(dataset)
        .take_blobs_by_indices(&[0, 1, 2, 3], column)
        .await?
    {
        payloads.push(match blob {
            Some(blob) => Some(blob.read().await?.to_vec()),
            None => None,
        });
    }
    assert_eq!(
        payloads,
        [Some(b"abc".to_vec()), Some(Vec::new()), None, None]
    );
    Ok(())
}
