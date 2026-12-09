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
        max_hash_rows: 0,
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
        max_hash_rows: 0,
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

    // Case 3: `Updater::finish()` itself returns an error while still holding `self.writer`
    // (injected via a corrupt deletion vector referencing row 4 on a 4-row fragment so both
    // `Hash` and `SortMerge` scan valid live rows [0, 1, 2], open & write the new data file,
    // and then fail inside `Updater::finish()` on `restored (5) != physical_rows (4)`).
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
        err.to_string().contains("has 4 physical rows"),
        "expected Updater::finish physical_rows failure, got {err}"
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
        let (chunk, next_pos) = cursor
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
