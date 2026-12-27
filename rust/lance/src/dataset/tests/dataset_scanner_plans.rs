// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

use arrow::datatypes::{Int32Type, Int64Type};
use arrow_array::cast::AsArray;
use arrow_array::types::{Float32Type, UInt64Type};
use arrow_array::{
    Array, ArrayRef, FixedSizeListArray, Float32Array, Int32Array, RecordBatch,
    RecordBatchIterator, StringArray, StructArray,
};
use arrow_schema::{DataType, Field as ArrowField, Fields, Schema as ArrowSchema};
use arrow_select::concat::concat_batches;
use futures::TryStreamExt;
use lance_arrow::FixedSizeListArrayExt;
use lance_core::datatypes::BlobHandling;
use lance_core::utils::tempfile::TempStrDir;
use lance_core::{ROW_ADDR, ROW_ID};
use lance_datagen::{
    ArrayGeneratorExt, BatchCount, ByteCount, Dimension, RowCount, array, gen_batch,
};
use lance_file::reader::FileReaderOptions;
use lance_file::version::LanceFileVersion;
use lance_index::IndexType;
use lance_index::scalar::inverted::SCORE_COL;
use lance_index::scalar::inverted::query::{
    BooleanQuery, CombinedFieldsQuery, FtsQuery, MatchQuery, MultiMatchQuery, Occur, PhraseQuery,
};
use lance_index::scalar::inverted::tokenizer::InvertedIndexParams;
use lance_index::scalar::{FullTextSearchQuery, ScalarIndexParams};
use lance_index::vector::DIST_COL;
use lance_index::vector::ivf::IvfBuildParams;
use lance_index::vector::pq::PQBuildParams;
use lance_io::assert_io_gt;
use lance_io::stream::RecordBatchStream;
use lance_linalg::distance::{DistanceType, MetricType};
use prost::Message;
use rstest::rstest;

use crate::blob::{BlobArrayBuilder, blob_field};
use crate::dataset::scanner::test_dataset::{
    TestVectorDataset, append_scalar_filter_test_data, assert_plan_equals,
    assert_query_index_field, find_filtered_read, limit_offset_equivalency_test,
    make_scalar_filter_test_dataset,
};
use crate::dataset::scanner::{ColumnOrdering, MaterializationStyle};
use crate::dataset::{Dataset, WriteParams};
use crate::index::DatasetIndexExt;
use crate::index::vector::{StageParams, VectorIndexParams};
use crate::io::exec::Planner;
use crate::io::exec::filtered_read::{FilteredReadThreadingMode, filter_read_columns};
use crate::utils::test::{DatagenExt, FragmentCount, FragmentRowCount, copy_test_data_to_tmp};
use crate::{Error, Result};

/// A physical deleted-row scan cannot late-materialize: the take would
/// silently drop the tombstone rows (null row id), so the row-stream
/// read must reject the forwarded flag at plan time
#[tokio::test]
async fn test_include_deleted_rows_rejects_late_materialization() {
    let data = gen_batch()
        .col("i", array::step::<Int32Type>())
        .col("payload", array::step::<Int64Type>())
        .into_reader_rows(RowCount::from(100), BatchCount::from(1));
    let mut dataset = Dataset::write(data, "memory://test", None).await.unwrap();
    dataset.delete("i = 5").await.unwrap();

    let mut scan = dataset.scan();
    scan.project(&["payload"])
        .unwrap()
        .filter("i > 2")
        .unwrap()
        .with_row_id()
        .include_deleted_rows()
        .materialization_style(MaterializationStyle::AllLate);
    let err = scan.create_plan().await.unwrap_err();
    assert!(err.to_string().contains("with_deleted_rows"), "{err}");
}

#[tokio::test]
async fn test_null_filter_on_wide_nested_column_reads_narrow_leaf() {
    // A structural column carries its validity in every leaf's definition levels, so a
    // null check on `cells` is served by the narrow `idx` leaf without reading `data`.
    let struct_fields = Fields::from(vec![
        ArrowField::new("idx", DataType::Int32, true),
        ArrowField::new("data", DataType::LargeBinary, true),
    ]);
    let item_field = Arc::new(ArrowField::new(
        "item",
        DataType::Struct(struct_fields.clone()),
        true,
    ));
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, true),
        ArrowField::new("cells", DataType::List(item_field.clone()), true),
    ]));
    // Rows cycle through: null list, empty list, one null item, one item with a null idx,
    // one plain item.  Only the first shape is `cells IS NULL`.
    let num_rows = 200usize;
    let value_len = 32 * 1024;
    let mut offsets = vec![0i32];
    let mut list_valid = Vec::with_capacity(num_rows);
    let mut item_valid = vec![];
    let mut idx = vec![];
    let mut data: Vec<Vec<u8>> = vec![];
    // Incompressible payload, so bytes read track bytes on disk.
    let mut rng = 0x9E37_79B9_7F4A_7C15u64;
    for row in 0..num_rows {
        let kind = row % 5;
        list_valid.push(kind != 0);
        if kind >= 2 {
            item_valid.push(kind != 2);
            idx.push((kind != 3).then_some(row as i32));
            data.push(
                std::iter::repeat_with(|| {
                    rng ^= rng << 13;
                    rng ^= rng >> 7;
                    rng ^= rng << 17;
                    rng as u8
                })
                .take(value_len)
                .collect(),
            );
        }
        offsets.push(idx.len() as i32);
    }
    // Values under a null struct item are not written, so only count the rest.
    let data_bytes = (item_valid.iter().filter(|valid| **valid).count() * value_len) as u64;
    let items = StructArray::new(
        struct_fields,
        vec![
            Arc::new(Int32Array::from(idx)) as ArrayRef,
            Arc::new(arrow_array::LargeBinaryArray::from_iter_values(data.iter())),
        ],
        Some(arrow_buffer::NullBuffer::from(item_valid)),
    );
    let cells = arrow_array::ListArray::new(
        item_field,
        arrow_buffer::OffsetBuffer::new(offsets.into()),
        Arc::new(items),
        Some(arrow_buffer::NullBuffer::from(list_valid)),
    );
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from_iter_values(0..num_rows as i32)),
            Arc::new(cells),
        ],
    )
    .unwrap();
    let test_dir = TempStrDir::default();
    let params = WriteParams {
        max_rows_per_file: 50,
        data_storage_version: Some(LanceFileVersion::V2_2),
        ..Default::default()
    };
    let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
    Dataset::write(reader, &test_dir, Some(params))
        .await
        .unwrap();

    // Baseline: materializing the column costs at least its payload.
    let dataset = Dataset::open(&test_dir).await.unwrap();
    dataset.table_state.storage.io_stats_incremental();
    let full = dataset
        .scan()
        .project(&["cells"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(full.num_rows(), num_rows);
    let full_bytes = dataset
        .table_state
        .storage
        .io_stats_incremental()
        .read_bytes;
    assert!(full_bytes >= data_bytes, "{full_bytes} < {data_bytes}");

    for (filter, wants_null) in [("cells IS NULL", true), ("cells IS NOT NULL", false)] {
        let dataset = Dataset::open(&test_dir).await.unwrap();
        let mut scan = dataset.scan();
        scan.project(&["id"]).unwrap().filter(filter).unwrap();
        let plan = scan.explain_plan(true).await.unwrap();
        assert!(plan.contains("projection=[id, cells.item.idx]"), "{plan}");
        dataset.table_state.storage.io_stats_incremental();
        let batch = scan.try_into_batch().await.unwrap();
        let read_bytes = dataset
            .table_state
            .storage
            .io_stats_incremental()
            .read_bytes;
        assert_eq!(batch.schema().fields().len(), 1, "{:?}", batch.schema());
        let mut ids = batch
            .column(0)
            .as_primitive::<Int32Type>()
            .values()
            .to_vec();
        ids.sort_unstable();
        let expected = (0..num_rows as i32)
            .filter(|id| (id % 5 == 0) == wants_null)
            .collect::<Vec<_>>();
        assert_eq!(ids, expected, "{filter}");
        assert!(
            read_bytes * 10 < full_bytes,
            "{filter}: read {read_bytes} bytes of a {full_bytes} byte column"
        );
    }
}

/// Columns whose validity sits above a fixed-width leaf, with the rows that are null.
/// `null_structs` is off for formats that cannot encode struct validity (2.0).
fn null_check_shape_columns(
    num_rows: usize,
    null_structs: bool,
) -> Vec<(ArrowField, ArrayRef, Vec<i32>)> {
    let payload = |row: usize| vec![row as u8; 64];
    let rows = 0..num_rows;
    let valid = |pred: &dyn Fn(usize) -> bool| {
        Some(arrow_buffer::NullBuffer::from(
            rows.clone()
                .map(|r| !null_structs || pred(r))
                .collect::<Vec<_>>(),
        ))
    };
    let binary = |rows: &[usize]| {
        Arc::new(arrow_array::LargeBinaryArray::from_iter_values(
            rows.iter().map(|r| payload(*r)),
        )) as ArrayRef
    };
    let all_rows = rows.clone().collect::<Vec<_>>();

    // list<struct<idx, data>>: null list, empty list, null item, null idx, plain item
    let item_fields = Fields::from(vec![
        ArrowField::new("idx", DataType::Int32, true),
        ArrowField::new("data", DataType::LargeBinary, true),
    ]);
    let item_field = Arc::new(ArrowField::new(
        "item",
        DataType::Struct(item_fields.clone()),
        true,
    ));
    let mut offsets = vec![0i32];
    let mut list_valid = vec![];
    let mut item_valid = vec![];
    let mut idx = vec![];
    let mut item_rows = vec![];
    for row in rows.clone() {
        let kind = row % 5;
        list_valid.push(kind != 0);
        if kind >= 2 {
            item_valid.push(!null_structs || kind != 2);
            idx.push((kind != 3).then_some(row as i32));
            item_rows.push(row);
        }
        offsets.push(idx.len() as i32);
    }
    let items = StructArray::new(
        item_fields,
        vec![Arc::new(Int32Array::from(idx)), binary(&item_rows)],
        Some(arrow_buffer::NullBuffer::from(item_valid)),
    );
    let los = arrow_array::ListArray::new(
        item_field.clone(),
        arrow_buffer::OffsetBuffer::new(offsets.into()),
        Arc::new(items),
        Some(arrow_buffer::NullBuffer::from(list_valid)),
    );

    // struct<inner: struct<idx, data>, wide>: null outer, null inner, null idx, plain
    let inner_fields = Fields::from(vec![
        ArrowField::new("idx", DataType::Int32, true),
        ArrowField::new("data", DataType::LargeBinary, true),
    ]);
    let outer_fields = Fields::from(vec![
        ArrowField::new("inner", DataType::Struct(inner_fields.clone()), true),
        ArrowField::new("wide", DataType::LargeBinary, true),
    ]);
    let inner = StructArray::new(
        inner_fields,
        vec![
            Arc::new(Int32Array::from_iter(
                rows.clone().map(|r| (r % 4 != 2).then_some(r as i32)),
            )),
            binary(&all_rows),
        ],
        valid(&|r| r % 4 != 1),
    );
    let sos = StructArray::new(
        outer_fields,
        vec![Arc::new(inner), binary(&all_rows)],
        valid(&|r| r % 4 != 0),
    );

    // struct<idx NOT NULL, data>: a null struct whose non-nullable child has values
    let nn_fields = Fields::from(vec![
        ArrowField::new("idx", DataType::Int32, false),
        ArrowField::new("data", DataType::LargeBinary, true),
    ]);
    let nn = StructArray::new(
        nn_fields,
        vec![
            Arc::new(Int32Array::from_iter_values(rows.clone().map(|r| r as i32))),
            binary(&all_rows),
        ],
        valid(&|r| r % 3 != 0),
    );

    // list<struct<idx, data> NOT NULL>: nullable list, non-nullable item
    let lnn_item_fields = Fields::from(vec![
        ArrowField::new("idx", DataType::Int32, true),
        ArrowField::new("data", DataType::LargeBinary, true),
    ]);
    let lnn_item_field = Arc::new(ArrowField::new(
        "item",
        DataType::Struct(lnn_item_fields.clone()),
        false,
    ));
    let mut offsets = vec![0i32];
    let mut list_valid = vec![];
    let mut idx = vec![];
    let mut item_rows = vec![];
    for row in rows.clone() {
        let kind = row % 3;
        list_valid.push(kind != 0);
        if kind == 2 {
            idx.push(Some(row as i32));
            item_rows.push(row);
        }
        offsets.push(idx.len() as i32);
    }
    let lnn_items = StructArray::new(
        lnn_item_fields,
        vec![Arc::new(Int32Array::from(idx)), binary(&item_rows)],
        None,
    );
    let lnn = arrow_array::ListArray::new(
        lnn_item_field,
        arrow_buffer::OffsetBuffer::new(offsets.into()),
        Arc::new(lnn_items),
        Some(arrow_buffer::NullBuffer::from(list_valid)),
    );

    let nulls = |pred: &dyn Fn(usize) -> bool| {
        rows.clone()
            .filter(|r| pred(*r))
            .map(|r| r as i32)
            .collect::<Vec<_>>()
    };
    let struct_nulls = |pred: &dyn Fn(usize) -> bool| {
        if null_structs { nulls(pred) } else { vec![] }
    };
    vec![
        (
            ArrowField::new("los", DataType::List(item_field), true),
            Arc::new(los) as ArrayRef,
            nulls(&|r| r % 5 == 0),
        ),
        (
            ArrowField::new("sos", sos.data_type().clone(), true),
            Arc::new(sos),
            struct_nulls(&|r| r % 4 == 0),
        ),
        (
            ArrowField::new("nn", nn.data_type().clone(), true),
            Arc::new(nn),
            struct_nulls(&|r| r % 3 == 0),
        ),
        (
            ArrowField::new("lnn", lnn.data_type().clone(), true),
            Arc::new(lnn),
            nulls(&|r| r % 3 == 0),
        ),
    ]
}

/// Sorted `id`s matching `filter`, asserting the batch carries nothing but `id`.
async fn ids_matching(dataset: &Dataset, filter: &str) -> Vec<i32> {
    let batch = dataset
        .scan()
        .project(&["id"])
        .unwrap()
        .filter(filter)
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(
        batch.schema().fields().len(),
        1,
        "{filter}: {:?}",
        batch.schema()
    );
    let mut ids = batch
        .column(0)
        .as_primitive::<Int32Type>()
        .values()
        .to_vec();
    ids.sort_unstable();
    ids
}

fn null_check_read_columns(dataset: &Arc<Dataset>, filter: &str) -> Vec<String> {
    let planner = Planner::new(Arc::new(dataset.schema().into()));
    let expr = planner.parse_filter(filter).unwrap();
    filter_read_columns(&expr, &dataset.empty_projection())
}

#[rstest]
#[tokio::test]
async fn test_null_check_narrow_leaf_across_formats(
    #[values(
        LanceFileVersion::Legacy,
        LanceFileVersion::V2_0,
        LanceFileVersion::V2_1,
        LanceFileVersion::V2_2
    )]
    version: LanceFileVersion,
) {
    // The narrow leaf must answer the null check exactly as the whole column does.  From
    // 2.1 on every validity layer is stored, so both also match the written data.
    let num_rows = 60usize;
    let stores_struct_validity =
        !matches!(version, LanceFileVersion::Legacy | LanceFileVersion::V2_0);
    let shapes = null_check_shape_columns(num_rows, version != LanceFileVersion::V2_0);
    let mut fields = vec![ArrowField::new("id", DataType::Int32, true)];
    let mut columns = vec![Arc::new(Int32Array::from_iter_values(0..num_rows as i32)) as ArrayRef];
    for (field, array, _) in &shapes {
        fields.push(field.clone());
        columns.push(array.clone());
    }
    let schema = Arc::new(ArrowSchema::new(fields));
    let batch = RecordBatch::try_new(schema.clone(), columns).unwrap();
    let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
    let test_dir = TempStrDir::default();
    let params = WriteParams {
        max_rows_per_file: 25,
        max_rows_per_group: 10,
        data_storage_version: Some(version),
        ..Default::default()
    };
    Dataset::write(reader, &test_dir, Some(params))
        .await
        .unwrap();
    let dataset = Arc::new(Dataset::open(&test_dir).await.unwrap());

    for (field, _, written_nulls) in &shapes {
        let name = field.name();
        if version == LanceFileVersion::Legacy && name == "lnn" {
            // The v1 reader cannot read back a list with a non-nullable item at all.
            continue;
        }
        let read_columns = null_check_read_columns(&dataset, &format!("{name} IS NULL"));
        assert_eq!(read_columns.len(), 1, "{name}: {read_columns:?}");
        assert!(
            read_columns[0].ends_with(".idx"),
            "{name}: {read_columns:?}"
        );

        let full = dataset
            .scan()
            .project(&["id", name])
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        let full_col = full.column_by_name(name).unwrap();
        let full_ids = full.column(0).as_primitive::<Int32Type>();
        let mut nulls = (0..full.num_rows())
            .filter(|i| full_col.is_null(*i))
            .map(|i| full_ids.value(i))
            .collect::<Vec<_>>();
        nulls.sort_unstable();
        if stores_struct_validity {
            assert_eq!(
                &nulls, written_nulls,
                "{version:?} {name}: full column read"
            );
        }
        let not_nulls = (0..num_rows as i32)
            .filter(|id| !nulls.contains(id))
            .collect::<Vec<_>>();
        assert_eq!(
            ids_matching(&dataset, &format!("{name} IS NULL")).await,
            nulls,
            "{version:?} {name} IS NULL"
        );
        assert_eq!(
            ids_matching(&dataset, &format!("{name} IS NOT NULL")).await,
            not_nulls,
            "{version:?} {name} IS NOT NULL"
        );
    }
}

#[tokio::test]
async fn test_null_check_atomic_columns_read_whole() {
    // Blobs, packed structs and maps are one physical column each, so a null check on
    // them is not rewritten and still answers correctly.
    let num_rows = 30usize;
    let packed_fields = Fields::from(vec![
        ArrowField::new("a", DataType::Int32, true),
        ArrowField::new("b", DataType::LargeBinary, true),
    ]);
    let packed = StructArray::new(
        packed_fields.clone(),
        vec![
            Arc::new(Int32Array::from_iter_values(0..num_rows as i32)) as ArrayRef,
            Arc::new(arrow_array::LargeBinaryArray::from_iter_values(
                (0..num_rows).map(|r| vec![r as u8; 16]),
            )),
        ],
        Some(arrow_buffer::NullBuffer::from(
            (0..num_rows).map(|r| r % 3 != 0).collect::<Vec<_>>(),
        )),
    );
    let mut blobs = BlobArrayBuilder::new(num_rows);
    for r in 0..num_rows {
        if r % 3 == 0 {
            blobs.push_null().unwrap();
        } else {
            blobs.push_bytes(vec![r as u8; 16]).unwrap();
        }
    }
    let legacy_blob = arrow_array::LargeBinaryArray::from_iter(
        (0..num_rows).map(|r| (r % 3 != 0).then(|| vec![r as u8; 16])),
    );
    let map_keys = (0..num_rows).map(|r| r.to_string()).collect::<Vec<_>>();
    let map_values = Int32Array::from_iter_values(0..num_rows as i32);
    let map = arrow_array::MapArray::new_from_strings(
        map_keys.iter().map(|s| s.as_str()),
        &map_values,
        &(0..=num_rows as u32).collect::<Vec<_>>(),
    )
    .unwrap();
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, true),
        ArrowField::new("ps", DataType::Struct(packed_fields), true).with_metadata(HashMap::from(
            [("lance-encoding:packed".to_string(), "true".to_string())],
        )),
        blob_field("blobs", true),
        ArrowField::new("lb", DataType::LargeBinary, true).with_metadata(HashMap::from([(
            "lance-encoding:blob".to_string(),
            "true".to_string(),
        )])),
        ArrowField::new("m", map.data_type().clone(), true),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from_iter_values(0..num_rows as i32)),
            Arc::new(packed),
            blobs.finish().unwrap(),
            Arc::new(legacy_blob),
            Arc::new(map),
        ],
    )
    .unwrap();
    let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
    let test_dir = TempStrDir::default();
    Dataset::write(reader, &test_dir, None).await.unwrap();
    let dataset = Arc::new(Dataset::open(&test_dir).await.unwrap());

    let nulls = (0..num_rows as i32)
        .filter(|r| r % 3 == 0)
        .collect::<Vec<_>>();
    for (name, expected) in [
        ("ps", &nulls),
        ("blobs", &nulls),
        ("lb", &nulls),
        ("m", &vec![]),
    ] {
        let filter = format!("{name} IS NULL");
        assert_eq!(null_check_read_columns(&dataset, &filter), vec![name]);
        assert_eq!(&ids_matching(&dataset, &filter).await, expected, "{name}");
    }
}

#[tokio::test]
async fn test_null_check_with_late_materialized_column() {
    // The null-checked column is also projected: the narrow leaf is read eagerly, the
    // rest is taken after the filter, and the two halves merge back into the column.
    let num_rows = 60usize;
    let (field, array, nulls) = null_check_shape_columns(num_rows, true).remove(0);
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, true),
        field,
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from_iter_values(0..num_rows as i32)),
            array.clone(),
        ],
    )
    .unwrap();
    let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
    let test_dir = TempStrDir::default();
    let params = WriteParams {
        max_rows_per_file: 25,
        ..Default::default()
    };
    Dataset::write(reader, &test_dir, Some(params))
        .await
        .unwrap();
    let dataset = Dataset::open(&test_dir).await.unwrap();

    for (filter, wants_null) in [
        ("los IS NULL", true),
        ("los IS NOT NULL", false),
        ("los IS NOT NULL AND id > 10", false),
    ] {
        let mut scan = dataset.scan();
        scan.project(&["id", "los"])
            .unwrap()
            .filter(filter)
            .unwrap();
        let plan = scan.explain_plan(true).await.unwrap();
        assert!(
            plan.contains("projection=[id, los.item.idx]")
                && plan.contains("projection=[los.item.data], source=stream(_rowid)"),
            "{filter}:\n{plan}"
        );
        let batch = scan.try_into_batch().await.unwrap();
        let ids = batch.column(0).as_primitive::<Int32Type>();
        let los = batch.column(1);
        assert_eq!(los.data_type(), array.data_type(), "{filter}");
        let expected_rows = (0..num_rows as i32)
            .filter(|id| nulls.contains(id) == wants_null && (!filter.contains("id >") || *id > 10))
            .count();
        assert_eq!(batch.num_rows(), expected_rows, "{filter}");
        for i in 0..batch.num_rows() {
            let id = ids.value(i) as usize;
            assert_eq!(
                los.slice(i, 1).as_ref(),
                array.slice(id, 1).as_ref(),
                "{filter} row {id}"
            );
        }
    }
}

#[rstest]
#[tokio::test]
async fn test_late_materialization(
    #[values(LanceFileVersion::Legacy, LanceFileVersion::Stable)]
    data_storage_version: LanceFileVersion,
) {
    use lance_io::assert_io_lt;
    // Create a large dataset with a scalar indexed column and a sorted but not scalar
    // indexed column
    use lance_table::io::commit::RenameCommitHandler;
    let data = gen_batch()
        .col(
            "vector",
            array::rand_vec::<Float32Type>(Dimension::from(32)),
        )
        .col("indexed", array::step::<Int32Type>())
        .col("not_indexed", array::step::<Int32Type>())
        .into_reader_rows(RowCount::from(1000), BatchCount::from(20));

    let mut dataset = Dataset::write(
        data,
        "memory://test",
        Some(WriteParams {
            commit_handler: Some(Arc::new(RenameCommitHandler)),
            data_storage_version: Some(data_storage_version),
            ..Default::default()
        }),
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

    // First run a full scan to get a baseline
    let _ = dataset.table_state.storage.as_ref().io_stats_incremental(); // reset
    dataset.scan().try_into_batch().await.unwrap();
    let io_stats = dataset.table_state.storage.as_ref().io_stats_incremental();
    let full_scan_bytes = io_stats.read_bytes;

    // Next do a scan without pushdown, we should still see a benefit from late materialization
    dataset
        .scan()
        .use_stats(false)
        .filter("not_indexed = 50")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let io_stats = dataset.table_state.storage.as_ref().io_stats_incremental();
    assert_io_lt!(io_stats, read_bytes, full_scan_bytes);
    let filtered_scan_bytes = io_stats.read_bytes;

    // Now do a scan with pushdown, the benefit should be even greater
    // Pushdown only works with the legacy format for now.
    if data_storage_version == LanceFileVersion::Legacy {
        dataset
            .scan()
            .filter("not_indexed = 50")
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        let io_stats = dataset.table_state.storage.as_ref().io_stats_incremental();
        assert_io_lt!(io_stats, read_bytes, filtered_scan_bytes);
    }

    // Now do a scalar index scan, this should be better than a
    // full scan but since we have to load the index might be more
    // expensive than late / pushdown scan
    dataset
        .scan()
        .filter("indexed = 50")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let io_stats = dataset.table_state.storage.as_ref().io_stats_incremental();
    assert_io_lt!(io_stats, read_bytes, full_scan_bytes);
    let index_scan_bytes = io_stats.read_bytes;

    // A second scalar index scan should be cheaper than the first
    // since we should have the index in cache
    dataset
        .scan()
        .filter("indexed = 50")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let io_stats = dataset.table_state.storage.as_ref().io_stats_incremental();
    assert_io_lt!(io_stats, read_bytes, index_scan_bytes);
}

/// An index lookup must not read a wide column for every row of the fragments the
/// index does not cover yet, only for the rows that match. With stable row ids the
/// follow-up take keys on the physical address, so it does not load row-id sequences.
#[rstest]
#[tokio::test]
async fn test_index_lookup_late_materializes_unindexed_fragments(
    #[values(false, true)] stable_row_ids: bool,
) {
    use lance_io::assert_io_lt;

    const VALUE_LEN: u64 = 64 * 1024;
    // Even keys only, so an odd key inside a fragment's range is absent.
    let fragment = |first_key: i64| {
        gen_batch()
            .col("key", array::step_custom::<Int64Type>(first_key, 2))
            .col("n", array::step::<Int64Type>())
            .col(
                "blob",
                array::rand_fixedbin(ByteCount::from(VALUE_LEN), true),
            )
            .into_reader_rows(RowCount::from(64), BatchCount::from(1))
    };
    let params = WriteParams {
        enable_stable_row_ids: stable_row_ids,
        ..Default::default()
    };
    let mut dataset = Dataset::write(fragment(0), "memory://late-unindexed", Some(params))
        .await
        .unwrap();
    dataset
        .create_index(
            &["key"],
            IndexType::BTree,
            None,
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    let indexed = dataset.get_fragments()[0].metadata().clone();
    // Two fragments the index does not cover.
    for first_key in [2_000, 4_000] {
        dataset.append(fragment(first_key), None).await.unwrap();
    }

    let scan = |filter: &'static str, columns: &'static [&'static str], style| {
        let mut scan = dataset.scan();
        scan.project(columns)
            .unwrap()
            .filter(filter)
            .unwrap()
            .materialization_style(style);
        scan
    };
    for (filter, matches) in [
        // Inside the uncovered fragments' key ranges, but absent.
        ("key IN (2001, 2003, 4001, 4003)", 0),
        // Matches in both the indexed and the uncovered fragments.
        ("key IN (6, 2006, 4020, 4021)", 3),
        ("key = 4020", 1),
    ] {
        let heuristic = scan(filter, &["key", "blob"], MaterializationStyle::Heuristic);
        let plan = heuristic.explain_plan(false).await.unwrap();
        assert!(plan.contains("source=stream(_rowaddr)"), "{filter}: {plan}");
        dataset.table_state.storage.as_ref().io_stats_incremental();
        let batch = heuristic.try_into_batch().await.unwrap();
        let io_stats = dataset.table_state.storage.as_ref().io_stats_incremental();
        assert_eq!(batch.num_rows(), matches, "{filter}");
        assert_io_lt!(
            io_stats,
            read_bytes,
            (matches as u64 + 2) * VALUE_LEN * 2,
            "{filter}"
        );
        let early = scan(filter, &["key", "blob"], MaterializationStyle::AllEarly)
            .try_into_batch()
            .await
            .unwrap();
        // Same rows in the same order as the one-pass read.
        assert_eq!(batch, early, "{filter}");
    }

    // A projection without the filter column, and one asking for `_rowid`.
    let filter = "key IN (6, 2006, 4020, 4021)";
    let blobs = scan(filter, &["blob"], MaterializationStyle::Heuristic)
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(blobs.schema().fields().len(), 1);
    assert_eq!(blobs.num_rows(), 3);
    let with_row_id = |style| {
        let mut scan = scan(filter, &["key", "blob"], style);
        scan.with_row_id();
        scan
    };
    let heuristic = with_row_id(MaterializationStyle::Heuristic);
    let plan = heuristic.explain_plan(false).await.unwrap();
    assert!(plan.contains("source=stream(_rowaddr)"), "{plan}");
    let batch = heuristic.try_into_batch().await.unwrap();
    assert_eq!(batch.num_rows(), 3);
    assert!(batch.column_by_name(ROW_ADDR).is_none());
    let early = with_row_id(MaterializationStyle::AllEarly);
    let plan = early.explain_plan(false).await.unwrap();
    assert!(
        !plan.contains("source=stream") && !plan.contains("AddRowId"),
        "{plan}"
    );
    assert_eq!(batch, early.try_into_batch().await.unwrap());
    // Fragments 0, 1 and 2 hold 64 rows each; the matches are rows 3, 3 and 10.
    let expected_row_ids = if stable_row_ids {
        vec![3, 64 + 3, 128 + 10]
    } else {
        vec![3, (1 << 32) + 3, (2 << 32) + 10]
    };
    let row_ids = batch[ROW_ID].as_primitive::<UInt64Type>().values().to_vec();
    assert_eq!(row_ids, expected_row_ids);

    // A projection with nothing to defer keeps the one-pass read, `_rowid` included.
    let mut narrow = scan(filter, &["key"], MaterializationStyle::Heuristic);
    narrow.with_row_id();
    let plan = narrow.explain_plan(false).await.unwrap();
    assert!(
        !plan.contains("source=stream") && !plan.contains("AddRowId"),
        "{plan}"
    );

    // A scan of indexed fragments only keeps the one-pass read.
    let mut indexed_only = scan(filter, &["key", "blob"], MaterializationStyle::Heuristic);
    indexed_only.with_fragments(vec![indexed]);
    let plan = indexed_only.explain_plan(false).await.unwrap();
    assert!(!plan.contains("source=stream"), "{plan}");
    assert_eq!(indexed_only.try_into_batch().await.unwrap().num_rows(), 1);
}

#[tokio::test]
async fn test_blob_all_binary_late_materialization() {
    // A selective filter that projects a blob column with `blob_handling=all_binary`
    // must late-materialize the blob (take only the matched rows) rather than eagerly
    // reading the whole column. Blobs returned as descriptions stay eager (they are
    // tiny), but full binary values should follow the width-based heuristic like any
    // other wide column.
    use lance_io::assert_io_lt;
    use lance_table::io::commit::RenameCommitHandler;

    // 8KB stays under the 64KB inline threshold, so the blob is a normal column in
    // the data file rather than a dedicated blob file.
    let blob_meta = HashMap::from([("lance-encoding:blob".to_string(), "true".to_string())]);
    let blobs = array::rand_fixedbin(ByteCount::from(8 * 1024), true).with_metadata(blob_meta);
    let data = gen_batch()
        .col("filterme", array::step::<UInt64Type>())
        .col("blobs", blobs)
        .into_reader_rows(RowCount::from(500), BatchCount::from(8));

    let dataset = Dataset::write(
        data,
        "memory://test",
        Some(WriteParams {
            commit_handler: Some(Arc::new(RenameCommitHandler)),
            data_storage_version: Some(LanceFileVersion::V2_1),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    // Baseline: read the blob column as binary for the whole table.
    let _ = dataset.table_state.storage.as_ref().io_stats_incremental(); // reset
    dataset
        .scan()
        .project(&["blobs"])
        .unwrap()
        .blob_handling(BlobHandling::AllBinary)
        .try_into_batch()
        .await
        .unwrap();
    let full_scan_bytes = dataset
        .table_state
        .storage
        .as_ref()
        .io_stats_incremental()
        .read_bytes;

    // A filter matching a single row out of 4000 should read far less than the whole
    // column: only the filter leaf plus the one materialized blob.
    dataset
        .scan()
        .project(&["blobs"])
        .unwrap()
        .blob_handling(BlobHandling::AllBinary)
        .filter("filterme = 100")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let io_stats = dataset.table_state.storage.as_ref().io_stats_incremental();
    assert_io_lt!(io_stats, read_bytes, full_scan_bytes);
}

#[tokio::test]
async fn test_nested_blob_all_binary_late_materialization() {
    // Same as above, but the blob is a leaf *inside* a struct and the filter is on a
    // sibling leaf. Materialization is decided per leaf (fields_pre_order), so the
    // nested blob must late-materialize under `all_binary` just like a top-level one.
    use lance_io::assert_io_lt;
    use lance_table::io::commit::RenameCommitHandler;

    let blob_meta = HashMap::from([("lance-encoding:blob".to_string(), "true".to_string())]);
    let a_field = ArrowField::new("a", DataType::Int32, false);
    let blob_field = ArrowField::new("blob", DataType::LargeBinary, false).with_metadata(blob_meta);
    let struct_fields: Fields = vec![a_field, blob_field].into();
    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "s",
        DataType::Struct(struct_fields.clone()),
        false,
    )]));

    let rows_per_batch = 500usize;
    let batches: Vec<RecordBatch> = (0..8)
        .map(|b| {
            let base = (b * rows_per_batch) as i32;
            let a = Arc::new(Int32Array::from_iter_values(
                base..base + rows_per_batch as i32,
            ));
            // Vary the payload per row so it does not collapse under compression.
            let blobs: Vec<Vec<u8>> = (0..rows_per_batch)
                .map(|r| {
                    let seed = (base as usize + r).wrapping_mul(2654435761);
                    (0usize..8 * 1024)
                        .map(|i| (i.wrapping_mul(31).wrapping_add(seed) & 0xff) as u8)
                        .collect()
                })
                .collect();
            let blob = Arc::new(arrow_array::LargeBinaryArray::from_iter_values(
                blobs.iter().map(|v| v.as_slice()),
            ));
            let s = StructArray::new(struct_fields.clone(), vec![a, blob as ArrayRef], None);
            RecordBatch::try_new(schema.clone(), vec![Arc::new(s)]).unwrap()
        })
        .collect();

    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema.clone());
    let dataset = Dataset::write(
        reader,
        "memory://test",
        Some(WriteParams {
            commit_handler: Some(Arc::new(RenameCommitHandler)),
            data_storage_version: Some(LanceFileVersion::V2_1),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let _ = dataset.table_state.storage.as_ref().io_stats_incremental(); // reset
    dataset
        .scan()
        .project(&["s"])
        .unwrap()
        .blob_handling(BlobHandling::AllBinary)
        .try_into_batch()
        .await
        .unwrap();
    let full_scan_bytes = dataset
        .table_state
        .storage
        .as_ref()
        .io_stats_incremental()
        .read_bytes;

    dataset
        .scan()
        .project(&["s"])
        .unwrap()
        .blob_handling(BlobHandling::AllBinary)
        .filter("s.a = 100")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let io_stats = dataset.table_state.storage.as_ref().io_stats_incremental();
    assert_io_lt!(io_stats, read_bytes, full_scan_bytes);
}

#[rstest]
#[tokio::test]
async fn test_project_nested(
    #[values(LanceFileVersion::Legacy, LanceFileVersion::Stable)]
    data_storage_version: LanceFileVersion,
) -> Result<()> {
    let struct_i_field = ArrowField::new("i", DataType::Int32, true);
    let struct_o_field = ArrowField::new("o", DataType::Utf8, true);
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new(
            "struct",
            DataType::Struct(vec![struct_i_field.clone(), struct_o_field.clone()].into()),
            true,
        ),
        ArrowField::new("s", DataType::Utf8, true),
    ]));

    let input_batches: Vec<RecordBatch> = (0..5)
        .map(|i| {
            let struct_i_arr: Arc<Int32Array> =
                Arc::new(Int32Array::from_iter_values(i * 20..(i + 1) * 20));
            let struct_o_arr: Arc<StringArray> = Arc::new(StringArray::from_iter_values(
                (i * 20..(i + 1) * 20).map(|v| format!("o-{:02}", v)),
            ));
            RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(StructArray::from(vec![
                        (Arc::new(struct_i_field.clone()), struct_i_arr as ArrayRef),
                        (Arc::new(struct_o_field.clone()), struct_o_arr as ArrayRef),
                    ])),
                    Arc::new(StringArray::from_iter_values(
                        (i * 20..(i + 1) * 20).map(|v| format!("s-{}", v)),
                    )),
                ],
            )
            .unwrap()
        })
        .collect();
    let batches =
        RecordBatchIterator::new(input_batches.clone().into_iter().map(Ok), schema.clone());
    let test_dir = TempStrDir::default();
    let test_uri = &test_dir;
    let write_params = WriteParams {
        max_rows_per_file: 40,
        max_rows_per_group: 10,
        data_storage_version: Some(data_storage_version),
        ..Default::default()
    };
    Dataset::write(batches, test_uri, Some(write_params))
        .await
        .unwrap();

    let dataset = Dataset::open(test_uri).await.unwrap();

    let batches = dataset
        .scan()
        .project(&["struct.i"])
        .unwrap()
        .try_into_stream()
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    let batch = concat_batches(&batches[0].schema(), &batches).unwrap();
    assert!(batch.column_by_name("struct.i").is_some());
    Ok(())
}

#[rstest]
#[tokio::test]
async fn test_plans(
    #[values(LanceFileVersion::Legacy, LanceFileVersion::Stable)]
    data_storage_version: LanceFileVersion,
    #[values(false, true)] stable_row_id: bool,
) -> Result<()> {
    // Create a vector dataset

    use lance_index::scalar::inverted::query::BoostQuery;
    let dim = 256;
    let mut dataset =
        TestVectorDataset::new_with_dimension(data_storage_version, stable_row_id, dim).await?;
    let lance_schema = dataset.dataset.schema();

    // Scans
    // ---------------------------------------------------------------------
    // V2 writer does not use LancePushdownScan
    if data_storage_version == LanceFileVersion::Legacy {
        log::info!("Test case: Pushdown scan");
        assert_plan_equals(
            &dataset.dataset,
            |scan| scan.project(&["s"])?.filter("i > 10 and i < 20"),
            "LancePushdownScan: uri=..., projection=[s], predicate=i > Int32(10) AND i < Int32(20), row_id=false, row_addr=false, ordered=true"
        ).await?;
    }

    log::info!("Test case: Project and filter");
    let expected = if data_storage_version == LanceFileVersion::Legacy {
        "ProjectionExec: expr=[s@2 as s]
  Take: columns=\"i, _rowid, (s)\"
CoalesceBatchesExec: target_batch_size=8192
  FilterExec: i@0 > 10 AND i@0 < 20
    LanceScan: uri..., projection=[i], row_id=true, row_addr=false, ordered=true, range=None"
    } else {
        "ProjectionExec: expr=[s@2 as s]
  LanceRead: uri=..., projection=[s], source=stream(_rowid)
LanceRead: ..., projection=[i], num_fragments=2, range_before=None, range_after=None, row_id=true, row_addr=false, full_filter=i > Int32(10) AND i < Int32(20), refine_filter=i > Int32(10) AND i < Int32(20)"
    };
    assert_plan_equals(
        &dataset.dataset,
        |scan| {
            scan.use_stats(false)
                .project(&["s"])?
                .filter("i > 10 and i < 20")
        },
        expected,
    )
    .await?;

    // Integer fields will be eagerly materialized while string/vec fields
    // are not.
    log::info!("Test case: Late materialization");
    let expected = if data_storage_version == LanceFileVersion::Legacy {
        "ProjectionExec: expr=[i@0 as i, s@1 as s, vec@3 as vec]
        Take: columns=\"i, s, _rowid, (vec)\"
          CoalesceBatchesExec: target_batch_size=8192
            FilterExec: s@1 IS NOT NULL
              LanceScan: uri..., projection=[i, s], row_id=true, row_addr=false, ordered=true, range=None"
    } else {
        "ProjectionExec: expr=[i@0 as i, s@1 as s, vec@3 as vec]
  LanceRead: uri=..., projection=[vec], source=stream(_rowid)
LanceRead: uri=..., projection=[i, s], num_fragments=2, range_before=None, range_after=None, \
row_id=true, row_addr=false, full_filter=s IS NOT NULL, refine_filter=s IS NOT NULL"
    };
    assert_plan_equals(
        &dataset.dataset,
        |scan| scan.use_stats(false).filter("s IS NOT NULL"),
        expected,
    )
    .await?;

    // Custom materialization
    log::info!("Test case: Custom materialization (all early)");
    let expected = if data_storage_version == LanceFileVersion::Legacy {
        "ProjectionExec: expr=[i@0 as i, s@1 as s, vec@2 as vec]
  FilterExec: s@1 IS NOT NULL
LanceScan: uri..., projection=[i, s, vec], row_id=true, row_addr=false, ordered=true, range=None"
    } else {
        "ProjectionExec: expr=[i@0 as i, s@1 as s, vec@2 as vec]
  LanceRead: uri=..., projection=[i, s, vec], num_fragments=2, range_before=None, \
  range_after=None, row_id=true, row_addr=false, full_filter=s IS NOT NULL, refine_filter=s IS NOT NULL"
    };
    assert_plan_equals(
        &dataset.dataset,
        |scan| {
            scan.use_stats(false)
                .materialization_style(MaterializationStyle::AllEarly)
                .filter("s IS NOT NULL")
        },
        expected,
    )
    .await?;

    log::info!("Test case: Custom materialization 2 (all late)");
    let expected = if data_storage_version == LanceFileVersion::Legacy {
        "ProjectionExec: expr=[i@2 as i, s@0 as s, vec@3 as vec]
  Take: columns=\"s, _rowid, (i), (vec)\"
CoalesceBatchesExec: target_batch_size=8192
  FilterExec: s@0 IS NOT NULL
    LanceScan: uri..., projection=[s], row_id=true, row_addr=false, ordered=true, range=None"
    } else {
        "ProjectionExec: expr=[i@2 as i, s@0 as s, vec@3 as vec]
  LanceRead: uri=..., projection=[i, vec], source=stream(_rowid)
LanceRead: uri=..., projection=[s], num_fragments=2, range_before=None, \
range_after=None, row_id=true, row_addr=false, full_filter=s IS NOT NULL, refine_filter=s IS NOT NULL"
    };
    assert_plan_equals(
        &dataset.dataset,
        |scan| {
            scan.use_stats(false)
                .materialization_style(MaterializationStyle::AllLate)
                .filter("s IS NOT NULL")
        },
        expected,
    )
    .await?;

    log::info!("Test case: Custom materialization 3 (mixed)");
    let expected = if data_storage_version == LanceFileVersion::Legacy {
        "ProjectionExec: expr=[i@3 as i, s@0 as s, vec@1 as vec]
  Take: columns=\"s, vec, _rowid, (i)\"
CoalesceBatchesExec: target_batch_size=8192
  FilterExec: s@0 IS NOT NULL
    LanceScan: uri..., projection=[s, vec], row_id=true, row_addr=false, ordered=true, range=None"
    } else {
        "ProjectionExec: expr=[i@3 as i, s@0 as s, vec@1 as vec]
  LanceRead: uri=..., projection=[i], source=stream(_rowid)
LanceRead: uri=..., projection=[s, vec], num_fragments=2, range_before=None, range_after=None, \
row_id=true, row_addr=false, full_filter=s IS NOT NULL, refine_filter=s IS NOT NULL"
    };
    assert_plan_equals(
        &dataset.dataset,
        |scan| {
            scan.use_stats(false)
                .materialization_style(
                    MaterializationStyle::all_early_except(&["i"], lance_schema).unwrap(),
                )
                .filter("s IS NOT NULL")
        },
        expected,
    )
    .await?;

    log::info!("Test case: Scan out of order");
    let expected = if data_storage_version == LanceFileVersion::Legacy {
        "LanceScan: uri=..., projection=[s], row_id=true, row_addr=false, ordered=false, range=None"
    } else {
        "LanceRead: uri=..., projection=[s], num_fragments=2, range_before=None, range_after=None, row_id=true, \
        row_addr=false, full_filter=--, refine_filter=--"
    };
    assert_plan_equals(
        &dataset.dataset,
        |scan| Ok(scan.project(&["s"])?.with_row_id().scan_in_order(false)),
        expected,
    )
    .await?;

    // KNN
    // ---------------------------------------------------------------------
    let q: Float32Array = (32..32 + dim).map(|v| v as f32).collect();
    log::info!("Test case: Basic KNN");
    let expected = if data_storage_version == LanceFileVersion::Legacy {
        "ProjectionExec: expr=[i@3 as i, s@4 as s, vec@0 as vec, _distance@2 as _distance]
  Take: columns=\"vec, _rowid, _distance, (i), (s)\"
CoalesceBatchesExec: target_batch_size=8192
  FilterExec: _distance@2 IS NOT NULL
    SortExec: TopK(fetch=5), expr=...
      KNNVectorDistance: metric=l2
        LanceScan: uri=..., projection=[vec], row_id=true, row_addr=false, ordered=false, range=None"
    } else {
        "ProjectionExec: expr=[i@3 as i, s@4 as s, vec@0 as vec, _distance@2 as _distance]
  LanceRead: uri=..., projection=[i, s], source=stream(_rowid)
FilterExec: _distance@2 IS NOT NULL
  SortExec: TopK(fetch=5), expr=...
    KNNVectorDistance: metric=l2
      LanceRead: uri=..., projection=[vec], num_fragments=2, range_before=None, range_after=None, \
      row_id=true, row_addr=false, full_filter=--, refine_filter=--"
    };
    assert_plan_equals(
        &dataset.dataset,
        |scan| scan.nearest("vec", &q, 5),
        expected,
    )
    .await?;

    // KNN + Limit (arguably the user, or us, should fold the limit into the KNN but we don't today)
    // ---------------------------------------------------------------------
    let q: Float32Array = (32..32 + dim).map(|v| v as f32).collect();
    log::info!("Test case: KNN with extraneous limit");
    let expected = if data_storage_version == LanceFileVersion::Legacy {
        "ProjectionExec: expr=[i@3 as i, s@4 as s, vec@0 as vec, _distance@2 as _distance]
  Take: columns=\"vec, _rowid, _distance, (i), (s)\"
CoalesceBatchesExec: target_batch_size=8192
  GlobalLimitExec: skip=0, fetch=1
    FilterExec: _distance@2 IS NOT NULL
      SortExec: TopK(fetch=5), expr=...
        KNNVectorDistance: metric=l2
          LanceScan: uri=..., projection=[vec], row_id=true, row_addr=false, ordered=false, range=None"
    } else {
        "ProjectionExec: expr=[i@3 as i, s@4 as s, vec@0 as vec, _distance@2 as _distance]
  LanceRead: uri=..., projection=[i, s], source=stream(_rowid)
GlobalLimitExec: skip=0, fetch=1
  FilterExec: _distance@2 IS NOT NULL
    SortExec: TopK(fetch=5), expr=...
      KNNVectorDistance: metric=l2
        LanceRead: uri=..., projection=[vec], num_fragments=2, range_before=None, range_after=None, \
        row_id=true, row_addr=false, full_filter=--, refine_filter=--"
    };
    assert_plan_equals(
        &dataset.dataset,
        |scan| scan.nearest("vec", &q, 5)?.limit(Some(1), None),
        expected,
    )
    .await?;

    log::info!("Test case: KNN with prefilter");
    let expected = if data_storage_version == LanceFileVersion::Legacy {
        "ProjectionExec: expr=[i@0 as i, s@4 as s, vec@1 as vec, _distance@3 as _distance]
  Take: columns=\"i, vec, _rowid, _distance, (s)\"
CoalesceBatchesExec: target_batch_size=8192
  FilterExec: _distance@3 IS NOT NULL
    SortExec: TopK(fetch=5), expr=...
      KNNVectorDistance: metric=l2
        FilterExec: i@0 > 10
          LanceScan: uri=..., projection=[i, vec], row_id=true, row_addr=false, ordered=false, range=None"
    } else {
        "ProjectionExec: expr=[i@0 as i, s@4 as s, vec@1 as vec, _distance@3 as _distance]
  LanceRead: uri=..., projection=[s], source=stream(_rowid)
FilterExec: _distance@3 IS NOT NULL
  SortExec: TopK(fetch=5), expr=...
    KNNVectorDistance: metric=l2
      LanceRead: uri=..., projection=[i, vec], num_fragments=2, range_before=None, range_after=None, \
      row_id=true, row_addr=false, full_filter=i > Int32(10), refine_filter=i > Int32(10)"
    };
    assert_plan_equals(
        &dataset.dataset,
        |scan| scan.nearest("vec", &q, 5)?.prefilter(true).filter("i > 10"),
        expected,
    )
    .await?;

    // ANN
    // ---------------------------------------------------------------------
    dataset.make_vector_index().await?;
    log::info!("Test case: Basic ANN");
    let expected = if data_storage_version == LanceFileVersion::Legacy {
        "ProjectionExec: expr=[i@2 as i, s@3 as s, vec@4 as vec, _distance@0 as _distance]
  Take: columns=\"_distance, _rowid, (i), (s), (vec)\"
CoalesceBatchesExec: target_batch_size=8192
  SortExec: TopK(fetch=42), expr=...
    ANNSubIndex: name=..., k=42, deltas=1, metric=L2
      ANNIvfPartition: uuid=..., minimum_nprobes=1, maximum_nprobes=None, deltas=1"
    } else {
        "ProjectionExec: expr=[i@2 as i, s@3 as s, vec@4 as vec, _distance@0 as _distance]
  LanceRead: uri=..., projection=[i, s, vec], source=stream(_rowid)
SortExec: TopK(fetch=42), expr=...
  ANNSubIndex: name=..., k=42, deltas=1, metric=L2
    ANNIvfPartition: uuid=..., minimum_nprobes=1, maximum_nprobes=None, deltas=1"
    };
    assert_plan_equals(
        &dataset.dataset,
        |scan| scan.nearest("vec", &q, 42),
        expected,
    )
    .await?;

    log::info!("Test case: ANN with refine");
    let expected = if data_storage_version == LanceFileVersion::Legacy {
        "ProjectionExec: expr=[i@3 as i, s@4 as s, vec@1 as vec, _distance@2 as _distance]
  Take: columns=\"_rowid, vec, _distance, (i), (s)\"
CoalesceBatchesExec: target_batch_size=8192
  FilterExec: _distance@... IS NOT NULL
    SortExec: TopK(fetch=10), expr=...
      KNNVectorDistance: metric=l2
        Take: columns=\"_distance, _rowid, (vec)\"
          CoalesceBatchesExec: target_batch_size=8192
            SortExec: TopK(fetch=40), expr=...
              ANNSubIndex: name=..., k=40, deltas=1, metric=L2
                ANNIvfPartition: uuid=..., minimum_nprobes=1, maximum_nprobes=None, deltas=1"
    } else {
        "ProjectionExec: expr=[i@3 as i, s@4 as s, vec@1 as vec, _distance@2 as _distance]
  LanceRead: uri=..., projection=[i, s], source=stream(_rowid)
FilterExec: _distance@... IS NOT NULL
  SortExec: TopK(fetch=10), expr=...
    KNNVectorDistance: metric=l2
      LanceRead: uri=..., projection=[vec], source=stream(_rowid)
        SortExec: TopK(fetch=40), expr=...
          ANNSubIndex: name=..., k=40, deltas=1, metric=L2
            ANNIvfPartition: uuid=..., minimum_nprobes=1, maximum_nprobes=None, deltas=1"
    };
    assert_plan_equals(
        &dataset.dataset,
        |scan| Ok(scan.nearest("vec", &q, 10)?.refine(4)),
        expected,
    )
    .await?;

    // use_index = False -> same plan as KNN
    log::info!("Test case: ANN with index disabled");
    let expected = if data_storage_version == LanceFileVersion::Legacy {
        "ProjectionExec: expr=[i@3 as i, s@4 as s, vec@0 as vec, _distance@2 as _distance]
  Take: columns=\"vec, _rowid, _distance, (i), (s)\"
CoalesceBatchesExec: target_batch_size=8192
  FilterExec: _distance@... IS NOT NULL
    SortExec: TopK(fetch=13), expr=...
      KNNVectorDistance: metric=l2
        LanceScan: uri=..., projection=[vec], row_id=true, row_addr=false, ordered=false, range=None"
    } else {
        "ProjectionExec: expr=[i@3 as i, s@4 as s, vec@0 as vec, _distance@2 as _distance]
  LanceRead: uri=..., projection=[i, s], source=stream(_rowid)
FilterExec: _distance@... IS NOT NULL
  SortExec: TopK(fetch=13), expr=...
    KNNVectorDistance: metric=l2
      LanceRead: uri=..., projection=[vec], num_fragments=2, range_before=None, range_after=None, \
      row_id=true, row_addr=false, full_filter=--, refine_filter=--"
    };
    assert_plan_equals(
        &dataset.dataset,
        |scan| Ok(scan.nearest("vec", &q, 13)?.use_index(false)),
        expected,
    )
    .await?;

    log::info!("Test case: ANN with postfilter");
    let expected = if data_storage_version == LanceFileVersion::Legacy {
        "ProjectionExec: expr=[s@3 as s, vec@4 as vec, _distance@0 as _distance, _rowid@1 as _rowid]
  Take: columns=\"_distance, _rowid, i, (s), (vec)\"
CoalesceBatchesExec: target_batch_size=8192
  FilterExec: i@2 > 10
    Take: columns=\"_distance, _rowid, (i)\"
      CoalesceBatchesExec: target_batch_size=8192
        SortExec: TopK(fetch=17), expr=...
          ANNSubIndex: name=..., k=17, deltas=1, metric=L2
            ANNIvfPartition: uuid=..., minimum_nprobes=1, maximum_nprobes=None, deltas=1"
    } else {
        "ProjectionExec: expr=[s@3 as s, vec@4 as vec, _distance@0 as _distance, _rowid@1 as _rowid]
  LanceRead: uri=..., projection=[s, vec], source=stream(_rowid)
FilterExec: i@2 > 10
  LanceRead: uri=..., projection=[i], source=stream(_rowid)
    SortExec: TopK(fetch=17), expr=...
      ANNSubIndex: name=..., k=17, deltas=1, metric=L2
        ANNIvfPartition: uuid=..., minimum_nprobes=1, maximum_nprobes=None, deltas=1"
    };
    assert_plan_equals(
        &dataset.dataset,
        |scan| {
            Ok(scan
                .nearest("vec", &q, 17)?
                .filter("i > 10")?
                .project(&["s", "vec"])?
                .with_row_id())
        },
        expected,
    )
    .await?;

    log::info!("Test case: ANN with prefilter");
    let expected = if data_storage_version == LanceFileVersion::Legacy {
        "ProjectionExec: expr=[i@2 as i, s@3 as s, vec@4 as vec, _distance@0 as _distance]
  Take: columns=\"_distance, _rowid, (i), (s), (vec)\"
CoalesceBatchesExec: target_batch_size=8192
  SortExec: TopK(fetch=17), expr=...
    ANNSubIndex: name=..., k=17, deltas=1, metric=L2
      ANNIvfPartition: uuid=..., minimum_nprobes=1, maximum_nprobes=None, deltas=1
      FilterExec: i@0 > 10
        LanceScan: uri=..., projection=[i], row_id=true, row_addr=false, ordered=false, range=None"
    } else {
        "ProjectionExec: expr=[i@2 as i, s@3 as s, vec@4 as vec, _distance@0 as _distance]
  LanceRead: uri=..., projection=[i, s, vec], source=stream(_rowid)
SortExec: TopK(fetch=17), expr=...
  ANNSubIndex: name=..., k=17, deltas=1, metric=L2
    ANNIvfPartition: uuid=..., minimum_nprobes=1, maximum_nprobes=None, deltas=1
    LanceRead: uri=..., projection=[], num_fragments=2, range_before=None, range_after=None, \
    row_id=true, row_addr=false, full_filter=i > Int32(10), refine_filter=i > Int32(10)
"
    };
    assert_plan_equals(
        &dataset.dataset,
        |scan| {
            Ok(scan
                .nearest("vec", &q, 17)?
                .filter("i > 10")?
                .prefilter(true))
        },
        expected,
    )
    .await?;

    dataset.append_new_data().await?;
    log::info!("Test case: Combined KNN/ANN");
    let expected = if data_storage_version == LanceFileVersion::Legacy {
        "ProjectionExec: expr=[i@3 as i, s@4 as s, vec@1 as vec, _distance@2 as _distance]
  Take: columns=\"_rowid, vec, _distance, (i), (s)\"
CoalesceBatchesExec: target_batch_size=8192
  FilterExec: _distance@... IS NOT NULL
    SortExec: TopK(fetch=6), expr=...
      KNNVectorDistance: metric=l2
        CoalescePartitionsExec
          UnionExec
            ProjectionExec: expr=[_distance@2 as _distance, _rowid@1 as _rowid, vec@0 as vec]
              FilterExec: _distance@... IS NOT NULL
                SortExec: TopK(fetch=6), expr=...
                  KNNVectorDistance: metric=l2
                    LanceScan: uri=..., projection=[vec], row_id=true, row_addr=false, ordered=false, range=None
            Take: columns=\"_distance, _rowid, (vec)\"
              CoalesceBatchesExec: target_batch_size=8192
                SortExec: TopK(fetch=6), expr=...
                  ANNSubIndex: name=..., k=6, deltas=1, metric=L2
                    ANNIvfPartition: uuid=..., minimum_nprobes=1, maximum_nprobes=None, deltas=1"
    } else {
        "ProjectionExec: expr=[i@3 as i, s@4 as s, vec@1 as vec, _distance@2 as _distance]
  LanceRead: uri=..., projection=[i, s], source=stream(_rowid)
FilterExec: _distance@... IS NOT NULL
  SortExec: TopK(fetch=6), expr=...
    KNNVectorDistance: metric=l2
      CoalescePartitionsExec
        UnionExec
          ProjectionExec: expr=[_distance@2 as _distance, _rowid@1 as _rowid, vec@0 as vec]
            FilterExec: _distance@... IS NOT NULL
              SortExec: TopK(fetch=6), expr=...
                KNNVectorDistance: metric=l2
                  LanceScan: uri=..., projection=[vec], row_id=true, row_addr=false, ordered=false, range=None
          LanceRead: uri=..., projection=[vec], source=stream(_rowid)
            SortExec: TopK(fetch=6), expr=...
              ANNSubIndex: name=..., k=6, deltas=1, metric=L2
                ANNIvfPartition: uuid=..., minimum_nprobes=1, maximum_nprobes=None, deltas=1"
    };
    assert_plan_equals(
        &dataset.dataset,
        |scan| scan.nearest("vec", &q, 6),
        // TODO: we could write an optimizer rule to eliminate the last Projection
        // by doing it as part of the last Take. This would likely have minimal impact though.
        expected,
    )
    .await?;

    // new data and with filter
    log::info!("Test case: Combined KNN/ANN with postfilter");
    let expected = if data_storage_version == LanceFileVersion::Legacy {
        "ProjectionExec: expr=[i@3 as i, s@4 as s, vec@1 as vec, _distance@2 as _distance]
  Take: columns=\"_rowid, vec, _distance, i, (s)\"
CoalesceBatchesExec: target_batch_size=8192
  FilterExec: i@3 > 10
    Take: columns=\"_rowid, vec, _distance, (i)\"
      CoalesceBatchesExec: target_batch_size=8192
        FilterExec: _distance@... IS NOT NULL
          SortExec: TopK(fetch=15), expr=...
            KNNVectorDistance: metric=l2
              CoalescePartitionsExec
                UnionExec
                  ProjectionExec: expr=[_distance@2 as _distance, _rowid@1 as _rowid, vec@0 as vec]
                    FilterExec: _distance@... IS NOT NULL
                      SortExec: TopK(fetch=15), expr=...
                        KNNVectorDistance: metric=l2
                          LanceScan: uri=..., projection=[vec], row_id=true, row_addr=false, ordered=false, range=None
                  Take: columns=\"_distance, _rowid, (vec)\"
                    CoalesceBatchesExec: target_batch_size=8192
                      SortExec: TopK(fetch=15), expr=...
                        ANNSubIndex: name=..., k=15, deltas=1, metric=L2
                          ANNIvfPartition: uuid=..., minimum_nprobes=1, maximum_nprobes=None, deltas=1"
    } else {
        "ProjectionExec: expr=[i@3 as i, s@4 as s, vec@1 as vec, _distance@2 as _distance]
  LanceRead: uri=..., projection=[s], source=stream(_rowid)
FilterExec: i@3 > 10
  LanceRead: uri=..., projection=[i], source=stream(_rowid)
    FilterExec: _distance@... IS NOT NULL
      SortExec: TopK(fetch=15), expr=...
        KNNVectorDistance: metric=l2
          CoalescePartitionsExec
            UnionExec
              ProjectionExec: expr=[_distance@2 as _distance, _rowid@1 as _rowid, vec@0 as vec]
                FilterExec: _distance@... IS NOT NULL
                  SortExec: TopK(fetch=15), expr=...
                    KNNVectorDistance: metric=l2
                      LanceScan: uri=..., projection=[vec], row_id=true, row_addr=false, ordered=false, range=None
              LanceRead: uri=..., projection=[vec], source=stream(_rowid)
                SortExec: TopK(fetch=15), expr=...
                  ANNSubIndex: name=..., k=15, deltas=1, metric=L2
                    ANNIvfPartition: uuid=..., minimum_nprobes=1, maximum_nprobes=None, deltas=1"
    };
    assert_plan_equals(
        &dataset.dataset,
        |scan| scan.nearest("vec", &q, 15)?.filter("i > 10"),
        expected,
    )
    .await?;

    // new data and with prefilter
    log::info!("Test case: Combined KNN/ANN with prefilter");
    let expected = if data_storage_version == LanceFileVersion::Legacy {
        "ProjectionExec: expr=[i@3 as i, s@4 as s, vec@1 as vec, _distance@2 as _distance]
  Take: columns=\"_rowid, vec, _distance, (i), (s)\"
CoalesceBatchesExec: target_batch_size=8192
  FilterExec: _distance@... IS NOT NULL
    SortExec: TopK(fetch=5), expr=...
      KNNVectorDistance: metric=l2
        CoalescePartitionsExec
          UnionExec
            ProjectionExec: expr=[_distance@3 as _distance, _rowid@2 as _rowid, vec@0 as vec]
              FilterExec: _distance@... IS NOT NULL
                SortExec: TopK(fetch=5), expr=...
                  KNNVectorDistance: metric=l2
                    FilterExec: i@1 > 10
                      LanceScan: uri=..., projection=[vec, i], row_id=true, row_addr=false, ordered=false, range=None
            Take: columns=\"_distance, _rowid, (vec)\"
              CoalesceBatchesExec: target_batch_size=8192
                SortExec: TopK(fetch=5), expr=...
                  ANNSubIndex: name=..., k=5, deltas=1, metric=L2
                    ANNIvfPartition: uuid=..., minimum_nprobes=1, maximum_nprobes=None, deltas=1
                    FilterExec: i@0 > 10
                      LanceScan: uri=..., projection=[i], row_id=true, row_addr=false, ordered=false, range=None"
    } else {
        "ProjectionExec: expr=[i@3 as i, s@4 as s, vec@1 as vec, _distance@2 as _distance]
  LanceRead: uri=..., projection=[i, s], source=stream(_rowid)
FilterExec: _distance@... IS NOT NULL
  SortExec: TopK(fetch=5), expr=...
    KNNVectorDistance: metric=l2
      CoalescePartitionsExec
        UnionExec
          ProjectionExec: expr=[_distance@3 as _distance, _rowid@2 as _rowid, vec@0 as vec]
            FilterExec: _distance@... IS NOT NULL
              SortExec: TopK(fetch=5), expr=...
                KNNVectorDistance: metric=l2
                  FilterExec: i@1 > 10
                    LanceScan: uri=..., projection=[vec, i], row_id=true, row_addr=false, ordered=false, range=None
          LanceRead: uri=..., projection=[vec], source=stream(_rowid)
            SortExec: TopK(fetch=5), expr=...
              ANNSubIndex: name=..., k=5, deltas=1, metric=L2
                ANNIvfPartition: uuid=..., minimum_nprobes=1, maximum_nprobes=None, deltas=1
                LanceRead: uri=..., projection=[], num_fragments=2, range_before=None, range_after=None, \
                  row_id=true, row_addr=false, full_filter=i > Int32(10), refine_filter=i > Int32(10)"
    };
    assert_plan_equals(
        &dataset.dataset,
        |scan| {
            Ok(scan
                .nearest("vec", &q, 5)?
                .filter("i > 10")?
                .prefilter(true))
        },
        // TODO: i is scanned on both sides but is projected away mid-plan
        // only to be taken again later. We should fix this.
        expected,
    )
    .await?;

    // ANN with scalar index
    // ---------------------------------------------------------------------
    // Make sure both indices are up-to-date to start
    dataset.make_vector_index().await?;
    dataset.make_scalar_index().await?;

    log::info!("Test case: ANN with scalar index");
    let expected = if data_storage_version == LanceFileVersion::Legacy {
        "ProjectionExec: expr=[i@2 as i, s@3 as s, vec@4 as vec, _distance@0 as _distance]
  Take: columns=\"_distance, _rowid, (i), (s), (vec)\"
CoalesceBatchesExec: target_batch_size=8192
  SortExec: TopK(fetch=5), expr=...
    ANNSubIndex: name=..., k=5, deltas=1, metric=L2
      ANNIvfPartition: uuid=..., minimum_nprobes=1, maximum_nprobes=None, deltas=1
      ScalarIndexQuery: query=[i > 10]@i_idx(BTree)"
    } else {
        "ProjectionExec: expr=[i@2 as i, s@3 as s, vec@4 as vec, _distance@0 as _distance]
  LanceRead: uri=..., projection=[i, s, vec], source=stream(_rowid)
SortExec: TopK(fetch=5), expr=...
  ANNSubIndex: name=..., k=5, deltas=1, metric=L2
    ANNIvfPartition: uuid=..., minimum_nprobes=1, maximum_nprobes=None, deltas=1
    ScalarIndexQuery: query=[i > 10]@i_idx(BTree)"
    };
    assert_plan_equals(
        &dataset.dataset,
        |scan| {
            Ok(scan
                .nearest("vec", &q, 5)?
                .filter("i > 10")?
                .prefilter(true))
        },
        expected,
    )
    .await?;

    log::info!("Test case: ANN with scalar index disabled");
    let expected = if data_storage_version == LanceFileVersion::Legacy {
        "ProjectionExec: expr=[i@2 as i, s@3 as s, vec@4 as vec, _distance@0 as _distance]
  Take: columns=\"_distance, _rowid, (i), (s), (vec)\"
CoalesceBatchesExec: target_batch_size=8192
  SortExec: TopK(fetch=5), expr=...
    ANNSubIndex: name=..., k=5, deltas=1, metric=L2
      ANNIvfPartition: uuid=..., minimum_nprobes=1, maximum_nprobes=None, deltas=1
      FilterExec: i@0 > 10
        LanceScan: uri=..., projection=[i], row_id=true, row_addr=false, ordered=false, range=None"
    } else {
        "ProjectionExec: expr=[i@2 as i, s@3 as s, vec@4 as vec, _distance@0 as _distance]
  LanceRead: uri=..., projection=[i, s, vec], source=stream(_rowid)
SortExec: TopK(fetch=5), expr=...
  ANNSubIndex: name=..., k=5, deltas=1, metric=L2
    ANNIvfPartition: uuid=..., minimum_nprobes=1, maximum_nprobes=None, deltas=1
    LanceRead: uri=..., projection=[], num_fragments=3, range_before=None, \
    range_after=None, row_id=true, row_addr=false, full_filter=i > Int32(10), refine_filter=i > Int32(10)"
    };
    assert_plan_equals(
        &dataset.dataset,
        |scan| {
            Ok(scan
                .nearest("vec", &q, 5)?
                .use_scalar_index(false)
                .filter("i > 10")?
                .prefilter(true))
        },
        expected,
    )
    .await?;

    dataset.append_new_data().await?;

    log::info!("Test case: Combined KNN/ANN with scalar index");
    let expected = if data_storage_version == LanceFileVersion::Legacy {
        "ProjectionExec: expr=[i@3 as i, s@4 as s, vec@1 as vec, _distance@2 as _distance]
  Take: columns=\"_rowid, vec, _distance, (i), (s)\"
CoalesceBatchesExec: target_batch_size=8192
  FilterExec: _distance@... IS NOT NULL
    SortExec: TopK(fetch=8), expr=...
      KNNVectorDistance: metric=l2
        CoalescePartitionsExec
          UnionExec
            ProjectionExec: expr=[_distance@3 as _distance, _rowid@2 as _rowid, vec@0 as vec]
              FilterExec: _distance@... IS NOT NULL
                SortExec: TopK(fetch=8), expr=...
                  KNNVectorDistance: metric=l2
                    FilterExec: i@1 > 10
                      LanceScan: uri=..., projection=[vec, i], row_id=true, row_addr=false, ordered=false, range=None
            Take: columns=\"_distance, _rowid, (vec)\"
              CoalesceBatchesExec: target_batch_size=8192
                SortExec: TopK(fetch=8), expr=...
                  ANNSubIndex: name=..., k=8, deltas=1, metric=L2
                    ANNIvfPartition: uuid=..., minimum_nprobes=1, maximum_nprobes=None, deltas=1
                    ScalarIndexQuery: query=[i > 10]@i_idx(BTree)"
    } else {
        "ProjectionExec: expr=[i@3 as i, s@4 as s, vec@1 as vec, _distance@2 as _distance]
  LanceRead: uri=..., projection=[i, s], source=stream(_rowid)
FilterExec: _distance@... IS NOT NULL
  SortExec: TopK(fetch=8), expr=...
    KNNVectorDistance: metric=l2
      CoalescePartitionsExec
        UnionExec
          ProjectionExec: expr=[_distance@3 as _distance, _rowid@2 as _rowid, vec@0 as vec]
            FilterExec: _distance@... IS NOT NULL
              SortExec: TopK(fetch=8), expr=...
                KNNVectorDistance: metric=l2
                  FilterExec: i@1 > 10
                    LanceScan: uri=..., projection=[vec, i], row_id=true, row_addr=false, ordered=false, range=None
          LanceRead: uri=..., projection=[vec], source=stream(_rowid)
            SortExec: TopK(fetch=8), expr=...
              ANNSubIndex: name=..., k=8, deltas=1, metric=L2
                ANNIvfPartition: uuid=..., minimum_nprobes=1, maximum_nprobes=None, deltas=1
                ScalarIndexQuery: query=[i > 10]@i_idx(BTree)"
    };
    assert_plan_equals(
        &dataset.dataset,
        |scan| {
            Ok(scan
                .nearest("vec", &q, 8)?
                .filter("i > 10")?
                .prefilter(true))
        },
        expected,
    )
    .await?;

    // Update scalar index but not vector index
    log::info!("Test case: Combined KNN/ANN with updated scalar index and outdated vector index");
    let expected = if data_storage_version == LanceFileVersion::Legacy {
        "ProjectionExec: expr=[i@3 as i, s@4 as s, vec@1 as vec, _distance@2 as _distance]
  Take: columns=\"_rowid, vec, _distance, (i), (s)\"
CoalesceBatchesExec: target_batch_size=8192
  FilterExec: _distance@... IS NOT NULL
    SortExec: TopK(fetch=11), expr=...
      KNNVectorDistance: metric=l2
        CoalescePartitionsExec
          UnionExec
            ProjectionExec: expr=[_distance@2 as _distance, _rowid@0 as _rowid, vec@1 as vec]
              FilterExec: _distance@... IS NOT NULL
                SortExec: TopK(fetch=11), expr=...
                  KNNVectorDistance: metric=l2
                    Take: columns=\"_rowid, (vec)\"
                      CoalesceBatchesExec: target_batch_size=8192
                        MaterializeIndex: query=[i > 10]@i_idx(BTree)
            Take: columns=\"_distance, _rowid, (vec)\"
              CoalesceBatchesExec: target_batch_size=8192
                SortExec: TopK(fetch=11), expr=...
                  ANNSubIndex: name=..., k=11, deltas=1, metric=L2
                    ANNIvfPartition: uuid=..., minimum_nprobes=1, maximum_nprobes=None, deltas=1
                    ScalarIndexQuery: query=[i > 10]@i_idx(BTree)"
    } else {
        "ProjectionExec: expr=[i@3 as i, s@4 as s, vec@1 as vec, _distance@2 as _distance]
  LanceRead: uri=..., projection=[i, s], source=stream(_rowid)
FilterExec: _distance@... IS NOT NULL
  SortExec: TopK(fetch=11), expr=...
    KNNVectorDistance: metric=l2
      CoalescePartitionsExec
        UnionExec
          ProjectionExec: expr=[_distance@2 as _distance, _rowid@1 as _rowid, vec@0 as vec]
            FilterExec: _distance@... IS NOT NULL
              SortExec: TopK(fetch=11), expr=...
                KNNVectorDistance: metric=l2
                  LanceRead: uri=..., projection=[vec], num_fragments=1, range_before=None, range_after=None, row_id=true, row_addr=false, full_filter=i > Int32(10), refine_filter=--
                    ScalarIndexQuery: query=[i > 10]@i_idx(BTree), indexed_rows=10/10
          LanceRead: uri=..., projection=[vec], source=stream(_rowid)
            SortExec: TopK(fetch=11), expr=...
              ANNSubIndex: name=..., k=11, deltas=1, metric=L2
                ANNIvfPartition: uuid=..., minimum_nprobes=1, maximum_nprobes=None, deltas=1
                ScalarIndexQuery: query=[i > 10]@i_idx(BTree)"
    };
    dataset.make_scalar_index().await?;
    assert_plan_equals(
        &dataset.dataset,
        |scan| {
            Ok(scan
                .nearest("vec", &q, 11)?
                .filter("i > 10")?
                .prefilter(true))
        },
        expected,
    )
    .await?;

    // Scans with scalar index
    // ---------------------------------------------------------------------
    log::info!("Test case: Filtered read with scalar index");
    let expected = if data_storage_version == LanceFileVersion::Legacy {
        "ProjectionExec: expr=[s@1 as s]
  Take: columns=\"_rowid, (s)\"
CoalesceBatchesExec: target_batch_size=8192
  MaterializeIndex: query=[i > 10]@i_idx(BTree)"
    } else {
        "LanceRead: uri=..., projection=[s], num_fragments=4, range_before=None, \
        range_after=None, row_id=false, row_addr=false, full_filter=i > Int32(10), refine_filter=--
          ScalarIndexQuery: query=[i > 10]@i_idx(BTree), indexed_rows=420/420"
    };
    assert_plan_equals(
        &dataset.dataset,
        |scan| scan.project(&["s"])?.filter("i > 10"),
        expected,
    )
    .await?;

    if data_storage_version != LanceFileVersion::Legacy {
        log::info!("Test case: Filtered read with scalar index disabled (late materialization)");
        assert_plan_equals(
            &dataset.dataset,
            |scan| {
                scan.project(&["s"])?
                    .use_scalar_index(false)
                    .filter("i > 10")
            },
            "ProjectionExec: expr=[s@2 as s]
  LanceRead: uri=..., projection=[s], source=stream(_rowid)
LanceRead: uri=..., projection=[i], num_fragments=4, range_before=None, \
range_after=None, row_id=true, row_addr=false, full_filter=i > Int32(10), refine_filter=i > Int32(10)",
        )
        .await?;
    }

    log::info!("Test case: Empty projection");
    let expected = if data_storage_version == LanceFileVersion::Legacy {
        "ProjectionExec: expr=[_rowaddr@0 as _rowaddr]
  AddRowAddrExec
MaterializeIndex: query=[i > 10]@i_idx(BTree)"
    } else {
        "LanceRead: uri=..., projection=[], num_fragments=4, range_before=None, \
        range_after=None, row_id=false, row_addr=true, full_filter=i > Int32(10), refine_filter=--
          ScalarIndexQuery: query=[i > 10]@i_idx(BTree), indexed_rows=420/420"
    };
    assert_plan_equals(
        &dataset.dataset,
        |scan| {
            scan.filter("i > 10")
                .unwrap()
                .with_row_address()
                .project::<&str>(&[])
        },
        expected,
    )
    .await?;

    dataset.append_new_data().await?;
    log::info!("Test case: Combined Scalar/non-scalar filtered read");
    let expected = if data_storage_version == LanceFileVersion::Legacy {
        "ProjectionExec: expr=[s@1 as s]
  UnionExec
Take: columns=\"_rowid, (s)\"
  CoalesceBatchesExec: target_batch_size=8192
    MaterializeIndex: query=[i > 10]@i_idx(BTree)
ProjectionExec: expr=[_rowid@2 as _rowid, s@1 as s]
  FilterExec: i@0 > 10
    LanceScan: uri=..., projection=[i, s], row_id=true, row_addr=false, ordered=false, range=None"
    } else {
        // The appended fragment is filtered before `s` is taken for its matches.
        "ProjectionExec: expr=[s@1 as s]
  LanceRead: uri=..., projection=[s], source=stream(_rowaddr)
    LanceRead: uri=..., projection=[], num_fragments=5, range_before=None, \
    range_after=None, row_id=false, row_addr=true, full_filter=i > Int32(10), refine_filter=--
      ScalarIndexQuery: query=[i > 10]@i_idx(BTree), indexed_rows=420/430"
    };
    assert_plan_equals(
        &dataset.dataset,
        |scan| scan.project(&["s"])?.filter("i > 10"),
        expected,
    )
    .await?;

    log::info!("Test case: Combined Scalar/non-scalar filtered read with empty projection");
    let expected = if data_storage_version == LanceFileVersion::Legacy {
        "ProjectionExec: expr=[_rowaddr@0 as _rowaddr]
  UnionExec
AddRowAddrExec
  MaterializeIndex: query=[i > 10]@i_idx(BTree)
ProjectionExec: expr=[_rowaddr@2 as _rowaddr, _rowid@1 as _rowid]
  FilterExec: i@0 > 10
    LanceScan: uri=..., projection=[i], row_id=true, row_addr=true, ordered=false, range=None"
    } else {
        "LanceRead: uri=..., projection=[], num_fragments=5, range_before=None, \
        range_after=None, row_id=false, row_addr=true, full_filter=i > Int32(10), refine_filter=--
          ScalarIndexQuery: query=[i > 10]@i_idx(BTree), indexed_rows=420/430"
    };
    assert_plan_equals(
        &dataset.dataset,
        |scan| {
            scan.filter("i > 10")
                .unwrap()
                .with_row_address()
                .project::<&str>(&[])
        },
        expected,
    )
    .await?;

    // Scans with dynamic projection
    // When an expression is specified in the projection, the plan should include a ProjectionExec
    log::info!("Test case: Dynamic projection");
    let expected = if data_storage_version == LanceFileVersion::Legacy {
        "ProjectionExec: expr=[regexp_match(s@1, .*) as matches]
  UnionExec
Take: columns=\"_rowid, (s)\"
  CoalesceBatchesExec: target_batch_size=8192
    MaterializeIndex: query=[i > 10]@i_idx(BTree)
ProjectionExec: expr=[_rowid@2 as _rowid, s@1 as s]
  FilterExec: i@0 > 10
    LanceScan: uri=..., row_id=true, row_addr=false, ordered=false, range=None"
    } else {
        "ProjectionExec: expr=[regexp_match(s@1, .*) as matches]
  LanceRead: uri=..., projection=[s], source=stream(_rowaddr)
    LanceRead: uri=..., projection=[], num_fragments=5, range_before=None, \
    range_after=None, row_id=false, row_addr=true, full_filter=i > Int32(10), refine_filter=--
      ScalarIndexQuery: query=[i > 10]@i_idx(BTree), indexed_rows=420/430"
    };
    assert_plan_equals(
        &dataset.dataset,
        |scan| {
            scan.project_with_transform(&[("matches", "regexp_match(s, \".*\")")])?
                .filter("i > 10")
        },
        expected,
    )
    .await?;

    // FTS
    // ---------------------------------------------------------------------
    // All rows are indexed
    dataset.make_fts_index().await?;
    log::info!("Test case: Full text search (match query)");
    let expected = if data_storage_version == LanceFileVersion::Legacy {
        r#"ProjectionExec: expr=[s@3 as s, _score@2 as _score, _rowid@0 as _rowid]
  AddRowIdExec
  Take: columns="_rowaddr, _score, (s)"
CoalesceBatchesExec: target_batch_size=8192
  MatchQuery: column=s, query=[hello]"#
    } else {
        r#"ProjectionExec: expr=[s@3 as s, _score@2 as _score, _rowid@0 as _rowid]
  AddRowIdExec
  LanceRead: uri=..., projection=[s], source=stream(_rowaddr)
MatchQuery: column=s, query=[hello]"#
    };
    assert_plan_equals(
        &dataset.dataset,
        |scan| {
            scan.project(&["s"])?
                .with_row_id()
                .full_text_search(FullTextSearchQuery::new("hello".to_owned()))
        },
        expected,
    )
    .await?;

    log::info!("Test case: Full text search (phrase query)");
    let expected = if data_storage_version == LanceFileVersion::Legacy {
        r#"ProjectionExec: expr=[s@3 as s, _score@2 as _score, _rowid@0 as _rowid]
  AddRowIdExec
  Take: columns="_rowaddr, _score, (s)"
CoalesceBatchesExec: target_batch_size=8192
  PhraseQuery: column=s, query=hello world"#
    } else {
        r#"ProjectionExec: expr=[s@3 as s, _score@2 as _score, _rowid@0 as _rowid]
  AddRowIdExec
  LanceRead: uri=..., projection=[s], source=stream(_rowaddr)
PhraseQuery: column=s, query=hello world"#
    };
    assert_plan_equals(
        &dataset.dataset,
        |scan| {
            let query = PhraseQuery::new("hello world".to_owned());
            scan.project(&["s"])?
                .with_row_id()
                .full_text_search(FullTextSearchQuery::new_query(query.into()))
        },
        expected,
    )
    .await?;

    log::info!("Test case: Full text search (boost query)");
    let expected = if data_storage_version == LanceFileVersion::Legacy {
        r#"ProjectionExec: expr=[s@3 as s, _score@2 as _score, _rowid@0 as _rowid]
  AddRowIdExec
  Take: columns="_rowaddr, _score, (s)"
CoalesceBatchesExec: target_batch_size=8192
  CompoundFtsScorer: query=Boosting(positive=Match(MatchQuery { column: Some("s"), terms: "hello", ... }), negative=Match(MatchQuery { column: Some("s"), terms: "world", ... }), negative_boost=1)"#
    } else {
        r#"ProjectionExec: expr=[s@3 as s, _score@2 as _score, _rowid@0 as _rowid]
  AddRowIdExec
  LanceRead: uri=..., projection=[s], source=stream(_rowaddr)
CompoundFtsScorer: query=Boosting(positive=Match(MatchQuery { column: Some("s"), terms: "hello", ... }), negative=Match(MatchQuery { column: Some("s"), terms: "world", ... }), negative_boost=1)"#
    };
    assert_plan_equals(
        &dataset.dataset,
        |scan| {
            let positive = MatchQuery::new("hello".to_owned()).with_column(Some("s".to_owned()));
            let negative = MatchQuery::new("world".to_owned()).with_column(Some("s".to_owned()));
            let query = BoostQuery::new(positive.into(), negative.into(), Some(1.0));
            scan.project(&["s"])?
                .with_row_id()
                .full_text_search(FullTextSearchQuery::new_query(query.into()))
        },
        expected,
    )
    .await?;

    log::info!("Test case: Full text search with prefilter");
    // Only a dataset with stable row ids scans its prefilter for `_rowaddr`:
    // elsewhere the two columns agree, and `_rowid` is the one executors that
    // predate address-domain prefilters can load.
    let prefilter_identity = if stable_row_id {
        "row_id=false, row_addr=true"
    } else {
        "row_id=true, row_addr=false"
    };
    let expected = if data_storage_version == LanceFileVersion::Legacy {
        r#"ProjectionExec: expr=[s@3 as s, _score@2 as _score, _rowid@0 as _rowid]
  AddRowIdExec
  Take: columns="_rowaddr, _score, (s)"
CoalesceBatchesExec: target_batch_size=8192
  MatchQuery: column=s, query=[hello]
    CoalescePartitionsExec
      UnionExec
        MaterializeIndex: query=[i > 10]@i_idx(BTree)
        ProjectionExec: expr=[_rowid@1 as _rowid]
          FilterExec: i@0 > 10
            LanceScan: uri=..., projection=[i], row_id=true, row_addr=false, ordered=false, range=None"#.to_owned()
    } else {
        format!(
            r#"ProjectionExec: expr=[s@3 as s, _score@2 as _score, _rowid@0 as _rowid]
  AddRowIdExec
  LanceRead: uri=..., projection=[s], source=stream(_rowaddr)
MatchQuery: column=s, query=[hello]
  PrefilterUnion: scalar_fragments=4, evaluated_fragments=5
    ScalarIndexQuery: query=[i > 10]@i_idx(BTree)
    LanceRead: uri=..., projection=[], num_fragments=1, range_before=None, range_after=None, {prefilter_identity}, full_filter=i > Int32(10), refine_filter=i > Int32(10)"#
        )
    };
    assert_plan_equals(
        &dataset.dataset,
        |scan| {
            scan.project(&["s"])?
                .with_row_id()
                .filter("i > 10")?
                .prefilter(true)
                .full_text_search(FullTextSearchQuery::new("hello".to_owned()))
        },
        &expected,
    )
    .await?;

    log::info!("Test case: Full text search with unindexed rows");
    // MatchCorpus initializes shared BM25 statistics before either child scores
    // candidates. The flat input reads through FilteredReadExec: legacy emits
    // a LanceScan, v2 emits a LanceRead with empty filters.
    let expected = if data_storage_version == LanceFileVersion::Legacy {
        r#"ProjectionExec: expr=[s@3 as s, _score@2 as _score, _rowid@0 as _rowid]
  AddRowIdExec
  Take: columns="_rowaddr, _score, (s)"
CoalesceBatchesExec: target_batch_size=8192
  MatchCorpus
    SortExec: expr=[_score@1 DESC NULLS LAST, _rowaddr@0 ASC NULLS LAST], preserve_partitioning=[false]
      CoalescePartitionsExec
        UnionExec
          MatchQuery: column=s, query=[hello]
          FlatMatchQuery: column=s, query=hello
            LanceScan: uri=..., projection=[s], row_id=false, row_addr=true, ordered=true, range=None"#
    } else {
        r#"ProjectionExec: expr=[s@3 as s, _score@2 as _score, _rowid@0 as _rowid]
  AddRowIdExec
  LanceRead: uri=..., projection=[s], source=stream(_rowaddr)
MatchCorpus
  SortExec: expr=[_score@1 DESC NULLS LAST, _rowaddr@0 ASC NULLS LAST], preserve_partitioning=[false]
    CoalescePartitionsExec
      UnionExec
        MatchQuery: column=s, query=[hello]
        FlatMatchQuery: column=s, query=hello
          LanceRead: uri=..., projection=[s], num_fragments=1, range_before=None, range_after=None, row_id=false, row_addr=true, full_filter=--, refine_filter=--"#
    };
    dataset.append_new_data().await?;
    assert_plan_equals(
        &dataset.dataset,
        |scan| {
            scan.project(&["s"])?
                .with_row_id()
                .full_text_search(FullTextSearchQuery::new("hello".to_owned()))
        },
        expected,
    )
    .await?;

    log::info!("Test case: Full text search with unindexed rows and fast_search");
    let expected = if data_storage_version == LanceFileVersion::Legacy {
        r#"ProjectionExec: expr=[s@3 as s, _score@2 as _score, _rowid@0 as _rowid]
  AddRowIdExec
  Take: columns="_rowaddr, _score, (s)"
CoalesceBatchesExec: target_batch_size=8192
  MatchQuery: column=s, query=[hello]"#
    } else {
        r#"ProjectionExec: expr=[s@3 as s, _score@2 as _score, _rowid@0 as _rowid]
  AddRowIdExec
  LanceRead: uri=..., projection=[s], source=stream(_rowaddr)
MatchQuery: column=s, query=[hello]"#
    };
    assert_plan_equals(
        &dataset.dataset,
        |scan| {
            let scan = scan
                .project(&["s"])?
                .with_row_id()
                .full_text_search(FullTextSearchQuery::new("hello".to_owned()))?;
            scan.fast_search();
            Ok(scan)
        },
        expected,
    )
    .await?;

    log::info!("Test case: Full text search with unindexed rows and prefilter");
    // The shared scorer reads the full unindexed text corpus for BM25 statistics.
    // Keep the BTree prefilter in separate candidate inputs so it restricts
    // emitted matches without changing corpus statistics.
    let expected = if data_storage_version == LanceFileVersion::Legacy {
        r#"ProjectionExec: expr=[s@3 as s, _score@2 as _score, _rowid@0 as _rowid]
  AddRowIdExec
  Take: columns="_rowaddr, _score, (s)"
CoalesceBatchesExec: target_batch_size=8192
  MatchCorpus
    SortExec: expr=[_score@1 DESC NULLS LAST, _rowaddr@0 ASC NULLS LAST], preserve_partitioning=[false]
      CoalescePartitionsExec
        UnionExec
          MatchQuery: column=s, query=[hello]
            CoalescePartitionsExec
              UnionExec
                MaterializeIndex: query=[i > 10]@i_idx(BTree)
                ProjectionExec: expr=[_rowid@1 as _rowid]
                  FilterExec: i@0 > 10
                    LanceScan: uri=..., projection=[i], row_id=true, row_addr=false, ordered=false, range=None
          FlatMatchQuery: column=s, query=hello
            LanceScan: uri=..., projection=[s], row_id=false, row_addr=true, ordered=true, range=None
            CoalescePartitionsExec
              UnionExec
                MaterializeIndex: query=[i > 10]@i_idx(BTree)
                ProjectionExec: expr=[_rowid@1 as _rowid]
                  FilterExec: i@0 > 10
                    LanceScan: uri=..., projection=[i], row_id=true, row_addr=false, ordered=false, range=None"#.to_owned()
    } else {
        format!(
            r#"ProjectionExec: expr=[s@3 as s, _score@2 as _score, _rowid@0 as _rowid]
  AddRowIdExec
  LanceRead: uri=..., projection=[s], source=stream(_rowaddr)
MatchCorpus
  SortExec: expr=[_score@1 DESC NULLS LAST, _rowaddr@0 ASC NULLS LAST], preserve_partitioning=[false]
    CoalescePartitionsExec
      UnionExec
        MatchQuery: column=s, query=[hello]
          PrefilterUnion: scalar_fragments=4, evaluated_fragments=5
            ScalarIndexQuery: query=[i > 10]@i_idx(BTree)
            LanceRead: uri=..., projection=[], num_fragments=1, range_before=None, range_after=None, {prefilter_identity}, full_filter=i > Int32(10), refine_filter=i > Int32(10)
        FlatMatchQuery: column=s, query=hello
          LanceRead: uri=..., projection=[s], num_fragments=1, range_before=None, range_after=None, row_id=false, row_addr=true, full_filter=--, refine_filter=--
          LanceRead: uri=..., projection=[], num_fragments=1, range_before=None, range_after=None, {prefilter_identity}, full_filter=i > Int32(10), refine_filter=i > Int32(10)"#
        )
    };
    assert_plan_equals(
        &dataset.dataset,
        |scan| {
            scan.project(&["s"])?
                .with_row_id()
                .filter("i > 10")?
                .prefilter(true)
                .full_text_search(FullTextSearchQuery::new("hello".to_owned()))
        },
        &expected,
    )
    .await?;

    Ok(())
}

#[tokio::test]
async fn test_fast_search_plan() {
    // Create a vector dataset
    let mut dataset = TestVectorDataset::new(LanceFileVersion::Stable, true)
        .await
        .unwrap();
    dataset.make_vector_index().await.unwrap();
    dataset.append_new_data().await.unwrap();

    let q: Float32Array = (32..64).map(|v| v as f32).collect();

    assert_plan_equals(
        &dataset.dataset,
        |scan| {
            scan.nearest("vec", &q, 32)?
                .fast_search()
                .project(&["_distance", "_rowid"])
        },
        "SortExec: TopK(fetch=32), expr=[_distance@0 ASC NULLS LAST, _rowid@1 ASC NULLS LAST]...
ANNSubIndex: name=idx, k=32, deltas=1, metric=L2
  ANNIvfPartition: uuid=..., minimum_nprobes=1, maximum_nprobes=None, deltas=1",
    )
    .await
    .unwrap();

    assert_plan_equals(
        &dataset.dataset,
        |scan| {
            scan.nearest("vec", &q, 33)?
                .fast_search()
                .with_row_id()
                .project(&["_distance", "_rowid"])
        },
        "SortExec: TopK(fetch=33), expr=[_distance@0 ASC NULLS LAST, _rowid@1 ASC NULLS LAST]...
ANNSubIndex: name=idx, k=33, deltas=1, metric=L2
  ANNIvfPartition: uuid=..., minimum_nprobes=1, maximum_nprobes=None, deltas=1",
    )
    .await
    .unwrap();

    // Not `fast_scan` case
    assert_plan_equals(
        &dataset.dataset,
        |scan| {
            scan.nearest("vec", &q, 34)?
                .with_row_id()
                .project(&["_distance", "_rowid"])
        },
        "ProjectionExec: expr=[_distance@2 as _distance, _rowid@0 as _rowid]
  FilterExec: _distance@2 IS NOT NULL
SortExec: TopK(fetch=34), expr=[_distance@2 ASC NULLS LAST, _rowid@0 ASC NULLS LAST]...
  KNNVectorDistance: metric=l2
    CoalescePartitionsExec
      UnionExec
        ProjectionExec: expr=[_distance@2 as _distance, _rowid@1 as _rowid, vec@0 as vec]
          FilterExec: _distance@2 IS NOT NULL
            SortExec: TopK(fetch=34), expr=[_distance@2 ASC NULLS LAST, _rowid@1 ASC NULLS LAST]...
              KNNVectorDistance: metric=l2
                LanceScan: uri=..., projection=[vec], row_id=true, row_addr=false, ordered=false, range=None
        LanceRead: uri=..., projection=[vec], source=stream(_rowid)
          SortExec: TopK(fetch=34), expr=[_distance@0 ASC NULLS LAST, _rowid@1 ASC NULLS LAST]...
            ANNSubIndex: name=idx, k=34, deltas=1, metric=L2
              ANNIvfPartition: uuid=..., minimum_nprobes=1, maximum_nprobes=None, deltas=1",
    )
    .await
    .unwrap();
}

#[rstest]
#[case::vector(IndexType::Vector, DIST_COL, vec![2, 1])]
#[case::fts(IndexType::Inverted, SCORE_COL, vec![0, 2])]
#[tokio::test]
async fn test_fast_search_projection(
    #[case] index_type: IndexType,
    #[case] scoring_column: &str,
    #[case] expected_ids: Vec<i32>,
    #[values(false, true)] has_projection: bool,
    #[values(false, true)] is_row_id_requested: bool,
    #[values(false, true)] has_stable_row_ids: bool,
) {
    let mut dataset = gen_batch()
        .col("id", array::step::<Int32Type>())
        .col("text", array::cycle_utf8_literals(&["quick", "slow"]))
        .col(
            "vec",
            array::cycle_vec(array::step::<Float32Type>(), Dimension::from(2)),
        )
        .into_ram_dataset_with_params(
            FragmentCount::from(2),
            FragmentRowCount::from(2),
            Some(WriteParams {
                max_rows_per_file: 2,
                enable_stable_row_ids: has_stable_row_ids,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

    if index_type == IndexType::Vector {
        let centroids = Arc::new(
            FixedSizeListArray::try_new_from_values(Float32Array::from(vec![0.0, 1.0]), 2).unwrap(),
        );
        let params = VectorIndexParams::with_ivf_flat_params(
            MetricType::L2,
            IvfBuildParams::try_with_centroids(1, centroids).unwrap(),
        );
        dataset
            .create_index(&["vec"], index_type, None, &params, true)
            .await
            .unwrap();
    } else {
        dataset
            .create_index(
                &["text"],
                index_type,
                None,
                &InvertedIndexParams::default(),
                true,
            )
            .await
            .unwrap();
    }

    let mut scanner = dataset.scan();
    if index_type == IndexType::Vector {
        scanner
            .nearest("vec", &Float32Array::from(vec![4.0, 5.0]), 2)
            .unwrap();
    } else {
        scanner
            .full_text_search(FullTextSearchQuery::new("quick".to_owned()))
            .unwrap();
    }
    let mut expected_columns = if has_projection {
        scanner.project(&["id"]).unwrap();
        vec!["id"]
    } else {
        vec!["id", "text", "vec"]
    };
    expected_columns.push(scoring_column);
    if is_row_id_requested {
        scanner.with_row_id();
        expected_columns.push(ROW_ID);
    }
    scanner.limit(Some(2), None).unwrap();
    let normal_batch = scanner.try_into_batch().await.unwrap();

    scanner.fast_search();
    let fast_batch = scanner.try_into_batch().await.unwrap();
    assert_eq!(
        fast_batch
            .schema()
            .fields()
            .iter()
            .map(|f| f.name().as_str())
            .collect::<Vec<_>>(),
        expected_columns
    );
    assert_eq!(fast_batch, normal_batch);
    assert_eq!(fast_batch.num_rows(), 2);
    let recall = fast_batch["id"]
        .as_primitive::<Int32Type>()
        .values()
        .iter()
        .filter(|id| expected_ids.contains(id))
        .count() as f64
        / expected_ids.len() as f64;
    assert_eq!(recall, 1.0);

    scanner.project(&["id", ROW_ID]).unwrap();
    let explicit_row_id_batch = scanner.try_into_batch().await.unwrap();
    assert_eq!(
        explicit_row_id_batch
            .schema()
            .fields()
            .iter()
            .map(|f| f.name().as_str())
            .collect::<Vec<_>>(),
        if is_row_id_requested {
            vec!["id", scoring_column, ROW_ID]
        } else {
            vec!["id", ROW_ID, scoring_column]
        }
    );
    assert_eq!(&explicit_row_id_batch["id"], &fast_batch["id"]);
    assert_eq!(explicit_row_id_batch[ROW_ID].null_count(), 0);
}

#[rstest]
#[tokio::test]
async fn test_fast_search_requires_row_id_for_deleted_rows(
    #[values(false, true)] is_row_id_requested: bool,
) {
    let mut dataset = gen_batch()
        .col("id", array::step::<Int32Type>())
        .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(2))
        .await
        .unwrap();
    dataset.delete("id = 1").await.unwrap();

    let mut scanner = dataset.scan();
    scanner
        .project(&["id"])
        .unwrap()
        .fast_search()
        .include_deleted_rows();
    if is_row_id_requested {
        scanner.with_row_id();
    }

    let result = scanner.try_into_batch().await;
    if is_row_id_requested {
        let batch = result.unwrap();
        assert_eq!(batch.num_rows(), 4);
        assert_eq!(batch[ROW_ID].null_count(), 1);
    } else {
        let error = result.unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(
            error
                .to_string()
                .contains("include_deleted_rows is set but with_row_id is false")
        );
    }
}

#[tokio::test]
async fn test_fast_search_without_vector_index_returns_empty() {
    let dataset = TestVectorDataset::new(LanceFileVersion::Stable, true)
        .await
        .unwrap();
    let q: Float32Array = (32..64).map(|v| v as f32).collect();

    let mut scanner = dataset.dataset.scan();
    scanner.nearest("vec", &q, 10).unwrap();
    let normal_rows = scanner.try_into_batch().await.unwrap().num_rows();

    let mut scanner = dataset.dataset.scan();
    scanner.nearest("vec", &q, 10).unwrap().fast_search();
    let fast_rows = scanner.try_into_batch().await.unwrap().num_rows();

    assert_eq!(normal_rows, 10);
    assert_eq!(fast_rows, 0);
}

#[tokio::test]
async fn test_batch_fast_search_without_index_returns_empty_with_query_index() {
    let dataset = TestVectorDataset::new(LanceFileVersion::Stable, true)
        .await
        .unwrap();
    let query_values = (32..96).map(|v| v as f32).collect::<Vec<_>>();
    let queries =
        FixedSizeListArray::try_new_from_values(Float32Array::from(query_values), 32).unwrap();

    let mut scanner = dataset.dataset.scan();
    scanner.nearest("vec", &queries, 2).unwrap().fast_search();
    let batch = scanner.try_into_batch().await.unwrap();

    assert_eq!(batch.num_rows(), 0);
    assert_query_index_field(&batch);
}

#[rstest]
#[case::default(None, None, None, 16 * 1024 * 1024)]
#[case::dataset(Some(1024), None, None, 1024)]
#[case::reader(None, Some(2048), None, 2048)]
#[case::reader_over_dataset(Some(1024), Some(2048), None, 2048)]
#[case::scanner_over_reader(Some(1024), Some(2048), Some(4096), 4096)]
#[case::larger_explicit(None, None, Some(64 * 1024 * 1024), 64 * 1024 * 1024)]
#[tokio::test]
async fn test_fts_tail_decode_byte_target(
    #[case] dataset_bytes: Option<u64>,
    #[case] reader_bytes: Option<u64>,
    #[case] scanner_bytes: Option<u64>,
    #[case] expected_bytes: u64,
) {
    let batch = arrow_array::record_batch!((
        "text",
        Utf8,
        [
            Some("needle"),
            Some("other"),
            None,
            Some("needle needle"),
            Some("needle filler"),
            Some("unrelated")
        ]
    ))
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch.slice(0, 3))], batch.schema()),
        "memory://",
        None,
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &["text"],
            IndexType::Inverted,
            None,
            &InvertedIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    dataset
        .append(
            RecordBatchIterator::new(vec![Ok(batch.slice(3, 3))], batch.schema()),
            Some(WriteParams {
                max_rows_per_file: 2,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
    assert_eq!(dataset.get_fragments().len(), 3);

    let query = FullTextSearchQuery::new("needle".into())
        .with_column("text".into())
        .unwrap();
    let expected = dataset
        .scan()
        .batch_size(1)
        .full_text_search(query.clone())
        .unwrap()
        .project(&[ROW_ID, SCORE_COL])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();

    dataset.table_state.file_reader_options = dataset_bytes.map(|batch_size_bytes| {
        Arc::new(FileReaderOptions {
            batch_size_bytes: Some(batch_size_bytes),
            ..Default::default()
        })
    });
    let cold_ordinary = dataset.scan().create_plan().await.unwrap();
    assert_eq!(
        find_filtered_read(cold_ordinary.as_ref())
            .unwrap()
            .options()
            .file_reader_options
            .as_ref()
            .and_then(|opts| opts.batch_size_bytes),
        dataset_bytes.or(Some(16 * 1024 * 1024))
    );
    assert_eq!(dataset.scan().try_into_batch().await.unwrap().num_rows(), 6);
    let ordinary = dataset.scan().create_plan().await.unwrap();
    assert_eq!(
        find_filtered_read(ordinary.as_ref())
            .unwrap()
            .options()
            .file_reader_options
            .as_ref()
            .and_then(|opts| opts.batch_size_bytes),
        dataset_bytes
    );

    let mut scanner = dataset.scan();
    scanner
        .full_text_search(query)
        .unwrap()
        .project(&[ROW_ID, SCORE_COL])
        .unwrap();
    scanner.batch_readahead(3).io_buffer_size(8192);
    if let Some(batch_size_bytes) = reader_bytes {
        scanner.with_file_reader_options(FileReaderOptions {
            batch_size_bytes: Some(batch_size_bytes),
            ..Default::default()
        });
    }
    if let Some(batch_size_bytes) = scanner_bytes {
        scanner.batch_size_bytes(batch_size_bytes);
    }
    let plan = scanner.create_plan().await.unwrap();
    let options = find_filtered_read(plan.as_ref()).unwrap().options();
    assert_eq!(
        options
            .file_reader_options
            .as_ref()
            .and_then(|opts| opts.batch_size_bytes),
        Some(expected_bytes)
    );
    assert_eq!(options.io_buffer_size_bytes, Some(8192));
    assert_eq!(
        options.threading_mode,
        FilteredReadThreadingMode::OnePartitionMultipleThreads(3)
    );
    let actual = scanner.try_into_batch().await.unwrap();
    assert_eq!(actual, expected);
    assert_eq!(actual.num_rows(), 3);
    if dataset_bytes.is_none() && reader_bytes.is_none() && scanner_bytes.is_none() {
        // The internal text budget must not conflict with strict output batching.
        let batches = scanner
            .batch_size(2)
            .strict_batch_size(true)
            .try_into_stream()
            .await
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        assert_eq!(
            batches
                .iter()
                .map(RecordBatch::num_rows)
                .collect::<Vec<_>>(),
            vec![2, 1]
        );
        assert_eq!(concat_batches(&actual.schema(), &batches).unwrap(), actual);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn test_fts_multiple_unindexed_appends() {
    // An FTS query over an indexed dataset plus more than one unindexed append
    // must return matches from every unindexed fragment, not just the first. The
    // flat search over unindexed data reads only a single input partition, so when
    // the default parallelism splits the scan across partitions it used to drop
    // every append but the first.
    let mut test_ds = TestVectorDataset::new(LanceFileVersion::Stable, false)
        .await
        .unwrap();
    test_ds.make_fts_index().await.unwrap();
    // Two separate appends -> two unindexed fragments, each large enough that the
    // physical optimizer parallelizes the flat scan across partitions.
    test_ds.append_data_with_range(400, 5400).await.unwrap();
    test_ds.append_data_with_range(5400, 10400).await.unwrap();

    // Every row's `s` value contains the token "s", so FTS("s") matches all rows.
    let total = test_ds.dataset.count_rows(None).await.unwrap();
    let returned = test_ds
        .dataset
        .scan()
        .full_text_search(FullTextSearchQuery::new("s".to_owned()))
        .unwrap()
        .try_into_stream()
        .await
        .unwrap()
        .try_fold(
            0usize,
            |acc, batch| async move { Ok(acc + batch.num_rows()) },
        )
        .await
        .unwrap();
    assert_eq!(returned, total);
}

#[rstest]
#[tokio::test]
async fn test_fast_search_scalar_index_skips_unindexed_fragments(
    #[values(LanceFileVersion::Stable)] data_storage_version: LanceFileVersion,
) {
    let mut dataset = TestVectorDataset::new(data_storage_version, false)
        .await
        .unwrap();
    dataset.make_scalar_index().await.unwrap();
    dataset.append_new_data().await.unwrap();

    let mut scanner = dataset.dataset.scan();
    scanner.filter("i >= 395").unwrap().project(&["i"]).unwrap();
    let normal_batch = scanner.try_into_batch().await.unwrap();

    let mut scanner = dataset.dataset.scan();
    scanner
        .filter("i >= 395")
        .unwrap()
        .fast_search()
        .project(&["i"])
        .unwrap();
    let fast_batch = scanner.try_into_batch().await.unwrap();

    assert_eq!(normal_batch.num_rows(), 15);
    assert_eq!(fast_batch.num_rows(), 5);

    let mut project_first_scanner = dataset.dataset.scan();
    project_first_scanner
        .filter("i >= 395")
        .unwrap()
        .project(&["i"])
        .unwrap()
        .fast_search();
    assert_eq!(
        project_first_scanner.explain_plan(false).await.unwrap(),
        scanner.explain_plan(false).await.unwrap()
    );
    assert_eq!(
        project_first_scanner.try_into_batch().await.unwrap(),
        fast_batch
    );
}

async fn create_scalar_index(dataset: &mut Dataset, column: &str) {
    dataset
        .create_index(
            &[column],
            IndexType::Scalar,
            None,
            &ScalarIndexParams::default(),
            false,
        )
        .await
        .unwrap();
}

async fn scan_count(dataset: &Dataset, filter: &str, fast_search: bool) -> usize {
    let mut scanner = dataset.scan();
    scanner
        .filter(filter)
        .unwrap()
        .project(&["a", "b"])
        .unwrap();
    if fast_search {
        scanner.fast_search();
    }
    scanner.try_into_batch().await.unwrap().num_rows()
}

#[rstest]
#[tokio::test]
async fn test_fast_search_scalar_index_filter_coverage_cases(
    #[values(LanceFileVersion::Stable)] data_storage_version: LanceFileVersion,
) {
    let (_tmp_dir, schema, mut dataset) =
        make_scalar_filter_test_dataset(data_storage_version).await;
    create_scalar_index(&mut dataset, "a").await;
    append_scalar_filter_test_data(&mut dataset, schema, 100, 110).await;

    // a is indexed and b is not. The indexed side finds candidates in covered
    // fragments and b is applied as a refine filter.
    assert_eq!(scan_count(&dataset, "a >= 95 AND b >= 95", false).await, 15);
    assert_eq!(scan_count(&dataset, "a >= 95 AND b >= 95", true).await, 5);

    // OR cannot safely skip unindexed fragments: a row in an unindexed fragment
    // may satisfy `b >= 105` even if `a` is not indexed there. Skipping it would
    // silently drop valid results, so fast_search has no effect on OR queries where
    // any branch lacks a scalar index.
    assert_eq!(scan_count(&dataset, "a >= 105 OR b >= 105", false).await, 5);
    assert_eq!(scan_count(&dataset, "a >= 105 OR b >= 105", true).await, 5);

    // A single-column indexed filter skips the appended fragment in fast mode.
    assert_eq!(scan_count(&dataset, "a >= 95", false).await, 15);
    assert_eq!(scan_count(&dataset, "a >= 95", true).await, 5);

    let (_tmp_dir, schema, mut dataset) =
        make_scalar_filter_test_dataset(data_storage_version).await;
    create_scalar_index(&mut dataset, "a").await;
    append_scalar_filter_test_data(&mut dataset, schema, 100, 110).await;
    create_scalar_index(&mut dataset, "b").await;

    // a and b are both indexed, but a only covers the original fragment while b
    // covers both fragments. Fast search only reads the shared indexed coverage.
    assert_eq!(scan_count(&dataset, "a >= 95 AND b >= 95", false).await, 15);
    assert_eq!(scan_count(&dataset, "a >= 95 AND b >= 95", true).await, 5);

    let (_tmp_dir, schema, mut dataset) =
        make_scalar_filter_test_dataset(data_storage_version).await;
    append_scalar_filter_test_data(&mut dataset, schema, 100, 110).await;

    // With no scalar index query, fast_search must not enable indexed-fragment
    // pruning. This guards against treating any ordinary filter as indexed.
    assert_eq!(scan_count(&dataset, "a >= 95", false).await, 15);
    assert_eq!(scan_count(&dataset, "a >= 95", true).await, 15);
}

#[rstest]
#[tokio::test]
pub async fn test_scan_planning_io(
    #[values(LanceFileVersion::Legacy, LanceFileVersion::Stable)]
    data_storage_version: LanceFileVersion,
) {
    // Create a large dataset with a scalar indexed column and a sorted but not scalar
    // indexed column

    use lance_index::scalar::inverted::tokenizer::InvertedIndexParams;
    use lance_io::assert_io_eq;
    let data = gen_batch()
        .col(
            "vector",
            array::rand_vec::<Float32Type>(Dimension::from(32)),
        )
        .col("text", array::rand_utf8(ByteCount::from(4), false))
        .col("indexed", array::step::<Int32Type>())
        .col("not_indexed", array::step::<Int32Type>())
        .into_reader_rows(RowCount::from(100), BatchCount::from(5));

    let mut dataset = Dataset::write(
        data,
        "memory://test",
        Some(WriteParams {
            data_storage_version: Some(data_storage_version),
            ..Default::default()
        }),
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
    dataset
        .create_index(
            &["text"],
            IndexType::Inverted,
            None,
            &InvertedIndexParams::default(),
            false,
        )
        .await
        .unwrap();
    dataset
        .create_index(
            &["vector"],
            IndexType::Vector,
            None,
            &VectorIndexParams {
                metric_type: DistanceType::L2,
                stages: vec![
                    StageParams::Ivf(IvfBuildParams {
                        max_iters: 2,
                        num_partitions: Some(2),
                        sample_rate: 2,
                        ..Default::default()
                    }),
                    StageParams::PQ(PQBuildParams {
                        max_iters: 2,
                        num_sub_vectors: 2,
                        ..Default::default()
                    }),
                ],
                version: crate::index::vector::IndexFileVersion::Legacy,
                skip_transpose: false,
                runtime_hints: Default::default(),
            },
            false,
        )
        .await
        .unwrap();

    // First planning cycle needs to do some I/O to determine what scalar indices are available
    dataset
        .scan()
        .prefilter(true)
        .filter("indexed > 10")
        .unwrap()
        .explain_plan(true)
        .await
        .unwrap();

    // First pass will need to perform some IOPs to determine what scalar indices are available
    let io_stats = dataset.table_state.storage.as_ref().io_stats_incremental();
    assert_io_gt!(io_stats, read_iops, 0);

    // Second planning cycle should not perform any I/O
    dataset
        .scan()
        .prefilter(true)
        .filter("indexed > 10")
        .unwrap()
        .explain_plan(true)
        .await
        .unwrap();

    let io_stats = dataset.table_state.storage.as_ref().io_stats_incremental();
    assert_io_eq!(io_stats, read_iops, 0);

    dataset
        .scan()
        .prefilter(true)
        .filter("true")
        .unwrap()
        .explain_plan(true)
        .await
        .unwrap();

    let io_stats = dataset.table_state.storage.as_ref().io_stats_incremental();
    assert_io_eq!(io_stats, read_iops, 0);

    dataset
        .scan()
        .prefilter(true)
        .materialization_style(MaterializationStyle::AllEarly)
        .filter("true")
        .unwrap()
        .explain_plan(true)
        .await
        .unwrap();

    let io_stats = dataset.table_state.storage.as_ref().io_stats_incremental();
    assert_io_eq!(io_stats, read_iops, 0);

    dataset
        .scan()
        .prefilter(true)
        .materialization_style(MaterializationStyle::AllLate)
        .filter("true")
        .unwrap()
        .explain_plan(true)
        .await
        .unwrap();

    let io_stats = dataset.table_state.storage.as_ref().io_stats_incremental();
    assert_io_eq!(io_stats, read_iops, 0);
}

#[rstest]
#[tokio::test]
pub async fn test_row_meta_columns(
    #[values(
        (true, false),  // Test row_id only
        (false, true),  // Test row_address only
        (true, true)    // Test both
    )]
    columns: (bool, bool),
) {
    let (with_row_id, with_row_address) = columns;
    let test_dir = TempStrDir::default();
    let uri = &test_dir;

    let schema = Arc::new(arrow_schema::Schema::new(vec![
        arrow_schema::Field::new("data_item_id", arrow_schema::DataType::Int32, false),
        arrow_schema::Field::new("a", arrow_schema::DataType::Int32, false),
    ]));

    let data = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![1001, 1002, 1003])),
            Arc::new(Int32Array::from(vec![1, 2, 3])),
        ],
    )
    .unwrap();

    let dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(data)], schema.clone()),
        uri,
        None,
    )
    .await
    .unwrap();

    // Test explicit projection
    let mut scanner = dataset.scan();

    let mut projection = vec!["data_item_id".to_string()];
    if with_row_id {
        scanner.with_row_id();
        projection.push(ROW_ID.to_string());
    }
    if with_row_address {
        scanner.with_row_address();
        projection.push(ROW_ADDR.to_string());
    }

    scanner.project(&projection).unwrap();
    let stream = scanner.try_into_stream().await.unwrap();
    let batch = stream.try_collect::<Vec<_>>().await.unwrap().pop().unwrap();

    // Verify column existence and data type
    if with_row_id {
        let column = batch.column_by_name(ROW_ID).unwrap();
        assert_eq!(column.data_type(), &DataType::UInt64);
    }
    if with_row_address {
        let column = batch.column_by_name(ROW_ADDR).unwrap();
        assert_eq!(column.data_type(), &DataType::UInt64);
    }

    // Test implicit inclusion
    let mut scanner = dataset.scan();
    if with_row_id {
        scanner.with_row_id();
    }
    if with_row_address {
        scanner.with_row_address();
    }
    scanner.project(&["data_item_id"]).unwrap();
    let stream = scanner.try_into_stream().await.unwrap();
    let batch = stream.try_collect::<Vec<_>>().await.unwrap().pop().unwrap();
    let meta_column = batch.column_by_name(if with_row_id { ROW_ID } else { ROW_ADDR });
    assert!(meta_column.is_some());

    // Test error case
    let mut scanner = dataset.scan();
    if with_row_id {
        scanner.project(&[ROW_ID]).unwrap();
    } else {
        scanner.project(&[ROW_ADDR]).unwrap();
    };
    let stream = scanner.try_into_stream().await.unwrap();
    assert_eq!(stream.schema().fields().len(), 1);
    if with_row_id {
        assert!(stream.schema().field_with_name(ROW_ID).is_ok());
    } else {
        assert!(stream.schema().field_with_name(ROW_ADDR).is_ok());
    }
}

#[rstest]
#[case::prefilter(true)]
#[case::postfilter(false)]
#[tokio::test]
async fn test_fts_limit_offset_overflow(#[case] prefilter: bool) {
    let dataset = gen_batch()
        .col("text", array::cycle_utf8_literals(&["needle"]))
        .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(1))
        .await
        .unwrap();
    let query = FullTextSearchQuery::new("needle".into())
        .with_column("text".into())
        .unwrap();
    let error = dataset
        .scan()
        .full_text_search(query)
        .unwrap()
        .prefilter(prefilter)
        .limit(Some(i64::MAX), Some(1))
        .unwrap()
        .create_plan()
        .await
        .unwrap_err();

    assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
    let message = error.to_string();
    assert!(
        message.contains("FTS") && message.contains("limit") && message.contains("offset"),
        "{message}"
    );
}

#[rstest]
#[case::flat(false, false)]
#[case::indexed(true, false)]
#[case::mixed(true, true)]
#[tokio::test]
async fn test_fts_ordered_limit_offset(
    #[case] has_index: bool,
    #[case] has_append: bool,
    #[values(None, Some(4))] candidate_limit: Option<i64>,
) {
    // Longer documents rank lower, opposite to the requested id ordering.
    let texts: Vec<String> = (0..6)
        .map(|i| format!("needle {}", "filler ".repeat(20 * i)))
        .collect();
    let batch = arrow_array::record_batch!(
        ("id", Int32, (0..6).collect::<Vec<i32>>()),
        ("text", Utf8, texts)
    )
    .unwrap();
    let initial_rows = if has_append { 4 } else { 6 };
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch.slice(0, initial_rows))], batch.schema()),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    if has_index {
        dataset
            .create_index(
                &["text"],
                IndexType::Inverted,
                None,
                &InvertedIndexParams::default(),
                true,
            )
            .await
            .unwrap();
    }
    if has_append {
        dataset
            .append(
                RecordBatchIterator::new(vec![Ok(batch.slice(4, 2))], batch.schema()),
                None,
            )
            .await
            .unwrap();
    }
    assert_eq!(dataset.get_fragments().len(), 3);

    let mut scanner = dataset.scan();
    scanner
        .project(&["id", SCORE_COL])
        .unwrap()
        .full_text_search(
            FullTextSearchQuery::new("needle".into())
                .with_column("text".into())
                .unwrap()
                .limit(candidate_limit),
        )
        .unwrap()
        .order_by(Some(vec![ColumnOrdering::desc_nulls_last("id".into())]))
        .unwrap();
    let full = scanner.try_into_batch().await.unwrap();
    let candidate_count = candidate_limit.unwrap_or(6) as i32;
    assert_eq!(
        full["id"].as_primitive::<Int32Type>().values().as_ref(),
        (0..candidate_count).rev().collect::<Vec<_>>()
    );
    assert!(
        full[SCORE_COL]
            .as_primitive::<Float32Type>()
            .values()
            .windows(2)
            .all(|scores| scores[0] < scores[1])
    );
    limit_offset_equivalency_test(&scanner).await;
}

/// A zero candidate budget must stop at the leaf sort boundary without building
/// a zero-fetch `SortExec`, which DataFusion turns into a `TopK` heap that
/// asserts `k > 0`. A non-default WAND factor keeps the root Match off the
/// corpus planner, whose own zero branch would short-circuit before index
/// coverage is known, so the indexed, flat, and mixed leaf plans actually reach
/// that boundary.
#[rstest]
#[case::flat(false, false)]
#[case::indexed(true, false)]
#[case::mixed(true, true)]
#[tokio::test]
async fn test_fts_zero_candidate_limit_at_leaf_sort(
    #[case] has_index: bool,
    #[case] has_append: bool,
) {
    let batch = arrow_array::record_batch!(
        ("id", Int32, [0, 1, 2]),
        ("text", Utf8, ["needle", "needle filler", "other"])
    )
    .unwrap();
    let initial_rows = if has_append { 2 } else { 3 };
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch.slice(0, initial_rows))], batch.schema()),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 1,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    if has_index {
        dataset
            .create_index(
                &["text"],
                IndexType::Inverted,
                None,
                &InvertedIndexParams::default(),
                true,
            )
            .await
            .unwrap();
    }
    if has_append {
        dataset
            .append(
                RecordBatchIterator::new(vec![Ok(batch.slice(2, 1))], batch.schema()),
                None,
            )
            .await
            .unwrap();
    }

    let mut scanner = dataset.scan();
    scanner
        .project(&["id", SCORE_COL])
        .unwrap()
        .full_text_search(
            FullTextSearchQuery::new("needle".into())
                .with_column("text".into())
                .unwrap()
                .wand_factor(Some(2.0))
                .limit(Some(0)),
        )
        .unwrap();
    let expected_schema = scanner.schema().await.unwrap();
    let plan_text = scanner.explain_plan(false).await.unwrap();
    assert!(
        !plan_text.contains("EmptyExec"),
        "the zero-candidate query must reach the leaf boundary, not the corpus short circuit:\n{plan_text}"
    );
    if !has_index || has_append {
        assert!(
            plan_text.contains("SortExec"),
            "flat and mixed leaf plans must reach the revised sort boundary:\n{plan_text}"
        );
    }
    // No outer pagination: the optimized plan itself must stay single-partition,
    // especially when the leaf fallback unions indexed and flat children.
    let plan = scanner.create_plan().await.unwrap();
    assert_eq!(plan.schema(), expected_schema);
    assert_eq!(
        plan.properties().output_partitioning().partition_count(),
        1,
        "the optimized zero-candidate leaf plan must expose one partition"
    );
    let batches: Vec<RecordBatch> = plan
        .execute(0, datafusion::prelude::SessionContext::new().task_ctx())
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    assert_eq!(
        batches.iter().map(|batch| batch.num_rows()).sum::<usize>(),
        0
    );
    for batch in &batches {
        assert_eq!(batch.schema(), expected_schema);
    }
}

/// The MultiMatch fallback aggregates per-field hits and sorts them. A partial
/// index keeps it on that fallback, so the zero budget has to be handled at the
/// aggregate's sort boundary rather than delegated to a single index search.
#[tokio::test]
async fn test_fts_zero_candidate_limit_multimatch_fallback() {
    let batch = arrow_array::record_batch!(
        ("id", Int32, [0, 1]),
        ("title", Utf8, ["needle", "other"]),
        ("body", Utf8, ["other", "needle"])
    )
    .unwrap();
    let schema = batch.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 1,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    // Only one field is indexed, so the whole MultiMatch keeps the fallback.
    dataset
        .create_index(
            &["title"],
            IndexType::Inverted,
            None,
            &InvertedIndexParams::default(),
            true,
        )
        .await
        .unwrap();

    let query = FtsQuery::MultiMatch(
        MultiMatchQuery::try_new(
            "needle".to_string(),
            vec!["title".to_string(), "body".to_string()],
        )
        .unwrap(),
    );
    let mut scanner = dataset.scan();
    scanner
        .project(&["id", SCORE_COL])
        .unwrap()
        .full_text_search(FullTextSearchQuery::new_query(query).limit(Some(0)))
        .unwrap()
        .limit(Some(2), None)
        .unwrap();
    let expected_schema = scanner.schema().await.unwrap();
    let batch = scanner.try_into_batch().await.unwrap();
    assert_eq!(batch.num_rows(), 0);
    assert_eq!(batch.schema(), expected_schema);
}

#[tokio::test]
async fn test_fts_global_statistics_preserve_prepared_query() {
    let mut test_ds = TestVectorDataset::new(LanceFileVersion::Stable, false)
        .await
        .unwrap();
    let error = test_ds
        .dataset
        .scan()
        .fts_global_statistics()
        .await
        .unwrap_err();
    assert!(matches!(&error, Error::InvalidInput { .. }));
    assert!(error.to_string().contains("requires a full-text query"));
    let mut unindexed_scanner = test_ds.dataset.scan();
    unindexed_scanner
        .full_text_search(
            FullTextSearchQuery::new("s-5".into())
                .with_column("s".into())
                .unwrap(),
        )
        .unwrap();
    let error = unindexed_scanner.fts_global_statistics().await.unwrap_err();
    assert!(matches!(&error, Error::InvalidInput { .. }));
    assert!(
        error
            .to_string()
            .contains("No Inverted index found for column s")
    );
    test_ds.make_segmented_fts_index().await.unwrap();
    let mut combined_scanner = test_ds.dataset.scan();
    combined_scanner
        .full_text_search(FullTextSearchQuery::new_query(
            CombinedFieldsQuery::try_new("s".into(), vec!["s".into()])
                .unwrap()
                .into(),
        ))
        .unwrap();
    let error = combined_scanner.fts_global_statistics().await.unwrap_err();
    assert!(matches!(&error, Error::NotSupported { .. }));
    assert!(error.to_string().contains("combined_fields"));
    test_ds.append_new_data().await.unwrap();

    let mut scanner = test_ds.dataset.scan();
    scanner
        .full_text_search(
            FullTextSearchQuery::new("s-5".into())
                .with_column("S".into())
                .unwrap(),
        )
        .unwrap();
    let encoded = scanner.fts_global_statistics().await.unwrap();
    let statistics = crate::pb::FtsGlobalStatisticsProto::decode(encoded.as_slice()).unwrap();

    assert_eq!(
        statistics.schema_version,
        crate::pb::FtsGlobalStatisticsSchemaVersion::V1 as i32
    );
    assert_eq!(statistics.dataset_version, test_ds.dataset.version_id());
    assert_eq!(statistics.corpora.len(), 1);
    let corpus = &statistics.corpora[0];
    assert_eq!(corpus.index_name, "s_idx");
    assert_eq!(corpus.column, "s");
    assert_eq!(
        corpus.document_granularity,
        crate::pb::FtsDocumentGranularity::Row as i32
    );
    assert_eq!(
        corpus.count_unit,
        crate::pb::FtsCorpusCountUnit::Document as i32
    );
    assert_eq!(corpus.segment_uuids.len(), 2);
    assert!(corpus.segment_uuids.iter().all(|uuid| uuid.len() == 16));
    assert!(
        corpus
            .segment_uuids
            .windows(2)
            .all(|uuids| uuids[0] < uuids[1])
    );
    assert_eq!(corpus.num_docs, Some(400));
    assert!(corpus.total_tokens.unwrap() > 0);
    let term_document_frequencies = corpus
        .terms
        .iter()
        .map(|term| {
            (
                statistics.terms[term.term_index.unwrap() as usize].as_str(),
                term.document_frequency,
            )
        })
        .collect::<BTreeMap<_, _>>();
    assert_eq!(term_document_frequencies.get("s"), Some(&Some(400)));
    assert_eq!(term_document_frequencies.get("5"), Some(&Some(1)));
    assert!(statistics.terms.windows(2).all(|terms| terms[0] < terms[1]));
    assert_eq!(corpus.terms.len(), statistics.terms.len());
    assert!(
        corpus
            .terms
            .windows(2)
            .all(|terms| terms[0].term_index < terms[1].term_index)
    );
    assert_eq!(statistics.query_leaves.len(), 1);
    let leaf = &statistics.query_leaves[0];
    assert_eq!(leaf.leaf_ordinal, Some(0));
    assert_eq!(leaf.kind, crate::pb::FtsQueryLeafKind::Match as i32);
    assert_eq!(leaf.corpus_indices, [0]);
    assert_eq!(leaf.has_all_query_positions, Some(true));
    let leaf_tokens = leaf
        .tokens
        .iter()
        .map(|token| {
            (
                statistics.terms[token.term_index.unwrap() as usize].as_str(),
                token.query_position.unwrap(),
            )
        })
        .collect::<Vec<_>>();
    assert_eq!(leaf_tokens, [("s", 0), ("5", 1)]);
    assert_eq!(
        scanner.fts_global_statistics().await.unwrap(),
        encoded,
        "opaque statistics serialization must be deterministic"
    );
    scanner.with_fragments(vec![test_ds.dataset.fragments()[0].clone()]);
    scanner.filter("i < 1").unwrap();
    scanner.limit(Some(1), Some(1)).unwrap();
    assert_eq!(scanner.fts_global_statistics().await.unwrap(), encoded);
}

#[rstest]
#[case::complete(50, true)]
#[case::capped(1, false)]
#[tokio::test]
async fn test_fts_global_statistics_compound_leaves(
    #[case] max_expansions: usize,
    #[case] has_all_query_positions: bool,
) {
    let mut test_ds = TestVectorDataset::new(LanceFileVersion::Stable, false)
        .await
        .unwrap();
    test_ds.make_segmented_fts_index().await.unwrap();

    let query: FtsQuery = BooleanQuery::new([
        (
            Occur::Should,
            MatchQuery::new("s-5".to_string())
                .with_column(Some("s".to_string()))
                .into(),
        ),
        (
            Occur::Should,
            PhraseQuery::new("s-5".to_string())
                .with_column(Some("S".to_string()))
                .into(),
        ),
        (
            Occur::Must,
            MatchQuery::new("s-205".to_string())
                .with_column(Some("s".to_string()))
                .with_fuzziness(Some(1))
                .with_max_expansions(max_expansions)
                .into(),
        ),
    ])
    .into();
    let mut compound_scanner = test_ds.dataset.scan();
    compound_scanner
        .full_text_search(FullTextSearchQuery::new_query(query))
        .unwrap();
    let compound_statistics = crate::pb::FtsGlobalStatisticsProto::decode(
        compound_scanner
            .fts_global_statistics()
            .await
            .unwrap()
            .as_slice(),
    )
    .unwrap();
    assert_eq!(compound_statistics.corpora.len(), 1);
    assert_eq!(compound_statistics.corpora[0].column, "s");
    assert_eq!(compound_statistics.query_leaves.len(), 3);
    assert_eq!(
        compound_statistics
            .query_leaves
            .iter()
            .map(|leaf| leaf.leaf_ordinal)
            .collect::<Vec<_>>(),
        [Some(0), Some(1), Some(2)]
    );
    assert_eq!(
        compound_statistics
            .query_leaves
            .iter()
            .map(|leaf| leaf.kind)
            .collect::<Vec<_>>(),
        [
            crate::pb::FtsQueryLeafKind::Match as i32,
            crate::pb::FtsQueryLeafKind::Phrase as i32,
            crate::pb::FtsQueryLeafKind::Match as i32
        ]
    );
    assert!(
        compound_statistics
            .query_leaves
            .iter()
            .all(|leaf| leaf.corpus_indices == [0])
    );
    let match_leaf = &compound_statistics.query_leaves[0];
    let phrase_leaf = &compound_statistics.query_leaves[1];
    assert_eq!(phrase_leaf.tokens, match_leaf.tokens);
    assert_eq!(phrase_leaf.has_all_query_positions, Some(true));
    assert_eq!(
        compound_statistics.query_leaves[0]
            .tokens
            .iter()
            .map(|token| token.query_position.unwrap())
            .collect::<BTreeSet<_>>(),
        BTreeSet::from([0, 1])
    );
    let fuzzy_leaf = &compound_statistics.query_leaves[2];
    assert_eq!(
        fuzzy_leaf.has_all_query_positions,
        Some(has_all_query_positions)
    );
    if !has_all_query_positions {
        assert_eq!(fuzzy_leaf.tokens.len(), 1);
        assert_eq!(fuzzy_leaf.tokens[0].query_position, Some(0));
        return;
    }
    assert!(fuzzy_leaf.tokens.len() > 2);
    assert_eq!(
        fuzzy_leaf
            .tokens
            .iter()
            .map(|token| token.query_position.unwrap())
            .collect::<BTreeSet<_>>(),
        BTreeSet::from([0, 1])
    );
}

#[tokio::test]
async fn test_fts_global_statistics_preserves_ngram_fuzzy_and_phrase_positions() {
    // A bigram index with positions over "abcd", "xbcd", "axcd" and "abxd".
    // New indexes refuse these settings, so it was built by 13.0.0.
    let test_dir =
        copy_test_data_to_tmp("v13.0.0/ngram_with_position/ngram_bigram_with_position.lance")
            .unwrap();
    let dataset = Dataset::open(&test_dir.path_str()).await.unwrap();

    let match_query: FtsQuery = BooleanQuery::new([
        (
            Occur::Must,
            MatchQuery::new("abcd".into())
                .with_column(Some("text".into()))
                .into(),
        ),
        (
            Occur::Must,
            MatchQuery::new("ab bc".into())
                .with_column(Some("text".into()))
                .with_fuzziness(Some(1))
                .with_max_expansions(50)
                .into(),
        ),
    ])
    .into();
    let mut match_scanner = dataset.scan();
    match_scanner
        .full_text_search(FullTextSearchQuery::new_query(match_query))
        .unwrap();
    let match_statistics = crate::pb::FtsGlobalStatisticsProto::decode(
        match_scanner
            .fts_global_statistics()
            .await
            .unwrap()
            .as_slice(),
    )
    .unwrap();
    assert_eq!(match_statistics.query_leaves.len(), 2);
    let match_leaf = &match_statistics.query_leaves[0];
    assert_eq!(match_leaf.kind, crate::pb::FtsQueryLeafKind::Match as i32);

    let mut tokens_by_term = BTreeMap::new();
    let mut terms_by_group = BTreeMap::<u32, BTreeSet<&str>>::new();
    for token in &match_leaf.tokens {
        let term = match_statistics.terms[token.term_index.unwrap() as usize].as_str();
        let position = token.query_position.unwrap();
        tokens_by_term.insert(term, position);
        terms_by_group.entry(position).or_default().insert(term);
    }
    assert_eq!(tokens_by_term.get("ab"), Some(&0));
    assert_eq!(tokens_by_term.get("bc"), Some(&1));
    assert_eq!(tokens_by_term.get("cd"), Some(&2));
    assert_eq!(
        terms_by_group.keys().copied().collect::<Vec<_>>(),
        [0, 1, 2]
    );
    let fuzzy_leaf = &match_statistics.query_leaves[1];
    let mut fuzzy_terms_by_group = BTreeMap::<u32, BTreeSet<&str>>::new();
    for token in &fuzzy_leaf.tokens {
        let term = match_statistics.terms[token.term_index.unwrap() as usize].as_str();
        fuzzy_terms_by_group
            .entry(token.query_position.unwrap())
            .or_default()
            .insert(term);
    }
    assert_eq!(
        fuzzy_terms_by_group.keys().copied().collect::<Vec<_>>(),
        [0, 1],
        "fuzzy Match tokens must retain their source term groups: {fuzzy_terms_by_group:?}"
    );
    assert!(
        fuzzy_terms_by_group.values().any(|terms| terms.len() > 1),
        "fuzzy alternatives must retain their source term group: {fuzzy_terms_by_group:?}"
    );

    let phrase_query = PhraseQuery::new("abcd".into()).with_column(Some("text".into()));
    let mut phrase_scanner = dataset.scan();
    phrase_scanner
        .full_text_search(FullTextSearchQuery::new_query(phrase_query.into()))
        .unwrap();
    let phrase_statistics = crate::pb::FtsGlobalStatisticsProto::decode(
        phrase_scanner
            .fts_global_statistics()
            .await
            .unwrap()
            .as_slice(),
    )
    .unwrap();
    let phrase_leaf = &phrase_statistics.query_leaves[0];
    assert_eq!(phrase_leaf.kind, crate::pb::FtsQueryLeafKind::Phrase as i32);
    assert_eq!(
        phrase_leaf
            .tokens
            .iter()
            .map(|token| token.query_position.unwrap())
            .collect::<BTreeSet<_>>(),
        BTreeSet::from([0]),
        "Phrase must use the ngram tokenizer's raw zero offsets, not Match term groups"
    );
}

#[rstest]
#[case::all_null(vec![None, None])]
#[case::empty_strings(vec![Some(""), Some("")])]
#[tokio::test]
async fn test_fts_global_statistics_empty_corpus(#[case] texts: Vec<Option<&str>>) {
    let batch = arrow_array::record_batch!(("text", Utf8, texts)).unwrap();
    let schema = batch.schema();
    let reader = RecordBatchIterator::new([Ok(batch)], schema);
    let mut dataset = Dataset::write(reader, "memory://", None).await.unwrap();
    dataset
        .create_index(
            &["text"],
            IndexType::Inverted,
            None,
            &InvertedIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    let mut scanner = dataset.scan();
    scanner
        .full_text_search(
            FullTextSearchQuery::new("missing".into())
                .with_column("text".into())
                .unwrap(),
        )
        .unwrap();
    let encoded = scanner.fts_global_statistics().await.unwrap();
    let statistics = crate::pb::FtsGlobalStatisticsProto::decode(encoded.as_slice()).unwrap();
    // The default English tokenizer stems "missing" to "miss".
    assert_eq!(statistics.terms, ["miss"]);
    assert_eq!(statistics.corpora.len(), 1);
    let corpus = &statistics.corpora[0];
    assert_eq!(corpus.num_docs, Some(0));
    assert_eq!(corpus.total_tokens, Some(0));
    assert_eq!(corpus.terms.len(), 1);
    assert_eq!(corpus.terms[0].term_index, Some(0));
    assert_eq!(corpus.terms[0].document_frequency, Some(0));
}

#[tokio::test]
async fn test_fts_global_statistics_bounded_handles_and_single_pass_reads() {
    use lance_index::optimize::OptimizeOptions;
    use lance_io::storage::StorageParams;
    use lance_io::utils::tracking_store::IOTracker;

    use crate::dataset::builder::DatasetBuilder;
    use crate::dataset::scanner::fts::{
        FTS_STATS_LIVE_HANDLE_TRACKER, FTS_STATS_OPEN_MEMORY_BUDGET_OVERRIDE, FtsStatsHandleTracker,
    };
    use crate::io::exec::fts::segments::{
        FTS_STATS_OPEN_MEMORY_BUDGET_BYTES, MAX_CONCURRENT_FTS_STATS_OPENS,
    };

    let test_dir = TempStrDir::default();
    let num_segments = 16usize;
    let params = InvertedIndexParams::default()
        .lower_case(true)
        .stem(false)
        .with_position(true);

    let make_segment = |seg: usize| {
        let letter = (b'p' - seg as u8) as char;
        let ids: Vec<i32> = (0..16).map(|r| (seg * 16 + r) as i32).collect();
        let texts: Vec<String> = (0..16)
            .map(|r| format!("pref{letter}{r:02} sharedalpha seg{seg}tok{r}"))
            .collect();
        let batch = arrow_array::record_batch!(("id", Int32, ids), ("text", Utf8, texts)).unwrap();
        let schema = batch.schema();
        RecordBatchIterator::new(vec![Ok(batch)], schema)
    };

    let mut ds = Dataset::write(make_segment(0), test_dir.as_str(), None)
        .await
        .unwrap();
    ds.create_index(&["text"], IndexType::Inverted, None, &params, false)
        .await
        .unwrap();
    for seg in 1..num_segments {
        ds.append(make_segment(seg), None).await.unwrap();
        ds.optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();
    }
    assert_eq!(ds.load_indices().await.unwrap().len(), num_segments);
    drop(ds);

    let query: FtsQuery = BooleanQuery::new([
        (
            Occur::Must,
            MatchQuery::new("sharedalpha".into())
                .with_column(Some("text".into()))
                .into(),
        ),
        (
            Occur::Should,
            MatchQuery::new("pref".into())
                .with_column(Some("text".into()))
                .with_last_as_prefix(true)
                .with_max_expansions(10)
                .into(),
        ),
    ])
    .into();

    let mut baseline_bytes: Option<Vec<u8>> = None;
    // Test store I/O parallelism caps (1, 2), a tight byte budget (1.5 MiB ->
    // at most 2-3 ~512 KiB segments open concurrently out of 16), and the
    // default 32 MiB budget (all 16 tiny segments in a single parallel wave).
    for (label, io_parallelism, budget_bytes, expected_cap) in [
        ("io_1", 1usize, FTS_STATS_OPEN_MEMORY_BUDGET_BYTES, 1usize),
        ("io_2", 2usize, FTS_STATS_OPEN_MEMORY_BUDGET_BYTES, 2usize),
        ("tight_budget_1_5mib", 64usize, 1536 * 1024, 3usize),
        (
            "default_budget_32mib",
            64usize,
            FTS_STATS_OPEN_MEMORY_BUDGET_BYTES,
            MAX_CONCURRENT_FTS_STATS_OPENS,
        ),
    ] {
        let io = Arc::new(IOTracker::default());
        let store_params = StorageParams {
            backend_wrappers: vec![io.clone()],
            io_parallelism: Some(io_parallelism),
            ..Default::default()
        };
        let cold_ds = DatasetBuilder::from_uri(test_dir.as_str())
            .with_index_cache_size_bytes(0)
            .with_metadata_cache_size_bytes(0)
            .with_store_params(store_params)
            .load()
            .await
            .unwrap();
        io.incremental_stats();

        let tracker = FtsStatsHandleTracker::new();
        let encoded = FTS_STATS_OPEN_MEMORY_BUDGET_OVERRIDE
            .scope(
                budget_bytes,
                FTS_STATS_LIVE_HANDLE_TRACKER.scope(tracker.clone(), async {
                    fn assert_send<T: Send>(fut: T) -> T {
                        fut
                    }
                    let mut scanner = cold_ds.scan();
                    scanner
                        .full_text_search(FullTextSearchQuery::new_query(query.clone()))
                        .unwrap();
                    assert_send(scanner.fts_global_statistics()).await.unwrap()
                }),
            )
            .await;

        assert_eq!(tracker.opened(), num_segments);
        assert!(
            tracker.peak() <= expected_cap,
            "{label} (io_parallelism={io_parallelism}, budget={budget_bytes}): \
             peak live handles {} exceeded cap {expected_cap}",
            tracker.peak()
        );
        assert_eq!(
            tracker.live(),
            0,
            "all segment handles must be dropped before fts_global_statistics returns"
        );

        // Single-pass verification: each segment's tokens.lance should be read
        // at most once (no multi-pass re-open).
        let stats = io.incremental_stats();
        let mut tokens_reads_by_path: HashMap<String, usize> = HashMap::new();
        for req in &stats.requests {
            if matches!(req.method, "get" | "get_opts" | "get_range" | "get_ranges")
                && req.path.as_ref().ends_with("tokens.lance")
            {
                *tokens_reads_by_path
                    .entry(req.path.as_ref().to_owned())
                    .or_default() += 1;
            }
        }
        assert_eq!(
            tokens_reads_by_path.len(),
            num_segments,
            "expected every segment's tokens.lance to be read once"
        );
        for (path, count) in &tokens_reads_by_path {
            assert!(
                *count <= 4,
                "unexpectedly high read count ({count}) for {path}, possible segment re-open"
            );
        }

        if let Some(prev) = &baseline_bytes {
            assert_eq!(
                &encoded, prev,
                "encoded statistics must be byte-identical regardless of open concurrency"
            );
        } else {
            baseline_bytes = Some(encoded);
        }
    }
}

#[test]
fn test_fts_stats_byte_budget_planner_handles_large_and_legacy_segments() {
    use lance_table::format::{IndexFile, IndexMetadata};
    use uuid::Uuid;

    use crate::io::exec::fts::segments::{
        FTS_STATS_OPEN_MEMORY_BUDGET_BYTES, estimated_fts_stats_segment_bytes,
        fts_stats_budget_permits, fts_stats_first_wave_len,
        fts_stats_open_memory_budget_for_cgroup,
    };

    const MIB: u64 = 1024 * 1024;
    // Uncapped or >= 2 GiB uses the full 256 MiB budget; constrained (< 2 GiB)
    // scales down to limit / 4 clamped to [16 MiB, 256 MiB].
    assert_eq!(
        fts_stats_open_memory_budget_for_cgroup(None),
        FTS_STATS_OPEN_MEMORY_BUDGET_BYTES
    );
    assert_eq!(
        fts_stats_open_memory_budget_for_cgroup(Some(4096 * MIB)),
        256 * 1024 * 1024
    );
    assert_eq!(
        fts_stats_open_memory_budget_for_cgroup(Some(512 * MIB)),
        128 * 1024 * 1024
    );
    assert_eq!(
        fts_stats_open_memory_budget_for_cgroup(Some(128 * MIB)),
        32 * 1024 * 1024
    );
    assert_eq!(
        fts_stats_open_memory_budget_for_cgroup(Some(32 * MIB)),
        16 * 1024 * 1024
    );

    let tight_budget = fts_stats_open_memory_budget_for_cgroup(Some(128 * MIB)); // 32 MiB

    let make_file = |path: &str, size_bytes: u64| IndexFile {
        path: path.to_string(),
        size_bytes,
        file_metadata_size_bytes: None,
        digest: None,
    };
    let make_meta = |files: Option<Vec<IndexFile>>| IndexMetadata {
        uuid: Uuid::new_v4(),
        name: "text_idx".to_string(),
        fields: vec![0],
        covering_fields: vec![],
        dataset_version: 1,
        fragment_bitmap: None,
        index_details: None,
        index_version: 3,
        created_at: None,
        base_id: None,
        files,
        clustering_id: None,
        metadata: HashMap::new(),
        local_fragment_aliases: std::collections::BTreeMap::new(),
        minor_version: 0,
        column_group_id: None,
        content_digest: None,
    };

    // Legacy segment without manifest file list falls back to conservative 4 MiB.
    let legacy = make_meta(None);
    assert_eq!(estimated_fts_stats_segment_bytes(&legacy), 4 * 1024 * 1024);
    let legacy_segs: Vec<_> = (0..16).map(|_| legacy.clone()).collect();
    assert_eq!(fts_stats_first_wave_len(&legacy_segs, 64, tight_budget), 8);

    // Manifest with zero-byte token size falls back to conservative 4 MiB.
    let zero_sized = make_meta(Some(vec![make_file("part_0_tokens.lance", 0)]));
    assert_eq!(
        estimated_fts_stats_segment_bytes(&zero_sized),
        4 * 1024 * 1024
    );

    // Multi-partition large FST segment sums across partitions (2x token bytes + 512 KiB/part).
    let large = make_meta(Some(vec![
        make_file("part_0_tokens.lance", 4 * 1024 * 1024),
        make_file("part_1_tokens.lance", 2 * 1024 * 1024),
        make_file("part_0_invert.lance", 20 * 1024 * 1024),
    ]));
    assert_eq!(
        estimated_fts_stats_segment_bytes(&large),
        12 * 1024 * 1024 + 2 * 512 * 1024
    );
    let large_segs: Vec<_> = (0..32).map(|_| large.clone()).collect();
    // 13 MiB/seg -> 2 segments fit in 32 MiB tight budget; 19 fit in 256 MiB ample budget.
    assert_eq!(fts_stats_first_wave_len(&large_segs, 64, tight_budget), 2);
    assert_eq!(
        fts_stats_first_wave_len(&large_segs, 64, FTS_STATS_OPEN_MEMORY_BUDGET_BYTES),
        19
    );

    // Single oversized segment (> budget) still admits wave0_len = 1 and clamps permits.
    let huge = make_meta(Some(vec![make_file("tokens.lance", 40 * 1024 * 1024)]));
    let huge_segs = vec![huge.clone(), huge];
    assert_eq!(fts_stats_first_wave_len(&huge_segs, 64, tight_budget), 1);
    let total_permits = fts_stats_budget_permits(tight_budget);
    assert!(
        fts_stats_budget_permits(estimated_fts_stats_segment_bytes(&huge_segs[0]))
            .min(total_permits)
            == total_permits
    );
}

#[tokio::test]
async fn test_fts_global_statistics_parity_and_ranking_equivalence() {
    use lance_index::metrics::NoOpMetricsCollector;
    use lance_index::optimize::OptimizeOptions;
    use lance_index::prefilter::NoFilter;
    use lance_index::scalar::inverted::query::{BoostQuery, MultiMatchQuery, Operator, Tokens};
    use lance_index::scalar::inverted::{
        DocumentGranularity, MemBM25Scorer, PreparedBm25Query, PreparedFtsQueryLeaf,
        compound_search_prepared_leaves, prepare_fts_global_statistics,
    };
    use lance_select::MaskDomain;

    use crate::dataset::builder::DatasetBuilder;
    use crate::dataset::retrieval::CheckedIndexedBm25;
    use crate::io::exec::fts::segments::open_fts_segments;

    fn decode_prepared_leaves_from_proto(
        proto: &crate::pb::FtsGlobalStatisticsProto,
    ) -> Vec<(crate::pb::FtsQueryLeafKind, Arc<PreparedBm25Query>)> {
        let corpus = &proto.corpora[0];
        let mut token_docs = HashMap::with_capacity(corpus.terms.len());
        for stat in &corpus.terms {
            let term = proto.terms[stat.term_index.unwrap() as usize].clone();
            token_docs.insert(term, stat.document_frequency.unwrap() as usize);
        }
        let scorer = Arc::new(MemBM25Scorer::new(
            corpus.total_tokens.unwrap(),
            corpus.num_docs.unwrap() as usize,
            token_docs,
        ));
        proto
            .query_leaves
            .iter()
            .map(|leaf| {
                let kind = crate::pb::FtsQueryLeafKind::try_from(leaf.kind).unwrap();
                let mut terms = Vec::with_capacity(leaf.tokens.len());
                let mut positions = Vec::with_capacity(leaf.tokens.len());
                let mut groups = Vec::with_capacity(leaf.tokens.len());
                for tok in &leaf.tokens {
                    terms.push(proto.terms[tok.term_index.unwrap() as usize].clone());
                    let pos = tok.query_position.unwrap();
                    positions.push(pos);
                    groups.push(pos);
                }
                let tokens = Tokens::try_from_parts(
                    terms,
                    positions,
                    groups,
                    lance_index::scalar::inverted::document_tokenizer::DocType::Text,
                )
                .unwrap();
                let prepared = Arc::new(PreparedBm25Query::from_parts(
                    Arc::new(tokens),
                    Arc::clone(&scorer),
                    leaf.has_all_query_positions.unwrap(),
                ));
                (kind, prepared)
            })
            .collect()
    }

    async fn reference_proto_bytes(
        ds: &Dataset,
        column: &str,
        granularity: DocumentGranularity,
        query: &FtsQuery,
        params: &lance_index::scalar::inverted::query::FtsSearchParams,
    ) -> (
        Vec<u8>,
        Vec<Arc<lance_index::scalar::inverted::InvertedIndex>>,
        lance_index::scalar::inverted::PreparedFtsGlobalStatistics,
    ) {
        let segments = crate::index::scalar::inverted::load_segments(ds, column, granularity)
            .await
            .unwrap()
            .unwrap();
        let indices = open_fts_segments(ds, column, &segments, &NoOpMetricsCollector)
            .await
            .unwrap();
        let prepared = prepare_fts_global_statistics(&indices, query, params, None)
            .await
            .unwrap();
        let scorer = prepared.scorer();
        let mut term_statistics = scorer
            .token_docs
            .iter()
            .map(|(t, df)| (t.clone(), *df))
            .collect::<Vec<_>>();
        term_statistics.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        let mut term_indices = HashMap::new();
        let mut terms = Vec::new();
        let mut corpus_terms = Vec::new();
        for (idx, (term, df)) in term_statistics.iter().enumerate() {
            term_indices.insert(term.as_str(), idx as u32);
            terms.push(term.clone());
            corpus_terms.push(crate::pb::FtsCorpusTermStatisticsProto {
                term_index: Some(idx as u32),
                document_frequency: Some(*df as u64),
            });
        }
        let query_leaves = prepared
            .query_leaves()
            .iter()
            .enumerate()
            .map(|(leaf_ordinal, leaf)| {
                let is_phrase = matches!(leaf, PreparedFtsQueryLeaf::Phrase(_));
                let (kind, q) = match leaf {
                    PreparedFtsQueryLeaf::Match(q) => (crate::pb::FtsQueryLeafKind::Match, q),
                    PreparedFtsQueryLeaf::Phrase(q) => (crate::pb::FtsQueryLeafKind::Phrase, q),
                };
                let mut tokens = Vec::new();
                for i in 0..q.tokens().len() {
                    let term = q.tokens().get_token(i);
                    let pos = if is_phrase {
                        q.tokens().position(i)
                    } else {
                        q.tokens().term_group(i)
                    };
                    tokens.push((pos, term_indices[term]));
                }
                tokens.sort_unstable();
                tokens.dedup();
                crate::pb::FtsPreparedQueryLeafProto {
                    leaf_ordinal: Some(leaf_ordinal as u32),
                    kind: kind as i32,
                    corpus_indices: vec![0],
                    tokens: tokens
                        .into_iter()
                        .map(
                            |(query_position, term_index)| crate::pb::FtsPreparedTokenProto {
                                term_index: Some(term_index),
                                query_position: Some(query_position),
                            },
                        )
                        .collect(),
                    has_all_query_positions: Some(q.has_all_query_positions()),
                }
            })
            .collect();
        let mut segment_uuids = segments
            .iter()
            .map(|s| s.uuid.as_bytes().to_vec())
            .collect::<Vec<_>>();
        segment_uuids.sort_unstable();
        let proto = crate::pb::FtsGlobalStatisticsProto {
            schema_version: crate::pb::FtsGlobalStatisticsSchemaVersion::V1 as i32,
            dataset_version: ds.version_id(),
            terms,
            corpora: vec![crate::pb::FtsCorpusStatisticsProto {
                index_name: segments[0].name.clone(),
                column: column.to_owned(),
                document_granularity: match granularity {
                    DocumentGranularity::Row => crate::pb::FtsDocumentGranularity::Row as i32,
                    DocumentGranularity::ListElement => {
                        crate::pb::FtsDocumentGranularity::ListElement as i32
                    }
                },
                count_unit: crate::pb::FtsCorpusCountUnit::Document as i32,
                segment_uuids,
                num_docs: Some(scorer.num_docs as u64),
                total_tokens: Some(scorer.total_tokens),
                terms: corpus_terms,
            }],
            query_leaves,
        };
        (proto.encode_to_vec(), indices, prepared)
    }

    // 1. Multi-segment Row dataset (12 segments in reverse lexical order 'l'..'a')
    //    with deletions (row deletes + deleted fragment) and an unindexed fragment.
    let dir = TempStrDir::default();
    let params = InvertedIndexParams::default()
        .lower_case(true)
        .stem(false)
        .with_position(true);
    let make_batch = |seg: usize| {
        let letter = (b'l' - (seg % 12) as u8) as char;
        let ids: Vec<i32> = (0..12).map(|r| (seg * 12 + r) as i32).collect();
        let texts: Vec<String> = (0usize..12)
            .map(|r| {
                let mut s = format!("pref{letter}{r:02} alpha phrase one two");
                if r.is_multiple_of(2) {
                    s.push_str(" beta");
                }
                if seg == 11 && r == 1 {
                    s.push_str(" zzzexact");
                }
                if seg.is_multiple_of(3) {
                    s.push_str(" gamma");
                }
                s
            })
            .collect();
        let batch = arrow_array::record_batch!(("id", Int32, ids), ("text", Utf8, texts)).unwrap();
        let schema = batch.schema();
        RecordBatchIterator::new(vec![Ok(batch)], schema)
    };
    let mut ds = Dataset::write(make_batch(0), dir.as_str(), None)
        .await
        .unwrap();
    ds.create_index(
        &["text"],
        IndexType::Inverted,
        Some("text_idx".into()),
        &params,
        false,
    )
    .await
    .unwrap();
    for seg in 1..12 {
        ds.append(make_batch(seg), None).await.unwrap();
        ds.optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();
    }
    // Delete individual rows and a whole fragment, plus append an unindexed fragment.
    ds.delete("id IN (1, 13, 25)").await.unwrap();
    ds.delete("id >= 24 AND id < 36").await.unwrap();
    ds.append(make_batch(12), None).await.unwrap();
    drop(ds);

    let ds = Arc::new(
        DatasetBuilder::from_uri(dir.as_str())
            .with_index_cache_size_bytes(0)
            .with_store_params(lance_io::storage::StorageParams {
                io_parallelism: Some(2),
                ..Default::default()
            })
            .load()
            .await
            .unwrap(),
    );

    // 1a. Exact Match OR & AND: verify byte-for-byte proto AND CheckedIndexedBm25 ranking.
    for exact_query in [
        MatchQuery::new("alpha missingterm beta".into())
            .with_column(Some("text".into()))
            .with_operator(Operator::Or),
        MatchQuery::new("alpha beta".into())
            .with_column(Some("text".into()))
            .with_operator(Operator::And),
    ] {
        let fts_query: FtsQuery = exact_query.clone().into();
        let mut scanner = ds.scan();
        scanner
            .full_text_search(FullTextSearchQuery::new_query(fts_query.clone()))
            .unwrap();
        let actual_bytes = scanner.fts_global_statistics().await.unwrap();
        let (ref_bytes, _, _) = reference_proto_bytes(
            &ds,
            "text",
            DocumentGranularity::Row,
            &fts_query,
            &lance_index::scalar::inverted::query::FtsSearchParams::new(),
        )
        .await;
        assert_eq!(actual_bytes, ref_bytes);

        let full_text_query = FullTextSearchQuery::new_query(fts_query.clone());
        let checked = CheckedIndexedBm25::try_from_bytes(
            Arc::clone(&ds),
            "text_idx",
            &full_text_query,
            &actual_bytes,
            1024 * 1024,
        )
        .await
        .unwrap();
        let ref_checked = CheckedIndexedBm25::try_from_bytes(
            Arc::clone(&ds),
            "text_idx",
            &full_text_query,
            &ref_bytes,
            1024 * 1024,
        )
        .await
        .unwrap();
        let actual_hits = checked
            .search_indexed_segments(
                checked.corpus_segment_uuids(),
                Some(20),
                None,
                MaskDomain::RowId,
                Arc::new(NoOpMetricsCollector),
            )
            .await
            .unwrap();
        let ref_hits = ref_checked
            .search_indexed_segments(
                ref_checked.corpus_segment_uuids(),
                Some(20),
                None,
                MaskDomain::RowId,
                Arc::new(NoOpMetricsCollector),
            )
            .await
            .unwrap();
        assert_eq!(actual_hits.row_ids, ref_hits.row_ids);
        assert_eq!(actual_hits.scores, ref_hits.scores);
    }

    // 1b. Non-CheckedIndexedBm25 shapes: Phrase, Fuzzy OR, Fuzzy fair-AND,
    //     max_expansions = 0 & 1, last_as_prefix, Compound (Boolean/Boost/MultiMatch).
    let complex_queries: Vec<(&str, FtsQuery)> = vec![
        (
            "phrase_slop",
            PhraseQuery::new("phrase one two".into())
                .with_column(Some("text".into()))
                .with_slop(1)
                .into(),
        ),
        (
            "fuzzy_or_reverse_cap",
            MatchQuery::new("pref".into())
                .with_column(Some("text".into()))
                .with_last_as_prefix(true)
                .with_max_expansions(10)
                .into(),
        ),
        (
            "fuzzy_fair_and",
            MatchQuery::new("zzzexact pref".into())
                .with_column(Some("text".into()))
                .with_operator(Operator::And)
                .with_fuzziness(Some(1))
                .with_last_as_prefix(true)
                .with_max_expansions(6)
                .into(),
        ),
        (
            "fuzzy_fair_and_two_fuzzy_groups",
            MatchQuery::new("alphx betx".into())
                .with_column(Some("text".into()))
                .with_operator(Operator::And)
                .with_fuzziness(Some(1))
                .with_max_expansions(6)
                .into(),
        ),
        (
            "fuzzy_max_expansions_zero",
            MatchQuery::new("pref".into())
                .with_column(Some("text".into()))
                .with_last_as_prefix(true)
                .with_max_expansions(0)
                .into(),
        ),
        (
            "fuzzy_max_expansions_one",
            MatchQuery::new("pref".into())
                .with_column(Some("text".into()))
                .with_last_as_prefix(true)
                .with_max_expansions(1)
                .into(),
        ),
        (
            "compound_boolean_boost_multimatch",
            BooleanQuery::new([
                (
                    Occur::Must,
                    BoostQuery::new(
                        MatchQuery::new("alpha".into())
                            .with_column(Some("text".into()))
                            .into(),
                        MatchQuery::new("gamma".into())
                            .with_column(Some("text".into()))
                            .into(),
                        Some(0.4),
                    )
                    .into(),
                ),
                (
                    Occur::Should,
                    MatchQuery::new("pref".into())
                        .with_column(Some("text".into()))
                        .with_last_as_prefix(true)
                        .with_max_expansions(8)
                        .into(),
                ),
                (
                    Occur::Should,
                    MultiMatchQuery::try_new("beta".into(), vec!["text".into()])
                        .unwrap()
                        .into(),
                ),
            ])
            .into(),
        ),
    ];

    for (name, query) in complex_queries {
        let mut scanner = ds.scan();
        scanner
            .full_text_search(FullTextSearchQuery::new_query(query.clone()))
            .unwrap();
        let actual_bytes = scanner.fts_global_statistics().await.unwrap();
        let search_params = lance_index::scalar::inverted::query::FtsSearchParams::new();
        let (ref_bytes, indices, ref_prepared) = reference_proto_bytes(
            &ds,
            "text",
            DocumentGranularity::Row,
            &query,
            &search_params,
        )
        .await;
        assert_eq!(actual_bytes, ref_bytes, "proto mismatch for {name}");

        let proto = crate::pb::FtsGlobalStatisticsProto::decode(actual_bytes.as_slice()).unwrap();
        let decoded_leaves = decode_prepared_leaves_from_proto(&proto);
        if decoded_leaves.len() == 1 {
            let (kind, actual_leaf) = &decoded_leaves[0];
            let ref_leaf = match &ref_prepared.query_leaves()[0] {
                PreparedFtsQueryLeaf::Match(q) | PreparedFtsQueryLeaf::Phrase(q) => {
                    Arc::new(q.clone())
                }
            };
            let (leaf_params, op) = match &query {
                FtsQuery::Match(m) => (
                    Arc::new(
                        search_params
                            .clone()
                            .with_limit(Some(25))
                            .with_fuzziness(m.fuzziness)
                            .with_max_expansions(m.max_expansions)
                            .with_prefix_length(m.prefix_length)
                            .with_last_as_prefix(m.last_as_prefix),
                    ),
                    m.operator,
                ),
                FtsQuery::Phrase(p) => (
                    Arc::new(
                        search_params
                            .clone()
                            .with_limit(Some(25))
                            .with_phrase_slop(Some(p.slop)),
                    ),
                    Operator::And,
                ),
                _ => unreachable!(),
            };
            assert!(matches!(
                kind,
                crate::pb::FtsQueryLeafKind::Match | crate::pb::FtsQueryLeafKind::Phrase
            ));
            let mut total_hits = 0usize;
            for index in &indices {
                let actual_res = index
                    .bm25_search_prepared(
                        Arc::clone(actual_leaf),
                        Arc::clone(&leaf_params),
                        op,
                        Arc::new(NoFilter),
                        Arc::new(NoOpMetricsCollector),
                    )
                    .await
                    .unwrap();
                let ref_res = index
                    .bm25_search_prepared(
                        Arc::clone(&ref_leaf),
                        Arc::clone(&leaf_params),
                        op,
                        Arc::new(NoFilter),
                        Arc::new(NoOpMetricsCollector),
                    )
                    .await
                    .unwrap();
                assert_eq!(actual_res, ref_res, "ranking mismatch for {name}");
                total_hits += actual_res.0.len();
            }
            if name != "fuzzy_max_expansions_zero" {
                assert!(
                    total_hits > 0,
                    "expected non-empty ranked hits across segments for {name}"
                );
            }
        } else {
            let actual_prepared_leaves = decoded_leaves
                .into_iter()
                .map(|(_, q)| q)
                .collect::<Vec<_>>();
            let ref_prepared_leaves = ref_prepared
                .query_leaves()
                .iter()
                .map(|l| match l {
                    PreparedFtsQueryLeaf::Match(q) | PreparedFtsQueryLeaf::Phrase(q) => {
                        Arc::new(q.clone())
                    }
                })
                .collect::<Vec<_>>();
            let limited_params = search_params.clone().with_limit(Some(25));
            let actual_res = compound_search_prepared_leaves(
                &indices,
                &query,
                &limited_params,
                Arc::new(NoFilter),
                Arc::new(NoOpMetricsCollector),
                &actual_prepared_leaves,
            )
            .await
            .unwrap();
            let ref_res = compound_search_prepared_leaves(
                &indices,
                &query,
                &limited_params,
                Arc::new(NoFilter),
                Arc::new(NoOpMetricsCollector),
                &ref_prepared_leaves,
            )
            .await
            .unwrap();
            assert_eq!(actual_res, ref_res, "compound ranking mismatch for {name}");
            assert!(
                !actual_res.0.is_empty(),
                "expected non-empty ranked hits for compound query {name}"
            );
        }
    }

    // 2. ListElement granularity: byte-for-byte proto + bm25_search_prepared_documents
    //    comparing (row_id, doc_index, score).
    let list_dir = TempStrDir::default();
    let list_schema = Arc::new(arrow_schema::Schema::new(vec![arrow_schema::Field::new(
        "tags",
        arrow_schema::DataType::List(Arc::new(arrow_schema::Field::new(
            "item",
            arrow_schema::DataType::Utf8,
            true,
        ))),
        false,
    )]));
    let make_list_batch = |seg: usize| {
        let mut builder =
            arrow_array::builder::ListBuilder::new(arrow_array::builder::StringBuilder::new());
        for row in 0..8 {
            builder
                .values()
                .append_value(format!("alpha seg{seg}_a{row}"));
            builder
                .values()
                .append_value(format!("beta elem_{seg}_{row}"));
            builder.append(true);
        }
        let batch =
            RecordBatch::try_new(list_schema.clone(), vec![Arc::new(builder.finish())]).unwrap();
        RecordBatchIterator::new(vec![Ok(batch)], list_schema.clone())
    };
    let list_params = InvertedIndexParams::default()
        .lower_case(true)
        .stem(false)
        .document_granularity(DocumentGranularity::ListElement);
    let mut list_ds = Dataset::write(make_list_batch(0), list_dir.as_str(), None)
        .await
        .unwrap();
    list_ds
        .create_index(&["tags"], IndexType::Inverted, None, &list_params, false)
        .await
        .unwrap();
    for seg in 1..6 {
        list_ds.append(make_list_batch(seg), None).await.unwrap();
        list_ds
            .optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();
    }
    drop(list_ds);

    let list_ds = DatasetBuilder::from_uri(list_dir.as_str())
        .with_index_cache_size_bytes(0)
        .with_store_params(lance_io::storage::StorageParams {
            io_parallelism: Some(2),
            ..Default::default()
        })
        .load()
        .await
        .unwrap();
    let list_query: FtsQuery = MatchQuery::new("alpha beta".into())
        .with_column(Some("tags".into()))
        .with_document_granularity(DocumentGranularity::ListElement)
        .into();
    let mut list_scanner = list_ds.scan();
    list_scanner
        .full_text_search(FullTextSearchQuery::new_query(list_query.clone()))
        .unwrap();
    let actual_list_bytes = list_scanner.fts_global_statistics().await.unwrap();
    let (ref_list_bytes, list_indices, ref_list_prepared) = reference_proto_bytes(
        &list_ds,
        "tags",
        DocumentGranularity::ListElement,
        &list_query,
        &lance_index::scalar::inverted::query::FtsSearchParams::new(),
    )
    .await;
    assert_eq!(actual_list_bytes, ref_list_bytes);

    let list_proto =
        crate::pb::FtsGlobalStatisticsProto::decode(actual_list_bytes.as_slice()).unwrap();
    let (_, actual_list_leaf) = &decode_prepared_leaves_from_proto(&list_proto)[0];
    let ref_list_leaf = match &ref_list_prepared.query_leaves()[0] {
        PreparedFtsQueryLeaf::Match(q) | PreparedFtsQueryLeaf::Phrase(q) => Arc::new(q.clone()),
    };
    let list_search_params =
        Arc::new(lance_index::scalar::inverted::query::FtsSearchParams::new().with_limit(Some(20)));
    for index in &list_indices {
        let actual_docs = index
            .bm25_search_prepared_documents(
                Arc::clone(actual_list_leaf),
                Arc::clone(&list_search_params),
                Operator::Or,
                Arc::new(NoFilter),
                Arc::new(NoOpMetricsCollector),
            )
            .await
            .unwrap();
        let ref_docs = index
            .bm25_search_prepared_documents(
                Arc::clone(&ref_list_leaf),
                Arc::clone(&list_search_params),
                Operator::Or,
                Arc::new(NoFilter),
                Arc::new(NoOpMetricsCollector),
            )
            .await
            .unwrap();
        let actual_coords: Vec<_> = actual_docs
            .iter()
            .map(|d| (d.row_id, d.doc_index.clone(), d.score.0.to_bits()))
            .collect();
        let ref_coords: Vec<_> = ref_docs
            .iter()
            .map(|d| (d.row_id, d.doc_index.clone(), d.score.0.to_bits()))
            .collect();
        assert_eq!(
            actual_coords, ref_coords,
            "ListElement document coordinates/scores mismatch"
        );
        assert!(
            actual_docs.iter().any(|d| !d.doc_index.is_empty()),
            "expected non-empty ListElement doc_index coordinates"
        );
    }

    // 3. Custom stop words + JSON tokenizer parity.
    let stop_dir = TempStrDir::default();
    let stop_params = InvertedIndexParams::default()
        .lower_case(true)
        .stem(false)
        .remove_stop_words(true)
        .custom_stop_words(Some(vec!["customstop".into()]));
    let stop_batch = |seg: usize| {
        let batch = arrow_array::record_batch!((
            "text",
            Utf8,
            vec![format!("customstop keepword seg{seg}")]
        ))
        .unwrap();
        let schema = batch.schema();
        RecordBatchIterator::new(vec![Ok(batch)], schema)
    };
    let mut stop_ds = Dataset::write(stop_batch(0), stop_dir.as_str(), None)
        .await
        .unwrap();
    stop_ds
        .create_index(&["text"], IndexType::Inverted, None, &stop_params, false)
        .await
        .unwrap();
    for seg in 1..4 {
        stop_ds.append(stop_batch(seg), None).await.unwrap();
        stop_ds
            .optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();
    }
    let stop_query: FtsQuery = MatchQuery::new("customstop keepword".into())
        .with_column(Some("text".into()))
        .into();
    let mut stop_scanner = stop_ds.scan();
    stop_scanner
        .full_text_search(FullTextSearchQuery::new_query(stop_query.clone()))
        .unwrap();
    let actual_stop = stop_scanner.fts_global_statistics().await.unwrap();
    let (ref_stop, _, _) = reference_proto_bytes(
        &stop_ds,
        "text",
        DocumentGranularity::Row,
        &stop_query,
        &lance_index::scalar::inverted::query::FtsSearchParams::new(),
    )
    .await;
    assert_eq!(actual_stop, ref_stop);
    let stop_proto = crate::pb::FtsGlobalStatisticsProto::decode(actual_stop.as_slice()).unwrap();
    assert_eq!(stop_proto.terms, vec!["keepword"]);

    let json_dir = TempStrDir::default();
    let json_params = InvertedIndexParams::default()
        .lance_tokenizer("json".into())
        .lower_case(true)
        .stem(false);
    let json_batch = |seg: usize| {
        let batch = arrow_array::record_batch!((
            "doc",
            Utf8,
            vec![format!(r#"{{"title":"alpha seg{seg}","count":1}}"#)]
        ))
        .unwrap();
        let schema = batch.schema();
        RecordBatchIterator::new(vec![Ok(batch)], schema)
    };
    let mut json_ds = Dataset::write(json_batch(0), json_dir.as_str(), None)
        .await
        .unwrap();
    json_ds
        .create_index(&["doc"], IndexType::Inverted, None, &json_params, false)
        .await
        .unwrap();
    for seg in 1..4 {
        json_ds.append(json_batch(seg), None).await.unwrap();
        json_ds
            .optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();
    }
    let json_query: FtsQuery = MatchQuery::new("title,str,alpha".into())
        .with_column(Some("doc".into()))
        .into();
    let mut json_scanner = json_ds.scan();
    json_scanner
        .full_text_search(FullTextSearchQuery::new_query(json_query.clone()))
        .unwrap();
    let actual_json = json_scanner.fts_global_statistics().await.unwrap();
    let (ref_json, _, _) = reference_proto_bytes(
        &json_ds,
        "doc",
        DocumentGranularity::Row,
        &json_query,
        &lance_index::scalar::inverted::query::FtsSearchParams::new(),
    )
    .await;
    assert_eq!(actual_json, ref_json);

    // 4. Legacy 0.27.0 fixture parity.
    let legacy_dir = copy_test_data_to_tmp("0.27.0/legacy_fts_index").unwrap();
    let legacy_ds = Dataset::open(&legacy_dir.path_str()).await.unwrap();
    let legacy_query: FtsQuery = MatchQuery::new("hello world".into())
        .with_column(Some("text".into()))
        .into();
    let mut legacy_scanner = legacy_ds.scan();
    legacy_scanner
        .full_text_search(FullTextSearchQuery::new_query(legacy_query.clone()))
        .unwrap();
    let actual_legacy = legacy_scanner.fts_global_statistics().await.unwrap();
    let (ref_legacy, _, _) = reference_proto_bytes(
        &legacy_ds,
        "text",
        DocumentGranularity::Row,
        &legacy_query,
        &lance_index::scalar::inverted::query::FtsSearchParams::new(),
    )
    .await;
    assert_eq!(actual_legacy, ref_legacy);
}
