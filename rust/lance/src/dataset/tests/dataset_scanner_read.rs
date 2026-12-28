// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::{Duration, Instant};

use arrow::array::as_primitive_array;
use arrow::datatypes::{Int32Type, Int64Type};
use arrow_array::builder::{LargeBinaryBuilder, MapBuilder, StringBuilder};
use arrow_array::cast::AsArray;
use arrow_array::types::{Float32Type, UInt64Type};
use arrow_array::{
    Array, ArrayRef, BinaryArray, BooleanArray, Decimal128Array, DictionaryArray,
    FixedSizeBinaryArray, FixedSizeListArray, Float16Array, Float32Array, Float64Array, Int8Array,
    Int32Array, Int64Array, LargeBinaryArray, LargeListArray, LargeStringArray, ListArray,
    NullArray, RecordBatch, RecordBatchIterator, StringArray, StructArray, UInt64Array,
};
use arrow_buffer::{NullBuffer, OffsetBuffer};
use arrow_schema::{DataType, Field as ArrowField, Fields, Schema as ArrowSchema};
use arrow_select::concat::concat_batches;
use futures::TryStreamExt;
use futures::stream::StreamExt;
use half::f16;
use lance_arrow::SchemaExt;
use lance_arrow::dictionary::trim_batch_dictionaries;
use lance_core::cache::{CacheSnapshotMode, LanceCache};
use lance_core::utils::tempfile::TempStrDir;
use lance_core::utils::tokio::get_num_compute_intensive_cpus;
use lance_core::{ROW_ADDR, ROW_ID};
use lance_datagen::{
    ArrayGeneratorExt, BatchCount, ByteCount, Dimension, RowCount, array, gen_batch,
};
use lance_encoding::constants::STRUCTURAL_ENCODING_META_KEY;
use lance_encoding::decoder::{DecoderPlugins, PageEncoding};
use lance_encoding::format::metadata::page_layout::Layout as PageLayout;
use lance_file::reader::{FOOTER_LEN, FileReader, FileReaderOptions};
use lance_file::version::LanceFileVersion;
use lance_index::IndexType;
use lance_index::scalar::inverted::query::MatchQuery;
use lance_index::scalar::minhash_lsh::MinHashQuery;
use lance_index::scalar::{FullTextSearchQuery, ScalarIndexParams};
use lance_index::vector::ApproxMode;
use lance_index::vector::hnsw::builder::HnswBuildParams;
use lance_index::vector::ivf::IvfBuildParams;
use lance_index::vector::pq::PQBuildParams;
use lance_index::vector::sq::builder::SQBuildParams;
use lance_io::scheduler::{ScanScheduler, SchedulerConfig};
use lance_io::storage::StorageParams;
use lance_io::utils::CachedFileSize;
use lance_io::utils::testing::DelayConfig;
use lance_io::utils::tracking_store::IOTracker;
use lance_linalg::distance::MetricType;
use lance_testing::datagen::{BatchGenerator, IncrementingInt32, RandomVector};
use rstest::rstest;

use crate::blob::{BlobArrayBuilder, blob_field};
use crate::dataset::builder::DatasetBuilder;
use crate::dataset::fragment::FileFragment;
use crate::dataset::merge_join::{MergeJoinOptions, MergeJoinStrategy, merge_dataset_with_options};
use crate::dataset::optimize::{CompactionOptions, compact_files};
use crate::dataset::rowids::get_row_id_index;
use crate::dataset::scanner::test_dataset::{
    TestVectorDataset, assert_scan_slice_matches, find_filtered_read,
};
use crate::dataset::scanner::{ColumnOrdering, DatasetRecordBatchStream, MaterializationStyle};
use crate::dataset::write::merge_insert::{WhenMatched, WhenNotMatched};
use crate::dataset::{
    CommitBuilder, Dataset, MergeInsertBuilder, MergeInsertJob, NewColumnTransform, UpdateBuilder,
    UpdateJoinOptions, UpdateJoinStrategy, WriteMode, WriteParams,
};
use crate::datatypes::Schema;
use crate::index::DatasetIndexExt;
use crate::index::vector::VectorIndexParams;
use crate::io::exec::filtered_read::FilteredReadThreadingMode;
use crate::utils::test::{DatagenExt, FragmentCount, FragmentRowCount, ThrottledStoreWrapper};
use crate::{Error, Result};

#[rstest]
#[case::list_22(false, LanceFileVersion::V2_2)]
#[case::large_list_22(true, LanceFileVersion::V2_2)]
#[case::list_23(false, LanceFileVersion::V2_3)]
#[case::large_list_23(true, LanceFileVersion::V2_3)]
#[tokio::test]
async fn test_element_predicate_child_projection(
    #[case] large_list: bool,
    #[case] version: LanceFileVersion,
) {
    // An image annotation list has small fields used in the predicate and a
    // substantially wider sibling payload needed for other queries.
    let mut offsets = vec![0_i64];
    let mut labels = Vec::new();
    let mut scores = Vec::new();
    let mut payloads = Vec::new();
    let mut counts = Vec::new();
    let mut validity = Vec::new();
    let mut matching_ids = Vec::new();
    let mut state = 1234_u64;
    for image in 0..32 {
        let len = if image < 2 { 0 } else { 8 };
        let mut matches = 0_i64;
        for item in 0..len {
            let label = (image + item) % 3;
            let score = if image % 3 == 0 {
                0.5_f32
            } else {
                item as f32 / 8.0
            };
            labels.push(label);
            scores.push(score);
            if label == 1 && score > 0.5 {
                matches += 1;
            }
            let values = (0..768)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    (state as u32) as f32 / u32::MAX as f32
                })
                .collect::<Vec<_>>();
            payloads.extend(values);
        }
        offsets.push(labels.len() as i64);
        validity.push(image != 0);
        counts.push((image != 0).then_some(matches));
        if matches > 0 {
            matching_ids.push(image);
        }
    }
    let payloads = FixedSizeListArray::new(
        Arc::new(ArrowField::new("item", DataType::Float32, false)),
        768,
        Arc::new(Float32Array::from(payloads)),
        None,
    );
    let elements = StructArray::from(vec![
        (
            Arc::new(ArrowField::new("label", DataType::Int32, false)),
            Arc::new(Int32Array::from(labels)) as ArrayRef,
        ),
        (
            Arc::new(ArrowField::new("score", DataType::Float32, false)),
            Arc::new(Float32Array::from(scores)) as ArrayRef,
        ),
        (
            Arc::new(ArrowField::new(
                "embedding",
                payloads.data_type().clone(),
                false,
            )),
            Arc::new(payloads) as ArrayRef,
        ),
    ]);
    let item = Arc::new(ArrowField::new("item", elements.data_type().clone(), true));
    let elements = Arc::new(elements);
    let lists: ArrayRef = if large_list {
        Arc::new(LargeListArray::new(
            item,
            OffsetBuffer::new(offsets.into()),
            elements,
            Some(NullBuffer::from(validity)),
        ))
    } else {
        Arc::new(ListArray::new(
            item,
            OffsetBuffer::new(
                offsets
                    .into_iter()
                    .map(|offset| offset as i32)
                    .collect::<Vec<_>>()
                    .into(),
            ),
            elements,
            Some(NullBuffer::from(validity)),
        ))
    };
    let batch = RecordBatch::try_from_iter(vec![
        (
            "id",
            Arc::new(Int32Array::from_iter_values(0..32)) as ArrayRef,
        ),
        ("detections", lists),
    ])
    .unwrap();
    let dir = TempStrDir::default();
    let dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
        &dir,
        Some(WriteParams {
            max_rows_per_file: 8,
            data_storage_version: Some(version),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let count = "count_elements(detections, 'label = 1 AND score > 0.5')";
    let any = "any_element(detections, 'label = 1 AND score > 0.5')";
    let expected_counts = Arc::new(Int64Array::from(counts.clone())) as ArrayRef;
    let expected_any = Arc::new(BooleanArray::from(
        counts
            .into_iter()
            .map(|c| c.map(|c| c > 0))
            .collect::<Vec<_>>(),
    )) as ArrayRef;
    let stored = dataset.scan().try_into_batch().await.unwrap();
    // A full-list consumer must retain all child fields alongside the scalar
    // expression. This also establishes the I/O baseline on the same dataset.
    dataset.table_state.storage.io_stats_incremental();
    let full = dataset
        .scan()
        .project_with_transform(&[
            ("detections", "detections"),
            ("n", count),
            ("has_match", any),
        ])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let full_read = dataset
        .table_state
        .storage
        .io_stats_incremental()
        .read_bytes;
    assert!(
        full["detections"].to_data() == stored["detections"].to_data(),
        "full-list projection changed the stored annotations"
    );
    assert_eq!(full["n"].to_data(), expected_counts.to_data());
    assert_eq!(full["has_match"].to_data(), expected_any.to_data());

    let narrow = dataset
        .scan()
        .project_with_transform(&[("n", count), ("has_match", any)])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let narrow_read = dataset
        .table_state
        .storage
        .io_stats_incremental()
        .read_bytes;
    assert_eq!(narrow["n"].to_data(), expected_counts.to_data());
    assert_eq!(narrow["has_match"].to_data(), expected_any.to_data());
    assert!(
        narrow_read * 4 < full_read,
        "scalar read {narrow_read}, full read {full_read}"
    );

    // The existing explicit schema projection on the same stored files is a
    // reference for the fields needed by these expressions.
    let requested = dataset
        .schema()
        .project(&["detections.item.label", "detections.item.score"])
        .unwrap();
    let manual = dataset
        .scan()
        .project_with_schema(&requested)
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let manual_read = dataset
        .table_state
        .storage
        .io_stats_incremental()
        .read_bytes;
    let manual_plan = lance_datafusion::projection::ProjectionPlan::from_expressions(
        Arc::new(requested),
        &[("n", count), ("has_match", any)],
    )
    .unwrap();
    let manual = manual_plan.project_batch(manual).await.unwrap();
    assert_eq!(manual["n"].to_data(), expected_counts.to_data());
    assert_eq!(manual["has_match"].to_data(), expected_any.to_data());
    assert!(
        manual_read * 4 < full_read,
        "explicit child read {manual_read}, full read {full_read}"
    );

    let filtered = dataset
        .scan()
        .filter(any)
        .unwrap()
        .project(&["id"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let filtered_read = dataset
        .table_state
        .storage
        .io_stats_incremental()
        .read_bytes;
    assert_eq!(
        filtered["id"].as_primitive::<Int32Type>().values(),
        matching_ids.as_slice()
    );
    assert!(
        filtered_read * 4 < full_read,
        "filtered read {filtered_read}, full read {full_read}"
    );
}

#[tokio::test]
async fn test_transform_elements_scan_and_update() {
    let elements = StructArray::from(vec![(
        Arc::new(ArrowField::new("label", DataType::Utf8, true)),
        Arc::new(StringArray::from(vec!["car", "person", "bike", "car"])) as ArrayRef,
    )]);
    let lists = ListArray::new(
        Arc::new(ArrowField::new("item", elements.data_type().clone(), true)),
        OffsetBuffer::from_lengths([2, 0, 0, 1, 1]),
        Arc::new(elements),
        Some(NullBuffer::from(vec![true, true, false, true, true])),
    );
    let batch = RecordBatch::try_from_iter(vec![("items", Arc::new(lists) as ArrayRef)]).unwrap();
    let dir = TempStrDir::default();
    let dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
        &dir,
        Some(WriteParams {
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.get_fragments().len(), 3);
    let transformed = dataset
        .scan()
        .project_with_transform(&[("labels", "transform_elements(items, 'upper(label)')")])
        .unwrap()
        .batch_size(1)
        .try_into_batch()
        .await
        .unwrap();
    let labels = transformed["labels"].as_list::<i32>();
    assert_eq!(labels.value_offsets(), &[0, 2, 2, 2, 3, 4]);
    assert!(labels.is_null(2));
    assert_eq!(
        labels.values().as_string::<i32>(),
        &StringArray::from(vec!["CAR", "PERSON", "BIKE", "CAR"])
    );
    let selected = dataset
        .scan()
        .filter("array_has(transform_elements(items, 'upper(label)'), 'CAR')")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(selected.num_rows(), 2);
    assert_eq!(
        selected["items"].as_ref(),
        arrow_select::take::take(&batch["items"], &Int32Array::from(vec![0, 4]), None)
            .unwrap()
            .as_ref()
    );
    let updated = crate::dataset::UpdateBuilder::new(Arc::new(dataset))
        .set(
            "items",
            "transform_elements(items, 'named_struct(''label'', upper(label))')",
        )
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap();
    assert_eq!(updated.rows_updated, 5);
    let stored = updated.new_dataset.scan().try_into_batch().await.unwrap();
    let lists = stored["items"].as_list::<i32>();
    assert_eq!(lists.value_offsets(), labels.value_offsets());
    assert!(lists.is_null(2));
    assert_eq!(
        lists
            .values()
            .as_struct()
            .column_by_name("label")
            .unwrap()
            .as_ref(),
        labels.values().as_ref()
    );
}

#[tokio::test]
async fn test_transform_elements_nested_collection_scan_and_update() {
    let nested = StructArray::new(
        Fields::from(vec![ArrowField::new("value", DataType::Int32, true)]),
        vec![Arc::new(Int32Array::from(vec![99, 7, 99]))],
        Some(NullBuffer::from(vec![false, true, false])),
    );
    let nested = ListArray::new(
        Arc::new(ArrowField::new("item", nested.data_type().clone(), true)),
        OffsetBuffer::from_lengths([1, 1, 1]),
        Arc::new(nested),
        None,
    );
    let elements = StructArray::from(vec![
        (
            Arc::new(ArrowField::new("nested", nested.data_type().clone(), true)),
            Arc::new(nested) as ArrayRef,
        ),
        (
            Arc::new(ArrowField::new("value", DataType::Int32, true)),
            Arc::new(Int32Array::from(vec![0, 0, 0])) as ArrayRef,
        ),
    ]);
    let lists = ListArray::new(
        Arc::new(ArrowField::new("item", elements.data_type().clone(), true)),
        OffsetBuffer::from_lengths([1, 0, 1, 1]),
        Arc::new(elements),
        None,
    );
    let batch = RecordBatch::try_from_iter(vec![("items", Arc::new(lists) as ArrayRef)]).unwrap();
    let dir = TempStrDir::default();
    let dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
        &dir,
        Some(WriteParams {
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.get_fragments().len(), 2);
    let projected = dataset
        .scan()
        .project_with_transform(&[(
            "values",
            "transform_elements(items, 'nested[1][''value'']')",
        )])
        .unwrap()
        .batch_size(1)
        .try_into_batch()
        .await
        .unwrap();
    let expected = Int32Array::from(vec![None, Some(7), None]);
    assert_eq!(
        projected["values"].as_list::<i32>().value_offsets(),
        &[0, 1, 1, 2, 3]
    );
    assert_eq!(
        projected["values"].as_list::<i32>().values().as_ref(),
        &expected
    );
    assert_eq!(
        dataset
            .count_rows(Some(
                "array_has(transform_elements(items, 'nested[1][''value'']'), 99)".to_string()
            ))
            .await
            .unwrap(),
        0
    );
    let updated = crate::dataset::UpdateBuilder::new(Arc::new(dataset))
        .set(
            "items",
            "transform_elements(items, 'named_struct(''nested'', nested, ''value'', nested[1][''value''])')",
        )
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap();
    assert_eq!(updated.rows_updated, 4);
    let stored = updated.new_dataset.scan().try_into_batch().await.unwrap();
    let values = stored["items"]
        .as_list::<i32>()
        .values()
        .as_struct()
        .column_by_name("value")
        .unwrap();
    assert_eq!(values.as_ref(), &expected);
}

fn structural_list_test_values(kind: &str) -> ArrayRef {
    match kind {
        "null" => Arc::new(NullArray::new(6)),
        "empty_struct" => Arc::new(StructArray::new_empty_fields(
            6,
            Some(NullBuffer::from(vec![true, false, true, true, false, true])),
        )),
        "bool" => Arc::new(BooleanArray::from(vec![
            Some(true),
            None,
            Some(false),
            Some(true),
            Some(false),
            None,
        ])),
        "int" => Arc::new(Int64Array::from(vec![
            Some(71),
            None,
            Some(-2),
            Some(i64::MAX),
            Some(0),
            Some(9),
        ])),
        "float" => Arc::new(Float64Array::from(vec![
            Some(f64::NAN),
            None,
            Some(-0.0),
            Some(3.5),
            Some(f64::INFINITY),
            Some(-2.0),
        ])),
        "decimal" => Arc::new(
            Decimal128Array::from(vec![
                Some(12345),
                None,
                Some(-11),
                Some(0),
                Some(90),
                Some(81),
            ])
            .with_precision_and_scale(20, 4)
            .unwrap(),
        ),
        "string" => Arc::new(LargeStringArray::from(vec![
            Some("payload"),
            None,
            Some(""),
            Some("αβγ"),
            Some("other"),
            Some("last"),
        ])),
        "binary" => Arc::new(LargeBinaryArray::from_iter(
            (0..6).map(|i| (i != 1).then(|| vec![i as u8; 1024])),
        )),
        "blob" => {
            let mut builder = BlobArrayBuilder::new(6);
            builder.push_bytes(vec![71; 16 * 1024]).unwrap();
            builder.push_null().unwrap();
            builder.push_empty().unwrap();
            builder.push_bytes(vec![72; 16 * 1024]).unwrap();
            builder.push_bytes(vec![73; 16 * 1024]).unwrap();
            builder.push_null().unwrap();
            builder.finish().unwrap()
        }
        "fixed_binary" => Arc::new(
            FixedSizeBinaryArray::try_from_sparse_iter_with_size(
                (0..6).map(|i| (i != 1).then(|| vec![i as u8; 32])),
                32,
            )
            .unwrap(),
        ),
        "fixed_list" => Arc::new(FixedSizeListArray::new(
            Arc::new(ArrowField::new("item", DataType::Int32, false)),
            128,
            Arc::new(Int32Array::from_iter_values(0..6 * 128)),
            Some(NullBuffer::from(vec![true, false, true, true, true, true])),
        )),
        "fixed_nested" => {
            let values = structural_list_test_values("nested");
            let values = arrow_select::concat::concat(&[values.as_ref(), values.as_ref()]).unwrap();
            Arc::new(FixedSizeListArray::new(
                Arc::new(ArrowField::new("item", values.data_type().clone(), true)),
                2,
                values,
                Some(NullBuffer::from(vec![true, false, true, true, true, true])),
            ))
        }
        "list" | "large_list" => {
            let values = structural_list_test_values("int");
            let field = Arc::new(ArrowField::new("item", values.data_type().clone(), true));
            let nulls = Some(NullBuffer::from(vec![true, true, false, true, false, true]));
            if kind == "list" {
                Arc::new(ListArray::new(
                    field,
                    OffsetBuffer::new(vec![0_i32, 2, 2, 4, 5, 5, 6].into()),
                    values,
                    nulls,
                ))
            } else {
                Arc::new(LargeListArray::new(
                    field,
                    OffsetBuffer::new(vec![0_i64, 2, 2, 4, 5, 5, 6].into()),
                    values,
                    nulls,
                ))
            }
        }
        "struct" | "nested" => {
            let child =
                structural_list_test_values(if kind == "nested" { "list" } else { "binary" });
            Arc::new(StructArray::new(
                vec![
                    ArrowField::new("id", DataType::Int32, false),
                    ArrowField::new("value", child.data_type().clone(), true),
                ]
                .into(),
                vec![Arc::new(Int32Array::from_iter_values(0..6)), child],
                Some(NullBuffer::from(vec![true, false, true, true, true, true])),
            ))
        }
        // A struct whose only child is stored full-zip, so list structure reads use that page.
        "binary_struct" | "vector_struct" => {
            let child: ArrayRef = if kind == "binary_struct" {
                structural_list_test_values("binary")
            } else {
                Arc::new(FixedSizeListArray::new(
                    Arc::new(ArrowField::new("item", DataType::Float32, true)),
                    128,
                    Arc::new(Float32Array::from_iter_values(
                        (0..6 * 128).map(|v| v as f32),
                    )),
                    None,
                ))
            };
            Arc::new(StructArray::new(
                vec![ArrowField::new("value", child.data_type().clone(), true)].into(),
                vec![child],
                None,
            ))
        }
        "map" => {
            let mut builder =
                MapBuilder::new(None, StringBuilder::new(), LargeBinaryBuilder::new());
            for i in 0..6 {
                if i > 1 {
                    builder.keys().append_value(format!("key-{i}"));
                    builder.values().append_value(vec![i as u8; 512]);
                }
                builder.append(i != 0).unwrap();
            }
            Arc::new(builder.finish())
        }
        "dictionary" => Arc::new(
            DictionaryArray::<arrow_array::types::Int16Type>::try_new(
                arrow_array::Int16Array::from(vec![
                    Some(0),
                    None,
                    Some(1),
                    Some(0),
                    Some(2),
                    Some(1),
                ]),
                Arc::new(StringArray::from(vec!["red", "green", "blue"])),
            )
            .unwrap(),
        ),
        _ => panic!("Unknown fixture {kind}"),
    }
}

#[rstest]
#[case::null("null")]
#[case::empty_struct("empty_struct")]
#[case::boolean("bool")]
#[case::integer("int")]
#[case::float("float")]
#[case::decimal("decimal")]
#[case::string("string")]
#[case::binary("binary")]
#[case::fixed_binary("fixed_binary")]
#[case::fixed_list("fixed_list")]
#[case::fixed_nested("fixed_nested")]
#[case::list("list")]
#[case::large_list("large_list")]
#[case::structure("struct")]
#[case::nested("nested")]
#[case::map("map")]
#[case::dictionary("dictionary")]
#[case::blob("blob")]
#[tokio::test]
async fn test_list_structure_element_types(
    #[case] kind: &str,
    #[values(false, true)] large_list: bool,
    #[values(LanceFileVersion::V2_2, LanceFileVersion::V2_3)] version: LanceFileVersion,
) {
    let values = structural_list_test_values(kind);
    let field = if kind == "blob" {
        Arc::new(blob_field("item", true))
    } else {
        Arc::new(ArrowField::new("item", values.data_type().clone(), true))
    };
    let nulls = Some(NullBuffer::from(vec![false, true, true, true, true, true]));
    let lists: ArrayRef = if large_list {
        Arc::new(LargeListArray::new(
            field,
            OffsetBuffer::new(vec![0_i64, 0, 0, 1, 3, 4, 6].into()),
            values,
            nulls,
        ))
    } else {
        Arc::new(ListArray::new(
            field,
            OffsetBuffer::new(vec![0_i32, 0, 0, 1, 3, 4, 6].into()),
            values,
            nulls,
        ))
    };
    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "items",
        lists.data_type().clone(),
        true,
    )]));
    let batch = RecordBatch::try_new(schema.clone(), vec![lists]).unwrap();
    let expressions = [
        ("length", "array_length(items)"),
        ("present", "array_length(items) > 0"),
        ("missing", "items IS NULL"),
    ];
    // Evaluate the original arrays with DataFusion, independently of the file reader.
    let projection = lance_datafusion::projection::ProjectionPlan::from_expressions(
        Arc::new(Schema::try_from(schema.as_ref()).unwrap()),
        &expressions,
    )
    .unwrap();
    let expected = projection.project_batch(batch.clone()).await.unwrap();
    let dir = TempStrDir::default();
    let dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch.clone())], schema),
        &dir,
        Some(WriteParams {
            max_rows_per_file: 3,
            data_storage_version: Some(version),
            ..Default::default()
        }),
    )
    .await;
    // V2.2 never supported writing empty structs under lists. Preserve that
    // existing format boundary; V2.3 exercises their structural read below.
    if kind == "empty_struct" && version == LanceFileVersion::V2_2 {
        let error = dataset.unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(
            error
                .to_string()
                .contains("Empty structs with rep/def information")
        );
        return;
    }
    let dataset = dataset.unwrap();
    let stored_baseline = dataset.scan().try_into_batch().await.unwrap();
    let actual = dataset
        .scan()
        .project_with_transform(&expressions)
        .unwrap()
        .batch_size(1)
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(
        actual.schema().fields(),
        expected.schema().fields(),
        "{kind}, {version:?}"
    );
    assert_eq!(actual.columns(), expected.columns(), "{kind}, {version:?}");
    let inner_expression = [("inner_length", "array_length(items, 2)")];
    let inner_projection = lance_datafusion::projection::ProjectionPlan::from_expressions(
        Arc::new(Schema::try_from(stored_baseline.schema().as_ref()).unwrap()),
        &inner_expression,
    )
    .unwrap();
    let expected_inner = inner_projection
        .project_batch(stored_baseline.slice(2, 4))
        .await
        .unwrap();
    let actual_inner = dataset
        .scan()
        .filter("array_length(items) > 0")
        .unwrap()
        .project_with_transform(&inner_expression)
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(actual_inner, expected_inner, "Nested dimension, {kind}");
    assert_eq!(
        dataset
            .count_rows(Some(
                "items IS NOT NULL AND array_length(items) > 0".to_string()
            ))
            .await
            .unwrap(),
        4
    );
    let actual = dataset.scan().try_into_batch().await.unwrap();
    assert_eq!(
        actual, stored_baseline,
        "Normal reads must not observe placeholders"
    );
}

#[tokio::test]
async fn test_list_transforms_skip_values() {
    // list<int32>: [NULL, [], [1], [2, 1, 2], [3, 3]]. The transforms preserve
    // null-ness (and array_sort the length), so the structural read can skip the
    // values without changing the result.
    let values: ArrayRef = Arc::new(Int32Array::from(vec![1, 2, 1, 2, 3, 3]));
    let lists: ArrayRef = Arc::new(ListArray::new(
        Arc::new(ArrowField::new("item", DataType::Int32, true)),
        OffsetBuffer::new(vec![0_i32, 0, 0, 1, 4, 6].into()),
        values,
        Some(NullBuffer::from(vec![false, true, true, true, true])),
    ));
    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "items",
        lists.data_type().clone(),
        true,
    )]));
    let batch = RecordBatch::try_new(schema.clone(), vec![lists]).unwrap();
    let expressions = [
        ("sorted_null", "array_sort(items) IS NULL"),
        ("distinct_null", "array_distinct(items) IS NULL"),
        ("sorted_length", "array_length(array_sort(items))"),
        ("outer_length", "array_length(array_sort(items), 1)"),
        (
            "descending_length",
            "array_length(array_sort(items, 'DESC', 'NULLS LAST'))",
        ),
        (
            "null_option",
            "array_sort(items, CAST(NULL AS VARCHAR)) IS NULL",
        ),
    ];
    let projection = lance_datafusion::projection::ProjectionPlan::from_expressions(
        Arc::new(Schema::try_from(schema.as_ref()).unwrap()),
        &expressions,
    )
    .unwrap();
    let expected = projection.project_batch(batch.clone()).await.unwrap();
    let dir = TempStrDir::default();
    let dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch.clone())], schema),
        &dir,
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_3),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let actual = dataset
        .scan()
        .project_with_transform(&expressions)
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(actual, expected);
}

#[rstest]
#[case::inner_dimension(true, "array_length(array_sort(items), 2)")]
#[case::dynamic_dimension(true, "array_length(array_sort(items), dimension)")]
#[case::sort_null(
    false,
    "array_sort(items, CASE WHEN array_contains(items, 1) THEN CAST(NULL AS VARCHAR) ELSE 'ASC' END) IS NULL"
)]
#[case::sort_not_null(
    false,
    "array_sort(items, CASE WHEN array_contains(items, 1) THEN CAST(NULL AS VARCHAR) ELSE 'ASC' END) IS NOT NULL"
)]
#[case::sort_length(
    false,
    "array_length(array_sort(items, CASE WHEN array_contains(items, 1) THEN CAST(NULL AS VARCHAR) ELSE 'ASC' END))"
)]
#[case::sort_nonempty(
    false,
    "array_length(array_sort(items, CASE WHEN array_contains(items, 1) THEN CAST(NULL AS VARCHAR) ELSE 'ASC' END)) > 0"
)]
#[case::nested_sort(
    false,
    "array_sort(array_sort(items, CASE WHEN array_contains(items, 1) THEN CAST(NULL AS VARCHAR) ELSE 'ASC' END)) IS NULL"
)]
#[case::null_order(
    false,
    "array_length(array_sort(items, 'ASC', CASE WHEN array_contains(items, 1) THEN CAST(NULL AS VARCHAR) ELSE 'NULLS FIRST' END))"
)]
#[tokio::test]
async fn test_list_transforms_value_dependencies(#[case] nested: bool, #[case] expression: &str) {
    let lists: ArrayRef = if nested {
        // Sorting [[2], [1, 2]] puts the longer sublist first only with real values.
        let inner: ArrayRef = Arc::new(ListArray::new(
            Arc::new(ArrowField::new("item", DataType::Int32, true)),
            OffsetBuffer::new(vec![0_i32, 1, 3].into()),
            Arc::new(Int32Array::from(vec![2, 1, 2])),
            None,
        ));
        Arc::new(ListArray::new(
            Arc::new(ArrowField::new("item", inner.data_type().clone(), true)),
            OffsetBuffer::new(vec![0_i32, 2].into()),
            inner,
            None,
        ))
    } else {
        Arc::new(ListArray::from_iter_primitive::<Int32Type, _, _>([Some(
            vec![Some(1), Some(2)],
        )]))
    };
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("items", lists.data_type().clone(), true),
        ArrowField::new("dimension", DataType::Int64, false),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![lists, Arc::new(Int64Array::from(vec![2]))],
    )
    .unwrap();
    let expressions = [("result", expression)];
    let projection = lance_datafusion::projection::ProjectionPlan::from_expressions(
        Arc::new(Schema::try_from(schema.as_ref()).unwrap()),
        &expressions,
    )
    .unwrap();
    let expected = projection.project_batch(batch.clone()).await.unwrap();
    let expected = concat_batches(&expected.schema(), [&expected, &expected]).unwrap();
    let dir = TempStrDir::default();
    let dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch.clone()), Ok(batch)], schema),
        &dir,
        Some(WriteParams {
            max_rows_per_file: 1,
            data_storage_version: Some(LanceFileVersion::V2_3),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.get_fragments().len(), 2);
    let ordinary = dataset
        .scan()
        .project_with_transform(&[("result", expression), ("raw", "items")])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(
        ordinary["result"].as_ref(),
        expected["result"].as_ref(),
        "{expression}"
    );
    let actual = dataset
        .scan()
        .project_with_transform(&expressions)
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(actual, expected, "{expression}");
}

#[rstest]
#[case::list_binary_22(false, false, false, LanceFileVersion::V2_2, "fullzip")]
#[case::list_binary_23(false, false, false, LanceFileVersion::V2_3, "fullzip")]
#[case::large_list_large_binary_22(true, true, true, LanceFileVersion::V2_2, "fullzip")]
#[case::large_list_large_binary_23(true, true, true, LanceFileVersion::V2_3, "fullzip")]
#[case::list_large_binary_22(false, true, true, LanceFileVersion::V2_2, "fullzip")]
#[case::list_large_binary_23(false, true, true, LanceFileVersion::V2_3, "fullzip")]
#[case::large_list_binary_22(true, false, false, LanceFileVersion::V2_2, "fullzip")]
#[case::large_list_binary_23(true, false, false, LanceFileVersion::V2_3, "fullzip")]
#[case::miniblock_22(false, true, true, LanceFileVersion::V2_2, "miniblock")]
#[case::miniblock_23(true, false, true, LanceFileVersion::V2_3, "miniblock")]
#[case::sparse_23(true, true, true, LanceFileVersion::V2_3, "sparse")]
#[tokio::test]
async fn test_list_structure_omits_image_payload(
    #[case] large_list: bool,
    #[case] large_binary: bool,
    #[case] sliced: bool,
    #[case] version: LanceFileVersion,
    #[case] layout: &str,
    #[values(false, true)] nested_column: bool,
) {
    let payloads = (1..=4)
        .map(|seed| {
            let mut state = seed * 0x9E37_79B9_u64;
            (0..4096)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    state as u8
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    // A sliced input has a real child before the first visible row. The writer
    // must normalize it without changing NULL / empty / NULL-element semantics.
    let mut values: Vec<Option<&[u8]>> = if sliced {
        vec![Some(b"prefix")]
    } else {
        vec![]
    };
    let base = values.len() as i64;
    values.extend([
        None,
        Some(b"".as_slice()),
        Some(&payloads[0]),
        None,
        Some(&payloads[1]),
        Some(&payloads[2]),
        Some(&payloads[3]),
    ]);
    let values: ArrayRef = if large_binary {
        Arc::new(LargeBinaryArray::from(values))
    } else {
        Arc::new(BinaryArray::from(values))
    };
    let item = Arc::new(ArrowField::new("item", values.data_type().clone(), true));
    let mut offsets = vec![
        base,
        base,
        base,
        base + 1,
        base + 2,
        base + 3,
        base + 5,
        base + 7,
    ];
    let mut validity = vec![false, true, true, true, true, true, true];
    if sliced {
        offsets.insert(0, 0);
        validity.insert(0, true);
    }
    let images: ArrayRef = if large_list {
        Arc::new(LargeListArray::new(
            item,
            OffsetBuffer::new(offsets.into()),
            values,
            Some(NullBuffer::from(validity)),
        ))
    } else {
        Arc::new(ListArray::new(
            item,
            OffsetBuffer::new(
                offsets
                    .into_iter()
                    .map(|n| n as i32)
                    .collect::<Vec<_>>()
                    .into(),
            ),
            values,
            Some(NullBuffer::from(validity)),
        ))
    };
    let images = if sliced { images.slice(1, 7) } else { images };
    let expected_images = images.clone();
    let column = if nested_column {
        "meta.images"
    } else {
        "images"
    };
    let (field, images): (ArrowField, ArrayRef) = if nested_column {
        let fields: Fields =
            vec![ArrowField::new("images", images.data_type().clone(), true)].into();
        (
            ArrowField::new("meta", DataType::Struct(fields.clone()), false),
            Arc::new(StructArray::new(fields, vec![images], None)),
        )
    } else {
        (
            ArrowField::new("images", images.data_type().clone(), true),
            images,
        )
    };
    let field = field.with_metadata(std::collections::HashMap::from([(
        STRUCTURAL_ENCODING_META_KEY.to_string(),
        layout.to_string(),
    )]));
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        field,
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(Int32Array::from_iter_values(0..7)), images],
    )
    .unwrap();
    let dir = TempStrDir::default();
    let dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch.clone())], schema),
        &dir,
        Some(WriteParams {
            max_rows_per_file: 3,
            data_storage_version: Some(version),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.get_fragments().len(), 3);

    // Locate the input's actual, incompressible payloads in the written files.
    // This oracle does not use the new reader's offset/header parsing.
    let mut files = std::collections::HashMap::new();
    let mut found = 0;
    let mut actual_layouts = BTreeSet::new();
    let scheduler = ScanScheduler::new(
        dataset.table_state.storage.clone(),
        SchedulerConfig::max_bandwidth(&dataset.table_state.storage),
    );
    for fragment in dataset.get_fragments() {
        for file in &fragment.metadata().files {
            let path = dataset
                .data_file_dir(file)
                .unwrap()
                .join(file.path.as_str());
            let bytes = dataset
                .table_state
                .storage
                .read_one_all(&path)
                .await
                .unwrap();
            let file_size = bytes.len();
            assert_eq!(
                file.file_size_bytes.get().map(|size| size.get()),
                Some(file_size as u64),
                "manifest file size for {path}"
            );
            let reader = FileReader::try_open(
                scheduler
                    .open_file(&path, &file.file_size_bytes)
                    .await
                    .unwrap(),
                None,
                Arc::<DecoderPlugins>::default(),
                &LanceCache::no_cache(),
                FileReaderOptions::default(),
            )
            .await
            .unwrap();
            for page in reader.metadata().column_infos[1].page_infos.iter() {
                let page_layout = match &page.encoding {
                    PageEncoding::Structural(layout) => layout.as_ref().clone(),
                    PageEncoding::Planar(layout) if layout.sparse().is_some() => {
                        actual_layouts.insert("sparse");
                        continue;
                    }
                    PageEncoding::Planar(layout) => layout.dense_execution_layout().unwrap(),
                    PageEncoding::Legacy(_) => panic!("expected current-format fixture"),
                };
                actual_layouts.insert(match page_layout.layout.unwrap() {
                    PageLayout::FullZipLayout(_) => "fullzip",
                    PageLayout::MiniBlockLayout(_) => "miniblock",
                    PageLayout::ConstantLayout(_) => "constant",
                    PageLayout::BlobLayout(_) => "blob",
                });
            }
            let spans = payloads
                .iter()
                .filter_map(|payload| {
                    bytes
                        .windows(payload.len())
                        .position(|window| window == payload)
                        .map(|start| {
                            found += 1;
                            start as u64..(start + payload.len()) as u64
                        })
                })
                .collect::<Vec<_>>();
            files.insert(path, (file_size, spans));
        }
    }
    assert!(
        actual_layouts.contains(layout),
        "requested {layout}, actual layouts: {actual_layouts:?}"
    );
    assert_eq!(
        found,
        payloads.len(),
        "fixture must store each image inline and uncompressed"
    );

    let small_file_block_size = files.values().map(|(size, _)| *size).max().unwrap();
    let large_file_block_size = files.values().map(|(size, _)| *size).min().unwrap() - 1;
    for (expression, block_size, clear_file_size) in [
        (
            format!("array_length({column})"),
            small_file_block_size,
            false,
        ),
        (
            format!("list_length({column})"),
            large_file_block_size,
            false,
        ),
        (
            format!("array_length({column}, 1)"),
            small_file_block_size,
            true,
        ),
    ] {
        let tracker = Arc::new(IOTracker::default());
        let mut dataset = DatasetBuilder::from_uri(dir.as_str())
            .with_store_params(StorageParams {
                block_size: Some(block_size),
                backend_wrappers: vec![tracker.clone()],
                ..Default::default()
            })
            .load()
            .await
            .unwrap();
        let missing_size_path = if clear_file_size {
            let file = &dataset.manifest.fragments[1].files[0];
            let path = dataset
                .data_file_dir(file)
                .unwrap()
                .join(file.path.as_str());
            let manifest = Arc::make_mut(&mut dataset.manifest);
            Arc::make_mut(&mut manifest.fragments)[1].files[0].file_size_bytes =
                CachedFileSize::unknown();
            Some(path)
        } else {
            None
        };
        tracker.incremental_stats();
        let lengths = dataset
            .scan()
            .project_with_transform(&[("length", expression.as_str())])
            .unwrap()
            .batch_size(2)
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(
            lengths
                .column(0)
                .as_primitive::<UInt64Type>()
                .iter()
                .collect::<Vec<_>>(),
            vec![None, Some(0), Some(1), Some(1), Some(1), Some(2), Some(2)]
        );
        let stats = tracker.incremental_stats();
        for (path, (file_size, payloads)) in &files {
            let mut requests = stats
                .requests
                .iter()
                .filter(|request| &request.path == path);
            let expected_heads = usize::from(missing_size_path.as_ref() == Some(path));
            assert_eq!(
                requests
                    .clone()
                    .filter(|request| request.method == "head")
                    .count(),
                expected_heads,
                "{expression}: HEAD count for {path}"
            );
            if expected_heads == 1 {
                assert_eq!(requests.next().unwrap().method, "head", "{path}");
            }
            let mut ranges = requests.map(|request| {
                assert_eq!(request.method, "get_opts", "{request:?}");
                request.range.as_ref().unwrap()
            });
            let file_size = *file_size as u64;
            let footer = file_size - FOOTER_LEN as u64..file_size;
            let first_range = ranges
                .next()
                .unwrap_or_else(|| panic!("missing footer read for {path}"));
            assert_eq!(first_range, &footer, "{expression}: first GET for {path}");
            for range in std::iter::once(first_range).chain(ranges) {
                assert_ne!(range, &(0..file_size), "{expression} read all of {path}");
                assert!(
                    !payloads
                        .iter()
                        .any(|payload| range.start < payload.end && payload.start < range.end),
                    "{expression} read image payload in {path}: {range:?}"
                );
            }
        }
        // Reusing this session must not expose placeholders or poison a normal read.
        let full = dataset
            .scan()
            .project_with_transform(&[("images", column)])
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(full.column(0).to_data(), expected_images.to_data());
    }

    let mut dataset = Dataset::open(&dir).await.unwrap();
    dataset.delete("id = 4").await.unwrap();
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
    dataset.table_state.storage.io_stats_incremental();
    let count = dataset
        .count_rows(Some(format!(
            "id >= 2 AND {column} IS NOT NULL AND array_length({column}) > 0"
        )))
        .await
        .unwrap();
    assert_eq!(count, 4);
    for request in &dataset.table_state.storage.io_stats_incremental().requests {
        if let (Some((_, payloads)), Some(range)) = (files.get(&request.path), &request.range) {
            assert!(
                !payloads
                    .iter()
                    .any(|p| range.start < p.end && p.start < range.end),
                "count read payload: {request:?}"
            );
        }
    }
    let mut mixed = dataset.scan();
    mixed
        .project_with_transform(&[
            ("images", column),
            ("length", format!("array_length({column})").as_str()),
        ])
        .unwrap();
    let mixed = mixed.try_into_batch().await.unwrap();
    assert_eq!(mixed.num_rows(), 6);
    assert_eq!(
        mixed.column(0).to_data(),
        arrow_select::take::take(
            expected_images.as_ref(),
            &arrow_array::UInt32Array::from(vec![0, 1, 2, 3, 5, 6]),
            None
        )
        .unwrap()
        .to_data()
    );
}

#[tokio::test]
async fn test_array_slice_projection_and_filter() {
    let values = ListArray::from_iter_primitive::<Int64Type, _, _>(vec![
        Some(vec![Some(10), Some(20), Some(30), Some(40)]),
        Some(vec![]),
        None,
        Some(vec![Some(50)]),
        Some(vec![Some(60), Some(70), Some(80)]),
        Some(vec![None, Some(90), Some(100)]),
    ]);
    let batch = RecordBatch::try_from_iter(vec![
        (
            "id",
            Arc::new(Int32Array::from(vec![0, 1, 2, 3, 4, 5])) as ArrayRef,
        ),
        ("items", Arc::new(values) as ArrayRef),
    ])
    .unwrap();
    let dir = TempStrDir::default();
    let dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
        &dir,
        Some(WriteParams {
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.get_fragments().len(), 3);
    let result = dataset
        .scan()
        .project_with_transform(&[("id", "id"), ("slice", "items[2:4]")])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let expected = ListArray::from_iter_primitive::<Int64Type, _, _>(vec![
        Some(vec![Some(20), Some(30), Some(40)]),
        Some(vec![]),
        None,
        Some(vec![]),
        Some(vec![Some(70), Some(80)]),
        Some(vec![Some(90), Some(100)]),
    ]);
    assert_eq!(result["id"].as_ref(), batch["id"].as_ref());
    assert_eq!(result["slice"].as_ref(), &expected);

    let result = dataset
        .scan()
        .filter("array_length(items[2:4]) >= 2")
        .unwrap()
        .project_with_transform(&[("id", "id"), ("last", "items[-1:-1][1]")])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(result["id"].as_ref(), &Int32Array::from(vec![0, 4, 5]));
    assert_eq!(
        result["last"].as_ref(),
        &Int64Array::from(vec![40, 80, 100])
    );
}

#[rstest]
#[case::primitive("int")]
#[case::nested_structure("nested")]
// The second file has no nulls, so its full-zip pages have no control words.
#[case::full_zip_variable("binary_struct")]
#[case::full_zip_fixed("vector_struct")]
#[tokio::test]
async fn test_list_structure_fixed_outer(
    #[case] kind: &str,
    #[values(LanceFileVersion::V2_2, LanceFileVersion::V2_3)] version: LanceFileVersion,
) {
    let values = structural_list_test_values(kind);
    let lists = Arc::new(FixedSizeListArray::new(
        Arc::new(ArrowField::new("item", values.data_type().clone(), true)),
        2,
        values,
        Some(arrow_buffer::NullBuffer::from(vec![true, false, true])),
    ));
    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "items",
        lists.data_type().clone(),
        true,
    )]));
    let batch = RecordBatch::try_new(schema.clone(), vec![lists]).unwrap();
    let dir = TempStrDir::default();
    let dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        &dir,
        Some(WriteParams {
            max_rows_per_file: 2,
            data_storage_version: Some(version),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let lengths = dataset
        .scan()
        .project_with_transform(&[("length", "array_length(items)")])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(
        lengths
            .column(0)
            .as_primitive::<UInt64Type>()
            .iter()
            .collect::<Vec<_>>(),
        vec![Some(2), None, Some(2)]
    );
    assert_eq!(
        dataset
            .count_rows(Some("array_length(items) > 0".to_string()))
            .await
            .unwrap(),
        2
    );
}

#[tokio::test]
async fn test_batch_size() {
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("i", DataType::Int32, true),
        ArrowField::new("s", DataType::Utf8, true),
    ]));

    let batches: Vec<RecordBatch> = (0..5)
        .map(|i| {
            RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int32Array::from_iter_values(i * 20..(i + 1) * 20)),
                    Arc::new(StringArray::from_iter_values(
                        (i * 20..(i + 1) * 20).map(|v| format!("s-{}", v)),
                    )),
                ],
            )
            .unwrap()
        })
        .collect();

    for use_filter in [false, true] {
        let test_dir = TempStrDir::default();
        let test_uri = &test_dir;
        let write_params = WriteParams {
            max_rows_per_file: 40,
            max_rows_per_group: 10,
            ..Default::default()
        };
        let batches = RecordBatchIterator::new(batches.clone().into_iter().map(Ok), schema.clone());
        Dataset::write(batches, test_uri, Some(write_params))
            .await
            .unwrap();

        let dataset = Dataset::open(test_uri).await.unwrap();
        let mut builder = dataset.scan();
        builder.batch_size(8);
        if use_filter {
            builder.filter("i IS NOT NULL").unwrap();
        }
        let mut stream = builder.try_into_stream().await.unwrap();
        let mut rows_read = 0;
        while let Some(next) = stream.next().await {
            let next = next.unwrap();
            let expected = 8.min(100 - rows_read);
            assert_eq!(next.num_rows(), expected);
            rows_read += next.num_rows();
        }
    }
}

#[rstest]
#[case::binary(false)]
#[case::utf8(true)]
#[tokio::test]
async fn filtered_variable_projection_preserves_automatic_row_batches(#[case] utf8: bool) {
    let text = "x".repeat(17 * 1024 * 1024);
    let values = ["first", text.as_str(), "last", ""];
    let payload: ArrayRef = if utf8 {
        Arc::new(StringArray::from_iter_values(values))
    } else {
        Arc::new(BinaryArray::from_iter_values(values.map(str::as_bytes)))
    };
    let batch = RecordBatch::try_from_iter([
        (
            "id",
            Arc::new(Int32Array::from(vec![0, 1, 2, 3])) as ArrayRef,
        ),
        (
            "wide",
            Arc::new(FixedSizeBinaryArray::try_from_iter((0u8..4).map(|i| vec![i; 4096])).unwrap())
                as ArrayRef,
        ),
        ("payload", payload),
    ])
    .unwrap();
    let dir = TempStrDir::default();
    let schema = batch.schema();
    let mut ds = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        &dir,
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_1),
            max_rows_per_file: 2,
            max_rows_per_group: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    ds.delete("id = 3").await.unwrap();
    let mut scanner = ds.scan();
    scanner.filter("id % 2 = 1").unwrap();
    scanner.materialization_style(
        MaterializationStyle::all_early_except(&["payload"], ds.schema()).unwrap(),
    );
    for limit in [None, Some(1024 * 1024)] {
        if let Some(limit) = limit {
            scanner.batch_size_bytes(limit);
        }
        let plan = scanner.create_plan().await.unwrap();
        assert_eq!(
            find_filtered_read(plan.as_ref())
                .unwrap()
                .options()
                .file_reader_options
                .as_ref()
                .and_then(|opts| opts.batch_size_bytes),
            limit
        );
        let result = scanner.try_into_batch().await.unwrap();
        assert_eq!(result.num_rows(), 1);
        assert_eq!(result["id"].as_primitive::<Int32Type>().value(0), 1);
        if utf8 {
            assert_eq!(result["payload"].as_string::<i32>().value(0), text);
        } else {
            assert_eq!(
                result["payload"].as_binary::<i32>().value(0),
                text.as_bytes()
            );
        }
    }
}

#[tokio::test]
async fn automatic_byte_batches_follow_the_projected_width() {
    let dataset = gen_batch()
        .col("id", array::step::<Int32Type>())
        .col(
            "wide",
            array::rand_vec::<Float32Type>(Dimension::from(1024)),
        )
        .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(4))
        .await
        .unwrap();
    let mut scanner = dataset.scan();
    scanner.filter("id >= 0").unwrap();
    for (column, expected) in [("wide", Some(16 * 1024 * 1024)), ("id", None)] {
        scanner.project(&[column]).unwrap();
        let plan = scanner.create_plan().await.unwrap();
        assert_eq!(
            find_filtered_read(plan.as_ref())
                .unwrap()
                .options()
                .file_reader_options
                .as_ref()
                .and_then(|options| options.batch_size_bytes),
            expected,
        );
        assert_eq!(scanner.try_into_batch().await.unwrap().num_rows(), 8);
    }
    scanner
        .project(&["wide"])
        .unwrap()
        .batch_size(3)
        .strict_batch_size(true);
    let rows = scanner
        .try_into_stream()
        .await
        .unwrap()
        .map_ok(|batch| batch.num_rows())
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    assert_eq!(rows, [3, 3, 2]);
}

/// Columns read after the filter are combined across fragments. When the fragments'
/// dictionaries hold more values together than the key type addresses, the rows have
/// to come back in several batches instead of failing the query.
#[rstest]
#[case::v2_0(LanceFileVersion::V2_0)]
#[case::v2_1(LanceFileVersion::V2_1)]
#[case::v2_2(LanceFileVersion::V2_2)]
#[tokio::test]
async fn late_read_splits_batches_whose_dictionaries_exceed_the_key_type(
    #[case] version: LanceFileVersion,
    #[values(false, true)] nested: bool,
) {
    const NUM_FRAGMENTS: i32 = 3;
    const ROWS_PER_FRAGMENT: i32 = 100;
    // An int8 key addresses 128 values: each fragment fits, two do not.
    let tag = |id: i32| format!("tag-{id}");
    let batches = (0..NUM_FRAGMENTS)
        .map(|fragment| {
            let ids = fragment * ROWS_PER_FRAGMENT..(fragment + 1) * ROWS_PER_FRAGMENT;
            let tags = ids.clone().map(tag).collect::<Vec<_>>();
            let tags: ArrayRef = Arc::new(
                tags.iter()
                    .map(|tag| Some(tag.as_str()))
                    .collect::<DictionaryArray<arrow_array::types::Int8Type>>(),
            );
            let tags = if nested {
                Arc::new(StructArray::from(vec![(
                    Arc::new(ArrowField::new("tag", tags.data_type().clone(), true)),
                    tags,
                )])) as ArrayRef
            } else {
                tags
            };
            RecordBatch::try_from_iter([
                (
                    "id",
                    Arc::new(Int32Array::from_iter_values(ids)) as ArrayRef,
                ),
                ("value", tags),
            ])
            .unwrap()
        })
        .collect::<Vec<_>>();
    let schema = batches[0].schema();
    let dataset = Dataset::write(
        RecordBatchIterator::new(batches.into_iter().map(Ok), schema),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: ROWS_PER_FRAGMENT as usize,
            max_rows_per_group: ROWS_PER_FRAGMENT as usize,
            data_storage_version: Some(version),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.get_fragments().len(), NUM_FRAGMENTS as usize);

    let mut scan = dataset.scan();
    scan.filter("id >= 10 AND id != 150").unwrap();
    scan.materialization_style(MaterializationStyle::AllLate);
    let batches = scan
        .try_into_stream()
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();

    let mut actual = Vec::new();
    for batch in &batches {
        let value = if nested {
            batch["value"].as_struct().column(0).clone()
        } else {
            batch["value"].clone()
        };
        let tags = arrow_cast::cast(&value, &DataType::Utf8).unwrap();
        let ids = batch["id"].as_primitive::<Int32Type>();
        for (id, tag) in ids.values().iter().zip(tags.as_string::<i32>()) {
            actual.push((*id, tag.unwrap().to_string()));
        }
    }
    let expected = (10..NUM_FRAGMENTS * ROWS_PER_FRAGMENT)
        .filter(|id| *id != 150)
        .map(|id| (id, tag(id)))
        .collect::<Vec<_>>();
    assert_eq!(actual, expected);
}

/// The tag of row `id` in [`rows_with_spare_dictionary_entries`]: with `nulls`, every
/// tenth one is null.
fn spare_dictionary_tag(id: i32, nulls: bool) -> Option<String> {
    (!nulls || id % 10 != 9).then(|| format!("tag-{}", id % 100))
}

/// One batch whose `value` column holds, at the depth `shape` names, a dictionary with
/// two entries more than its keys address.  No key points at them.  pyarrow builds such
/// a dictionary when it narrows the keys of a slice, because it keeps every entry.  Row
/// `id` holds [`spare_dictionary_tag`], and `count` starts as `id`.
fn rows_with_spare_dictionary_entries(
    shape: &str,
    key_type: &DataType,
    nulls: bool,
    rows: i32,
) -> RecordBatch {
    let addressable = match key_type {
        DataType::Int8 => 1 << 7,
        DataType::UInt8 => 1 << 8,
        DataType::Int16 => 1 << 15,
        DataType::UInt16 => 1 << 16,
        other => panic!("unexpected key type {other}"),
    };
    let entries =
        StringArray::from_iter_values((0..addressable + 2).map(|entry| format!("tag-{entry}")));
    let keys = (0..rows)
        .map(|id| (!nulls || id % 10 != 9).then_some(id % 100))
        .collect::<Int32Array>();
    let keys = arrow_cast::cast(&keys, key_type).unwrap();
    let tags = arrow_array::make_array(
        keys.to_data()
            .into_builder()
            .data_type(DataType::Dictionary(
                Box::new(key_type.clone()),
                Box::new(DataType::Utf8),
            ))
            .add_child_data(entries.to_data())
            .build()
            .unwrap(),
    );
    let item =
        |items: &ArrayRef| Arc::new(ArrowField::new("item", items.data_type().clone(), true));
    let in_struct = |tags: ArrayRef| -> ArrayRef {
        Arc::new(StructArray::from(vec![(
            Arc::new(ArrowField::new("tag", tags.data_type().clone(), true)),
            tags,
        )]))
    };
    let one_each = std::iter::repeat_n(1, rows as usize);
    let value: ArrayRef = match shape {
        "column" => tags,
        "struct" => in_struct(tags),
        "list" => Arc::new(ListArray::new(
            item(&tags),
            OffsetBuffer::from_lengths(one_each),
            tags,
            None,
        )),
        "large_list" => Arc::new(LargeListArray::new(
            item(&tags),
            OffsetBuffer::from_lengths(one_each),
            tags,
            None,
        )),
        "list_of_struct" => {
            let items = in_struct(tags);
            Arc::new(ListArray::new(
                item(&items),
                OffsetBuffer::from_lengths(one_each),
                items,
                None,
            ))
        }
        "map" => {
            let keys: ArrayRef = Arc::new(StringArray::from_iter_values(
                (0..rows).map(|id| format!("key-{id}")),
            ));
            let entries = StructArray::from(vec![
                (
                    Arc::new(ArrowField::new("key", DataType::Utf8, false)),
                    keys,
                ),
                (
                    Arc::new(ArrowField::new("value", tags.data_type().clone(), true)),
                    tags,
                ),
            ]);
            Arc::new(arrow_array::MapArray::new(
                Arc::new(ArrowField::new(
                    "entries",
                    entries.data_type().clone(),
                    false,
                )),
                OffsetBuffer::from_lengths(one_each),
                entries,
                None,
                false,
            ))
        }
        other => panic!("unknown shape {other}"),
    };
    let ids = || Arc::new(Int32Array::from_iter_values(0..rows)) as ArrayRef;
    RecordBatch::try_from_iter([("id", ids()), ("count", ids()), ("value", value)]).unwrap()
}

/// The `id`, `count` and tag of every row of batches that hold the table of
/// [`rows_with_spare_dictionary_entries`], in the order read.
fn tags_read(batches: &[RecordBatch], shape: &str) -> Vec<(i32, i32, Option<String>)> {
    fn items<O: arrow_array::OffsetSizeTrait>(lists: &ArrayRef) -> ArrayRef {
        let lists = lists.as_list::<O>();
        let offsets = lists.value_offsets();
        let start = offsets[0].as_usize();
        lists
            .values()
            .slice(start, offsets[lists.len()].as_usize() - start)
    }
    let mut rows = Vec::new();
    for batch in batches {
        let value = &batch["value"];
        let tags = match shape {
            "column" => value.clone(),
            "struct" => value.as_struct().column(0).clone(),
            "list" => items::<i32>(value),
            "large_list" => items::<i64>(value),
            "list_of_struct" => items::<i32>(value).as_struct().column(0).clone(),
            "map" => {
                let map = value.as_map();
                let offsets = map.value_offsets();
                let start = offsets[0] as usize;
                map.values()
                    .slice(start, offsets[map.len()] as usize - start)
            }
            other => panic!("unknown shape {other}"),
        };
        let tags = arrow_cast::cast(&tags, &DataType::Utf8).unwrap();
        let ids = batch["id"].as_primitive::<Int32Type>();
        let counts = batch["count"].as_primitive::<Int32Type>();
        assert_eq!(tags.len(), ids.len());
        for ((id, count), tag) in ids
            .values()
            .iter()
            .zip(counts.values().iter())
            .zip(tags.as_string::<i32>())
        {
            rows.push((*id, *count, tag.map(str::to_string)));
        }
    }
    rows
}

/// Writes [`rows_with_spare_dictionary_entries`] and checks that a scan and a filtered
/// scan, each asking for all rows in one batch, return every row.
async fn check_scans_of_spare_dictionary_entries(
    version: LanceFileVersion,
    shape: &str,
    key_type: &DataType,
    nulls: bool,
    rows: i32,
) {
    let batch = rows_with_spare_dictionary_entries(shape, key_type, nulls, rows);
    let schema = batch.schema();
    let dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        "memory://",
        Some(WriteParams {
            data_storage_version: Some(version),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    for filter in [None, Some("id >= 5")] {
        let mut scan = dataset.scan();
        scan.batch_size(rows as usize);
        if let Some(filter) = filter {
            scan.filter(filter).unwrap();
        }
        let batches = scan
            .try_into_stream()
            .await
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        let first = if filter.is_some() { 5 } else { 0 };
        let expected = (first..rows)
            .map(|id| (id, id, spare_dictionary_tag(id, nulls)))
            .collect::<Vec<_>>();
        assert_eq!(tags_read(&batches, shape), expected, "filter {filter:?}");
    }
}

/// Arrow panics when it concatenates arrays that share a dictionary with more entries
/// than its keys address.  A file can hold such a dictionary, and the reader returns a
/// batch of more rows than the keys address in pieces that share it.  A filtered scan
/// combines the pieces it reads late, so it has to get through them.
#[rstest]
#[tokio::test]
async fn filtered_scan_reads_a_dictionary_with_more_entries_than_its_keys_address(
    #[values(LanceFileVersion::V2_0, LanceFileVersion::V2_1, LanceFileVersion::V2_2)]
    version: LanceFileVersion,
    #[values("column", "struct", "list", "large_list", "list_of_struct")] shape: &str,
    #[values(DataType::Int8, DataType::UInt8)] key_type: DataType,
) {
    // The 2.0 writer stores a null as an entry.  These dictionaries have none, so it
    // would add one past the key range and then refuse the column.
    let nulls = version != LanceFileVersion::V2_0;
    check_scans_of_spare_dictionary_entries(version, shape, &key_type, nulls, 1000).await;
}

/// Wider keys address more rows than a default batch holds, so the pieces only appear
/// when a scan asks for more rows at once.
#[rstest]
#[tokio::test]
async fn filtered_scan_reads_a_wide_keyed_dictionary_with_more_entries_than_its_keys_address(
    #[values(DataType::Int16, DataType::UInt16)] key_type: DataType,
) {
    check_scans_of_spare_dictionary_entries(
        LanceFileVersion::V2_2,
        "column",
        &key_type,
        true,
        70_000,
    )
    .await;
}

/// An update and a merge insert read the rows they keep as a filtered scan does.  A
/// merge insert also takes rows, and a compaction filters the deleted ones out, which
/// arrow cannot do to a list or a map around such a dictionary at any batch size.
#[rstest]
#[tokio::test]
async fn writes_read_a_dictionary_with_more_entries_than_its_keys_address(
    #[values("column", "list", "map")] shape: &str,
) {
    const ROWS: i32 = 1000;
    let batch = rows_with_spare_dictionary_entries(shape, &DataType::Int8, true, ROWS);
    let schema = batch.schema();
    let dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        "memory://",
        Some(WriteParams {
            // Maps need 2.2.
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let dataset = UpdateBuilder::new(Arc::new(dataset))
        .update_where("id % 7 = 0")
        .unwrap()
        .set("count", "count + 10000")
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap()
        .new_dataset;

    // The source has no `value`: the rows it matches keep theirs.
    let source = RecordBatch::try_from_iter([
        (
            "id",
            Arc::new(Int32Array::from(vec![2, 14, 600])) as ArrayRef,
        ),
        (
            "count",
            Arc::new(Int32Array::from(vec![-2, -14, -600])) as ArrayRef,
        ),
    ])
    .unwrap();
    let source_schema = source.schema();
    let (dataset, _) = MergeInsertBuilder::try_new(dataset, vec!["id".to_string()])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::DoNothing)
        .try_build()
        .unwrap()
        .execute(lance_datafusion::utils::reader_to_stream(Box::new(
            RecordBatchIterator::new([Ok(source)], source_schema),
        )))
        .await
        .unwrap();

    let mut dataset = dataset.as_ref().clone();
    // Rows with a null tag are among those that stay.
    dataset.delete("id % 3 = 1").await.unwrap();
    compact_files(
        &mut dataset,
        CompactionOptions {
            materialize_deletions_threshold: 0.0,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();

    let batches = dataset
        .scan()
        .try_into_stream()
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    let mut actual = tags_read(&batches, shape);
    actual.sort();
    let expected = (0..ROWS)
        .filter(|id| id % 3 != 1)
        .map(|id| {
            let count = match id {
                2 | 14 | 600 => -id,
                id if id % 7 == 0 => id + 10000,
                id => id,
            };
            (id, count, spare_dictionary_tag(id, true))
        })
        .collect::<Vec<_>>();
    assert_eq!(actual, expected);
}

/// A null list, map or struct can still have rows below it, which the writer filters out.
/// Arrow cannot filter a list around a dictionary with more entries than its keys address.
#[rstest]
#[tokio::test]
async fn write_filters_a_dictionary_with_more_entries_than_its_keys_address(
    #[values("list", "large_list", "map", "struct", "fixed_size_list")] shape: &str,
) {
    fn lists(values: ArrayRef) -> ArrayRef {
        let item = Arc::new(ArrowField::new("item", values.data_type().clone(), true));
        let one_each = OffsetBuffer::from_lengths(vec![1; values.len()]);
        Arc::new(ListArray::new(item, one_each, values, None))
    }
    fn structs(values: ArrayRef, nulls: Option<NullBuffer>) -> StructArray {
        let field = ArrowField::new("lists", values.data_type().clone(), true);
        StructArray::new(vec![field].into(), vec![values], nulls)
    }

    // The null row has a tag below it, like the other two.
    let nulls = Some(NullBuffer::from(vec![true, false, true]));
    let one_each = || OffsetBuffer::from_lengths([1; 3]);
    let entries = StringArray::from_iter_values((0..130).map(|i| format!("tag-{i}")));
    let tags = DictionaryArray::new(Int8Array::from(vec![0, 1, 2]), Arc::new(entries));
    let tags = lists(Arc::new(tags));
    let item = Arc::new(ArrowField::new("item", tags.data_type().clone(), true));
    let value: ArrayRef = match shape {
        "list" => Arc::new(ListArray::new(item, one_each(), tags, nulls)),
        "large_list" => {
            let one_each = OffsetBuffer::from_lengths([1; 3]);
            Arc::new(LargeListArray::new(item, one_each, tags, nulls))
        }
        "map" => {
            let entries = StructArray::from(vec![
                (
                    Arc::new(ArrowField::new("key", DataType::Utf8, false)),
                    Arc::new(StringArray::from(vec!["a", "b", "c"])) as ArrayRef,
                ),
                (
                    Arc::new(ArrowField::new("value", tags.data_type().clone(), true)),
                    tags,
                ),
            ]);
            let field = ArrowField::new("entries", entries.data_type().clone(), false);
            Arc::new(arrow_array::MapArray::new(
                Arc::new(field),
                one_each(),
                entries,
                nulls,
                false,
            ))
        }
        "struct" => Arc::new(structs(lists(tags), nulls)),
        "fixed_size_list" => {
            let values = structs(lists(tags), None);
            let item = Arc::new(ArrowField::new("item", values.data_type().clone(), true));
            Arc::new(FixedSizeListArray::new(item, 1, Arc::new(values), nulls))
        }
        other => panic!("unknown shape {other}"),
    };

    let batch = RecordBatch::try_from_iter_with_nullable([("value", value, true)]).unwrap();
    let schema = batch.schema();
    let dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], schema),
        "memory://",
        Some(WriteParams {
            // Maps and fixed-size lists of structs need 2.2.
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let read = dataset.scan().try_into_batch().await.unwrap();
    assert_eq!(read["value"].as_ref(), batch["value"].as_ref());
}

/// Building a scalar index reads the whole column in batches of its own size.
#[tokio::test]
async fn scalar_index_builds_over_a_dictionary_with_more_entries_than_its_keys_address() {
    let batch = rows_with_spare_dictionary_entries("column", &DataType::Int8, true, 1000);
    let schema = batch.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        "memory://",
        None,
    )
    .await
    .unwrap();

    dataset
        .create_index(
            &["value"],
            IndexType::BTree,
            None,
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();

    // Ids 3, 103, ..., 903.
    let count = dataset
        .count_rows(Some("value = 'tag-3'".to_string()))
        .await
        .unwrap();
    assert_eq!(count, 10);
}

/// The caller can also hand an index its training rows, which never pass through the reader.
#[rstest]
#[case::btree("column", IndexType::BTree, "value = 'tag-3'")]
#[case::label_list("list", IndexType::LabelList, "array_has_any(value, ['tag-3'])")]
#[tokio::test]
async fn index_trains_from_rows_with_more_dictionary_entries_than_keys_address(
    #[case] shape: &str,
    #[case] index_type: IndexType,
    #[case] predicate: &str,
) {
    // The tags of ten rows, tag-0 to tag-9, are in order, as a B-tree needs them.
    let batch = rows_with_spare_dictionary_entries(shape, &DataType::Int8, false, 10);
    let row_addrs: ArrayRef = Arc::new(UInt64Array::from_iter_values(0..10));
    let training =
        RecordBatch::try_from_iter([("value", batch["value"].clone()), (ROW_ADDR, row_addrs)])
            .unwrap();
    let schema = batch.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        "memory://",
        None,
    )
    .await
    .unwrap();

    let batches = [training.slice(0, 5), training.slice(5, 5)];
    let params = ScalarIndexParams::default();
    dataset
        // `IndexType::Scalar` would ignore these rows and read the dataset.
        .create_index_builder(&["value"], index_type, &params)
        .preprocessed_data(Box::new(RecordBatchIterator::new(
            batches.map(Ok),
            training.schema(),
        )))
        .await
        .unwrap();

    let mut scan = dataset.scan();
    scan.filter(predicate).unwrap();
    let plan = scan.explain_plan(false).await.unwrap();
    assert!(plan.contains("ScalarIndexQuery"), "{plan}");
    let count = dataset.count_rows(Some(predicate.into())).await.unwrap();
    assert_eq!(count, 1);
}

/// A table of 200 rows that holds no spare dictionary entry, and the rows 10 to 289 to
/// merge into it, whose dictionary has two entries more than its keys address.
async fn merge_of_spare_dictionary_entries(shape: &str) -> (Arc<Dataset>, RecordBatch) {
    let table = rows_with_spare_dictionary_entries(shape, &DataType::Int8, false, 200);
    // Reading a table back drops the spare entries, and only the source is to have some.
    let table = trim_batch_dictionaries(table);
    let nullable = |count: ArrayRef, rows: &RecordBatch| {
        RecordBatch::try_from_iter_with_nullable([
            ("id", rows["id"].clone(), false),
            ("count", count, true),
            ("value", rows["value"].clone(), true),
        ])
        .unwrap()
    };
    let table = nullable(table["count"].clone(), &table);
    let schema = table.schema();
    let dataset = Dataset::write(
        RecordBatchIterator::new([Ok(table)], schema),
        "memory://",
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let source = rows_with_spare_dictionary_entries(shape, &DataType::Int8, true, 290);
    let counts = Int32Array::from_iter_values((0..290).map(|id| id + 1000));
    let source = nullable(Arc::new(counts), &source);
    (Arc::new(dataset), source.slice(10, 280))
}

fn merge_by_id(dataset: Arc<Dataset>, insert: bool) -> MergeInsertJob {
    let mut builder = MergeInsertBuilder::try_new(dataset, vec!["id".to_string()]).unwrap();
    builder.when_matched(WhenMatched::UpdateAll);
    builder.when_not_matched(if insert {
        WhenNotMatched::InsertAll
    } else {
        WhenNotMatched::DoNothing
    });
    builder.try_build().unwrap()
}

async fn sorted_tags(dataset: &Dataset, shape: &str) -> Vec<(i32, i32, Option<String>)> {
    let batches = dataset
        .scan()
        .try_into_stream()
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    let mut rows = tags_read(&batches, shape);
    rows.sort();
    rows
}

/// The join of a merge combines source rows, and arrow panics on them when their
/// dictionary has more entries than its keys address.
#[rstest]
#[case::upsert(true, true)]
#[case::matched_only(false, true)]
#[case::part_of_the_schema(false, false)]
#[tokio::test]
async fn merge_insert_takes_a_dictionary_with_more_entries_than_its_keys_address(
    #[values("column", "struct", "list", "large_list", "list_of_struct", "map")] shape: &str,
    #[case] insert: bool,
    #[case] whole_rows: bool,
) {
    let (dataset, mut source) = merge_of_spare_dictionary_entries(shape).await;
    if !whole_rows {
        source = source.project(&[0, 2]).unwrap();
    }
    let schema = source.schema();
    // Only rows of several batches make the join rebuild a plain or struct column.
    let batches = [source.slice(0, 140), source.slice(140, 140)].map(Ok);
    let (dataset, stats) = merge_by_id(dataset, insert)
        .execute_reader(RecordBatchIterator::new(batches, schema))
        .await
        .unwrap();
    assert_eq!(stats.num_updated_rows, 190);
    assert_eq!(stats.num_inserted_rows, if insert { 90 } else { 0 });

    let expected = (0..if insert { 290 } else { 200 })
        .map(|id| {
            let merged = id >= 10;
            let count = if merged && whole_rows { id + 1000 } else { id };
            (id, count, spare_dictionary_tag(id, merged))
        })
        .collect::<Vec<_>>();
    assert_eq!(sorted_tags(&dataset, shape).await, expected);
}

/// Every way to hand a merge its rows, other than a table provider.
#[rstest]
#[tokio::test]
async fn merge_insert_trims_the_dictionaries_of_every_kind_of_source(
    #[values(
        "stream",
        "stream_without_retries",
        "batches",
        "uncommitted_stream",
        "uncommitted_batches",
        "analyzed_stream",
        "analyzed_batches"
    )]
    source_kind: &str,
) {
    let (dataset, source) = merge_of_spare_dictionary_entries("list").await;
    let reader = RecordBatchIterator::new([Ok(source.clone())], source.schema());
    let job = merge_by_id(dataset.clone(), true);
    let merged = match source_kind {
        "stream" => job.execute_reader(reader).await.unwrap().0,
        "stream_without_retries" => {
            let mut builder =
                MergeInsertBuilder::try_new(dataset.clone(), vec!["id".to_string()]).unwrap();
            builder.when_matched(WhenMatched::UpdateAll);
            builder.when_not_matched(WhenNotMatched::InsertAll);
            builder.conflict_retries(0);
            let job = builder.try_build().unwrap();
            job.execute_reader(reader).await.unwrap().0
        }
        "batches" => job.execute_batches(vec![source]).await.unwrap().0,
        "uncommitted_stream" | "uncommitted_batches" => {
            let uncommitted = if source_kind == "uncommitted_stream" {
                job.execute_uncommitted(reader).await.unwrap()
            } else {
                job.execute_uncommitted_batches(vec![source]).await.unwrap()
            };
            let committed = CommitBuilder::new(dataset)
                .execute(uncommitted.transaction)
                .await
                .unwrap();
            Arc::new(committed)
        }
        // These run the merge to measure it and commit nothing.
        "analyzed_stream" => {
            let stream = lance_datafusion::utils::reader_to_stream(Box::new(reader));
            job.analyze_plan(stream).await.unwrap();
            return;
        }
        "analyzed_batches" => {
            job.analyze_plan_batches(vec![source]).await.unwrap();
            return;
        }
        other => panic!("unknown source {other}"),
    };
    let expected = (0..290)
        .map(|id| {
            let count = if id >= 10 { id + 1000 } else { id };
            (id, count, spare_dictionary_tag(id, id >= 10))
        })
        .collect::<Vec<_>>();
    assert_eq!(sorted_tags(&merged, "list").await, expected);
}

/// The sort-merge join of a column update rebuilds the caller's rows as well.  With
/// `skip_null`, so does the filter that drops rows without any value, before either join.
#[rstest]
#[case::sort_merge(UpdateJoinStrategy::SortMerge, false)]
#[case::sort_merge_skip_null(UpdateJoinStrategy::SortMerge, true)]
#[case::hash_skip_null(UpdateJoinStrategy::Hash, true)]
#[tokio::test]
async fn update_columns_takes_a_dictionary_with_more_entries_than_its_keys_address(
    #[values("column", "struct", "list", "large_list", "list_of_struct", "map")] shape: &str,
    #[case] strategy: UpdateJoinStrategy,
    #[case] skip_null: bool,
) {
    let (dataset, mut source) = merge_of_spare_dictionary_entries(shape).await;
    // With `skip_null`, one row of the source holds nothing but its id.
    let empty = skip_null.then_some(19);
    if let Some(empty) = empty {
        let ids = source["id"].as_primitive::<Int32Type>().values();
        let not_empty = ids.iter().map(|id| *id != empty).collect::<NullBuffer>();
        let without_row = |column: &ArrayRef| {
            let nulls = NullBuffer::union(column.nulls(), Some(&not_empty));
            let data = column.to_data().into_builder().nulls(nulls);
            arrow_array::make_array(data.build().unwrap())
        };
        let columns = vec![
            source["id"].clone(),
            without_row(&source["count"]),
            without_row(&source["value"]),
        ];
        source = RecordBatch::try_new(source.schema(), columns).unwrap();
    }
    let schema = source.schema();
    let updated = dataset
        .get_fragments()
        .remove(0)
        .update_columns_with_options(
            RecordBatchIterator::new([Ok(source)], schema),
            "id",
            "id",
            UpdateJoinOptions::default()
                .with_strategy(strategy)
                .with_skip_null(skip_null),
        )
        .await
        .unwrap()
        .fragment;

    let batch = FileFragment::new(dataset, updated)
        .scan()
        .try_into_batch()
        .await
        .unwrap();
    let expected = (0..200)
        .map(|id| {
            if id < 10 || Some(id) == empty {
                return (id, id, spare_dictionary_tag(id, false));
            }
            // `skip_null` keeps the old value of a null column, not of a null inside one.
            let nulls = !(skip_null && shape == "column");
            (id, id + 1000, spare_dictionary_tag(id, nulls))
        })
        .collect::<Vec<_>>();
    assert_eq!(tags_read(&[batch], shape), expected);
}

/// So does the sort-merge join that adds the columns of a table too large for a hash join.
#[rstest]
#[tokio::test]
async fn merge_takes_a_dictionary_with_more_entries_than_its_keys_address(
    #[values("column", "struct", "list", "large_list", "list_of_struct", "map")] shape: &str,
) {
    let rows = rows_with_spare_dictionary_entries(shape, &DataType::Int8, true, 200);
    let table = rows.project(&[0, 1]).unwrap();
    let source = rows.project(&[0, 2]).unwrap();
    let schema = table.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(table)], schema),
        "memory://",
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let schema = source.schema();
    let options = MergeJoinOptions {
        strategy: MergeJoinStrategy::SortMerge,
        ..MergeJoinOptions::resolve_default()
    };
    merge_dataset_with_options(
        &mut dataset,
        Box::new(RecordBatchIterator::new([Ok(source)], schema)),
        "id",
        "id",
        options,
    )
    .await
    .unwrap();

    let expected = (0..200)
        .map(|id| (id, id, spare_dictionary_tag(id, true)))
        .collect::<Vec<_>>();
    assert_eq!(sorted_tags(&dataset, shape).await, expected);
}

/// A query over registered batches sorts the caller's rows.
#[rstest]
#[tokio::test]
async fn sql_takes_a_dictionary_with_more_entries_than_its_keys_address(
    #[values("column", "struct", "list", "large_list", "list_of_struct", "map")] shape: &str,
) {
    let rows = rows_with_spare_dictionary_entries(shape, &DataType::Int8, true, 30);
    let ids = rows.project(&[0]).unwrap();
    let schema = ids.schema();
    let dataset = Dataset::write(
        RecordBatchIterator::new([Ok(ids)], schema),
        "memory://",
        None,
    )
    .await
    .unwrap();

    let sorted = dataset
        .sql("SELECT * FROM extra ORDER BY id DESC")
        .register_arrow("extra", vec![rows.slice(0, 12), rows.slice(12, 18)])
        .unwrap()
        .build()
        .await
        .unwrap()
        .into_batch_records()
        .await
        .unwrap();
    let expected = (0..30)
        .rev()
        .map(|id| (id, id, spare_dictionary_tag(id, true)))
        .collect::<Vec<_>>();
    assert_eq!(tags_read(&sorted, shape), expected);
}

/// Adding a column writes a value for the deleted rows too.  When one is deleted after the
/// first batch, a row of the caller's first batch is kept to build it from, and arrow
/// panicked on a list of a dictionary with more entries than its keys address.
#[rstest]
#[tokio::test]
async fn add_columns_takes_a_dictionary_with_more_entries_than_its_keys_address(
    #[values("list", "large_list", "list_of_struct", "map")] shape: &str,
) {
    let rows = rows_with_spare_dictionary_entries(shape, &DataType::Int8, true, 30);
    let (table, column) = (
        rows.project(&[0, 1]).unwrap(),
        rows.project(&[2]).unwrap().slice(0, 29),
    );
    let schema = table.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(table)], schema),
        "memory://",
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset.delete("id = 25").await.unwrap();

    let schema = column.schema();
    let reader = RecordBatchIterator::new([Ok(column)], schema);
    dataset
        .add_columns(NewColumnTransform::Reader(Box::new(reader)), None, Some(10))
        .await
        .unwrap();

    // The rows after the deleted one take the value one place earlier.
    let expected = (0..30)
        .filter(|id| *id != 25)
        .map(|id| (id, id, spare_dictionary_tag(id - i32::from(id > 25), true)))
        .collect::<Vec<_>>();
    assert_eq!(sorted_tags(&dataset, shape).await, expected);
}

/// The batches split for their dictionaries are one output for blob materialization:
/// a readahead limit that holds one of them but not all must not stall the scan.
#[rstest]
#[tokio::test]
async fn late_read_dictionary_split_materializes_blobs_under_a_readahead_limit(
    #[values(false, true)] limited: bool,
) {
    const NUM_FRAGMENTS: i32 = 3;
    const ROWS_PER_FRAGMENT: i32 = 100;
    let batches = (0..NUM_FRAGMENTS)
        .map(|fragment| {
            let ids = fragment * ROWS_PER_FRAGMENT..(fragment + 1) * ROWS_PER_FRAGMENT;
            let tags = ids
                .clone()
                .map(|id| Some(format!("tag-{id}")))
                .collect::<Vec<_>>();
            let tags = tags
                .iter()
                .map(|tag| tag.as_deref())
                .collect::<DictionaryArray<arrow_array::types::Int8Type>>();
            let schema = Arc::new(ArrowSchema::new(vec![
                ArrowField::new("id", DataType::Int32, false),
                ArrowField::new("value", tags.data_type().clone(), true),
                blob_field("blobs", true),
            ]));
            RecordBatch::try_new(
                schema,
                vec![
                    Arc::new(Int32Array::from_iter_values(ids)),
                    Arc::new(tags),
                    v2_blob_array(
                        ROWS_PER_FRAGMENT as usize,
                        (fragment * ROWS_PER_FRAGMENT) as usize,
                    ),
                ],
            )
            .unwrap()
        })
        .collect::<Vec<_>>();
    let schema = batches[0].schema();
    let dataset = Dataset::write(
        RecordBatchIterator::new(batches.into_iter().map(Ok), schema),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: ROWS_PER_FRAGMENT as usize,
            max_rows_per_group: ROWS_PER_FRAGMENT as usize,
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let mut scan = dataset.scan();
    scan.filter("id >= 10 AND id != 150").unwrap();
    scan.materialization_style(MaterializationStyle::AllLate);
    scan.blob_handling(lance_core::datatypes::BlobHandling::AllBinary);
    if limited {
        // Holds one split piece of 8 KiB payloads but not all of them.
        scan.materialization_readahead_bytes(1024 * 1024);
    }
    let batches = tokio::time::timeout(Duration::from_secs(30), async {
        scan.try_into_stream()
            .await
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
    })
    .await
    .expect("the scan must finish under the readahead limit")
    .unwrap();

    // Each row's payload is rebuilt from its id, as `v2_blob_array` wrote it.
    let mut ids = Vec::new();
    for batch in &batches {
        let blobs = batch["blobs"].as_binary::<i64>();
        for (id, blob) in batch["id"]
            .as_primitive::<Int32Type>()
            .values()
            .iter()
            .zip(blobs.iter())
        {
            let seed = (*id as usize).wrapping_mul(2654435761);
            let expected = (0usize..8 * 1024)
                .map(|i| (i.wrapping_mul(31).wrapping_add(seed) & 0xff) as u8)
                .collect::<Vec<_>>();
            assert_eq!(blob, Some(expected.as_slice()), "payload of row {id}");
            ids.push(*id);
        }
    }
    let expected = (10..NUM_FRAGMENTS * ROWS_PER_FRAGMENT)
        .filter(|id| *id != 150)
        .collect::<Vec<_>>();
    assert_eq!(ids, expected);
}

#[tokio::test]
async fn dictionary_projection_uses_the_width_of_its_other_columns() {
    let tags = structural_list_test_values("dictionary");
    let batch = RecordBatch::try_from_iter([
        (
            "id",
            Arc::new(Int32Array::from_iter_values(0..6)) as ArrayRef,
        ),
        ("tag", tags.clone()),
        (
            "wide",
            Arc::new(FixedSizeBinaryArray::try_from_iter((0u8..6).map(|i| vec![i; 4096])).unwrap())
                as ArrayRef,
        ),
    ])
    .unwrap();
    let schema = batch.schema();
    let dir = TempStrDir::default();
    let ds = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        &dir,
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_1),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    for (projection, filter, explicit, expected) in [
        (vec!["id", "tag"], false, None, None),
        (vec!["tag", "wide"], false, None, Some(16 << 20)),
        (vec!["tag", "wide"], true, None, None),
        (vec!["id", "tag"], false, Some(1024), Some(1024)),
    ] {
        let mut scanner = ds.scan();
        scanner.project(&projection).unwrap();
        if filter {
            scanner.filter("id >= 0").unwrap();
        }
        if let Some(bytes) = explicit {
            scanner.batch_size_bytes(bytes);
        }
        let plan = scanner.create_plan().await.unwrap();
        assert_eq!(
            find_filtered_read(plan.as_ref())
                .unwrap()
                .options()
                .file_reader_options
                .as_ref()
                .and_then(|opts| opts.batch_size_bytes),
            expected
        );
        let result = scanner.try_into_batch().await.unwrap();
        assert_eq!(result["tag"].as_ref(), tags.as_ref());
    }
}

#[rstest]
#[case::structural(LanceFileVersion::V2_1)]
#[case::v2_0(LanceFileVersion::V2_0)]
#[tokio::test]
async fn fixed_width_late_read_batches_keys_before_gathering(#[case] version: LanceFileVersion) {
    const DIM: usize = 1024;
    const ROWS: i32 = 6400;
    const BUDGET: usize = 16 * 1024 * 1024;

    let mut dataset = gen_batch()
        .col("id", array::step::<Int32Type>())
        .col(
            "wide",
            array::cycle_vec(array::step::<Float32Type>(), Dimension::from(DIM as u32)),
        )
        .into_ram_dataset_with_params(
            FragmentCount::from(2),
            FragmentRowCount::from(3200),
            Some(WriteParams {
                data_storage_version: Some(version),
                max_rows_per_file: 3200,
                max_rows_per_group: 3200,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
    dataset.delete("id % 97 = 0").await.unwrap();
    let mut scanner = dataset.scan();
    scanner
        .project(&["id", "wide"])
        .unwrap()
        .filter("id % 7 != 0")
        .unwrap()
        .materialization_style(MaterializationStyle::AllLate);
    if version == LanceFileVersion::V2_0 {
        // V2.0 decoders ignore an explicit byte target. Keep their established
        // post-gather splitting behavior for a batch between one and two targets.
        scanner.batch_size_bytes(BUDGET as u64);
    }
    let plan = scanner.explain_plan(false).await.unwrap();
    assert!(
        plan.contains("projection=[wide], source=stream(_rowid)"),
        "{plan}"
    );

    let mut expected = (0..ROWS).filter(|id| id % 97 != 0 && id % 7 != 0);
    let mut batches = scanner.try_into_stream().await.unwrap();
    let mut max_bytes = 0;
    while let Some(batch) = batches.try_next().await.unwrap() {
        max_bytes = max_bytes.max(batch.num_rows() * (4 + DIM * 4));
        let ids = batch
            .column_by_name("id")
            .unwrap()
            .as_primitive::<Int32Type>();
        let wide = batch.column_by_name("wide").unwrap().as_fixed_size_list();
        for (row, id) in ids.values().iter().copied().enumerate() {
            assert_eq!(Some(id), expected.next());
            let vector = wide.value(row);
            let values = vector.as_primitive::<Float32Type>().values();
            assert_eq!(values[0], (id as usize * DIM) as f32);
            assert_eq!(values[DIM - 1], ((id as usize + 1) * DIM - 1) as f32);
        }
    }
    assert!(expected.next().is_none());
    assert_eq!(max_bytes <= BUDGET, version == LanceFileVersion::V2_1);
}

#[tokio::test]
async fn test_batch_size_bytes_across_data_files() {
    let num_rows = 300;
    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "id",
        DataType::Int64,
        false,
    )]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(Int64Array::from_iter_values(0..num_rows))],
    )
    .unwrap();
    let test_dir = TempStrDir::default();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        &test_dir,
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_1),
            max_rows_per_file: num_rows as usize + 1,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let wide_value = "abcdefghij".repeat(6);
    let wide_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "wide",
        DataType::Utf8,
        false,
    )]));
    let wide_batch = RecordBatch::try_new(
        wide_schema.clone(),
        vec![Arc::new(StringArray::from_iter_values(
            (0..num_rows).map(|_| wide_value.as_str()),
        ))],
    )
    .unwrap();
    dataset
        .add_columns(
            NewColumnTransform::Reader(Box::new(RecordBatchIterator::new(
                [Ok(wide_batch)],
                wide_schema,
            ))),
            None,
            None,
        )
        .await
        .unwrap();
    assert_eq!(dataset.get_fragment(0).unwrap().num_data_files(), 2);

    let target_bytes = 8 * 1024;
    let mut scan = dataset.scan();
    scan.project(&["id", "wide"])
        .unwrap()
        .batch_size_bytes(target_bytes);
    let batches = scan
        .try_into_stream()
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    assert_eq!(
        batches.iter().map(RecordBatch::num_rows).sum::<usize>(),
        num_rows as usize
    );
    for batch in &batches {
        let wide = batch["wide"].as_string::<i32>();
        let values_bytes = (*wide.value_offsets().last().unwrap()
            - *wide.value_offsets().first().unwrap()) as usize;
        let logical_bytes = batch.num_rows() * std::mem::size_of::<i64>()
            + std::mem::size_of_val(wide.value_offsets())
            + values_bytes;
        assert!(
            logical_bytes <= target_bytes as usize,
            "batch has {logical_bytes} logical bytes, target is {target_bytes}"
        );
    }

    let mut scan = dataset.scan();
    scan.project(&["id", "wide"])
        .unwrap()
        .batch_size(10)
        .batch_size_bytes(target_bytes);
    let batches = scan
        .try_into_stream()
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    assert!(batches.iter().all(|batch| batch.num_rows() <= 10));

    let mut scan = dataset.scan();
    scan.project(&["id", "wide"])
        .unwrap()
        .batch_size(200)
        .batch_size_bytes(target_bytes)
        .strict_batch_size(true);
    let error = scan
        .try_into_stream()
        .await
        .err()
        .expect("strict row and byte batch limits should be rejected");
    assert!(
        error
            .to_string()
            .contains("strict_batch_size=true cannot be combined with batch_size_bytes=8192"),
        "unexpected error: {error}"
    );
}

// Builds a genuine `lance.blob.v2` logical array of `rows` 8KiB payloads.
// Payloads vary per row so they do not collapse under compression.
// The legacy `lance-encoding:blob` metadata marker is rejected for file
// version >= 2.2, so fixtures must use the v2 logical array.
pub(super) fn v2_blob_array(rows: usize, base: usize) -> ArrayRef {
    let mut builder = BlobArrayBuilder::new(rows);
    for r in 0..rows {
        let seed = (base + r).wrapping_mul(2654435761);
        let payload: Vec<u8> = (0usize..8 * 1024)
            .map(|i| (i.wrapping_mul(31).wrapping_add(seed) & 0xff) as u8)
            .collect();
        builder.push_bytes(&payload).unwrap();
    }
    builder.finish().unwrap()
}

#[tokio::test]
async fn test_batch_size_bytes_blob_v2_late_materialization() {
    use lance_core::datatypes::BlobHandling;
    use lance_table::io::commit::RenameCommitHandler;

    let rows_per_batch = 500usize;
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("filterme", DataType::Int32, false),
        blob_field("blobs", true),
    ]));
    let batches: Vec<RecordBatch> = (0..8)
        .map(|b| {
            let base = b * rows_per_batch;
            let filterme = Arc::new(Int32Array::from_iter_values(
                (base as i32)..(base as i32 + rows_per_batch as i32),
            ));
            RecordBatch::try_new(
                schema.clone(),
                vec![filterme, v2_blob_array(rows_per_batch, base)],
            )
            .unwrap()
        })
        .collect();
    let data = RecordBatchIterator::new(batches.into_iter().map(Ok), schema);

    let dataset = Dataset::write(
        data,
        "memory://test",
        Some(WriteParams {
            commit_handler: Some(Arc::new(RenameCommitHandler)),
            data_storage_version: Some(LanceFileVersion::Stable),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let target_bytes = 8 * 1024;
    let mut scan = dataset.scan();
    scan.project(&["blobs"])
        .unwrap()
        .blob_handling(BlobHandling::AllBinary)
        .filter("filterme < 100")
        .unwrap()
        .batch_size_bytes(target_bytes);
    let batches = scan
        .try_into_stream()
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();

    assert_eq!(batches.iter().map(|b| b.num_rows()).sum::<usize>(), 100);
    for batch in &batches {
        assert!(
            batch.get_array_memory_size() <= (target_bytes * 2) as usize,
            "batch has {} bytes, limit is {}",
            batch.get_array_memory_size(),
            target_bytes * 2
        );
    }
}

#[tokio::test]
async fn test_batch_size_bytes_blob_v2_vector_search() {
    use lance_core::datatypes::BlobHandling;
    use lance_table::io::commit::RenameCommitHandler;

    let rows_per_batch = 500usize;
    let item_field = Arc::new(ArrowField::new("item", DataType::Float32, true));
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("i", DataType::Int32, false),
        ArrowField::new("vec", DataType::FixedSizeList(item_field.clone(), 32), true),
        blob_field("blobs", true),
    ]));
    let batches: Vec<RecordBatch> = (0..8)
        .map(|b| {
            let base = b * rows_per_batch;
            let i = Arc::new(Int32Array::from_iter_values(
                (base as i32)..(base as i32 + rows_per_batch as i32),
            ));
            let vec = Arc::new(FixedSizeListArray::new(
                item_field.clone(),
                32,
                Arc::new(Float32Array::from_iter_values(
                    (0..rows_per_batch * 32).map(|v| ((base + v) % 1024) as f32),
                )),
                None,
            ));
            RecordBatch::try_new(
                schema.clone(),
                vec![i, vec, v2_blob_array(rows_per_batch, base)],
            )
            .unwrap()
        })
        .collect();
    let data = RecordBatchIterator::new(batches.into_iter().map(Ok), schema);

    let dataset = Dataset::write(
        data,
        "memory://test",
        Some(WriteParams {
            commit_handler: Some(Arc::new(RenameCommitHandler)),
            data_storage_version: Some(LanceFileVersion::Stable),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let query = Float32Array::from_iter_values((0..32).map(|v| v as f32));
    let target_bytes = 8 * 1024;
    let k = 20;
    let mut scan = dataset.scan();
    scan.nearest("vec", &query, k)
        .unwrap()
        .use_index(false)
        .project(&["blobs"])
        .unwrap()
        .blob_handling(BlobHandling::AllBinary)
        .batch_size_bytes(target_bytes);
    let batches = scan
        .try_into_stream()
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();

    assert_eq!(batches.iter().map(|b| b.num_rows()).sum::<usize>(), k);
    for batch in &batches {
        assert!(
            batch.get_array_memory_size() <= (target_bytes * 2) as usize,
            "batch has {} bytes, limit is {}",
            batch.get_array_memory_size(),
            target_bytes * 2
        );
    }
}

#[tokio::test]
async fn test_strict_batch_size() {
    let dataset = lance_datagen::gen_batch()
        .col("x", array::step::<Int32Type>())
        .anon_col(array::step::<Int64Type>())
        .into_ram_dataset(FragmentCount::from(7), FragmentRowCount::from(6))
        .await
        .unwrap();

    let mut scan = dataset.scan();
    scan.batch_size(10)
        .strict_batch_size(true)
        .filter("x % 2 == 0")
        .unwrap();

    let batches = scan
        .try_into_stream()
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();

    let batch_sizes = batches.iter().map(|b| b.num_rows()).collect::<Vec<_>>();
    assert_eq!(batch_sizes, vec![10, 10, 1]);
}

/// `batch_size` caps the rows per batch when a filter is followed by a
/// late-materialization take, which merges the small filtered batches
#[rstest]
#[tokio::test]
async fn test_filtered_late_materialization_respects_batch_size(
    #[values(7, 10, 20)] batch_size: usize,
    #[values(MaterializationStyle::AllLate, MaterializationStyle::Heuristic)]
    style: MaterializationStyle,
) {
    let dataset = lance_datagen::gen_batch()
        .col("id", array::step::<Int64Type>())
        .col("v", array::cycle::<Int64Type>(vec![0, 1, 2, 3, 4]))
        .col("s", array::rand_utf8(ByteCount::from(32), false))
        .into_ram_dataset(FragmentCount::from(3), FragmentRowCount::from(100))
        .await
        .unwrap();

    let mut scan = dataset.scan();
    scan.batch_size(batch_size)
        .project(&["s"])
        .unwrap()
        .filter("v = 2")
        .unwrap()
        .materialization_style(style);

    let batches = scan
        .try_into_stream()
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();

    let batch_sizes = batches.iter().map(|b| b.num_rows()).collect::<Vec<_>>();
    assert_eq!(batch_sizes.iter().sum::<usize>(), 60);
    assert!(
        batch_sizes.iter().all(|&rows| rows <= batch_size),
        "batch sizes {batch_sizes:?} exceed batch_size={batch_size}"
    );
}

#[tokio::test]
async fn test_column_not_exist() {
    let dataset = lance_datagen::gen_batch()
        .col("x", array::step::<Int32Type>())
        .into_ram_dataset(FragmentCount::from(7), FragmentRowCount::from(6))
        .await
        .unwrap();

    let check_err_msg = |r: Result<DatasetRecordBatchStream>| {
        let Err(err) = r else {
            panic!("Expected an error to be raised saying column y is not found but got no error")
        };

        assert!(
            err.to_string().contains("No field named y"),
            "Expected error to contain 'No field named y' but got {}",
            err
        );
    };

    let mut scan = dataset.scan();
    scan.project(&["x", "y"]).unwrap();
    check_err_msg(scan.try_into_stream().await);

    let mut scan = dataset.scan();
    scan.project(&["y"]).unwrap();
    check_err_msg(scan.try_into_stream().await);

    // This represents a query like `SELECT 1 AS foo` which we could _technically_ satisfy
    // but it is not supported today
    let mut scan = dataset.scan();
    scan.project_with_transform(&[("foo", "1")]).unwrap();
    match scan.try_into_stream().await {
        Ok(_) => panic!("Expected an error to be raised saying not supported"),
        Err(e) => {
            assert!(
                e.to_string().contains("Received only dynamic expressions"),
                "Expected error to contain 'Received only dynamic expressions' but got {}",
                e
            );
        }
    }
}

#[cfg(not(windows))]
#[tokio::test]
async fn test_local_storage() {
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("i", DataType::Int32, true),
        ArrowField::new("s", DataType::Utf8, true),
    ]));

    let batches: Vec<RecordBatch> = (0..5)
        .map(|i| {
            RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int32Array::from_iter_values(i * 20..(i + 1) * 20)),
                    Arc::new(StringArray::from_iter_values(
                        (i * 20..(i + 1) * 20).map(|v| format!("s-{}", v)),
                    )),
                ],
            )
            .unwrap()
        })
        .collect();

    let test_dir = TempStrDir::default();
    let test_uri = &test_dir;
    let write_params = WriteParams {
        max_rows_per_file: 40,
        max_rows_per_group: 10,
        ..Default::default()
    };
    let batches = RecordBatchIterator::new(batches.clone().into_iter().map(Ok), schema.clone());
    Dataset::write(batches, test_uri, Some(write_params))
        .await
        .unwrap();

    let dataset = Dataset::open(&format!("file-object-store://{}", test_uri))
        .await
        .unwrap();
    let mut builder = dataset.scan();
    builder.batch_size(8);
    let mut stream = builder.try_into_stream().await.unwrap();
    let mut rows_read = 0;
    while let Some(next) = stream.next().await {
        let next = next.unwrap();
        let expected = 8.min(100 - rows_read);
        assert_eq!(next.num_rows(), expected);
        rows_read += next.num_rows();
    }
}

// Regression for #6580: a scan with `filter` + `project` of a
// `(Large)List<Struct>` column used to panic in `merge_with_schema`
// (called from `TakeStream::map_batch`) because the filtered batch arrived
// as a sliced view of a larger batch and the cloned list offsets did not
// start at zero. The trigger requires (a) a `(Large)List<Struct>`
// projection where the struct is split across `filtered_read` and
// `TakeExec` and (b) a sparse-tail selectivity pattern so the trailing
// filter result lands deep inside the values buffer of its source batch.
// Parametrized over `List`/`LargeList` since the fix touches both offset
// widths in `merge_with_schema`.
#[rstest]
#[tokio::test]
async fn test_filter_project_list_struct_sparse_tail(
    // The panic is specific to v2.x storage; the legacy reader takes a
    // different code path. V2_0 and V2_2 are the versions called out in
    // the original report.
    #[values(
        LanceFileVersion::V2_0,
        LanceFileVersion::Stable,
        LanceFileVersion::V2_2
    )]
    data_storage_version: LanceFileVersion,
    #[values(false, true)] large_list: bool,
) {
    use arrow_array::{LargeListArray, ListArray, UInt16Array};
    use arrow_buffer::{OffsetBuffer, ScalarBuffer};

    let struct_fields = Fields::from(vec![
        Arc::new(ArrowField::new("a", DataType::Int32, true)),
        Arc::new(ArrowField::new("b", DataType::Int32, true)),
    ]);
    let item_field = Arc::new(ArrowField::new(
        "item",
        DataType::Struct(struct_fields.clone()),
        true,
    ));
    let items_dtype = if large_list {
        DataType::LargeList(item_field.clone())
    } else {
        DataType::List(item_field.clone())
    };
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        ArrowField::new("grp", DataType::UInt16, false),
        ArrowField::new("items", items_dtype, false),
    ]));

    let make_batch = |start: i32, n: usize, group: u16| -> RecordBatch {
        let ids = Int32Array::from_iter_values(start..start + n as i32);
        let groups = UInt16Array::from(vec![group; n]);

        let mut offsets = Vec::with_capacity(n + 1);
        let mut a_vals: Vec<i32> = Vec::new();
        let mut b_vals: Vec<i32> = Vec::new();
        offsets.push(0i64);
        for i in 0..n {
            // Variable-length lists (1..=18) so offsets don't land on
            // batch-row boundaries.
            let len = 1 + (i % 18);
            for j in 0..len {
                a_vals.push(j as i32);
                b_vals.push(-(j as i32));
            }
            offsets.push(a_vals.len() as i64);
        }
        let struct_arr = Arc::new(StructArray::new(
            struct_fields.clone(),
            vec![
                Arc::new(Int32Array::from(a_vals)) as ArrayRef,
                Arc::new(Int32Array::from(b_vals)) as ArrayRef,
            ],
            None,
        ));
        let items: ArrayRef = if large_list {
            Arc::new(LargeListArray::new(
                item_field.clone(),
                OffsetBuffer::new(ScalarBuffer::from(offsets)),
                struct_arr,
                None,
            ))
        } else {
            let offsets_i32: Vec<i32> = offsets.iter().map(|&o| o as i32).collect();
            Arc::new(ListArray::new(
                item_field.clone(),
                OffsetBuffer::new(ScalarBuffer::from(offsets_i32)),
                struct_arr,
                None,
            ))
        };
        RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(ids) as ArrayRef,
                Arc::new(groups) as ArrayRef,
                items,
            ],
        )
        .unwrap()
    };

    // Sparse-tail selectivity (matching the original report's shape at a
    // smaller scale): a large leading block of matches, a large gap of
    // non-matches, then a small trailing match. Single fragment.
    let batches = vec![
        make_batch(0, 20_000, 7),
        make_batch(20_000, 80_000, 1),
        make_batch(100_000, 1_500, 7),
    ];

    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema.clone());
    let dataset = Dataset::write(
        reader,
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 1_000_000,
            data_storage_version: Some(data_storage_version),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    // Force a column split inside the `items` struct by marking `items.b`
    // as a late-materialized field: `filtered_read` returns the batch with
    // `items.a`, and `TakeExec` adds `items.b`. `merge_with_schema` then
    // takes its `List<Struct>` branch, which is where the panic was.
    let items_b_field_id = dataset
        .schema()
        .field("items")
        .unwrap()
        .child("item")
        .unwrap()
        .child("b")
        .unwrap()
        .id as u32;
    let mut scan = dataset.scan();
    scan.filter("grp = 7").unwrap();
    scan.project(&["id", "items"]).unwrap();
    scan.materialization_style(MaterializationStyle::AllEarlyExcept(vec![items_b_field_id]));
    let result = scan.try_into_batch().await.unwrap();
    assert_eq!(result.num_rows(), 21_500);
}

#[tokio::test]
async fn test_scan_regexp_match_and_non_empty_captions() {
    // Build a small dataset with three Utf8 columns and verify the full
    // scan().filter(...) path handles regexp_match combined with non-null/non-empty checks.
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("keywords", DataType::Utf8, true),
        ArrowField::new("natural_caption", DataType::Utf8, true),
        ArrowField::new("poetic_caption", DataType::Utf8, true),
    ]));

    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(StringArray::from(vec![
                Some("Liberty for all"),
                Some("peace"),
                Some("revolution now"),
                Some("Liberty"),
                Some("revolutionary"),
                Some("none"),
            ])) as ArrayRef,
            Arc::new(StringArray::from(vec![
                Some("a"),
                Some("b"),
                None,
                Some(""),
                Some("c"),
                Some("d"),
            ])) as ArrayRef,
            Arc::new(StringArray::from(vec![
                Some("x"),
                Some(""),
                Some("y"),
                Some("z"),
                None,
                Some("w"),
            ])) as ArrayRef,
        ],
    )
    .unwrap();

    let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], schema.clone());
    let dataset = Dataset::write(reader, "memory://", None).await.unwrap();

    let mut scan = dataset.scan();
    scan.filter(
        "regexp_match(keywords, 'Liberty|revolution') AND \
         (natural_caption IS NOT NULL AND natural_caption <> '' AND \
          poetic_caption IS NOT NULL AND poetic_caption <> '')",
    )
    .unwrap();

    let out = scan.try_into_batch().await.unwrap();
    assert_eq!(out.num_rows(), 1);

    let out_keywords = out
        .column_by_name("keywords")
        .unwrap()
        .as_string::<i32>()
        .value(0);
    let out_nat = out
        .column_by_name("natural_caption")
        .unwrap()
        .as_string::<i32>()
        .value(0);
    let out_poetic = out
        .column_by_name("poetic_caption")
        .unwrap()
        .as_string::<i32>()
        .value(0);

    assert_eq!(out_keywords, "Liberty for all");
    assert_eq!(out_nat, "a");
    assert_eq!(out_poetic, "x");
}

#[tokio::test]
async fn test_nested_projection() {
    let point_fields: Fields = vec![
        ArrowField::new("x", DataType::Float32, true),
        ArrowField::new("y", DataType::Float32, true),
    ]
    .into();
    let metadata_fields: Fields = vec![
        ArrowField::new("location", DataType::Struct(point_fields), true),
        ArrowField::new("age", DataType::Int32, true),
    ]
    .into();
    let metadata_field = ArrowField::new("metadata", DataType::Struct(metadata_fields), true);
    let schema = Arc::new(ArrowSchema::new(vec![
        metadata_field,
        ArrowField::new("idx", DataType::Int32, true),
    ]));
    let data = lance_datagen::rand(&schema)
        .into_ram_dataset(FragmentCount::from(7), FragmentRowCount::from(6))
        .await
        .unwrap();

    let mut scan = data.scan();
    scan.project(&["metadata.location.x", "metadata.age"])
        .unwrap();
    let batch = scan.try_into_batch().await.unwrap();

    assert_eq!(
        batch.schema().as_ref(),
        &ArrowSchema::new(vec![
            ArrowField::new("metadata.location.x", DataType::Float32, true),
            ArrowField::new("metadata.age", DataType::Int32, true),
        ])
    );

    // 0 - metadata
    // 2 - x
    // 4 - age
    let take_schema = data.schema().project_by_ids(&[0, 2, 4], false);

    let taken = data.take_rows(&[0, 5], take_schema).await.unwrap();

    // The expected schema drops y from the location field
    let part_point_fields = Fields::from(vec![ArrowField::new("x", DataType::Float32, true)]);
    let part_metadata_fields = Fields::from(vec![
        ArrowField::new("location", DataType::Struct(part_point_fields), true),
        ArrowField::new("age", DataType::Int32, true),
    ]);
    let part_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "metadata",
        DataType::Struct(part_metadata_fields),
        true,
    )]));

    assert_eq!(taken.schema(), part_schema);
}

#[tokio::test]
async fn test_project_with_schema_row_id_without_row_address() {
    // `_rowid` named in the schema, with no `_rowaddr` alongside it. Only `_rowoffset`
    // needs `AddRowOffsetExec`; asking for that node here would leave it without the
    // address column it reads, and the scan would fail to plan.
    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "idx",
        DataType::Int32,
        true,
    )]));
    let data = lance_datagen::rand(&schema)
        .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(3))
        .await
        .unwrap();

    let requested = Schema::try_from(&ArrowSchema::new(vec![
        ArrowField::new("idx", DataType::Int32, true),
        ArrowField::new(ROW_ID, DataType::UInt64, true),
    ]))
    .unwrap();

    let mut scan = data.scan();
    scan.project_with_schema(&requested).unwrap();
    let batch = scan.try_into_batch().await.unwrap();

    assert_eq!(batch.schema().field_names(), vec!["idx", ROW_ID]);
    assert_eq!(batch.num_rows(), 6);
}

#[rstest]
#[tokio::test]
async fn test_limit(
    #[values(LanceFileVersion::Legacy, LanceFileVersion::Stable)]
    data_storage_version: LanceFileVersion,
    #[values(false, true)] stable_row_ids: bool,
) -> Result<()> {
    let test_ds = TestVectorDataset::new(data_storage_version, stable_row_ids).await?;
    let dataset = &test_ds.dataset;

    let full_data = dataset.scan().try_into_batch().await?.slice(19, 2);

    let actual = dataset
        .scan()
        .limit(Some(2), Some(19))?
        .try_into_batch()
        .await?;

    assert_eq!(actual.num_rows(), 2);
    assert_eq!(actual, full_data);

    for filter in [None, Some("i > 2")] {
        let mut scan = dataset.scan();
        if let Some(filter) = filter {
            scan.filter(filter)?;
        }
        let actual = scan.limit(Some(0), None)?.try_into_batch().await?;
        assert_eq!(actual.num_rows(), 0);
    }
    Ok(())
}

#[rstest]
#[tokio::test]
async fn test_v2_limit_pushdown_correctness(
    #[values(false, true)] stable_row_ids: bool,
    #[values(false, true)] with_deletions: bool,
) -> Result<()> {
    let mut dataset = lance_datagen::gen_batch()
        .col("idx", array::step::<Int32Type>())
        .into_ram_dataset_with_params(
            FragmentCount::from(4),
            FragmentRowCount::from(10),
            Some(WriteParams {
                max_rows_per_file: 10,
                enable_stable_row_ids: stable_row_ids,
                data_storage_version: Some(LanceFileVersion::Stable),
                ..Default::default()
            }),
        )
        .await?;
    if with_deletions {
        dataset.delete("idx % 10 = 0").await?;
    }

    for (offset, limit) in [
        (0, 5),
        (8, 8),
        (9, 3),
        (17, 10),
        (35, 10),
        (100, 5),
        (15, 0),
    ] {
        assert_scan_slice_matches(&dataset, None, offset, limit).await?;
    }

    let fragments = dataset.fragments();
    let reordered = vec![fragments[3].clone(), fragments[1].clone()];
    assert_scan_slice_matches(&dataset, Some(&reordered), 8, 10).await?;
    Ok(())
}

#[rstest]
#[tokio::test]
async fn test_v2_limit_pushdown_prunes_fragments(
    #[values(false, true)] stable_row_ids: bool,
    #[values(false, true)] with_deletions: bool,
) -> Result<()> {
    let mut dataset = lance_datagen::gen_batch()
        .col("idx", array::step::<Int32Type>())
        .into_ram_dataset_with_params(
            FragmentCount::from(32),
            FragmentRowCount::from(10),
            Some(WriteParams {
                max_rows_per_file: 10,
                enable_stable_row_ids: stable_row_ids,
                data_storage_version: Some(LanceFileVersion::Stable),
                ..Default::default()
            }),
        )
        .await?;
    let offset = if with_deletions {
        dataset.delete("idx % 10 = 0").await?;
        25 * 9
    } else {
        25 * 10
    };

    let candidate_fragments = dataset.fragments().len();
    let mut scan = dataset.scan();
    scan.limit(Some(3), Some(offset))?;
    let plan = scan.create_plan().await?;
    let filtered = find_filtered_read(plan.as_ref()).expect("filtered read");
    let planned_fragments = filtered
        .options()
        .fragments
        .as_ref()
        .expect("pruned fragments")
        .len();

    assert_eq!(candidate_fragments, 32);
    assert_eq!(planned_fragments, 1);
    assert_scan_slice_matches(&dataset, None, offset as usize, 3).await?;
    Ok(())
}

#[tokio::test]
async fn test_stable_row_id_limit_pushdown_after_update() -> Result<()> {
    let dataset = lance_datagen::gen_batch()
        .col("idx", array::step::<Int32Type>())
        .into_ram_dataset_with_params(
            FragmentCount::from(3),
            FragmentRowCount::from(10),
            Some(WriteParams {
                max_rows_per_file: 10,
                enable_stable_row_ids: true,
                data_storage_version: Some(LanceFileVersion::Stable),
                ..Default::default()
            }),
        )
        .await?;
    let dataset = crate::dataset::UpdateBuilder::new(Arc::new(dataset))
        .update_where("idx IN (1, 11, 21)")?
        .set("idx", "idx + 1000")?
        .build()?
        .execute()
        .await?
        .new_dataset;
    let mut dataset = Arc::try_unwrap(dataset).unwrap_or_else(|dataset| dataset.as_ref().clone());

    for (offset, limit) in [(0, 5), (8, 8), (18, 8), (27, 3)] {
        assert_scan_slice_matches(&dataset, None, offset, limit).await?;
    }

    compact_files(&mut dataset, CompactionOptions::default(), None).await?;
    for (offset, limit) in [(0, 5), (8, 8), (18, 8), (27, 3)] {
        assert_scan_slice_matches(&dataset, None, offset, limit).await?;
    }

    Ok(())
}

#[tokio::test]
async fn test_limit_with_scalar_index_and_refine_filter() {
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        ArrowField::new("topic", DataType::Int32, false),
        ArrowField::new("is_night", DataType::Int32, false),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from_iter_values(0..20)),
            Arc::new(Int32Array::from_iter_values(std::iter::repeat_n(1, 20))),
            Arc::new(Int32Array::from_iter_values(
                (0..20).map(|i| if i < 10 { 0 } else { 1 }),
            )),
        ],
    )
    .unwrap();
    let reader = RecordBatchIterator::new(vec![Ok(batch)], schema.clone());
    let mut dataset = Dataset::write(reader, "memory://", None).await.unwrap();
    dataset
        .create_index(
            &["topic"],
            IndexType::BTree,
            None,
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();

    let actual = dataset
        .scan()
        .filter("topic = 1 AND is_night = 1")
        .unwrap()
        .limit(Some(10), None)
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();

    assert_eq!(actual.num_rows(), 10);
    let ids = actual
        .column_by_name("id")
        .unwrap()
        .as_primitive::<Int32Type>()
        .values();
    assert_eq!(ids, &(10..20).collect::<Vec<_>>());
}

#[test_log::test(tokio::test)]
async fn test_limit_cancel() {
    // If there is a filter and a limit and we can't use the index to satisfy
    // the filter, then we have to read until we have enough matching rows and
    // then cancel the scan.
    //
    // This test regresses the case where we fail to cancel the scan for whatever
    // reason.

    // Make the store slow so that if we don't cancel the scan, it will take a loooong time.
    let throttled = Arc::new(ThrottledStoreWrapper {
        config: DelayConfig {
            wait_get_per_call: Duration::from_millis(100),
            ..Default::default()
        },
    });
    let write_params = WriteParams {
        store_params: Some(StorageParams {
            backend_wrappers: vec![throttled.clone()],
            ..Default::default()
        }),
        max_rows_per_file: 1,
        ..Default::default()
    };

    // Make a dataset with lots of tiny fragments, that will make it more obvious if we fail to cancel the scan.
    let dataset = gen_batch()
        .col("i", array::step::<Int32Type>().with_random_nulls(0.1))
        .into_ram_dataset_with_params(
            FragmentCount::from(2000),
            FragmentRowCount::from(1),
            Some(write_params),
        )
        .await
        .unwrap();

    let mut scan = dataset.scan();
    scan.filter("i IS NOT NULL").unwrap();
    scan.limit(Some(10), None).unwrap();

    let start = Instant::now();
    scan.try_into_stream()
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    let duration = start.elapsed();

    // This test is a timing test, which is unfortunate, as it may be flaky.  I'm hoping
    // we have enough wiggle room here.  The failure case is 30s on my machine and the pass
    // case is a few hundred milliseconds.
    assert!(duration < Duration::from_secs(3));
}

// More rows than one batch, so the row count alone does not keep the
// optimizer from splitting the read across partitions.
async fn scan_order_dataset() -> Dataset {
    gen_batch()
        .col("idx", array::step::<Int32Type>())
        .col(
            "grp",
            array::cycle::<Int32Type>((0..12_288).map(|idx| idx / 1_000).collect()),
        )
        .into_ram_dataset(FragmentCount::from(3), FragmentRowCount::from(4_096))
        .await
        .unwrap()
}

#[rstest]
#[case::computed_column(None, &[], &[], false)]
// Row 1 of fragments 2, 1 and 0
#[case::take_with_filter(
    Some("_rowid IN (8589934593, 4294967297, 1) AND idx >= 0"),
    &[],
    &[],
    false
)]
#[case::sort_column_projected_away(None, &["idx"], &[], false)]
// The sorted partitions are merged back in order, so they may run in parallel.
#[case::sort_column_kept(None, &["idx"], &[("idx", "idx")], true)]
#[case::sort_key_partly_projected(None, &["grp", "idx"], &[("grp", "grp")], false)]
// `idx > 0` keeps an ordering on its second column, but a weaker one than `idx`.
#[case::sort_key_weakened(
    None,
    &["grp", "idx"],
    &[("grp", "grp"), ("flag", "idx > 0")],
    false
)]
#[tokio::test(flavor = "multi_thread")]
async fn test_scan_order_survives_parallelism(
    #[case] filter: Option<&str>,
    #[case] descending_by: &[&str],
    #[case] extra_columns: &[(&str, &str)],
    #[case] round_robin: bool,
) {
    let dataset = scan_order_dataset().await;
    let mut scan = dataset.scan();
    scan.target_parallelism(8);
    let mut columns = vec![("foo", "idx * 2")];
    columns.extend_from_slice(extra_columns);
    scan.project_with_transform(&columns).unwrap();
    if let Some(filter) = filter {
        scan.filter(filter).unwrap();
    }
    if !descending_by.is_empty() {
        let ordering = descending_by
            .iter()
            .map(|column| ColumnOrdering::desc_nulls_first(column.to_string()))
            .collect();
        scan.order_by(Some(ordering)).unwrap();
    }

    let plan = scan.explain_plan(false).await.unwrap();
    assert_eq!(plan.contains("RoundRobinBatch"), round_robin, "{plan}");
    // The plan merges its own partitions back in order.
    assert_eq!(
        plan.contains("SortPreservingMergeExec"),
        round_robin,
        "{plan}"
    );
    let mut expected = match filter {
        Some(_) => vec![1, 4_097, 8_193],
        None => (0..12_288).collect::<Vec<i32>>(),
    };
    if !descending_by.is_empty() {
        expected.reverse();
    }
    let expected = expected.iter().map(|idx| idx * 2).collect::<Vec<_>>();
    let batch = scan.try_into_batch().await.unwrap();
    assert_eq!(
        batch["foo"].as_primitive::<Int32Type>().values(),
        expected.as_slice()
    );
    let prefix: Vec<_> = scan
        .try_into_stream_with_output_limit(Some(2))
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    assert_eq!(
        concat_batches(&batch.schema(), &prefix).unwrap(),
        batch.slice(0, 2)
    );
}

#[tokio::test]
async fn test_unordered_scan_keeps_parallelism() {
    let dataset = scan_order_dataset().await;
    let mut scan = dataset.scan();
    scan.target_parallelism(8);
    scan.scan_in_order(false);
    scan.project_with_transform(&[("foo", "idx * 2")]).unwrap();

    let plan = scan.explain_plan(false).await.unwrap();
    assert!(plan.contains("RoundRobinBatch"), "{plan}");
    let batch = scan.try_into_batch().await.unwrap();
    let mut values = batch["foo"].as_primitive::<Int32Type>().values().to_vec();
    values.sort_unstable();
    assert_eq!(values, (0..12_288).map(|idx| idx * 2).collect::<Vec<_>>());

    let prefix: Vec<_> = scan
        .try_into_stream_with_output_limit(Some(2))
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    let prefix = concat_batches(&batch.schema(), &prefix).unwrap();
    assert_eq!(prefix.num_rows(), 2);
    assert!(
        prefix["foo"]
            .as_primitive::<Int32Type>()
            .values()
            .iter()
            .all(|v| values.binary_search(v).is_ok())
    );
}

#[rstest]
#[tokio::test]
async fn test_ann_prefilter(
    #[values(LanceFileVersion::Legacy, LanceFileVersion::Stable)]
    data_storage_version: LanceFileVersion,
    #[values(false, true)] stable_row_ids: bool,
    #[values(ApproxMode::Normal, ApproxMode::Fast)] approx_mode: ApproxMode,
    #[values(
        VectorIndexParams::ivf_pq(2, 4, 2, MetricType::L2, 2),
        VectorIndexParams::ivf_hnsw(
            MetricType::L2,
            IvfBuildParams::new(2),
            HnswBuildParams::default()
                .max_level(2)
                .num_edges(4)
                .ef_construction(16)
        ),
        VectorIndexParams::with_ivf_hnsw_pq_params(
            MetricType::L2,
            IvfBuildParams {
                num_partitions: Some(2),
                max_iters: 2,
                sample_rate: 2,
                ..Default::default()
            },
            HnswBuildParams::default()
                .max_level(2)
                .num_edges(4)
                .ef_construction(16),
            PQBuildParams {
                num_sub_vectors: 2,
                num_bits: 4,
                max_iters: 2,
                sample_rate: 2,
                ..Default::default()
            }
        ),
        VectorIndexParams::with_ivf_hnsw_sq_params(
            MetricType::L2,
            IvfBuildParams::new(2),
            HnswBuildParams::default()
                .max_level(2)
                .num_edges(4)
                .ef_construction(16),
            SQBuildParams::default()
        )
    )]
    index_params: VectorIndexParams,
) {
    use lance_arrow::{FixedSizeListArrayExt, fixed_size_list_type};

    let test_dir = TempStrDir::default();
    let test_uri = &test_dir;

    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("filterable", DataType::Int32, true),
        ArrowField::new("vector", fixed_size_list_type(2, DataType::Float32), true),
    ]));

    let vector_values = Float32Array::from_iter_values((0..64).map(|x| x as f32));

    let batches = vec![
        RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from_iter_values(0..32)),
                Arc::new(FixedSizeListArray::try_new_from_values(vector_values, 2).unwrap()),
            ],
        )
        .unwrap(),
    ];

    let write_params = WriteParams {
        data_storage_version: Some(data_storage_version),
        max_rows_per_file: 16, // At least two files to make sure stable row ids make a difference
        enable_stable_row_ids: stable_row_ids,
        ..Default::default()
    };
    let batches = RecordBatchIterator::new(batches.into_iter().map(Ok), schema.clone());
    let mut dataset = Dataset::write(batches, test_uri, Some(write_params))
        .await
        .unwrap();

    dataset
        .create_index(&["vector"], IndexType::Vector, None, &index_params, false)
        .await
        .unwrap();

    let query_key = Arc::new(Float32Array::from_iter_values((0..2).map(|x| x as f32)));
    let mut scan = dataset.scan();
    scan.filter("filterable > 5").unwrap();
    scan.nearest("vector", query_key.as_ref(), 1).unwrap();
    scan.minimum_nprobes(2);
    scan.ef(16);
    scan.approx_mode(approx_mode);
    scan.with_row_id();

    let batches = scan
        .try_into_stream()
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();

    assert_eq!(batches.len(), 0);

    scan.prefilter(true);

    let batches = scan
        .try_into_stream()
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    assert_eq!(batches.len(), 1);

    let first_match = batches[0][ROW_ID].as_primitive::<UInt64Type>().values()[0];

    // HNSW+SQ is an approximate index; this test validates *prefiltering*, so
    // every row failing `filterable > 5` (row ids 0..=5) must be excluded.
    // HNSW recall is covered by dedicated vector-index tests elsewhere.
    assert!(
        first_match > 5,
        "prefilter not honored: returned row id {first_match} should satisfy `filterable > 5`"
    );
}

#[rstest]
#[tokio::test]
async fn test_filter_on_large_utf8(
    #[values(LanceFileVersion::Legacy, LanceFileVersion::Stable)]
    data_storage_version: LanceFileVersion,
) {
    let test_dir = TempStrDir::default();
    let test_uri = &test_dir;

    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "ls",
        DataType::LargeUtf8,
        true,
    )]));

    let batches = vec![
        RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(LargeStringArray::from_iter_values(
                (0..10).map(|v| format!("s-{}", v)),
            ))],
        )
        .unwrap(),
    ];

    let write_params = WriteParams {
        data_storage_version: Some(data_storage_version),
        ..Default::default()
    };
    let batches = RecordBatchIterator::new(batches.into_iter().map(Ok), schema.clone());
    Dataset::write(batches, test_uri, Some(write_params))
        .await
        .unwrap();

    let dataset = Dataset::open(test_uri).await.unwrap();
    let mut scan = dataset.scan();
    scan.filter("ls = 's-8'").unwrap();

    let batches = scan
        .try_into_stream()
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    let batch = &batches[0];

    let expected = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(LargeStringArray::from_iter_values(
            (8..9).map(|v| format!("s-{}", v)),
        ))],
    )
    .unwrap();

    assert_eq!(batch, &expected);
}

#[rstest]
#[tokio::test]
async fn test_filter_with_regex(
    #[values(LanceFileVersion::Legacy, LanceFileVersion::Stable)]
    data_storage_version: LanceFileVersion,
) {
    let test_dir = TempStrDir::default();
    let test_uri = &test_dir;

    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "ls",
        DataType::Utf8,
        true,
    )]));

    let batches = vec![
        RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(StringArray::from_iter_values(
                (0..20).map(|v| format!("s-{}", v)),
            ))],
        )
        .unwrap(),
    ];

    let write_params = WriteParams {
        data_storage_version: Some(data_storage_version),
        ..Default::default()
    };
    let batches = RecordBatchIterator::new(batches.into_iter().map(Ok), schema.clone());
    Dataset::write(batches, test_uri, Some(write_params))
        .await
        .unwrap();

    let dataset = Dataset::open(test_uri).await.unwrap();
    let mut scan = dataset.scan();
    scan.filter("regexp_match(ls, 's-1.')").unwrap();

    let stream = scan.try_into_stream().await.unwrap();
    let batches = stream.try_collect::<Vec<_>>().await.unwrap();
    let batch = &batches[0];

    let expected = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(StringArray::from_iter_values(
            (10..=19).map(|v| format!("s-{}", v)),
        ))],
    )
    .unwrap();

    assert_eq!(batch, &expected);
}

#[tokio::test]
async fn test_filter_proj_bug() {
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
        data_storage_version: Some(LanceFileVersion::Legacy),
        ..Default::default()
    };
    Dataset::write(batches, test_uri, Some(write_params))
        .await
        .unwrap();

    let dataset = Dataset::open(test_uri).await.unwrap();
    let batches = dataset
        .scan()
        .filter("struct.i >= 20")
        .unwrap()
        .try_into_stream()
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    let batch = concat_batches(&batches[0].schema(), &batches).unwrap();

    let expected_batch = concat_batches(&schema, &input_batches.as_slice()[1..]).unwrap();
    assert_eq!(batch, expected_batch);

    // different order
    let batches = dataset
        .scan()
        .filter("struct.o >= 'o-20'")
        .unwrap()
        .try_into_stream()
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    let batch = concat_batches(&batches[0].schema(), &batches).unwrap();
    assert_eq!(batch, expected_batch);

    // other reported bug with nested top level column access
    let batches = dataset
        .scan()
        .project(vec!["struct"].as_slice())
        .unwrap()
        .try_into_stream()
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    concat_batches(&batches[0].schema(), &batches).unwrap();
}

#[rstest]
#[tokio::test]
async fn test_ann_with_deletion(
    #[values(LanceFileVersion::Legacy, LanceFileVersion::Stable)]
    data_storage_version: LanceFileVersion,
    #[values(false, true)] stable_row_ids: bool,
) {
    const PARTITIONS: usize = 4;
    // A partition is trained only when the data can give it a codebook's
    // worth of vectors, so the fixture has to cover every partition it asks
    // for; the cached-entry count below counts per partition.
    const ROWS: usize = PARTITIONS * 256;

    let vec_params = vec![
        // TODO: re-enable diskann test when we can tune to get reproducible results.
        // VectorIndexParams::with_diskann_params(MetricType::L2, DiskANNParams::new(10, 1.5, 10)),
        VectorIndexParams::ivf_pq(PARTITIONS, 8, 2, MetricType::L2, 2),
    ];
    for params in vec_params {
        use lance_arrow::FixedSizeListArrayExt;

        let test_dir = TempStrDir::default();
        let test_uri = &test_dir;

        // make dataset
        let schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("i", DataType::Int32, true),
            ArrowField::new(
                "vec",
                DataType::FixedSizeList(
                    Arc::new(ArrowField::new("item", DataType::Float32, true)),
                    32,
                ),
                true,
            ),
        ]));

        // vectors are [1, 1, 1, ...] [2, 2, 2, ...]
        let vector_values: Float32Array = (0..32 * ROWS).map(|v| (v / 32) as f32 + 1.0).collect();
        let vectors = FixedSizeListArray::try_new_from_values(vector_values, 32).unwrap();

        let batches = vec![
            RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int32Array::from_iter_values(0..ROWS as i32)),
                    Arc::new(vectors.clone()),
                ],
            )
            .unwrap(),
        ];

        let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema.clone());
        let mut dataset = Dataset::write(
            reader,
            test_uri,
            Some(WriteParams {
                data_storage_version: Some(data_storage_version),
                enable_stable_row_ids: stable_row_ids,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        assert_eq!(dataset.index_cache_entry_count().await, 0);
        dataset
            .create_index(
                &["vec"],
                IndexType::Vector,
                Some("idx".to_string()),
                &params,
                true,
            )
            .await
            .unwrap();

        let mut scan = dataset.scan();
        // closest be i = 0..5
        let key: Float32Array = (0..32).map(|_v| 1.0_f32).collect();
        scan.nearest("vec", &key, 5).unwrap();
        scan.refine(100);
        scan.minimum_nprobes(100);

        assert_eq!(
            dataset.index_cache_entry_count().await,
            4, // Raw metadata and query listings at versions 1 and 2.
        );
        // Load the row-id lookup explicitly so cache counts are independent of
        // which scan path resolves stable row ids.
        get_row_id_index(&dataset).await.unwrap();
        let results = scan
            .try_into_stream()
            .await
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();

        let occupancy = dataset
            .session()
            .cache_diagnostics_by_type(CacheSnapshotMode::Refreshed)
            .await
            .index
            .by_type
            .unwrap()
            .occupancy
            .unwrap();
        let row_id_entries: Vec<_> = occupancy
            .types
            .iter()
            .filter(|entry| {
                matches!(
                    entry.type_name.as_str(),
                    "RowIdIndex" | "PreparedRowIdFragment" | "MergedRowIdGroup"
                )
            })
            .map(|entry| (entry.type_name.as_str(), entry.num_entries))
            .collect();
        // Explicit complete-index loading and demand fragment lookups each
        // own the allocations charged under their cache type.
        assert_eq!(
            row_id_entries,
            if stable_row_ids {
                vec![("RowIdIndex", 1)]
            } else {
                vec![]
            }
        );
        assert_eq!(
            dataset.index_cache_entry_count().await,
            // The vector index, its partitions and the segment ownership mask,
            // plus versioned raw metadata and query listings, and the separately
            // checked row-ID entries.
            6 + 2 * dataset.versions().await.unwrap().len()
                + row_id_entries.iter().map(|(_, count)| count).sum::<u64>() as usize
        );
        assert_eq!(results.len(), 1);
        let batch = &results[0];

        let expected_i = BTreeSet::from_iter(vec![0, 1, 2, 3, 4]);
        let column_i = batch.column_by_name("i").unwrap();
        let actual_i: BTreeSet<i32> = as_primitive_array::<Int32Type>(column_i.as_ref())
            .values()
            .iter()
            .copied()
            .collect();
        assert_eq!(expected_i, actual_i);

        // DELETE top result and search again

        dataset.delete("i = 1").await.unwrap();
        let mut scan = dataset.scan();
        scan.nearest("vec", &key, 5).unwrap();
        scan.refine(100);
        scan.minimum_nprobes(100);

        let results = scan
            .try_into_stream()
            .await
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();

        assert_eq!(results.len(), 1);
        let batch = &results[0];

        // i=1 was deleted, and 5 is the next best, the reset shouldn't change
        let expected_i = BTreeSet::from_iter(vec![0, 2, 3, 4, 5]);
        let column_i = batch.column_by_name("i").unwrap();
        let actual_i: BTreeSet<i32> = as_primitive_array::<Int32Type>(column_i.as_ref())
            .values()
            .iter()
            .copied()
            .collect();
        assert_eq!(expected_i, actual_i);

        // Add a second fragment and test the case where there are no deletion
        // files but there are missing fragments.
        let batches = vec![
            RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int32Array::from_iter_values(ROWS as i32..2 * ROWS as i32)),
                    Arc::new(vectors),
                ],
            )
            .unwrap(),
        ];

        let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema.clone());
        let mut dataset = Dataset::write(
            reader,
            test_uri,
            Some(WriteParams {
                mode: WriteMode::Append,
                data_storage_version: Some(data_storage_version),
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        dataset
            .create_index(
                &["vec"],
                IndexType::Vector,
                Some("idx".to_string()),
                &params,
                true,
            )
            .await
            .unwrap();

        dataset.delete(&format!("i < {ROWS}")).await.unwrap();

        let mut scan = dataset.scan();
        scan.nearest("vec", &key, 5).unwrap();
        scan.refine(100);
        scan.minimum_nprobes(100);

        let results = scan
            .try_into_stream()
            .await
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();

        assert_eq!(results.len(), 1);
        let batch = &results[0];

        // It should not pick up any results from the first fragment
        let first = ROWS as i32;
        let expected_i =
            BTreeSet::from_iter(vec![first, first + 1, first + 2, first + 3, first + 4]);
        let column_i = batch.column_by_name("i").unwrap();
        let actual_i: BTreeSet<i32> = as_primitive_array::<Int32Type>(column_i.as_ref())
            .values()
            .iter()
            .copied()
            .collect();
        assert_eq!(expected_i, actual_i);
    }
}

#[tokio::test]
async fn test_projection_order() {
    let vec_params = VectorIndexParams::ivf_pq(4, 8, 2, MetricType::L2, 2);
    let mut data = gen_batch()
        .col("vec", array::rand_vec::<Float32Type>(Dimension::from(4)))
        .col("text", array::rand_utf8(ByteCount::from(10), false))
        .into_ram_dataset(FragmentCount::from(3), FragmentRowCount::from(100))
        .await
        .unwrap();
    data.create_index(&["vec"], IndexType::Vector, None, &vec_params, true)
        .await
        .unwrap();

    let mut scan = data.scan();
    scan.nearest("vec", &Float32Array::from(vec![1.0, 1.0, 1.0, 1.0]), 5)
        .unwrap();
    scan.with_row_id().project(&["text"]).unwrap();

    let results = scan
        .try_into_stream()
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();

    assert_eq!(
        results[0].schema().field_names(),
        vec!["text", "_distance", "_rowid"]
    );
}

#[rstest]
#[tokio::test]
async fn test_count_rows_with_filter(
    #[values(LanceFileVersion::Legacy, LanceFileVersion::Stable)]
    data_storage_version: LanceFileVersion,
) {
    let test_dir = TempStrDir::default();
    let test_uri = &test_dir;
    let mut data_gen = BatchGenerator::new().col(Box::new(
        IncrementingInt32::new().named("Filter_me".to_owned()),
    ));
    Dataset::write(
        data_gen.batch(32),
        test_uri,
        Some(WriteParams {
            data_storage_version: Some(data_storage_version),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let dataset = Dataset::open(test_uri).await.unwrap();
    assert_eq!(32, dataset.count_rows(None).await.unwrap());
    assert_eq!(
        16,
        dataset
            .count_rows(Some("`Filter_me` > 15".to_string()))
            .await
            .unwrap()
    );
}

#[rstest]
#[tokio::test]
async fn test_dynamic_projection(
    #[values(LanceFileVersion::Legacy, LanceFileVersion::Stable)]
    data_storage_version: LanceFileVersion,
) {
    let test_dir = TempStrDir::default();
    let test_uri = &test_dir;
    let mut data_gen =
        BatchGenerator::new().col(Box::new(IncrementingInt32::new().named("i".to_owned())));
    Dataset::write(
        data_gen.batch(32),
        test_uri,
        Some(WriteParams {
            data_storage_version: Some(data_storage_version),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let dataset = Dataset::open(test_uri).await.unwrap();
    assert_eq!(dataset.count_rows(None).await.unwrap(), 32);

    let mut scanner = dataset.scan();

    let scan_res = scanner
        .project_with_transform(&[("bool", "i > 15")])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();

    assert_eq!(1, scan_res.num_columns());

    let bool_col = scan_res
        .column_by_name("bool")
        .expect("bool column should exist");
    let bool_arr = bool_col.as_boolean();
    for i in 0..32 {
        if i > 15 {
            assert!(bool_arr.value(i));
        } else {
            assert!(!bool_arr.value(i));
        }
    }
}

#[rstest]
#[tokio::test]
async fn test_column_casting_function(
    #[values(LanceFileVersion::Legacy, LanceFileVersion::Stable)]
    data_storage_version: LanceFileVersion,
) {
    let test_dir = TempStrDir::default();
    let test_uri = &test_dir;
    let mut data_gen =
        BatchGenerator::new().col(Box::new(RandomVector::new().named("vec".to_owned())));
    Dataset::write(
        data_gen.batch(32),
        test_uri,
        Some(WriteParams {
            data_storage_version: Some(data_storage_version),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let dataset = Dataset::open(test_uri).await.unwrap();
    assert_eq!(dataset.count_rows(None).await.unwrap(), 32);

    let mut scanner = dataset.scan();

    let scan_res = scanner
        .project_with_transform(&[("f16", "_cast_list_f16(vec)")])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();

    assert_eq!(1, scan_res.num_columns());
    assert_eq!(32, scan_res.num_rows());
    assert_eq!("f16", scan_res.schema().field(0).name());

    let mut scanner = dataset.scan();
    let scan_res_original = scanner
        .project(&["vec"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();

    let f32_col: &Float32Array = scan_res_original
        .column_by_name("vec")
        .unwrap()
        .as_fixed_size_list()
        .values()
        .as_primitive();
    let f16_col: &Float16Array = scan_res
        .column_by_name("f16")
        .unwrap()
        .as_fixed_size_list()
        .values()
        .as_primitive();

    for (f32_val, f16_val) in f32_col.iter().zip(f16_col.iter()) {
        let f32_val = f32_val.unwrap();
        let f16_val = f16_val.unwrap();
        assert_eq!(f16::from_f32(f32_val), f16_val);
    }
}

#[tokio::test]
async fn test_ivf_pq_query_parallelism_returns_same_results() {
    let mut test_ds = TestVectorDataset::new(LanceFileVersion::Stable, false)
        .await
        .unwrap();
    test_ds.make_vector_index().await.unwrap();

    let query_vector = Float32Array::from(vec![0.0; 32]);

    let mut sequential = test_ds.dataset.scan();
    sequential.nearest("vec", &query_vector, 50).unwrap();
    let sequential_results = sequential.try_into_batch().await.unwrap();

    let mut parallel = test_ds.dataset.scan();
    parallel
        .nearest("vec", &query_vector, 50)
        .unwrap()
        .query_parallelism(4);
    let parallel_results = parallel.try_into_batch().await.unwrap();

    assert_eq!(sequential_results, parallel_results);
}

#[tokio::test]
async fn test_fts_fast_search_excludes_unindexed_rows() {
    let mut test_ds = TestVectorDataset::new(LanceFileVersion::Stable, false)
        .await
        .unwrap();
    test_ds.make_fts_index().await.unwrap();
    // Append rows after index build so they stay unindexed.
    test_ds.append_data_with_range(10, 20).await.unwrap();

    let mut scanner = test_ds.dataset.scan();
    scanner
        .full_text_search(FullTextSearchQuery::new_query(
            MatchQuery::new("15".to_owned())
                .with_column(Some("s".to_owned()))
                .into(),
        ))
        .unwrap();
    let normal_rows = scanner.try_into_batch().await.unwrap().num_rows();

    let mut scanner = test_ds.dataset.scan();
    scanner
        .full_text_search(FullTextSearchQuery::new_query(
            MatchQuery::new("15".to_owned())
                .with_column(Some("s".to_owned()))
                .into(),
        ))
        .unwrap()
        .fast_search();
    let fast_rows = scanner.try_into_batch().await.unwrap().num_rows();

    assert_eq!(normal_rows, 2);
    assert_eq!(fast_rows, 1);
}

#[test_log::test(test)]
fn test_scan_finishes_all_tasks() {
    // Need to use multi-threaded runtime otherwise tasks don't run unless someone is polling somewhere
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_time()
        .build()
        .unwrap();

    runtime.block_on(async move {
        let ds = lance_datagen::gen_batch()
            .col("id", lance_datagen::array::step::<Int32Type>())
            .into_ram_dataset(FragmentCount::from(1000), FragmentRowCount::from(10))
            .await
            .unwrap();

        // This scan with has a small I/O buffer size and batch size to mimic a real-world situation
        // that required a lot of data.  Many fragments will be scheduled at low priority and the data
        // buffer will fill up with data reads.  When the scan is abandoned, the tasks to read the fragment
        // metadata were left behind and would never finish because the data was never decoded to drain the
        // backpressure queue.
        //
        // The fix (that this test verifies) is to ensure we close the I/O scheduler when the scan is abandoned.
        let mut stream = ds
            .scan()
            .fragment_readahead(1000)
            .batch_size(1)
            .io_buffer_size(1)
            .batch_readahead(1)
            .try_into_stream()
            .await
            .unwrap();
        stream.next().await.unwrap().unwrap();
    });

    let start = Instant::now();
    while start.elapsed() < Duration::from_secs(10) {
        if runtime.handle().metrics().num_alive_tasks() == 0 {
            break;
        }
        std::thread::sleep(Duration::from_millis(100));
    }

    assert!(
        runtime.handle().metrics().num_alive_tasks() == 0,
        "Tasks should have finished within 10 seconds but there are still {} tasks running",
        runtime.handle().metrics().num_alive_tasks()
    );
}

#[tokio::test]
async fn test_io_buffer_size_explicit_propagated() {
    // Sanity check: an explicit .io_buffer_size(N) call must reach the
    // FilteredReadExec options unchanged, and the absence of one must leave
    // io_buffer_size_bytes as None so FilteredReadExec can pick its own
    // fallback (env var or max_bandwidth).
    let data = lance_datagen::gen_batch()
        .col("x", lance_datagen::array::step::<Int32Type>())
        .into_reader_rows(RowCount::from(8), BatchCount::from(1));
    let dataset = Dataset::write(data, "memory://test_io_buffer_explicit", None)
        .await
        .unwrap();

    let plan = dataset.scan().create_plan().await.unwrap();
    let filtered =
        find_filtered_read(plan.as_ref()).expect("expected a FilteredReadExec in the scan plan");
    assert_eq!(filtered.options().io_buffer_size_bytes, None);

    let mut scanner = dataset.scan();
    scanner.io_buffer_size(7777);
    let plan = scanner.create_plan().await.unwrap();
    let filtered =
        find_filtered_read(plan.as_ref()).expect("expected a FilteredReadExec in the scan plan");
    assert_eq!(filtered.options().io_buffer_size_bytes, Some(7777));
}

#[tokio::test]
async fn test_materialization_readahead_bytes_propagated() {
    let data = lance_datagen::gen_batch()
        .col("x", lance_datagen::array::step::<Int32Type>())
        .into_reader_rows(RowCount::from(8), BatchCount::from(1));
    let dataset = Dataset::write(data, "memory://test_materialization_readahead_bytes", None)
        .await
        .unwrap();

    let mut scanner = dataset.scan();
    scanner.materialization_readahead_bytes(7777);
    let plan = scanner.create_plan().await.unwrap();
    let filtered =
        find_filtered_read(plan.as_ref()).expect("expected a FilteredReadExec in the scan plan");
    assert_eq!(
        filtered.options().materialization_readahead_bytes,
        Some(7777)
    );
}

#[tokio::test]
async fn test_zero_materialization_readahead_bytes_rejected() {
    let data = lance_datagen::gen_batch()
        .col("x", lance_datagen::array::step::<Int32Type>())
        .into_reader_rows(RowCount::from(8), BatchCount::from(1));
    let dataset = Dataset::write(data, "memory://test_zero_materialization_budget", None)
        .await
        .unwrap();
    let mut scanner = dataset.scan();
    scanner.materialization_readahead_bytes(0);
    let err = scanner.create_plan().await.unwrap_err();
    assert!(
        err.to_string()
            .contains("materialization_readahead_bytes must be greater than 0")
    );
}

#[tokio::test]
async fn test_batch_readahead_bounds_decode_concurrency() {
    let data = lance_datagen::gen_batch()
        .col("x", lance_datagen::array::step::<Int32Type>())
        .into_reader_rows(RowCount::from(8), BatchCount::from(1));
    let dataset = Dataset::write(data, "memory://test_batch_readahead_concurrency", None)
        .await
        .unwrap();

    // Default: threading mode falls back to get_num_compute_intensive_cpus().
    let plan = dataset.scan().create_plan().await.unwrap();
    let filtered =
        find_filtered_read(plan.as_ref()).expect("expected a FilteredReadExec in the scan plan");
    assert_eq!(
        filtered.options().threading_mode,
        FilteredReadThreadingMode::OnePartitionMultipleThreads(get_num_compute_intensive_cpus()),
    );

    // Explicit batch_readahead(N) bounds the decode fan-out to N.
    let mut scanner = dataset.scan();
    scanner.batch_readahead(3);
    let plan = scanner.create_plan().await.unwrap();
    let filtered =
        find_filtered_read(plan.as_ref()).expect("expected a FilteredReadExec in the scan plan");
    assert_eq!(
        filtered.options().threading_mode,
        FilteredReadThreadingMode::OnePartitionMultipleThreads(3),
    );

    let mut scanner = dataset.scan();
    scanner.batch_readahead(0);
    let Err(Error::InvalidInput { source, .. }) = scanner.create_plan().await else {
        panic!("expected batch_readahead=0 to be rejected");
    };
    assert!(
        source
            .to_string()
            .contains("batch_readahead must be greater than 0")
    );
}

#[rstest]
#[case::derived_column("double_y > 10", vec![12])]
#[case::inline_equivalent("y * 2 > 10", vec![12])]
#[case::conjunction("y > 1 AND double_y > 10", vec![12])]
#[case::disjunction("y > 100 OR double_y > 10", vec![12])]
#[case::negation("NOT (double_y <= 10)", vec![12])]
#[case::less_than("double_y < 5", vec![2])]
#[case::scalar_function("abs(double_y) > 10", vec![12])]
#[case::nested_function("abs(double_y) + 1 > 11", vec![12])]
#[tokio::test]
async fn test_filter_on_derived_projection_column(
    #[case] predicate: &str,
    #[case] expected: Vec<i32>,
) {
    let batch = arrow_array::record_batch!(("y", Int32, [1, 5, 6])).unwrap();
    let schema = batch.schema();
    let dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        "memory://",
        None,
    )
    .await
    .unwrap();

    let result = dataset
        .scan()
        .project_with_transform(&[("double_y", "y * 2")])
        .unwrap()
        .filter(predicate)
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();

    assert_eq!(
        result["double_y"].as_primitive::<Int32Type>().values(),
        expected.as_slice(),
        "predicate: {predicate}"
    );
}

#[tokio::test]
async fn test_filter_on_derived_column_with_nulls_and_multiple_fragments() {
    let batch =
        arrow_array::record_batch!(("y", Int32, [Some(1), None, Some(5), Some(6), None, Some(7)]))
            .unwrap();
    let schema = batch.schema();
    let dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let result = dataset
        .scan()
        .project_with_transform(&[("double_y", "y * 2")])
        .unwrap()
        .filter("double_y > 10")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();

    let expected = vec![12, 14];
    assert_eq!(
        result["double_y"].as_primitive::<Int32Type>().values(),
        expected.as_slice()
    );
}

#[tokio::test]
async fn test_filter_on_complex_derived_expression() {
    let batch =
        arrow_array::record_batch!(("a", Int32, [1, 5, 6]), ("b", Int32, [10, 20, 30])).unwrap();
    let schema = batch.schema();
    let dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        "memory://",
        None,
    )
    .await
    .unwrap();

    let result = dataset
        .scan()
        .project_with_transform(&[("total", "a + b"), ("magnitude", "abs(a - 10)")])
        .unwrap()
        .filter("total > 20 AND magnitude > 4")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();

    let expected = vec![25];
    assert_eq!(
        result["total"].as_primitive::<Int32Type>().values(),
        expected.as_slice()
    );
}

#[tokio::test]
async fn test_filter_on_derived_column_with_limit() {
    let batch = arrow_array::record_batch!(("y", Int32, [1, 5, 6, 7, 8])).unwrap();
    let schema = batch.schema();
    let dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        "memory://",
        None,
    )
    .await
    .unwrap();

    let result = dataset
        .scan()
        .project_with_transform(&[("double_y", "y * 2")])
        .unwrap()
        .filter("double_y > 10")
        .unwrap()
        .limit(Some(2), None)
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();

    let expected = vec![12, 14];
    assert_eq!(
        result["double_y"].as_primitive::<Int32Type>().values(),
        expected.as_slice()
    );
}

#[tokio::test]
async fn test_filter_on_unknown_column_is_still_rejected() {
    let batch = arrow_array::record_batch!(("y", Int32, [1, 5, 6])).unwrap();
    let schema = batch.schema();
    let dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        "memory://",
        None,
    )
    .await
    .unwrap();

    let error = dataset
        .scan()
        .project_with_transform(&[("double_y", "y * 2")])
        .unwrap()
        .filter("missing_column > 10")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap_err();

    assert!(
        matches!(error, lance_core::Error::InvalidInput { .. }),
        "{error}"
    );
    assert!(error.to_string().contains("missing_column"), "{error}");
}

#[tokio::test]
async fn test_filter_on_decimal_derived_alias() {
    let prices = arrow_array::Decimal128Array::from(vec![Some(1055_i128), Some(2000_i128)])
        .with_precision_and_scale(15, 2)
        .unwrap();
    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "price",
        DataType::Decimal128(15, 2),
        true,
    )]));
    let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(prices)]).unwrap();
    let dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        "memory://",
        None,
    )
    .await
    .unwrap();

    let result = dataset
        .scan()
        .project_with_transform(&[("p", "price")])
        .unwrap()
        .filter("p = 10.55")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();

    assert_eq!(result.num_rows(), 1);
    assert_eq!(
        result["p"]
            .as_primitive::<arrow_array::types::Decimal128Type>()
            .values(),
        &[1055]
    );
}

#[tokio::test]
async fn test_derived_column_filter_on_wide_schema() {
    let columns: Vec<(String, ArrayRef)> = (0..64)
        .map(|i| {
            (
                format!("c{i}"),
                Arc::new(Int32Array::from(vec![1, 2, 3])) as ArrayRef,
            )
        })
        .collect();
    let batch = RecordBatch::try_from_iter(columns).unwrap();
    let schema = batch.schema();
    let dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        "memory://",
        None,
    )
    .await
    .unwrap();

    let full_scan = dataset.scan().try_into_batch().await.unwrap();
    assert_eq!(full_scan.num_columns(), 64);

    let without_filter = dataset
        .scan()
        .project_with_transform(&[("double_c0", "c0 * 2")])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(
        without_filter["double_c0"]
            .as_primitive::<Int32Type>()
            .values(),
        &[2, 4, 6]
    );

    let with_filter = dataset
        .scan()
        .project_with_transform(&[("double_c0", "c0 * 2")])
        .unwrap()
        .filter("double_c0 > 4")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(
        with_filter["double_c0"]
            .as_primitive::<Int32Type>()
            .values(),
        &[6]
    );
}

#[rstest]
#[case::greater_than("_rowoffset > 2", vec![40, 50])]
#[case::less_than("_rowoffset < 2", vec![10, 20])]
#[case::not_equal("_rowoffset <> 2", vec![10, 20, 40, 50])]
#[case::not_in("_rowoffset NOT IN (0, 1, 2)", vec![40, 50])]
#[case::conjunction("x > 20 AND _rowoffset > 2", vec![40, 50])]
#[case::disjunction("x < 20 OR _rowoffset > 3", vec![10, 50])]
#[case::negation("NOT (_rowoffset <= 2)", vec![40, 50])]
#[case::in_list_unchanged("_rowoffset IN (1, 3)", vec![20, 40])]
#[case::in_list_with_conjunction("x > 20 AND _rowoffset IN (1, 3)", vec![40])]
#[case::mixed_with_takeable_conjunct("_rowoffset IN (1, 3) AND _rowoffset > 2", vec![40])]
#[case::mixed_two_rowoffset_predicates("_rowoffset > 2 AND _rowoffset IN (3, 4)", vec![40, 50])]
#[tokio::test]
async fn test_filter_on_row_offset(#[case] predicate: &str, #[case] expected: Vec<i32>) {
    let batch = arrow_array::record_batch!(("x", Int32, [10, 20, 30, 40, 50])).unwrap();
    let schema = batch.schema();
    let dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let result = dataset
        .scan()
        .filter(predicate)
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();

    assert_eq!(
        result["x"].as_primitive::<Int32Type>().values(),
        expected.as_slice(),
        "predicate: {predicate}"
    );
}

#[tokio::test]
async fn test_row_offset_filter_keeps_global_numbering() {
    let batch = arrow_array::record_batch!(("x", Int32, [10, 20, 30, 40, 50])).unwrap();
    let schema = batch.schema();
    let dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        "memory://",
        None,
    )
    .await
    .unwrap();

    let result = dataset
        .scan()
        .filter("x > 20 AND _rowoffset > 2")
        .unwrap()
        .project_with_transform(&[("o", "_rowoffset")])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();

    assert_eq!(result["o"].as_primitive::<UInt64Type>().values(), &[3, 4]);
}

#[tokio::test]
async fn test_row_offset_filter_with_limit_and_offset() {
    let batch = arrow_array::record_batch!(("x", Int32, [10, 20, 30, 40, 50])).unwrap();
    let schema = batch.schema();
    let dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        "memory://",
        None,
    )
    .await
    .unwrap();

    let result = dataset
        .scan()
        .filter("_rowoffset > 1")
        .unwrap()
        .limit(Some(2), Some(1))
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();

    assert_eq!(result["x"].as_primitive::<Int32Type>().values(), &[40, 50]);
}

#[tokio::test]
async fn test_row_offset_filter_with_deletions() {
    let batch = arrow_array::record_batch!(("x", Int32, [10, 20, 30, 40, 50, 60])).unwrap();
    let schema = batch.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset.delete("x = 20").await.unwrap();

    let result = dataset
        .scan()
        .filter("_rowoffset > 2")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();

    assert_eq!(result["x"].as_primitive::<Int32Type>().values(), &[50, 60]);
}

#[rstest]
#[case::disjunction("x > 40 OR _rowoffset < 1", vec![1, 5])]
#[case::negation("NOT (x > 20 AND _rowoffset > 1)", vec![1, 2])]
#[case::expression("x + CAST(_rowoffset AS INT) > 42", vec![4, 5])]
#[tokio::test]
async fn test_row_offset_filter_reads_unprojected_columns(
    #[case] predicate: &str,
    #[case] expected: Vec<i32>,
) {
    let batch = arrow_array::record_batch!(
        ("id", Int32, [1, 2, 3, 4, 5]),
        ("x", Int32, [10, 20, 30, 40, 50])
    )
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

    let mut scan = dataset.scan();
    scan.project(&["id"]).unwrap().filter(predicate).unwrap();
    let result = scan.try_into_batch().await.unwrap();
    assert_eq!(
        result["id"].as_primitive::<Int32Type>().values(),
        expected.as_slice(),
        "predicate: {predicate}"
    );

    let mut count = dataset.scan();
    count.filter(predicate).unwrap();
    assert_eq!(count.count_rows().await.unwrap(), expected.len() as u64);
}

#[tokio::test]
async fn test_row_offset_filter_precedes_ordered_limit() {
    let batch = arrow_array::record_batch!(("x", Int32, [10, 20, 30, 40, 50])).unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
        "memory://",
        None,
    )
    .await
    .unwrap();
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

    let mut scan = dataset.scan();
    scan.filter("x >= 10 AND _rowoffset > 2")
        .unwrap()
        .order_by(Some(vec![ColumnOrdering::asc_nulls_last("x".into())]))
        .unwrap()
        .limit(Some(2), None)
        .unwrap();

    let plan = scan.explain_plan(false).await.unwrap();
    assert!(!plan.contains("OrderedIndexScan"), "{plan}");

    let result = scan.try_into_batch().await.unwrap();
    assert_eq!(result["x"].as_primitive::<Int32Type>().values(), &[40, 50]);
}

#[tokio::test]
async fn test_row_offset_filter_rejects_vector_search() {
    let vectors = FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
        (0..5).map(|i| Some([Some(i as f32), Some(0.0)])),
        2,
    );
    let batch = RecordBatch::try_from_iter(vec![
        (
            "x",
            Arc::new(Int32Array::from(vec![10, 20, 30, 40, 50])) as ArrayRef,
        ),
        ("vec", Arc::new(vectors) as ArrayRef),
    ])
    .unwrap();
    let dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
        "memory://",
        None,
    )
    .await
    .unwrap();

    let mut scan = dataset.scan();
    scan.nearest("vec", &Float32Array::from(vec![0.0, 0.0]), 2)
        .unwrap()
        .use_index(false)
        .prefilter(true)
        .filter("_rowoffset > 2")
        .unwrap();

    let error = scan.create_plan().await.unwrap_err();
    assert!(
        error.to_string().contains("cannot be combined with vector"),
        "{error}"
    );
}

#[rstest]
#[case::full_text("full_text")]
#[case::minhash("minhash")]
#[tokio::test]
async fn test_row_offset_filter_rejects_ranked_search(#[case] kind: &str) {
    let mut fixture = TestVectorDataset::new(LanceFileVersion::Stable, false)
        .await
        .unwrap();
    fixture.make_fts_index().await.unwrap();

    let mut scan = fixture.dataset.scan();
    scan.filter("_rowoffset > 2")
        .unwrap()
        .limit(Some(2), None)
        .unwrap();
    match kind {
        "full_text" => {
            scan.full_text_search(FullTextSearchQuery::new("s-1".into()))
                .unwrap();
        }
        "minhash" => {
            scan.minhash_search(MinHashQuery::new("s-1", "s")).unwrap();
        }
        _ => unreachable!(),
    }

    let error = scan.create_plan().await.unwrap_err();
    assert!(
        error.to_string().contains("cannot be combined with"),
        "{error}"
    );
}

#[rstest]
#[case::limit("_rowoffset > 2", Some(2), None, false, vec![40, 50])]
#[case::limit_and_offset("_rowoffset > 1", Some(2), Some(1), false, vec![40, 50])]
#[case::mixed_predicate("x > 20 AND _rowoffset > 2", Some(1), None, false, vec![40])]
#[case::offset_only("_rowoffset > 2", Some(1), Some(1), false, vec![50])]
#[case::multi_fragment("_rowoffset > 2", Some(2), None, true, vec![40, 50])]
#[tokio::test]
async fn test_row_offset_filter_applies_limit_after_filter(
    #[case] predicate: &str,
    #[case] limit: Option<i64>,
    #[case] offset: Option<i64>,
    #[case] multi_fragment: bool,
    #[case] expected: Vec<i32>,
) {
    let batch = arrow_array::record_batch!(("x", Int32, [10, 20, 30, 40, 50])).unwrap();
    let params = multi_fragment.then(|| WriteParams {
        max_rows_per_file: 2,
        ..Default::default()
    });
    let dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
        "memory://",
        params,
    )
    .await
    .unwrap();

    let result = dataset
        .scan()
        .filter(predicate)
        .unwrap()
        .limit(limit, offset)
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();

    assert_eq!(
        result["x"].as_primitive::<Int32Type>().values(),
        expected.as_slice(),
        "predicate: {predicate}, limit: {limit:?}, offset: {offset:?}"
    );
}

#[tokio::test]
async fn test_filter_with_registered_udf() {
    let udf = Arc::new(datafusion::logical_expr::create_udf(
        "test_scanner_registered_udf",
        vec![DataType::Utf8],
        DataType::Utf8,
        datafusion::logical_expr::Volatility::Immutable,
        Arc::new(|args: &[datafusion::logical_expr::ColumnarValue]| Ok(args[0].clone())),
    ));
    lance_datafusion::udf::register_filter_function(udf).unwrap();

    let batch = arrow_array::record_batch!(("s", Utf8, ["high", "low", "high"])).unwrap();
    let dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
        "memory://",
        None,
    )
    .await
    .unwrap();

    let result = dataset
        .scan()
        .filter("test_scanner_registered_udf(s) = 'high'")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(
        result["s"]
            .as_string::<i32>()
            .iter()
            .map(|value| value.unwrap().to_string())
            .collect::<Vec<_>>(),
        vec!["high".to_string(), "high".to_string()]
    );
}

#[rstest]
#[tokio::test]
async fn test_scan_literal_column_names(#[values(false, true)] filtered: bool) {
    let data = arrow_array::record_batch!(
        ("a", Int64, [1, 2, 3]),
        ("`a`", Int32, [10, 20, 30]),
        ("a`b", Utf8, ["x", "y", "z"])
    )
    .unwrap();
    let dataset = Dataset::write(
        RecordBatchIterator::new([Ok(data.clone())], data.schema()),
        "memory://",
        None,
    )
    .await
    .unwrap();

    let mut scanner = dataset.scan();
    let expected = if filtered {
        scanner.filter("a > 1").unwrap();
        data.slice(1, 2)
    } else {
        data
    };
    let actual = scanner.try_into_batch().await.unwrap();
    assert_eq!(actual, expected);
}

/// Rows `ids` with a city from `cities`, and a null city every seventh row.
fn city_batch(ids: std::ops::Range<i32>, cities: &[&str]) -> RecordBatch {
    let keys = ids
        .clone()
        .map(|id| (id % 7 != 6).then_some((id % cities.len() as i32) as i8))
        .collect::<Int8Array>();
    let cities = StringArray::from(cities.to_vec());
    RecordBatch::try_from_iter([
        (
            "id",
            Arc::new(Int32Array::from_iter_values(ids)) as ArrayRef,
        ),
        (
            "city",
            Arc::new(DictionaryArray::new(keys, Arc::new(cities))) as ArrayRef,
        ),
    ])
    .unwrap()
}

/// The rows of `batches`, which must all have a city column without a repeated category.
fn unique_city_rows(batches: &[RecordBatch]) -> Vec<(i32, Option<String>)> {
    let mut rows = Vec::new();
    for batch in batches {
        let cities = batch["city"].as_dictionary::<arrow_array::types::Int8Type>();
        let categories = cities.values().as_string::<i32>();
        let distinct = categories.iter().collect::<BTreeSet<_>>();
        assert_eq!(distinct.len(), categories.len(), "{categories:?}");
        let cities = cities.downcast_dict::<StringArray>().unwrap();
        rows.extend(
            batch["id"]
                .as_primitive::<Int32Type>()
                .values()
                .iter()
                .copied()
                .zip(cities.into_iter().map(|city| city.map(str::to_string))),
        );
    }
    rows
}

/// pandas refuses a categorical column that lists a category twice.
#[rstest]
#[tokio::test]
async fn reads_list_each_dictionary_category_once(
    #[values(LanceFileVersion::V2_0, LanceFileVersion::V2_1, LanceFileVersion::V2_2)]
    version: LanceFileVersion,
    #[values(
        "scan",
        "scan_to_batch",
        "filter",
        "take",
        "take_unsorted",
        "fragment_take",
        "order_by",
        "sql",
        "compact",
        "update"
    )]
    operation: &str,
    // Whether a file already stores a repeated category, as older writers left it.
    #[values(false, true)] stored_repeated: bool,
) {
    let batches = if stored_repeated {
        // One batch is stored with the dictionary it comes with.
        vec![city_batch(
            0..300,
            &["Austin", "Boston", "Boston", "Chicago"],
        )]
    } else {
        vec![
            city_batch(0..100, &["Austin", "Boston"]),
            city_batch(100..200, &["Boston", "Chicago"]),
            city_batch(200..300, &["Austin", "Chicago"]),
        ]
    };
    let mut expected = batches
        .iter()
        .flat_map(|batch| {
            let cities = arrow_cast::cast(&batch["city"], &DataType::Utf8).unwrap();
            let cities = cities.as_string::<i32>();
            (0..batch.num_rows())
                .map(|row| {
                    let id = batch["id"].as_primitive::<Int32Type>().value(row);
                    let city = cities.is_valid(row).then(|| cities.value(row).to_string());
                    (id, city)
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();

    let uri = TempStrDir::default();
    let mut dataset = None;
    for batch in batches {
        let schema = batch.schema();
        let params = WriteParams {
            mode: WriteMode::Append,
            data_storage_version: Some(version),
            ..Default::default()
        };
        let reader = RecordBatchIterator::new([Ok(batch)], schema);
        dataset = Some(
            Dataset::write(reader, uri.as_str(), Some(params))
                .await
                .unwrap(),
        );
    }
    let mut dataset = dataset.unwrap();

    if operation == "compact" {
        compact_files(&mut dataset, CompactionOptions::default(), None)
            .await
            .unwrap();
        if !stored_repeated {
            assert_eq!(dataset.get_fragments().len(), 1);
        }
    }
    if operation == "update" {
        dataset = UpdateBuilder::new(Arc::new(dataset))
            .update_where("id >= 150")
            .unwrap()
            .set("id", "id + 1000")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap()
            .new_dataset
            .as_ref()
            .clone();
        for (id, _) in &mut expected {
            *id += if *id >= 150 { 1000 } else { 0 };
        }
    }

    let mut scan = dataset.scan();
    let actual = match operation {
        "scan" | "compact" | "update" => {
            let stream = scan.try_into_stream().await.unwrap();
            stream.try_collect::<Vec<_>>().await.unwrap()
        }
        "scan_to_batch" => vec![scan.try_into_batch().await.unwrap()],
        "filter" => {
            expected.retain(|(id, _)| *id >= 50);
            let stream = scan.filter("id >= 50").unwrap().try_into_stream().await;
            stream.unwrap().try_collect::<Vec<_>>().await.unwrap()
        }
        "take" | "take_unsorted" => {
            let mut rows = (0..300).step_by(3).collect::<Vec<u64>>();
            if operation == "take_unsorted" {
                rows.reverse();
            }
            expected = rows
                .iter()
                .map(|row| expected[*row as usize].clone())
                .collect();
            let schema = dataset.schema().clone();
            vec![dataset.take(&rows, schema).await.unwrap()]
        }
        "fragment_take" => {
            let fragment = &dataset.get_fragments()[0];
            expected = [3, 0, 5].map(|row| expected[row].clone()).to_vec();
            vec![fragment.take(&[3, 0, 5], dataset.schema()).await.unwrap()]
        }
        "order_by" => {
            expected.reverse();
            let order = ColumnOrdering::desc_nulls_last("id".to_string());
            let stream = scan.order_by(Some(vec![order])).unwrap().try_into_stream();
            stream.await.unwrap().try_collect::<Vec<_>>().await.unwrap()
        }
        "sql" => {
            expected.reverse();
            let query = "SELECT id, city FROM dataset ORDER BY id DESC";
            let query = dataset.sql(query).build().await.unwrap();
            query.into_batch_records().await.unwrap()
        }
        other => unreachable!("{other}"),
    };
    assert_eq!(unique_city_rows(&actual), expected);
}
