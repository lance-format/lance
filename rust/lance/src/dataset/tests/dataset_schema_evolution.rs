// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::dataset_io::file_object_store_uri;
use super::dataset_take_deletions::{DelayedDeletionReads, open_dataset, write_dataset};
use crate::Dataset;
use crate::dataset::builder::DatasetBuilder;
use crate::dataset::optimize::{CompactionOptions, compact_files};
use crate::dataset::{
    BatchUDF, ColumnAlteration, MergeInsertBuilder, NewColumnTransform, WhenMatched,
    WhenNotMatched, WriteMode, WriteParams,
};
use crate::session::Session;
use arrow_array::{
    Array, ArrayRef, BinaryArray, Decimal32Array, Decimal64Array, FixedSizeBinaryArray,
    FixedSizeListArray, Float64Array, Int32Array, Int64Array, LargeListArray, LargeStringArray,
    ListArray, MapArray, NullArray, RecordBatch, RecordBatchIterator, StringArray, StructArray,
};
use arrow_array::{cast::AsArray, types::Int32Type};
use arrow_buffer::{NullBuffer, OffsetBuffer};
use arrow_schema::{
    DataType, Field as ArrowField, Field, Fields as ArrowFields, Fields, Schema as ArrowSchema,
};
use lance_core::datatypes::{
    LANCE_UNENFORCED_CLUSTERING_KEY_POSITION, LANCE_UNENFORCED_PRIMARY_KEY_POSITION,
};
use lance_core::utils::tempfile::TempStrDir;
use lance_file::version::LanceFileVersion;
use lance_io::storage::StorageParams;
use rstest::rstest;
use std::collections::{BTreeSet, HashMap};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicUsize, Ordering},
};
use std::time::Duration;

#[rstest]
#[tokio::test]
async fn test_drop_columns_from_packed_struct(
    #[values(LanceFileVersion::V2_1, LanceFileVersion::V2_2)] version: LanceFileVersion,
) -> crate::Result<()> {
    let dir = TempStrDir::default();
    let children = Fields::from(vec![
        Field::new("a", DataType::Int32, false),
        Field::new("b", DataType::Int32, false),
    ]);
    let packed = StructArray::new(
        children.clone(),
        vec![
            Arc::new(Int32Array::from(vec![1, 2, 3, 4])),
            Arc::new(Int32Array::from(vec![11, 22, 33, 44])),
        ],
        None,
    );
    let schema = Arc::new(ArrowSchema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("s", DataType::Struct(children), false)
            .with_metadata(HashMap::from([("packed".into(), "true".into())])),
    ]));
    let original = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from(vec![0, 1, 2, 3])),
            Arc::new(packed),
        ],
    )?;
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(original.slice(0, 0))], original.schema()),
        &dir,
        Some(WriteParams {
            data_storage_version: Some(version),
            ..Default::default()
        }),
    )
    .await?;
    assert!(dataset.fragments().is_empty());
    let mut stale = dataset.clone();
    let stale_version = stale.version().version;
    dataset
        .append(
            RecordBatchIterator::new([Ok(original.clone())], original.schema()),
            Some(WriteParams {
                data_storage_version: Some(version),
                max_rows_per_file: 2,
                ..Default::default()
            }),
        )
        .await?;
    assert_eq!(dataset.fragments().len(), 2);
    let before = dataset.version().version;

    let plan_error = dataset.plan_drop_columns(&["s.a"]).unwrap_err();
    assert!(
        matches!(plan_error, crate::Error::NotSupported { .. }),
        "{plan_error}"
    );
    assert!(
        plan_error
            .to_string()
            .contains("Cannot drop part of packed struct 's'"),
        "{plan_error}"
    );

    // Planning uses the stale snapshot, which has no packed data files.
    // The commit must check again after rebasing over the append.
    assert!(stale.plan_drop_columns(&["s.a"])?.field("s.a").is_none());
    for (handle, version) in [(&mut dataset, before), (&mut stale, stale_version)] {
        let error = handle.drop_columns(&["s.a"]).await.unwrap_err();
        assert!(
            matches!(error, crate::Error::NotSupported { .. }),
            "{error}"
        );
        assert_eq!(error.to_string(), plan_error.to_string());
        assert_eq!(handle.version().version, version);
    }
    let reopened = Dataset::open(&dir).await?;
    assert_eq!(reopened.version().version, before);
    assert_eq!(reopened.scan().try_into_batch().await?, original);

    let planned = dataset.plan_drop_columns(&["s"])?;
    dataset.drop_columns(&["s"]).await?;
    let reopened = Dataset::open(&dir).await?;
    assert_eq!(reopened.version().version, before + 1);
    assert_eq!(reopened.schema(), &planned);
    assert_eq!(
        reopened.scan().try_into_batch().await?,
        original.project(&[0])?
    );
    Ok(())
}

fn map_schema_evolution_test_batch() -> RecordBatch {
    let f = |n, dt, nu| ArrowField::new(n, dt, nu);
    let i32a = |v: Vec<i32>| Arc::new(Int32Array::from(v)) as ArrayRef;
    let s_arr = |v: Vec<&str>| Arc::new(StringArray::from(v)) as ArrayRef;
    let make_map = |name, val_field, values: ArrayRef| {
        let ef = Fields::from(vec![f("key", DataType::Utf8, false), val_field]);
        let entries = Arc::new(f("entries", DataType::Struct(ef.clone()), false));
        let offsets = arrow_buffer::OffsetBuffer::from_lengths([1, 0, 0]);
        let nulls = Some(arrow_buffer::NullBuffer::from(vec![true, false, true]));
        let body = StructArray::new(ef, vec![s_arr(vec!["a"]), values], None);
        let arr = MapArray::new(entries.clone(), offsets, body, nulls, false);
        let field = f(name, DataType::Map(entries, false), true);
        (field, Arc::new(arr) as ArrayRef)
    };
    let ms_f = Fields::from(vec![
        f("k", DataType::Int32, true),
        f("v", DataType::Utf8, true),
    ]);
    let ms_val = Arc::new(StructArray::new(
        ms_f.clone(),
        vec![i32a(vec![10]), s_arr(vec!["x"])],
        None,
    )) as ArrayRef;
    let (m_fld, m_arr) = make_map("m", f("value", DataType::Int32, false), i32a(vec![1]));
    let (ms_fld, ms_arr) = make_map("ms", f("value", DataType::Struct(ms_f), true), ms_val);
    let schema = Arc::new(ArrowSchema::new(vec![
        f("id", DataType::Int32, false),
        f("other", DataType::Int32, true),
        m_fld,
        ms_fld,
    ]));
    let cols = vec![i32a(vec![0, 1, 2]), i32a(vec![10, 20, 30]), m_arr, ms_arr];
    RecordBatch::try_new(schema, cols).unwrap()
}

#[tokio::test]
async fn test_map_drop_and_alter_invariants() -> crate::Result<()> {
    let alt = |p: &str| ColumnAlteration::new(p.into());
    let bad = |err: crate::Error, needle: &str| {
        assert!(matches!(err, crate::Error::InvalidInput { .. }), "{err}");
        assert!(err.to_string().contains(needle), "{err}");
    };
    let dir = TempStrDir::default();
    let batch = map_schema_evolution_test_batch();
    let schema = batch.schema();
    let params = WriteParams {
        data_storage_version: Some(LanceFileVersion::V2_2),
        max_rows_per_file: 2,
        ..Default::default()
    };
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        &dir,
        Some(params),
    )
    .await?;
    assert_eq!(dataset.fragments().len(), 2);
    dataset.delete("id = 1").await?;
    let version_before = dataset.version().version;

    for cols in [
        &["m.entries.value"][..],
        &["m.entries.key"],
        &["ms.entries.value.k", "ms.entries.value.v"],
    ] {
        let err = dataset.plan_drop_columns(cols).unwrap_err();
        bad(err, "both key and value");
        let err = dataset.drop_columns(cols).await.unwrap_err();
        bad(err, "both key and value");
    }
    for path in ["m.entries.key", "m.entries"] {
        let alts = [alt(path).set_nullable(true)];
        let err = dataset.alter_columns(&alts).await.unwrap_err();
        bad(err, "must be non-nullable");
    }
    // Mixed cast + nullable exercises the rewrite branch of `alter_columns`.
    let mixed = [
        alt("other").cast_to(DataType::Int64),
        alt("m.entries.key").set_nullable(true),
    ];
    let err = dataset.alter_columns(&mixed).await.unwrap_err();
    bad(err, "must be non-nullable");
    assert_eq!(Dataset::open(&dir).await?.version().version, version_before);

    let ok_alts = [
        alt("m.entries.key").rename("k".into()),
        alt("m.entries.value").set_nullable(true),
    ];
    dataset.alter_columns(&ok_alts).await?;
    dataset.drop_columns(&["ms.entries.value.k"]).await?;
    let err = dataset
        .drop_columns(&["ms.entries.value.v"])
        .await
        .unwrap_err();
    bad(err, "both key and value");
    dataset.drop_columns(&["m.entries"]).await?;
    crate::dataset::optimize::compact_files(&mut dataset, Default::default(), None).await?;

    let reopened = Dataset::open(&dir).await?;
    reopened.validate().await?;
    let all = reopened.scan().try_into_batch().await?;
    assert_eq!((all.num_rows(), all.num_columns()), (2, 3));
    let s = reopened.schema();
    assert!(s.field("m").is_none() && s.field("ms.entries.value.k").is_none());
    assert!(s.field("ms.entries.value.v").is_some());
    let one = reopened.scan().filter("id = 0")?.try_into_batch().await?;
    assert_eq!(one.num_rows(), 1);
    Ok(())
}

#[rstest]
#[tokio::test]
async fn test_add_sub_column_to_packed_struct_col(
    #[values(LanceFileVersion::V2_2)] version: LanceFileVersion,
) {
    let mut dataset = prepare_packed_struct_col(version).await;

    // Construct sub-column record batch.
    let food_array = StringArray::from(vec!["omnivore"]);
    let struct_array = StructArray::new(
        ArrowFields::from(vec![ArrowField::new("food", DataType::Utf8, false)]),
        vec![Arc::new(food_array) as ArrayRef],
        None,
    );

    let new_added_struct_field = ArrowField::new(
        "animal",
        DataType::Struct(ArrowFields::from(vec![ArrowField::new(
            "food",
            DataType::Utf8,
            false,
        )])),
        false,
    );
    let new_schema = Arc::new(ArrowSchema::new(vec![new_added_struct_field]));
    let batch = RecordBatch::try_new(new_schema.clone(), vec![Arc::new(struct_array)]).unwrap();

    // Verify add sub-column.
    let error = dataset
        .add_columns(
            NewColumnTransform::Reader(Box::new(RecordBatchIterator::new(
                vec![Ok(batch)],
                new_schema,
            ))),
            None,
            None,
        )
        .await
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("Column animal is packed struct and already exists in the dataset")
    );
}

#[rstest]
#[tokio::test]
async fn test_add_sub_column_to_struct_col_unsupported(
    #[values(
        LanceFileVersion::Legacy,
        LanceFileVersion::V2_0,
        LanceFileVersion::V2_1
    )]
    version: LanceFileVersion,
) {
    let mut dataset = prepare_initial_dataset_with_struct_col(version, 3).await;

    // add 2 sub-column of animal
    let batch = prepare_sub_column_batch(3).await;
    let new_schema = batch.schema();

    let err = dataset
        .add_columns(
            NewColumnTransform::Reader(Box::new(RecordBatchIterator::new(
                vec![Ok(batch)],
                new_schema,
            ))),
            None,
            None,
        )
        .await
        .unwrap_err();
    assert!(
        err.to_string()
            .contains("is a struct col, add sub column is not supported in Lance file version")
    );
}

#[rstest]
#[tokio::test]
async fn test_add_sub_column_to_struct_col(
    #[values(LanceFileVersion::V2_2)] version: LanceFileVersion,
) {
    let mut dataset = prepare_initial_dataset_with_struct_col(version, 3).await;

    // add 2 sub-columns of animal
    let batch = prepare_sub_column_batch(3).await;
    let new_schema = batch.schema();

    dataset
        .add_columns(
            NewColumnTransform::Reader(Box::new(RecordBatchIterator::new(
                vec![Ok(batch)],
                new_schema,
            ))),
            None,
            None,
        )
        .await
        .unwrap();

    // Verify schema
    // root
    //  - fixed_list
    //  - list
    //  - struct
    //    - level_1
    //      - level_0
    //        - leaf
    //        - new_col
    //      - new_col
    //    - new_col
    assert_eq!(dataset.schema().fields.len(), 1);
    assert_eq!(dataset.schema().fields[0].name, "root");

    let field = &dataset.schema().fields[0];
    assert_eq!(field.children[0].name, "fixed_list");
    assert_eq!(field.children[1].name, "list");
    assert_eq!(field.children[2].name, "struct");

    let field = &field.children[2];
    assert_eq!(field.children[0].name, "level_1");
    assert_eq!(field.children[1].name, "new_col");

    let field = &field.children[0];
    assert_eq!(field.children[0].name, "level_0");
    assert_eq!(field.children[1].name, "new_col");

    let field = &field.children[0];
    assert_eq!(field.children[0].name, "leaf");
    assert_eq!(field.children[1].name, "new_col");

    // verify data is updated
    let batch = dataset
        .scan()
        .project(&[
            "root.struct.level_1.level_0.leaf",
            "root.struct.new_col",
            "root.struct.level_1.new_col",
            "root.struct.level_1.level_0.new_col",
        ])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(batch.num_rows(), 1);
    assert_eq!(batch.num_columns(), 4);

    let col = batch
        .column(0)
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap();
    assert_eq!(col.value(0), 42);

    for i in 1..4 {
        let col = batch
            .column(i)
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap();
        assert_eq!(col.value(0), 100);
    }
}

async fn prepare_sub_column_batch(nested_level: usize) -> RecordBatch {
    // add a sub-column of new_col
    let leaf_col = ArrowField::new(String::from("new_col"), DataType::Int32, false);
    let leaf_array = Arc::new(Int32Array::from(vec![100])) as ArrayRef;

    let mut current_field = leaf_col.clone();
    let mut current_struct_array = leaf_array.clone();

    for i in 0..nested_level {
        if i == 0 {
            let struct_array = StructArray::try_new(
                Fields::from(vec![current_field.clone()]),
                vec![current_struct_array],
                None,
            )
            .unwrap();

            current_struct_array = Arc::new(struct_array) as ArrayRef;
            current_field = ArrowField::new(
                format!("level_{}", i),
                DataType::Struct(ArrowFields::from(vec![current_field])),
                false,
            );
        } else {
            let struct_array = StructArray::try_new(
                Fields::from(vec![current_field.clone(), leaf_col.clone()]),
                vec![current_struct_array, leaf_array.clone()],
                None,
            )
            .unwrap();

            current_struct_array = Arc::new(struct_array) as ArrayRef;
            current_field = ArrowField::new(
                format!("level_{}", i),
                DataType::Struct(ArrowFields::from(vec![current_field, leaf_col.clone()])),
                false,
            );
        };
    }

    let current_field = ArrowField::new("struct", current_struct_array.data_type().clone(), false);
    let root_struct_array = Arc::new(
        StructArray::try_new(
            Fields::from(vec![current_field]),
            vec![current_struct_array],
            None,
        )
        .unwrap(),
    ) as ArrayRef;

    let root_field = Field::new("root", root_struct_array.data_type().clone(), true);

    let schema = Arc::new(ArrowSchema::new(vec![root_field]));
    RecordBatch::try_new(schema, vec![Arc::new(root_struct_array)]).unwrap()
}

async fn prepare_initial_dataset_with_struct_col(
    version: LanceFileVersion,
    nested_level: usize,
) -> Dataset {
    // nested column
    let mut current_field = ArrowField::new(String::from("leaf"), DataType::Int32, false);
    let mut current_array = Arc::new(Int32Array::from(vec![42])) as ArrayRef;

    for i in 0..nested_level {
        let struct_array = StructArray::try_new(
            Fields::from(vec![current_field.clone()]),
            vec![current_array],
            None,
        )
        .unwrap();

        current_array = Arc::new(struct_array) as ArrayRef;
        current_field = ArrowField::new(
            format!("level_{}", i),
            DataType::Struct(ArrowFields::from(vec![current_field])),
            false,
        );
    }

    // list column
    let values = Int32Array::from(vec![1]);
    let offsets =
        arrow_buffer::OffsetBuffer::new(arrow_buffer::ScalarBuffer::from(vec![0i32, 1i32]));
    let list_data_type = DataType::Int32;
    let list_array = ListArray::new(
        Arc::new(ArrowField::new("list", list_data_type, false)),
        offsets,
        Arc::new(values),
        None,
    );

    // fixed list column
    let values = Int32Array::from(vec![1, 2, 3, 4, 5, 6]);
    let field = Arc::new(Field::new_list_field(DataType::Int32, true));
    let fixed_size_list_array = FixedSizeListArray::new(field, 6, Arc::new(values), None);

    // Root field
    let root_fields = Fields::from(vec![
        Field::new(
            "fixed_list",
            fixed_size_list_array.data_type().clone(),
            true,
        ),
        Field::new("list", list_array.data_type().clone(), true),
        Field::new("struct", current_array.data_type().clone(), true),
    ]);
    let root_struct_array = StructArray::new(
        root_fields.clone(),
        vec![
            Arc::new(fixed_size_list_array) as ArrayRef,
            Arc::new(list_array) as ArrayRef,
            Arc::new(current_array) as ArrayRef,
        ],
        None,
    );
    let root_field = ArrowField::new("root", root_struct_array.data_type().clone(), false);

    // create schema with struct column
    let schema = Arc::new(ArrowSchema::new(vec![root_field]));
    let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(root_struct_array)]).unwrap();

    let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], schema.clone());
    let write_params = WriteParams {
        mode: WriteMode::Create,
        data_storage_version: Some(version),
        ..Default::default()
    };
    let mut dataset = Dataset::write(reader, "memory://test", Some(write_params))
        .await
        .unwrap();

    // verify initial schema
    assert_eq!(dataset.schema().fields.len(), 1);

    // add conflict sub-column
    let res = Box::pin(dataset.add_columns(
        NewColumnTransform::Reader(Box::new(RecordBatchIterator::new(vec![Ok(batch)], schema))),
        None,
        None,
    ))
    .await;
    assert!(res.is_err());

    dataset
}

async fn prepare_packed_struct_col(version: LanceFileVersion) -> Dataset {
    let mut metadata = HashMap::new();
    metadata.insert("lance-encoding:packed".to_string(), "true".to_string());

    // create schema with struct column
    let mut animal_struct_field = ArrowField::new(
        "animal",
        DataType::Struct(ArrowFields::from(vec![ArrowField::new(
            "name",
            DataType::Utf8,
            false,
        )])),
        false,
    );
    animal_struct_field.set_metadata(metadata);
    let schema = Arc::new(ArrowSchema::new(vec![animal_struct_field]));

    // create data with one record
    let name_array = StringArray::from(vec!["bear"]);
    let struct_array = StructArray::new(
        ArrowFields::from(vec![ArrowField::new("name", DataType::Utf8, false)]),
        vec![Arc::new(name_array) as ArrayRef],
        None,
    );
    let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(struct_array)]).unwrap();

    let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], schema.clone());
    let write_params = WriteParams {
        mode: WriteMode::Create,
        data_storage_version: Some(version),
        ..Default::default()
    };
    let dataset = Dataset::write(reader, "memory://test", Some(write_params))
        .await
        .unwrap();

    // verify initial schema
    assert_eq!(dataset.schema().fields.len(), 1);
    assert_eq!(dataset.schema().fields[0].name, "animal");

    dataset
}

#[rstest]
#[tokio::test]
async fn test_add_sub_column_to_list_struct_col(
    #[values(LanceFileVersion::V2_2)] version: LanceFileVersion,
) {
    let mut dataset = prepare_initial_dataset_with_list_struct_col(version).await;

    // Prepare sub-column data to add to the struct inside list.
    let all_cars = StringArray::from(vec!["Toyota", "Honda", "Mercedes", "Audi", "BMW", "Tesla"]);

    let car_struct = StructArray::new(
        ArrowFields::from(vec![ArrowField::new("car", DataType::Utf8, false)]),
        vec![Arc::new(all_cars) as ArrayRef],
        None,
    );

    let car_list = ListArray::new(
        Arc::new(ArrowField::new(
            "item",
            DataType::Struct(ArrowFields::from(vec![ArrowField::new(
                "car",
                DataType::Utf8,
                false,
            )])),
            false,
        )),
        arrow_buffer::OffsetBuffer::new(arrow_buffer::ScalarBuffer::from(vec![
            0i32, 2i32, 5i32, 6i32,
        ])),
        Arc::new(car_struct),
        None,
    );

    let new_added_field = ArrowField::new("people", car_list.data_type().clone(), false);
    let new_schema = Arc::new(ArrowSchema::new(vec![new_added_field]));
    let batch = RecordBatch::try_new(new_schema.clone(), vec![Arc::new(car_list)]).unwrap();

    // Add sub-column to the struct inside list.
    dataset
        .add_columns(
            NewColumnTransform::Reader(Box::new(RecordBatchIterator::new(
                vec![Ok(batch)],
                new_schema,
            ))),
            None,
            None,
        )
        .await
        .unwrap();

    // Verify schema
    // root
    //  - id
    //  - people
    //    - name
    //    - age
    //    - city
    //    - car
    assert_eq!(dataset.schema().fields.len(), 2);
    assert_eq!(dataset.schema().fields[0].name, "id");
    assert_eq!(dataset.schema().fields[1].name, "people");

    let field = &dataset.schema().fields[1];
    assert_eq!(field.children[0].name, "item");

    let field = &field.children[0];
    assert_eq!(field.children[0].name, "name");
    assert_eq!(field.children[1].name, "age");
    assert_eq!(field.children[2].name, "city");
    assert_eq!(field.children[3].name, "car");

    // Verify the data
    let batch = dataset.scan().try_into_batch().await.unwrap();
    assert_eq!(batch.num_rows(), 3);
    assert_eq!(batch.num_columns(), 2);

    let list_array = batch
        .column(1)
        .as_any()
        .downcast_ref::<ListArray>()
        .unwrap();
    let list_value = list_array.value(0);
    let struct_array = list_value.as_any().downcast_ref::<StructArray>().unwrap();
    let name = struct_array
        .column_by_name("name")
        .unwrap()
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    let car = struct_array
        .column_by_name("car")
        .unwrap()
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    assert_eq!(name.value(0), "Alice");
    assert_eq!(car.value(0), "Toyota");
}

async fn prepare_initial_dataset_with_list_struct_col(version: LanceFileVersion) -> Dataset {
    // Create struct type for person
    let person_struct_type = DataType::Struct(ArrowFields::from(vec![
        ArrowField::new("name", DataType::Utf8, false),
        ArrowField::new("age", DataType::Int32, false),
        ArrowField::new("city", DataType::Utf8, false),
    ]));

    // Create list of struct type
    let list_of_struct_type = DataType::List(Arc::new(ArrowField::new(
        "item",
        person_struct_type.clone(),
        false,
    )));

    // Create schema
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        ArrowField::new("people", list_of_struct_type.clone(), false),
    ]));

    // Create data - 3 rows as in the Python test
    let all_names = StringArray::from(vec!["Alice", "Bob", "Charlie", "David", "Eve", "Frank"]);
    let all_ages = Int32Array::from(vec![25, 30, 35, 28, 32, 40]);
    let all_cities = StringArray::from(vec![
        "Beijing",
        "Shanghai",
        "Guangzhou",
        "Shenzhen",
        "Hangzhou",
        "Chengdu",
    ]);
    let all_struct = StructArray::new(
        ArrowFields::from(vec![
            ArrowField::new("name", DataType::Utf8, false),
            ArrowField::new("age", DataType::Int32, false),
            ArrowField::new("city", DataType::Utf8, false),
        ]),
        vec![
            Arc::new(all_names) as ArrayRef,
            Arc::new(all_ages) as ArrayRef,
            Arc::new(all_cities) as ArrayRef,
        ],
        None,
    );
    let all_people = ListArray::new(
        Arc::new(ArrowField::new("item", person_struct_type, false)),
        arrow_buffer::OffsetBuffer::new(arrow_buffer::ScalarBuffer::from(vec![
            0i32, 2i32, 5i32, 6i32,
        ])),
        Arc::new(all_struct),
        None,
    );

    let ids = Int32Array::from(vec![1, 2, 3]);
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(ids) as ArrayRef, Arc::new(all_people) as ArrayRef],
    )
    .unwrap();

    let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
    let write_params = WriteParams {
        mode: WriteMode::Create,
        data_storage_version: Some(version),
        ..Default::default()
    };
    let dataset = Dataset::write(reader, "memory://test", Some(write_params))
        .await
        .unwrap();

    // verify initial schema
    assert_eq!(dataset.schema().fields.len(), 2);
    assert_eq!(dataset.schema().fields[0].name, "id");
    assert_eq!(dataset.schema().fields[1].name, "people");

    dataset
}

/// Reproduces ENT-990: panic in `adjust_child_validity` when reading a dataset where:
/// - Fragment 0 has `meta.extra: Null` (Arrow infers DataType::Null when the user inserts
///   rows where every value in `extra` is null, e.g. from Python/pandas with an all-None column)
/// - Fragment 1 (appended later) has a nullable `meta` struct with null rows, but no `extra`
///   sub-field (Lance allows this because `extra: Null` is nullable in the dataset schema)
///
/// When Fragment 1 is read, Lance adds a `NullReader` for the missing `meta.extra: Null`
/// sub-field. `MergeStream` calls `RecordBatchExt::merge` on the real batch (with null `meta`
/// rows) and the `NullReader` batch (all-null `meta` struct). The recursive merge descends into
/// `meta`, where the parent's null validity is non-empty and the child column has `DataType::Null`
/// — causing `ArrayData::try_new` to panic.
#[tokio::test]
async fn test_scan_with_null_typed_struct_subfield_across_fragments() {
    // Fragment 0: struct column with an `extra` sub-field of DataType::Null.
    // This simulates a user inserting rows from Python/pandas where `extra` is all None.
    let meta0 = StructArray::new(
        ArrowFields::from(vec![
            ArrowField::new("name", DataType::Utf8, true),
            ArrowField::new("extra", DataType::Null, true),
        ]),
        vec![
            Arc::new(StringArray::from(vec![Some("alice"), Some("bob")])) as ArrayRef,
            Arc::new(NullArray::new(2)) as ArrayRef,
        ],
        None,
    );
    let schema0 = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        ArrowField::new("meta", meta0.data_type().clone(), true),
    ]));
    let batch0 = RecordBatch::try_new(
        schema0.clone(),
        vec![
            Arc::new(Int32Array::from(vec![1, 2])) as ArrayRef,
            Arc::new(meta0) as ArrayRef,
        ],
    )
    .unwrap();

    let mut ds = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch0)], schema0),
        "memory://",
        Some(WriteParams::default()),
    )
    .await
    .unwrap();

    // Fragment 1: same struct column but WITHOUT `extra`. Lance's `allow_missing_if_nullable`
    // permits omitting `extra` (it's nullable), so a NullReader will fill it when reading
    // Fragment 1. The struct has null rows, which is what exposes the bug.
    let meta1 = StructArray::new(
        ArrowFields::from(vec![ArrowField::new("name", DataType::Utf8, true)]),
        vec![Arc::new(StringArray::from(vec![Some("charlie"), None])) as ArrayRef],
        Some(vec![true, false].into()), // row 1 is a null struct
    );
    let schema1 = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        ArrowField::new("meta", meta1.data_type().clone(), true),
    ]));
    let batch1 = RecordBatch::try_new(
        schema1.clone(),
        vec![
            Arc::new(Int32Array::from(vec![3, 4])) as ArrayRef,
            Arc::new(meta1) as ArrayRef,
        ],
    )
    .unwrap();

    ds.append(
        RecordBatchIterator::new(vec![Ok(batch1)], schema1),
        Some(WriteParams {
            mode: WriteMode::Append,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    // Scanning reads both fragments. Fragment 1 is missing `meta.extra: Null`, so Lance adds
    // a NullReader for it. MergeStream merges the real batch (with null struct rows) and the
    // NullReader batch (all-null `meta` struct). The recursive merge in `merge()` descends into
    // `meta`, where `right_validity` (from the all-null NullReader struct) has non-zero null
    // count and the child column has DataType::Null — previously panicked:
    // "Arrays of type Null cannot contain a null bitmask".
    let result = ds.scan().try_into_batch().await.unwrap();
    assert_eq!(result.num_rows(), 4);
}

/// Nested struct type whose fields are all nullable.
fn st(fields: Vec<(&str, DataType)>) -> DataType {
    DataType::Struct(
        fields
            .into_iter()
            .map(|(name, dt)| ArrowField::new(name, dt, true))
            .collect(),
    )
}

fn li(dt: DataType) -> DataType {
    DataType::List(Arc::new(ArrowField::new("item", dt, true)))
}

fn fsl(dt: DataType) -> DataType {
    DataType::FixedSizeList(Arc::new(ArrowField::new("item", dt, true)), 2)
}

/// `dt` without the fields named `b`: the shape before the child is added.
fn strip_b(dt: &DataType) -> DataType {
    match dt {
        DataType::Struct(fields) => DataType::Struct(
            fields
                .iter()
                .filter(|f| f.name() != "b")
                .map(|f| f.as_ref().clone().with_data_type(strip_b(f.data_type())))
                .collect(),
        ),
        DataType::List(item) => li(strip_b(item.data_type())),
        DataType::FixedSizeList(item, _) => fsl(strip_b(item.data_type())),
        dt => dt.clone(),
    }
}

/// Only the paths of `dt` that lead to a field named `b`: the partial type
/// handed to `add_columns`.
fn only_b(dt: &DataType) -> Option<DataType> {
    match dt {
        DataType::Struct(fields) => {
            let kept = fields
                .iter()
                .filter_map(|f| {
                    if f.name() == "b" {
                        Some(f.as_ref().clone())
                    } else {
                        only_b(f.data_type()).map(|dt| f.as_ref().clone().with_data_type(dt))
                    }
                })
                .collect::<Vec<_>>();
            (!kept.is_empty()).then(|| DataType::Struct(kept.into()))
        }
        DataType::List(item) => only_b(item.data_type()).map(li),
        DataType::FixedSizeList(item, _) => only_b(item.data_type()).map(fsl),
        _ => None,
    }
}

/// `n` deterministic values of `dt`, with every field named `b` all-null when
/// `null_b`. Nested values mix null structs, null lists and empty lists.
fn fill(dt: &DataType, n: usize, seed: usize, null_b: bool) -> ArrayRef {
    match dt {
        DataType::Int32 => Arc::new(Int32Array::from_iter_values(
            (0..n).map(|i| (seed + i) as i32),
        )),
        DataType::Utf8 => Arc::new(StringArray::from_iter_values(
            (0..n).map(|i| format!("v{}", seed + i)),
        )),
        DataType::Struct(fields) => Arc::new(StructArray::new(
            fields.clone(),
            fields
                .iter()
                .map(|f| {
                    if null_b && f.name() == "b" {
                        arrow_array::new_null_array(f.data_type(), n)
                    } else {
                        fill(f.data_type(), n, seed, null_b)
                    }
                })
                .collect(),
            Some((0..n).map(|i| (seed + i) % 4 != 2).collect()),
        )),
        DataType::List(item) => {
            let valid = (0..n).map(|i| (seed + i) % 5 != 4).collect::<Vec<_>>();
            let offsets = arrow_buffer::OffsetBuffer::from_lengths(
                (0..n).map(|i| if valid[i] { (seed + i) % 3 } else { 0 }),
            );
            let len = *offsets.last().unwrap() as usize;
            Arc::new(ListArray::new(
                item.clone(),
                offsets,
                fill(item.data_type(), len, seed * 7, null_b),
                Some(valid.into()),
            ))
        }
        DataType::FixedSizeList(item, size) => Arc::new(FixedSizeListArray::new(
            item.clone(),
            *size,
            fill(item.data_type(), n * *size as usize, seed * 7, null_b),
            Some((0..n).map(|i| (seed + i) % 5 != 4).collect()),
        )),
        dt => unimplemented!("{dt}"),
    }
}

/// Rows keyed `keys` of column `c: dt`; the row keyed 3 holds a null `c`.
fn keyed_batch(keys: &[i32], dt: &DataType, seed: usize, null_b: bool) -> RecordBatch {
    let columns = keys
        .iter()
        .map(|&k| {
            if k == 3 {
                arrow_array::new_null_array(dt, 1)
            } else {
                fill(dt, 1, seed + k as usize, null_b)
            }
        })
        .collect::<Vec<_>>();
    let c = arrow_select::concat::concat(&columns.iter().map(|c| c.as_ref()).collect::<Vec<_>>())
        .unwrap();
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("k", DataType::Int32, true),
        ArrowField::new("c", dt.clone(), true),
    ]));
    RecordBatch::try_new(schema, vec![Arc::new(Int32Array::from(keys.to_vec())), c]).unwrap()
}

fn sort_by_k(batch: &RecordBatch) -> RecordBatch {
    use lance_arrow::RecordBatchExt;
    let k = batch.schema().index_of("k").unwrap();
    batch.sort_by_column(k, None).unwrap()
}

/// Every read path a newly added nested child can take returns `expected`.
async fn assert_reads(dataset: &Dataset, expected: &RecordBatch, new_leaf: &str, old_leaf: &str) {
    use lance_arrow::RecordBatchExt;
    let expected = sort_by_k(expected);
    let project = |batch: &RecordBatch, schema: &lance_core::datatypes::Schema| {
        batch.project_by_schema(&ArrowSchema::from(schema)).unwrap()
    };

    let scanned = dataset.scan().try_into_batch().await.unwrap();
    assert_eq!(sort_by_k(&scanned), expected, "scan");

    let rows = (0..expected.num_rows() as u64).collect::<Vec<_>>();
    let taken = dataset.take(&rows, dataset.schema().clone()).await.unwrap();
    assert_eq!(sort_by_k(&taken), expected, "take");

    let mut scan = dataset.scan();
    scan.filter("c IS NOT NULL").unwrap();
    let filtered = scan.try_into_batch().await.unwrap();
    let keep = expected.column(1).logical_nulls().map_or_else(
        || arrow_array::BooleanArray::from(vec![true; expected.num_rows()]),
        |nulls| arrow_array::BooleanArray::new(nulls.inner().clone(), None),
    );
    let expected_filtered = arrow_select::filter::filter_record_batch(&expected, &keep).unwrap();
    assert_eq!(sort_by_k(&filtered), expected_filtered, "filter on parent");

    let mut scan = dataset.scan();
    scan.filter("k = 1").unwrap();
    let one = scan.try_into_batch().await.unwrap();
    assert_eq!(one, expected.slice(1, 1), "filter on key");

    for leaf in [new_leaf, old_leaf] {
        let projection = dataset.schema().project(&["k", leaf]).unwrap();
        let mut scan = dataset.scan();
        scan.project_with_schema(&projection).unwrap();
        let scanned = scan.try_into_batch().await.unwrap();
        let want = project(&expected, &projection);
        assert_eq!(sort_by_k(&scanned), want, "scan of {leaf}");

        let taken = dataset.take(&rows, projection.clone()).await.unwrap();
        assert_eq!(sort_by_k(&taken), want, "take of {leaf}");

        let mut scan = dataset.scan();
        scan.project_with_schema(&projection).unwrap();
        scan.filter("c IS NOT NULL").unwrap();
        // The scan also returns the leaf of `c` the filter read; compare the
        // requested part.
        let filtered = project(&scan.try_into_batch().await.unwrap(), &projection);
        let want = project(&expected_filtered, &projection);
        assert_eq!(sort_by_k(&filtered), want, "filtered scan of {leaf}");
    }
}

/// A child added to a struct at any depth, under lists or not, reads back in
/// existing rows (as null when added without data) and round-trips once written.
#[rstest]
#[case::struct_child(st(vec![("t", DataType::Int32), ("a", DataType::Int32), ("b", DataType::Utf8)]), "c.b", "c.a")]
#[case::struct_in_struct(
    st(vec![("t", DataType::Int32), ("in", st(vec![("a", DataType::Int32), ("b", DataType::Utf8)]))]),
    "c.in.b",
    "c.in.a"
)]
#[case::list_struct(li(st(vec![("t", DataType::Int32), ("a", DataType::Int32), ("b", DataType::Utf8)])), "c.item.b", "c.item.a")]
#[case::list_struct_in_struct(
    li(st(vec![("t", DataType::Int32), ("in", st(vec![("a", DataType::Int32), ("b", DataType::Utf8)]))])),
    "c.item.in.b",
    "c.item.in.a"
)]
#[case::list_struct_three_deep(
    li(st(vec![("t", DataType::Int32), ("in", st(vec![("in2", st(vec![("a", DataType::Int32), ("b", DataType::Utf8)]))]))])),
    "c.item.in.in2.b",
    "c.item.in.in2.a"
)]
#[case::list_struct_string_leaves(
    li(st(vec![("a", DataType::Utf8), ("in", st(vec![("s", DataType::Utf8), ("b", DataType::Utf8)]))])),
    "c.item.in.b",
    "c.item.in.s"
)]
#[case::list_list_struct(
    li(li(st(vec![("a", DataType::Int32), ("b", DataType::Utf8)]))),
    "c.item.item.b",
    "c.item.item.a"
)]
#[case::struct_list_struct_in_struct(
    st(vec![("t", DataType::Int32), ("s", li(st(vec![("in", st(vec![("a", DataType::Int32), ("b", DataType::Utf8)]))])))]),
    "c.s.item.in.b",
    "c.s.item.in.a"
)]
#[case::list_struct_list_struct(
    li(st(vec![("t", DataType::Int32), ("x", li(st(vec![("a", DataType::Int32), ("b", DataType::Utf8)])))])),
    "c.item.x.item.b",
    "c.item.x.item.a"
)]
#[case::fixed_size_list_struct(
    fsl(st(vec![("t", DataType::Int32), ("a", DataType::Int32), ("b", DataType::Utf8)])),
    "c.item.b",
    "c.item.a"
)]
#[case::struct_fixed_size_list_struct(
    st(vec![("t", DataType::Int32), ("s", fsl(st(vec![("a", DataType::Int32), ("b", DataType::Utf8)])))]),
    "c.s.item.b",
    "c.s.item.a"
)]
#[case::list_fixed_size_list_struct(
    li(fsl(st(vec![("a", DataType::Int32), ("b", DataType::Utf8)]))),
    "c.item.item.b",
    "c.item.item.a"
)]
#[tokio::test]
async fn test_add_nested_child_reads_null_then_round_trips(
    #[case] full: DataType,
    #[case] new_leaf: &str,
    #[case] old_leaf: &str,
    #[values(1, 2)] num_fragments: usize,
    #[values(false, true)] with_data: bool,
) {
    let keys = [0, 1, 2, 3];
    let original = keyed_batch(&keys, &strip_b(&full), 0, true);
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(original.clone())], original.schema()),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: keys.len().div_ceil(num_fragments),
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.get_fragments().len(), num_fragments);

    let added = keyed_batch(&keys, &only_b(&full).unwrap(), 0, false)
        .project(&[1])
        .unwrap();
    let transform = if with_data {
        NewColumnTransform::Reader(Box::new(RecordBatchIterator::new(
            vec![Ok(added.clone())],
            added.schema(),
        )))
    } else {
        NewColumnTransform::AllNulls(added.schema())
    };
    dataset.add_columns(transform, None, None).await.unwrap();
    let expected = keyed_batch(&keys, &full, 0, !with_data);
    assert_eq!(
        ArrowSchema::from(dataset.schema())
            .field_with_name("c")
            .unwrap()
            .data_type(),
        &full
    );
    assert_reads(&dataset, &expected, new_leaf, old_leaf).await;

    // Update key 0 and insert key 10, both carrying the new child.
    let source = keyed_batch(&[0, 10], &full, 100, false);
    let mut merge =
        crate::dataset::MergeInsertBuilder::try_new(Arc::new(dataset), vec!["k".into()]).unwrap();
    merge
        .when_matched(crate::dataset::WhenMatched::UpdateAll)
        .when_not_matched(crate::dataset::WhenNotMatched::InsertAll);
    let (dataset, _) = merge
        .try_build()
        .unwrap()
        .execute_reader(RecordBatchIterator::new(
            vec![Ok(source.clone())],
            source.schema(),
        ))
        .await
        .unwrap();
    let kept = expected.slice(1, keys.len() - 1);
    let expected =
        arrow_select::concat::concat_batches(&expected.schema(), &[source, kept]).unwrap();
    assert_reads(&dataset, &expected, new_leaf, old_leaf).await;
}

/// A cast changes a column's type, not its membership in the primary or
/// clustering key: `merge_insert` takes its default join keys from the schema.
///
/// The fixture stores the keys in the three representations a manifest can
/// have: `tenant` keeps both the field property and the metadata, `id` keeps
/// only the property, and `region` keeps only the metadata.
#[tokio::test]
async fn test_alter_columns_cast_keeps_key_columns() -> crate::Result<()> {
    let key = |name: &str, position: &str| {
        HashMap::from([
            (name.to_string(), position.to_string()),
            ("comment".to_string(), "key column".to_string()),
        ])
    };
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("tenant", DataType::Int32, false)
            .with_metadata(key(LANCE_UNENFORCED_PRIMARY_KEY_POSITION, "1")),
        ArrowField::new("id", DataType::Int32, false)
            .with_metadata(key(LANCE_UNENFORCED_PRIMARY_KEY_POSITION, "2")),
        ArrowField::new("region", DataType::Int32, false)
            .with_metadata(key(LANCE_UNENFORCED_CLUSTERING_KEY_POSITION, "1")),
        ArrowField::new("value", DataType::Int32, true),
    ]));
    let int32 = |values| Arc::new(Int32Array::from(values)) as ArrayRef;
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            int32(vec![1, 1]),
            int32(vec![1, 2]),
            int32(vec![10, 20]),
            int32(vec![100, 200]),
        ],
    )?;
    let test_dir = TempStrDir::default();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        &test_dir,
        Some(WriteParams {
            max_rows_per_file: 1,
            ..Default::default()
        }),
    )
    .await?;
    assert_eq!(dataset.get_fragments().len(), 2);

    // Keep `tenant` with both representations, drop the metadata from `id` so
    // only the field property remains, and drop the property from `region` so
    // only the metadata remains.
    let fields = &mut Arc::make_mut(&mut dataset.manifest).schema.fields;
    let id = fields.iter_mut().find(|field| field.name == "id").unwrap();
    id.metadata.clear();
    id.metadata
        .insert("comment".to_string(), "key column".to_string());
    fields
        .iter_mut()
        .find(|field| field.name == "region")
        .unwrap()
        .unenforced_clustering_key_position = None;
    let schema = dataset.schema();
    assert_eq!(
        schema
            .field("tenant")
            .unwrap()
            .unenforced_primary_key_position,
        Some(1)
    );
    assert!(
        schema
            .field("tenant")
            .unwrap()
            .metadata
            .contains_key(LANCE_UNENFORCED_PRIMARY_KEY_POSITION)
    );
    assert_eq!(
        schema.field("id").unwrap().unenforced_primary_key_position,
        Some(2)
    );
    assert!(
        !schema
            .field("id")
            .unwrap()
            .metadata
            .contains_key(LANCE_UNENFORCED_PRIMARY_KEY_POSITION)
    );
    assert_eq!(
        schema
            .field("region")
            .unwrap()
            .unenforced_clustering_key_position,
        None
    );
    assert_eq!(
        schema
            .field("region")
            .unwrap()
            .metadata
            .get(LANCE_UNENFORCED_CLUSTERING_KEY_POSITION)
            .map(String::as_str),
        Some("1")
    );

    dataset
        .alter_columns(&[
            ColumnAlteration::new("tenant".into()).cast_to(DataType::Int64),
            ColumnAlteration::new("id".into()).cast_to(DataType::Int64),
            ColumnAlteration::new("region".into()).cast_to(DataType::Int64),
        ])
        .await?;
    let reopened = Dataset::open(&test_dir).await?;

    let names = |fields: Vec<&lance_core::datatypes::Field>| {
        fields
            .into_iter()
            .map(|field| field.name.clone())
            .collect::<Vec<_>>()
    };
    for dataset in [&dataset, &reopened] {
        let schema = dataset.schema();
        for name in ["tenant", "id", "region"] {
            let field = schema.field(name).unwrap();
            assert_eq!(field.data_type(), DataType::Int64);
            assert_eq!(
                field.metadata.get("comment").map(String::as_str),
                Some("key column"),
                "ordinary field metadata missing after cast"
            );
        }
        assert_eq!(
            schema
                .field("tenant")
                .unwrap()
                .unenforced_primary_key_position,
            Some(1)
        );
        assert_eq!(
            schema.field("id").unwrap().unenforced_primary_key_position,
            Some(2)
        );
        assert_eq!(
            schema
                .field("region")
                .unwrap()
                .unenforced_clustering_key_position,
            Some(1)
        );
        assert_eq!(names(schema.unenforced_primary_key()), ["tenant", "id"]);
        assert_eq!(names(schema.unenforced_clustering_key()), ["region"]);
        // The Arrow schema exposes the key to clients wherever the source
        // carried the metadata; the property-only `id` still keeps its key
        // through the field property asserted above.
        let arrow_schema = ArrowSchema::from(schema);
        for (name, key, position) in [
            ("tenant", LANCE_UNENFORCED_PRIMARY_KEY_POSITION, "1"),
            ("region", LANCE_UNENFORCED_CLUSTERING_KEY_POSITION, "1"),
        ] {
            assert_eq!(
                arrow_schema
                    .field_with_name(name)?
                    .metadata()
                    .get(key)
                    .map(String::as_str),
                Some(position)
            );
        }
        assert!(
            !arrow_schema
                .field_with_name("id")?
                .metadata()
                .contains_key(LANCE_UNENFORCED_PRIMARY_KEY_POSITION)
        );
    }

    // The consumer oracle: `merge_insert` resolves an empty join-key list from
    // the primary key. Match one `(tenant, id)` and prove the other row's
    // values are untouched.
    let merge_schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("tenant", DataType::Int64, false),
        ArrowField::new("id", DataType::Int64, false),
        ArrowField::new("region", DataType::Int64, false),
        ArrowField::new("value", DataType::Int32, true),
    ]));
    let int64 = |value| Arc::new(Int64Array::from(vec![value])) as ArrayRef;
    let source = RecordBatch::try_new(
        merge_schema.clone(),
        vec![int64(1), int64(1), int64(11), int32(vec![111])],
    )?;
    let merge_job = MergeInsertBuilder::try_new(Arc::new(reopened), vec![])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::DoNothing)
        .try_build()
        .unwrap();
    let (merged, _) = merge_job
        .execute_reader(RecordBatchIterator::new(
            vec![Ok(source.clone())],
            source.schema(),
        ))
        .await?;

    let rows = |batch: &RecordBatch| {
        let ids = batch["id"].as_any().downcast_ref::<Int64Array>().unwrap();
        let regions = batch["region"]
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        let values = batch["value"]
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap();
        let mut rows = ids
            .values()
            .iter()
            .zip(regions.values().iter())
            .zip(values.values().iter())
            .map(|((id, region), value)| (*id, *region, *value))
            .collect::<Vec<_>>();
        rows.sort_unstable();
        rows
    };
    let expected = [(1, 11, 111), (2, 20, 200)];
    assert_eq!(rows(&merged.scan().try_into_batch().await?), expected);
    assert_eq!(
        rows(
            &Dataset::open(&test_dir)
                .await?
                .scan()
                .try_into_batch()
                .await?
        ),
        expected
    );
    Ok(())
}

#[tokio::test]
async fn test_cast_field_metadata_general_option() -> crate::Result<()> {
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("value", DataType::Int32, false).with_metadata(HashMap::from([(
            "comment".to_string(),
            "retain".to_string(),
        )])),
    ]));
    let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(Int32Array::from(vec![1, 2]))])?;
    let test_dir = TempStrDir::default();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        &test_dir,
        Some(WriteParams {
            max_rows_per_file: 1,
            ..Default::default()
        }),
    )
    .await?;
    Arc::make_mut(&mut dataset.manifest).schema.fields[0]
        .metadata
        .insert("lance-encoding:general".to_string(), "on".to_string());

    dataset
        .alter_columns(&[ColumnAlteration::new("value".into()).cast_to(DataType::Int64)])
        .await?;
    dataset.validate().await?;
    let reopened = Dataset::open(&test_dir).await?;
    for dataset in [&dataset, &reopened] {
        let field = dataset.schema().field("value").unwrap();
        assert_eq!(field.data_type(), DataType::Int64);
        assert!(!field.metadata.contains_key("lance-encoding:general"));
        assert_eq!(
            field.metadata.get("comment").map(String::as_str),
            Some("retain")
        );
    }
    let data = reopened.scan().try_into_batch().await?;
    assert_eq!(data["value"].as_ref(), &Int64Array::from(vec![1, 2]));
    Ok(())
}

async fn write_list_metadata_source(
    test_dir: &TempStrDir,
) -> crate::Result<(Dataset, RecordBatch)> {
    let list = ListArray::new(
        Arc::new(ArrowField::new("item", DataType::Int32, true)),
        arrow_buffer::OffsetBuffer::new(arrow_buffer::ScalarBuffer::from(vec![0i32, 2, 4])),
        Arc::new(Int32Array::from(vec![1, 2, 3, 4])),
        None,
    );
    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "items",
        list.data_type().clone(),
        true,
    )]));
    let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(list)])?;
    let dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch.clone())], schema),
        test_dir,
        Some(WriteParams {
            max_rows_per_file: 1,
            ..Default::default()
        }),
    )
    .await?;
    assert_eq!(dataset.fragments().len(), 2);
    Ok((dataset, batch))
}

#[tokio::test]
async fn test_cast_field_metadata_list_child_preserved() -> crate::Result<()> {
    let test_dir = TempStrDir::default();
    let (mut dataset, _) = write_list_metadata_source(&test_dir).await?;
    let element = &mut Arc::make_mut(&mut dataset.manifest).schema.fields[0].children[0];
    element.metadata.extend([
        ("comment".to_string(), "element".to_string()),
        ("vendor:annotation".to_string(), "retain".to_string()),
        ("lance-encoding:general".to_string(), "on".to_string()),
    ]);

    dataset
        .alter_columns(&[ColumnAlteration::new("items".into())
            .cast_to(DataType::new_list(DataType::Int64, true))])
        .await?;
    dataset.validate().await?;
    let reopened = Dataset::open(&test_dir).await?;
    for dataset in [&dataset, &reopened] {
        let list = dataset.schema().field("items").unwrap();
        assert!(list.logical_type.is_list());
        let element = &list.children[0];
        assert_eq!(element.data_type(), DataType::Int64);
        assert_eq!(element.name, "item");
        assert!(element.nullable);
        assert_eq!(
            element.metadata.get("comment").map(String::as_str),
            Some("element")
        );
        assert_eq!(
            element
                .metadata
                .get("vendor:annotation")
                .map(String::as_str),
            Some("retain")
        );
        assert!(!element.metadata.contains_key("lance-encoding:general"));
    }
    let data = reopened.scan().try_into_batch().await?;
    let list = data["items"].as_any().downcast_ref::<ListArray>().unwrap();
    assert_eq!(list.values().as_ref(), &Int64Array::from(vec![1, 2, 3, 4]));
    Ok(())
}

#[rstest]
#[case::without_metadata(None)]
#[case::writer_only_metadata(Some(("lance-encoding:general", "on")))]
#[tokio::test]
async fn test_cast_field_metadata_list_to_fixed_size_list(
    #[case] element_metadata: Option<(&str, &str)>,
) -> crate::Result<()> {
    let test_dir = TempStrDir::default();
    let (mut dataset, _) = write_list_metadata_source(&test_dir).await?;
    if let Some((key, value)) = element_metadata {
        Arc::make_mut(&mut dataset.manifest).schema.fields[0].children[0]
            .metadata
            .insert(key.to_string(), value.to_string());
    }

    dataset
        .alter_columns(&[
            ColumnAlteration::new("items".into()).cast_to(DataType::FixedSizeList(
                Arc::new(ArrowField::new("item", DataType::Int64, true)),
                2,
            )),
        ])
        .await?;
    dataset.validate().await?;
    let reopened = Dataset::open(&test_dir).await?;
    for dataset in [&dataset, &reopened] {
        let list = dataset.schema().field("items").unwrap();
        assert!(matches!(list.data_type(), DataType::FixedSizeList(_, 2)));
        assert!(list.children.is_empty());
    }
    let data = reopened.scan().try_into_batch().await?;
    let list = data["items"]
        .as_any()
        .downcast_ref::<FixedSizeListArray>()
        .unwrap();
    assert_eq!(list.value_length(), 2);
    assert_eq!(list.values().as_ref(), &Int64Array::from(vec![1, 2, 3, 4]));
    Ok(())
}

#[rstest]
#[case::ordinary_metadata("comment", "element", "no corresponding target field")]
#[case::extension_metadata(
    lance_arrow::ARROW_EXT_NAME_KEY,
    "vendor.extension",
    lance_arrow::ARROW_EXT_NAME_KEY
)]
#[tokio::test]
async fn test_cast_field_metadata_unrepresented_list_child_rejected(
    #[case] key: &str,
    #[case] value: &str,
    #[case] expected_message: &str,
) -> crate::Result<()> {
    let test_dir = TempStrDir::default();
    let (mut dataset, batch) = write_list_metadata_source(&test_dir).await?;
    Arc::make_mut(&mut dataset.manifest).schema.fields[0].children[0]
        .metadata
        .insert(key.to_string(), value.to_string());
    let original_schema = dataset.schema().clone();
    let original_fragments = dataset.fragments().to_vec();
    let original_version = dataset.version().version;

    let error = dataset
        .alter_columns(&[
            ColumnAlteration::new("items".into()).cast_to(DataType::FixedSizeList(
                Arc::new(ArrowField::new("item", DataType::Int64, true)),
                2,
            )),
        ])
        .await
        .expect_err("unrepresented element metadata must not be dropped");
    assert!(matches!(error, crate::Error::InvalidInput { .. }));
    let message = error.to_string();
    assert!(
        message.contains(expected_message),
        "unexpected error: {message}"
    );
    assert_eq!(dataset.schema(), &original_schema);
    assert_eq!(dataset.fragments().as_ref(), &original_fragments);
    assert_eq!(dataset.version().version, original_version);
    let reopened = Dataset::open(&test_dir).await?;
    assert_eq!(reopened.version().version, original_version);
    assert_eq!(reopened.scan().try_into_batch().await?, batch);
    Ok(())
}

#[tokio::test]
async fn test_cast_field_metadata_list_child_extension_rejected() -> crate::Result<()> {
    let test_dir = TempStrDir::default();
    let (mut dataset, batch) = write_list_metadata_source(&test_dir).await?;
    Arc::make_mut(&mut dataset.manifest).schema.fields[0].children[0]
        .metadata
        .insert(
            lance_arrow::ARROW_EXT_NAME_KEY.to_string(),
            "vendor.extension".to_string(),
        );
    let original_schema = dataset.schema().clone();
    let original_fragments = dataset.fragments().to_vec();
    let original_version = dataset.version().version;

    let error = dataset
        .alter_columns(&[ColumnAlteration::new("items".into())
            .cast_to(DataType::new_list(DataType::Int64, true))])
        .await
        .expect_err("an element extension must reject a cast of the parent list");
    assert!(matches!(error, crate::Error::InvalidInput { .. }));
    let message = error.to_string();
    assert!(
        message.contains("Cannot cast column \"items\""),
        "unexpected error: {message}"
    );
    assert!(
        message.contains(lance_arrow::ARROW_EXT_NAME_KEY),
        "unexpected error: {message}"
    );
    assert_eq!(dataset.schema(), &original_schema);
    assert_eq!(dataset.fragments().as_ref(), &original_fragments);
    assert_eq!(dataset.version().version, original_version);
    let reopened = Dataset::open(&test_dir).await?;
    assert_eq!(reopened.version().version, original_version);
    assert_eq!(reopened.scan().try_into_batch().await?, batch);
    Ok(())
}

/// Filtering on a child added to a struct reads it from new fragments and as
/// null from old ones, whatever else the scan projects.
#[rstest]
#[tokio::test]
async fn test_filter_on_added_struct_child(
    #[values(vec!["id"], vec!["id", "payload"])] columns: Vec<&str>,
    #[values(
        crate::dataset::scanner::MaterializationStyle::Heuristic,
        crate::dataset::scanner::MaterializationStyle::AllEarly,
        crate::dataset::scanner::MaterializationStyle::AllLate
    )]
    style: crate::dataset::scanner::MaterializationStyle,
) {
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, true),
        ArrowField::new("payload", st(vec![("existing", DataType::Utf8)]), true),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![0])) as ArrayRef,
            fill(&st(vec![("existing", DataType::Utf8)]), 1, 0, false),
        ],
    )
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        "memory://",
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let added = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "payload",
        st(vec![("added", DataType::Utf8)]),
        true,
    )]));
    dataset
        .add_columns(NewColumnTransform::AllNulls(added), None, None)
        .await
        .unwrap();

    let full = st(vec![
        ("existing", DataType::Utf8),
        ("added", DataType::Utf8),
    ]);
    let schema = Arc::new(ArrowSchema::from(dataset.schema()));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![1])) as ArrayRef,
            fill(&full, 1, 0, false),
        ],
    )
    .unwrap();
    dataset
        .append(RecordBatchIterator::new(vec![Ok(batch)], schema), None)
        .await
        .unwrap();
    assert_eq!(dataset.get_fragments().len(), 2);

    let predicate = "payload.added = 'v0'";
    let mut scan = dataset.scan();
    scan.project(&columns).unwrap();
    scan.filter(predicate).unwrap();
    scan.materialization_style(style);
    let batch = scan.try_into_batch().await.unwrap();
    let ids = batch["id"].as_any().downcast_ref::<Int32Array>().unwrap();
    assert_eq!(ids.values().as_ref(), &[1]);

    assert_eq!(
        dataset
            .count_rows(Some(predicate.to_string()))
            .await
            .unwrap(),
        1
    );
}

/// An all-null column is added without writing data, so the version check cannot
/// rely on the file writer alone; a column with data is checked before it is written.
#[rstest]
#[case::v2_2(LanceFileVersion::V2_2, false)]
#[case::v2_3(LanceFileVersion::V2_3, true)]
#[tokio::test]
async fn add_decimal32_and_decimal64_columns_requires_2_3(
    #[case] version: LanceFileVersion,
    #[case] is_supported: bool,
    #[values(false, true)] is_all_nulls: bool,
) {
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(
            vec![Ok(RecordBatch::try_from_iter([(
                "id",
                Arc::new(Int32Array::from(vec![0, 1, 2])) as ArrayRef,
            )])
            .unwrap())],
            Arc::new(ArrowSchema::new(vec![ArrowField::new(
                "id",
                DataType::Int32,
                true,
            )])),
        ),
        "memory://",
        Some(WriteParams {
            data_storage_version: Some(version),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let d32: ArrayRef = Arc::new(
        Decimal32Array::from(vec![Some(-999_999_999), None, Some(12)])
            .with_precision_and_scale(9, 2)
            .unwrap(),
    );
    let d64: ArrayRef = Arc::new(
        Decimal64Array::from(vec![None, Some(999_999_999_999_999_999), Some(-7)])
            .with_precision_and_scale(18, 2)
            .unwrap(),
    );
    let added = RecordBatch::try_from_iter([("d32", d32), ("d64", d64)]).unwrap();
    let transform = if is_all_nulls {
        NewColumnTransform::AllNulls(added.schema())
    } else {
        NewColumnTransform::Reader(Box::new(RecordBatchIterator::new(
            vec![Ok(added.clone())],
            added.schema(),
        )))
    };
    let result = dataset.add_columns(transform, None, None).await;

    if !is_supported {
        let error = result.unwrap_err();
        assert!(
            matches!(error, crate::Error::InvalidInput { .. }),
            "{error}"
        );
        let message = error.to_string();
        assert!(
            message.contains("'d32'")
                && message.contains("Decimal32(9, 2)")
                && message.contains("require data storage version 2.3"),
            "{message}"
        );
        return;
    }
    result.unwrap();
    let scanned = dataset
        .scan()
        .project(&["d32", "d64"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    if is_all_nulls {
        assert_eq!(scanned.schema(), added.schema());
        assert_eq!(scanned["d32"].null_count(), 3);
        assert_eq!(scanned["d64"].null_count(), 3);
    } else {
        assert_eq!(scanned, added);
    }
}

/// Released clients refuse feature bit 23, so the bit is what keeps them from
/// reading or appending to a table whose schema they cannot parse. It stays set
/// after the column is dropped and after restoring a version from before it.
#[tokio::test]
async fn decimal32_and_decimal64_set_a_sticky_feature_flag() {
    use lance_table::feature_flags::FLAG_DECIMAL32_AND_DECIMAL64;

    let has_flag = |dataset: &Dataset| {
        let manifest = dataset.manifest();
        (
            manifest.reader_feature_flags & FLAG_DECIMAL32_AND_DECIMAL64 != 0,
            manifest.writer_feature_flags & FLAG_DECIMAL32_AND_DECIMAL64 != 0,
        )
    };
    let ids =
        RecordBatch::try_from_iter([("id", Arc::new(Int32Array::from(vec![0, 1])) as ArrayRef)])
            .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(ids.clone())], ids.schema()),
        "memory://",
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_3),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(has_flag(&dataset), (false, false));

    let added = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "price",
        DataType::Struct(Fields::from(vec![ArrowField::new(
            "amount",
            DataType::Decimal64(18, 2),
            true,
        )])),
        true,
    )]));
    dataset
        .add_columns(NewColumnTransform::AllNulls(added), None, None)
        .await
        .unwrap();
    assert_eq!(has_flag(&dataset), (true, true));

    dataset.drop_columns(&["price"]).await.unwrap();
    assert_eq!(has_flag(&dataset), (true, true));

    let mut first = dataset.checkout_version(1).await.unwrap();
    assert_eq!(has_flag(&first), (false, false));
    first.restore().await.unwrap();
    assert_eq!(has_flag(&first), (true, true));
}

/// Rows appended without `s.a` keep their struct when `s.b` is dropped: a 2.0 file
/// stores the struct itself, and later versions refuse the drop until the fragment
/// is rewritten.
#[rstest]
#[tokio::test]
async fn test_drop_only_child_stored_by_a_fragment(
    #[values(LanceFileVersion::V2_0, LanceFileVersion::V2_1, LanceFileVersion::V2_2)]
    version: LanceFileVersion,
) -> crate::Result<()> {
    let batch = |children: Vec<(&str, ArrayRef)>| -> crate::Result<RecordBatch> {
        let children = children
            .into_iter()
            .map(|(name, values)| (name, values, true));
        let s = StructArray::from(RecordBatch::try_from_iter_with_nullable(children)?);
        Ok(RecordBatch::try_from_iter_with_nullable([(
            "s",
            Arc::new(s) as ArrayRef,
            true,
        )])?)
    };
    let ints = |values: Vec<Option<i32>>| Arc::new(Int32Array::from(values)) as ArrayRef;
    let full = batch(vec![
        ("a", ints(vec![Some(1), Some(2)])),
        ("b", ints(vec![Some(10), Some(20)])),
    ])?;
    let only_b = batch(vec![("b", ints(vec![Some(30), Some(40)]))])?;
    let expected = batch(vec![("a", ints(vec![Some(1), Some(2), None, None]))])?;

    let dir = TempStrDir::default();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(full.clone())], full.schema()),
        &dir,
        Some(WriteParams {
            data_storage_version: Some(version),
            ..Default::default()
        }),
    )
    .await?;
    let mut stale = dataset.clone();
    dataset
        .append(
            RecordBatchIterator::new([Ok(only_b.clone())], only_b.schema()),
            None,
        )
        .await?;

    if version != LanceFileVersion::V2_0 {
        let before = dataset.scan().try_into_batch().await?;
        // The stale handle plans without the appended fragment, so the commit has
        // to check again.
        assert!(stale.plan_drop_columns(&["s.b"]).is_ok());
        for handle in [&mut dataset, &mut stale] {
            let error = handle.drop_columns(&["s.b"]).await.unwrap_err();
            assert!(
                matches!(error, crate::Error::InvalidInput { .. }),
                "{error}"
            );
            assert!(
                error
                    .to_string()
                    .contains("Cannot drop the only children of \"s\" that fragment 1"),
                "{error}"
            );
        }
        dataset = Dataset::open(&dir).await?;
        assert_eq!(dataset.scan().try_into_batch().await?, before);
        compact_files(&mut dataset, CompactionOptions::default(), None).await?;
    }
    dataset.drop_columns(&["s.b"]).await?;
    assert_eq!(dataset.scan().try_into_batch().await?, expected);
    assert_eq!(dataset.count_rows(Some("s IS NOT NULL".into())).await?, 4);
    Ok(())
}

#[rstest]
#[case::struct_child("struct_child", "s.b")]
#[case::list_struct_child("list_struct_child", "items.item.b")]
#[case::list_struct_renamed_item_child("list_struct_renamed_item_child", "items.item.b")]
#[case::large_list_struct_child("large_list_struct_child", "items.item.b")]
#[case::fixed_size_list_struct_child("fixed_size_list_struct_child", "items.item.b")]
#[case::non_nullable_nested_struct("non_nullable_nested_struct", "s.t")]
#[tokio::test]
async fn test_add_columns_all_nulls_rejects_non_nullable_nested_child(
    #[case] case: &str,
    #[case] expected_path: &str,
    #[values(LanceFileVersion::V2_2, LanceFileVersion::V2_3)] version: LanceFileVersion,
) {
    use crate::Error;
    use arrow_array::LargeListArray;
    use arrow_buffer::OffsetBuffer;

    let dir = TempStrDir::default();
    let a_fields = Fields::from(vec![ArrowField::new("a", DataType::Int32, true)]);
    let (initial_batch, added_schema) = match case {
        "struct_child" | "non_nullable_nested_struct" => {
            let s = StructArray::new(
                a_fields.clone(),
                vec![Arc::new(Int32Array::from(vec![1, 2])) as ArrayRef],
                None,
            );
            let schema = Arc::new(ArrowSchema::new(vec![
                ArrowField::new("id", DataType::Int32, false),
                ArrowField::new("s", DataType::Struct(a_fields), true),
            ]));
            let batch = RecordBatch::try_new(
                schema,
                vec![Arc::new(Int32Array::from(vec![0, 1])), Arc::new(s)],
            )
            .unwrap();
            let child = if case == "struct_child" {
                ArrowField::new("b", DataType::Int32, false)
            } else {
                ArrowField::new(
                    "t",
                    DataType::Struct(Fields::from(vec![ArrowField::new(
                        "c",
                        DataType::Int32,
                        true,
                    )])),
                    false,
                )
            };
            let added = Arc::new(ArrowSchema::new(vec![ArrowField::new(
                "s",
                DataType::Struct(Fields::from(vec![child])),
                true,
            )]));
            (batch, added)
        }
        "list_struct_child"
        | "list_struct_renamed_item_child"
        | "large_list_struct_child"
        | "fixed_size_list_struct_child" => {
            let item_struct = Arc::new(StructArray::new(
                a_fields.clone(),
                vec![Arc::new(Int32Array::from(vec![1, 2])) as ArrayRef],
                None,
            ));
            let item_field = Arc::new(ArrowField::new("item", DataType::Struct(a_fields), true));
            let is_large = case == "large_list_struct_child";
            let is_fixed = case == "fixed_size_list_struct_child";
            let (items_col, items_type): (ArrayRef, DataType) = if is_fixed {
                (
                    Arc::new(FixedSizeListArray::new(
                        item_field.clone(),
                        1,
                        item_struct,
                        None,
                    )),
                    DataType::FixedSizeList(item_field, 1),
                )
            } else if is_large {
                (
                    Arc::new(LargeListArray::new(
                        item_field.clone(),
                        OffsetBuffer::<i64>::from_lengths([1, 1]),
                        item_struct,
                        None,
                    )),
                    DataType::LargeList(item_field),
                )
            } else {
                (
                    Arc::new(ListArray::new(
                        item_field.clone(),
                        OffsetBuffer::<i32>::from_lengths([1, 1]),
                        item_struct,
                        None,
                    )),
                    DataType::List(item_field),
                )
            };
            let schema = Arc::new(ArrowSchema::new(vec![
                ArrowField::new("id", DataType::Int32, false),
                ArrowField::new("items", items_type, true),
            ]));
            let batch = RecordBatch::try_new(
                schema,
                vec![Arc::new(Int32Array::from(vec![0, 1])), items_col],
            )
            .unwrap();
            let incoming_item_name = if case == "list_struct_renamed_item_child" {
                "element"
            } else {
                "item"
            };
            let added_item = Arc::new(ArrowField::new(
                incoming_item_name,
                DataType::Struct(Fields::from(vec![ArrowField::new(
                    "b",
                    DataType::Int32,
                    false,
                )])),
                true,
            ));
            let added_type = if is_fixed {
                DataType::FixedSizeList(added_item, 1)
            } else if is_large {
                DataType::LargeList(added_item)
            } else {
                DataType::List(added_item)
            };
            let added = Arc::new(ArrowSchema::new(vec![ArrowField::new(
                "items", added_type, true,
            )]));
            (batch, added)
        }
        _ => unreachable!(),
    };

    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(initial_batch.clone())], initial_batch.schema()),
        &dir,
        Some(WriteParams {
            max_rows_per_file: 1,
            data_storage_version: Some(version),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.fragments().len(), 2);

    let err = dataset
        .add_columns(NewColumnTransform::AllNulls(added_schema), None, None)
        .await
        .unwrap_err();
    assert!(matches!(err, Error::InvalidInput { .. }), "{err:?}");
    let message = err.to_string();
    assert!(message.contains(expected_path), "{message}");

    let reopened = Dataset::open(&dir).await.unwrap();
    assert_eq!(reopened.version().version, 1);
    let scanned = reopened.scan().try_into_batch().await.unwrap();
    assert_eq!(scanned.num_rows(), 2);

    // Control assertions: adding a brand-new nullable container with a non-nullable
    // child succeeds, and adding a nullable child under an existing non-nullable
    // struct succeeds.
    if case == "struct_child" {
        let new_nullable_struct = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "s",
            DataType::Struct(Fields::from(vec![ArrowField::new(
                "t",
                DataType::Struct(Fields::from(vec![ArrowField::new(
                    "c",
                    DataType::Int32,
                    false,
                )])),
                true,
            )])),
            true,
        )]));
        dataset
            .add_columns(
                NewColumnTransform::AllNulls(new_nullable_struct),
                None,
                None,
            )
            .await
            .unwrap();
        let scanned = dataset.scan().try_into_batch().await.unwrap();
        let s = scanned
            .column_by_name("s")
            .unwrap()
            .as_any()
            .downcast_ref::<StructArray>()
            .unwrap();
        assert_eq!(s.column_by_name("t").unwrap().null_count(), 2);

        let non_null_dir = TempStrDir::default();
        let r_fields = Fields::from(vec![ArrowField::new("a", DataType::Int32, true)]);
        let r_arr = StructArray::new(
            r_fields.clone(),
            vec![Arc::new(Int32Array::from(vec![1, 2])) as ArrayRef],
            None,
        );
        let r_batch = RecordBatch::try_new(
            Arc::new(ArrowSchema::new(vec![
                ArrowField::new("id", DataType::Int32, false),
                ArrowField::new("r", DataType::Struct(r_fields), false),
            ])),
            vec![Arc::new(Int32Array::from(vec![0, 1])), Arc::new(r_arr)],
        )
        .unwrap();
        let mut r_dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(r_batch.clone())], r_batch.schema()),
            &non_null_dir,
            Some(WriteParams {
                data_storage_version: Some(version),
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let add_nullable_under_non_null = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "r",
            DataType::Struct(Fields::from(vec![ArrowField::new(
                "b",
                DataType::Int32,
                true,
            )])),
            false,
        )]));
        r_dataset
            .add_columns(
                NewColumnTransform::AllNulls(add_nullable_under_non_null),
                None,
                None,
            )
            .await
            .unwrap();
        let scanned = r_dataset.scan().try_into_batch().await.unwrap();
        assert_eq!(scanned.num_rows(), 2);
    }
}

#[rstest]
#[case::struct_v2_0(false, LanceFileVersion::V2_0)]
#[case::struct_v2_1(false, LanceFileVersion::V2_1)]
#[case::struct_v2_2(false, LanceFileVersion::V2_2)]
#[case::struct_v2_3(false, LanceFileVersion::V2_3)]
#[case::list_struct_v2_2(true, LanceFileVersion::V2_2)]
#[tokio::test]
async fn test_commit_append_rejects_missing_non_nullable_nested_child(
    #[case] is_list: bool,
    #[case] version: LanceFileVersion,
) {
    use crate::Error;
    use crate::dataset::WriteDestination;
    use crate::dataset::fragment::FileFragment;
    use crate::dataset::transaction::Operation;
    use arrow_buffer::OffsetBuffer;

    let dir = TempStrDir::default();
    let full_child_fields = Fields::from(vec![
        ArrowField::new("a", DataType::Int32, true),
        ArrowField::new("b", DataType::Int32, false),
    ]);
    let narrow_child_fields = Fields::from(vec![ArrowField::new("a", DataType::Int32, true)]);
    let (full_batch, narrow_batch) = if is_list {
        let full_struct = Arc::new(StructArray::new(
            full_child_fields.clone(),
            vec![
                Arc::new(Int32Array::from(vec![Some(10), Some(20)])) as ArrayRef,
                Arc::new(Int32Array::from(vec![100, 200])) as ArrayRef,
            ],
            None,
        ));
        let full_item = Arc::new(ArrowField::new(
            "item",
            DataType::Struct(full_child_fields),
            true,
        ));
        let full_list = ListArray::new(
            full_item.clone(),
            OffsetBuffer::<i32>::from_lengths([1, 1]),
            full_struct,
            None,
        );
        let full_schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int32, false),
            ArrowField::new("items", DataType::List(full_item), true),
        ]));
        let full = RecordBatch::try_new(
            full_schema,
            vec![Arc::new(Int32Array::from(vec![1, 2])), Arc::new(full_list)],
        )
        .unwrap();

        let narrow_struct = Arc::new(StructArray::new(
            narrow_child_fields.clone(),
            vec![Arc::new(Int32Array::from(vec![Some(30), Some(40)])) as ArrayRef],
            None,
        ));
        let narrow_item = Arc::new(ArrowField::new(
            "item",
            DataType::Struct(narrow_child_fields),
            true,
        ));
        let narrow_list = ListArray::new(
            narrow_item.clone(),
            OffsetBuffer::<i32>::from_lengths([1, 1]),
            narrow_struct,
            None,
        );
        let narrow_schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int32, false),
            ArrowField::new("items", DataType::List(narrow_item), true),
        ]));
        let narrow = RecordBatch::try_new(
            narrow_schema,
            vec![
                Arc::new(Int32Array::from(vec![3, 4])),
                Arc::new(narrow_list),
            ],
        )
        .unwrap();
        (full, narrow)
    } else {
        let full_s = StructArray::new(
            full_child_fields.clone(),
            vec![
                Arc::new(Int32Array::from(vec![Some(10), Some(20)])) as ArrayRef,
                Arc::new(Int32Array::from(vec![100, 200])) as ArrayRef,
            ],
            None,
        );
        let full_schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int32, false),
            ArrowField::new("s", DataType::Struct(full_child_fields), true),
        ]));
        let full = RecordBatch::try_new(
            full_schema,
            vec![Arc::new(Int32Array::from(vec![1, 2])), Arc::new(full_s)],
        )
        .unwrap();

        let narrow_s = StructArray::new(
            narrow_child_fields.clone(),
            vec![Arc::new(Int32Array::from(vec![Some(30), Some(40)])) as ArrayRef],
            None,
        );
        let narrow_schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int32, false),
            ArrowField::new("s", DataType::Struct(narrow_child_fields), true),
        ]));
        let narrow = RecordBatch::try_new(
            narrow_schema,
            vec![Arc::new(Int32Array::from(vec![3, 4])), Arc::new(narrow_s)],
        )
        .unwrap();
        (full, narrow)
    };

    let params = WriteParams {
        max_rows_per_file: 1,
        data_storage_version: Some(version),
        ..Default::default()
    };
    let dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(full_batch.clone())], full_batch.schema()),
        &dir,
        Some(params.clone()),
    )
    .await
    .unwrap();
    assert_eq!(dataset.fragments().len(), 2);

    let bad_fragments = FileFragment::create_fragments(
        &dir,
        RecordBatchIterator::new(vec![Ok(narrow_batch.clone())], narrow_batch.schema()),
        Some(params.clone()),
    )
    .await
    .unwrap();
    let err = Dataset::commit(
        WriteDestination::Dataset(Arc::new(dataset)),
        Operation::Append {
            fragments: bad_fragments,
        },
        Some(1),
        None,
        None,
        Arc::new(Default::default()),
        false,
    )
    .await
    .unwrap_err();
    assert!(matches!(err, Error::InvalidInput { .. }), "{err:?}");
    assert!(err.to_string().contains("\"b\""), "{err}");

    let reopened = Dataset::open(&dir).await.unwrap();
    assert_eq!(reopened.version().version, 1);
    assert_eq!(
        reopened.scan().try_into_batch().await.unwrap().num_rows(),
        2
    );

    // Control: omitting the entire nullable container still succeeds.
    let id_only = full_batch.project(&[0]).unwrap();
    let ok_fragments = FileFragment::create_fragments(
        &dir,
        RecordBatchIterator::new(vec![Ok(id_only.clone())], id_only.schema()),
        Some(params),
    )
    .await
    .unwrap();
    let appended = Dataset::commit(
        WriteDestination::Dataset(Arc::new(reopened)),
        Operation::Append {
            fragments: ok_fragments,
        },
        Some(1),
        None,
        None,
        Arc::new(Default::default()),
        false,
    )
    .await
    .unwrap();
    let scanned = appended.scan().try_into_batch().await.unwrap();
    assert_eq!(scanned.num_rows(), 4);
    assert_eq!(scanned.column(1).null_count(), 2);
}

#[tokio::test]
async fn test_commit_composite_rejects_unstored_non_nullable_nested_child() {
    use crate::Error;
    use crate::dataset::CommitBuilder;
    use crate::dataset::transaction::{Operation, Transaction};
    use lance_core::datatypes::Field as LanceField;
    use lance_table::transaction::action::{
        Action, AddField, CompositeOperation, FieldRef, UserStep,
    };

    let dir = TempStrDir::default();
    let s_fields = Fields::from(vec![ArrowField::new("a", DataType::Int32, true)]);
    let s = StructArray::new(
        s_fields.clone(),
        vec![Arc::new(Int32Array::from(vec![10, 20])) as ArrayRef],
        None,
    );
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        ArrowField::new("s", DataType::Struct(s_fields), true),
    ]));
    let batch = RecordBatch::try_new(
        schema,
        vec![Arc::new(Int32Array::from(vec![0, 1])), Arc::new(s)],
    )
    .unwrap();
    let dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
        &dir,
        Some(WriteParams {
            max_rows_per_file: 1,
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let s_id = dataset.schema().field("s").unwrap().id;
    let read_version = dataset.version().version;
    let txn = Transaction::new(
        read_version,
        Operation::CompositeOperation(CompositeOperation::new(vec![UserStep::new(
            "add-non-null-child",
            vec![Action::AddField(
                AddField::new(
                    0,
                    LanceField::try_from(ArrowField::new("b", DataType::Int32, false)).unwrap(),
                )
                .with_parent(FieldRef::Committed(s_id)),
            )],
        )])),
        None,
    );

    let err = CommitBuilder::new(Arc::new(dataset))
        .with_experimental_composite_operations(true)
        .execute(txn)
        .await
        .unwrap_err();
    assert!(matches!(err, Error::InvalidInput { .. }), "{err:?}");
    let message = err.to_string();
    assert!(message.contains("non-nullable field"), "{message}");
    assert!(message.contains("\"b\""), "{message}");

    let reopened = Dataset::open(&dir).await.unwrap();
    assert_eq!(reopened.version().version, 1);
    assert_eq!(
        reopened.scan().try_into_batch().await.unwrap().num_rows(),
        2
    );
}

#[rstest]
#[case::list("list")]
#[case::large_list("large_list")]
#[case::fixed_size_list("fixed_size_list")]
#[tokio::test]
async fn test_filtered_scan_list_fixed_size_list_struct(#[case] kind: &str) {
    use arrow_array::LargeListArray;
    use arrow_array::cast::AsArray;
    use arrow_array::types::Int32Type;
    use arrow_buffer::OffsetBuffer;

    let dir = TempStrDir::default();
    let struct_fields = Fields::from(vec![
        ArrowField::new("a", DataType::Int32, true),
        ArrowField::new("b", DataType::Int32, true),
    ]);
    let structs = Arc::new(StructArray::new(
        struct_fields.clone(),
        vec![
            Arc::new(Int32Array::from(vec![10, 11])) as ArrayRef,
            Arc::new(Int32Array::from(vec![20, 21])) as ArrayRef,
        ],
        None,
    ));
    let fixed = Arc::new(FixedSizeListArray::new(
        Arc::new(ArrowField::new(
            "item",
            DataType::Struct(struct_fields),
            true,
        )),
        1,
        structs,
        None,
    )) as ArrayRef;
    let items: ArrayRef = match kind {
        "list" => Arc::new(ListArray::new(
            Arc::new(ArrowField::new("item", fixed.data_type().clone(), true)),
            OffsetBuffer::<i32>::from_lengths([1, 1]),
            fixed,
            None,
        )),
        "large_list" => Arc::new(LargeListArray::new(
            Arc::new(ArrowField::new("item", fixed.data_type().clone(), true)),
            OffsetBuffer::<i64>::from_lengths([1, 1]),
            fixed,
            None,
        )),
        "fixed_size_list" => fixed,
        other => unreachable!("unexpected kind: {other}"),
    };
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        ArrowField::new("items", items.data_type().clone(), true),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(Int32Array::from(vec![0, 1])), items],
    )
    .unwrap();
    let dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema.clone()),
        &dir,
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let out = dataset
        .scan()
        .filter("items IS NOT NULL AND id = 1")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(out.num_rows(), 1);
    assert_eq!(
        out.schema().as_ref(),
        schema.as_ref(),
        "filtered scan dropped subfield b (kind={kind})"
    );
    let fsl_array = match kind {
        "list" => out
            .column_by_name("items")
            .unwrap()
            .as_any()
            .downcast_ref::<ListArray>()
            .unwrap()
            .values()
            .clone(),
        "large_list" => out
            .column_by_name("items")
            .unwrap()
            .as_any()
            .downcast_ref::<LargeListArray>()
            .unwrap()
            .values()
            .clone(),
        "fixed_size_list" => out.column_by_name("items").unwrap().clone(),
        other => unreachable!("unexpected kind: {other}"),
    };
    let fsl = fsl_array
        .as_any()
        .downcast_ref::<FixedSizeListArray>()
        .unwrap();
    let s = fsl.values().as_struct();
    assert_eq!(
        s.column_by_name("a")
            .unwrap()
            .as_primitive::<Int32Type>()
            .values()
            .as_ref(),
        &[11]
    );
    assert_eq!(
        s.column_by_name("b")
            .unwrap()
            .as_primitive::<Int32Type>()
            .values()
            .as_ref(),
        &[21]
    );
}

#[rstest]
#[case::primary(false)]
#[case::registered_base(true)]
#[tokio::test]
async fn add_columns_bounds_fragment_reads(#[case] registered: bool) -> crate::Result<()> {
    let dir = tempfile::tempdir()?;
    let uri = file_object_store_uri(dir.path());
    write_dataset(&uri, 4).await;
    let reads = Arc::new(DelayedDeletionReads::new(Duration::from_millis(10)));
    let clone_dir = TempStrDir::default();
    let mut dataset = if registered {
        let mut source = Dataset::open(&uri).await?;
        source
            .shallow_clone(clone_dir.as_str(), source.version_id(), None)
            .await?;
        DatasetBuilder::from_uri(clone_dir.as_str())
            .with_store_params(StorageParams {
                io_parallelism: Some(4),
                ..Default::default()
            })
            .with_base_store_params(
                &uri,
                StorageParams {
                    io_parallelism: Some(2),
                    backend_wrappers: vec![reads.clone()],
                    ..Default::default()
                },
            )
            .load()
            .await?
    } else {
        open_dataset(&uri, 2, reads.clone()).await
    };
    dataset
        .add_columns(
            NewColumnTransform::SqlExpressions(vec![("copy".into(), "id".into())]),
            None,
            None,
        )
        .await?;

    // Each fragment loads one deletion vector from the cold store.
    assert_eq!(reads.peak(), 2, "peak concurrent fragment reads");
    let batch = dataset.scan().try_into_batch().await?;
    assert_eq!(
        batch["copy"].as_primitive::<Int32Type>().values().as_ref(),
        [1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15]
    );
    Ok(())
}

#[tokio::test]
async fn add_columns_cleans_up_in_flight_fragments() -> crate::Result<()> {
    let dir = tempfile::tempdir()?;
    let uri = file_object_store_uri(dir.path());
    write_dataset(&uri, 4).await;
    let reads = Arc::new(DelayedDeletionReads::new(Duration::from_millis(10)));
    let mut dataset = open_dataset(&uri, 2, reads).await;
    let files = || {
        std::fs::read_dir(dir.path().join("data"))
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .collect::<std::collections::BTreeSet<_>>()
    };
    let before = files();
    let output_schema = Arc::new(ArrowSchema::new(vec![Field::new(
        "copy",
        DataType::Int32,
        true,
    )]));
    let schema = output_schema.clone();
    let udf = BatchUDF {
        mapper: Box::new(move |batch| {
            // Fail on the second live row of the third fragment, after starting its writer.
            if batch["id"]
                .as_primitive::<Int32Type>()
                .values()
                .contains(&10)
            {
                return Err(crate::Error::invalid_input("injected UDF failure"));
            }
            Ok(RecordBatch::try_new(
                schema.clone(),
                vec![batch["id"].clone()],
            )?)
        }),
        output_schema,
        result_checkpoint: None,
    };
    let error = dataset
        .add_columns(NewColumnTransform::BatchUDF(udf), None, Some(1))
        .await
        .unwrap_err();
    assert!(
        matches!(error, crate::Error::InvalidInput { .. }),
        "{error}"
    );
    assert!(
        error.to_string().contains("injected UDF failure"),
        "{error}"
    );
    assert_eq!(files(), before);
    Ok(())
}

#[rstest]
#[case::primary(false)]
#[case::registered_base(true)]
#[tokio::test]
async fn add_columns_bounds_data_file_reads(#[case] registered: bool) -> crate::Result<()> {
    let dir = tempfile::tempdir()?;
    let uri = file_object_store_uri(dir.path());
    write_dataset(&uri, 4).await;
    let mut prep = Dataset::open(&uri).await?;
    prep.add_columns(
        NewColumnTransform::SqlExpressions(vec![("extra".into(), "id + id".into())]),
        None,
        None,
    )
    .await?;
    prep.add_columns(
        NewColumnTransform::SqlExpressions(vec![("extra2".into(), "extra + id".into())]),
        None,
        None,
    )
    .await?;
    assert!(
        prep.get_fragments()
            .iter()
            .all(|fragment| fragment.metadata().files.len() == 3),
        "expected 3 data files per fragment"
    );

    let reads = Arc::new(DelayedDeletionReads::new_for_data(Duration::from_millis(
        20,
    )));
    let clone_dir = TempStrDir::default();
    let mut dataset = if registered {
        prep.shallow_clone(clone_dir.as_str(), prep.version_id(), None)
            .await?;
        DatasetBuilder::from_uri(clone_dir.as_str())
            .with_store_params(StorageParams {
                io_parallelism: Some(4),
                ..Default::default()
            })
            .with_base_store_params(
                &uri,
                StorageParams {
                    io_parallelism: Some(2),
                    backend_wrappers: vec![reads.clone()],
                    ..Default::default()
                },
            )
            .with_session(Arc::new(Session::default()))
            .load()
            .await?
    } else {
        open_dataset(&uri, 2, reads.clone()).await
    };
    dataset
        .add_columns(
            NewColumnTransform::SqlExpressions(vec![("sum".into(), "id + extra + extra2".into())]),
            None,
            Some(1),
        )
        .await?;

    assert!(
        reads.reads() >= 12,
        "expected reads across all 12 data files, got {}",
        reads.reads()
    );
    assert_eq!(reads.peak(), 2, "peak concurrent data-file reads");
    let batch = dataset.scan().try_into_batch().await?;
    assert_eq!(
        batch["sum"].as_primitive::<Int32Type>().values().as_ref(),
        [6, 12, 18, 30, 36, 42, 54, 60, 66, 78, 84, 90]
    );
    Ok(())
}

#[tokio::test]
async fn add_columns_aborts_without_launching_doomed_fragments() -> crate::Result<()> {
    let dir = tempfile::tempdir()?;
    let uri = file_object_store_uri(dir.path());
    write_dataset(&uri, 6).await;
    let initial = Dataset::open(&uri).await?;
    let frag0_file = initial.get_fragments()[0].metadata().files[0].path.clone();
    // Gate fragment 0's data-file reads until fragment 1 fails while
    // fragment 0 sits ahead of it in FuturesOrdered.
    let (release_frag0, frag0_gate) = tokio::sync::watch::channel(false);
    let reads = Arc::new(DelayedDeletionReads::new_for_file_gated(
        frag0_file, frag0_gate,
    ));
    let mut dataset = open_dataset(&uri, 2, reads).await;
    let files = || {
        std::fs::read_dir(dir.path().join("data"))
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .collect::<BTreeSet<_>>()
    };
    let before = files();

    let seen_fragments = Arc::new(Mutex::new(BTreeSet::new()));
    let mapper_calls = Arc::new(AtomicUsize::new(0));
    let output_schema = Arc::new(ArrowSchema::new(vec![Field::new(
        "copy",
        DataType::Int32,
        true,
    )]));
    let schema = output_schema.clone();
    let seen = seen_fragments.clone();
    let calls = mapper_calls.clone();
    let udf = BatchUDF {
        mapper: Box::new(move |batch| {
            calls.fetch_add(1, Ordering::SeqCst);
            let ids = batch["id"].as_primitive::<Int32Type>().values();
            for &id in ids.iter() {
                seen.lock().unwrap().insert(id / 4);
            }
            // Fail on the first live row of fragment 1.
            if ids.contains(&5) {
                let _ = release_frag0.send(true);
                return Err(crate::Error::invalid_input("injected UDF failure"));
            }
            Ok(RecordBatch::try_new(
                schema.clone(),
                vec![batch["id"].clone()],
            )?)
        }),
        output_schema,
        result_checkpoint: None,
    };

    let error = dataset
        .add_columns(NewColumnTransform::BatchUDF(udf), None, Some(1))
        .await
        .unwrap_err();
    assert!(
        matches!(error, crate::Error::InvalidInput { .. }),
        "{error}"
    );
    assert!(
        error.to_string().contains("injected UDF failure"),
        "{error}"
    );

    let seen = seen_fragments.lock().unwrap();
    assert!(seen.contains(&1), "expected failing fragment 1 to run");
    assert!(
        seen.iter().all(|&frag| frag < 2),
        "expected no doomed fragments (>= 2) to launch after error, saw {seen:?}"
    );
    assert!(
        mapper_calls.load(Ordering::SeqCst) <= 2,
        "expected prompt cooperative abort, got {} mapper calls",
        mapper_calls.load(Ordering::SeqCst)
    );
    assert_eq!(files(), before);
    Ok(())
}

#[tokio::test]
async fn add_columns_variable_width_output_stays_serial() -> crate::Result<()> {
    let dir = tempfile::tempdir()?;
    let uri = file_object_store_uri(dir.path());
    write_dataset(&uri, 8).await;
    let reads = Arc::new(DelayedDeletionReads::new(Duration::from_millis(10)));
    let mut dataset = open_dataset(&uri, 8, reads.clone()).await;
    let output_schema = Arc::new(ArrowSchema::new(vec![Field::new(
        "payload",
        DataType::Binary,
        true,
    )]));
    let schema = output_schema.clone();
    let udf = BatchUDF {
        mapper: Box::new(move |batch| {
            let values = vec![7_u8; 16];
            let output = BinaryArray::from_iter_values((0..batch.num_rows()).map(|_| &values));
            Ok(RecordBatch::try_new(
                schema.clone(),
                vec![Arc::new(output)],
            )?)
        }),
        output_schema,
        result_checkpoint: None,
    };
    dataset
        .add_columns(NewColumnTransform::BatchUDF(udf), None, Some(1))
        .await?;
    assert_eq!(
        reads.peak(),
        1,
        "variable-width output must stay serial to bound updater buffering"
    );
    assert_eq!(dataset.count_rows(None).await?, 24);
    Ok(())
}

#[tokio::test]
async fn add_columns_wide_fixed_width_output_bounds_concurrency_below_io_parallelism()
-> crate::Result<()> {
    const PAYLOAD_BYTES: i32 = 3 * 1024 * 1024;
    let dir = tempfile::tempdir()?;
    let uri = file_object_store_uri(dir.path());
    write_dataset(&uri, 8).await;
    let reads = Arc::new(DelayedDeletionReads::new(Duration::from_millis(10)));
    let mut dataset = open_dataset(&uri, 8, reads.clone()).await;
    let output_schema = Arc::new(ArrowSchema::new(vec![Field::new(
        "payload",
        DataType::FixedSizeBinary(PAYLOAD_BYTES),
        true,
    )]));
    let schema = output_schema.clone();
    let udf = BatchUDF {
        mapper: Box::new(move |batch| {
            let output = FixedSizeBinaryArray::try_new(
                PAYLOAD_BYTES,
                arrow_buffer::Buffer::from_vec(vec![
                    42_u8;
                    batch.num_rows() * PAYLOAD_BYTES as usize
                ]),
                None,
            )?;
            Ok(RecordBatch::try_new(
                schema.clone(),
                vec![Arc::new(output)],
            )?)
        }),
        output_schema,
        result_checkpoint: None,
    };
    dataset
        .add_columns(NewColumnTransform::BatchUDF(udf), None, Some(1))
        .await?;
    assert!(
        reads.peak() <= 2,
        "wide fixed-width output peak {} must stay bounded below io_parallelism=8",
        reads.peak()
    );
    let batch = dataset
        .scan()
        .project(&["payload"])?
        .try_into_batch()
        .await?;
    assert_eq!(batch.num_rows(), 24);
    let payloads = batch["payload"].as_fixed_size_binary();
    assert!(
        (0..payloads.len()).all(|i| payloads.value(i).len() == PAYLOAD_BYTES as usize),
        "expected every row to hold a 3 MiB payload"
    );
    Ok(())
}

#[tokio::test]
async fn add_columns_wide_fixed_width_input_bounds_concurrency_below_io_parallelism()
-> crate::Result<()> {
    const NUM_FRAGMENTS: usize = 12;
    const ROWS_PER_FRAGMENT: usize = 1_024;
    const DIM: i32 = 2_048;

    let dir = tempfile::tempdir()?;
    let uri = file_object_store_uri(dir.path());
    let item = Arc::new(Field::new("item", DataType::Float32, false));
    let input_schema = Arc::new(ArrowSchema::new(vec![Field::new(
        "vector",
        DataType::FixedSizeList(item.clone(), DIM),
        false,
    )]));
    let batch = RecordBatch::try_new(
        input_schema.clone(),
        vec![Arc::new(FixedSizeListArray::try_new(
            item,
            DIM,
            Arc::new(arrow_array::Float32Array::from(vec![
                1.0_f32;
                ROWS_PER_FRAGMENT
                    * DIM as usize
            ])),
            None,
        )?)],
    )?;
    let written = Dataset::write(
        RecordBatchIterator::new(
            std::iter::repeat_n(batch, NUM_FRAGMENTS).map(Ok),
            input_schema,
        ),
        &uri,
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_1),
            max_rows_per_file: ROWS_PER_FRAGMENT,
            ..Default::default()
        }),
    )
    .await?;
    assert_eq!(written.get_fragments().len(), NUM_FRAGMENTS);
    drop(written);

    let reads = Arc::new(DelayedDeletionReads::new_for_data(Duration::from_millis(
        20,
    )));
    let mut dataset = DatasetBuilder::from_uri(&uri)
        .with_store_params(StorageParams {
            io_parallelism: Some(8),
            backend_wrappers: vec![reads.clone()],
            ..Default::default()
        })
        .with_session(Arc::new(Session::default()))
        .load()
        .await?;
    let output_schema = Arc::new(ArrowSchema::new(vec![Field::new(
        "answer",
        DataType::Int32,
        false,
    )]));
    let schema = output_schema.clone();
    let udf = BatchUDF {
        mapper: Box::new(move |batch| {
            let vector = batch["vector"].as_fixed_size_list();
            let values = vector
                .values()
                .as_primitive::<arrow_array::types::Float32Type>();
            assert_eq!(values.value(0), 1.0_f32);
            Ok(RecordBatch::try_new(
                schema.clone(),
                vec![Arc::new(Int32Array::from(vec![42; batch.num_rows()]))],
            )?)
        }),
        output_schema,
        result_checkpoint: None,
    };
    dataset
        .add_columns(NewColumnTransform::BatchUDF(udf), None, Some(8))
        .await?;

    assert!(
        reads.peak() <= 3,
        "wide fixed-width input peak {} must stay bounded below io_parallelism=8",
        reads.peak()
    );
    assert_eq!(
        dataset.count_rows(None).await?,
        NUM_FRAGMENTS * ROWS_PER_FRAGMENT
    );
    let out = dataset
        .scan()
        .project(&["answer"])?
        .try_into_batch()
        .await?;
    let answers = out["answer"].as_primitive::<Int32Type>();
    assert_eq!(answers.len(), NUM_FRAGMENTS * ROWS_PER_FRAGMENT);
    assert!(answers.iter().all(|v| v == Some(42)));
    Ok(())
}

fn str_col(v: &[&str], large: bool) -> ArrayRef {
    if large {
        Arc::new(LargeStringArray::from_iter_values(v.iter().copied()))
    } else {
        Arc::new(StringArray::from_iter_values(v.iter().copied()))
    }
}

fn int_col(v: &[i32], wide: bool) -> ArrayRef {
    if wide {
        Arc::new(Int64Array::from_iter_values(
            v.iter().map(|&x| i64::from(x)),
        ))
    } else {
        Arc::new(Int32Array::from_iter_values(v.iter().copied()))
    }
}

fn map_col(
    k: ArrayRef,
    v: ArrayRef,
    lens: &[usize],
    nulls: Option<NullBuffer>,
    packed: bool,
) -> ArrayRef {
    let mut vf = Field::new("value", v.data_type().clone(), true);
    if packed {
        let kv = ("lance-encoding:packed".into(), "true".into());
        vf = vf.with_metadata(HashMap::from([kv]));
    }
    let ef = Fields::from(vec![Field::new("key", k.data_type().clone(), false), vf]);
    let entries = StructArray::try_new(ef.clone(), vec![k, v], None).unwrap();
    let f = Arc::new(Field::new("entries", DataType::Struct(ef), false));
    let off = OffsetBuffer::from_lengths(lens.iter().copied());
    Arc::new(MapArray::try_new(f, off, entries, nulls, false).unwrap())
}

fn struct_col(cols: &[(&str, ArrayRef)], nullable: bool) -> ArrayRef {
    let f: Fields = cols
        .iter()
        .map(|(n, c)| Field::new(*n, c.data_type().clone(), nullable))
        .collect();
    let a = cols.iter().map(|(_, c)| c.clone()).collect();
    Arc::new(StructArray::try_new(f, a, None).unwrap())
}

fn map_batch(cols: &[(&str, ArrayRef)]) -> RecordBatch {
    let n = cols[0].1.len() as i64;
    let mut f = vec![Field::new("id", DataType::Int64, false)];
    let mut a: Vec<ArrayRef> = vec![Arc::new(Int64Array::from_iter_values(0..n))];
    for (name, col) in cols {
        f.push(Field::new(*name, col.data_type().clone(), true));
        a.push(col.clone());
    }
    RecordBatch::try_new(Arc::new(ArrowSchema::new(f)), a).unwrap()
}

fn cast_alt(path: &str, dt: DataType) -> ColumnAlteration {
    ColumnAlteration::new(path.into()).cast_to(dt)
}

async fn write_v2_2(
    batch: RecordBatch,
    max_rows: usize,
    dir: &TempStrDir,
) -> crate::Result<Dataset> {
    let (frags, schema) = (batch.num_rows().div_ceil(max_rows), batch.schema());
    let params = WriteParams {
        data_storage_version: Some(LanceFileVersion::V2_2),
        max_rows_per_file: max_rows,
        ..Default::default()
    };
    let iter = RecordBatchIterator::new([Ok(batch)], schema);
    let ds = Box::pin(Dataset::write(iter, dir, Some(params))).await?;
    assert_eq!(ds.fragments().len(), frags);
    Ok(ds)
}

async fn alter_and_check_map(
    before: RecordBatch,
    max_rows: usize,
    delete_expr: Option<&str>,
    alts: &[ColumnAlteration],
    expected: &RecordBatch,
) -> crate::Result<()> {
    let dir = TempStrDir::default();
    let mut ds = write_v2_2(before, max_rows, &dir).await?;
    if let Some(expr) = delete_expr {
        Box::pin(ds.delete(expr)).await?;
    }
    Box::pin(ds.alter_columns(alts)).await?;
    let mut ds = Box::pin(Dataset::open(&dir)).await?;
    ds.validate().await?;
    assert_eq!(ds.scan().try_into_batch().await?, *expected);
    let row0 = ds.take(&[0], ds.schema().clone()).await?;
    assert_eq!(row0, expected.slice(0, 1));
    Box::pin(compact_files(&mut ds, CompactionOptions::default(), None)).await?;
    let ds = Box::pin(Dataset::open(&dir)).await?;
    assert_eq!(ds.scan().try_into_batch().await?, *expected);
    Ok(())
}

#[tokio::test]
async fn test_alter_columns_map_partial_cast() -> crate::Result<()> {
    let build = |w: bool| {
        let n = Some(NullBuffer::from(vec![true, true, true, false]));
        let (lens, ks, vs, bs) = (&[1, 1, 0, 0], &["d", "a"], &[0, 1], &["z", "x"]);
        let m_sv = map_col(str_col(ks, false), int_col(vs, w), lens, n.clone(), false);
        let m_ik = map_col(int_col(vs, w), str_col(ks, false), lens, n.clone(), false);
        let ms_v = struct_col(&[("k", int_col(vs, w)), ("v", str_col(bs, false))], true);
        let mk_k = struct_col(&[("a", int_col(vs, w)), ("b", str_col(bs, false))], true);
        let ms = map_col(str_col(ks, w), ms_v, lens, n.clone(), false);
        let mk = map_col(mk_k, int_col(&[9, 10], w), lens, n, false);
        map_batch(&[("m_sv", m_sv), ("m_ik", m_ik), ("ms", ms), ("mk", mk)])
    };
    let alts = [
        cast_alt("m_sv.entries.value", DataType::Int64),
        cast_alt("m_ik.entries.key", DataType::Int64),
        cast_alt("ms.entries.key", DataType::LargeUtf8),
        cast_alt("ms.entries.value.k", DataType::Int64),
        cast_alt("mk.entries.key.a", DataType::Int64),
        cast_alt("mk.entries.value", DataType::Int64),
    ];
    let exp = build(true).slice(1, 3);
    alter_and_check_map(build(false), 2, Some("id = 0"), &alts, &exp).await
}

#[tokio::test]
async fn test_alter_columns_nested_map_partial_cast() -> crate::Result<()> {
    let build = |w: bool| {
        let item = |v: &ArrayRef| Arc::new(Field::new("item", v.data_type().clone(), true));
        let list = |v: ArrayRef| -> ArrayRef {
            let off = OffsetBuffer::from_lengths([1, 0]);
            Arc::new(ListArray::try_new(item(&v), off, v, None).unwrap())
        };
        let (a1, i1) = (str_col(&["a"], false), int_col(&[1], w));
        let m2 = map_col(a1.clone(), i1.clone(), &[1, 0], None, false);
        let m1 = map_col(a1, i1.clone(), &[1], None, false);
        let ms_v = struct_col(&[("k", i1), ("v", str_col(&["x"], false))], true);
        let ms = map_col(str_col(&["a"], w), ms_v, &[1], None, false);
        let sm = struct_col(&[("a", int_col(&[10, 20], w)), ("m", m2.clone())], true);
        let loff = OffsetBuffer::from_lengths([1, 0]);
        let llm: ArrayRef =
            Arc::new(LargeListArray::try_new(item(&m1), loff, m1.clone(), None).unwrap());
        let lsm = list(struct_col(&[("a", int_col(&[7], false)), ("m", ms)], true));
        let f_in = struct_col(&[("a", int_col(&[5, 6], false)), ("m", m2)], true);
        let fslsm: ArrayRef =
            Arc::new(FixedSizeListArray::try_new(item(&f_in), 1, f_in, None).unwrap());
        let mm_in = map_col(int_col(&[1], false), int_col(&[10], w), &[1], None, false);
        let mm = map_col(str_col(&["outer"], false), mm_in, &[1, 0], None, false);
        let lm = list(m1);
        let cols = [
            ("sm", sm),
            ("lm", lm),
            ("llm", llm),
            ("lsm", lsm),
            ("fslsm", fslsm),
            ("mm", mm),
        ];
        map_batch(&cols)
    };
    let alts = [
        cast_alt("sm.a", DataType::Int64),
        cast_alt("sm.m.entries.value", DataType::Int64),
        cast_alt("lm.item.entries.value", DataType::Int64),
        cast_alt("llm.item.entries.value", DataType::Int64),
        cast_alt("lsm.item.m.entries.key", DataType::LargeUtf8),
        cast_alt("lsm.item.m.entries.value.k", DataType::Int64),
        cast_alt("fslsm.item.m.entries.value", DataType::Int64),
        cast_alt("mm.entries.value.entries.value", DataType::Int64),
    ];
    alter_and_check_map(build(false), 1, None, &alts, &build(true)).await
}

#[tokio::test]
async fn test_alter_columns_map_rename_and_cast_same_call() -> crate::Result<()> {
    let (ks, vs) = (str_col(&["a", "b"], false), str_col(&["x", "y"], false));
    let sv0 = struct_col(&[("k", int_col(&[1, 2], false)), ("v", vs.clone())], true);
    let sv1 = struct_col(&[("v", int_col(&[1, 2], true)), ("k", vs)], true);
    let b0 = map_batch(&[("ms", map_col(ks.clone(), sv0, &[1, 1], None, false))]);
    let b1 = map_batch(&[("ms2", map_col(ks, sv1, &[1, 1], None, false))]);
    let alts = [
        cast_alt("ms.entries.value.k", DataType::Int64).rename("v".into()),
        ColumnAlteration::new("ms.entries.value.v".into()).rename("k".into()),
        ColumnAlteration::new("ms".into()).rename("ms2".into()),
    ];
    alter_and_check_map(b0, 1, None, &alts, &b1).await
}

#[tokio::test]
async fn test_alter_columns_map_packed_struct_rename_and_cast() -> crate::Result<()> {
    let build = |w: bool| {
        let val = struct_col(
            &[("a", int_col(&[1, 2], w)), ("b", int_col(&[3, 4], w))],
            false,
        );
        let m = map_col(str_col(&["k1", "k2"], w), val, &[1, 1], None, true);
        map_batch(&[(if w { "mp2" } else { "mp" }, m)])
    };
    let alts = [
        ColumnAlteration::new("mp".into()).rename("mp2".into()),
        cast_alt("mp.entries.key", DataType::LargeUtf8),
        cast_alt("mp.entries.value.a", DataType::Int64),
        cast_alt("mp.entries.value.b", DataType::Int64),
    ];
    alter_and_check_map(build(false), 1, None, &alts, &build(true)).await
}

#[rstest]
#[tokio::test]
async fn test_alter_columns_packed_struct_partial_cast(
    #[values(LanceFileVersion::V2_0, LanceFileVersion::V2_1, LanceFileVersion::V2_2)]
    version: LanceFileVersion,
    #[values(None, Some("a2"))] rename: Option<&str>,
) -> crate::Result<()> {
    let build = |a: &str, wide: bool| {
        let cols = [(a, int_col(&[1, 2], wide)), ("b", int_col(&[3, 4], false))];
        let packed = struct_col(&cols, true);
        let metadata = HashMap::from([("lance-encoding:packed".into(), "true".into())]);
        let field = |name: &str| {
            Field::new(name, packed.data_type().clone(), true).with_metadata(metadata.clone())
        };
        let outer = StructArray::from(vec![
            (Arc::new(field("p")), packed.clone()),
            (
                Arc::new(Field::new("x", DataType::Int32, true)),
                int_col(&[5, 6], false),
            ),
        ]);
        let schema = ArrowSchema::new(vec![
            field("s"),
            Field::new("outer", outer.data_type().clone(), true),
        ]);
        RecordBatch::try_new(Arc::new(schema), vec![packed.clone(), Arc::new(outer)]).unwrap()
    };
    let before = build("a", false);
    let expected = build(rename.unwrap_or("a"), true);
    let alts = ["s.a", "outer.p.a"].map(|path| {
        let alt = cast_alt(path, DataType::Int64);
        match rename {
            Some(name) => alt.rename(name.into()),
            None => alt,
        }
    });

    let dir = TempStrDir::default();
    let params = WriteParams {
        data_storage_version: Some(version),
        max_rows_per_file: 1,
        ..Default::default()
    };
    let reader = RecordBatchIterator::new([Ok(before.clone())], before.schema());
    let mut ds = Box::pin(Dataset::write(reader, &dir, Some(params))).await?;
    Box::pin(ds.alter_columns(&alts)).await?;

    let mut ds = Box::pin(Dataset::open(&dir)).await?;
    ds.validate().await?;
    assert_eq!(ds.scan().try_into_batch().await?, expected);
    Box::pin(compact_files(&mut ds, CompactionOptions::default(), None)).await?;
    assert_eq!(ds.scan().try_into_batch().await?, expected);
    Ok(())
}

#[tokio::test]
async fn test_alter_columns_map_rejects_lossy_cast() -> crate::Result<()> {
    let f64s: ArrayRef = Arc::new(Float64Array::from(vec![1.5, 1e100]));
    let mf = map_col(str_col(&["a", "b"], false), f64s, &[1, 1], None, false);
    let batch = map_batch(&[("mf", mf.clone()), ("sm", struct_col(&[("m", mf)], true))]);
    let dir = TempStrDir::default();
    let mut ds = write_v2_2(batch.clone(), 1, &dir).await?;
    let v0 = ds.version().version;
    let msg = "value 1e100 cannot be represented";
    for alts in [
        vec![
            cast_alt("mf.entries.key", DataType::LargeUtf8),
            cast_alt("mf.entries.value", DataType::Float32),
        ],
        vec![cast_alt("mf.entries.value", DataType::Float32)],
        vec![cast_alt("sm.m.entries.value", DataType::Float32)],
    ] {
        let err = Box::pin(ds.alter_columns(&alts)).await.unwrap_err();
        assert!(matches!(err, crate::Error::InvalidInput { .. }), "{err:?}");
        assert!(err.to_string().contains(msg), "{err}");
        let reopened = Box::pin(Dataset::open(&dir)).await?;
        assert_eq!(reopened.version().version, v0);
        assert_eq!(reopened.scan().try_into_batch().await?, batch);
    }
    Ok(())
}
