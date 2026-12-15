// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use crate::Dataset;
use crate::dataset::builder::DatasetBuilder;
use crate::dataset::optimize::{CompactionMode, CompactionOptions, compact_files};
use crate::dataset::transaction::{DataReplacementGroup, Operation, Transaction};
use crate::dataset::write::CommitBuilder;
use crate::dataset::{
    ColumnAlteration, MergeInsertBuilder, NewColumnTransform, WhenMatched, WhenNotMatched,
    WriteMode, WriteParams, write_manifest_file,
};
use crate::utils::test::copy_test_data_to_tmp;
use arrow_array::types::Int32Type;
use arrow_array::{
    Array, ArrayRef, Decimal32Array, Decimal64Array, FixedSizeListArray, Int32Array, Int64Array,
    ListArray, NullArray, RecordBatch, RecordBatchIterator, StringArray, StructArray,
    TimestampMicrosecondArray, UInt32Array, cast::AsArray,
};
use arrow_schema::{
    DataType, Field as ArrowField, Field, Fields as ArrowFields, Fields, Schema as ArrowSchema,
};
use futures::TryStreamExt;
use lance_arrow::RecordBatchExt;
use lance_core::datatypes::{
    LANCE_UNENFORCED_CLUSTERING_KEY_POSITION, LANCE_UNENFORCED_PRIMARY_KEY_POSITION,
};
use lance_core::utils::tempfile::TempStrDir;
use lance_encoding::decoder::FilterExpression;
use lance_file::reader::FileReader;
use lance_file::version::LanceFileVersion;
use lance_file::versions::create_writer;
use lance_io::ReadBatchParams;
use lance_io::object_store::ObjectStore;
use lance_io::scheduler::{ScanScheduler, SchedulerConfig};
use lance_table::format::ManifestBuildConfig;
use object_store::path::Path;
use rstest::rstest;
use std::collections::HashMap;
use std::sync::Arc;

async fn packed_struct_drop_fixture(
    uri: &str,
    version: LanceFileVersion,
    include_empty: bool,
) -> crate::Result<(Dataset, RecordBatch)> {
    let children = ArrowFields::from(
        ["a", "b", "c"]
            .map(|name| ArrowField::new(name, DataType::Int32, false))
            .to_vec(),
    );
    let packed = StructArray::new(
        children.clone(),
        vec![
            Arc::new(Int32Array::from(vec![1, 2, 3, 4])),
            Arc::new(Int32Array::from(vec![11, 22, 33, 44])),
            Arc::new(Int32Array::from(vec![111, 222, 333, 444])),
        ],
        Some(vec![true, false, true, true].into()),
    );
    let packed_field = ArrowField::new("s", DataType::Struct(children), true)
        .with_metadata(HashMap::from([("packed".to_string(), "true".to_string())]));
    let mut fields = vec![packed_field];
    let mut columns = vec![Arc::new(packed) as ArrayRef];
    // Keep a single packed column selective enough for indexed metadata.
    for name in ["id", "x", "y", "z"] {
        fields.push(ArrowField::new(name, DataType::Int32, false));
        columns.push(Arc::new(Int32Array::from(vec![0, 1, 2, 3])));
    }
    if include_empty {
        let empty = StructArray::new_empty_fields(4, None);
        fields.push(ArrowField::new("empty", empty.data_type().clone(), false));
        columns.push(Arc::new(empty));
    }
    let batch = RecordBatch::try_new(Arc::new(ArrowSchema::new(fields)), columns)?;
    let dataset = write_two_fragments(uri, &batch, version).await?;
    Ok((dataset, batch))
}

async fn write_two_fragments(
    uri: &str,
    batch: &RecordBatch,
    version: LanceFileVersion,
) -> crate::Result<Dataset> {
    let dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        uri,
        Some(WriteParams {
            data_storage_version: Some(version),
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await?;
    assert_eq!(dataset.fragments().len(), 2);
    Ok(dataset)
}

#[rstest]
#[case::first("s.a", "s.c", [111, 333, 444], "s.b = 11")]
#[case::middle("s.b", "s.c", [111, 333, 444], "s.c = 111")]
#[case::last("s.c", "s.b", [11, 33, 44], "s.b = 11")]
#[tokio::test]
async fn test_packed_struct_after_drop(
    #[values(LanceFileVersion::V2_1, LanceFileVersion::V2_2)] version: LanceFileVersion,
    #[case] dropped: &str,
    #[case] projected: &str,
    #[case] values: [i32; 3],
    #[case] predicate: &str,
) -> crate::Result<()> {
    let dir = TempStrDir::default();
    let (mut dataset, original) = packed_struct_drop_fixture(&dir, version, false).await?;
    let original_version = dataset.version().version;
    dataset.drop_columns(&[dropped]).await?;
    let dataset = DatasetBuilder::from_uri(dir.as_ref())
        .with_block_size(64)
        .load()
        .await?;
    let file = &dataset.fragments()[0].files[0];
    let path = dataset.data_dir().join(file.path.as_str());
    let file_bytes = std::fs::read(
        std::path::Path::new(dir.as_ref())
            .join("data")
            .join(&file.path),
    )
    .unwrap();
    let region = super::dataset_common::column_metadata_region(&file_bytes);
    let read_full_column_metadata = || {
        dataset
            .table_state
            .object_store
            .io_stats_incremental()
            .requests
            .iter()
            .any(|request| {
                request.path == path
                    && request
                        .range
                        .as_ref()
                        .is_some_and(|range| range.start <= region.start && range.end >= region.end)
            })
    };

    let narrow = dataset
        .scan()
        .project(&[projected])?
        .try_into_batch()
        .await?;
    assert_eq!(
        narrow[projected].as_ref(),
        &Int32Array::from(vec![
            Some(values[0]),
            None,
            Some(values[1]),
            Some(values[2])
        ])
    );
    assert!(!read_full_column_metadata());

    let expected = original.project_by_schema(&ArrowSchema::from(dataset.schema()))?;
    assert_eq!(dataset.scan().try_into_batch().await?, expected);
    assert!(read_full_column_metadata());
    let reversed = dataset
        .take(&[3, 2, 1, 0], Arc::new(dataset.schema().clone()))
        .await?;
    assert_eq!(
        reversed,
        expected.take(&UInt32Array::from(vec![3, 2, 1, 0]))?
    );

    let filtered = dataset
        .scan()
        .project(&["id"])?
        .filter(predicate)?
        .with_row_id()
        .try_into_batch()
        .await?;
    assert_eq!(filtered["id"].as_ref(), &Int32Array::from(vec![0]));
    assert_eq!(
        filtered["_rowid"].as_ref(),
        &arrow_array::UInt64Array::from(vec![0])
    );
    let historical = dataset.checkout_version(original_version).await?;
    assert_eq!(historical.scan().try_into_batch().await?, original);
    Ok(())
}

#[rstest]
#[tokio::test]
async fn test_packed_struct_after_drop_append_and_rename(
    #[values(LanceFileVersion::V2_1, LanceFileVersion::V2_2)] version: LanceFileVersion,
) -> crate::Result<()> {
    let dir = TempStrDir::default();
    let (mut dataset, original) = packed_struct_drop_fixture(&dir, version, true).await?;
    dataset.drop_columns(&["s.a"]).await?;
    dataset
        .alter_columns(&[ColumnAlteration::new("s.b".into()).rename("a".into())])
        .await?;

    let schema = Arc::new(ArrowSchema::from(dataset.schema()));
    let DataType::Struct(children) = schema.field(0).data_type() else {
        unreachable!("s must remain a struct");
    };
    let appended = StructArray::new(
        children.clone(),
        vec![
            Arc::new(Int32Array::from(vec![55, 66])),
            Arc::new(Int32Array::from(vec![555, 666])),
        ],
        Some(vec![true, false].into()),
    );
    let mut columns = original.slice(0, 2).columns().to_vec();
    columns[0] = Arc::new(appended);
    columns[1] = Arc::new(Int32Array::from(vec![4, 5]));
    let batch = RecordBatch::try_new(schema.clone(), columns)?;
    dataset
        .append(RecordBatchIterator::new([Ok(batch)], schema), None)
        .await?;
    assert_eq!(dataset.fragments().len(), 3);

    let actual = dataset.scan().try_into_batch().await?;
    let empty = actual["empty"].as_struct();
    assert_eq!(empty.len(), 6);
    assert_eq!(empty.null_count(), 0);
    let packed = actual["s"].as_struct();
    assert_eq!(
        packed.nulls(),
        Some(&vec![true, false, true, true, true, false].into())
    );
    for (name, values) in [
        (
            "a",
            vec![Some(11), None, Some(33), Some(44), Some(55), None],
        ),
        (
            "c",
            vec![Some(111), None, Some(333), Some(444), Some(555), None],
        ),
    ] {
        let child = packed
            .column_by_name(name)
            .unwrap()
            .as_primitive::<arrow_array::types::Int32Type>();
        let actual = (0..packed.len())
            .map(|row| packed.is_valid(row).then(|| child.value(row)))
            .collect::<Vec<_>>();
        assert_eq!(actual, values);
    }
    assert_eq!(
        actual["id"].as_ref(),
        &Int32Array::from(vec![0, 1, 2, 3, 4, 5])
    );
    Ok(())
}

#[rstest]
#[case::reencode(None, false)]
#[case::try_binary_copy(Some(CompactionMode::TryBinaryCopy), false)]
#[case::force_binary_copy(Some(CompactionMode::ForceBinaryCopy), false)]
#[case::literal_dot(Some(CompactionMode::TryBinaryCopy), true)]
#[tokio::test]
async fn test_packed_struct_after_drop_compaction(
    #[values(LanceFileVersion::V2_1, LanceFileVersion::V2_2)] version: LanceFileVersion,
    #[case] mode: Option<CompactionMode>,
    #[case] literal_dot: bool,
) -> crate::Result<()> {
    let dir = TempStrDir::default();
    let (mut dataset, original) = packed_struct_drop_fixture(&dir, version, false).await?;
    dataset.drop_columns(&["s.a"]).await?;
    let expected = original.project_by_schema(&ArrowSchema::from(dataset.schema()))?;
    let expected = if literal_dot {
        // Seed an existing manifest with a literal name after dropping the
        // child, because new schemas reject top-level dots.
        let mut manifest = dataset.manifest.as_ref().clone();
        manifest.schema.fields[0].name = "s.v".into();
        manifest.version += 1;
        write_manifest_file(
            dataset.table_state.object_store.as_ref(),
            dataset.table_state.commit_handler.as_ref(),
            &dataset.table_state.base,
            &mut manifest,
            None,
            &ManifestBuildConfig::default().with_auto_set_feature_flags(false),
            dataset.table_state.manifest_location.naming_scheme,
            None,
            false,
        )
        .await?;
        dataset = Dataset::open(&dir).await?;
        let store = ObjectStore::memory();
        let object_writer = store.create(&Path::from("ordinary.lance")).await?;
        let error = create_writer(
            version.resolve(),
            object_writer,
            dataset.schema().clone(),
            Default::default(),
        )
        .err()
        .unwrap();
        assert!(matches!(error, crate::Error::Schema { .. }), "{error}");
        assert!(error.to_string().contains("s.v cannot contain"), "{error}");
        RecordBatch::try_new(
            Arc::new(ArrowSchema::from(dataset.schema())),
            expected.columns().to_vec(),
        )?
    } else {
        expected
    };
    let previous_version = dataset.version().version;
    let previous_fragments = dataset.fragments().to_vec();
    let result = compact_files(
        &mut dataset,
        CompactionOptions {
            compaction_mode: mode,
            ..Default::default()
        },
        None,
    )
    .await;

    if mode == Some(CompactionMode::ForceBinaryCopy) {
        let error = result.unwrap_err();
        assert!(
            matches!(error, crate::Error::NotSupported { .. }),
            "{error}"
        );
        let message = error.to_string();
        assert!(
            message.contains("field 's'") && message.contains(&previous_fragments[0].files[0].path),
            "{message}"
        );
        let reopened = Dataset::open(&dir).await?;
        assert_eq!(reopened.version().version, previous_version);
        assert_eq!(reopened.fragments().as_ref(), &previous_fragments);
        return Ok(());
    }

    let metrics = result?;
    assert_eq!(metrics.fragments_removed, 2);
    assert_eq!(metrics.fragments_added, 1);
    assert_eq!(read_compacted_file(&dataset).await?, expected);
    Ok(())
}

async fn read_compacted_file(dataset: &Dataset) -> crate::Result<RecordBatch> {
    assert_eq!(dataset.fragments().len(), 1);
    assert_eq!(dataset.fragments()[0].files.len(), 1);
    let data_file = &dataset.fragments()[0].files[0];
    let path = dataset.data_dir().join(data_file.path.as_str());
    let object_store = dataset.object_store(data_file.base_id).await?;
    let scheduler = ScanScheduler::new(
        object_store.clone(),
        SchedulerConfig::max_bandwidth(&object_store),
    );
    let reader = FileReader::try_open(
        scheduler
            .open_file(&path, &data_file.file_size_bytes)
            .await?,
        None,
        Default::default(),
        &lance_file::testing::test_cache(),
        Default::default(),
    )
    .await?;
    let batches: Vec<RecordBatch> = reader
        .read_stream(
            ReadBatchParams::RangeFull,
            16,
            1,
            FilterExpression::no_filter(),
        )
        .await?
        .try_collect()
        .await?;
    Ok(arrow::compute::concat_batches(
        &batches[0].schema(),
        &batches,
    )?)
}

#[rstest]
#[case::drop(true)]
#[case::widen_nullability(false)]
#[tokio::test]
async fn test_packed_struct_nested_schema_evolution(#[case] drop: bool) -> crate::Result<()> {
    let dir = TempStrDir::default();
    let inner = StructArray::new(
        vec![
            ArrowField::new("a", DataType::Int32, false),
            ArrowField::new("b", DataType::Utf8, false),
        ]
        .into(),
        vec![
            Arc::new(Int32Array::from(vec![1, 2, 3, 4])),
            Arc::new(StringArray::from(vec!["alpha", "b", "charlie", "d"])),
        ],
        None,
    );
    let packed = StructArray::from(vec![(
        Arc::new(ArrowField::new("inner", inner.data_type().clone(), false)),
        Arc::new(inner) as ArrayRef,
    )]);
    let field = ArrowField::new("s", packed.data_type().clone(), false)
        .with_metadata(HashMap::from([("packed".into(), "true".into())]));
    let original = RecordBatch::try_new(
        Arc::new(ArrowSchema::new(vec![field])),
        vec![Arc::new(packed)],
    )?;
    let mut dataset = write_two_fragments(&dir, &original, LanceFileVersion::V2_2).await?;
    let original_version = dataset.version().version;
    if drop {
        dataset.drop_columns(&["s.inner.a"]).await?;
        assert!(dataset.schema().field("s.inner.a").is_none());
    } else {
        dataset
            .alter_columns(&[ColumnAlteration::new("s.inner.a".into()).set_nullable(true)])
            .await?;
        assert!(dataset.schema().field("s.inner.a").unwrap().nullable);
    }

    let schema = ArrowSchema::from(dataset.schema());
    let expected = original.project_by_schema(&schema)?;
    assert_eq!(dataset.scan().try_into_batch().await?, expected);
    let historical = dataset.checkout_version(original_version).await?;
    assert_eq!(historical.scan().try_into_batch().await?, original);
    Ok(())
}

#[rstest]
#[case::drop(true)]
#[case::rename(false)]
#[tokio::test]
async fn test_packed_struct_fixed_size_list_schema_evolution(
    #[case] drop: bool,
) -> crate::Result<()> {
    let dir = TempStrDir::default();
    let items = StructArray::new(
        ["a", "b"]
            .into_iter()
            .map(|name| ArrowField::new(name, DataType::Int32, false))
            .collect(),
        vec![
            Arc::new(Int32Array::from_iter_values(0..8)),
            Arc::new(Int32Array::from_iter_values(10..18)),
        ],
        Some(vec![true, true, true, true, true, false, true, true].into()),
    );
    let item = ArrowField::new("item", items.data_type().clone(), true)
        .with_metadata(HashMap::from([("packed".into(), "true".into())]));
    let lists = FixedSizeListArray::new(
        Arc::new(item),
        2,
        Arc::new(items.clone()),
        Some(vec![true, false, true, true].into()),
    );
    let field = ArrowField::new("lists", lists.data_type().clone(), true);
    let original = RecordBatch::try_new(
        Arc::new(ArrowSchema::new(vec![field])),
        vec![Arc::new(lists.clone())],
    )?;
    let mut dataset = write_two_fragments(&dir, &original, LanceFileVersion::V2_2).await?;
    if drop {
        dataset.drop_columns(&["lists.item.a"]).await?;
        assert!(dataset.schema().field("lists.item.a").is_none());
    } else {
        dataset
            .alter_columns(&[ColumnAlteration::new("lists.item.a".into()).rename("renamed".into())])
            .await?;
        assert!(dataset.schema().field("lists.item.renamed").is_some());
    }

    let schema = Arc::new(ArrowSchema::from(dataset.schema()));
    let DataType::FixedSizeList(item, size) = schema.field(0).data_type() else {
        unreachable!("lists must remain a fixed-size list");
    };
    let DataType::Struct(fields) = item.data_type() else {
        unreachable!("list items must remain structs");
    };
    let columns = if drop {
        vec![items.column(1).clone()]
    } else {
        items.columns().to_vec()
    };
    let expected_items = StructArray::new(fields.clone(), columns, items.nulls().cloned());
    let expected_lists = FixedSizeListArray::new(
        item.clone(),
        *size,
        Arc::new(expected_items),
        lists.nulls().cloned(),
    );
    let expected = RecordBatch::try_new(schema, vec![Arc::new(expected_lists)])?;
    assert_eq!(dataset.scan().try_into_batch().await?, expected);

    let metrics = compact_files(
        &mut dataset,
        CompactionOptions {
            compaction_mode: Some(if drop {
                CompactionMode::TryBinaryCopy
            } else {
                CompactionMode::Reencode
            }),
            ..Default::default()
        },
        None,
    )
    .await?;
    assert_eq!(metrics.fragments_removed, 2);
    assert_eq!(read_compacted_file(&dataset).await?, expected);
    Ok(())
}

async fn replace_packed_fragments(
    dataset: Dataset,
    version: LanceFileVersion,
    file_schema: &lance_core::datatypes::Schema,
    batch: &RecordBatch,
) -> crate::Result<Dataset> {
    let mut replacements = Vec::with_capacity(2);
    for (index, fragment) in dataset.fragments().iter().enumerate() {
        let name = format!("replacement-{index}.lance");
        let object_writer = dataset
            .table_state
            .object_store
            .create(&dataset.data_dir().join(name.as_str()))
            .await?;
        let mut writer = create_writer(
            version.resolve(),
            object_writer,
            file_schema.clone(),
            Default::default(),
        )?;
        writer.write_batch(&batch.slice(index * 2, 2)).await?;
        writer.finish().await?;
        let data_file = dataset.create_data_file(&name, None).await?;
        replacements.push(DataReplacementGroup(fragment.id, data_file));
    }
    let version = dataset.version().version;
    CommitBuilder::new(Arc::new(dataset))
        .execute(Transaction::new(
            version,
            Operation::DataReplacement {
                replacements,
                data_change: true,
            },
            None,
        ))
        .await
}

#[rstest]
#[case::colliding("colliding", 0, [2, 1])]
#[case::independent("independent", 10, [11, 12])]
#[tokio::test]
async fn test_v15_0_0_packed_struct_replacement(
    #[case] name: &str,
    #[case] parent_id: i32,
    #[case] child_ids: [i32; 2],
    #[values(false, true)] evolve: bool,
) -> crate::Result<()> {
    let dir = copy_test_data_to_tmp(&format!("v15.0.0/packed_struct_replacement/{name}"))?;
    let mut dataset = Dataset::open(&dir.path_str()).await?;
    assert_eq!(dataset.version().version, 4);
    let replaced = dataset.checkout_version(2).await?;
    let file = &replaced.fragments()[0].files[0];
    let store = replaced.object_store(file.base_id).await?;
    let scheduler = ScanScheduler::new(store.clone(), SchedulerConfig::max_bandwidth(&store));
    let file = scheduler
        .open_file(
            &replaced.data_dir().join(file.path.as_str()),
            &file.file_size_bytes,
        )
        .await?;
    let metadata = FileReader::read_all_metadata(&file).await?;
    let stored = &metadata.file_schema.fields[0];
    assert_eq!(stored.id, parent_id);
    assert_eq!(
        stored
            .children
            .iter()
            .map(|field| field.id)
            .collect::<Vec<_>>(),
        child_ids
    );

    let full = replaced.scan().try_into_batch().await?;
    let packed = full["s"].as_struct();
    assert_eq!(
        packed
            .column(0)
            .as_primitive::<Int32Type>()
            .values()
            .as_ref(),
        &[5, 6, 7, 8]
    );
    assert_eq!(
        packed
            .column(1)
            .as_primitive::<Int32Type>()
            .values()
            .as_ref(),
        &[50, 60, 70, 80]
    );
    let dropped = dataset
        .checkout_version(3)
        .await?
        .scan()
        .try_into_batch()
        .await?;
    let renamed = dataset.scan().try_into_batch().await?;
    assert_eq!(dropped["s"].as_struct().fields()[0].name(), "b");
    assert_eq!(renamed["s"].as_struct().fields()[0].name(), "a");
    for batch in [&dropped, &renamed] {
        assert_eq!(
            batch["s"].as_struct().column(0).as_ref(),
            packed.column(1).as_ref()
        );
    }

    dataset.checkout_version(2).await?.restore().await?;
    dataset = Dataset::open(&dir.path_str()).await?;
    if evolve {
        dataset.drop_columns(&["s.a"]).await?;
        assert_eq!(dataset.scan().try_into_batch().await?, dropped);
        dataset
            .alter_columns(&[ColumnAlteration::new("s.b".into()).rename("a".into())])
            .await?;
        assert_eq!(dataset.scan().try_into_batch().await?, renamed);
        let result = compact_files(
            &mut dataset,
            CompactionOptions {
                compaction_mode: Some(CompactionMode::TryBinaryCopy),
                ..Default::default()
            },
            None,
        )
        .await?;
        assert_eq!(result.fragments_removed, 2);
        assert_eq!(read_compacted_file(&dataset).await?, renamed);
    } else {
        assert_packed_binary_copy(&mut dataset, &full).await?;
    }
    Ok(())
}

#[tokio::test]
async fn test_packed_struct_project_keeps_field_identity() -> crate::Result<()> {
    let dir = TempStrDir::default();
    let (dataset, original) =
        packed_struct_drop_fixture(&dir, LanceFileVersion::V2_2, false).await?;
    let mut schema = dataset.schema().clone();
    let children = &mut schema.fields[0].children;
    children.swap(0, 1);
    children[0].name = "a".into();
    children[1].name = "b".into();

    let dataset = CommitBuilder::new(Arc::new(dataset))
        .execute(Transaction::new(
            1,
            Operation::Project {
                schema,
                preserves_nullability: true,
            },
            None,
        ))
        .await?;
    let scan = dataset.scan().try_into_batch().await?;
    let packed = scan["s"].as_struct();
    let old = original["s"].as_struct();
    assert_eq!(packed.fields()[0].name(), "a");
    assert_eq!(packed.fields()[1].name(), "b");
    assert_eq!(packed.nulls(), old.nulls());
    for row in (0..old.len()).filter(|&row| old.is_valid(row)) {
        let value = |column: &ArrayRef| column.as_primitive::<Int32Type>().value(row);
        assert_eq!(value(packed.column(0)), value(old.column(1)));
        assert_eq!(value(packed.column(1)), value(old.column(0)));
    }
    Ok(())
}

#[rstest]
#[case::colliding_child_ids(false)]
#[case::independent_ids(true)]
#[tokio::test]
async fn test_packed_struct_replacement_field_identity(
    #[values(LanceFileVersion::V2_1, LanceFileVersion::V2_2)] version: LanceFileVersion,
    #[case] remap_parent: bool,
    #[values(false, true)] evolve: bool,
) -> crate::Result<()> {
    let dir = TempStrDir::default();
    let (dataset, original) = packed_struct_drop_fixture(&dir, version, false).await?;
    let expected = original.take(&UInt32Array::from(vec![3, 2, 1, 0]))?;
    let metadata_key = format!("lance.packed_replacement.{}", dataset.schema().fields[0].id);
    let mut manifest = dataset.manifest.as_ref().clone();
    manifest.version += 1;
    for fragment in Arc::make_mut(&mut manifest.fragments) {
        fragment
            .metadata
            .insert(metadata_key.clone(), "user metadata".into());
    }
    write_manifest_file(
        dataset.table_state.object_store.as_ref(),
        dataset.table_state.commit_handler.as_ref(),
        &dataset.table_state.base,
        &mut manifest,
        None,
        &ManifestBuildConfig::default().with_auto_set_feature_flags(false),
        dataset.table_state.manifest_location.naming_scheme,
        None,
        false,
    )
    .await?;
    let dataset = Dataset::open(&dir).await?;

    fn offset_ids(fields: &mut [lance_core::datatypes::Field]) {
        for field in fields {
            field.id += 100;
            if field.parent_id >= 0 {
                field.parent_id += 100;
            }
            offset_ids(&mut field.children);
        }
    }
    let mut file_schema = dataset.schema().clone();
    if remap_parent {
        offset_ids(&mut file_schema.fields);
    } else {
        let children = &mut file_schema.fields[0].children;
        let first = children[0].id;
        children[0].id = children[1].id;
        children[1].id = first;
    }
    let dataset = replace_packed_fragments(dataset, version, &file_schema, &expected).await?;
    let replacement_version = dataset.version().version;
    let mut dataset = Dataset::open(&dir).await?;
    for fragment in dataset.fragments().iter() {
        assert_eq!(
            fragment.metadata.get(&metadata_key).map(String::as_str),
            Some("user metadata")
        );
        let file = &fragment.files[0];
        assert!(
            !file.path.starts_with("replacement-"),
            "published the original footer"
        );
        let store = dataset.object_store(file.base_id).await?;
        let scheduler = ScanScheduler::new(store.clone(), SchedulerConfig::max_bandwidth(&store));
        let file = scheduler
            .open_file(
                &dataset.data_dir().join(file.path.as_str()),
                &file.file_size_bytes,
            )
            .await?;
        let metadata = FileReader::read_all_metadata(&file).await?;
        assert_eq!(metadata.file_schema.fields[0], dataset.schema().fields[0]);
    }
    assert_eq!(dataset.scan().try_into_batch().await?, expected);
    if evolve {
        dataset.drop_columns(&["s.a"]).await?;
        let dropped = expected.project_by_schema(&ArrowSchema::from(dataset.schema()))?;
        assert_eq!(dataset.scan().try_into_batch().await?, dropped);

        dataset
            .alter_columns(&[ColumnAlteration::new("s.b".into()).rename("a".into())])
            .await?;
        let dataset = Dataset::open(&dir).await?;
        let schema = Arc::new(ArrowSchema::from(dataset.schema()));
        let DataType::Struct(fields) = schema.field(0).data_type() else {
            unreachable!("s must remain a struct");
        };
        let packed = dropped["s"].as_struct();
        let mut columns = dropped.columns().to_vec();
        columns[0] = Arc::new(StructArray::new(
            fields.clone(),
            packed.columns().to_vec(),
            packed.nulls().cloned(),
        ));
        let renamed = RecordBatch::try_new(schema, columns)?;
        assert_eq!(dataset.scan().try_into_batch().await?, renamed);
        let historical = dataset.checkout_version(replacement_version).await?;
        assert_eq!(historical.scan().try_into_batch().await?, expected);
    } else {
        assert_packed_binary_copy(&mut dataset, &expected).await?;
    }
    Ok(())
}

#[rstest]
#[tokio::test]
async fn test_packed_struct_replacement_timestamp_time_zone(
    #[values(LanceFileVersion::V2_1, LanceFileVersion::V2_2)] version: LanceFileVersion,
) -> crate::Result<()> {
    let dir = TempStrDir::default();
    let batch = |values: Vec<i64>, zone| {
        let time = TimestampMicrosecondArray::from(values).with_timezone(zone);
        let packed = StructArray::from(vec![(
            Arc::new(ArrowField::new("time", time.data_type().clone(), false)),
            Arc::new(time) as ArrayRef,
        )]);
        let field = ArrowField::new("s", packed.data_type().clone(), false)
            .with_metadata(HashMap::from([("packed".into(), "true".into())]));
        RecordBatch::try_new(
            Arc::new(ArrowSchema::new(vec![field])),
            vec![Arc::new(packed)],
        )
    };
    let original = batch(vec![0, 1, 2, 3], "UTC")?;
    let dataset = write_two_fragments(&dir, &original, version).await?;
    let values = vec![-61_000_001, 1_234_567, 5_555_555_555, 10_000_001];
    let replacement = batch(values.clone(), "+00:00")?;
    let file_schema = lance_core::datatypes::Schema::try_from(replacement.schema_ref().as_ref())?;
    let mut dataset =
        replace_packed_fragments(dataset, version, &file_schema, &replacement).await?;
    let expected = batch(values, "UTC")?;
    assert_eq!(dataset.scan().try_into_batch().await?, expected);
    assert_packed_binary_copy(&mut dataset, &expected).await
}

async fn assert_packed_binary_copy(
    dataset: &mut Dataset,
    expected: &RecordBatch,
) -> crate::Result<()> {
    let metrics = compact_files(
        dataset,
        CompactionOptions {
            compaction_mode: Some(CompactionMode::ForceBinaryCopy),
            ..Default::default()
        },
        None,
    )
    .await?;
    assert_eq!(metrics.fragments_removed, 2);
    assert_eq!(&read_compacted_file(dataset).await?, expected);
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
