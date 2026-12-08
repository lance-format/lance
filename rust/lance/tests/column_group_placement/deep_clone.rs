// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::{Int32Array, RecordBatch, RecordBatchIterator, record_batch};
use arrow_schema::{DataType, Field, Schema};
use lance::dataset::WriteParams;
use lance::dataset::builder::DatasetBuilder;
use lance::dataset::optimize::CompactionOptions;
use lance::session::Session;
use lance::{BlobArrayBuilder, BlobFieldOptions, Dataset, blob_field_with_options};
use lance_file::version::LanceFileVersion;
use lance_table::feature_flags::MANAGED_BLOBS_META_KEY;
use lance_table::format::{BasePath, ColumnGroupSpec};
use rstest::rstest;

#[rstest]
#[case::rooted_base(true, false)]
#[case::data_only_base(false, false)]
#[case::cross_store_base(false, true)]
#[tokio::test]
async fn deep_clone_rehomes_registered_column_group(
    #[case] is_dataset_root: bool,
    #[case] in_memory: bool,
) {
    let temp = tempfile::tempdir().unwrap();
    let source_uri = format!("file://{}", temp.path().join("source").display());
    let cold_uri = if in_memory {
        "memory://cold".to_string()
    } else {
        format!("file://{}", temp.path().join("cold").display())
    };
    let target_uri = format!("file://{}", temp.path().join("clone").display());
    let batch = record_batch!(("id", Int32, [0, 1]), ("payload", Utf8, ["zero", "one"])).unwrap();
    let session = Arc::new(Session::default());
    let mut source = Dataset::write(
        RecordBatchIterator::new([], batch.schema()),
        &source_uri,
        Some(WriteParams {
            initial_bases: Some(vec![BasePath::new(1, cold_uri, None, is_dataset_root)]),
            session: Some(session.clone()),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let group = ColumnGroupSpec {
        name: "cold".into(),
        field_ids: vec![source.schema().field("payload").unwrap().id],
        base_id: Some(1),
    };
    source
        .set_column_group_placement(vec![group.clone()])
        .await
        .unwrap();
    source
        .append(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            None,
        )
        .await
        .unwrap();
    let version = source.version_id();
    assert_eq!(source.fragments()[0].files.len(), 2);
    assert!(
        source.fragments()[0]
            .files
            .iter()
            .any(|file| file.base_id == Some(1))
    );

    let shallow_uri = format!("file://{}", temp.path().join("shallow").display());
    let shallow = source
        .shallow_clone(&shallow_uri, version, None)
        .await
        .unwrap();
    assert_eq!(
        shallow
            .column_group_placement()
            .unwrap()
            .unwrap()
            .groups
            .as_slice(),
        std::slice::from_ref(&group)
    );
    assert_eq!(shallow.scan().try_into_batch().await.unwrap(), batch);

    source.deep_clone(&target_uri, version, None).await.unwrap();
    let mut cloned = Dataset::open(&target_uri).await.unwrap();
    assert!(cloned.manifest().base_paths.is_empty());
    assert_eq!(cloned.fragments()[0].files.len(), 2);
    assert!(
        cloned.fragments()[0]
            .files
            .iter()
            .all(|file| file.base_id.is_none())
    );
    assert_eq!(cloned.scan().try_into_batch().await.unwrap(), batch);
    assert_eq!(
        cloned.column_group_placement().unwrap().unwrap().groups,
        [ColumnGroupSpec {
            base_id: None,
            ..group.clone()
        }]
    );
    assert_eq!(
        cloned
            .plan_column_group_migration(CompactionOptions::default())
            .unwrap()
            .num_tasks(),
        0
    );
    let appended = record_batch!(("id", Int32, [2]), ("payload", Utf8, ["two"])).unwrap();
    cloned
        .append(
            RecordBatchIterator::new([Ok(appended.clone())], appended.schema()),
            None,
        )
        .await
        .unwrap();
    assert_eq!(cloned.fragments().len(), 2);
    assert!(cloned.fragments().iter().all(|fragment| {
        fragment.files.len() == 2 && fragment.files.iter().all(|file| file.base_id.is_none())
    }));
    assert_eq!(cloned.count_rows(None).await.unwrap(), 3);

    let source = DatasetBuilder::from_uri(&source_uri)
        .with_session(session)
        .load()
        .await
        .unwrap();
    assert_eq!(source.version_id(), version);
    assert_eq!(
        source.column_group_placement().unwrap().unwrap().groups,
        [group]
    );
    assert_eq!(source.scan().try_into_batch().await.unwrap(), batch);
}

#[tokio::test]
async fn deep_clone_keeps_placement_when_managed_blob_bases_are_retained() {
    let temp = tempfile::tempdir().unwrap();
    let source_uri = format!("file://{}", temp.path().join("source").display());
    let cold_uri = format!("file://{}", temp.path().join("cold").display());
    let target_uri = format!("file://{}", temp.path().join("clone").display());
    let schema = Arc::new(Schema::new_with_metadata(
        vec![
            Field::new("id", DataType::Int32, false),
            blob_field_with_options(
                "blob",
                false,
                BlobFieldOptions::default().with_inline_size_threshold(4),
            ),
        ],
        HashMap::from([(MANAGED_BLOBS_META_KEY.to_string(), "true".to_string())]),
    ));
    let mut source = Dataset::write(
        RecordBatchIterator::new([], schema.clone()),
        &source_uri,
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_3),
            initial_bases: Some(vec![BasePath::new(1, cold_uri, None, true)]),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let group = ColumnGroupSpec {
        name: "cold".into(),
        field_ids: vec![source.schema().field("id").unwrap().id],
        base_id: Some(1),
    };
    source
        .set_column_group_placement(vec![group.clone()])
        .await
        .unwrap();
    let payload = b"a managed blob payload";
    let mut blob = BlobArrayBuilder::new(1);
    blob.push_bytes(payload).unwrap();
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(Int32Array::from(vec![0])), blob.finish().unwrap()],
    )
    .unwrap();
    source
        .append(RecordBatchIterator::new([Ok(batch)], schema), None)
        .await
        .unwrap();
    assert!(source.manifest().has_managed_blobs());

    let version = source.version_id();
    let cloned = Arc::new(source.deep_clone(&target_uri, version, None).await.unwrap());
    assert_eq!(cloned.manifest().base_paths, source.manifest().base_paths);
    assert_eq!(
        cloned.column_group_placement().unwrap().unwrap().groups,
        [group]
    );
    assert!(
        cloned.fragments()[0]
            .files
            .iter()
            .all(|file| file.base_id.is_none())
    );
    let blobs = cloned.take_blobs_by_indices(&[0], "blob").await.unwrap();
    assert_eq!(
        blobs[0].as_ref().unwrap().read().await.unwrap().as_ref(),
        payload
    );
}
