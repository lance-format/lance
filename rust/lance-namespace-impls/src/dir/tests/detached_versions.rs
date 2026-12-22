// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use arrow::array::Int32Array;
use arrow::datatypes::{DataType, Field, Schema as ArrowSchema};
use arrow::record_batch::RecordBatch;
use futures::TryStreamExt;
use lance::dataset::builder::DatasetBuilder;
use lance::dataset::fragment::write::FragmentCreateBuilder;
use lance::dataset::write::CommitBuilder;
use lance_table::format::{DETACHED_VERSION_MASK, STAGED_VERSION, is_detached_version};
use lance_table::transaction::{Operation, Transaction};

#[rstest]
#[case::sentinel_retry(STAGED_VERSION, "V2", "staged sentinel")]
#[case::v1_create(DETACHED_VERSION_MASK, "V1", "requires V2 manifest paths")]
#[case::v1_head(DETACHED_VERSION_MASK, "V2", "requires a V2 head")]
#[tokio::test]
async fn reject_invalid_detached_version(
    #[case] version: u64,
    #[case] scheme: &str,
    #[case] message: &str,
) {
    let temp_dir = TempStrDir::default();
    let namespace = DirectoryNamespaceBuilder::new(&*temp_dir)
        .table_version_tracking_enabled(true)
        .build()
        .await
        .unwrap();
    create_scalar_table(&namespace, "t").await;
    let dataset = open_dataset(&namespace, "t").await;
    let store = dataset.object_store(None).await.unwrap();
    let dir = dataset.versions_dir();
    let staging = dir.clone().join("staging");
    let target = dir.clone().join(format!("d{version}.manifest"));
    let head = &dataset.manifest_location().path;
    store.inner.copy(head, &staging).await.unwrap();
    if version == STAGED_VERSION {
        // Identical bytes would otherwise be accepted as an idempotent retry.
        store.inner.copy(head, &target).await.unwrap();
    } else if scheme == "V2" {
        store
            .inner
            .rename(head, &dir.join("1.manifest"))
            .await
            .unwrap();
    }
    let err = namespace
        .create_table_version(CreateTableVersionRequest {
            id: Some(vec!["t".to_string()]),
            version: version as i64,
            manifest_path: staging.to_string(),
            naming_scheme: Some(scheme.to_string()),
            ..Default::default()
        })
        .await
        .unwrap_err();
    assert!(
        matches!(
            err,
            lance_core::Error::Namespace { ref source, .. }
                if matches!(source.downcast_ref::<NamespaceError>(),
                    Some(NamespaceError::InvalidInput { message: detail }) if detail.contains(message))
        ),
        "{err}"
    );
    store.inner.head(&staging).await.unwrap();
}

#[tokio::test]
async fn test_detached_commit_and_checkout_on_directory_namespace() {
    let temp_dir = TempStrDir::default();
    let namespace: Arc<dyn LanceNamespace> = Arc::new(
        DirectoryNamespaceBuilder::new(&*temp_dir)
            .table_version_tracking_enabled(true)
            .build()
            .await
            .unwrap(),
    );
    let table_id = vec!["detached_test".to_string()];
    let arrow_schema = Arc::new(ArrowSchema::new(vec![Field::new(
        "id",
        DataType::Int32,
        false,
    )]));
    let make_reader = |vals: Vec<i32>| {
        let batch =
            RecordBatch::try_new(arrow_schema.clone(), vec![Arc::new(Int32Array::from(vals))])
                .unwrap();
        RecordBatchIterator::new(vec![Ok(batch)], arrow_schema.clone())
    };
    let mut dataset = Dataset::write_into_namespace(
        make_reader(vec![1, 2]),
        namespace.clone(),
        table_id.clone(),
        Some(WriteParams {
            mode: WriteMode::Create,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset.append(make_reader(vec![3]), None).await.unwrap();
    assert_eq!(dataset.version().version, 2);
    let mut stale = dataset.clone();

    let det_frag = FragmentCreateBuilder::new(dataset.uri())
        .schema(dataset.schema())
        .write(make_reader(vec![10, 11]), None)
        .await
        .unwrap();
    let det_tx = Transaction::new(
        dataset.version().version,
        Operation::Append {
            fragments: vec![det_frag],
        },
        None,
    );
    let detached = CommitBuilder::new(Arc::new(dataset))
        .with_detached(true)
        .execute(det_tx)
        .await
        .unwrap();
    let v_det = detached.version().version;
    assert!(is_detached_version(v_det));
    assert_eq!(
        detached.manifest_location().naming_scheme,
        ManifestNamingScheme::V2
    );
    let store = detached.object_store(None).await.unwrap();
    let versions_dir = detached.versions_dir();
    let files: Vec<_> = store
        .inner
        .list(Some(&versions_dir))
        .try_collect()
        .await
        .unwrap();
    assert!(
        files.iter().all(|m| {
            m.location
                .filename()
                .is_some_and(|f| !f.contains(".manifest-"))
        }),
        "detached commit must not leak staging manifests: {files:?}"
    );

    for descending in [false, true] {
        let listed = namespace
            .list_table_versions(ListTableVersionsRequest {
                id: Some(table_id.clone()),
                descending: Some(descending),
                ..Default::default()
            })
            .await
            .unwrap();
        let got: Vec<i64> = listed.versions.into_iter().map(|v| v.version).collect();
        let want = if descending { vec![2, 1] } else { vec![1, 2] };
        assert_eq!(got, want);
    }

    let head = namespace
        .describe_table_version(DescribeTableVersionRequest {
            id: Some(table_id.clone()),
            version: None,
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(head.version.version, 2);
    let det_desc = namespace
        .describe_table_version(DescribeTableVersionRequest {
            id: Some(table_id.clone()),
            version: Some(v_det as i64),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(det_desc.version.version, v_det as i64);
    assert!(
        det_desc
            .version
            .manifest_path
            .ends_with(&format!("_versions/d{v_det}.manifest"))
    );

    let mut reopened = DatasetBuilder::from_namespace(namespace.clone(), table_id.clone())
        .await
        .unwrap()
        .load()
        .await
        .unwrap();
    assert_eq!(reopened.version().version, 2);
    reopened.append(make_reader(vec![4]), None).await.unwrap();
    assert_eq!(reopened.version().version, 3);
    stale.append(make_reader(vec![5]), None).await.unwrap();
    assert_eq!(stale.version().version, 4);

    let overwritten = Dataset::write_into_namespace(
        make_reader(vec![99]),
        namespace.clone(),
        table_id.clone(),
        Some(WriteParams {
            mode: WriteMode::Overwrite,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(overwritten.version().version, 5);

    let mut checked_out = overwritten.checkout_version(v_det).await.unwrap();
    assert_eq!(checked_out.version().version, v_det);
    assert_eq!(
        checked_out.manifest_location().naming_scheme,
        ManifestNamingScheme::V2
    );
    assert_eq!(checked_out.count_rows(None).await.unwrap(), 5);
    checked_out.restore().await.unwrap();
    assert_eq!(checked_out.version().version, 6);

    let missing = namespace
        .describe_table_version(DescribeTableVersionRequest {
            id: Some(table_id.clone()),
            version: Some(-1),
            ..Default::default()
        })
        .await
        .unwrap_err();
    assert!(matches!(
        missing,
        lance_core::Error::Namespace { ref source, .. }
            if matches!(
                source.downcast_ref::<NamespaceError>(),
                Some(NamespaceError::TableVersionNotFound { .. })
            )
    ));

    let det_manifest_path = versions_dir.clone().join(format!("d{v_det}.manifest"));
    for scheme in ["V2", "V1"] {
        let staging = versions_dir
            .clone()
            .join(format!("staging_det_retry_{scheme}"));
        store
            .inner
            .copy(&det_manifest_path, &staging)
            .await
            .unwrap();
        let idempotent = namespace
            .create_table_version(CreateTableVersionRequest {
                id: Some(table_id.clone()),
                version: v_det as i64,
                manifest_path: staging.to_string(),
                naming_scheme: Some(scheme.to_string()),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(idempotent.version.unwrap().version, v_det as i64);
    }
    let staging_conflict = versions_dir.join("staging_det_conflict");
    store
        .inner
        .put(
            &staging_conflict,
            b"different-manifest-bytes".as_slice().into(),
        )
        .await
        .unwrap();
    let conflict = namespace
        .create_table_version(CreateTableVersionRequest {
            id: Some(table_id),
            version: v_det as i64,
            manifest_path: staging_conflict.to_string(),
            naming_scheme: Some("V2".to_string()),
            ..Default::default()
        })
        .await
        .unwrap_err();
    assert!(matches!(
        conflict,
        lance_core::Error::Namespace { ref source, .. }
            if matches!(
                source.downcast_ref::<NamespaceError>(),
                Some(NamespaceError::ConcurrentModification { .. })
            )
    ));
}
