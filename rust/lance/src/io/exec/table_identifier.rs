// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Helpers for converting between [`Dataset`] and [`TableIdentifier`](pb::TableIdentifier) proto.

use std::sync::Arc;

use lance_core::{Error, Result};
use lance_datafusion::pb;
use lance_io::object_store::{StorageOptions, has_remote_store_authority};
use prost::Message;

use crate::Dataset;
use crate::dataset::builder::DatasetBuilder;
use crate::dataset::refs::{BranchLocation, check_valid_branch};

/// Build a [`TableIdentifier`] from a [`Dataset`].
///
/// Includes the snapshot identity and latest storage options. An authorized
/// branch handle also carries its table root and branch selector.
pub async fn table_identifier_from_dataset(dataset: &Dataset) -> Result<pb::TableIdentifier> {
    dataset.ensure_published()?;
    let (table_root_uri, branch) = dataset
        .refs
        .table_root_and_branch()
        .map(|(root, branch)| (Some(root.to_owned()), Some(branch.to_owned())))
        .unwrap_or_default();
    Ok(pb::TableIdentifier {
        uri: dataset.uri().to_string(),
        version: dataset.manifest.version,
        manifest_etag: dataset.manifest_location().e_tag.clone(),
        serialized_manifest: None,
        storage_options: dataset
            .latest_storage_options()
            .await?
            .map(|StorageOptions(m)| m)
            .unwrap_or_default(),
        table_root_uri,
        branch,
    })
}

/// Build a [`TableIdentifier`] with serialized manifest bytes included.
///
/// Fast path: remote executor skips manifest read from storage.
pub async fn table_identifier_from_dataset_with_manifest(
    dataset: &Dataset,
) -> Result<pb::TableIdentifier> {
    let mut table_id = table_identifier_from_dataset(dataset).await?;
    let manifest_proto = lance_table::format::pb::Manifest::from(dataset.manifest.as_ref());
    table_id.serialized_manifest = Some(manifest_proto.encode_to_vec());
    Ok(table_id)
}

/// Open a dataset from a table identifier proto using its primary store binding.
///
/// For a snapshot with cross-store or out-of-root local registered bases, the
/// executor must open the snapshot with [`DatasetBuilder::with_base_store_params`]
/// and pass the resulting handle to the decoder. The identifier carries no base
/// grants.
pub async fn open_dataset_from_table_identifier(
    table_id: &pb::TableIdentifier,
) -> Result<Arc<Dataset>> {
    let mut builder = match (
        table_id.table_root_uri.as_deref(),
        table_id.branch.as_deref(),
    ) {
        (None, None) => DatasetBuilder::from_uri(&table_id.uri).with_version(table_id.version),
        (Some(root), Some(branch)) => {
            check_valid_branch(branch)?;
            if root.is_empty() || BranchLocation::branch_uri(root, branch) != table_id.uri {
                return Err(Error::invalid_input(
                    "TableIdentifier URI does not match its table root and branch",
                ));
            }
            DatasetBuilder::from_uri(root).with_branch(branch, Some(table_id.version))
        }
        _ => {
            return Err(Error::invalid_input(
                "TableIdentifier requires table_root_uri and branch together",
            ));
        }
    };
    if let Some(manifest_bytes) = &table_id.serialized_manifest {
        builder = builder.with_serialized_manifest(manifest_bytes)?;
    }
    if !table_id.storage_options.is_empty() {
        builder = builder.with_storage_options(table_id.storage_options.clone());
    }
    Ok(Arc::new(builder.load().await?))
}

/// Resolve a dataset from an optional pre-loaded instance or from a table identifier.
///
/// A supplied handle must match the identifier's URI, version, and branch scope.
/// With only a handle, use its existing binding. With only an identifier, open
/// it without external base grants.
pub async fn resolve_dataset(
    dataset: Option<Arc<Dataset>>,
    table_id: Option<&pb::TableIdentifier>,
) -> Result<Arc<Dataset>> {
    match (dataset, table_id) {
        (Some(dataset), Some(table)) => {
            if dataset.uri() != table.uri || dataset.version_id() != table.version {
                return Err(Error::invalid_input(format!(
                    "TableIdentifier requires dataset '{}' version {}, supplied '{}' version {}",
                    table.uri,
                    table.version,
                    dataset.uri(),
                    dataset.version_id(),
                )));
            }
            let scope = dataset.refs.table_root_and_branch().unzip();
            match (table.table_root_uri.as_deref(), table.branch.as_deref()) {
                (Some(root), Some(branch)) => {
                    if scope != (Some(root), Some(branch)) {
                        return Err(Error::invalid_input(
                            "TableIdentifier branch scope does not match the supplied dataset",
                        ));
                    }
                }
                (None, None) => {
                    if scope != (None, None) && !has_remote_store_authority(&table.uri) {
                        return Err(Error::invalid_input(
                            "TableIdentifier branch scope does not match the supplied dataset",
                        ));
                    }
                }
                _ => {
                    return Err(Error::invalid_input(
                        "TableIdentifier branch scope requires table_root_uri and branch together",
                    ));
                }
            }
            Ok(dataset)
        }
        (Some(dataset), None) => Ok(dataset),
        (None, Some(table)) => open_dataset_from_table_identifier(table).await,
        (None, None) => Err(Error::invalid_input_source(
            "Missing TableIdentifier in proto".into(),
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::cast::AsArray;
    use arrow_array::types::UInt32Type;
    use arrow_array::{RecordBatchIterator, record_batch};
    use datafusion::prelude::SessionContext;
    use lance_datagen::{array, gen_batch};
    use rstest::rstest;
    use std::collections::HashMap;

    use crate::dataset::{InsertBuilder, WriteMode, WriteParams};
    use crate::io::exec::filtered_read::{FilteredReadExec, FilteredReadOptions};
    use crate::io::exec::filtered_read_proto::{
        filtered_read_exec_to_proto, filtered_read_exec_to_proto_v2,
        filtered_read_exec_to_proto_with_table, filtered_read_exec_to_proto_with_table_v2,
    };

    async fn make_test_dataset() -> (Dataset, tempfile::TempDir) {
        let dir = tempfile::tempdir().unwrap();
        let batch = gen_batch()
            .col("x", array::step::<UInt32Type>())
            .col("y", array::step::<UInt32Type>())
            .into_batch_rows(lance_datagen::RowCount::from(100))
            .unwrap();
        let path = dir.path().join("test.lance");
        let ds = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
            path.to_str().unwrap(),
            None,
        )
        .await
        .unwrap();
        (ds, dir)
    }

    async fn staged_dataset_after_competing_append() -> (Arc<Dataset>, tempfile::TempDir) {
        let dir = tempfile::tempdir().unwrap();
        let dataset = Arc::new(
            InsertBuilder::new(dir.path().to_str().unwrap())
                .execute(vec![record_batch!(("x", UInt32, [0])).unwrap()])
                .await
                .unwrap(),
        );
        let mut transaction = dataset.begin_experimental_transaction().await.unwrap();
        transaction
            .append(vec![record_batch!(("x", UInt32, [1])).unwrap()])
            .await
            .unwrap();
        let scanner = transaction.scan().unwrap();
        let mut plans = vec![scanner.create_plan().await.unwrap()];
        let staged_dataset = loop {
            let plan = plans.pop().expect("scan must contain a FilteredReadExec");
            if let Some(read) = plan.downcast_ref::<FilteredReadExec>() {
                break read.dataset().clone();
            }
            plans.extend(plan.children().into_iter().cloned());
        };
        InsertBuilder::new(dataset)
            .with_params(&WriteParams {
                mode: WriteMode::Append,
                ..Default::default()
            })
            .execute(vec![record_batch!(("x", UInt32, [2])).unwrap()])
            .await
            .unwrap();
        let staged_rows = scanner.try_into_batch().await.unwrap();
        assert_eq!(
            staged_rows["x"].as_primitive::<UInt32Type>().values(),
            &[0, 1]
        );
        (staged_dataset, dir)
    }

    #[rstest]
    #[case::identifier(false)]
    #[case::embedded_manifest(true)]
    #[tokio::test]
    async fn test_staged_dataset_serialization_is_rejected(#[case] include_manifest: bool) {
        let (staged_dataset, _dir) = staged_dataset_after_competing_append().await;
        let error = if include_manifest {
            table_identifier_from_dataset_with_manifest(&staged_dataset).await
        } else {
            table_identifier_from_dataset(&staged_dataset).await
        }
        .unwrap_err();
        assert!(matches!(error, lance_core::Error::InvalidInput { .. }));
        assert!(error.to_string().contains("staged"));
    }

    #[derive(Debug, Clone, Copy)]
    enum ScanEncoder {
        V1,
        V1WithTable,
        V2,
        V2WithTable,
    }

    #[rstest]
    #[case::v1(ScanEncoder::V1)]
    #[case::v1_with_table(ScanEncoder::V1WithTable)]
    #[case::v2(ScanEncoder::V2)]
    #[case::v2_with_table(ScanEncoder::V2WithTable)]
    #[tokio::test]
    async fn test_staged_dataset_scan_serialization_is_rejected(#[case] encoder: ScanEncoder) {
        let (staged_dataset, _dir) = staged_dataset_after_competing_append().await;
        let options = FilteredReadOptions::basic_full_read(&staged_dataset);
        let exec = FilteredReadExec::try_new(staged_dataset.clone(), options, None).unwrap();
        let state = SessionContext::new().state();
        let prebuilt_identifier = pb::TableIdentifier {
            uri: staged_dataset.uri().to_string(),
            version: staged_dataset.version().version,
            ..Default::default()
        };
        let error = match encoder {
            ScanEncoder::V1 => filtered_read_exec_to_proto(&exec, &state).await.err(),
            ScanEncoder::V1WithTable => {
                filtered_read_exec_to_proto_with_table(&exec, &state, prebuilt_identifier).err()
            }
            ScanEncoder::V2 => filtered_read_exec_to_proto_v2(&exec, &state).await.err(),
            ScanEncoder::V2WithTable => {
                filtered_read_exec_to_proto_with_table_v2(&exec, &state, prebuilt_identifier).err()
            }
        }
        .unwrap();
        assert!(matches!(error, lance_core::Error::InvalidInput { .. }));
        assert!(error.to_string().contains("uncommitted staged dataset"));
    }

    #[test]
    fn test_table_identifier_proto_roundtrip() {
        let id = pb::TableIdentifier {
            uri: "s3://bucket/table.lance".to_string(),
            version: 42,
            manifest_etag: Some("etag123".to_string()),
            ..Default::default()
        };
        let bytes = id.encode_to_vec();
        let back = pb::TableIdentifier::decode(bytes.as_slice()).unwrap();
        assert_eq!(id.uri, back.uri);
        assert_eq!(id.version, back.version);
        assert_eq!(id.manifest_etag, back.manifest_etag);
        assert!(back.serialized_manifest.is_none());
    }

    #[test]
    fn test_table_identifier_proto_with_storage_options() {
        let mut opts = HashMap::new();
        opts.insert("region".to_string(), "us-east-1".to_string());
        opts.insert("endpoint".to_string(), "https://s3.example.com".to_string());

        let id = pb::TableIdentifier {
            uri: "s3://bucket/table.lance".to_string(),
            version: 7,
            storage_options: opts.clone(),
            ..Default::default()
        };
        let bytes = id.encode_to_vec();
        let back = pb::TableIdentifier::decode(bytes.as_slice()).unwrap();
        assert_eq!(back.storage_options, opts);
    }

    #[tokio::test]
    async fn test_table_identifier_from_dataset_roundtrip() {
        let (dataset, _dir) = make_test_dataset().await;

        let id = table_identifier_from_dataset(&dataset).await.unwrap();
        assert_eq!(id.uri, dataset.uri());
        assert_eq!(id.version, dataset.manifest.version);
        assert!(id.serialized_manifest.is_none());
        assert!(id.table_root_uri.is_none());
        assert!(id.branch.is_none());

        // Roundtrip: open the dataset back from the identifier
        let back = open_dataset_from_table_identifier(&id).await.unwrap();
        assert_eq!(back.uri(), dataset.uri());
        assert_eq!(back.manifest.version, dataset.manifest.version);
    }

    #[tokio::test]
    async fn test_table_identifier_with_manifest_roundtrip() {
        let (dataset, _dir) = make_test_dataset().await;

        let id = table_identifier_from_dataset_with_manifest(&dataset)
            .await
            .unwrap();
        assert_eq!(id.uri, dataset.uri());
        assert_eq!(id.version, dataset.manifest.version);
        assert!(id.serialized_manifest.is_some());
        assert!(id.table_root_uri.is_none());
        assert!(id.branch.is_none());

        // Verify the serialized manifest bytes decode
        let manifest_bytes = id.serialized_manifest.as_ref().unwrap();
        let _manifest_proto =
            lance_table::format::pb::Manifest::decode(manifest_bytes.as_slice()).unwrap();

        // Roundtrip: open the dataset back from the identifier (with manifest)
        let back = open_dataset_from_table_identifier(&id).await.unwrap();
        assert_eq!(back.uri(), dataset.uri());
        assert_eq!(back.manifest.version, dataset.manifest.version);
    }

    #[rstest]
    #[case::lightweight(false)]
    #[case::serialized_manifest(true)]
    #[tokio::test]
    async fn test_table_identifier_reads_branch_and_main_at_same_version(
        #[case] include_manifest: bool,
    ) {
        let directory = tempfile::tempdir().unwrap();
        let uri = directory.path().join("tree").join("table");
        let rows = |id| {
            let batch = record_batch!(("id", Int32, [id])).unwrap();
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema())
        };
        let mut main = Dataset::write(rows(0), uri.to_str().unwrap(), None)
            .await
            .unwrap();
        let mut branch = main.create_branch("team/dev", 1, None).await.unwrap();
        branch.append(rows(1), None).await.unwrap();
        main.append(rows(2), None).await.unwrap();
        assert_eq!(main.version_id(), branch.version_id());

        for (dataset, selector, expected) in
            [(&main, None, [0, 2]), (&branch, Some("team/dev"), [0, 1])]
        {
            let identifier = if include_manifest {
                table_identifier_from_dataset_with_manifest(dataset)
                    .await
                    .unwrap()
            } else {
                table_identifier_from_dataset(dataset).await.unwrap()
            };
            let identifier =
                pb::TableIdentifier::decode(identifier.encode_to_vec().as_slice()).unwrap();
            assert_eq!(identifier.uri, dataset.uri());
            assert_eq!(identifier.version, 2);
            assert_eq!(identifier.branch.as_deref(), selector);
            assert_eq!(
                identifier.table_root_uri.as_deref(),
                selector.map(|_| main.uri())
            );
            let restored = open_dataset_from_table_identifier(&identifier)
                .await
                .unwrap();
            assert_eq!(restored.uri(), dataset.uri());
            assert_eq!(restored.version_id(), 2);
            assert_eq!(
                restored
                    .scan()
                    .scan_in_order(true)
                    .try_into_batch()
                    .await
                    .unwrap(),
                record_batch!(("id", Int32, expected.to_vec())).unwrap(),
            );
            if selector.is_some() {
                let legacy = pb::TableIdentifier {
                    table_root_uri: None,
                    branch: None,
                    ..identifier
                };
                let legacy =
                    pb::TableIdentifier::decode(legacy.encode_to_vec().as_slice()).unwrap();
                let error = open_dataset_from_table_identifier(&legacy)
                    .await
                    .unwrap_err();
                assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
                assert!(error.to_string().contains("base_store_params"), "{error}");
            }
        }
    }

    #[tokio::test]
    async fn test_table_identifier_rejects_inconsistent_branch_binding() {
        let (mut main, _directory) = make_test_dataset().await;
        let branch = main.create_branch("dev", 1, None).await.unwrap();
        let identifier = table_identifier_from_dataset_with_manifest(&branch)
            .await
            .unwrap();
        let main_identifier = table_identifier_from_dataset_with_manifest(&main)
            .await
            .unwrap();
        let cases = [
            (
                pb::TableIdentifier {
                    branch: None,
                    ..identifier.clone()
                },
                "requires table_root_uri and branch together",
            ),
            (
                pb::TableIdentifier {
                    table_root_uri: None,
                    ..identifier.clone()
                },
                "requires table_root_uri and branch together",
            ),
            (
                pb::TableIdentifier {
                    uri: main_identifier.uri,
                    ..identifier.clone()
                },
                "URI does not match",
            ),
            (
                pb::TableIdentifier {
                    serialized_manifest: main_identifier.serialized_manifest,
                    ..identifier.clone()
                },
                "belongs to branch 'main', expected 'dev'",
            ),
            (
                pb::TableIdentifier {
                    version: identifier.version + 1,
                    ..identifier
                },
                "has version 1, expected 2",
            ),
        ];
        for (identifier, message) in cases {
            let error = open_dataset_from_table_identifier(&identifier)
                .await
                .unwrap_err();
            assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
            assert!(error.to_string().contains(message), "{error}");
        }
    }

    #[tokio::test]
    async fn test_table_identifier_remote_legacy_branch_roundtrip() {
        let uri = "shared-memory://table-id-remote-branch/table";
        let rows = |id| {
            let batch = record_batch!(("id", Int32, [id])).unwrap();
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema())
        };
        let mut main = Dataset::write(rows(0), uri, None).await.unwrap();
        let mut branch = main.create_branch("work", 1, None).await.unwrap();
        branch.append(rows(1), None).await.unwrap();

        let legacy = pb::TableIdentifier {
            uri: branch.uri().to_string(),
            version: branch.version_id(),
            ..Default::default()
        };
        let restored = open_dataset_from_table_identifier(&legacy).await.unwrap();
        assert_eq!(restored.count_rows(None).await.unwrap(), 2);

        let resolved = resolve_dataset(Some(restored.clone()), Some(&legacy))
            .await
            .unwrap();
        assert!(Arc::ptr_eq(&restored, &resolved));
    }
}
