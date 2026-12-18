// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Helpers for converting between [`Dataset`] and [`TableIdentifier`](pb::TableIdentifier) proto.

use std::sync::Arc;

use lance_core::Result;
use lance_datafusion::pb;
use lance_io::object_store::StorageOptions;
use prost::Message;

use crate::Dataset;
use crate::dataset::builder::DatasetBuilder;

/// Build a [`TableIdentifier`] from a [`Dataset`].
///
/// Default: lightweight mode (uri + version + etag only, no serialized manifest).
/// Includes the dataset's latest storage options (if any) so the remote executor
/// can open or cache the dataset with the correct storage configuration.
pub async fn table_identifier_from_dataset(dataset: &Dataset) -> Result<pb::TableIdentifier> {
    dataset.ensure_published()?;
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
    })
}

/// Build a [`TableIdentifier`] with serialized manifest bytes included.
///
/// Fast path: remote executor skips manifest read from storage.
pub async fn table_identifier_from_dataset_with_manifest(
    dataset: &Dataset,
) -> Result<pb::TableIdentifier> {
    dataset.ensure_published()?;
    let manifest_proto = lance_table::format::pb::Manifest::from(dataset.manifest.as_ref());
    Ok(pb::TableIdentifier {
        uri: dataset.uri().to_string(),
        version: dataset.manifest.version,
        manifest_etag: dataset.manifest_location().e_tag.clone(),
        serialized_manifest: Some(manifest_proto.encode_to_vec()),
        storage_options: dataset
            .latest_storage_options()
            .await?
            .map(|StorageOptions(m)| m)
            .unwrap_or_default(),
    })
}

/// Open a dataset from a table identifier proto.
pub async fn open_dataset_from_table_identifier(
    table_id: &pb::TableIdentifier,
) -> Result<Arc<Dataset>> {
    let mut builder = DatasetBuilder::from_uri(&table_id.uri).with_version(table_id.version);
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
/// If `dataset` is `Some`, returns it directly. Otherwise, opens the dataset
/// from the table identifier proto.
pub async fn resolve_dataset(
    dataset: Option<Arc<Dataset>>,
    table_id: Option<&pb::TableIdentifier>,
) -> Result<Arc<Dataset>> {
    use lance_core::Error;
    match dataset {
        Some(ds) => Ok(ds),
        None => {
            let table_id = table_id.ok_or_else(|| {
                Error::invalid_input_source("Missing TableIdentifier in proto".into())
            })?;
            open_dataset_from_table_identifier(table_id).await
        }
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

    async fn make_test_dataset() -> (Arc<Dataset>, tempfile::TempDir) {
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
        (Arc::new(ds), dir)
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
            serialized_manifest: None,
            storage_options: HashMap::new(),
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
            manifest_etag: None,
            serialized_manifest: None,
            storage_options: opts.clone(),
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

        // Verify the serialized manifest bytes decode
        let manifest_bytes = id.serialized_manifest.as_ref().unwrap();
        let _manifest_proto =
            lance_table::format::pb::Manifest::decode(manifest_bytes.as_slice()).unwrap();

        // Roundtrip: open the dataset back from the identifier (with manifest)
        let back = open_dataset_from_table_identifier(&id).await.unwrap();
        assert_eq!(back.uri(), dataset.uri());
        assert_eq!(back.manifest.version, dataset.manifest.version);
    }
}
