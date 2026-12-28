// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

#![cfg(feature = "aws")]

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use arrow_array::RecordBatchIterator;
use lance::dataset::write::merge_insert::{MergeInsertBuilder, WhenNotMatched};
use lance::dataset::{WriteMode, WriteParams};
use lance::session::Session;
use lance::{Dataset, Result};
use lance_io::storage::providers::memory::MemoryStoreProvider;
use lance_io::storage::{
    StorageOptionsAccessor, StorageOptionsProvider, StorageParams, StorageProvider,
};
use lance_io::utils::testing::TestStorageProvider;

#[tokio::test]
async fn local_aws_binding_survives_branch_creation_merge_and_main_cleanup() {
    use aws_credential_types::Credentials;
    use lance_io::storage::providers::aws::AwsCredentialAdapter;

    #[derive(Debug)]
    struct NamespaceRegion(HashMap<String, String>);

    #[lance_derive::async_trait]
    impl StorageOptionsProvider for NamespaceRegion {
        async fn fetch_storage_options(&self) -> Result<Option<HashMap<String, String>>> {
            Ok(Some(self.0.clone()))
        }

        fn provider_id(&self) -> String {
            "branch-fixture-region".into()
        }
    }

    // Use the production S3 URI and binding checks over a recording-free
    // in-memory backend. Signed requests are covered by the lance-io fixtures.
    let mut config = MemoryStoreProvider
        .new_backend("memory:///".parse().unwrap(), &StorageParams::default())
        .await
        .unwrap();
    config.scheme = "s3".into();
    config.store_prefix = Some("s3$branch-fixture".into());
    let session = Arc::new(Session::default());
    session
        .store_registry()
        .insert("s3", Arc::new(TestStorageProvider(config)));
    let routing = HashMap::from([("aws_region".into(), "us-east-1".into())]);
    let params = WriteParams {
        session: Some(session),
        store_params: Some(StorageParams {
            aws_credentials: Some(Arc::new(AwsCredentialAdapter::new(
                Arc::new(Credentials::new(
                    "fixture-key",
                    "fixture-secret",
                    None,
                    None,
                    "test",
                )),
                Duration::from_secs(60),
            ))),
            storage_options_accessor: Some(Arc::new(
                StorageOptionsAccessor::with_initial_and_provider(
                    routing.clone(),
                    Arc::new(NamespaceRegion(routing)),
                ),
            )),
            ..Default::default()
        }),
        ..Default::default()
    };
    let reader = |id: i32| {
        let batch = arrow_array::record_batch!(("id", Int32, [id])).unwrap();
        let schema = batch.schema();
        RecordBatchIterator::new([Ok(batch)], schema)
    };
    let mut source = Dataset::write(reader(1), "s3://branch-fixture/table", Some(params.clone()))
        .await
        .unwrap();
    let mut first = source.create_branch("first", 1, None).await.unwrap();
    assert_eq!(first.scan().try_into_batch().await.unwrap().num_rows(), 1);
    let second = first.create_branch("second", 1, None).await.unwrap();
    assert_eq!(second.scan().try_into_batch().await.unwrap().num_rows(), 1);
    assert!(
        second
            .manifest()
            .base_paths
            .values()
            .any(|base| base.id != 0 && base.path == first.uri())
    );

    let mut merge = MergeInsertBuilder::try_new(Arc::new(second), vec!["id".into()]).unwrap();
    merge
        .when_not_matched(WhenNotMatched::InsertAll)
        .target_all_bases(true);
    let (merged, _) = merge
        .try_build()
        .unwrap()
        .execute_reader(reader(2))
        .await
        .unwrap();
    assert_eq!(merged.scan().try_into_batch().await.unwrap().num_rows(), 2);

    let target = "s3+ddb://branch-fixture/clone?ddbTableName=commits";
    for result in [
        source
            .shallow_clone(target, 1, params.store_params.clone())
            .await,
        source
            .deep_clone(target, 1, params.store_params.clone())
            .await,
    ] {
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("retain the source DynamoDB commit binding")
        );
    }

    let updated = Dataset::write(
        reader(3),
        Arc::new(source),
        Some(WriteParams {
            mode: WriteMode::Append,
            ..params
        }),
    )
    .await
    .unwrap();
    updated
        .cleanup_old_versions(chrono::TimeDelta::zero(), Some(false), None)
        .await
        .unwrap();
    assert_eq!(first.scan().try_into_batch().await.unwrap().num_rows(), 1);
    assert_eq!(merged.scan().try_into_batch().await.unwrap().num_rows(), 2);
}
