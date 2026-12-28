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
use lance_io::utils::tracking_store::IOTracker;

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
    let reader = |ids: Vec<i32>| {
        let batch = arrow_array::record_batch!(("id", Int32, ids)).unwrap();
        let schema = batch.schema();
        RecordBatchIterator::new([Ok(batch)], schema)
    };
    let mut source = Dataset::write(
        reader(vec![1]),
        "s3://branch-fixture/table",
        Some(params.clone()),
    )
    .await
    .unwrap();
    let tracker = Arc::new(IOTracker::default());
    let mut independent = params.store_params.clone().unwrap();
    independent.aws_credentials = Some(Arc::new(AwsCredentialAdapter::new(
        Arc::new(Credentials::new(
            "independent-fixture",
            "fixture-secret",
            None,
            None,
            "test",
        )),
        Duration::from_secs(60),
    )));
    let error = source
        .create_branch("wrong-binding", 1, Some(independent.clone()))
        .await
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("retain the held process-local AWS storage binding")
    );
    // Invalid one-step creation must leave the name free. The separate
    // completion entry point must also reject a changed provider.
    let reservation = source.reserve_branch("wrong-binding", 1).await.unwrap();
    let error = source
        .complete_branch(reservation, Some(independent.clone()))
        .await
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("retain the held process-local AWS storage binding")
    );
    assert!(source.checkout_branch("wrong-binding").await.is_err());
    source.delete_branch("wrong-binding").await.unwrap();
    independent.backend_wrappers.push(tracker.clone());

    let mut first = source
        .create_branch("first", 1, params.store_params.clone())
        .await
        .unwrap();
    assert_eq!(first.scan().try_into_batch().await.unwrap().num_rows(), 1);
    let second = first.create_branch("second", 1, None).await.unwrap();
    assert_eq!(second.scan().try_into_batch().await.unwrap().num_rows(), 1);
    let base_id = second
        .manifest()
        .base_paths
        .values()
        .find(|base| base.id != 0 && base.path == first.uri())
        .unwrap()
        .id;
    let merge_write_params = WriteParams {
        max_rows_per_file: 1,
        base_store_params: Some(HashMap::from([(first.uri().to_string(), independent)])),
        ..Default::default()
    };
    let mut merged = Arc::new(second);
    for (include_primary, ids, expected) in [
        (false, vec![2, 3], [Some(base_id), Some(base_id)]),
        (true, vec![4, 5], [None, Some(base_id)]),
    ] {
        let previous_max = merged
            .manifest()
            .fragments
            .iter()
            .map(|fragment| fragment.id)
            .max()
            .unwrap();
        let mut merge = MergeInsertBuilder::try_new(merged, vec!["id".into()]).unwrap();
        merge
            .with_params(&merge_write_params)
            .when_not_matched(WhenNotMatched::InsertAll)
            .target_all_bases(include_primary);
        tracker.incremental_stats();
        (merged, _) = merge
            .try_build()
            .unwrap()
            .execute_reader(reader(ids))
            .await
            .unwrap();
        let mut placed = merged
            .manifest()
            .fragments
            .iter()
            .filter(|fragment| fragment.id > previous_max)
            .flat_map(|fragment| fragment.files.iter().map(|file| file.base_id))
            .collect::<Vec<_>>();
        placed.sort_unstable();
        assert_eq!(placed, expected, "include_primary={include_primary}");
        assert!(
            tracker.incremental_stats().write_iops > 0,
            "write bypassed the explicit binding"
        );
    }
    assert_eq!(merged.scan().try_into_batch().await.unwrap().num_rows(), 5);
    assert!(
        tracker.incremental_stats().read_iops > 0,
        "committed handle lost the explicit binding"
    );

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
        reader(vec![6]),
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
    assert_eq!(merged.scan().try_into_batch().await.unwrap().num_rows(), 5);
}
