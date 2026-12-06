// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use crate::commit::ManifestPublication;

/// A handler whose commit never returns in time.
#[derive(Debug)]
struct SlowCommitHandler;

#[async_trait::async_trait]
impl CommitHandler for SlowCommitHandler {
    async fn commit(
        &self,
        _manifest: &mut Manifest,
        _indices: Option<Vec<IndexMetadata>>,
        _base_path: &Path,
        _object_store: &ObjectStore,
        _manifest_writer: ManifestWriter,
        _naming_scheme: ManifestNamingScheme,
        _transaction: Option<lance_table::format::Transaction>,
    ) -> Result<ManifestLocation, CommitError> {
        tokio::time::sleep(Duration::from_secs(3600)).await;
        unreachable!("every commit here is cut off by its timeout")
    }
}

/// A timeout drops the commit wherever it was, possibly after the manifest
/// landed, so it must report the publication as unknown rather than leave the
/// caller's verdict standing.
#[tokio::test]
async fn commit_timeout_reports_unknown_publication() {
    let table = test_commit_table(2, 1).await;
    let transaction = append_transaction(&table, "commit-timeout.lance", &[1, 2, 3]).await;
    let mut publication = ManifestPublication::NotPublished;
    let error = CommitBuilder::new(Arc::new(table))
        .with_commit_handler(Arc::new(SlowCommitHandler))
        .with_timeout(Some(Duration::from_millis(1)))
        .execute_with_publication(transaction, None, Some(&mut publication))
        .await
        .expect_err("the commit must time out");
    assert!(matches!(error, Error::Timeout { .. }), "{error}");
    assert_eq!(publication, ManifestPublication::Unknown);
}
