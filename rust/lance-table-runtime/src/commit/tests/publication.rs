// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use crate::commit::ManifestPublication;
use lance_table::format::{BasePath, pb};
use prost::Message;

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

#[tokio::test]
async fn mixed_update_blocks_a_stale_base_registration() {
    let initial = test_commit_table(4, 2).await;
    let mut staged = append_transaction(&initial, "rows.lance", &[4]).await;
    // Keep the transaction separate so the fixture can supply the bytes of a
    // writer that already understands mixed updates.
    staged.transaction_properties = Some(Arc::new(HashMap::from([(
        "payload".into(),
        "x".repeat(crate::commit::MAX_INLINE_TRANSACTION_BYTES + 1),
    )])));
    let latest = CommitBuilder::new(Arc::new(initial.clone()))
        .execute(staged)
        .await
        .unwrap();
    assert!(latest.manifest.transaction_section.is_none());
    let path = latest
        .transactions_dir()
        .join(latest.manifest.transaction_file.as_deref().unwrap());
    let fragments = &latest.manifest.fragments;
    let mixed = pb::transaction::MixedUpdate {
        rewritten_rows: Some(pb::transaction::Update {
            removed_fragment_ids: vec![fragments[0].id],
            new_fragments: vec![(&fragments[2]).into()],
            ..Default::default()
        }),
        column_patches: vec![pb::transaction::mixed_update::ColumnPatch {
            fragment: Some((&fragments[1]).into()),
            updated_row_offsets: None,
            rewritten_field_ids: vec![1],
        }],
    };
    let record = pb::Transaction {
        read_version: initial.version_id(),
        uuid: Uuid::new_v4().to_string(),
        operation: Some(pb::transaction::Operation::MixedUpdate(mixed)),
        ..Default::default()
    };
    latest
        .state
        .object_store
        .put(&path, &record.encode_to_vec())
        .await
        .unwrap();
    latest.state.metadata_cache.clear().await;
    let history = latest.get_transactions(2).await.unwrap();
    assert_eq!(history.len(), 2);
    let mixed = history[0].as_ref().unwrap();
    assert_eq!(mixed.uuid, record.uuid);
    assert_eq!(mixed.read_version, initial.version_id());
    assert!(matches!(mixed.operation, Operation::Unknown { .. }));
    let err = pb::Transaction::try_from(mixed).unwrap_err();
    assert!(matches!(err, Error::NotSupported { .. }), "{err}");
    assert!(err.to_string().contains(&record.uuid), "{err}");
    let add_base = Transaction::new(
        initial.version_id(),
        Operation::UpdateBases {
            new_bases: vec![BasePath {
                id: 1,
                path: "memory://other".into(),
                name: None,
                is_dataset_root: false,
            }],
        },
        None,
    );
    let err = CommitBuilder::new(Arc::new(initial))
        .execute(add_base)
        .await
        .unwrap_err();
    assert!(
        matches!(err, Error::IncompatibleTransaction { .. }),
        "{err}"
    );
    assert!(err.to_string().contains("Unknown at version 2"), "{err}");
    assert_eq!(
        latest.latest_version_id().await.unwrap(),
        latest.version_id()
    );
    assert_eq!(latest.count_rows().await.unwrap(), 5);
}
