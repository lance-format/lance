// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Contract tests for custom commit handlers used by retention.

use std::sync::atomic::{AtomicUsize, Ordering};

use futures::future::BoxFuture;
use lance_io::storage::{Path, Storage};
use lance_table::format::{IndexMetadata, Manifest, Transaction as ManifestTransaction};
use lance_table::io::commit::{
    CommitError, CommitHandler, ManifestLocation, ManifestNamingScheme, ManifestWriter,
    RenameCommitHandler, VersionTagResolver,
};

use super::*;
use crate::dataset::expire::{
    ExpireVersionsPolicyBuilder, expire_versions, explain_expire_versions,
};

/// A handler whose normal read path "repairs" a version, as a catalog-backed
/// handler that registers a missing version would. Retention must not use that
/// path: a dry-run cleanup or expiry must not publish a version.
#[derive(Debug)]
struct RepairingCommitHandler {
    inner: Arc<dyn CommitHandler>,
    repairs: Arc<AtomicUsize>,
    cleanup_resolutions: Arc<AtomicUsize>,
    cleanup_manifest_calls: Arc<AtomicUsize>,
    /// Whether `cleanup_manifest` can prove which record owns a version.
    cleanup_manifest_answers: bool,
}

#[lance_derive::async_trait]
impl CommitHandler for RepairingCommitHandler {
    fn version_tag_resolver(&self) -> Option<&dyn VersionTagResolver> {
        self.inner.version_tag_resolver()
    }

    fn returns_written_manifest_etag(&self) -> bool {
        self.inner.returns_written_manifest_etag()
    }

    fn check_can_commit(&self) -> Result<()> {
        self.inner.check_can_commit()
    }

    fn is_manifest_write_once(&self) -> bool {
        self.inner.is_manifest_write_once()
    }

    fn is_version_not_found_definitive(&self) -> bool {
        self.inner.is_version_not_found_definitive()
    }

    fn propagate_commit_error_after_success(&self) -> bool {
        self.inner.propagate_commit_error_after_success()
    }

    fn uses_native_initial_publication(&self) -> bool {
        self.inner.uses_native_initial_publication()
    }

    async fn commit(
        &self,
        manifest: &mut Manifest,
        indices: Option<Vec<IndexMetadata>>,
        base_path: &Path,
        storage: &Storage,
        manifest_writer: ManifestWriter,
        naming_scheme: ManifestNamingScheme,
        transaction: Option<ManifestTransaction>,
    ) -> std::result::Result<ManifestLocation, CommitError> {
        self.inner
            .commit(
                manifest,
                indices,
                base_path,
                storage,
                manifest_writer,
                naming_scheme,
                transaction,
            )
            .await
    }

    async fn resolve_version_location(
        &self,
        base_path: &Path,
        version: u64,
        storage: &Storage,
    ) -> Result<ManifestLocation> {
        // Model a catalog handler that registers a version on a normal read.
        self.repairs.fetch_add(1, Ordering::SeqCst);
        self.inner
            .resolve_version_location(base_path, version, storage)
            .await
    }

    async fn resolve_latest_location(
        &self,
        base_path: &Path,
        storage: &Storage,
    ) -> Result<ManifestLocation> {
        self.repairs.fetch_add(1, Ordering::SeqCst);
        self.inner.resolve_latest_location(base_path, storage).await
    }

    async fn resolve_cleanup_location(
        &self,
        base_path: &Path,
        version: Option<u64>,
        storage: &Storage,
    ) -> Result<ManifestLocation> {
        // Retention must be read-only. Go straight to the inner handler instead
        // of `self.resolve_version_location`, which models a repair.
        self.cleanup_resolutions.fetch_add(1, Ordering::SeqCst);
        match version {
            Some(version) => {
                self.inner
                    .resolve_version_location(base_path, version, storage)
                    .await
            }
            None => self.inner.resolve_latest_location(base_path, storage).await,
        }
    }

    fn cleanup_manifest<'a>(
        &'a self,
        base: &'a Path,
        listed: &'a ManifestLocation,
        storage: &'a Storage,
    ) -> BoxFuture<'a, Result<Option<ManifestLocation>>> {
        self.cleanup_manifest_calls.fetch_add(1, Ordering::SeqCst);
        if self.cleanup_manifest_answers {
            self.inner.cleanup_manifest(base, listed, storage)
        } else {
            Box::pin(async { Ok(None) })
        }
    }
}

#[tokio::test]
async fn cleanup_and_expiry_use_read_only_resolution_for_custom_handlers() -> Result<()> {
    let uri = TempStrDir::default();
    let repairs = Arc::new(AtomicUsize::new(0));
    let cleanup_resolutions = Arc::new(AtomicUsize::new(0));
    let cleanup_manifest_calls = Arc::new(AtomicUsize::new(0));
    let handler: Arc<dyn CommitHandler> = Arc::new(RepairingCommitHandler {
        inner: Arc::new(RenameCommitHandler),
        repairs: repairs.clone(),
        cleanup_resolutions: cleanup_resolutions.clone(),
        cleanup_manifest_calls: cleanup_manifest_calls.clone(),
        cleanup_manifest_answers: true,
    });

    let data = || {
        lance_datagen::gen_batch()
            .col(
                "id",
                lance_datagen::array::step::<arrow_array::types::Int32Type>(),
            )
            .into_reader_rows(2.into(), 1.into())
    };
    let params = || WriteParams {
        commit_handler: Some(handler.clone()),
        ..Default::default()
    };

    let mut dataset = Dataset::write(data(), uri.as_str(), Some(params())).await?;
    dataset.append(data(), Some(params())).await?;
    dataset.append(data(), Some(params())).await?;
    assert_eq!(dataset.version_id(), 3);

    // The normal read path uses the repairing resolver; this makes the zero
    // below meaningful rather than vacuous.
    handler
        .resolve_version_location(&dataset.table_state.base, 1, &dataset.table_state.storage)
        .await?;
    assert!(repairs.load(Ordering::SeqCst) > 0);
    assert_eq!(cleanup_resolutions.load(Ordering::SeqCst), 0);
    assert_eq!(cleanup_manifest_calls.load(Ordering::SeqCst), 0);

    let cleanup_calls = || {
        cleanup_resolutions.load(Ordering::SeqCst) + cleanup_manifest_calls.load(Ordering::SeqCst)
    };

    // Cleanup: explain and execute both resolve the retained snapshot through
    // the read-only cleanup hooks.
    let before_repairs = repairs.load(Ordering::SeqCst);
    let before_cleanup = cleanup_calls();
    let op = dataset.cleanup(expire_below(dataset.version_id(), false));
    op.explain().await?;
    op.execute().await?;
    assert_eq!(
        repairs.load(Ordering::SeqCst),
        before_repairs,
        "cleanup must not use the repairing resolver"
    );
    assert!(
        cleanup_calls() > before_cleanup,
        "cleanup must consult a read-only cleanup hook"
    );
    assert_eq!(dataset.count_versions().await?, 1);

    // Expiry follows the same contract.
    let before_repairs = repairs.load(Ordering::SeqCst);
    let before_cleanup = cleanup_calls();
    let policy = ExpireVersionsPolicyBuilder::default()
        .before_version(dataset.version_id())
        .build();
    explain_expire_versions(&dataset, &policy).await?;
    expire_versions(&dataset, policy).await?;
    assert_eq!(
        repairs.load(Ordering::SeqCst),
        before_repairs,
        "expiry must not use the repairing resolver"
    );
    assert!(
        cleanup_calls() > before_cleanup,
        "expiry must consult a read-only cleanup hook"
    );

    Ok(())
}

#[tokio::test]
async fn cleanup_and_expiry_reject_unverifiable_custom_handler_snapshots() -> Result<()> {
    let uri = TempStrDir::default();
    let repairs = Arc::new(AtomicUsize::new(0));
    let cleanup_resolutions = Arc::new(AtomicUsize::new(0));
    let cleanup_manifest_calls = Arc::new(AtomicUsize::new(0));
    let handler: Arc<dyn CommitHandler> = Arc::new(RepairingCommitHandler {
        inner: Arc::new(RenameCommitHandler),
        repairs: repairs.clone(),
        cleanup_resolutions: cleanup_resolutions.clone(),
        cleanup_manifest_calls: cleanup_manifest_calls.clone(),
        cleanup_manifest_answers: false,
    });

    let data = || {
        lance_datagen::gen_batch()
            .col(
                "id",
                lance_datagen::array::step::<arrow_array::types::Int32Type>(),
            )
            .into_reader_rows(2.into(), 1.into())
    };
    let params = || WriteParams {
        commit_handler: Some(handler.clone()),
        ..Default::default()
    };

    let mut dataset = Dataset::write(data(), uri.as_str(), Some(params())).await?;
    dataset.append(data(), Some(params())).await?;
    dataset.append(data(), Some(params())).await?;
    assert_eq!(dataset.version_id(), 3);

    // A handler that cannot name the record behind a version cannot establish
    // ownership. Both cleanup and expiry must fail closed instead of deleting.
    let before_repairs = repairs.load(Ordering::SeqCst);
    let op = dataset.cleanup(expire_below(dataset.version_id(), false));
    let error = op
        .explain()
        .await
        .expect_err("an unverifiable cleanup snapshot must be rejected");
    assert!(matches!(error, Error::Cleanup { .. }), "{error:?}");
    let error = op
        .execute()
        .await
        .expect_err("an unverifiable cleanup snapshot must be rejected");
    assert!(matches!(error, Error::Cleanup { .. }), "{error:?}");

    let policy = ExpireVersionsPolicyBuilder::default()
        .before_version(dataset.version_id())
        .build();
    let error = explain_expire_versions(&dataset, &policy)
        .await
        .expect_err("an unverifiable expiry snapshot must be rejected");
    assert!(matches!(error, Error::Cleanup { .. }), "{error:?}");
    let error = expire_versions(&dataset, policy)
        .await
        .expect_err("an unverifiable expiry snapshot must be rejected");
    assert!(matches!(error, Error::Cleanup { .. }), "{error:?}");

    assert_eq!(dataset.count_versions().await?, 3);
    assert_eq!(
        repairs.load(Ordering::SeqCst),
        before_repairs,
        "retention must not use the repairing resolver while failing closed"
    );
    assert!(
        cleanup_resolutions.load(Ordering::SeqCst) + cleanup_manifest_calls.load(Ordering::SeqCst)
            > 0,
        "cleanup must have tried a read-only cleanup hook"
    );

    Ok(())
}
