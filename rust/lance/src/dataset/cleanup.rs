// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! A task to clean up a lance dataset, removing files that are no longer
//! needed. [`lance_table_runtime::cleanup`] documents what it deletes.

mod mem_wal;

use std::sync::Arc;

use futures::FutureExt;
use lance_core::{Error, Result};
use lance_table::format::Manifest;
use lance_table_runtime::cleanup::MemWalBlobProtection;
pub use lance_table_runtime::cleanup::{
    CleanupCandidateFile, CleanupExplanation, CleanupFileKind, CleanupOperation, CleanupPolicy,
    CleanupPolicyBuilder, CleanupReferencedBranch, CleanupReport, CleanupRule, InventoryEntry,
    InventoryStream, PayloadMergeConfig, RemovalStats, RetentionPolicy, distributed,
    parse_cleanup_policy, retention,
};

use crate::{Dataset, utils::temporal::utc_now};

/// Deletes old versions of a dataset, removing files that are no longer
/// needed.
///
/// This function will remove old manifest files, data files, indexes,
/// delete files, and transaction files.
///
/// It will only remove files that are not referenced by any valid manifest.
///
/// The latest manifest is always considered valid and will not be removed
/// even if it satisfied the cleanup policy.
pub async fn cleanup_old_versions(
    dataset: &Dataset,
    policy: CleanupPolicy,
) -> Result<RemovalStats> {
    dataset.cleanup(policy).execute().await
}

pub(super) fn mem_wal_blob_protection() -> Option<Arc<dyn MemWalBlobProtection>> {
    Some(Arc::new(mem_wal::MemWalShards))
}

/// If the dataset config has `lance.auto_cleanup` parameters set,
/// this function automatically calls `dataset.cleanup_old_versions`
/// every `lance.auto_cleanup.interval` versions for legacy filters, or every
/// `lance.auto_cleanup.policy_interval` versions for retention rules. Retention
/// activation requires removing the legacy interval so older writers skip cleanup.
/// Unverified deletion and errors on tagged old versions are disabled.
pub async fn auto_cleanup_hook(
    dataset: &Dataset,
    manifest: &Manifest,
) -> Result<Option<RemovalStats>> {
    let Some(operation) = CleanupOperation::from_auto_cleanup_config(
        dataset.table_view(),
        manifest,
        false,
        mem_wal_blob_protection(),
        utc_now,
    )
    .await?
    else {
        return Ok(None);
    };
    // Bound the cleanup future's type depth in commit callers.
    Ok(Some(operation.execute().boxed().await?))
}

/// This is trigger when a parent branch is cleaning and `clean_referenced_branches` is set as true
/// For cascade branches, some cleanup parameters need be overridden.
pub async fn cleanup_cascade_branch(
    dataset: &Dataset,
    manifest: &Manifest,
) -> Result<Option<RemovalStats>> {
    let Some(operation) = CleanupOperation::from_auto_cleanup_config(
        dataset.table_view(),
        manifest,
        false,
        mem_wal_blob_protection(),
        utc_now,
    )
    .await?
    else {
        return Ok(None);
    };
    Ok(Some(operation.execute_as_cascade().await?))
}

/// Build the eligible automatic cleanup policy from the manifest configuration.
///
/// The returned policy includes the legacy QPS field, but not operation-level
/// concurrency. Time-bucket retention cannot be represented by this legacy
/// policy type and returns an error instead of silently discarding its survivors.
/// Use [`auto_cleanup_hook`] to execute with all configured options.
///
/// ```
/// # use lance::{Dataset, Result};
/// # use lance::dataset::cleanup::build_cleanup_policy;
/// # async fn example(dataset: &Dataset, manifest: &lance_table::format::Manifest) -> Result<()> {
/// let policy = build_cleanup_policy(dataset, manifest).await?;
/// # Ok(())
/// # }
/// ```
pub async fn build_cleanup_policy(
    dataset: &Dataset,
    manifest: &Manifest,
) -> Result<Option<CleanupPolicy>> {
    let operation = CleanupOperation::from_auto_cleanup_config(
        dataset.table_view(),
        manifest,
        false,
        mem_wal_blob_protection(),
        utc_now,
    )
    .await?;
    let Some(operation) = operation else {
        return Ok(None);
    };
    operation.into_policy().map(Some).ok_or_else(|| {
        Error::not_supported(
            "build_cleanup_policy cannot represent keep_one retention; use auto_cleanup_hook instead",
        )
    })
}

#[cfg(test)]
mod tests;
