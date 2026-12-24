// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Remove version history without touching data.
//!
//! [`expire_versions`] deletes manifests and nothing else. It never computes the set of
//! live data files, which is what makes it cheap: on a table taking thousands of commits
//! an hour, [`cleanup_old_versions`](super::cleanup::cleanup_old_versions) must read
//! every retained manifest before it can delete anything, and those manifests can total
//! terabytes. Expiry reads just the checked-out manifest to verify that the
//! handle still belongs to this table before using its version for retention.
//!
//! The data files that only an expired version referenced are left behind as garbage.
//! That is deliberate — the next `cleanup_old_versions` reclaims them, and it now has far
//! fewer manifests to read. The intended order is expire, then clean up.
//!
//! ```no_run
//! # use lance::dataset::Dataset;
//! # use lance::dataset::expire::{expire_versions, ExpireVersionsPolicyBuilder};
//! # use std::time::Duration;
//! # async fn example(dataset: &Dataset) -> lance::Result<()> {
//! // Keep everything from the last 7 days, then one version per hour before that.
//! let policy = ExpireVersionsPolicyBuilder::default()
//!     .before_timestamp(chrono::Utc::now() - chrono::TimeDelta::try_days(7).unwrap())
//!     .keep_one_per(Duration::from_secs(3600))
//!     .build();
//! let stats = expire_versions(dataset, policy).await?;
//! println!("removed {} versions", stats.versions_removed);
//! # Ok(())
//! # }
//! ```

use lance_table::io::commit::ManifestLocation;
use lance_table_runtime::expire as runtime;
pub use lance_table_runtime::expire::{
    ExpireVersionsPlan, ExpireVersionsPolicy, ExpireVersionsPolicyBuilder, ExpireVersionsStats,
    MIN_KEEP_ONE_PER,
};

use super::Dataset;
use crate::Result;

/// Select the versions to expire, without deleting anything.
pub async fn plan_expire_versions(
    dataset: &Dataset,
    policy: &ExpireVersionsPolicy,
) -> Result<(ExpireVersionsPlan, Vec<ManifestLocation>)> {
    runtime::plan_expire_versions(dataset.table_view(), policy).await
}

/// Report what [`expire_versions`] would remove, without removing it.
pub async fn explain_expire_versions(
    dataset: &Dataset,
    policy: &ExpireVersionsPolicy,
) -> Result<ExpireVersionsPlan> {
    runtime::explain_expire_versions(dataset.table_view(), policy).await
}

/// Delete expired manifests, and only manifests.
///
/// Data, deletion and transaction files are untouched, including those that only an
/// expired version referenced. Run
/// [`cleanup_old_versions`](super::cleanup::cleanup_old_versions) afterwards to reclaim
/// them.
///
/// Never removes the newest version, a tagged version on the current branch, or a version
/// a branch is rooted at. The snapshot identity and same-path drop restrictions
/// of [`Dataset::cleanup`] also apply to expiry.
///
/// If the namespace cannot guarantee that deleting a manifest retires the
/// version, nonempty plans return `NotSupported`. See [`explain_expire_versions`].
pub async fn expire_versions(
    dataset: &Dataset,
    policy: ExpireVersionsPolicy,
) -> Result<ExpireVersionsStats> {
    runtime::expire_versions(dataset.table_view(), policy).await
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    use all_asserts::assert_gt;
    use arrow_array::{RecordBatch, RecordBatchIterator, UInt32Array};
    use arrow_schema::{DataType, Field, Schema};
    use futures::TryStreamExt;
    use lance_core::utils::tempfile::TempStrDir;
    use lance_io::utils::testing::{ProxyBackend, ProxyBackendPolicy};
    use lance_table::format::is_detached_version;

    use super::*;
    use crate::Error;
    use crate::dataset::{CommitBuilder, DeleteBuilder, WriteParams};

    /// A dataset at version `versions`, each version an overwrite.
    async fn dataset_with_versions(uri: &str, versions: u32) -> Dataset {
        let schema = Arc::new(Schema::new(vec![Field::new("i", DataType::UInt32, false)]));
        let mut dataset = None;
        for v in 0..versions {
            let batch = RecordBatch::try_new(
                schema.clone(),
                vec![Arc::new(UInt32Array::from_iter_values(0..(v + 1)))],
            )
            .unwrap();
            let reader = RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema.clone());
            let mode = if v == 0 {
                crate::dataset::WriteMode::Create
            } else {
                crate::dataset::WriteMode::Overwrite
            };
            dataset = Some(
                Dataset::write(
                    reader,
                    uri,
                    Some(WriteParams {
                        mode,
                        ..Default::default()
                    }),
                )
                .await
                .unwrap(),
            );
        }
        dataset.unwrap()
    }

    async fn version_count(dataset: &Dataset) -> usize {
        dataset
            .table_state
            .commit_handler
            .list_manifest_locations(
                &dataset.table_state.base,
                &dataset.table_state.storage,
                false,
            )
            .try_collect::<Vec<_>>()
            .await
            .unwrap()
            .len()
    }

    #[tokio::test]
    async fn expire_rejects_a_detached_checkout() {
        let uri = TempStrDir::default();
        let dataset = Arc::new(dataset_with_versions(&uri, 3).await);
        let before = version_count(&dataset).await;
        let staged = DeleteBuilder::new(dataset.clone(), "true")
            .execute_uncommitted()
            .await
            .unwrap();
        let detached = CommitBuilder::new(dataset.clone())
            .with_detached(true)
            .execute(staged.transaction)
            .await
            .unwrap();
        assert!(is_detached_version(detached.version_id()));

        let policy = ExpireVersionsPolicyBuilder::default()
            .before_version(u64::MAX)
            .build();
        for error in [
            expire_versions(&detached, policy.clone())
                .await
                .unwrap_err(),
            explain_expire_versions(&detached, &policy)
                .await
                .unwrap_err(),
        ] {
            assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
            assert!(
                error.to_string().contains("detached version"),
                "unexpected error: {error}"
            );
        }

        assert_eq!(
            version_count(&dataset).await,
            before,
            "detached planning must not remove attached history"
        );
        assert!(Dataset::open(&uri).await.is_ok());
    }

    #[tokio::test]
    async fn expire_fails_closed_when_the_version_hint_cannot_be_read() {
        let uri = TempStrDir::default();
        let mut dataset = dataset_with_versions(&uri, 4).await;
        let before = version_count(&dataset).await;
        lance_table::io::commit::write_version_hint(
            &dataset.table_state.storage,
            &dataset.table_state.base,
            3,
        )
        .await;

        let policy = Arc::new(Mutex::new(ProxyBackendPolicy::new()));
        policy.lock().unwrap().set_before_policy(
            "fail_hint_read",
            Arc::new(|method, path| {
                if method == "get_opts" && path.filename() == Some("latest_version_hint.json") {
                    Err(Error::internal("hint unavailable".to_string()))
                } else {
                    Ok(())
                }
            }),
        );
        Arc::make_mut(&mut dataset.table_state.storage).apply_wrapper(
            &lance_io::utils::testing::TestBackendWrapper::new(|inner| {
                Arc::new(ProxyBackend::new(inner, policy.clone()))
            }),
        );

        let error = expire_versions(
            &dataset,
            ExpireVersionsPolicyBuilder::default()
                .before_version(u64::MAX)
                .build(),
        )
        .await
        .unwrap_err();
        assert!(
            error.to_string().contains("hint unavailable"),
            "unexpected error: {error}"
        );
        assert_eq!(
            version_count(&dataset).await,
            before,
            "a failed hint read must not license deletion"
        );
    }

    #[tokio::test]
    async fn expire_removes_old_versions_and_keeps_the_latest() {
        let uri = TempStrDir::default();
        let dataset = dataset_with_versions(&uri, 5).await;
        let latest = dataset.manifest.version;
        assert_eq!(version_count(&dataset).await, 5);

        let stats = expire_versions(
            &dataset,
            ExpireVersionsPolicyBuilder::default()
                .before_version(latest)
                .build(),
        )
        .await
        .unwrap();

        assert_eq!(stats.versions_removed, 4);
        assert_eq!(stats.failed_deletes, 0);
        assert_gt!(stats.bytes_removed, 0);

        // Only the latest survives, and the dataset still opens and reads.
        assert_eq!(version_count(&dataset).await, 1);
        let reopened = Dataset::open(&uri).await.unwrap();
        assert_eq!(reopened.manifest.version, latest);
        assert_eq!(reopened.count_rows(None).await.unwrap(), 5);
    }

    #[tokio::test]
    async fn expire_never_removes_the_latest_version() {
        // A policy that would expire everything must still leave the dataset openable.
        let uri = TempStrDir::default();
        let dataset = dataset_with_versions(&uri, 3).await;

        let stats = expire_versions(
            &dataset,
            ExpireVersionsPolicyBuilder::default()
                .before_version(u64::MAX)
                .build(),
        )
        .await
        .unwrap();

        assert_eq!(stats.versions_removed, 2, "the latest must not be removed");
        assert_eq!(version_count(&dataset).await, 1);
        assert!(Dataset::open(&uri).await.is_ok());
    }

    #[tokio::test]
    async fn expire_never_removes_a_tagged_version() {
        let uri = TempStrDir::default();
        let dataset = dataset_with_versions(&uri, 5).await;
        dataset.tags().create("keepme", 2).await.unwrap();

        let stats = expire_versions(
            &dataset,
            ExpireVersionsPolicyBuilder::default()
                .before_version(dataset.manifest.version)
                // Without this the tagged version turns the run into an error instead.
                .error_if_tagged_old_versions(false)
                .build(),
        )
        .await
        .unwrap();

        // Versions 1, 3, 4 go; 2 is tagged and 5 is latest.
        assert_eq!(stats.versions_removed, 3);
        let surviving = dataset
            .table_state
            .commit_handler
            .list_manifest_locations(
                &dataset.table_state.base,
                &dataset.table_state.storage,
                false,
            )
            .map_ok(|l| l.version)
            .try_collect::<HashSet<_>>()
            .await
            .unwrap();
        assert!(surviving.contains(&2), "the tagged version must survive");
        let reopened = Dataset::open(&uri).await.unwrap();
        assert!(
            reopened.checkout_version(2).await.is_ok(),
            "a tagged version must still be checkout-able"
        );
    }

    #[tokio::test]
    async fn expire_errors_on_a_tagged_old_version_by_default() {
        let uri = TempStrDir::default();
        let dataset = dataset_with_versions(&uri, 4).await;
        dataset.tags().create("keepme", 2).await.unwrap();

        let result = expire_versions(
            &dataset,
            ExpireVersionsPolicyBuilder::default()
                .before_version(dataset.manifest.version)
                .build(),
        )
        .await;

        assert!(result.is_err(), "a tagged old version must not be ignored");
        assert_eq!(version_count(&dataset).await, 4, "nothing was deleted");
    }

    #[tokio::test]
    async fn expire_does_not_delete_data_files() {
        // The whole point: history goes, data stays for cleanup to reclaim.
        let uri = TempStrDir::default();
        let mut dataset = dataset_with_versions(&uri, 4).await;
        let data_before = count_data_files(&dataset).await;
        let anchor = dataset.manifest_location().path.clone();

        let policy = Arc::new(Mutex::new(ProxyBackendPolicy::new()));
        policy.lock().unwrap().set_before_policy(
            "reject_history_reads",
            Arc::new(move |method, path| {
                if method == "get_opts"
                    && path != &anchor
                    && path
                        .filename()
                        .is_some_and(|filename| filename.ends_with(".manifest"))
                {
                    Err(Error::internal(format!(
                        "expiry unexpectedly read manifest {path}"
                    )))
                } else {
                    Ok(())
                }
            }),
        );
        Arc::make_mut(&mut dataset.table_state.storage).apply_wrapper(
            &lance_io::utils::testing::TestBackendWrapper::new(|inner| {
                Arc::new(ProxyBackend::new(inner, policy.clone()))
            }),
        );

        let stats = expire_versions(
            &dataset,
            ExpireVersionsPolicyBuilder::default()
                .before_version(dataset.manifest.version)
                .build(),
        )
        .await
        .unwrap();
        assert_eq!(stats.versions_removed, 3);

        assert_eq!(
            count_data_files(&dataset).await,
            data_before,
            "expire_versions must not touch data files"
        );
    }

    async fn count_data_files(dataset: &Dataset) -> usize {
        dataset
            .table_state
            .storage
            .list(Some(&dataset.table_state.base.clone().join("data")))
            .try_collect::<Vec<_>>()
            .await
            .unwrap()
            .len()
    }

    #[tokio::test]
    async fn expire_with_no_condition_removes_nothing() {
        // A default policy must be inert, not a request to delete all history.
        let uri = TempStrDir::default();
        let dataset = dataset_with_versions(&uri, 3).await;

        let stats = expire_versions(&dataset, ExpireVersionsPolicy::default())
            .await
            .unwrap();

        assert_eq!(stats.versions_removed, 0);
        assert_eq!(version_count(&dataset).await, 3);
    }

    #[tokio::test]
    async fn expire_will_not_delete_at_or_above_the_version_hint() {
        // Resolving the latest version starts at the hint and probes upward, stopping at
        // the first version that is missing. A hole above the hint therefore hides every
        // version above it and the dataset reads as rolled back, so nothing from the hint
        // up may be expired even when the policy asks for it.
        let uri = TempStrDir::default();
        let dataset = dataset_with_versions(&uri, 5).await;
        let latest = dataset.manifest.version;

        // Pin the hint below the latest so the guard has something to protect that the
        // ordinary "never remove the latest" rule would not already cover.
        lance_table::io::commit::write_version_hint(
            &dataset.table_state.storage,
            &dataset.table_state.base,
            3,
        )
        .await;

        let plan = explain_expire_versions(
            &dataset,
            &ExpireVersionsPolicyBuilder::default()
                .before_version(latest)
                .build(),
        )
        .await
        .unwrap();

        // Only 1 and 2 are expirable: 3 is the hint, 4 is above it, 5 is latest.
        assert_eq!(
            plan.versions,
            vec![1, 2],
            "nothing at or above the hint may be expired"
        );
    }

    #[tokio::test]
    async fn expire_on_main_keeps_versions_a_branch_is_rooted_at() {
        // A branch is anchored to a version of its parent. Expiring that version would
        // orphan the branch's history, so it must survive even though the policy covers it.
        let uri = TempStrDir::default();
        let mut dataset = dataset_with_versions(&uri, 5).await;
        let latest = dataset.manifest.version;
        dataset.create_branch("feature", 2u64, None).await.unwrap();

        let plan = explain_expire_versions(
            &dataset,
            &ExpireVersionsPolicyBuilder::default()
                .before_version(latest)
                .build(),
        )
        .await
        .unwrap();

        assert!(
            !plan.versions.contains(&2),
            "the version the branch is rooted at must not be expired, got {:?}",
            plan.versions
        );
    }

    #[tokio::test]
    async fn expire_on_a_branch_leaves_the_parent_alone() {
        // `base` follows the checkout, so expiring on a branch must act on the branch's
        // own manifests and leave the parent's history untouched.
        let uri = TempStrDir::default();
        let mut dataset = dataset_with_versions(&uri, 4).await;
        let main_before = version_count(&dataset).await;

        let branch = dataset.create_branch("feature", 4u64, None).await.unwrap();
        assert_ne!(
            branch.table_state.base, dataset.table_state.base,
            "a branch has its own path"
        );

        let stats = expire_versions(
            &branch,
            ExpireVersionsPolicyBuilder::default()
                .before_version(branch.manifest.version)
                .build(),
        )
        .await
        .unwrap();
        assert_eq!(stats.failed_deletes, 0);

        // The parent still has every version it started with, and still opens.
        assert_eq!(
            version_count(&dataset).await,
            main_before,
            "expiring on a branch must not touch the parent"
        );
        assert!(Dataset::open(&uri).await.is_ok());
    }

    /// Append one small batch to `dataset`, producing one new version.
    async fn append_one(dataset: &mut Dataset) {
        let schema = Arc::new(Schema::new(vec![Field::new("i", DataType::UInt32, false)]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(UInt32Array::from_iter_values(0..3))],
        )
        .unwrap();
        let reader = RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema);
        dataset
            .append(
                reader,
                Some(WriteParams {
                    mode: crate::dataset::WriteMode::Append,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn expire_on_a_branch_keeps_versions_its_own_child_is_rooted_at() {
        // main -> b1 -> b2. Expiring on b1 has to respect b2, which is anchored to a
        // version of b1 rather than of main, so the protection has to resolve against the
        // branch being expired and not just against the root.
        let uri = TempStrDir::default();
        let mut main = dataset_with_versions(&uri, 3).await;

        let mut b1 = main.create_branch("b1", 2u64, None).await.unwrap();
        append_one(&mut b1).await;
        append_one(&mut b1).await;
        let b1_anchor = b1.manifest.version;
        append_one(&mut b1).await;

        // b2 hangs off b1 at the version b1 had after two appends.
        let _b2 = b1.create_branch("b2", b1_anchor, None).await.unwrap();

        let plan = explain_expire_versions(
            &b1,
            &ExpireVersionsPolicyBuilder::default()
                .before_version(b1.manifest.version)
                .build(),
        )
        .await
        .unwrap();

        assert!(
            !plan.versions.contains(&b1_anchor),
            "b1@{} anchors b2 and must not be expired, got {:?}",
            b1_anchor,
            plan.versions
        );
    }

    #[tokio::test]
    async fn expire_on_a_grandchild_branch_leaves_its_ancestors_alone() {
        // Expiring at the bottom of a chain must not disturb anything above it.
        let uri = TempStrDir::default();
        let mut main = dataset_with_versions(&uri, 3).await;
        let main_before = version_count(&main).await;

        let mut b1 = main.create_branch("b1", 2u64, None).await.unwrap();
        append_one(&mut b1).await;
        append_one(&mut b1).await;
        let b1_before = version_count(&b1).await;

        let mut b2 = b1
            .create_branch("b2", b1.manifest.version, None)
            .await
            .unwrap();
        append_one(&mut b2).await;
        append_one(&mut b2).await;

        let stats = expire_versions(
            &b2,
            ExpireVersionsPolicyBuilder::default()
                .before_version(b2.manifest.version)
                .build(),
        )
        .await
        .unwrap();
        assert_eq!(stats.failed_deletes, 0);

        assert_eq!(
            version_count(&b1).await,
            b1_before,
            "expiring on b2 must not touch b1"
        );
        assert_eq!(
            version_count(&main).await,
            main_before,
            "expiring on b2 must not touch main"
        );
        assert!(Dataset::open(&uri).await.is_ok());
    }

    #[tokio::test]
    async fn expire_rejects_a_keep_one_per_below_the_minimum() {
        // Thinning competes with the version hint, whose protective floor is read once and
        // can be lowered afterwards by a slow committer. Keeping survivors at least an
        // hour apart keeps deletions away from that window, so finer widths are refused
        // rather than quietly accepted.
        let uri = TempStrDir::default();
        let dataset = dataset_with_versions(&uri, 4).await;
        let before = version_count(&dataset).await;

        for width in [
            Duration::from_nanos(1),
            Duration::from_secs(0),
            MIN_KEEP_ONE_PER - Duration::from_secs(1),
        ] {
            let result = expire_versions(
                &dataset,
                ExpireVersionsPolicyBuilder::default()
                    .before_version(dataset.manifest.version)
                    .keep_one_per(width)
                    .build(),
            )
            .await;
            assert!(
                result.is_err(),
                "{:?} is below the minimum and must be refused",
                width
            );
        }
        assert_eq!(version_count(&dataset).await, before, "nothing was deleted");

        // Exactly the minimum is accepted.
        let plan = explain_expire_versions(
            &dataset,
            &ExpireVersionsPolicyBuilder::default()
                .before_version(dataset.manifest.version)
                .keep_one_per(MIN_KEEP_ONE_PER)
                .build(),
        )
        .await;
        assert!(plan.is_ok(), "the minimum itself must be accepted");
    }

    #[tokio::test]
    async fn explain_expire_versions_deletes_nothing() {
        let uri = TempStrDir::default();
        let dataset = dataset_with_versions(&uri, 4).await;

        let plan = explain_expire_versions(
            &dataset,
            &ExpireVersionsPolicyBuilder::default()
                .before_version(dataset.manifest.version)
                .build(),
        )
        .await
        .unwrap();

        assert_eq!(plan.versions, vec![1, 2, 3]);
        assert_eq!(plan.stats.versions_removed, 3);
        assert_eq!(version_count(&dataset).await, 4, "explain must not delete");
    }
}
