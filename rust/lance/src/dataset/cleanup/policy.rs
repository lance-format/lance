// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Cleanup policy construction and automatic configuration.

use super::deletion::validate_delete_rate_limit;
use super::{CleanupOperation, CleanupPolicy, CleanupPolicyBuilder, Clock};
use chrono::{DateTime, TimeDelta, Utc};
use humantime::parse_duration;
use lance_core::{Error, Result};
use lance_table::cleanup::retention::{MIN_THINNING_AGE, parse_cleanup_policy};
use lance_table::feature_flags::validate_auto_cleanup_config;
use lance_table::format::{Manifest, is_detached_version};
use lance_table::io::commit::ManifestLocation;
use lance_table_runtime::{AsTableView, TableView, cleanup::MemWalBlobProtection};
use std::sync::Arc;

impl CleanupPolicyBuilder {
    /// If auto clean referenced branches.
    pub fn clean_referenced_branches(mut self, clean_referenced_branches: bool) -> Self {
        self.policy.clean_referenced_branches = clean_referenced_branches;
        self
    }

    /// Cleanup all versions before the specified timestamp.
    pub fn before_timestamp(mut self, timestamp: DateTime<Utc>) -> Self {
        self.policy.before_timestamp = Some(timestamp);
        self
    }

    /// Cleanup only the specified dataset versions.
    ///
    /// This is an exact-version filter. If other policy filters are also
    /// configured, a manifest is removed only when it satisfies all of them.
    ///
    /// # Errors
    ///
    /// Returns an error if `versions` is empty.
    pub fn versions(mut self, versions: Vec<u64>) -> Result<Self> {
        if versions.is_empty() {
            return Err(Error::invalid_input(
                "versions must not be empty when specified",
            ));
        }
        self.policy.versions = Some(versions.into_iter().collect());
        Ok(self)
    }

    /// Cleanup all versions except the last `n` versions of the dataset.
    ///
    /// # Errors
    ///
    /// Returns an error if `n` is zero or the dataset has no attached versions.
    pub async fn retain_n_versions(self, dataset: &impl AsTableView, n: usize) -> Result<Self> {
        self.retain_at(dataset.as_table_view(), n, None).await
    }

    async fn retain_at(
        mut self,
        dataset: TableView<'_>,
        n: usize,
        captured: Option<&[ManifestLocation]>,
    ) -> Result<Self> {
        if n == 0 {
            return Err(Error::invalid_input(format!(
                "retain_versions must be greater than 0, got {n}"
            )));
        }
        let versions = if let Some(locations) = captured {
            // Several protected paths can describe the same attached version.
            let mut versions: Vec<_> = locations
                .iter()
                .map(|loc| loc.version)
                .filter(|&version| !is_detached_version(version))
                .collect();
            versions.sort_unstable();
            versions.dedup();
            versions
        } else {
            dataset
                .state()
                .version_refs()
                .await?
                .into_iter()
                .map(|v| v.version)
                .collect()
        };
        let Some(&first_retained) = versions.get(versions.len().saturating_sub(n)) else {
            dataset.branch_identifier().await?;
            return Err(Error::not_found(&dataset.state().uri));
        };
        self.policy.before_version = Some(first_retained);
        Ok(self)
    }

    /// Delete without verification.
    ///
    /// By default, files will only be deleted if they are not referenced and are not in
    /// progress(at least 7 days old). Setting delete_unverified to true will not verify whether the
    /// file is in progress.
    /// This config is dangerous, only set to true when you are sure there are no other in-progress
    /// dataset operations.
    pub fn delete_unverified(mut self, delete: bool) -> Self {
        self.policy.delete_unverified = delete;
        self
    }

    /// If this argument True, an exception will be raised if any tagged versions match the
    /// parameters.
    pub fn error_if_tagged_old_versions(mut self, error: bool) -> Self {
        self.policy.error_if_tagged_old_versions = error;
        self
    }

    /// Limit the number of delete paths per second during cleanup.
    ///
    /// By default (None), deletions run at full speed. Set this to a positive value to
    /// throttle deletions and avoid hitting object store request rate limits (e.g. S3 HTTP 503).
    /// The path budget is shared with all cascaded branches, overriding their rate settings.
    ///
    /// # Errors
    ///
    /// Returns an error if `rate` is zero.
    pub fn delete_rate_limit(mut self, rate: u64) -> Result<Self> {
        validate_delete_rate_limit(rate)?;
        self.policy.delete_rate_limit = Some(rate);
        Ok(self)
    }

    pub fn build(self) -> CleanupPolicy {
        self.policy
    }
}

impl<'a> CleanupOperation<'a> {
    /// Build the automatic cleanup that `manifest`'s `lance.auto_cleanup` config
    /// asks for at its version, or `None` if none is due. A `cascade` runs on a
    /// branch as part of cleaning its parent, and ignores the delete rate limit.
    #[doc(hidden)]
    pub async fn from_auto_cleanup_config(
        dataset: TableView<'a>,
        manifest: &Manifest,
        cascade: bool,
        blob_protection: Option<Arc<dyn MemWalBlobProtection>>,
        clock: Clock,
    ) -> Result<Option<Self>> {
        let operation =
            build_cleanup_operation_at(dataset, manifest, cascade, clock(), None, blob_protection)
                .await?;
        Ok(operation.map(|operation| operation.with_clock(clock)))
    }
}

pub(super) async fn build_cleanup_operation_at<'a>(
    dataset: TableView<'a>,
    manifest: &Manifest,
    cascade: bool,
    now: DateTime<Utc>,
    captured: Option<&[ManifestLocation]>,
    blob_protection: Option<Arc<dyn MemWalBlobProtection>>,
) -> Result<Option<CleanupOperation<'a>>> {
    validate_auto_cleanup_config(manifest)?;
    let interval_key = if manifest
        .config
        .contains_key("lance.auto_cleanup.policy_interval")
    {
        "lance.auto_cleanup.policy_interval"
    } else {
        "lance.auto_cleanup.interval"
    };
    if let Some(interval) = manifest.config.get(interval_key) {
        let interval: u64 = match interval.parse() {
            Ok(i) => i,
            Err(e) => {
                return Err(Error::Cleanup {
                    message: format!(
                        "Error encountered while parsing {interval_key} as u64: {}",
                        e
                    ),
                });
            }
        };

        if interval != 0 && !manifest.version.is_multiple_of(interval) {
            return Ok(None);
        }
    } else {
        return Ok(None);
    }

    let mut builder = CleanupPolicyBuilder::default().error_if_tagged_old_versions(false);
    if let Some(older_than) = manifest.config.get("lance.auto_cleanup.older_than") {
        let std_older_than = match parse_duration(older_than) {
            Ok(t) => t,
            Err(e) => {
                return Err(Error::Cleanup {
                    message: format!(
                        "Error encountered while parsing lance.auto_cleanup.older_than as std::time::Duration: {}",
                        e
                    ),
                });
            }
        };
        let timestamp = TimeDelta::from_std(std_older_than)
            .ok()
            .and_then(|age| now.checked_sub_signed(age))
            .ok_or_else(|| Error::Cleanup {
                message: format!(
                    "lance.auto_cleanup.older_than={older_than:?} reaches past the earliest \
                     representable timestamp"
                ),
            })?;
        builder = builder.before_timestamp(timestamp);
    }
    if let Some(retain_versions) = manifest.config.get("lance.auto_cleanup.retain_versions") {
        let retain_versions: usize = match retain_versions.parse() {
            Ok(n) => n,
            Err(e) => {
                return Err(Error::Cleanup {
                    message: format!(
                        "Error encountered while parsing lance.auto_cleanup.retain_versions as u64: {}",
                        e
                    ),
                });
            }
        };
        builder = builder
            .retain_at(dataset, retain_versions, captured)
            .await?;
    }
    if let Some(referenced_branch) = manifest.config.get("lance.auto_cleanup.referenced_branch") {
        let clean_referenced: bool = match referenced_branch.parse() {
            Ok(b) => b,
            Err(e) => {
                return Err(Error::Cleanup {
                    message: format!(
                        "Error encountered while parsing lance.auto_cleanup.referenced_branch as bool: {}",
                        e
                    ),
                });
            }
        };
        // Map config to policy flag controlling whether referenced branches are cleaned
        builder = builder.clean_referenced_branches(clean_referenced);
    }

    if !cascade
        && let Some(delete_rate_limit) = manifest.config.get("lance.auto_cleanup.delete_rate_limit")
    {
        let rate: u64 = delete_rate_limit.parse().map_err(|error| Error::Cleanup {
            message: format!(
                "Error encountered while parsing lance.auto_cleanup.delete_rate_limit as u64: {error}"
            ),
        })?;
        builder = builder.delete_rate_limit(rate)?;
    }

    let mut operation = CleanupOperation::new(dataset, builder.build(), blob_protection);
    if let Some(value) = manifest.config.get("lance.auto_cleanup.policy") {
        operation = operation.with_retention_policy(parse_cleanup_policy(value)?)?;
    }
    if let Some(value) = manifest
        .config
        .get("lance.auto_cleanup.keep_one.per_interval")
    {
        let period = parse_duration(value).map_err(|error| Error::Cleanup {
            message: format!(
                "Error parsing lance.auto_cleanup.keep_one.per_interval={value:?}: {error}"
            ),
        })?;
        let age = manifest
            .config
            .get("lance.auto_cleanup.keep_one.older_than")
            .map(|value| {
                parse_duration(value).map_err(|error| Error::Cleanup {
                    message: format!(
                        "Error parsing lance.auto_cleanup.keep_one.older_than={value:?}: {error}"
                    ),
                })
            })
            .transpose()?
            .unwrap_or(MIN_THINNING_AGE);
        operation = operation.with_keep_one(period, age)?;
    } else if manifest
        .config
        .contains_key("lance.auto_cleanup.keep_one.older_than")
    {
        return Err(Error::invalid_input(
            "lance.auto_cleanup.keep_one.older_than requires lance.auto_cleanup.keep_one.per_interval",
        ));
    }
    if !cascade && let Some(value) = manifest.config.get("lance.auto_cleanup.delete_concurrency") {
        let concurrency = value.parse::<usize>().map_err(|error| Error::Cleanup {
            message: format!(
                "Error encountered while parsing lance.auto_cleanup.delete_concurrency={value:?} as usize: {error}"
            ),
        })?;
        operation = operation.with_delete_concurrency(concurrency)?;
    }

    Ok(Some(operation))
}
