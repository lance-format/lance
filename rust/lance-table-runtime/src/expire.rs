// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Remove version history without touching data.

use std::collections::{HashMap, HashSet};
use std::sync::Mutex;
use std::time::Duration;

use chrono::{DateTime, Utc};
use futures::{StreamExt, TryStreamExt, stream};
use lance_core::{Error, Result};
use lance_table::format::is_detached_version;
use lance_table::io::commit::ManifestLocation;
use log::{debug, warn};
use tokio::time::{MissedTickBehavior, interval};
use tokio_stream::wrappers::IntervalStream;

use crate::TableView;
use crate::version_retention::{
    ProtectedVersions, RetentionTags, calculate_duration, ensure_storage_cleanup_supported,
    thin_to_one_per, verify_cleanup_snapshot,
};

/// Smallest bucket width [`ExpireVersionsPolicy::keep_one_per`] accepts.
///
/// Thinning competes with the version hint: the floor that protects the top of the history
/// is read once, and a slow committer can publish a lower hint afterwards. Keeping
/// survivors at least an hour apart keeps deletions away from the seconds-wide window in
/// which that can happen. See [`ExpireVersionsPolicy::keep_one_per`].
pub const MIN_KEEP_ONE_PER: Duration = Duration::from_secs(3600);

/// Which versions to expire, and how many to keep behind.
#[derive(Clone, Debug)]
pub struct ExpireVersionsPolicy {
    /// Expire versions written before this time.
    ///
    /// Age comes from the manifest object's write time
    /// ([`ManifestLocation::last_modified`]), not from `Manifest::timestamp`. The two
    /// agree closely in normal operation, but rewriting an object by copy or migration
    /// moves the write time and leaves the commit time alone. Use
    /// [`before_version`](Self::before_version) when an exact boundary matters.
    ///
    /// A manifest whose write time the store did not report is never expired by this
    /// rule; age it out with `before_version` instead.
    pub before_timestamp: Option<DateTime<Utc>>,
    /// Expire versions numbered below this. Exact, and needs no timestamps.
    pub before_version: Option<u64>,
    /// Among the versions this policy would expire, keep the newest one in each bucket of
    /// this width. `None` expires all of them.
    ///
    /// Hourly is `Duration::from_secs(3600)`, daily `86_400`. Applies only beyond the
    /// cutoff, so a `before_timestamp` of 7 days with an hourly bucket reads as "full
    /// history for a week, hourly before that".
    ///
    /// Versions with no reported write time cannot be bucketed and are kept.
    ///
    /// # Thinning carries a rollback risk on an actively committing table
    ///
    /// Resolving the latest version starts at the version hint and probes upward, stopping
    /// at the first version that is missing. [`ProtectedVersions`] therefore refuses to
    /// expire anything at or above the hint — but that floor is read once, and hint writes
    /// are unconditional best effort, so a commit that started earlier can publish a
    /// *lower* hint after the read. A gap above that lowered hint hides every version above
    /// it, and the table reads as an older state while the newer manifests are still there.
    ///
    /// [`MIN_KEEP_ONE_PER`] bounds the exposure rather than removing it: requiring at least
    /// an hour keeps survivors an hour apart, so a deletion is never adjacent to the
    /// second-scale window in which a stale hint can land. It does not make the floor
    /// monotonic, and only a conditional hint write would.
    ///
    /// Treat thinning as a repair for a table that has accumulated far more versions than
    /// it can carry, not as a default to leave switched on.
    pub keep_one_per: Option<Duration>,
    /// Return an error instead of silently keeping a tagged version that the policy
    /// would otherwise expire.
    pub error_if_tagged_old_versions: bool,
    /// Maximum delete requests per second. One permit is one manifest.
    pub delete_rate_limit: Option<u64>,
}

impl Default for ExpireVersionsPolicy {
    fn default() -> Self {
        Self {
            before_timestamp: None,
            before_version: None,
            keep_one_per: None,
            // Matches `CleanupPolicy`: refusing is the safe default when a tag would be
            // silently ignored.
            error_if_tagged_old_versions: true,
            delete_rate_limit: None,
        }
    }
}

/// Builder for [`ExpireVersionsPolicy`].
#[derive(Clone, Debug, Default)]
pub struct ExpireVersionsPolicyBuilder {
    policy: ExpireVersionsPolicy,
}

impl ExpireVersionsPolicyBuilder {
    pub fn before_timestamp(mut self, timestamp: DateTime<Utc>) -> Self {
        self.policy.before_timestamp = Some(timestamp);
        self
    }

    pub fn before_version(mut self, version: u64) -> Self {
        self.policy.before_version = Some(version);
        self
    }

    pub fn keep_one_per(mut self, width: Duration) -> Self {
        self.policy.keep_one_per = Some(width);
        self
    }

    pub fn error_if_tagged_old_versions(mut self, error: bool) -> Self {
        self.policy.error_if_tagged_old_versions = error;
        self
    }

    pub fn delete_rate_limit(mut self, rate: u64) -> Self {
        self.policy.delete_rate_limit = Some(rate);
        self
    }

    pub fn build(self) -> ExpireVersionsPolicy {
        self.policy
    }
}

impl ExpireVersionsPolicy {
    /// True when `location` is old enough for this policy to expire it.
    ///
    /// All conditions must hold, matching `CleanupPolicy::should_clean`. A policy with no
    /// condition at all expires nothing, rather than everything.
    fn is_expirable(&self, location: &ManifestLocation) -> bool {
        if self.before_timestamp.is_none() && self.before_version.is_none() {
            return false;
        }
        if let Some(before_version) = self.before_version
            && location.version >= before_version
        {
            return false;
        }
        if let Some(before_timestamp) = self.before_timestamp {
            // No reported write time means no evidence it is old.
            match location.last_modified {
                Some(last_modified) if last_modified < before_timestamp => {}
                _ => return false,
            }
        }
        true
    }
}

/// What an expiry run did, or would do.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ExpireVersionsStats {
    /// Manifests deleted.
    pub versions_removed: u64,
    /// Manifests left in place, for any reason.
    pub versions_retained: u64,
    /// Bytes of manifest removed, as reported by the listing.
    pub bytes_removed: u64,
    /// Manifests this run tried and failed to delete.
    ///
    /// Expiry is best effort: a failure is counted here and the run continues, so a
    /// non-zero value means the run completed without removing everything it selected.
    /// Those versions are still expirable and a later run will retry them.
    pub failed_deletes: u64,
}

/// What an expiry run would remove, without removing it.
#[derive(Clone, Debug)]
pub struct ExpireVersionsPlan {
    /// The versions that would be deleted, ascending.
    pub versions: Vec<u64>,
    /// Stats as they would be after the run.
    pub stats: ExpireVersionsStats,
    /// Tagged versions the policy would have expired but will keep.
    pub tagged_but_kept: Vec<u64>,
}

/// Select the versions to expire, without deleting anything.
pub async fn plan_expire_versions(
    table: TableView<'_>,
    policy: &ExpireVersionsPolicy,
) -> Result<(ExpireVersionsPlan, Vec<ManifestLocation>)> {
    // A detached handle's high-bit version would dominate the attached latest
    // version and let an otherwise ordinary policy remove the attached history.
    // This is the same boundary cleanup enforces.
    let read_version = table.version_id();
    if is_detached_version(read_version) {
        return Err(Error::invalid_input(format!(
            "cannot expire versions from detached version {read_version}; \
             check out an attached version of the dataset first"
        )));
    }

    let tags = RetentionTags::resolve(table).await?;
    let protected = ProtectedVersions::from_tags(table, &tags).await?;

    let listed = table.state().commit_handler.list_manifest_locations(
        &table.state().base,
        &table.state().storage,
        false,
    );
    let locations: Vec<ManifestLocation> = tags
        .include_manifests(table.manifest().branch.as_deref(), listed)
        .try_filter(|location| std::future::ready(!is_detached_version(location.version)))
        .try_collect()
        .await?;

    // Reject before planning, never mid-run: a width the policy cannot honour should be an
    // error the caller sees, not a silently adjusted or skipped thinning pass.
    if let Some(width) = policy.keep_one_per
        && width < MIN_KEEP_ONE_PER
    {
        return Err(Error::invalid_input(format!(
            "keep_one_per must be at least {:?}, got {:?}; thinning more finely than this \
             puts deletions next to the window where a concurrent commit can lower the \
             version hint. Omit keep_one_per to expire every version past the cutoff.",
            MIN_KEEP_ONE_PER, width
        )));
    }

    if locations.is_empty() {
        return Err(Error::internal(
            "no manifests found; refusing to expire versions".to_string(),
        ));
    }

    verify_cleanup_snapshot(table, &locations).await?;

    // The dataset's own version can lag a concurrent writer, so protect whatever the
    // listing says is newest too. Deleting the newest manifest destroys the dataset.
    let newest_listed = locations.iter().map(|l| l.version).max().unwrap_or(0);
    let protected = ProtectedVersions {
        latest: protected.latest.max(newest_listed),
        ..protected
    };

    let mut expirable = Vec::new();
    let mut retained = Vec::new();
    for location in locations {
        if policy.is_expirable(&location)
            && !protected.contains(location.version)
            && !tags
                .protects_file(&table.state().storage, &location.path, location.size)
                .await?
        {
            expirable.push(location);
        } else {
            retained.push(location);
        }
    }

    let tagged_but_kept: Vec<u64> = {
        let mut v: Vec<u64> = protected
            .tagged_but_expired(
                retained
                    .iter()
                    .filter_map(|l| policy.is_expirable(l).then_some(l.version)),
            )
            .into_iter()
            .collect();
        v.sort_unstable();
        v
    };

    if policy.error_if_tagged_old_versions && !tagged_but_kept.is_empty() {
        return Err(Error::invalid_input(format!(
            "tagged versions {:?} are older than the expiry cutoff; \
             pass error_if_tagged_old_versions=false to keep them and continue",
            tagged_but_kept
        )));
    }

    // Thinning runs only over what would otherwise be deleted, so a version inside the
    // retention window is never dropped to satisfy a bucket.
    let (to_delete, thinned_back): (Vec<ManifestLocation>, Vec<ManifestLocation>) =
        match policy.keep_one_per {
            Some(width) => {
                let datable: Vec<(u64, DateTime<Utc>)> = expirable
                    .iter()
                    .filter_map(|l| l.last_modified.map(|t| (l.version, t)))
                    .collect();
                // Versions with no write time cannot be bucketed; keeping them is the
                // conservative choice.
                let undatable: HashSet<u64> = expirable
                    .iter()
                    .filter(|l| l.last_modified.is_none())
                    .map(|l| l.version)
                    .collect();
                let keep = thin_to_one_per(&datable, width);
                expirable
                    .into_iter()
                    .partition(|l| !keep.contains(&l.version) && !undatable.contains(&l.version))
            }
            None => (expirable, Vec::new()),
        };

    let mut versions: Vec<u64> = to_delete.iter().map(|l| l.version).collect();
    versions.sort_unstable();

    let mut counted_pins = HashSet::new();
    let retained_count = retained
        .iter()
        .filter(|location| {
            !protected.tagged.contains(&location.version) || counted_pins.insert(location.version)
        })
        .count();
    let stats = ExpireVersionsStats {
        versions_removed: to_delete.len() as u64,
        versions_retained: (retained_count + thinned_back.len()) as u64,
        bytes_removed: to_delete.iter().filter_map(|l| l.size).sum(),
        failed_deletes: 0,
    };

    Ok((
        ExpireVersionsPlan {
            versions,
            stats,
            tagged_but_kept,
        },
        to_delete,
    ))
}

/// Report what [`expire_versions`] would remove, without removing it.
pub async fn explain_expire_versions(
    table: TableView<'_>,
    policy: &ExpireVersionsPolicy,
) -> Result<ExpireVersionsPlan> {
    let (plan, _) = plan_expire_versions(table, policy).await?;
    Ok(plan)
}

/// Delete expired manifests, and only manifests.
///
/// Data, deletion and transaction files are untouched, including those that only an
/// expired version referenced. Run
/// `lance::dataset::cleanup::cleanup_old_versions` afterwards to reclaim
/// them.
///
/// Never removes the newest version, a tagged version on the current branch, or a version
/// a branch is rooted at. The snapshot identity and same-path drop restrictions
/// of `Dataset::cleanup` also apply to expiry.
///
/// If the namespace cannot guarantee that deleting a manifest retires the
/// version, nonempty plans return `NotSupported`. See [`explain_expire_versions`].
pub async fn expire_versions(
    table: TableView<'_>,
    policy: ExpireVersionsPolicy,
) -> Result<ExpireVersionsStats> {
    let (plan, to_delete) = plan_expire_versions(table, &policy).await?;
    if to_delete.is_empty() {
        return Ok(plan.stats);
    }
    ensure_storage_cleanup_supported(table)?;

    let identities: HashMap<u64, String> = to_delete
        .iter()
        .filter_map(|l| l.identity.clone().map(|id| (l.version, id)))
        .collect();

    // Count removals from outcomes rather than from the plan, so a manifest that failed
    // to delete is never reported as removed.
    let planned_retained = plan.stats.versions_retained;
    let stats = Mutex::new(ExpireVersionsStats {
        bytes_removed: 0,
        ..Default::default()
    });
    let undeleted: Mutex<HashSet<u64>> = Mutex::new(HashSet::new());

    let source = stream::iter(to_delete.into_iter().map(Ok::<_, Error>));
    let paced = if let Some(rate) = policy.delete_rate_limit {
        let mut ticker = interval(calculate_duration(rate));
        ticker.set_missed_tick_behavior(MissedTickBehavior::Delay);
        IntervalStream::new(ticker)
            .zip(source)
            .map(|(_, location)| location)
            .boxed()
    } else {
        source.boxed()
    };

    let store = &table.state().storage;
    paced
        .map(|location| async move {
            let location = location?;
            let outcome = match store.delete(&location.path).await {
                Ok(()) => Ok(()),
                // Listed first and deleted after, so a concurrent expiry or cleanup can
                // remove a manifest in between. Already gone is the outcome we wanted.
                Err(lance_io::storage::Error::NotFound { .. }) => Ok(()),
                Err(error) => Err(error),
            };
            Ok::<_, Error>((location, outcome))
        })
        .buffer_unordered(store.io_parallelism())
        .try_for_each(|(location, outcome)| {
            let mut stats = stats.lock().unwrap();
            match outcome {
                Ok(()) => {
                    stats.versions_removed += 1;
                    stats.bytes_removed += location.size.unwrap_or(0);
                }
                Err(error) => {
                    if stats.failed_deletes == 0 {
                        warn!(
                            target: "lance::dataset::expire",
                            "failed to delete manifest for version {}: {}. \
                             Continuing; further failures log at debug.",
                            location.version, error
                        );
                    } else {
                        debug!(
                            target: "lance::dataset::expire",
                            "failed to delete manifest for version {}: {}",
                            location.version, error
                        );
                    }
                    stats.failed_deletes += 1;
                    undeleted.lock().unwrap().insert(location.version);
                }
            }
            futures::future::ready(Ok(()))
        })
        .await?;

    let mut stats = stats.into_inner().unwrap();
    // A manifest that could not be deleted is still there, so it counts as retained.
    stats.versions_retained = planned_retained + stats.failed_deletes;

    // Only after the object is gone. A record that outlives its manifest is retired by
    // the next run; the reverse is a lost version.
    let undeleted = undeleted.into_inner().unwrap();
    for (version, identity) in &identities {
        if undeleted.contains(version) {
            continue;
        }
        table
            .state()
            .commit_handler
            .forget_version(&table.state().base, *version, identity)
            .await?;
    }

    Ok(stats)
}
