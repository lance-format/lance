// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Which versions of a dataset must survive, and which may be discarded.
//!
//! Used by [`expire`](super::expire), which follows the protection rules already
//! implemented by cleanup. Expiry and cleanup differ in what
//! they delete and in where they get a version's age from; the rules for what must
//! survive are kept aligned here.

use std::collections::{HashMap, HashSet};
use std::time::Duration;

use chrono::{DateTime, Utc};
use futures::{StreamExt, TryStreamExt, stream};
use lance_io::storage::Path;
use lance_io::storage::Storage;
use lance_table::format::Manifest;
use lance_table::io::commit::{ManifestLocation, VersionTags, read_version_hint};
use lance_table::io::manifest::read_manifest;
#[cfg(unix)]
use std::os::unix::fs::MetadataExt;

use crate::refs::{BranchContents, MAIN_BRANCH};
use crate::{AsTableView, TableView};
use lance_core::{Error, Result};
use tracing::info;

#[doc(hidden)]
pub fn invalid_cleanup_snapshot(dataset: TableView<'_>) -> Error {
    Error::Cleanup {
        message: format!(
            "Cannot verify cleanup snapshot at version {} of {}. Reopen the dataset before retrying",
            dataset.version_id(),
            dataset.state().uri,
        ),
    }
}

#[doc(hidden)]
/// A branch inherits its parent's UUID. A transferred manifest can also pick
/// up a new branch identifier or record identity at load time. If the held
/// snapshot has no independent identity, pin its original stored object.
pub fn cleanup_generation(dataset: TableView<'_>) -> Option<&ManifestLocation> {
    let held = dataset.manifest;
    let location = dataset.manifest_location();
    if held.transaction_file.is_some()
        || (held.branch.is_none() && held.table_uuid.is_some())
        || (location.identity.is_some() && dataset.state().is_stored_manifest(held))
    {
        return None;
    }
    Some(location)
}

#[doc(hidden)]
/// The physical inventory can include backups and several objects at the same
/// version. Only the handler's numbered checkout may establish ownership.
/// A normal checkout can repair a staged commit, even during a dry run.
pub async fn check_cleanup_snapshot(
    dataset: TableView<'_>,
    location: &ManifestLocation,
    decoded: Option<&Manifest>,
) -> Result<bool> {
    let state = dataset.state();
    let held = dataset.manifest;
    let Some(record) = state
        .commit_handler
        .cleanup_manifest(&state.base, location, &state.storage)
        .await?
    else {
        return Ok(false);
    };
    let identity = dataset.manifest_location().identity.as_ref();
    if identity.is_some() && identity != record.identity.as_ref() {
        return Err(invalid_cleanup_snapshot(dataset));
    }
    let pinned = cleanup_generation(dataset).is_some();
    if pinned {
        // A copy may have a different generation from its staging source.
        if record.path != location.path {
            return Ok(false);
        }
        let mut physical = location.clone();
        if physical.e_tag.is_none() {
            physical.e_tag = state.storage.stat(&location.path).await?.e_tag;
        }
        if dataset.manifest_generation(&physical).is_none() {
            return Err(Error::Cleanup {
                message: format!(
                    "Cannot verify cleanup snapshot at version {} against the stored manifest generation. Reopen the dataset or retry from a commit written with transaction files enabled",
                    held.version
                ),
            });
        }
    }

    let verify = |stored: &Manifest| {
        if held.version != stored.version
            || held.branch != stored.branch
            || held.table_uuid != stored.table_uuid
            || held.transaction_file != stored.transaction_file
            || held.timestamp_nanos != stored.timestamp_nanos
            || (pinned && held.transaction_section != stored.transaction_section)
        {
            return Err(invalid_cleanup_snapshot(dataset));
        }
        Ok(())
    };
    // Reuse the local scan. Expiry and planning bypass path/version caches.
    match decoded {
        Some(manifest) => verify(manifest)?,
        None => verify(&read_manifest(&state.storage, &location.path, location.size).await?)?,
    }
    if record.path != location.path {
        verify(&read_manifest(&state.storage, &record.path, record.size).await?)?;
    }
    Ok(true)
}

#[doc(hidden)]
pub async fn verify_cleanup_snapshot(
    dataset: TableView<'_>,
    listed: &[ManifestLocation],
) -> Result<()> {
    for location in listed
        .iter()
        .filter(|loc| loc.version == dataset.version_id())
    {
        if check_cleanup_snapshot(dataset, location, None).await? {
            return dataset.ensure_branch_exists().await;
        }
    }
    Err(invalid_cleanup_snapshot(dataset))
}

#[doc(hidden)]
/// Storage deletion cannot atomically retire independent catalog records.
pub fn ensure_storage_cleanup_supported(table: TableView<'_>) -> Result<()> {
    if let Some(catalog) = table.state().commit_handler.version_tag_resolver()
        && !catalog.versions_derived_from_storage()
    {
        let (_, table_id, _) = catalog.table_identity();
        return Err(Error::not_supported(format!(
            "Cannot remove files for managed table {table_id:?}: storage deletion cannot safely retire independent version records. Use namespace-managed maintenance."
        )));
    }
    Ok(())
}

#[doc(hidden)]
/// The interval between delete permits for a `delete_rate_limit` of `rate` paths/s.
///
/// One permit admits exactly one path, even when the store coalesces paths into a bulk
/// request, so the interval is the reciprocal of the path rate. Scaling it by a
/// bulk-delete batch size would let the limiter admit `batch_size` times the configured
/// path rate.
pub fn calculate_duration(rate: u64) -> Duration {
    let effective_rate = rate.max(1);
    info!(target: "lance::dataset::cleanup",
        "delete_rate_limit enabled: limit {} delete paths/sec",
        effective_rate
    );
    Duration::from_nanos(1_000_000_000u64.div_ceil(effective_rate).max(1))
}

#[cfg(unix)]
type LocalManifestId = (u64, u64);
#[cfg(not(unix))]
type LocalManifestId = std::path::PathBuf;

async fn local_manifest_id(store: &Storage, path: &Path) -> Result<Option<LocalManifestId>> {
    let Some(physical) = store.canonicalize_local_path(path).await? else {
        return Ok(None);
    };
    #[cfg(unix)]
    {
        let metadata = tokio::fs::metadata(physical).await?;
        Ok(Some((metadata.dev(), metadata.ino())))
    }
    #[cfg(not(unix))]
    Ok(Some(physical))
}

#[doc(hidden)]
/// A table-wide inventory, shared by every branch in one maintenance operation.
#[derive(Debug, Default)]
pub struct RetentionTags {
    by_branch: VersionTags,
    manifests: HashMap<String, HashMap<Path, ManifestLocation>>,
    manifest_keys: HashSet<String>,
    local_manifests: HashSet<LocalManifestId>,
    local_manifest_sizes: HashSet<Option<u64>>,
}

impl RetentionTags {
    pub async fn resolve(table: TableView<'_>) -> Result<Self> {
        let mut tags = Self::default();
        for (name, tag) in table.tags().fetch_tags().await? {
            let branch = tag.branch.unwrap_or_else(|| MAIN_BRANCH.into());
            let versions = tags.by_branch.entry(branch).or_default();
            versions.entry(tag.version).or_default().insert(name);
        }
        let state = table.state();
        if let Some(catalog) = state.commit_handler.version_tag_resolver() {
            let manifests = catalog
                .resolve_version_tags(
                    &table.branch_location().find_main()?.uri,
                    &state.storage,
                    &table.session().store_registry(),
                    state.store_params.as_deref(),
                    &mut tags.by_branch,
                )
                .await?;
            tags.protect_manifests(&state.storage, manifests).await?;
        }
        Ok(tags)
    }

    async fn protect_manifests(
        &mut self,
        store: &Storage,
        manifests: Vec<(String, ManifestLocation)>,
    ) -> Result<()> {
        let is_local = store.is_local() || store.scheme() == "file-object-store";
        let mut local_roots = Vec::new();
        for (branch, location) in manifests {
            if self
                .manifest_keys
                .insert(store.object_key(&location.path).into_owned())
                && is_local
            {
                local_roots.push((location.path.clone(), location.size));
            }
            self.manifests
                .entry(branch)
                .or_default()
                .insert(location.path.clone(), location);
        }
        let mut identities = stream::iter(local_roots)
            .map(|(path, size)| async move {
                let id = local_manifest_id(store, &path).await?.ok_or_else(|| {
                    lance_core::Error::invalid_input(format!(
                        "Cannot resolve the local file for tagged manifest {path}"
                    ))
                })?;
                Ok::<_, lance_core::Error>((id, size))
            })
            .buffer_unordered(store.io_parallelism());
        while let Some((id, size)) = identities.try_next().await? {
            self.local_manifests.insert(id);
            self.local_manifest_sizes.insert(size);
        }
        Ok(())
    }

    pub async fn protects_file(
        &self,
        store: &Storage,
        path: &Path,
        size: Option<u64>,
    ) -> Result<bool> {
        if self.manifest_keys.is_empty() {
            return Ok(false);
        }
        if self.manifest_keys.contains(store.object_key(path).as_ref()) {
            return Ok(true);
        }
        // A local listing can return a different spelling for a registered file.
        // Immutable manifest sizes rule out other candidates without filesystem I/O.
        if self.local_manifests.is_empty()
            || (size.is_some()
                && !self.local_manifest_sizes.contains(&size)
                && !self.local_manifest_sizes.contains(&None))
        {
            return Ok(false);
        }
        Ok(local_manifest_id(store, path)
            .await?
            .is_none_or(|id| self.local_manifests.contains(&id)))
    }

    /// Keep physical roots too: the catalog and storage can select different
    /// manifest objects for the same (branch, version).
    pub fn include_manifests<'a>(
        &'a self,
        branch: Option<&str>,
        listed: stream::BoxStream<'a, Result<ManifestLocation>>,
    ) -> stream::BoxStream<'a, Result<ManifestLocation>> {
        let Some(roots) = self.manifests.get(branch.unwrap_or(MAIN_BRANCH)) else {
            return listed;
        };
        listed
            .try_filter(move |loc| std::future::ready(!roots.contains_key(&loc.path)))
            .chain(stream::iter(roots.values().cloned().map(Ok)))
            .boxed()
    }

    pub fn versions(&self) -> &VersionTags {
        &self.by_branch
    }

    pub fn is_tagged(&self, branch: Option<&str>, version: u64) -> bool {
        self.by_branch
            .get(branch.unwrap_or(MAIN_BRANCH))
            .is_some_and(|versions| versions.contains_key(&version))
    }

    pub fn on_branch(
        &self,
        branch: Option<&str>,
    ) -> impl Iterator<Item = (&u64, &HashSet<String>)> {
        self.by_branch
            .get(branch.unwrap_or(MAIN_BRANCH))
            .into_iter()
            .flatten()
    }
}

/// Versions that must survive regardless of age or policy.
///
/// Resolved from the dataset's refs and any external catalog tags. Listing errors
/// propagate because an incomplete inventory could allow a protected snapshot to expire.
#[derive(Clone, Debug, Default)]
pub struct ProtectedVersions {
    /// The newest version. Deleting it would destroy the dataset.
    pub latest: u64,
    /// Versions a tag on the current branch points at.
    pub tagged: HashSet<u64>,
    /// Versions a branch is rooted at. Removing one orphans that branch's history.
    pub branch_referenced: HashSet<u64>,
    /// The version recorded in the version hint, when the dataset keeps one.
    ///
    /// Everything from here up must stay contiguous. Resolving the latest version starts at
    /// the hint and probes upward one version at a time, stopping at the first that is
    /// missing — so a hole above the hint does not merely lose that version, it hides every
    /// version above it and the dataset reads as though it were rolled back. Deleting the
    /// hinted version itself is survivable, since a miss there falls back to a full listing,
    /// but there is nothing to gain by allowing it.
    pub hint_floor: Option<u64>,
}

impl ProtectedVersions {
    /// Resolve the protected set for `table`.
    ///
    /// Only tags on the current branch are collected, matching cleanup: a tag on another
    /// branch protects manifests in that branch's own path, not in this one.
    pub async fn resolve(table: &impl AsTableView) -> Result<Self> {
        let table = table.as_table_view();
        let tags = RetentionTags::resolve(table).await?;
        Self::from_tags(table, &tags).await
    }

    #[doc(hidden)]
    pub async fn from_tags(table: TableView<'_>, tags: &RetentionTags) -> Result<Self> {
        let branches = table.branches().list().await?;
        Self::from_tags_and_branches(table, tags, &branches).await
    }

    #[doc(hidden)]
    pub async fn from_tags_and_branches(
        table: TableView<'_>,
        tags: &RetentionTags,
        branches: &HashMap<String, BranchContents>,
    ) -> Result<Self> {
        let tagged = tags
            .on_branch(table.manifest().branch.as_deref())
            .map(|(&version, _)| version)
            .collect();

        let branch_identifier = table.branch_identifier().await?;
        let branch_referenced = branch_identifier
            .collect_referenced_versions(branches)
            .into_iter()
            .map(|(_name, version)| version)
            .collect();

        let hint_floor = read_version_hint(&table.state().storage, &table.state().base).await?;

        Ok(Self {
            latest: table.version_id(),
            tagged,
            branch_referenced,
            hint_floor,
        })
    }

    /// True when `version` must survive whatever the policy says.
    pub fn contains(&self, version: u64) -> bool {
        version >= self.latest
            || self.tagged.contains(&version)
            || self.branch_referenced.contains(&version)
            || self.hint_floor.is_some_and(|floor| version >= floor)
    }

    /// Protected versions that the policy would otherwise have expired, so a caller can
    /// report them rather than silently keeping them.
    pub fn tagged_but_expired<I>(&self, expired: I) -> HashSet<u64>
    where
        I: IntoIterator<Item = u64>,
    {
        expired
            .into_iter()
            .filter(|v| self.tagged.contains(v))
            .collect()
    }
}

/// Keep the newest version in each bucket of `width`, discarding the rest.
///
/// Buckets are absolute rather than relative to the newest candidate, so the survivors do
/// not shift as the table grows: a version's bucket depends only on its own timestamp.
/// Returns the versions to keep.
///
/// Ties on timestamp resolve to the higher version, so the survivor of a bucket is always
/// the latest state within it.
///
/// Bucketing is exact to the nanosecond. Rounding `width` up to a coarser unit would
/// silently delete more than the caller asked for, and version history does not come back.
/// A zero `width` keeps every candidate; callers reject it up front so that asking for
/// zero is an error rather than quietly doing nothing.
pub fn thin_to_one_per(candidates: &[(u64, DateTime<Utc>)], width: Duration) -> HashSet<u64> {
    if width.is_zero() {
        return candidates.iter().map(|(version, _)| *version).collect();
    }
    // i128 throughout: nanoseconds since the epoch overflow i64 outside ~1677..2262, and a
    // width may legitimately be years.
    let width_nanos = width.as_nanos() as i128;
    let mut newest_in_bucket: HashMap<i128, (u64, DateTime<Utc>)> = HashMap::new();
    for (version, timestamp) in candidates {
        let nanos = (timestamp.timestamp() as i128) * 1_000_000_000
            + timestamp.timestamp_subsec_nanos() as i128;
        let bucket = nanos.div_euclid(width_nanos);
        newest_in_bucket
            .entry(bucket)
            .and_modify(|held| {
                if (*timestamp, *version) > (held.1, held.0) {
                    *held = (*version, *timestamp);
                }
            })
            .or_insert((*version, *timestamp));
    }
    newest_in_bucket
        .into_values()
        .map(|(version, _)| version)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_calculate_duration() {
        // One permit is one delete request, so the interval is the reciprocal of the
        // configured rate. Scaling by a bulk-delete batch size here would let the
        // limiter issue batch_size times the rate the caller asked for: at 100
        // requests/s an S3 multiplier of 1,000 would give 10us instead of 10ms.
        assert_eq!(calculate_duration(100), Duration::from_millis(10));
        assert_eq!(calculate_duration(1_000), Duration::from_millis(1));
        assert_eq!(calculate_duration(1), Duration::from_secs(1));

        // Edge case: rate too small is clamped to 1.
        assert_eq!(calculate_duration(0), calculate_duration(1));

        // Edge case: a rate finer than 1ns is clamped to 1ns.
        assert_eq!(calculate_duration(2_000_000_000), Duration::from_nanos(1));
    }

    #[tokio::test]
    async fn local_manifest_protection_uses_filesystem_identity() {
        let directory = tempfile::tempdir().unwrap();
        let root = Path::from_filesystem_path(directory.path()).unwrap();
        let store = Storage::local();
        let stored = root.clone().join("Snapshot.manifest");
        let alternate = root.clone().join("SNAPSHOT.manifest");
        let other = root.join("other.manifest");
        store.put(&stored, b"snapshot").await.unwrap();
        store.put(&other, b"snapshot").await.unwrap();
        let same_file = store.exists(&alternate).await.unwrap();
        if !same_file {
            store.put(&alternate, b"snapshot").await.unwrap();
        }
        let mut manifest = ManifestLocation::from_external_path(1, stored.as_ref()).unwrap();
        manifest.size = Some(8);
        let mut tags = RetentionTags::default();
        tags.protect_manifests(&store, vec![(MAIN_BRANCH.into(), manifest)])
            .await
            .unwrap();
        assert!(tags.protects_file(&store, &stored, Some(8)).await.unwrap());
        assert_eq!(
            tags.protects_file(&store, &alternate, Some(8))
                .await
                .unwrap(),
            same_file
        );
        assert!(!tags.protects_file(&store, &other, Some(8)).await.unwrap());
    }

    #[cfg(feature = "aws")]
    #[tokio::test]
    async fn opendal_manifest_protection_matches_listed_object_keys() {
        let store = Storage::opendal_memory_for_test();
        let manifest = ManifestLocation::from_external_path(1, "archive~1/1.manifest").unwrap();
        let pinned = manifest.path.clone();
        let other = Path::parse("archive%257E1/1.manifest").unwrap();
        store.put(&pinned, b"pinned").await.unwrap();
        store.put(&other, b"second").await.unwrap();
        let mut tags = RetentionTags::default();
        tags.protect_manifests(&store, vec![(MAIN_BRANCH.into(), manifest)])
            .await
            .unwrap();
        let listed = store.list(None).try_collect::<Vec<_>>().await.unwrap();
        assert_eq!(listed.len(), 2);
        for meta in listed {
            let bytes = store.read_one_all(&meta.location).await.unwrap();
            let protected = tags
                .protects_file(&store, &meta.location, Some(meta.size))
                .await
                .unwrap();
            if bytes.as_ref() == b"pinned" {
                assert_ne!(meta.location, pinned);
                assert!(protected);
            } else {
                assert_eq!(bytes.as_ref(), b"second");
                assert!(!protected);
            }
        }
    }

    fn ts(secs: i64) -> DateTime<Utc> {
        DateTime::from_timestamp(secs, 0).unwrap()
    }

    #[test]
    fn protected_versions_covers_latest_tags_and_branches() {
        let protected = ProtectedVersions {
            latest: 100,
            tagged: HashSet::from([7]),
            branch_referenced: HashSet::from([42]),
            hint_floor: None,
        };

        assert!(protected.contains(100), "the latest version is protected");
        assert!(
            protected.contains(101),
            "anything at or past latest is protected"
        );
        assert!(protected.contains(7), "a tagged version is protected");
        assert!(
            protected.contains(42),
            "a branch-referenced version is protected"
        );
        assert!(!protected.contains(41), "an ordinary old version is not");
    }

    #[test]
    fn protected_versions_treats_the_hint_as_a_floor() {
        // Resolving the latest version probes upward from the hint and stops at the first
        // gap, so a hole above the hint hides every version above it. Nothing at or above
        // the hint may be removed.
        let protected = ProtectedVersions {
            latest: 100,
            tagged: HashSet::new(),
            branch_referenced: HashSet::new(),
            hint_floor: Some(50),
        };

        assert!(
            protected.contains(50),
            "the hinted version itself is protected"
        );
        assert!(protected.contains(51), "and everything above it");
        assert!(
            protected.contains(99),
            "including versions well below latest"
        );
        assert!(
            !protected.contains(49),
            "but not the versions below the hint"
        );

        // With no hint there is no probe to break, so the floor does not apply.
        let no_hint = ProtectedVersions {
            hint_floor: None,
            ..protected
        };
        assert!(!no_hint.contains(50));
        assert!(!no_hint.contains(99));
    }

    #[test]
    fn thinning_keeps_exactly_one_per_bucket() {
        // Three versions in the first hour, two in the second.
        let hour = Duration::from_secs(3600);
        let candidates = vec![
            (1, ts(0)),
            (2, ts(600)),
            (3, ts(3599)),
            (4, ts(3600)),
            (5, ts(7000)),
        ];

        let kept = thin_to_one_per(&candidates, hour);
        assert_eq!(kept.len(), 2, "one survivor per hour bucket");
        assert!(
            kept.contains(&3),
            "the newest of hour 0 survives, not 1 or 2"
        );
        assert!(kept.contains(&5), "the newest of hour 1 survives, not 4");
    }

    #[test]
    fn thinning_survivor_is_the_newest_not_an_arbitrary_one() {
        // Deliberately out of order: a naive implementation that keeps the first seen
        // would keep version 1 here.
        let candidates = vec![(1, ts(10)), (9, ts(20)), (5, ts(15))];
        let kept = thin_to_one_per(&candidates, Duration::from_secs(3600));
        assert_eq!(kept, HashSet::from([9]));
    }

    #[test]
    fn thinning_breaks_timestamp_ties_toward_the_higher_version() {
        // Equal timestamps happen when commits land inside one clock tick; the later
        // version is the later state.
        let candidates = vec![(4, ts(10)), (6, ts(10)), (5, ts(10))];
        let kept = thin_to_one_per(&candidates, Duration::from_secs(3600));
        assert_eq!(kept, HashSet::from([6]));
    }

    #[test]
    fn thinning_a_zero_width_keeps_every_version() {
        // Not a divide-by-zero, and not "collapse into one bucket and delete the rest".
        // Candidates deliberately share a second, so this cannot pass by accident the way
        // one-second-apart candidates would.
        let candidates = vec![
            (1, DateTime::from_timestamp(0, 0).unwrap()),
            (2, DateTime::from_timestamp(0, 1).unwrap()),
            (3, DateTime::from_timestamp(0, 2).unwrap()),
        ];
        let kept = thin_to_one_per(&candidates, Duration::from_secs(0));
        assert_eq!(kept.len(), 3, "a zero width must not collapse the history");
    }

    #[test]
    fn thinning_is_exact_at_nanosecond_widths() {
        let candidates = vec![
            (1, DateTime::from_timestamp(0, 0).unwrap()),
            (2, DateTime::from_timestamp(0, 1).unwrap()),
        ];
        // One nanosecond apart: distinct buckets at a 1ns width...
        assert_eq!(
            thin_to_one_per(&candidates, Duration::from_nanos(1)),
            HashSet::from([1, 2])
        );
        // ...and the same bucket at 2ns.
        assert_eq!(
            thin_to_one_per(&candidates, Duration::from_nanos(2)),
            HashSet::from([2])
        );
    }

    #[test]
    fn thinning_honors_subsecond_widths() {
        let candidates = vec![
            (1, DateTime::from_timestamp(0, 100_000_000).unwrap()),
            (2, DateTime::from_timestamp(0, 600_000_000).unwrap()),
        ];
        let kept = thin_to_one_per(&candidates, Duration::from_millis(500));
        assert_eq!(kept, HashSet::from([1, 2]));
    }

    #[test]
    fn thinning_nothing_keeps_nothing() {
        let kept = thin_to_one_per(&[], Duration::from_secs(3600));
        assert!(kept.is_empty());
    }
}
