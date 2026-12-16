// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Manifest retention and collection of referenced dataset files.

use super::expiry::{
    ThinningAnchor, ThinningCandidate, ThinningSurvivors, Verdict as ExpiryVerdict, VersionExpiry,
};
use super::locations::remove_prefix;
use super::telemetry;
use super::{BaseDataReferences, CleanupInspection, CleanupTask, ExpiredManifest};
use crate::dataset::TRANSACTIONS_DIR;
use futures::{StreamExt, TryStreamExt, stream};
use lance_core::{Error, Result};
use lance_io::object_store::ObjectStore;
use lance_table::feature_flags::{ensure_can_read_manifest, ensure_can_write_manifest};
use lance_table::format::{IndexMetadata, Manifest, is_detached_version};
use lance_table::io::commit::{ManifestLocation, ManifestNamingScheme, read_version_hint};
use lance_table::io::deletion::deletion_file_path;
use lance_table::io::manifest::{read_manifest, read_manifest_indexes};
use object_store::path::Path;
use std::future;
use std::sync::{Arc, Mutex, MutexGuard};
use tracing::{debug, instrument, warn};

/// Whether `error` reading the manifest at `location` under `base` means a
/// detached version was removed after it was listed. Nothing removes a detached
/// manifest at its canonical path but its owner, and a detached version without
/// one cannot be checked out, so none of its files need keeping.
pub(super) fn is_removed_detached_version(
    location: &ManifestLocation,
    base: &Path,
    error: &Error,
) -> bool {
    is_detached_version(location.version)
        && location.path == ManifestNamingScheme::V2.manifest_path(base, location.version)
        && error.is_not_found()
}

async fn read_cleanup_manifest(
    object_store: &ObjectStore,
    location: &ManifestLocation,
    include_indexes: bool,
) -> Result<(Manifest, Vec<IndexMetadata>)> {
    telemetry::record_manifest_open();
    let manifest = read_manifest(object_store, &location.path, location.size).await?;
    ensure_can_read_manifest(&manifest)?;
    let indexes = if include_indexes {
        ensure_can_write_manifest(&manifest)?;
        read_manifest_indexes(object_store, location, &manifest).await?
    } else {
        Vec::new()
    };
    Ok((manifest, indexes))
}

/// Reads the manifest listed at `location` under `base` and its index section,
/// returning the location actually read. A detached version's staging copy is
/// deleted once the commit is finalized, after it is copied to the canonical path,
/// so a staging copy that is gone when read is retried at the canonical path.
pub(super) async fn read_listed_manifest(
    object_store: &ObjectStore,
    location: ManifestLocation,
    base: &Path,
    include_indexes: bool,
) -> (ManifestLocation, Result<(Manifest, Vec<IndexMetadata>)>) {
    let canonical = ManifestNamingScheme::V2.manifest_path(base, location.version);
    match read_cleanup_manifest(object_store, &location, include_indexes).await {
        Err(error)
            if is_detached_version(location.version)
                && location.path.extension() != Some("manifest")
                && error.is_not_found() =>
        {
            let location = ManifestLocation {
                path: canonical,
                size: None,
                e_tag: None,
                ..location
            };
            let read = read_cleanup_manifest(object_store, &location, include_indexes).await;
            (location, read)
        }
        read => (location, read),
    }
}

impl<'a> CleanupTask<'a> {
    /// The commit `KeepOne` ages are measured from.
    pub(super) async fn resolve_thinning_anchor(&self) -> Result<ThinningAnchor> {
        // Other readers can use a durable hint even when this process disables it.
        let hinted_version = if !self
            .dataset
            .table_state
            .object_store
            .list_is_lexically_ordered
        {
            read_version_hint(
                &self.dataset.table_state.object_store,
                &self.dataset.table_state.base,
            )
            .await?
        } else {
            None
        };
        let hinted_manifest = if let Some(version) = hinted_version {
            let result = async {
                let location = self
                    .dataset
                    .table_state
                    .commit_handler
                    .resolve_version_location(
                        &self.dataset.table_state.base,
                        version,
                        self.dataset.table_state.object_store.inner.as_ref(),
                    )
                    .await?;
                telemetry::record_manifest_open();
                let manifest = read_manifest(
                    &self.dataset.table_state.object_store,
                    &location.path,
                    location.size,
                )
                .await?;
                ensure_can_read_manifest(&manifest)?;
                Ok::<_, Error>(manifest)
            }
            .await;
            match result {
                Ok(manifest) => Some(manifest),
                // Explicit expiration can remove an old hint target. Discovery
                // also falls back to listing when that target no longer exists.
                Err(error) if error.is_not_found() && version < self.read_version => None,
                Err(error) => return Err(error),
            }
        } else {
            None
        };
        let manifest = hinted_manifest.as_ref().unwrap_or(&self.dataset.manifest);
        Ok(ThinningAnchor {
            timestamp: manifest.timestamp(),
            version: manifest.version,
        })
    }

    #[instrument(target = "lance::dataset::cleanup", level = "debug", skip_all)]
    pub(super) async fn process_manifests(
        &'a self,
        expiry: &VersionExpiry,
        inspection: CleanupInspection,
    ) -> Result<CleanupInspection> {
        let inspection = Mutex::new(inspection);
        let survivors = Mutex::new(ThinningSurvivors::default());
        let branch = self.dataset.manifest.branch.as_deref();
        self.manifest_locations(&self.dataset.table_state.base, branch)
            .try_filter(|location| future::ready(!self.ignored_manifests.contains(&location.path)))
            .try_for_each_concurrent(
                self.dataset.table_state.object_store.io_parallelism(),
                |location| {
                    let (inspection, survivors) = (&inspection, &survivors);
                    async move {
                        if let Some(candidate) = self
                            .process_manifest_file(location.clone(), inspection, expiry, false)
                            .await?
                        {
                            survivors.lock().unwrap().offer(candidate, location);
                        }
                        Ok(())
                    }
                },
            )
            .await?;
        // Survivors are only known once every manifest has been seen. Re-read
        // one manifest per occupied bucket, keeping the planning pass bounded by
        // bucket count rather than retaining large manifests in memory.
        stream::iter(survivors.into_inner().unwrap().into_survivors().map(Ok))
            .try_for_each_concurrent(
                self.dataset.table_state.object_store.io_parallelism(),
                |location| {
                    let inspection = &inspection;
                    async move {
                        self.process_manifest_file(location, inspection, expiry, true)
                            .await
                            .map(|_| ())
                    }
                },
            )
            .await?;
        if self.fast_path {
            self.scan_column_plan(&inspection).await?;
        }
        Ok(inspection.into_inner().unwrap())
    }

    /// The manifests under `base`, detached ones included. A detached version is
    /// outside the version history, so it never expires, but whoever committed it
    /// can still check it out.
    pub(super) fn manifest_locations<'b>(
        &'b self,
        base: &'b Path,
        branch: Option<&str>,
    ) -> stream::BoxStream<'b, Result<ManifestLocation>> {
        let commit_handler = &self.dataset.table_state.commit_handler;
        let object_store = &self.dataset.table_state.object_store;
        // A staging copy of a detached manifest shares its name prefix and is deleted
        // once the commit is finalized. It is the version's manifest only while the
        // commit handler names it, as when the copy to the canonical path failed.
        // If the handler no longer names a listed copy, the version may have been
        // finalized after the listing passed its canonical path, so that path is
        // read if it exists.
        let detached = commit_handler
            .list_detached_manifest_locations(base, object_store)
            .try_filter_map(move |location| async move {
                let canonical = ManifestNamingScheme::V2.manifest_path(base, location.version);
                if location.path == canonical
                    || commit_handler
                        .is_manifest_path_authoritative(
                            base,
                            location.version,
                            &location.path,
                            object_store.inner.as_ref(),
                        )
                        .await?
                {
                    return Ok(Some(location));
                }
                Ok(object_store
                    .exists(&canonical)
                    .await?
                    .then_some(ManifestLocation {
                        path: canonical,
                        size: None,
                        e_tag: None,
                        ..location
                    }))
            });
        let listed = commit_handler
            .list_manifest_locations(base, object_store, false)
            .chain(detached)
            .boxed();
        self.tags.include_manifests(branch, listed)
    }

    /// Returns the thinning candidate when the manifest expires unless it
    /// survives its bucket.
    pub(super) async fn process_manifest_file(
        &self,
        location: ManifestLocation,
        inspection: &Mutex<CleanupInspection>,
        expiry: &VersionExpiry,
        retain_bucket_survivor: bool,
    ) -> Result<Option<ThinningCandidate>> {
        // Unverified deletion waives proof of ownership, never validation of
        // Managed URIs. A cascade preview must also inspect historical snapshots
        // independently of the current schema and feature flags.
        let validate_managed = self.dataset.manifest.has_managed_blobs()
            || matches!(self.action, super::CleanupAction::CascadePreflight);
        if self.policy.delete_unverified
            && !validate_managed
            && expiry.is_expired_by_version(location.version)
        {
            let mut inspection = inspection.lock().unwrap();
            inspection.old_manifests.insert(
                location.path.clone(),
                ExpiredManifest {
                    version: location.version,
                    size_bytes: location.size,
                },
            );
            if let Some(identity) = location.identity {
                inspection
                    .retired_records
                    .insert(location.version, identity);
            }
            // The commit time stays unknown, which is safe because `delete_unverified`
            // lists without a cutoff.
            telemetry::record_manifest("skipped");
            return Ok(None);
        }

        // TODO: We can't cleanup invalid manifests.  There is no way to distinguish
        // between an invalid manifest and a temporary I/O error.  It's also not safe
        // to ignore a manifest error because if it is a temporary I/O error and we
        // ignore it then we might delete valid data files thinking they are not
        // referenced.

        let tagged = self
            .tags
            .is_tagged(self.dataset.manifest.branch.as_deref(), location.version);
        let (location, manifest_and_indexes) = read_listed_manifest(
            &self.dataset.table_state.object_store,
            location,
            &self.dataset.table_state.base,
            true,
        )
        .await;
        let (manifest, indexes) = match manifest_and_indexes {
            Ok(manifest_and_indexes) => manifest_and_indexes,
            Err(error)
                if is_removed_detached_version(
                    &location,
                    &self.dataset.table_state.base,
                    &error,
                ) =>
            {
                debug!(target: "lance::dataset::cleanup",
                    manifest_version = location.version,
                    manifest_path = %location.path,
                    "Skipping detached manifest removed after it was listed"
                );
                telemetry::record_manifest("skipped");
                return Ok(None);
            }
            Err(error)
                if location.version < self.read_version && !tagged && error.is_not_found() =>
            {
                // Another cleanup may remove an old manifest after this cleanup lists it.
                // The current manifest is never safe to skip because it anchors our snapshot.
                debug!(target: "lance::dataset::cleanup",
                    manifest_version = location.version,
                    read_version = self.read_version,
                    manifest_path = %location.path,
                    "Skipping old manifest removed by concurrent cleanup"
                );
                // Its record may still be there if that cleanup stopped early.
                if !self.fast_path
                    && let Some(identity) = location.identity
                {
                    inspection
                        .lock()
                        .unwrap()
                        .retired_records
                        .insert(location.version, identity);
                }
                telemetry::record_manifest("skipped");
                return Ok(None);
            }
            Err(error) => return Err(error),
        };
        telemetry::record_manifest("read");
        telemetry::record_indexes(indexes.len());
        let manifest = Arc::new(manifest);
        if tagged
            && (manifest.version != location.version
                || manifest.branch != self.dataset.manifest.branch)
        {
            return Err(Error::invalid_input(format!(
                "Tagged manifest {} on {:?} expected version {}, found {:?} version {}",
                location.path,
                self.dataset.manifest.branch,
                location.version,
                manifest.branch,
                manifest.version
            )));
        }
        let is_detached = is_detached_version(manifest.version);
        let verdict = expiry.classify(manifest.version, manifest.timestamp());
        let in_working_set = retain_bucket_survivor || verdict.is_retained();
        if manifest.has_managed_blobs() {
            if self.fast_path {
                inspection.lock().unwrap().column_plan.add(
                    &self.dataset.table_state.base,
                    &manifest,
                    &location,
                    in_working_set,
                    None,
                )?;
            } else {
                self.inspect_manifest_blobs(&manifest, &location, in_working_set, inspection)
                    .await?;
            }
        }
        let base_data = self.base_data_references(&manifest, in_working_set).await?;
        let mut inspection = inspection.lock().unwrap();

        // Track tagged old versions in case we want to return a `CleanupError` later.
        if verdict == ExpiryVerdict::TaggedOld {
            inspection.tagged_old_versions.insert(manifest.version);
        }

        self.process_manifest(
            &manifest,
            &indexes,
            in_working_set,
            base_data,
            &mut inspection,
        )?;
        let commit_ts = manifest.timestamp();
        if !in_working_set {
            inspection.old_manifests.insert(
                location.path.clone(),
                ExpiredManifest {
                    version: manifest.version,
                    // Carried from the listing so the delete phase need not HEAD
                    // every manifest just to report bytes removed.
                    size_bytes: location.size,
                },
            );
            if let Some(identity) = location.identity.clone() {
                inspection
                    .retired_records
                    .insert(manifest.version, identity);
            }
            match inspection.latest_deleted_manifest_time {
                Some(ts) if commit_ts <= ts => {}
                _ => inspection.latest_deleted_manifest_time = Some(commit_ts),
            }
        } else {
            if retain_bucket_survivor {
                inspection.old_manifests.remove(&location.path);
                inspection.retired_records.remove(&manifest.version);
            }
            // Detached versions do not move the retained-manifest cutoff; their own
            // files are referenced either way.
            if !is_detached {
                match inspection.earliest_retained_manifest_time {
                    Some(ts) if commit_ts >= ts => {}
                    _ => inspection.earliest_retained_manifest_time = Some(commit_ts),
                }
            }
        }
        Ok(match verdict {
            ExpiryVerdict::Thinned(candidate) if !in_working_set => Some(candidate),
            _ => None,
        })
    }

    fn process_manifest(
        &self,
        manifest: &Manifest,
        indexes: &Vec<IndexMetadata>,
        in_working_set: bool,
        mut base_data: BaseDataReferences,
        inspection: &mut MutexGuard<CleanupInspection>,
    ) -> Result<()> {
        // If this part of our working set then update referenced_files.  Otherwise, just mark the
        // file as verified.
        inspection.skip_local_data_gc |= base_data.skip_local_data_gc;
        inspection.retain_external_local_data(std::mem::take(&mut base_data.local_external_data));
        let referenced_files = if in_working_set {
            &mut inspection.referenced_files
        } else {
            &mut inspection.verified_files
        };

        let primary_data_dir = Path::from("data");
        for fragment in manifest.fragments.iter() {
            for file in fragment.referenced_lance_files() {
                let directory = match file.base_id {
                    None => Some(&primary_data_dir),
                    Some(id) => base_data.directories.get(&id),
                };
                if let Some(directory) = directory {
                    base_data.record_data_file(
                        referenced_files,
                        file,
                        directory,
                        &self.dataset.table_state.object_store,
                    )?;
                }
            }
            let delpath = fragment
                .deletion_file
                .as_ref()
                .filter(|delfile| !delfile.is_inline())
                .map(|delfile| {
                    deletion_file_path(&self.dataset.table_state.base, fragment.id, delfile)
                });
            if let Some(delpath) = delpath {
                let relative_path = remove_prefix(&delpath, &self.dataset.table_state.base);
                referenced_files.delete_paths.insert(relative_path);
            }
        }
        if let Some(relative_tx_path) = &manifest.transaction_file {
            referenced_files
                .tx_paths
                .insert(Path::parse(TRANSACTIONS_DIR)?.join(relative_tx_path.as_str()));
        }

        for index in indexes {
            let uuid_str = index.uuid.to_string();
            referenced_files.index_uuids.insert(uuid_str);
        }

        if in_working_set {
            for index in indexes {
                if index.name == lance_index::mem_wal::MEM_WAL_INDEX_NAME {
                    match crate::index::mem_wal::load_mem_wal_index_details(index.clone()) {
                        Ok(details) => {
                            // Uninspected dir_ids (e.g. stale handle) protect all generations.
                            inspection
                                .mem_wal_blob_floors
                                .entry(details.dir_id)
                                .or_insert(None);
                        }
                        Err(error) => {
                            warn!(
                                target: "lance::dataset::cleanup",
                                index_uuid = %index.uuid,
                                manifest_version = manifest.version,
                                error = %error,
                                "Cannot decode retained MemWAL index details; \
                                 skipping managed blob garbage collection for this run"
                            );
                            inspection.skip_managed_blob_gc = true;
                        }
                    }
                }
            }
        }

        // Tagged FRI entries are recorded for row-map reference resolution
        // (their content is decoded later, once per unique entry). A v0 entry
        // cannot reference row maps, so v0-only datasets record nothing.
        for index in indexes {
            if index.name == lance_index::frag_reuse::FRAG_REUSE_INDEX_NAME
                && index.index_version != 0
            {
                let entry = inspection
                    .frag_reuse_entries
                    .entry(index.uuid)
                    .or_insert_with(|| (index.clone(), false));
                entry.1 |= in_working_set;
                if !is_detached_version(manifest.version) {
                    inspection.attached_frag_reuse_entries.insert(index.uuid);
                }
            }
        }
        Ok(())
    }

    #[instrument(
        target = "lance::dataset::cleanup",
        level = "debug",
        skip_all,
        fields(
            old_versions = inspection.old_manifests.len(),
            bytes_removed = tracing::field::Empty,
            data_files_removed = tracing::field::Empty,
            transaction_files_removed = tracing::field::Empty,
            index_files_removed = tracing::field::Empty,
            deletion_files_removed = tracing::field::Empty
        )
    )]
    /// Resolve the row-map ids referenced by the recorded tagged FRI entries
    /// into the inspection's referenced (retained manifests) and verified
    /// (expiring manifests) sets. Returns false when some entry cannot be
    /// interpreted, in which case `_fri/` garbage collection is skipped for
    /// this run: an uninterpretable entry may reference maps invisibly.
    pub(super) async fn resolve_frag_reuse_map_ids(
        &self,
        inspection: &mut CleanupInspection,
    ) -> bool {
        let entries = std::mem::take(&mut inspection.frag_reuse_entries);
        for (uuid, (entry, in_working_set)) in entries.iter() {
            let map_ids = async {
                let content =
                    crate::index::frag_reuse::load_raw_frag_reuse_content(self.dataset, entry)
                        .await?;
                let ledger = crate::index::frag_reuse::decode_frag_reuse_ledger_from_content(
                    entry.index_version,
                    &content,
                )
                .await?;
                if ledger.has_unsupported_transitions() {
                    return Err(Error::not_supported(
                        "the tagged FRI history carries transitions this client cannot interpret",
                    ));
                }
                Ok::<Vec<String>, Error>(
                    ledger
                        .transitions()
                        .iter()
                        .filter_map(|transition| {
                            match transition.mapping() {
                            lance_table::system_index::frag_reuse::ledger::Mapping::StablePartition(
                                partition,
                            ) => Some(partition.map_id.clone()),
                            _ => None,
                        }
                        })
                        .collect(),
                )
            }
            .await;
            match map_ids {
                Ok(map_ids) => {
                    let target = if *in_working_set {
                        &mut inspection.referenced_files
                    } else {
                        &mut inspection.verified_files
                    };
                    target.frag_reuse_map_ids.extend(map_ids);
                }
                // Earlier releases removed files that only detached versions referenced.
                // A detached version cannot read an entry whose content is gone, so its
                // row maps need no protection from it.
                Err(error)
                    if error.is_not_found()
                        && !inspection.attached_frag_reuse_entries.contains(uuid) =>
                {
                    warn!(target: "lance::dataset::cleanup",
                        entry_uuid = %uuid,
                        error = %error,
                        "Skipping a fragment reuse index entry of detached versions whose \
                         content is missing"
                    );
                }
                Err(error) => {
                    warn!(target: "lance::dataset::cleanup",
                        entry_uuid = %uuid,
                        error = %error,
                        "Cannot resolve the row-map references of a fragment reuse index \
                         entry; skipping _fri garbage collection for this run"
                    );
                    return false;
                }
            }
        }
        true
    }
}
