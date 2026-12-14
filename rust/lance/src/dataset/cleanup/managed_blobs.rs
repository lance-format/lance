// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Shared scans of managed blob references.

use super::locations::remove_prefix;
use super::{CleanupInspection, CleanupTask, in_blob_deletion_scope};
use crate::Dataset;
use futures::{StreamExt, TryStreamExt, stream};
use lance_core::{Error, Result};
use lance_io::object_store::ObjectStore;
use lance_table::format::{Fragment, Manifest, is_detached_version};
use lance_table::io::commit::ManifestLocation;
use object_store::path::Path;
use prost::Message;
use std::collections::BTreeSet;
use std::fmt::Debug;
use std::future;
use std::sync::{Arc, Mutex};
use tracing::warn;

/// Cache identity includes the cleanup owner's base IDs.
/// The same fragment can have different referenced paths for different owners.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) struct ManagedScanKey {
    store_prefix: String,
    data_dir: Path,
    bases: Vec<(u32, String, bool)>,
    owner_base_ids: BTreeSet<Option<u32>>,
    fragment: Vec<u8>,
    fields: Vec<arrow_schema::Field>,
    field_ids: Vec<i32>,
    retained: bool,
}

/// The data files of a fragment that hold its blob descriptors: every data file
/// holding a blob field, `None` for one in another base.
pub(super) struct BlobDescriptorFiles {
    data: Vec<Option<Path>>,
}

impl BlobDescriptorFiles {
    pub(super) fn new(dataset: &Dataset, fragment: &Fragment, blob_field_ids: &[i32]) -> Self {
        let data = fragment
            .files
            .iter()
            .filter(|file| file.fields.iter().any(|id| blob_field_ids.contains(id)))
            .map(|file| {
                file.base_id
                    .is_none()
                    .then(|| file.path_in(dataset.data_dir(), &dataset.table_state.object_store))
            })
            .collect();
        Self { data }
    }

    /// Whether the descriptors are gone: every data file holding a blob field is
    /// missing. A file in another base counts as present. A missing deletion file
    /// does not count, since the data files still hold the descriptors.
    pub(super) async fn removed(&self, store: &ObjectStore) -> Result<bool> {
        if self.data.is_empty() {
            return Ok(false);
        }
        for path in &self.data {
            match path {
                Some(path) if !store.exists(path).await? => {}
                _ => return Ok(false),
            }
        }
        Ok(true)
    }
}

/// A file missing from the managed blob scan of a detached version. Removing the
/// version's manifest drops the version and lets cleanup run. Reported as an IO
/// error; `is_not_found()` still sees the missing file through its source.
#[derive(Debug)]
struct DetachedBlobScanError {
    version: u64,
    fragment_id: usize,
    manifest: Path,
    source: Error,
}

impl std::fmt::Display for DetachedBlobScanError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "cannot read the managed blobs of fragment {} of detached version {}: {}. \
             Remove {} if the version is no longer needed",
            self.fragment_id, self.version, self.source, self.manifest
        )
    }
}

impl std::error::Error for DetachedBlobScanError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.source)
    }
}
/// Overlap fragment I/O even for a single manifest without queuing all its scans.
/// The operation's shared permits bound active scans across manifests and branches.
const MANAGED_FRAGMENT_SCAN_CONCURRENCY: usize = 8;

impl<'a> CleanupTask<'a> {
    pub(super) async fn inspect_manifest_blobs(
        &self,
        manifest: &Arc<Manifest>,
        location: &ManifestLocation,
        retained: bool,
        inspection: &Mutex<CleanupInspection>,
    ) -> Result<bool> {
        // Only a staging path may need finalization. For final manifests, scan
        // this physical snapshot even when another path has the same version.
        let snapshot = if is_detached_version(manifest.version)
            && location.path.extension() != Some("manifest")
        {
            self.dataset
                .checkout_version((manifest.branch.as_deref(), Some(manifest.version)))
                .await?
        } else {
            let table = self
                .dataset
                .table_view()
                .open_manifest_at(manifest.clone(), location.clone())
                .await?;
            Dataset::from_table(table, self.dataset.session())
        };
        self.inspect_managed_blobs(&snapshot, retained, inspection)
            .await
    }

    pub(super) async fn inspect_managed_blobs(
        &self,
        dataset: &Dataset,
        retained: bool,
        inspection: &Mutex<CleanupInspection>,
    ) -> Result<bool> {
        let names = dataset
            .schema()
            .fields
            .iter()
            .filter(|field| crate::dataset::blob::field_contains_blob(field))
            .map(|field| field.name.as_str())
            .collect::<Vec<_>>();
        if names.is_empty() {
            return Ok(false);
        }
        let projection = dataset.schema().project(&names)?;
        let fields = projection
            .fields
            .iter()
            .map(arrow_schema::Field::from)
            .collect::<Vec<_>>();
        let field_ids = projection.field_ids();
        let mut bases = dataset
            .manifest
            .base_paths
            .iter()
            .map(|(id, base)| (*id, base.path.clone(), base.is_dataset_root))
            .collect::<Vec<_>>();
        bases.sort_unstable();
        let owner_base_ids = self.parent_base_ids(&dataset.manifest);
        // Earlier releases removed files that only detached versions referenced. When
        // every data file holding a detached fragment's blob fields is gone, this
        // version stops protecting that fragment's managed blobs; any other missing
        // file fails cleanup naming the version.
        let detached_manifest = is_detached_version(dataset.manifest.version)
            .then(|| dataset.manifest_location().path.clone());
        stream::iter(dataset.get_fragments())
            .map(|fragment| {
                let key = ManagedScanKey {
                    store_prefix: dataset.table_state.object_store.store_prefix.clone(),
                    data_dir: dataset.data_dir(),
                    bases: bases.clone(),
                    owner_base_ids: owner_base_ids.clone(),
                    fragment: lance_table::format::pb::DataFragment::from(fragment.metadata())
                        .encode_to_vec(),
                    fields: fields.clone(),
                    field_ids: field_ids.clone(),
                    retained,
                };
                let cell = inspection
                    .lock()
                    .unwrap()
                    .managed_scans
                    .entry(key)
                    .or_default()
                    .clone();
                let scan_owner_base_ids = owner_base_ids.clone();
                let descriptor_files = detached_manifest
                    .is_some()
                    .then(|| BlobDescriptorFiles::new(dataset, fragment.metadata(), &field_ids));
                let detached_manifest = detached_manifest.clone();
                let version = dataset.manifest.version;
                let fragment_id = fragment.id();
                let store = dataset.table_state.object_store.clone();
                async move {
                    let scanned = cell
                        .get_or_try_init(|| async {
                            // Duplicate waiters must not consume the scan budget.
                            let _permit =
                                self.managed_scan_permits.acquire().await.map_err(|e| {
                                    Error::internal(format!(
                                        "cleanup managed scan semaphore closed: {e}"
                                    ))
                                })?;
                            let paths = crate::dataset::blob::managed_paths(
                                dataset,
                                self.dataset,
                                &scan_owner_base_ids,
                                fragment.scan(),
                            )
                            .await?;
                            let paths: Vec<_> = paths
                                .into_iter()
                                .filter(|path| {
                                    in_blob_deletion_scope(&self.dataset.table_state.base, path)
                                })
                                .collect();
                            let found = !paths.is_empty();
                            let mut inspection = inspection.lock().unwrap();
                            for path in paths {
                                let relative = remove_prefix(&path, &self.dataset.table_state.base);
                                if retained {
                                    inspection
                                        .verified_files
                                        .managed_blob_paths
                                        .remove(&relative);
                                    inspection
                                        .referenced_files
                                        .managed_blob_paths
                                        .insert(relative);
                                } else if !inspection
                                    .referenced_files
                                    .managed_blob_paths
                                    .contains(&relative)
                                {
                                    // Retained references win regardless of scan completion order.
                                    inspection
                                        .verified_files
                                        .managed_blob_paths
                                        .insert(relative);
                                }
                            }
                            Ok::<_, Error>(found)
                        })
                        .await
                        .copied();
                    match scanned {
                        Ok(has_paths) => Ok(has_paths),
                        // An expired descriptor can disappear during concurrent cleanup.
                        // Leave failed cells uninitialized so subsequent scans can retry.
                        Err(error) if !retained && error.is_not_found() => Ok(false),
                        Err(error) if error.is_not_found() => {
                            match (descriptor_files, detached_manifest) {
                                (Some(files), _) if files.removed(&store).await? => {
                                    warn!(target: "lance::dataset::cleanup",
                                        version,
                                        fragment_id,
                                        error = %error,
                                        "Not protecting the managed blobs of a detached version's \
                                         fragment whose blob data files are gone"
                                    );
                                    Ok(false)
                                }
                                (_, Some(manifest)) => {
                                    Err(Error::io_source(Box::new(DetachedBlobScanError {
                                        version,
                                        fragment_id,
                                        manifest,
                                        source: error,
                                    })))
                                }
                                _ => Err(error),
                            }
                        }
                        Err(error) => Err(error),
                    }
                }
            })
            .buffer_unordered(MANAGED_FRAGMENT_SCAN_CONCURRENCY)
            .try_fold(false, |found, scanned| future::ready(Ok(found || scanned)))
            .await
    }
}
