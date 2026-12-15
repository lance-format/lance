// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Shared scans of managed blob references.

use super::locations::remove_prefix;
use super::{CleanupInspection, CleanupTask, in_blob_deletion_scope};
use crate::Dataset;
use futures::{StreamExt, TryStreamExt, stream};
use lance_core::{Error, Result};
use lance_file::version::ConcreteFileVersion;
use lance_io::object_store::ObjectStore;
use lance_table::format::{Fragment, Manifest, is_detached_version};
use lance_table::io::commit::ManifestLocation;
use object_store::path::Path;
use std::fmt::Debug;
use std::future;
use std::sync::{Arc, Mutex};
use tracing::warn;

pub(super) type ManagedReferences = std::collections::HashSet<(Option<u32>, String)>;

// A store prefix can identify several endpoints. Keep the opened store alive
// so its address cannot be reused by another scan in this inspection.
#[derive(Clone, Debug)]
struct DescriptorStore(Arc<ObjectStore>);

impl PartialEq for DescriptorStore {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0.inner, &other.0.inner)
    }
}

impl Eq for DescriptorStore {}

impl std::hash::Hash for DescriptorStore {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        Arc::as_ptr(&self.0.inner).cast::<()>().hash(state);
    }
}

/// Physical descriptors are independent of row visibility and retention.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) struct ManagedScanKey {
    store: DescriptorStore,
    data_dir: Path,
    bases: Arc<[(u32, String, bool)]>,
    file: Path,
    base_id: Option<u32>,
    column: i32,
}

/// The data files of a fragment that hold its blob descriptors: every data file
/// holding a blob field, `None` for one in another base.
pub(super) struct BlobDescriptorFiles {
    data: Vec<Option<Path>>,
}

impl BlobDescriptorFiles {
    pub(super) fn new(dataset: &Dataset, fragment: &Fragment, blob_field_ids: &[i32]) -> Self {
        let data = fragment
            .referenced_lance_files()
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

/// Overlap column reads even for a single manifest without queuing all its scans.
/// The operation's shared permits bound active scans across manifests and branches.
const MANAGED_COLUMN_SCAN_CONCURRENCY: usize = 8;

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
        let field_ids = lance_table_runtime::blob::blob_leaf_paths(dataset.schema())
            .into_iter()
            .map(|(id, _)| id)
            .collect::<Vec<_>>();
        if field_ids.is_empty() {
            return Ok(false);
        }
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
        let table = dataset.table_view().to_table();
        let columns = table.get_fragments().into_iter().flat_map(|fragment| {
            let fragment = Arc::new(fragment);
            let mut columns = Vec::new();
            for file in fragment.metadata().referenced_lance_files() {
                for (slot, &id) in file.fields.iter().enumerate() {
                    if field_ids.contains(&id) {
                        columns.push((fragment.clone(), file.clone(), slot, id));
                    }
                }
            }
            columns
        });
        let bases = &Arc::from(bases.into_boxed_slice());
        let owner_base_ids = &owner_base_ids;
        let detached_manifest = &detached_manifest;
        let field_ids = &field_ids;
        stream::iter(columns)
            .map(|(fragment, file, slot, id)| async move {
                if !matches!(
                    file.file_version()?,
                    ConcreteFileVersion::V2_2 | ConcreteFileVersion::V2_3
                ) {
                    return Ok(false);
                }
                let column = file
                    .column_indices
                    .get(slot)
                    .copied()
                    .filter(|&index| index >= 0)
                    .ok_or_else(|| {
                        Error::invalid_input(format!(
                            "Missing physical column mapping for Blob field {id} in {}",
                            file.path
                        ))
                    })?;
                let (store, path) = dataset
                    .table_view()
                    .resolve_data_file_location(&file)
                    .await?;
                let key = ManagedScanKey {
                    store: DescriptorStore(store),
                    data_dir: dataset.data_dir(),
                    bases: Arc::clone(bases),
                    file: path,
                    base_id: file.base_id,
                    column,
                };
                let cell = inspection
                    .lock()
                    .unwrap()
                    .managed_scans
                    .entry(key)
                    .or_default()
                    .clone();
                let version = dataset.manifest.version;
                let fragment_id = fragment.id();
                let scanned = cell
                    .get_or_try_init(|| async {
                        // Duplicate waiters must not consume the scan budget.
                        let _permit = self.managed_scan_permits.acquire().await.map_err(|e| {
                            Error::internal(format!("cleanup managed scan semaphore closed: {e}"))
                        })?;
                        lance_table_runtime::blob::managed_column_references(&fragment, &file, id)
                            .await
                    })
                    .await;
                match scanned {
                    Ok(references) => {
                        // Resolve against the opened stores of this snapshot, never a
                        // previous caller's interpretation of the same base IDs.
                        let paths = crate::dataset::blob::managed_paths(
                            dataset,
                            self.dataset,
                            owner_base_ids,
                            references,
                            retained,
                        )
                        .await?;
                        let mut found = false;
                        let mut inspection = inspection.lock().unwrap();
                        for path in paths {
                            if !in_blob_deletion_scope(&self.dataset.table_state.base, &path) {
                                continue;
                            }
                            found = true;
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
                                inspection
                                    .verified_files
                                    .managed_blob_paths
                                    .insert(relative);
                            }
                        }
                        Ok(found)
                    }
                    // An expired descriptor can disappear during concurrent cleanup.
                    // Leave failed cells uninitialized so subsequent scans can retry.
                    Err(error) if !retained && error.is_not_found() => Ok(false),
                    Err(error) if error.is_not_found() => match detached_manifest {
                        Some(_)
                            if BlobDescriptorFiles::new(
                                dataset,
                                fragment.metadata(),
                                field_ids,
                            )
                            .removed(&dataset.table_state.object_store)
                            .await? =>
                        {
                            warn!(target: "lance::dataset::cleanup",
                                version,
                                fragment_id,
                                error = %error,
                                "Not protecting the managed blobs of a detached version's \
                                 fragment whose blob data files are gone"
                            );
                            Ok(false)
                        }
                        Some(manifest) => Err(Error::io_source(Box::new(DetachedBlobScanError {
                            version,
                            fragment_id,
                            manifest: manifest.clone(),
                            source: error,
                        }))),
                        _ => Err(error),
                    },
                    Err(error) => Err(error),
                }
            })
            .buffer_unordered(MANAGED_COLUMN_SCAN_CONCURRENCY)
            .try_fold(false, |found, scanned| future::ready(Ok(found || scanned)))
            .await
    }
}
