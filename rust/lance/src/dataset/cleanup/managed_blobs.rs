// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Shared scans of managed blob references.

use super::{CleanupInspection, CleanupTask};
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

/// Compare physical keys using the adapter that reads or lists this path.
pub(in crate::dataset) async fn payload_key(
    store: &ObjectStore,
    path: &Path,
) -> Result<Option<String>> {
    if super::locations::is_local_scheme(store.scheme()) {
        return Ok(store
            .canonicalize_local_path(path)
            .await?
            .and_then(|p| p.into_os_string().into_string().ok()));
    }
    Ok(Some(store.object_key(path).into_owned()))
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
        // Bind the exact snapshot already read. Resolving a detached version
        // through its commit handler can finalize and delete its staging copy.
        let table = self
            .dataset
            .table_view()
            .open_manifest_at(manifest.clone(), location.clone())
            .await?;
        let snapshot = Dataset::from_table(table, self.dataset.session());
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
                let cell = {
                    let mut state = inspection.lock().unwrap();
                    let index_budget = self.payload_merge.memory_budget_bytes / 8;
                    let charge = size_of::<ManagedScanKey>()
                        + key.file.as_ref().len()
                        + key.data_dir.as_ref().len()
                        + key
                            .bases
                            .iter()
                            .map(|(_, path, _)| path.len() + size_of::<(u32, String, bool)>())
                            .sum::<usize>();
                    if let Some(cell) = state.managed_scans.get(&key) {
                        Some(cell.clone())
                    } else if state.managed_scans.len() < 4096
                        && state.cached_index_bytes + charge <= index_budget
                    {
                        state.cached_index_bytes += charge;
                        Some(state.managed_scans.entry(key).or_default().clone())
                    } else {
                        None
                    }
                };
                let version = dataset.manifest.version;
                let fragment_id = fragment.id();
                // Snapshot bindings can differ even for the same physical column.
                // Only reuse unresolved references, never another snapshot's verdict.
                let resolve = async |references: &ManagedReferences| -> Result<bool> {
                    let paths = crate::dataset::blob::managed_paths(
                        dataset,
                        self.dataset,
                        owner_base_ids,
                        references,
                        retained,
                    )
                    .await?;
                    let mut found = false;
                    let payloads = inspection.lock().unwrap().payloads.clone();
                    let mut payloads = payloads.lock().await;
                    for key in paths {
                        found = true;
                        if let Some(key) = key {
                            payloads.reference(key, retained).await?;
                        } else if retained && !payloads.unresolved_local_reference {
                            warn!(target: "lance::dataset::cleanup", version, fragment_id,
                                "Skipping .blob and .payload deletions because a retained local reference has no resolvable physical path");
                            payloads.unresolved_local_reference = true;
                        }
                    }
                    Ok(found)
                };
                let scan = async |cache: bool| -> Result<(Option<Vec<ManagedReferences>>, bool)> {
                    let _permit = self.managed_scan_permits.acquire().await.map_err(|e| {
                        Error::internal(format!("cleanup managed scan semaphore closed: {e}"))
                    })?;
                    let mut found = false;
                    let mut cached = cache.then(Vec::new);
                    let mut bytes = 0;
                    let mut batches = lance_table_runtime::blob::managed_column_reference_batches(
                        &fragment, &file, id,
                    )
                    .await?;
                    while let Some(batch) = batches.try_next().await? {
                        if batch.is_empty() {
                            continue;
                        }
                        found |= resolve(&batch).await?;
                        if let Some(refs) = &mut cached {
                            // Reserve against a shared ceiling while reads overlap,
                            // not once per active column.
                            let charge = size_of::<ManagedReferences>()
                                + batch.capacity() * size_of::<(Option<u32>, String)>()
                                + batch.iter().map(|(_, uri)| uri.capacity()).sum::<usize>();
                            let mut state = inspection.lock().unwrap();
                            if state.cached_reference_bytes + charge
                                <= self.payload_merge.memory_budget_bytes / 4
                            {
                                state.cached_reference_bytes += charge;
                                bytes += charge;
                                drop(state);
                                refs.push(batch);
                            } else {
                                state.cached_reference_bytes -= bytes;
                                cached = None;
                            }
                        }
                    }
                    Ok((cached, found))
                };
                let scanned = if let Some(cell) = cell {
                    let mut initialized = None;
                    let scanned = cell
                        .get_or_try_init(|| async {
                            let (cached, found) = scan(true).await?;
                            initialized = Some(found);
                            Ok::<_, Error>(cached)
                        })
                        .await;
                    if let Some(found) = initialized {
                        return Ok(found);
                    }
                    match scanned {
                        Ok(Some(batches)) => {
                            let _permit =
                                self.managed_scan_permits.acquire().await.map_err(|e| {
                                    Error::internal(format!(
                                        "cleanup managed scan semaphore closed: {e}"
                                    ))
                                })?;
                            let mut found = false;
                            for batch in batches {
                                found |= resolve(batch).await?;
                            }
                            return Ok(found);
                        }
                        Ok(None) => scan(false).await.map(|(_, found)| found),
                        Err(error) => Err(error),
                    }
                } else {
                    scan(false).await.map(|(_, found)| found)
                };
                match scanned {
                    Ok(found) => Ok(found),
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
