// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Storage locations and physical identity of local base paths.

use super::mem_wal_files::{MemWalBase, classify_mem_wal_base};
use super::{
    BaseDataReferences, CleanupInspection, CleanupTask, LocalExternalData, ReferencedFiles,
};
use crate::dataset::blob::data_file_key_from_path;
use crate::dataset::refs::normalize_branch;
use futures::{StreamExt, TryStreamExt, stream};
use lance_core::{Error, Result};
use lance_io::object_store::{ObjectStore, ObjectStoreRegistry, uri_to_url};
use lance_table::format::{BasePath, DataFile, Fragment, Manifest};
use object_store::path::Path;
use roaring::RoaringBitmap;
use std::collections::{BTreeSet, HashMap, HashSet};
#[cfg(unix)]
use std::os::unix::fs::MetadataExt;
use std::path::PathBuf;
use std::sync::Arc;
use tracing::warn;

pub(super) fn remove_prefix(path: &Path, prefix: &Path) -> Path {
    let relative_parts = path.prefix_match(prefix);
    if relative_parts.is_none() {
        return path.clone();
    }
    Path::from_iter(relative_parts.unwrap())
}

pub(in crate::dataset) fn is_local_scheme(scheme: &str) -> bool {
    matches!(
        scheme,
        "file" | "file-object-store" | "file+uring" | "file+direct"
    )
}

pub(super) fn relative_local_data_path(
    owner: &std::path::Path,
    path: &std::path::Path,
) -> Result<Option<Path>> {
    // Check the native path before converting to an object key, which does not
    // carry a UNC server name.
    if !path.starts_with(owner) {
        return Ok(None);
    }
    let owner = Path::from_absolute_path(owner)?;
    let path = Path::from_absolute_path(path)?;
    let parts = path.prefix_match(&owner).ok_or_else(|| {
        Error::internal(format!(
            "Cannot map canonical local path {path} under {owner}"
        ))
    })?;
    Ok(Some(Path::from_iter(
        std::iter::once("data".into()).chain(parts),
    )))
}

/// Whether `uri` may refer to `base`.
/// Unknown locations match so cleanup does not delete live files.
pub(super) fn may_be_same_location(
    registry: &ObjectStoreRegistry,
    store: &ObjectStore,
    storage_options: Option<&HashMap<String, String>>,
    uri: &str,
    base: &Path,
) -> bool {
    let Ok(url) = uri_to_url(uri) else {
        return true;
    };
    let Some(provider) = registry.get_provider(url.scheme()) else {
        return true;
    };
    let Ok(path) = provider.extract_path(&url) else {
        return true;
    };
    // The prefix includes the base's storage options, including the Azure account.
    let same_store = match registry.calculate_object_store_prefix(uri, storage_options) {
        Ok(prefix) => {
            crate::dataset::blob::may_be_same_store(registry, store, url.scheme(), &prefix)
        }
        Err(_) => true,
    };
    if !same_store {
        return false;
    }
    if !is_local_scheme(store.scheme()) || !is_local_scheme(url.scheme()) {
        return path == *base;
    }
    if path == *base {
        return true;
    }
    let local = object_store::local::LocalFileSystem::new();
    let identify = |path: &Path| {
        local
            .path_to_filesystem(path)
            .ok()
            .and_then(|path| directory_identity(&path))
    };
    identify(&path)
        .zip(identify(base))
        .is_none_or(|(path, base)| path == base)
}

#[cfg(unix)]
fn directory_identity(path: &std::path::Path) -> Option<(u64, u64)> {
    let metadata = std::fs::metadata(path).ok()?;
    Some((metadata.dev(), metadata.ino()))
}

// Stable std exposes a file identity only on unix, so the canonical path stands in.
#[cfg(not(unix))]
fn directory_identity(path: &std::path::Path) -> Option<std::path::PathBuf> {
    std::fs::canonicalize(path).ok()
}

/// Where [`BaseDataReferences::record_data_file`] records the paths a data file keeps.
pub(super) trait DataFileSink {
    fn data_path(&mut self, path: Path, size: u64);
    fn sidecar_owner(&mut self, path: Path);
    fn mem_wal_data_path(&mut self, path: Path);
}

impl DataFileSink for ReferencedFiles {
    fn data_path(&mut self, path: Path, size: u64) {
        let known = self.data_paths.entry(path).or_default();
        *known = (*known).max(size);
    }

    fn sidecar_owner(&mut self, path: Path) {
        self.sidecar_owners.insert(path);
    }

    fn mem_wal_data_path(&mut self, path: Path) {
        self.mem_wal_data_paths.insert(path);
    }
}

impl BaseDataReferences {
    pub(super) fn record_data_file(
        &self,
        referenced: &mut impl DataFileSink,
        file: &DataFile,
        directory: &Path,
        listing_store: &ObjectStore,
    ) -> Result<()> {
        let file_store = file
            .base_id
            .and_then(|id| self.bases_with_different_path_encoding.get(&id));
        let path_in_listing = |name: &str| {
            let Some(file_store) = file_store else {
                return Ok(DataFile::resolve_path(
                    directory.clone(),
                    name,
                    listing_store,
                ));
            };
            // Two storage configurations can address the same bucket through
            // different adapters. Match the listing's spelling of the file's key.
            let relative = DataFile::resolve_path(Path::ROOT, name, file_store);
            let relative = if listing_store.uses_opendal_path_encoding() {
                Path::from(relative.as_ref())
            } else {
                Path::from_url_path(relative)?
            };
            let mut path = directory.clone();
            path.extend(relative.parts());
            Ok::<_, Error>(path)
        };
        let path = path_in_listing(&file.path)?;
        let size = file.file_size_bytes.get().map_or(0, |n| n.get());
        referenced.data_path(path, size);
        if file.path.contains('/') {
            // Sidecars use the data file's basename under the base data
            // directory, including when the Lance file is in a subdirectory.
            let stem = data_file_key_from_path(&file.path);
            referenced.sidecar_owner(path_in_listing(&format!("{stem}.lance"))?);
        }
        Ok(())
    }
}

impl ReferencedFiles {
    pub(super) fn sidecar_directories(&self, base: &Path) -> Result<HashSet<Path>> {
        self.data_paths
            .keys()
            .chain(&self.sidecar_owners)
            .filter_map(|path| path.as_ref().strip_suffix(".lance"))
            .map(|path| Ok(Path::parse(format!("{base}/{path}"))?))
            .collect()
    }
}

impl<'a> CleanupTask<'a> {
    /// Locate data referenced through registered bases within the primary listing.
    /// A foreign base must not verify an identically named primary-store object.
    pub(super) async fn base_data_references(
        &self,
        manifest: &Arc<Manifest>,
        retained: bool,
    ) -> Result<BaseDataReferences> {
        let registry = self.dataset.session.store_registry();
        let store = &self.dataset.table_state.object_store;
        let primary_data_dir = self.dataset.data_dir();
        let mut references = BaseDataReferences::default();
        if manifest.base_paths.is_empty() {
            return Ok(references);
        }
        let data_files = || {
            manifest
                .fragments
                .iter()
                .flat_map(Fragment::referenced_lance_files)
        };
        let local_owner = is_local_scheme(store.scheme());
        let used_bases: RoaringBitmap = if local_owner {
            data_files().filter_map(|file| file.base_id).collect()
        } else {
            RoaringBitmap::new()
        };
        let bases_with_nested_paths: RoaringBitmap = data_files()
            .filter(|file| file.path.contains('/'))
            .filter_map(|file| file.base_id)
            .collect();
        let snapshot = self
            .dataset
            .table_view()
            .with_manifest_view(Arc::clone(manifest));
        let mut external_local_dirs = HashMap::new();
        for (&id, base) in &manifest.base_paths {
            match classify_mem_wal_base(registry.clone(), &self.dataset.table_state.base, base) {
                MemWalBase::Dir(dir) => {
                    references.mem_wal_dirs.insert(id, dir);
                    references
                        .mem_wal_dir_names
                        .extend(self.mem_wal_dir_of(base));
                }
                MemWalBase::Unresolved => references.skip_mem_wal_gc |= retained,
                MemWalBase::Unrelated => {}
            }
            if local_owner && !used_bases.contains(id) {
                continue;
            }
            let Ok(url) = uri_to_url(&base.path) else {
                references.skip_local_data_gc |= local_owner && retained;
                continue;
            };
            let local = local_owner && is_local_scheme(url.scheme());
            let Some(path) = registry
                .get_provider(url.scheme())
                .and_then(|provider| provider.extract_path(&url).ok())
            else {
                references.skip_local_data_gc |= local && retained;
                continue;
            };
            let data_dir = if base.is_dataset_root {
                path.join("data")
            } else {
                path
            };
            if local {
                let Some(owner) = self
                    .canonical_local_data_dir
                    .get_or_try_init(|| store.canonicalize_local_path(&primary_data_dir))
                    .await?
                else {
                    references.skip_local_data_gc |= retained;
                    continue;
                };
                // An older or branch manifest can assign this ID to a different directory.
                let base_store = snapshot.object_store(Some(id)).await?;
                let Some(directory) = base_store.canonicalize_local_path(&data_dir).await? else {
                    references.skip_local_data_gc |= retained;
                    continue;
                };
                if let Some(relative) = relative_local_data_path(owner, &directory)? {
                    references.directories.insert(id, relative);
                } else if retained {
                    external_local_dirs.insert(
                        id,
                        (
                            (base.path.clone(), id),
                            data_dir,
                            LocalExternalData {
                                store: base_store,
                                paths: HashSet::new(),
                                sidecar_dirs: HashSet::new(),
                            },
                        ),
                    );
                }
            } else {
                let params = self.dataset.store_params_for_base(Some(base));
                let prefix = registry
                    .calculate_object_store_prefix(&base.path, params.storage_options())
                    .ok();
                let may_share_store = prefix.as_ref() == Some(&store.store_prefix)
                    || (retained
                        && prefix.as_ref().is_none_or(|prefix| {
                            crate::dataset::blob::may_be_same_store(
                                &registry,
                                store,
                                url.scheme(),
                                prefix,
                            )
                        }));
                if let Some(parts) = may_share_store
                    .then(|| data_dir.prefix_match(&primary_data_dir))
                    .flatten()
                {
                    let relative = Path::from_iter(std::iter::once("data".into()).chain(parts));
                    references.directories.insert(id, relative);
                    if bases_with_nested_paths.contains(id) {
                        let base_store = snapshot.object_store(Some(id)).await?;
                        if base_store.uses_opendal_path_encoding()
                            != store.uses_opendal_path_encoding()
                        {
                            references
                                .bases_with_different_path_encoding
                                .insert(id, base_store);
                        }
                    }
                }
            }
        }

        if !external_local_dirs.is_empty() {
            // Defer physical identity checks until local data becomes a
            // deletion candidate. Deduplicate the paths across snapshots.
            for file in data_files() {
                if let Some((_, directory, files)) =
                    file.base_id.and_then(|id| external_local_dirs.get_mut(&id))
                {
                    files
                        .paths
                        .insert(file.path_in(directory.clone(), &files.store));
                    files
                        .sidecar_dirs
                        .insert(directory.clone().join(data_file_key_from_path(&file.path)));
                }
            }
            references.local_external_data.extend(
                external_local_dirs
                    .into_values()
                    .map(|(binding, _, files)| (binding, files)),
            );
        }
        Ok(references)
    }

    pub(super) async fn load_local_data_references(
        &self,
        inspection: &CleanupInspection,
        canonical_dir: &std::path::Path,
    ) -> Result<Option<HashSet<PathBuf>>> {
        let store = &self.dataset.table_state.object_store;
        let base = &self.dataset.table_state.base;
        let full_paths = inspection
            .referenced_files
            .data_paths
            .keys()
            .map(|path| {
                (
                    Arc::clone(store),
                    Path::from_iter(base.parts().chain(path.parts())),
                    false,
                )
            })
            .chain(inspection.local_external_data.values().flat_map(|data| {
                data.paths
                    .iter()
                    .map(|path| (Arc::clone(&data.store), path.clone(), true))
            }))
            .collect::<Vec<_>>();
        let mut paths = stream::iter(full_paths)
            .map(|(store, path, external)| async move {
                let physical_path = store.canonicalize_local_path(&path).await?;
                Ok::<_, Error>((physical_path, external))
            })
            .buffer_unordered(store.io_parallelism().max(1));
        let mut retained = HashSet::new();
        while let Some((physical_path, external)) = paths.try_next().await? {
            if let Some(path) = physical_path {
                if path.starts_with(canonical_dir) {
                    retained.insert(path);
                }
            } else if external {
                // Without this base's actual file location, it may alias a candidate.
                warn!(target: "lance::dataset::cleanup",
                    "Skipping local data garbage collection because an external file is unresolved"
                );
                return Ok(None);
            }
        }
        Ok(Some(retained))
    }

    pub(super) async fn load_local_sidecar_references(
        &self,
        inspection: &CleanupInspection,
        canonical_dir: &std::path::Path,
    ) -> Result<HashSet<PathBuf>> {
        let store = &self.dataset.table_state.object_store;
        let primary_dirs = inspection
            .referenced_files
            .sidecar_directories(&self.dataset.table_state.base)?;
        let directories = primary_dirs
            .into_iter()
            .map(|path| (Arc::clone(store), path))
            .chain(inspection.local_external_data.values().flat_map(|data| {
                data.sidecar_dirs
                    .iter()
                    .cloned()
                    .map(|path| (Arc::clone(&data.store), path))
            }))
            .collect::<Vec<_>>();
        let mut paths = stream::iter(directories)
            .map(|(store, path)| async move { store.canonicalize_local_path(&path).await })
            .buffer_unordered(store.io_parallelism().max(1));
        let mut retained = HashSet::new();
        while let Some(path) = paths.try_next().await? {
            // A retained file doesn't necessarily have any sidecars.
            if let Some(path) = path.filter(|path| path.starts_with(canonical_dir)) {
                retained.insert(path);
            }
        }
        Ok(retained)
    }

    /// Bases that may reference files owned by this dataset.
    ///
    /// Use branch lineage for inherited roots, excluding bases copied
    /// unchanged. Fall back to location checks for other bases.
    pub(super) fn parent_base_ids(&self, manifest: &Manifest) -> BTreeSet<Option<u32>> {
        let own = &self.dataset.manifest;
        // A source on main may be recorded as `main`, as the Java binding does.
        let branch = normalize_branch(own.branch.as_deref());
        let registry = self.dataset.session.store_registry();
        let names_this_dataset = |base: &BasePath| {
            // A registration can take the id and path of a branch's root, so
            // only a base listed here unchanged was copied from this dataset.
            let by_lineage = base.is_dataset_root
                && normalize_branch(base.name.as_deref()) == branch
                && own.base_paths.get(&base.id) != Some(base);
            // `base_<id>.account_name` overrides the dataset account.
            let base_params = self.dataset.store_params_for_base(Some(base));
            by_lineage
                || may_be_same_location(
                    &registry,
                    &self.dataset.table_state.object_store,
                    base_params.storage_options(),
                    &base.path,
                    &self.dataset.table_state.base,
                )
        };
        let own_root = (manifest.branch == own.branch).then_some(None);
        manifest
            .base_paths
            .values()
            .filter(|base| names_this_dataset(base))
            .map(|base| Some(base.id))
            .chain(own_root)
            .collect()
    }
}
