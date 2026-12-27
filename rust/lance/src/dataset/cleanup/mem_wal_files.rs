// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Garbage collection of SSTable data files under MemWAL directories.
//!
//! A MemWAL flushes each generation of a shard as a one-fragment dataset at
//! `<mem_wal_dir>/<shard>/<random>_gen_<g>/`. Compaction by reference adopts
//! its data file in place, through a base bound to the generation's `data/`
//! directory, or to the generation itself as a dataset root. Through a root
//! binding the table may also reference the generation's index segments.
//!
//! Once the shard's compaction watermark and the catch-up watermark of every
//! user index cover a generation, its `data/` subtree (data files and their
//! blob sidecar directories), its `_blobs/` subtree (Managed payloads) and its
//! `_indices/` subtree are owned by base-table cleanup: those files are
//! removed when no retained manifest references them, under the same age rule
//! as other unverified files. A generation of a MemWAL directory that is no
//! longer the current one is always covered.
//! Everything else in a generation directory, and the shard WAL and
//! manifests, stays with the MemWAL garbage collector.

use super::locations::{DataFileSink, is_local_scheme, remove_prefix};
use super::{
    BaseDataReferences, CleanupFile, CleanupFileKind, CleanupInspection, CleanupTask,
    ReferencedFiles,
};
use crate::dataset::mem_wal::compaction::is_mem_wal_base;
use crate::index::loading::load_all_indices;
use chrono::{DateTime, Utc};
use futures::stream::BoxStream;
use futures::{StreamExt, TryStreamExt, stream};
use lance_core::{Error, Result};
use lance_io::object_store::{ObjectStore, ObjectStoreRegistry, uri_to_url};
use lance_table::format::{BasePath, DataFile, IndexMetadata};
use lance_table::system_index::is_system_index;
use lance_table::system_index::mem_wal::{
    CompactedSsTable, MEM_WAL_INDEX_NAME, MemWalIndexDetails, is_mem_wal_dir_name,
    is_mem_wal_generation_root_base, load_mem_wal_index_details, mem_wal_dir_name,
};
use object_store::ObjectMeta;
use object_store::path::Path;
use std::collections::{HashMap, HashSet};
use std::future;
use std::sync::{Arc, Mutex};
use tracing::warn;
use uuid::Uuid;

/// Directory of a MemWAL generation that holds its data files.
const GENERATION_DATA_DIR: &str = "data";
/// Directory of a MemWAL generation that holds its Managed payloads.
const GENERATION_BLOBS_DIR: &str = "_blobs";
/// Directory of a MemWAL generation that holds its index segments.
const GENERATION_INDICES_DIR: &str = "_indices";

/// How a registered base relates to the MemWAL directories of the table.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum MemWalBase {
    /// Not a MemWAL base.
    Unrelated,
    /// A MemWAL data directory, relative to the table root.
    Dir(Path),
    /// Looks like a MemWAL base, but does not resolve under the table root.
    Unresolved,
}

/// Classify `base` by where its data directory lies, so references are
/// recorded whatever the base is named.
pub(super) fn classify_mem_wal_base(
    registry: Arc<ObjectStoreRegistry>,
    table_base: &Path,
    base: &BasePath,
) -> MemWalBase {
    let looks_like_mem_wal = is_mem_wal_base(base) || base.path.split('/').any(is_mem_wal_dir_name);
    // A generation bound at its root holds its data files under `data/`.
    let root_bound = is_mem_wal_generation_root_base(base);
    let relative = (!base.is_dataset_root || root_bound)
        .then(|| base.extract_path(registry).ok())
        .flatten()
        .and_then(|path| path.prefix_match(table_base).map(Path::from_iter))
        .map(|relative| {
            if root_bound {
                relative.join(GENERATION_DATA_DIR)
            } else {
                relative
            }
        });
    match relative {
        Some(relative)
            if relative
                .parts()
                .next()
                .is_some_and(|dir| is_mem_wal_dir_name(dir.as_ref())) =>
        {
            MemWalBase::Dir(relative)
        }
        _ if looks_like_mem_wal => MemWalBase::Unresolved,
        _ => MemWalBase::Unrelated,
    }
}

impl BaseDataReferences {
    /// The root of the MemWAL generation whose files base `base_id` binds,
    /// relative to the table root.
    pub(super) fn mem_wal_generation_root(&self, base_id: Option<u32>) -> Option<Path> {
        let data_dir = self.mem_wal_dirs.get(&base_id?)?;
        (data_dir.filename() == Some(GENERATION_DATA_DIR))
            .then(|| data_dir.parent())
            .flatten()
    }

    /// Record `file` if its base is a MemWAL data directory of this table.
    /// Returns whether it was recorded.
    pub(super) fn record_mem_wal_data_file(
        &self,
        referenced: &mut impl DataFileSink,
        file: &DataFile,
        listing_store: &ObjectStore,
    ) -> bool {
        let Some(directory) = file.base_id.and_then(|id| self.mem_wal_dirs.get(&id)) else {
            return false;
        };
        referenced.mem_wal_data_path(file.path_in(directory.clone(), listing_store));
        true
    }
}

/// Generations whose `data/` subtree base-table cleanup owns.
#[derive(Debug, Default)]
struct Coverage {
    /// The current MemWAL directory; every other one is retired.
    current_dir: Option<String>,
    compacted: HashMap<Uuid, u64>,
    /// Per user index, the generation its catch-up covers in each shard.
    catchup: Vec<HashMap<Uuid, u64>>,
}

impl Coverage {
    fn new(details: Option<&MemWalIndexDetails>, indices: &[IndexMetadata]) -> Self {
        let Some(details) = details else {
            return Self::default();
        };
        let by_shard = |generations: &[CompactedSsTable]| {
            generations
                .iter()
                .map(|sstable| (sstable.shard_id, sstable.generation))
                .collect::<HashMap<_, _>>()
        };
        let user_indices = indices
            .iter()
            .filter(|index| !is_system_index(index))
            .map(|index| index.name.as_str())
            .collect::<HashSet<_>>();
        let catchup = user_indices
            .into_iter()
            .map(|name| {
                // A missing entry means the index has not caught up.
                details
                    .index_catchup
                    .iter()
                    .find(|progress| progress.index_name == name)
                    .map(|progress| by_shard(progress.caught_up_generations.as_slice()))
                    .unwrap_or_default()
            })
            .collect();
        Self {
            current_dir: Some(mem_wal_dir_name(&details.dir_id)),
            compacted: by_shard(details.compacted_sstables.as_slice()),
            catchup,
        }
    }

    fn is_current(&self, dir: &str) -> bool {
        self.current_dir
            .as_deref()
            .is_some_and(|current| current.eq_ignore_ascii_case(dir))
    }

    fn covers(&self, dir: &str, shard: &Uuid, generation: u64) -> bool {
        if !self.is_current(dir) {
            return true;
        }
        let covered = |watermarks: &HashMap<Uuid, u64>| {
            watermarks
                .get(shard)
                .is_some_and(|&watermark| generation <= watermark)
        };
        covered(&self.compacted) && self.catchup.iter().all(covered)
    }
}

/// The generation of a `<random>_gen_<g>` directory.
fn generation_of(name: &str) -> Option<u64> {
    name.rsplit_once("_gen_")?.1.parse().ok()
}

/// The data file a listed object under a generation's `data/` directory
/// belongs to: itself for `<file>.lance`, or the owner of a blob sidecar
/// `<data_file_key>/<blob>.blob`. Any other object is kept.
fn owning_data_file(relative: &Path) -> Option<Path> {
    let parts = relative.parts().collect::<Vec<_>>();
    match (parts.as_slice(), relative.extension()) {
        ([_, _, _, data, _], Some("lance")) if data.as_ref() == GENERATION_DATA_DIR => {
            Some(relative.clone())
        }
        ([_, _, _, data, _, _], Some("blob")) if data.as_ref() == GENERATION_DATA_DIR => {
            let sidecar_dir = relative.parent()?;
            Path::parse(format!("{}.lance", sidecar_dir.as_ref())).ok()
        }
        _ => None,
    }
}

/// Whether `relative` is a blob sidecar of a generation's data file:
/// `<mem_wal_dir>/<shard>/<generation>/data/<file stem>/<blob id>.blob`.
pub fn is_generation_sidecar(relative: &Path) -> bool {
    relative.extension() == Some("blob")
        && relative
            .parts()
            .next()
            .is_some_and(|dir| is_mem_wal_dir_name(dir.as_ref()))
        && owning_data_file(relative).is_some()
}

/// Whether `relative` is a Managed payload of a generation:
/// `<mem_wal_dir>/<shard>/<generation>/_blobs/...`.
pub fn is_generation_payload(relative: &Path) -> bool {
    let parts = relative.parts().collect::<Vec<_>>();
    let [dir, _, _, blobs, rest @ ..] = parts.as_slice() else {
        return false;
    };
    if !is_mem_wal_dir_name(dir.as_ref()) || blobs.as_ref() != GENERATION_BLOBS_DIR {
        return false;
    }
    let payload = Path::from_iter(std::iter::once(blobs.clone()).chain(rest.iter().cloned()));
    match payload.extension() {
        Some("blob") => !rest.is_empty(),
        Some("payload") => {
            lance_core::utils::blob::validate_managed_payload_path(payload.as_ref(), Some(true))
                .is_ok()
        }
        _ => false,
    }
}

async fn list_names(store: &ObjectStore, dir: &Path) -> Result<Vec<String>> {
    match store.read_dir(dir.clone()).await {
        Ok(names) => Ok(names),
        Err(error) if error.is_not_found() => Ok(Vec::new()),
        Err(error) => Err(error),
    }
}

impl<'a> CleanupTask<'a> {
    /// The `data/` directories of the MemWAL generations whose files cleanup owns.
    pub(super) async fn mem_wal_generation_data_dirs(
        &self,
        inspection: &CleanupInspection,
    ) -> Result<Vec<Path>> {
        if inspection.skip_mem_wal_gc {
            warn!(target: "lance::dataset::cleanup",
                "Skipping MemWAL data garbage collection because a retained MemWAL base \
                 is outside the table root"
            );
            return Ok(Vec::new());
        }
        let indices = load_all_indices(self.dataset).await?;
        let details = match indices
            .iter()
            .find(|index| index.name == MEM_WAL_INDEX_NAME)
        {
            Some(index) => match load_mem_wal_index_details(index.clone()) {
                Ok(details) => Some(details),
                Err(error) => {
                    warn!(target: "lance::dataset::cleanup", error = %error,
                        "Skipping MemWAL data garbage collection because the MemWAL index \
                         cannot be read"
                    );
                    return Ok(Vec::new());
                }
            },
            None => None,
        };
        let coverage = Coverage::new(details.as_ref(), &indices);
        let mut dirs = coverage.current_dir.iter().cloned().collect::<Vec<_>>();
        // A retired directory whose bases were all removed from the current
        // manifest is still named by the versions that referenced them.
        for dir in self
            .registered_mem_wal_dirs()
            .into_iter()
            .chain(inspection.mem_wal_dir_names.iter().cloned())
        {
            if !dirs.iter().any(|known| known.eq_ignore_ascii_case(&dir)) {
                dirs.push(dir);
            }
        }

        let store = &self.dataset.table_state.object_store;
        let mut generation_dirs = Vec::new();
        for dir in dirs {
            let dir_path = self.dataset.table_state.base.clone().join(dir.as_str());
            if !self.is_own_directory(&dir_path).await? {
                continue;
            }
            let shards = list_names(store, &dir_path)
                .await?
                .into_iter()
                .filter_map(|name| Uuid::parse_str(&name).ok().map(|shard| (name, shard)));
            let (coverage, dir, dir_path) = (&coverage, dir.as_str(), &dir_path);
            let covered: Vec<Vec<Path>> = stream::iter(shards)
                .map(|(name, shard)| async move {
                    let shard_path = dir_path.clone().join(name.as_str());
                    Ok::<_, Error>(
                        list_names(store, &shard_path)
                            .await?
                            .into_iter()
                            .filter(|generation| {
                                generation_of(generation)
                                    .is_some_and(|g| coverage.covers(dir, &shard, g))
                            })
                            .map(|generation| {
                                shard_path
                                    .clone()
                                    .join(generation.as_str())
                                    .join(GENERATION_DATA_DIR)
                            })
                            .collect::<Vec<_>>(),
                    )
                })
                .buffer_unordered(store.io_parallelism().max(1))
                .try_collect()
                .await?;
            generation_dirs.extend(covered.into_iter().flatten());
        }
        Ok(generation_dirs)
    }

    /// Retired MemWAL directories that a registered MemWAL base still names.
    fn registered_mem_wal_dirs(&self) -> Vec<String> {
        self.dataset
            .manifest
            .base_paths
            .values()
            .filter_map(|base| self.mem_wal_dir_of(base))
            .collect()
    }

    /// The MemWAL directory under this table's root, in this table's store,
    /// that `base` names. A base of another table, such as a shallow clone's
    /// source, names none, so cleanup never lists or deletes its files.
    pub(super) fn mem_wal_dir_of(&self, base: &BasePath) -> Option<String> {
        if !is_mem_wal_base(base) {
            return None;
        }
        let registry = self.dataset.session.store_registry();
        let store = &self.dataset.table_state.object_store;
        let url = uri_to_url(&base.path).ok()?;
        let same_store = if is_local_scheme(store.scheme()) {
            is_local_scheme(url.scheme())
        } else {
            let params = self.dataset.store_params_for_base(Some(base));
            registry
                .calculate_object_store_prefix(&base.path, params.storage_options())
                .is_ok_and(|prefix| prefix == store.store_prefix)
        };
        if !same_store {
            return None;
        }
        match classify_mem_wal_base(registry, &self.dataset.table_state.base, base) {
            MemWalBase::Dir(relative) => {
                relative.parts().next().map(|dir| dir.as_ref().to_string())
            }
            _ => None,
        }
    }

    /// Whether `dir` is a physical child of the table root, so a local alias
    /// cannot widen what cleanup deletes.
    async fn is_own_directory(&self, dir: &Path) -> Result<bool> {
        let store = &self.dataset.table_state.object_store;
        if !is_local_scheme(store.scheme()) {
            return Ok(true);
        }
        let root = store
            .canonicalize_local_path(&self.dataset.table_state.base)
            .await?;
        let dir = store.canonicalize_local_path(dir).await?;
        Ok(matches!((root, dir), (Some(root), Some(dir)) if dir.parent() == Some(root.as_path())))
    }

    /// Old-enough payloads of each generation that owns one of
    /// `generation_data_dirs`, for the payload join to delete when no retained
    /// snapshot references them: Managed payloads under its `_blobs/`, and blob
    /// sidecars under its `data/` whose data file no retained manifest
    /// references. A rewrite in a Managed table turns sidecar descriptors into
    /// Managed references to the same objects, so a sidecar can outlive its
    /// data file.
    pub(super) fn mem_wal_payloads<'s>(
        &'s self,
        generation_data_dirs: &[Path],
        inspection: &'s CleanupInspection,
        verification_threshold: DateTime<Utc>,
        emptied_sidecar_dirs: Option<&'s Mutex<HashMap<Path, HashSet<Path>>>>,
    ) -> BoxStream<'s, Result<(CleanupFile, bool)>> {
        let store = &self.dataset.table_state.object_store;
        let unmodified_since = (!self.policy.delete_unverified).then_some(verification_threshold);
        let dirs = generation_data_dirs
            .iter()
            .filter_map(|dir| Some(dir.parent()?.join(GENERATION_BLOBS_DIR)))
            .chain(generation_data_dirs.iter().cloned())
            .collect::<Vec<_>>();
        stream::iter(dirs)
            .map(move |dir| {
                store
                    .read_dir_all(&dir, unmodified_since)
                    .map(move |result| match result {
                        Ok(meta) => Ok(Some(meta)),
                        Err(error) if error.is_not_found() => Ok(None),
                        Err(error) => Err(error),
                    })
            })
            .flatten()
            .try_filter_map(move |meta| {
                future::ready(Ok(meta.and_then(|meta| {
                    let relative = remove_prefix(&meta.location, &self.dataset.table_state.base);
                    let unverified = if is_generation_payload(&relative) {
                        true
                    } else if relative.extension() == Some("blob") {
                        let owner =
                            self.unreferenced_owner(&meta, inspection, verification_threshold)?;
                        // Listed before the payloads are deleted, so the
                        // directories the join empties can be pruned after.
                        if let Some(emptied) = emptied_sidecar_dirs
                            && let Some(sidecar_dir) = meta.location.parent()
                            && let Some(data_dir) = sidecar_dir.parent()
                        {
                            emptied
                                .lock()
                                .unwrap()
                                .entry(data_dir)
                                .or_default()
                                .insert(sidecar_dir);
                        }
                        !inspection
                            .verified_files
                            .mem_wal_data_paths
                            .contains(&owner)
                    } else {
                        return None;
                    };
                    Some((
                        CleanupFile {
                            path: meta.location,
                            kind: CleanupFileKind::Data,
                            unverified,
                            size_bytes: meta.size,
                        },
                        false,
                    ))
                })))
            })
            .boxed()
    }

    /// Unreferenced, old-enough data files under `generation_data_dirs`, and
    /// index segments of the generations owning them.
    /// Their sidecars go through the payload join (`mem_wal_payloads`).
    pub(super) fn mem_wal_candidates<'s>(
        &'s self,
        generation_data_dirs: Vec<Path>,
        inspection: &'s CleanupInspection,
        verification_threshold: DateTime<Utc>,
    ) -> BoxStream<'s, Result<CleanupFile>> {
        let store = &self.dataset.table_state.object_store;
        let unmodified_since = (!self.policy.delete_unverified).then_some(verification_threshold);
        let dirs = generation_data_dirs
            .iter()
            .filter_map(|dir| dir.parent())
            .map(|generation| generation.join(GENERATION_INDICES_DIR))
            .chain(generation_data_dirs.iter().cloned())
            .collect::<Vec<_>>();
        stream::iter(dirs)
            .map(move |dir| {
                store
                    .read_dir_all(&dir, unmodified_since)
                    .map(|result| match result {
                        Ok(meta) => Ok(Some(meta)),
                        // Gone once the MemWAL garbage collector removed the generation.
                        Err(error) if error.is_not_found() => Ok(None),
                        Err(error) => Err(error),
                    })
            })
            .flatten()
            .try_filter_map(move |meta| {
                future::ready(Ok(meta.and_then(|meta| {
                    self.mem_wal_candidate(meta, inspection, verification_threshold)
                })))
            })
            .boxed()
    }

    /// The data file owning `meta`, a file under a generation's `data/`, when
    /// no retained manifest references it and `meta` is old enough to delete.
    fn unreferenced_owner(
        &self,
        meta: &ObjectMeta,
        inspection: &CleanupInspection,
        verification_threshold: DateTime<Utc>,
    ) -> Option<Path> {
        let relative = remove_prefix(&meta.location, &self.dataset.table_state.base);
        let owner = owning_data_file(&relative)?;
        if inspection
            .referenced_files
            .mem_wal_data_paths
            .contains(&owner)
        {
            return None;
        }
        // Unlike files under `data/`, a reference from an expiring manifest
        // does not waive the age rule: the MemWAL may have read the file.
        if !self.policy.delete_unverified && meta.last_modified >= verification_threshold {
            return None;
        }
        Some(owner)
    }

    fn mem_wal_candidate(
        &self,
        meta: ObjectMeta,
        inspection: &CleanupInspection,
        verification_threshold: DateTime<Utc>,
    ) -> Option<CleanupFile> {
        let relative = remove_prefix(&meta.location, &self.dataset.table_state.base);
        let parts = relative.parts().collect::<Vec<_>>();
        if let [_, _, _, subtree, rest @ ..] = parts.as_slice()
            && subtree.as_ref() == GENERATION_INDICES_DIR
        {
            // An index segment is referenced by its directory's uuid.
            let referenced = |files: &ReferencedFiles| {
                rest.first()
                    .is_some_and(|uuid| files.index_uuids.contains(uuid.as_ref()))
            };
            if referenced(&inspection.referenced_files)
                || (!self.policy.delete_unverified && meta.last_modified >= verification_threshold)
            {
                return None;
            }
            let unverified = !referenced(&inspection.verified_files);
            return Some(CleanupFile {
                path: meta.location,
                kind: CleanupFileKind::Index,
                unverified,
                size_bytes: meta.size,
            });
        }
        // Sidecars go through the payload join (`mem_wal_payloads`): a Managed
        // descriptor can still name one after its data file is gone.
        if meta.location.extension() == Some("blob") {
            return None;
        }
        let owner = self.unreferenced_owner(&meta, inspection, verification_threshold)?;
        Some(CleanupFile {
            path: meta.location,
            kind: CleanupFileKind::Data,
            unverified: !inspection
                .verified_files
                .mem_wal_data_paths
                .contains(&owner),
            size_bytes: meta.size,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lance_table::system_index::mem_wal::IndexCatchupProgress;
    use rstest::rstest;

    fn path(path: &str) -> Path {
        Path::parse(path).unwrap()
    }

    #[rstest]
    #[case::data_file(
        "_mem_wal/s/a_gen_1/data/f.lance",
        Some("_mem_wal/s/a_gen_1/data/f.lance")
    )]
    #[case::sidecar(
        "_mem_wal/s/a_gen_1/data/f/0001.blob",
        Some("_mem_wal/s/a_gen_1/data/f.lance")
    )]
    #[case::nested_sidecar("_mem_wal/s/a_gen_1/data/f/x/0001.blob", None)]
    #[case::generation_manifest("_mem_wal/s/a_gen_1/_versions/1.manifest", None)]
    #[case::pk_index("_mem_wal/s/a_gen_1/_pk_index/page_data.lance", None)]
    #[case::bloom_filter("_mem_wal/s/a_gen_1/bloom_filter.bin", None)]
    #[case::other_in_data("_mem_wal/s/a_gen_1/data/notes.txt", None)]
    fn owning_data_file_maps_only_data_subtree(
        #[case] relative: &str,
        #[case] expected: Option<&str>,
    ) {
        assert_eq!(owning_data_file(&path(relative)), expected.map(path));
    }

    #[rstest]
    #[case::sidecar("_mem_wal/s/a_gen_1/data/f/0001.blob", true)]
    #[case::dynamic_dir_sidecar("_0a1b2c3d_mem_wal/s/a_gen_1/data/f/0001.blob", true)]
    #[case::root_sidecar("data/f/0001.blob", false)]
    #[case::generation_payload("_mem_wal/s/a_gen_1/_blobs/0001.blob", false)]
    #[case::nested("_mem_wal/s/a_gen_1/data/f/x/0001.blob", false)]
    #[case::data_file("_mem_wal/s/a_gen_1/data/f.lance", false)]
    fn generation_sidecars(#[case] relative: &str, #[case] expected: bool) {
        assert_eq!(is_generation_sidecar(&path(relative)), expected);
    }

    #[rstest]
    #[case("a1b2c3d4_gen_7", Some(7))]
    #[case("a1b2c3d4_gen_x", None)]
    #[case("wal", None)]
    #[case("manifest", None)]
    fn generation_names(#[case] name: &str, #[case] expected: Option<u64>) {
        assert_eq!(generation_of(name), expected);
    }

    fn user_index(name: &str) -> IndexMetadata {
        IndexMetadata {
            uuid: Uuid::new_v4(),
            name: name.to_string(),
            fields: vec![0],
            covering_fields: vec![],
            dataset_version: 1,
            fragment_bitmap: None,
            index_details: None,
            index_version: 0,
            created_at: None,
            base_id: None,
            files: None,
            clustering_id: None,
            metadata: Default::default(),
            local_fragment_aliases: Default::default(),
            minor_version: 0,
        }
    }

    #[test]
    fn coverage_requires_both_watermarks() {
        let shard = Uuid::new_v4();
        let details = MemWalIndexDetails {
            dir_id: "a1b2c3d4".to_string(),
            compacted_sstables: vec![CompactedSsTable::new(shard, 5)],
            index_catchup: vec![IndexCatchupProgress::new(
                "caught_up".to_string(),
                vec![CompactedSsTable::new(shard, 3)],
            )],
            ..Default::default()
        };
        let current = mem_wal_dir_name("a1b2c3d4");

        let no_user_indices = Coverage::new(Some(&details), &[]);
        assert!(no_user_indices.covers(&current, &shard, 5));
        assert!(!no_user_indices.covers(&current, &shard, 6));
        assert!(!no_user_indices.covers(&current, &Uuid::new_v4(), 1));

        let caught_up = Coverage::new(Some(&details), &[user_index("caught_up")]);
        assert!(caught_up.covers(&current, &shard, 3));
        assert!(!caught_up.covers(&current, &shard, 4));

        // An index with no catch-up entry covers nothing.
        let missing = Coverage::new(
            Some(&details),
            &[user_index("caught_up"), user_index("missing")],
        );
        assert!(!missing.covers(&current, &shard, 1));

        // A retired MemWAL directory is covered entirely.
        assert!(missing.covers(&mem_wal_dir_name("deadbeef"), &shard, 100));
        assert!(missing.covers(&mem_wal_dir_name(""), &shard, 100));
        // Without a MemWAL, every directory is retired.
        assert!(Coverage::new(None, &[]).covers(&current, &shard, 100));
    }
}
