// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashMap;
use std::sync::Arc;

use lance_io::storage::Path;
use lance_io::storage::Storage;
use lance_table::format::{DataFile, Fragment};

use crate::blob::BlobPayloadInventory;
use crate::write::{TargetBaseInfo, cleanup_data_files, cleanup_data_fragments};

/// A storage object or directory written by one commit call, identified by the
/// base that holds it together with its complete object key.
///
/// `base_id` is `None` for the dataset root and `Some(id)` for a registered
/// additional base. Recording the base is what keeps a failed commit from
/// reclaiming a same-named object on the wrong base (or through the wrong
/// object store): every reclamation resolves the store from `base_id` instead
/// of assuming the dataset root.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BaseArtifactPath {
    pub base_id: Option<u32>,
    pub path: Path,
}

impl BaseArtifactPath {
    /// An artifact under the dataset root (primary object store and base).
    pub fn root(path: Path) -> Self {
        Self {
            base_id: None,
            path,
        }
    }

    /// An artifact under a registered additional base.
    pub fn on_base(base_id: u32, path: Path) -> Self {
        Self {
            base_id: Some(base_id),
            path,
        }
    }

    /// Whether this artifact belongs to the dataset root.
    pub fn is_root(&self) -> bool {
        self.base_id.is_none()
    }
}

/// Resolved store and root directory for one artifact base.
pub type ArtifactBaseTargets = HashMap<u32, (Arc<Storage>, Path)>;

/// Uncommitted storage artifacts attached to a commit attempt.
///
/// Reclaimed best-effort only when publication is confirmed
/// `ManifestPublication::NotPublished`; ambiguous failures and timeouts leave
/// every artifact untouched.
///
/// Base-scoped entries (`written_group_objects`, `base_minted_index_dirs`) are
/// only reclaimed when the caller can resolve their base store; see
/// [`CommitArtifacts::reclaim_with_base_targets`]. The legacy
/// [`CommitArtifacts::reclaim`] entry point reclaims root artifacts and leaves
/// base-scoped entries for the per-base GC rather than deleting through the
/// root store.
#[derive(Default, Clone)]
pub struct CommitArtifacts {
    pub data_fragments: Vec<Fragment>,
    pub data_files: Vec<DataFile>,
    pub target_bases: Option<Vec<TargetBaseInfo>>,
    pub blob_payloads: Option<BlobPayloadInventory>,
    pub deletion_files: Vec<String>,
    /// Index directories minted under the dataset root. Paths are complete
    /// object keys valid in the root store.
    pub minted_index_dirs: Vec<Path>,
    /// Index directories minted on registered bases (including the root when
    /// recorded through [`Self::push_minted_index_dir_on_base`]).
    pub base_minted_index_dirs: Vec<BaseArtifactPath>,
    /// Column-group manifest objects written by this commit attempt that did
    /// not exist before the attempt wrote them.
    pub written_group_objects: Vec<BaseArtifactPath>,
    pub reclaim_minted_index_dirs: bool,
}

impl std::fmt::Debug for CommitArtifacts {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CommitArtifacts")
            .field("data_fragments", &self.data_fragments.len())
            .field("data_files", &self.data_files.len())
            .field("target_bases", &self.target_bases.as_ref().map(|b| b.len()))
            .field("has_blob_payloads", &self.blob_payloads.is_some())
            .field("deletion_files", &self.deletion_files)
            .field("minted_index_dirs", &self.minted_index_dirs)
            .field("base_minted_index_dirs", &self.base_minted_index_dirs)
            .field("written_group_objects", &self.written_group_objects)
            .field("reclaim_minted_index_dirs", &self.reclaim_minted_index_dirs)
            .finish()
    }
}

impl CommitArtifacts {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_data_fragments(mut self, fragments: Vec<Fragment>) -> Self {
        self.data_fragments = fragments;
        self
    }

    pub fn with_data_files(mut self, files: Vec<DataFile>) -> Self {
        self.data_files = files;
        self
    }

    pub fn with_target_bases(mut self, target_bases: Option<Vec<TargetBaseInfo>>) -> Self {
        self.target_bases = target_bases;
        self
    }

    pub fn with_blob_payloads(mut self, blob_payloads: Option<BlobPayloadInventory>) -> Self {
        self.blob_payloads = blob_payloads;
        self
    }

    pub fn with_deletion_files(mut self, deletion_files: Vec<String>) -> Self {
        self.deletion_files = deletion_files;
        self
    }

    pub fn with_minted_index_dirs(mut self, dirs: Vec<Path>) -> Self {
        self.minted_index_dirs = dirs;
        self
    }

    pub fn push_minted_index_dir(&mut self, dir: Path) {
        self.minted_index_dirs.push(dir);
    }

    pub fn with_base_minted_index_dirs(mut self, dirs: Vec<BaseArtifactPath>) -> Self {
        self.base_minted_index_dirs = dirs;
        self
    }

    pub fn push_minted_index_dir_on_base(&mut self, artifact: BaseArtifactPath) {
        self.base_minted_index_dirs.push(artifact);
    }

    pub fn with_written_group_objects(mut self, objects: Vec<BaseArtifactPath>) -> Self {
        self.written_group_objects = objects;
        self
    }

    pub fn push_written_group_object(&mut self, artifact: BaseArtifactPath) {
        self.written_group_objects.push(artifact);
    }

    pub fn with_reclaim_minted_index_dirs(mut self, reclaim: bool) -> Self {
        self.reclaim_minted_index_dirs = reclaim;
        self
    }

    pub fn is_empty(&self) -> bool {
        self.data_fragments.is_empty()
            && self.data_files.is_empty()
            && self.blob_payloads.as_ref().is_none_or(|b| b.is_empty())
            && self.deletion_files.is_empty()
            && self.minted_index_dirs.is_empty()
            && self.base_minted_index_dirs.is_empty()
            && self.written_group_objects.is_empty()
            && !self.reclaim_minted_index_dirs
    }

    /// Merge the artifacts owned by `other` into `self`.
    pub fn extend(&mut self, other: Self) {
        self.data_fragments.extend(other.data_fragments);
        self.data_files.extend(other.data_files);
        if let Some(other_bases) = other.target_bases {
            match &mut self.target_bases {
                Some(bases) => {
                    for base in other_bases {
                        if !bases
                            .iter()
                            .any(|existing| existing.base_id == base.base_id)
                        {
                            bases.push(base);
                        }
                    }
                }
                None => self.target_bases = Some(other_bases),
            }
        }
        if let Some(other_blobs) = other.blob_payloads
            && !other_blobs.is_empty()
        {
            match &self.blob_payloads {
                Some(existing) => existing.extend_from(&other_blobs),
                None => {
                    let combined = BlobPayloadInventory::default();
                    combined.extend_from(&other_blobs);
                    self.blob_payloads = Some(combined);
                }
            }
        }
        self.deletion_files.extend(other.deletion_files);
        self.minted_index_dirs.extend(other.minted_index_dirs);
        for dir in other.base_minted_index_dirs {
            if !self.base_minted_index_dirs.contains(&dir) {
                self.base_minted_index_dirs.push(dir);
            }
        }
        for object in other.written_group_objects {
            if !self.written_group_objects.contains(&object) {
                self.written_group_objects.push(object);
            }
        }
        self.reclaim_minted_index_dirs |= other.reclaim_minted_index_dirs;
    }

    /// Best-effort deletion of all owned uncommitted artifacts.
    ///
    /// Callers must only invoke this before attempting publication or after
    /// publication is confirmed `ManifestPublication::NotPublished`.
    ///
    /// Artifacts recorded for an additional base are left for the per-base GC:
    /// without that base's object store, deleting through the root store could
    /// miss the object or remove a same-key object on the wrong base. Use
    /// [`Self::reclaim_with_base_targets`] when the base bindings are known.
    pub async fn reclaim(self, storage: &Storage, base_path: &Path) {
        let base_scoped: Vec<BaseArtifactPath> = self
            .base_minted_index_dirs
            .iter()
            .chain(self.written_group_objects.iter())
            .filter(|artifact| !artifact.is_root())
            .cloned()
            .collect();
        if !base_scoped.is_empty() {
            log::warn!(
                "Leaving {} uncommitted base-scoped artifacts for per-base GC because no base store bindings were supplied: {:?}",
                base_scoped.len(),
                base_scoped
            );
        }
        let root_only = Self {
            base_minted_index_dirs: self
                .base_minted_index_dirs
                .iter()
                .filter(|artifact| artifact.is_root())
                .cloned()
                .collect(),
            written_group_objects: self
                .written_group_objects
                .iter()
                .filter(|artifact| artifact.is_root())
                .cloned()
                .collect(),
            ..self
        };
        root_only
            .reclaim_with_base_targets(storage, base_path, &ArtifactBaseTargets::new())
            .await;
    }

    /// Best-effort deletion of all owned uncommitted artifacts, resolving each
    /// artifact's object store from its base id.
    ///
    /// `base_targets` maps registered base ids to their authorized store and
    /// root directory. An artifact whose base cannot be resolved is left for
    /// the per-base GC instead of being deleted through the root store; a
    /// missing target is never treated as "root".
    ///
    /// Callers must only invoke this after publication is confirmed
    /// `ManifestPublication::NotPublished`. Root artifacts still use
    /// `storage`/`base_path` when `base_targets` does not name them.
    pub async fn reclaim_with_base_targets(
        self,
        storage: &Storage,
        base_path: &Path,
        base_targets: &ArtifactBaseTargets,
    ) {
        if !self.data_fragments.is_empty() {
            cleanup_data_fragments(
                storage,
                base_path,
                self.target_bases.as_deref(),
                &self.data_fragments,
            )
            .await;
        }
        if !self.data_files.is_empty() {
            cleanup_data_files(
                storage,
                base_path,
                self.target_bases.as_deref(),
                &self.data_files,
            )
            .await;
        }
        if let Some(payloads) = self.blob_payloads {
            payloads.delete_all().await;
        }
        for rel_path in self.deletion_files {
            let full_path = rel_path
                .split('/')
                .filter(|seg| !seg.is_empty())
                .fold(base_path.clone(), |acc, seg| acc.join(seg));
            if let Err(error) = storage.delete(&full_path).await
                && !matches!(error, lance_io::storage::Error::NotFound { .. })
            {
                log::warn!(
                    "Failed to remove uncommitted deletion file '{}': {error}",
                    full_path
                );
            }
        }
        for directory in self.minted_index_dirs {
            // Only root index directories are reclaimed through the root store;
            // the legacy field has no base, and a directory outside the root
            // `_indices` namespace belongs to another caller's base.
            let root_indices = base_path.clone().join("_indices");
            if !directory.as_ref().starts_with(root_indices.as_ref()) {
                log::warn!(
                    "Leaving uncommitted index directory '{directory}' for per-base GC: its path is outside the dataset root index namespace"
                );
                continue;
            }
            if let Err(error) = storage.remove_dir_all(directory.clone()).await
                && !matches!(error, lance_io::storage::Error::NotFound { .. })
            {
                log::warn!("Failed to remove uncommitted index directory '{directory}': {error}");
            }
        }
        for artifact in self.base_minted_index_dirs {
            let Some((store, _)) =
                resolve_artifact_base(&artifact, storage, base_path, base_targets)
            else {
                log::warn!(
                    "Leaving uncommitted index directory '{}' on base {:?} for per-base GC: base store binding is unavailable",
                    artifact.path,
                    artifact.base_id
                );
                continue;
            };
            if let Err(error) = store.remove_dir_all(artifact.path.clone()).await
                && !matches!(error, lance_io::storage::Error::NotFound { .. })
            {
                log::warn!(
                    "Failed to remove uncommitted index directory '{}' on base {:?}: {error}",
                    artifact.path,
                    artifact.base_id
                );
            }
        }
        for artifact in self.written_group_objects {
            let Some((store, _)) =
                resolve_artifact_base(&artifact, storage, base_path, base_targets)
            else {
                log::warn!(
                    "Leaving uncommitted column-group object '{}' on base {:?} for per-base GC: base store binding is unavailable",
                    artifact.path,
                    artifact.base_id
                );
                continue;
            };
            if let Err(error) = store.delete(&artifact.path).await
                && !matches!(error, lance_io::storage::Error::NotFound { .. })
            {
                log::warn!(
                    "Failed to remove uncommitted column-group object '{}' on base {:?}: {error}",
                    artifact.path,
                    artifact.base_id
                );
            }
        }
    }
}

/// Resolve the authorized store and root directory that hold `artifact`.
///
/// Root artifacts use the supplied root store/base. Base-scoped artifacts must
/// resolve through `base_targets`; falling back to the root store would either
/// miss the object or touch a same-key object on the wrong base, so an unknown
/// base returns `None` and the artifact is left for GC.
fn resolve_artifact_base<'a>(
    artifact: &BaseArtifactPath,
    storage: &'a Storage,
    base_path: &'a Path,
    base_targets: &'a ArtifactBaseTargets,
) -> Option<(&'a Storage, &'a Path)> {
    match artifact.base_id {
        None => Some((storage, base_path)),
        Some(base_id) => base_targets
            .get(&base_id)
            .map(|(store, base)| (store.as_ref(), base)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use uuid::Uuid;

    fn memory_path(parts: &[&str]) -> Path {
        Path::from(parts.join("/"))
    }

    async fn put_file(store: &Storage, path: &Path) {
        store
            .put(path, b"artifact-bytes")
            .await
            .expect("put artifact");
    }

    async fn exists(store: &Storage, path: &Path) -> bool {
        store.exists(path).await.expect("exists")
    }

    #[tokio::test]
    async fn reclaim_resolves_each_artifact_on_its_own_base() {
        let root_store = Storage::memory();
        let base_store = Storage::memory();
        let root_base = Path::from("dataset");
        let base_root = Path::from("fast");

        let root_index = memory_path(&["dataset", "_indices", &Uuid::new_v4().to_string()]);
        let base_index = memory_path(&["fast", &Uuid::new_v4().to_string()]);
        let root_object = memory_path(&["dataset", "_column_manifests", "ab", "root.manifest"]);
        let base_object = memory_path(&["fast", "_column_manifests", "ab", "base.manifest"]);
        // A decoy with the base object's key on the root store must never be
        // touched: base-scoped artifacts are only deleted through their base.
        let decoy = base_object.clone();

        put_file(&root_store, &root_index.clone().join("index.idx")).await;
        put_file(&base_store, &base_index.clone().join("index.idx")).await;
        put_file(&root_store, &root_object).await;
        put_file(&base_store, &base_object).await;
        put_file(&root_store, &decoy).await;

        let artifacts = CommitArtifacts::new()
            .with_minted_index_dirs(vec![root_index.clone()])
            .with_base_minted_index_dirs(vec![BaseArtifactPath::on_base(7, base_index.clone())])
            .with_written_group_objects(vec![
                BaseArtifactPath::root(root_object.clone()),
                BaseArtifactPath::on_base(7, base_object.clone()),
            ]);
        let mut targets = ArtifactBaseTargets::new();
        targets.insert(7, (Arc::new(base_store.clone()), base_root.clone()));

        artifacts
            .reclaim_with_base_targets(&root_store, &root_base, &targets)
            .await;

        assert!(!exists(&root_store, &root_index.join("index.idx")).await);
        assert!(!exists(&base_store, &base_index.join("index.idx")).await);
        assert!(!exists(&root_store, &root_object).await);
        assert!(!exists(&base_store, &base_object).await);
        assert!(
            exists(&root_store, &decoy).await,
            "the root store's same-key object must survive a base-scoped reclaim"
        );
    }

    #[tokio::test]
    async fn reclaim_leaves_base_scoped_artifacts_when_no_base_bindings_are_known() {
        let root_store = Storage::memory();
        let base_store = Storage::memory();
        let root_base = Path::from("dataset");
        let root_index = memory_path(&["dataset", "_indices", &Uuid::new_v4().to_string()]);
        let base_index = memory_path(&["fast", &Uuid::new_v4().to_string()]);
        let base_object = memory_path(&["fast", "_column_manifests", "ab", "base.manifest"]);
        put_file(&root_store, &root_index.join("index.idx")).await;
        put_file(&base_store, &base_index.clone().join("index.idx")).await;
        put_file(&base_store, &base_object).await;

        let artifacts = CommitArtifacts::new()
            .with_minted_index_dirs(vec![base_index.clone()])
            .with_base_minted_index_dirs(vec![BaseArtifactPath::on_base(7, base_index.clone())])
            .with_written_group_objects(vec![BaseArtifactPath::on_base(7, base_object.clone())]);

        // Legacy reclaim only knows the root store/base.
        artifacts.reclaim(&root_store, &root_base).await;

        assert!(
            exists(&base_store, &base_index.join("index.idx")).await,
            "base index directory must be left for per-base GC, not deleted through the root store"
        );
        assert!(
            exists(&base_store, &base_object).await,
            "base group object must be left for per-base GC"
        );
        // A root artifact in the same call is still reclaimed.
        let root_obj = memory_path(&["dataset", "_column_manifests", "ab", "root.manifest"]);
        put_file(&root_store, &root_obj).await;
        let artifacts = CommitArtifacts::new()
            .with_written_group_objects(vec![BaseArtifactPath::root(root_obj.clone())]);
        artifacts.reclaim(&root_store, &root_base).await;
        assert!(!exists(&root_store, &root_obj).await);

        // A minted directory outside root `_indices` is never removed through
        // the root store, even when recorded in the legacy field.
        let stray = memory_path(&["other-base", &Uuid::new_v4().to_string()]);
        put_file(&root_store, &stray.clone().join("index.idx")).await;
        let artifacts = CommitArtifacts::new().with_minted_index_dirs(vec![stray.clone()]);
        artifacts.reclaim(&root_store, &root_base).await;
        assert!(exists(&root_store, &stray.join("index.idx")).await);
    }

    #[tokio::test]
    async fn reclaim_keeps_artifacts_on_an_unresolved_base() {
        let root_store = Storage::memory();
        let base_store = Storage::memory();
        let object = memory_path(&["fast", "_column_manifests", "ab", "orphan.manifest"]);
        put_file(&base_store, &object).await;

        let artifacts = CommitArtifacts::new()
            .with_written_group_objects(vec![BaseArtifactPath::on_base(9, object.clone())]);
        // Base 9 is not registered in the targets.
        artifacts
            .reclaim_with_base_targets(
                &root_store,
                &Path::from("dataset"),
                &ArtifactBaseTargets::new(),
            )
            .await;
        assert!(
            exists(&base_store, &object).await,
            "an unresolvable base must keep its artifact for GC"
        );
    }

    #[test]
    fn extend_merges_per_base_artifacts_without_duplicates() {
        let a = BaseArtifactPath::on_base(7, Path::from("fast/_column_manifests/ab/a.manifest"));
        let b = BaseArtifactPath::on_base(7, Path::from("fast/_column_manifests/ab/b.manifest"));
        let dir =
            BaseArtifactPath::on_base(7, Path::from("fast/00000000-0000-0000-0000-000000000001"));
        let mut left = CommitArtifacts::new()
            .with_written_group_objects(vec![a.clone()])
            .with_base_minted_index_dirs(vec![dir.clone()]);
        let right = CommitArtifacts::new()
            .with_written_group_objects(vec![a.clone(), b.clone()])
            .with_base_minted_index_dirs(vec![dir.clone()]);
        left.extend(right);
        assert_eq!(left.written_group_objects, vec![a, b]);
        assert_eq!(left.base_minted_index_dirs, vec![dir]);
        assert!(!left.base_minted_index_dirs[0].is_root());
        assert!(BaseArtifactPath::root(Path::from("dataset/x")).is_root());
    }
}
