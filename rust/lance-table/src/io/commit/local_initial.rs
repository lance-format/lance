// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashSet;
use std::fs::{self, File, OpenOptions, TryLockError};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use lance_core::{Error, Result};
use lance_io::local::path_to_filesystem;
use lance_io::storage::Storage;
use lance_io::storage::{Error as StorageError, ObjectMeta, Path as ObjectPath};
use serde::{Deserialize, Serialize};
use tokio::sync::oneshot;

use super::{
    CommitError, CommitHandler, InitialManifestPublication, ManifestLocation, ManifestNamingScheme,
    ManifestWriter, make_staging_manifest_path, write_version_hint,
};
use crate::format::{IndexMetadata, Manifest, Transaction};

const INITIAL_LOCK_FILE: &str = ".lancedb_v1.lock";
// Dataset cleanup already treats files below _versions/.tmp* as staging.
const CLONE_STAGING_DIR: &str = ".tmp-lance-clone";
const CLONE_RESUME_DIR: &str = "resume-v1";

#[derive(Deserialize, Serialize)]
struct CloneReceipt {
    snapshot: String,
    source_path: String,
    generation: (Option<String>, Option<String>, u64),
    destination_digest: String,
}

fn copy_generation(meta: ObjectMeta) -> Option<(Option<String>, Option<String>, u64)> {
    if meta.version.is_none() && meta.e_tag.is_none() {
        return None;
    }
    Some((meta.version, meta.e_tag, meta.size))
}

fn clone_file_digest(file: &Path) -> io::Result<String> {
    if !fs::symlink_metadata(file)?.is_file() {
        return Err(io::Error::other("Clone file is not a regular file"));
    }
    let mut hash = blake3::Hasher::new();
    hash.update_reader(File::open(file)?)?;
    Ok(hash.finalize().to_hex().to_string())
}

struct StagedFile(PathBuf);

impl Drop for StagedFile {
    fn drop(&mut self) {
        if let Err(error) = fs::remove_file(&self.0)
            && error.kind() != io::ErrorKind::NotFound
        {
            tracing::warn!(path = %self.0.display(), %error, "Failed to remove staged file");
        }
    }
}

enum LocalPublish {
    Conflict,
    Linked { durability: io::Result<()> },
}

struct CloneStage {
    object_path: ObjectPath,
    local_path: PathBuf,
}

impl Drop for CloneStage {
    fn drop(&mut self) {
        if let Err(error) = fs::remove_dir_all(&self.local_path)
            && error.kind() != io::ErrorKind::NotFound
        {
            tracing::warn!(path = %self.local_path.display(), %error, "Failed to remove clone staging directory");
        }
    }
}

/// Keeps parallel deep clones from overwriting copied files with the same names.
#[derive(Clone)]
pub struct InitialHistoryLock {
    directory: PathBuf,
    copy_stage: Option<Arc<CloneStage>>,
    clone_snapshot: Option<Arc<str>>,
    _file: Arc<File>,
}

impl InitialHistoryLock {
    async fn with_blocking<T: Send + 'static>(
        &self,
        operation: impl FnOnce(&Self) -> io::Result<T> + Send + 'static,
    ) -> Result<T> {
        // Capture the whole guard, including the lock file and stage, even
        // when the operation itself only uses the directory.
        let lock = self.clone();
        blocking(move || operation(&lock)).await
    }

    /// Take the publication lock before copying any files with reused names.
    pub async fn for_deep_clone(
        handler: &dyn CommitHandler,
        store: &Storage,
        base_path: &ObjectPath,
        uri: &str,
    ) -> Result<Option<Self>> {
        Self::for_deep_clone_with_resume(handler, store, base_path, uri, None).await
    }

    /// Open the usual staging area and optionally enable completed-file receipts.
    pub async fn for_deep_clone_with_resume(
        handler: &dyn CommitHandler,
        store: &Storage,
        base_path: &ObjectPath,
        uri: &str,
        snapshot: Option<String>,
    ) -> Result<Option<Self>> {
        if !handler.uses_native_initial_publication()
            || store.native_initial_manifest_fsync().is_none()
        {
            return Ok(None);
        }

        let path = ManifestNamingScheme::V1.manifest_path(base_path, 1);
        let probe_path = make_staging_manifest_path(&path)?;
        let probe = StagedFile(lance_io::local::path_to_filesystem(&probe_path)?);
        // Keep a file in _versions while finding and acquiring the lock, so a
        // LanceDB wrapper cannot replace the directory with a staged history.
        store.put(&probe_path, &[]).await?;
        let directory = manifest_directory(&probe.0)?;
        let Some(mut lock) = acquire(&probe, directory).await? else {
            return Ok(None);
        };

        let stage_object_path = path
            .parent()
            .ok_or_else(|| Error::internal("Clone manifest has no versions directory"))?
            .join(CLONE_STAGING_DIR)
            .join(uuid::Uuid::new_v4().to_string());
        let local_path = lance_io::local::path_to_filesystem(&stage_object_path)?;
        let resume = snapshot.is_some();
        let stage = lock
            .with_blocking(move |guard| {
                if has_attached_manifest(&guard.directory)? {
                    return Ok(None);
                }
                let stage_root = guard.directory.join(CLONE_STAGING_DIR);
                remove_abandoned_clone_stages(&stage_root)?;
                fs::create_dir_all(&stage_root)?;
                let receipts = stage_root.join(CLONE_RESUME_DIR);
                if resume {
                    match fs::symlink_metadata(&receipts) {
                        Ok(metadata) if metadata.is_dir() => {}
                        Ok(_) => return Err(io::Error::other("Invalid clone resume directory")),
                        Err(error) if error.kind() == io::ErrorKind::NotFound => {
                            fs::create_dir(&receipts)?
                        }
                        Err(error) => return Err(error),
                    }
                } else {
                    remove_clone_receipts(&receipts)?;
                }
                fs::create_dir(&local_path)?;
                Ok(Some(Arc::new(CloneStage {
                    object_path: stage_object_path,
                    local_path,
                })))
            })
            .await?;
        let Some(stage) = stage else {
            return Err(Error::dataset_already_exists(uri.to_owned()));
        };
        lock.copy_stage = Some(stage);
        lock.clone_snapshot = snapshot.map(Arc::from);
        Ok(Some(lock))
    }

    /// Copy a relative file for a deep clone. An asynchronous upload can
    /// only write under this invocation's private staging directory.
    pub async fn copy_file(
        lock: Option<&Self>,
        source: &Storage,
        from: &ObjectPath,
        target: &Storage,
        to: &ObjectPath,
    ) -> Result<()> {
        let Some(lock) = lock else {
            source.copy_bulk(from, target, to).await?;
            return Ok(());
        };
        let fsync = target
            .native_initial_manifest_fsync()
            .ok_or_else(|| Error::internal("Deep clone copy lost its native store"))?;
        let stage_root = lock
            .copy_stage
            .as_ref()
            .ok_or_else(|| Error::internal("Deep clone copy has no staging directory"))?;
        let staged_path = stage_root
            .object_path
            .clone()
            .join(uuid::Uuid::new_v4().to_string());
        let stage = StagedFile(lance_io::local::path_to_filesystem(&staged_path)?);
        let destination = lance_io::local::path_to_filesystem(to)?;
        let receipt_path = lock.clone_snapshot.as_ref().map(|_| {
            let key = blake3::hash(to.as_ref().as_bytes()).to_hex().to_string();
            lock.directory
                .join(CLONE_STAGING_DIR)
                .join(CLONE_RESUME_DIR)
                .join(key)
        });
        let generation = if receipt_path.is_some() {
            copy_generation(source.stat(from).await.map_err(Error::from)?)
        } else {
            None
        };
        if let (Some(path), Some(generation), Some(snapshot)) =
            (&receipt_path, &generation, &lock.clone_snapshot)
        {
            let path = path.clone();
            let generation = generation.clone();
            let snapshot = snapshot.clone();
            let destination = destination.clone();
            let from = from.to_string();
            let reusable = lock
                .with_blocking(move |_| {
                    let receipt = fs::read(&path)
                        .ok()
                        .and_then(|bytes| serde_json::from_slice::<CloneReceipt>(&bytes).ok());
                    Ok(receipt.is_some_and(|receipt| {
                        *snapshot == receipt.snapshot
                            && from == receipt.source_path
                            && generation == receipt.generation
                            && clone_file_digest(&destination)
                                .is_ok_and(|actual| actual == receipt.destination_digest)
                    }))
                })
                .await?;
            if reusable {
                return Ok(());
            }
        }

        source.copy_bulk(from, target, &staged_path).await?;
        if let Some(before) = &generation {
            let after = copy_generation(source.stat(from).await.map_err(Error::from)?);
            if after.as_ref() != Some(before) {
                return Err(Error::invalid_input("Clone source changed while copying"));
            }
        }

        let source_path = from.to_string();
        lock.with_blocking(move |lock| {
            let receipt =
                if let (Some(snapshot), Some(generation)) = (&lock.clone_snapshot, generation) {
                    Some(CloneReceipt {
                        snapshot: snapshot.to_string(),
                        source_path,
                        generation,
                        destination_digest: clone_file_digest(&stage.0)?,
                    })
                } else {
                    None
                };
            promote_clone_file(&stage.0, &destination, &lock.directory, fsync)?;
            if let (Some(path), Some(receipt)) = (receipt_path, receipt) {
                // Keep this in the per-invocation scratch directory until the
                // record is complete. A killed process leaves no partial receipt.
                let temporary = StagedFile(stage.0.with_extension("receipt"));
                let bytes = serde_json::to_vec(&receipt).map_err(io::Error::other)?;
                fs::write(&temporary.0, bytes)?;
                if fsync {
                    File::open(&temporary.0)?.sync_all()?;
                }
                fs::rename(&temporary.0, &path)?;
                if let Some(parent) = path.parent() {
                    sync_directory(parent, fsync)?;
                }
            }
            Ok(())
        })
        .await
    }

    /// Snapshot destinations that already exist before the copy attempt.
    ///
    /// A source can register the clone target as one of its data bases while
    /// keeping its manifest elsewhere. Those names belong to the source even
    /// when a copy overwrites one of them, so they must never be reclaimed.
    /// Call this while holding the publication lock, before any copy starts.
    pub fn existing_destinations(files: &[ObjectPath]) -> Result<HashSet<PathBuf>> {
        let mut existing = HashSet::new();
        for file in files {
            let path = path_to_filesystem(file)?;
            match fs::symlink_metadata(&path) {
                Ok(_) => {
                    existing.insert(path);
                }
                Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                // Ownership must be settled before any copy starts: recovering
                // access later would make a source-owned file look like a copy
                // this attempt created, and cleanup would delete it.
                Err(error) => return Err(error.into()),
            }
        }
        Ok(existing)
    }

    /// Remove the copies this clone made when no manifest has been attached.
    ///
    /// The initial history lock is the ownership check for those names: only a
    /// native local target holds it, so no other clone can publish while the
    /// files are removed. `existing` names files that predate this attempt and
    /// are source-owned. Resume clones keep their copies for the retry.
    pub async fn discard_unpublished_copies(
        &self,
        files: &[ObjectPath],
        existing: &HashSet<PathBuf>,
    ) -> Result<()> {
        if self.clone_snapshot.is_some() {
            return Ok(());
        }
        let mut paths = Vec::with_capacity(files.len());
        for file in files {
            let path = path_to_filesystem(file)?;
            if !existing.contains(&path) {
                paths.push(path);
            }
        }
        self.with_blocking(move |lock| {
            if has_attached_manifest(&lock.directory)? {
                return Ok(());
            }
            let mut first_error = None;
            for path in &paths {
                if let Err(error) = fs::remove_file(path)
                    && error.kind() != io::ErrorKind::NotFound
                    && first_error.is_none()
                {
                    first_error = Some(error);
                }
            }
            match first_error {
                Some(error) => Err(error),
                None => Ok(()),
            }
        })
        .await
    }

    /// Clear retained receipts after the clone has published successfully.
    pub async fn finish_clone_resume(&self) -> Result<()> {
        if self.clone_snapshot.is_none() {
            return Ok(());
        }
        self.with_blocking(|lock| {
            remove_clone_receipts(
                &lock
                    .directory
                    .join(CLONE_STAGING_DIR)
                    .join(CLONE_RESUME_DIR),
            )
        })
        .await
    }
}

fn remove_clone_receipts(path: &Path) -> io::Result<()> {
    match fs::remove_dir_all(path) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error),
    }
}

fn remove_abandoned_clone_stages(root: &Path) -> io::Result<()> {
    match fs::symlink_metadata(root) {
        Ok(metadata) if metadata.is_dir() => {}
        Ok(_) => return Err(io::Error::other("Clone staging root is not a directory")),
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error),
    }
    for entry in fs::read_dir(root)? {
        let entry = entry?;
        let name = entry.file_name();
        if name.to_str().is_some_and(|name| {
            uuid::Uuid::parse_str(name)
                .is_ok_and(|id| id.get_version_num() == 4 && id.hyphenated().to_string() == name)
        }) && entry.file_type()?.is_dir()
        {
            match fs::remove_dir_all(entry.path()) {
                Err(error) if error.kind() != io::ErrorKind::NotFound => return Err(error),
                _ => {}
            }
        }
    }
    Ok(())
}

fn promote_clone_file(
    stage: &Path,
    destination: &Path,
    versions: &Path,
    fsync: bool,
) -> io::Result<()> {
    let dataset = versions
        .parent()
        .ok_or_else(|| io::Error::other("Clone manifest directory has no parent"))?;
    let parent = destination
        .parent()
        .filter(|parent| parent.starts_with(dataset))
        .ok_or_else(|| io::Error::other("Clone copy destination is outside the dataset"))?;
    fs::create_dir_all(parent)?;
    match fs::rename(stage, destination) {
        Ok(()) => {}
        Err(error) if error.kind() == io::ErrorKind::CrossesDevices => {
            // A data directory can be on a separate mount. The worker holds
            // the history lock throughout this copy, including on cancellation.
            match fs::remove_file(destination) {
                Err(error) if error.kind() != io::ErrorKind::NotFound => return Err(error),
                _ => {}
            }
            fs::copy(stage, destination)?;
            if fsync {
                File::open(destination)?.sync_all()?;
            }
        }
        Err(error) => return Err(error),
    }
    if fsync {
        // The copy may have created the destination's parent directories.
        for directory in parent
            .ancestors()
            .take_while(|directory| directory.starts_with(dataset))
        {
            sync_directory(directory, true)?;
        }
    }
    Ok(())
}

async fn acquire(stage: &StagedFile, directory: PathBuf) -> Result<Option<InitialHistoryLock>> {
    let staged_path = stage.0.clone();
    if !blocking(move || {
        let file = File::open(staged_path)?;
        lance_io::storage::supports_local_manifest_lock(&file)
    })
    .await?
    {
        return Ok(None);
    }

    let lock_path = directory.join(INITIAL_LOCK_FILE);
    loop {
        let lock_path = lock_path.clone();
        if let Some(file) = blocking(move || try_initial_lock(&lock_path)).await? {
            return Ok(Some(InitialHistoryLock {
                directory,
                copy_stage: None,
                clone_snapshot: None,
                _file: Arc::new(file),
            }));
        }
        // Contention must not occupy a blocking thread or schedule a later
        // publication after the waiting future has been dropped.
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

fn manifest_directory(path: &Path) -> Result<PathBuf> {
    path.parent()
        .map(Path::to_owned)
        .ok_or_else(|| Error::io(format!("Manifest path has no parent: {}", path.display())))
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn commit(
    manifest: &mut Manifest,
    indices: Option<Vec<IndexMetadata>>,
    base_path: &ObjectPath,
    store: &Storage,
    manifest_writer: ManifestWriter,
    scheme: ManifestNamingScheme,
    transaction: Option<Transaction>,
    fsync: bool,
    publication: &mut InitialManifestPublication,
    initial_lock: Option<&InitialHistoryLock>,
) -> std::result::Result<ManifestLocation, CommitError> {
    let path = scheme.manifest_path(base_path, manifest.version);
    let stage_location = make_staging_manifest_path(&path)?;
    let destination = path_to_filesystem(&path)?;
    let directory = manifest_directory(&destination)?;
    let stage = StagedFile(path_to_filesystem(&stage_location)?);

    manifest_writer(store, manifest, indices, &stage_location, transaction).await?;
    let meta = store.stat(&stage_location).await.map_err(Error::from)?;
    let lock = if let Some(lock) = initial_lock {
        if directory != lock.directory {
            return Err(Error::internal(
                "Deep clone commit moved to a different manifest directory",
            )
            .into());
        }
        Some(lock.clone())
    } else {
        acquire(&stage, directory.clone()).await?
    };
    if let Some(lock) = lock {
        let (cancelled, wait) = oneshot::channel::<()>();
        let result = lock
            .with_blocking(move |lock| {
                publish_locked(
                    stage,
                    &directory,
                    &destination,
                    lock.copy_stage.is_none(),
                    || cancelled.is_closed(),
                    |directory| sync_directory(directory, fsync),
                )
            })
            .await;
        drop(wait);
        match result? {
            LocalPublish::Conflict => {
                *publication = InitialManifestPublication::NotPublished;
                return Err(CommitError::CommitConflict);
            }
            LocalPublish::Linked { durability } => {
                *publication = InitialManifestPublication::Published;
                durability.map_err(Error::from)?;
            }
        }
    } else {
        // The stock local provider's conditional PUT and conditional rename
        // both link a complete file without replacing the destination. Retain
        // that per-key behavior on mounts without attested native locking.
        store
            .rename_if_not_exists(&stage_location, &path)
            .await
            .map_err(|error| match error {
                StorageError::AlreadyExists { .. } | StorageError::Precondition { .. } => {
                    CommitError::CommitConflict
                }
                error => CommitError::OtherError(error.into()),
            })?;
    }

    write_version_hint(store, base_path, manifest.version).await;
    Ok(ManifestLocation {
        version: manifest.version,
        path,
        size: Some(meta.size),
        naming_scheme: scheme,
        e_tag: meta.e_tag,
        identity: None,
        last_modified: None,
    })
}

async fn blocking<T: Send + 'static>(
    operation: impl FnOnce() -> io::Result<T> + Send + 'static,
) -> Result<T> {
    Ok(tokio::task::spawn_blocking(operation).await??)
}

fn try_initial_lock(lock_path: &Path) -> io::Result<Option<File>> {
    // Existing files may be readable but not writable by a different UID.
    // An exclusive lock on the verified native mounts needs only read access.
    let lock = match File::open(lock_path) {
        Ok(lock) => lock,
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            match OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(lock_path)
            {
                Ok(lock) => lock,
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => return Ok(None),
                Err(error) => return Err(error),
            }
        }
        Err(error) => return Err(error),
    };
    match lock.try_lock() {
        Ok(()) => Ok(Some(lock)),
        Err(TryLockError::WouldBlock) => Ok(None),
        Err(TryLockError::Error(error)) => Err(error),
    }
}

fn publish_locked(
    stage: StagedFile,
    directory: &Path,
    destination: &Path,
    reclaim_clone_stages: bool,
    is_cancelled: impl FnOnce() -> bool,
    sync: impl FnOnce(&Path) -> io::Result<()>,
) -> io::Result<LocalPublish> {
    // A wrapper can unlink the shared inode after its successful publication.
    // A waiter on that inode and a new opener both inspect the committed
    // history before linking. The stage also prevents a wrapper directory
    // rename from replacing this directory with another inode.
    if has_attached_manifest(directory)? {
        return Ok(LocalPublish::Conflict);
    }

    if reclaim_clone_stages {
        remove_abandoned_clone_stages(&directory.join(CLONE_STAGING_DIR))?;
    }

    if is_cancelled() {
        return Err(io::Error::new(
            io::ErrorKind::Interrupted,
            "manifest publication cancelled",
        ));
    }
    match fs::hard_link(&stage.0, destination) {
        Ok(()) => Ok(LocalPublish::Linked {
            durability: sync(directory),
        }),
        Err(error) if error.kind() == io::ErrorKind::AlreadyExists => Ok(LocalPublish::Conflict),
        Err(error) => Err(error),
    }
}

fn has_attached_manifest(directory: &Path) -> io::Result<bool> {
    for entry in fs::read_dir(directory)? {
        let name = entry?.file_name();
        if name.to_str().is_some_and(|name| {
            name.strip_suffix(".manifest").is_some_and(|stem| {
                !stem.is_empty() && stem.bytes().all(|byte| byte.is_ascii_digit())
            })
        }) {
            return Ok(true);
        }
    }
    Ok(false)
}

fn sync_directory(directory: &Path, fsync: bool) -> io::Result<()> {
    // Match local object_store: Unix syncs the containing directory.
    #[cfg(unix)]
    if fsync {
        File::open(directory)?.sync_all()?;
    }
    #[cfg(not(unix))]
    let _ = (directory, fsync);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use lance_core::utils::tempfile::TempStrDir;
    #[cfg(unix)]
    use std::os::unix::fs::{MetadataExt, PermissionsExt};

    #[cfg(unix)]
    #[tokio::test]
    async fn clone_resume_worker() {
        let Ok(root) = std::env::var("LANCE_CLONE_RESUME_TEST_ROOT") else {
            return;
        };
        let target_uri = format!("{root}/target");
        let (store, base) = Storage::from_uri(&target_uri).await.unwrap();
        let (source, source_base) = Storage::from_uri(&format!("{root}/source")).await.unwrap();
        let lock = InitialHistoryLock::for_deep_clone_with_resume(
            &super::super::RenameCommitHandler,
            &store,
            &base,
            &target_uri,
            Some("snapshot-1".into()),
        )
        .await
        .unwrap()
        .unwrap();
        InitialHistoryLock::copy_file(
            Some(&lock),
            &source,
            &source_base.join("file"),
            &store,
            &base.join("data").join("file"),
        )
        .await
        .unwrap();
        fs::write(Path::new(&root).join("first-file-complete"), []).unwrap();
        std::future::pending::<()>().await;
        drop(lock);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn interrupted_clone_reuses_only_matching_complete_files() {
        use super::super::RenameCommitHandler;

        let root = TempStrDir::default();
        let target_uri = format!("{}/target", root.as_str());
        let (store, base) = Storage::from_uri(&target_uri).await.unwrap();
        let source_uri = format!("{}/source", root.as_str());
        let (source, source_base) = Storage::from_uri(&source_uri).await.unwrap();
        let from = source_base.clone().join("file");
        let to = base.clone().join("data").join("file");
        let local_file = Path::new(&target_uri).join("data/file");
        source.put(&from, b"original").await.unwrap();

        let open = |snapshot: &'static str| {
            InitialHistoryLock::for_deep_clone_with_resume(
                &RenameCommitHandler,
                &store,
                &base,
                &target_uri,
                Some(snapshot.into()),
            )
        };
        macro_rules! copy {
            ($lock:expr) => {
                InitialHistoryLock::copy_file(Some($lock), &source, &from, &store, &to)
                    .await
                    .unwrap()
            };
        }
        let mut child = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "io::commit::local_initial::tests::clone_resume_worker",
            ])
            .env("LANCE_CLONE_RESUME_TEST_ROOT", root.as_str())
            .spawn()
            .unwrap();
        let ready = Path::new(root.as_str()).join("first-file-complete");
        let deadline = std::time::Instant::now() + Duration::from_secs(20);
        while !ready.exists() && std::time::Instant::now() < deadline {
            if let Some(status) = child.try_wait().unwrap() {
                panic!("clone worker exited before finishing its first file: {status}");
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        child.kill().unwrap();
        assert!(!child.wait().unwrap().success());
        assert!(ready.exists(), "clone worker did not reach its checkpoint");
        let first = fs::metadata(&local_file).unwrap().ino();
        assert!(!Path::new(&target_uri).join("_versions/1.manifest").exists());

        let pending = source_base.join("pending");
        let pending_target = base.clone().join("data").join("pending");
        source.put(&pending, b"still pending").await.unwrap();
        assert!(!Path::new(&target_uri).join("data/pending").exists());
        let resumed = open("snapshot-1").await.unwrap().unwrap();
        copy!(&resumed);
        assert_eq!(fs::metadata(&local_file).unwrap().ino(), first);
        InitialHistoryLock::copy_file(Some(&resumed), &source, &pending, &store, &pending_target)
            .await
            .unwrap();
        assert_eq!(
            fs::read(Path::new(&target_uri).join("data/pending")).unwrap(),
            b"still pending"
        );
        fs::write(&local_file, b"modified").unwrap();
        copy!(&resumed);
        assert_eq!(fs::read(&local_file).unwrap(), b"original");
        let repaired = fs::metadata(&local_file).unwrap().ino();
        assert_ne!(repaired, first);
        drop(resumed);

        let another_snapshot = open("snapshot-2").await.unwrap().unwrap();
        copy!(&another_snapshot);
        assert_ne!(fs::metadata(&local_file).unwrap().ino(), repaired);
        source.put(&from, b"new value").await.unwrap();
        copy!(&another_snapshot);
        assert_eq!(fs::read(&local_file).unwrap(), b"new value");
        another_snapshot.finish_clone_resume().await.unwrap();
        assert!(
            !another_snapshot
                .directory
                .join(CLONE_STAGING_DIR)
                .join(CLONE_RESUME_DIR)
                .exists()
        );
    }

    #[cfg(unix)]
    #[test]
    fn existing_destinations_propagates_metadata_errors() {
        let root = TempStrDir::default();
        let data = Path::new(root.as_str()).join("target/data");
        fs::create_dir_all(&data).unwrap();
        fs::write(data.join("regular-file"), b"source-owned").unwrap();
        let as_object_path = |path: &std::path::Path| ObjectPath::from_absolute_path(path).unwrap();

        let missing = as_object_path(&data.join("missing"));
        let present = as_object_path(&data.join("regular-file"));
        let existing =
            InitialHistoryLock::existing_destinations(&[missing.clone(), present.clone()]).unwrap();
        assert_eq!(
            existing.len(),
            1,
            "NotFound is absence, existing is ownership"
        );

        // A file where a directory component is expected is not NotFound. If
        // access recovered before cleanup, treating it as absence would let
        // cleanup delete a source-owned destination.
        let blocked = as_object_path(&data.join("regular-file/child"));
        assert!(
            InitialHistoryLock::existing_destinations(&[missing, present, blocked]).is_err(),
            "ownership must be settled before copying starts"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn discard_unpublished_copies_keeps_published_and_resume_files() {
        use super::super::RenameCommitHandler;

        let root = TempStrDir::default();
        let target_uri = format!("{}/target", root.as_str());
        let (store, base) = Storage::from_uri(&target_uri).await.unwrap();
        let (source, source_base) = Storage::from_uri(&format!("{}/source", root.as_str()))
            .await
            .unwrap();
        let from = source_base.join("file");
        let to = base.clone().join("data").join("file");
        let local_file = Path::new(&target_uri).join("data/file");
        source.put(&from, b"original").await.unwrap();

        let lock = InitialHistoryLock::for_deep_clone_with_resume(
            &RenameCommitHandler,
            &store,
            &base,
            &target_uri,
            None,
        )
        .await
        .unwrap()
        .unwrap();
        let files = std::slice::from_ref(&to);
        let existing = InitialHistoryLock::existing_destinations(files).unwrap();
        assert!(existing.is_empty(), "this attempt creates the destination");
        InitialHistoryLock::copy_file(Some(&lock), &source, &from, &store, &to)
            .await
            .unwrap();
        assert!(local_file.exists());

        let manifest = lock.directory.join("1.manifest");
        fs::write(&manifest, b"manifest").unwrap();
        lock.discard_unpublished_copies(files, &existing)
            .await
            .unwrap();
        assert!(local_file.exists(), "a visible manifest owns the copies");

        fs::remove_file(&manifest).unwrap();
        lock.discard_unpublished_copies(files, &existing)
            .await
            .unwrap();
        assert!(
            !local_file.exists(),
            "an unpublished clone reclaims its copies"
        );
        lock.discard_unpublished_copies(files, &existing)
            .await
            .unwrap();
        // The publication lock is exclusive: release it before a resume clone
        // acquires the same lock file.
        drop(lock);

        let resumed = InitialHistoryLock::for_deep_clone_with_resume(
            &RenameCommitHandler,
            &store,
            &base,
            &target_uri,
            Some("snapshot-1".into()),
        )
        .await
        .unwrap()
        .unwrap();
        InitialHistoryLock::copy_file(Some(&resumed), &source, &from, &store, &to)
            .await
            .unwrap();
        resumed
            .discard_unpublished_copies(files, &existing)
            .await
            .unwrap();
        assert!(local_file.exists(), "resume receipts vouch for the copies");
    }

    #[test]
    fn post_link_error_keeps_the_visible_manifest() {
        let tmp = TempStrDir::default();
        let directory = Path::new(tmp.as_str());
        let stage_path = directory.join("1.manifest-stage");
        fs::write(&stage_path, b"complete manifest").unwrap();
        let destination = directory.join("1.manifest");
        let result = publish_locked(
            StagedFile(stage_path.clone()),
            directory,
            &destination,
            false,
            || false,
            |_| Err(io::Error::other("injected directory fsync failure")),
        )
        .unwrap();
        assert!(matches!(
            result,
            LocalPublish::Linked { durability: Err(_) }
        ));
        assert_eq!(fs::read(destination).unwrap(), b"complete manifest");
        assert!(!stage_path.exists());
    }

    #[test]
    fn first_publication_reclaims_only_abandoned_clone_stages() {
        let tmp = TempStrDir::default();
        let directory = Path::new(tmp.as_str());
        let root = directory.join(CLONE_STAGING_DIR);
        let abandoned = root.join(uuid::Uuid::new_v4().to_string());
        let unrelated = root.join("other-user-files");
        fs::create_dir_all(&abandoned).unwrap();
        fs::write(abandoned.join("upload#1"), b"partial clone").unwrap();
        fs::create_dir(&unrelated).unwrap();
        fs::write(unrelated.join("keep"), b"other data").unwrap();
        #[cfg(unix)]
        let symlink = {
            let symlink = root.join(uuid::Uuid::new_v4().to_string());
            std::os::unix::fs::symlink(&unrelated, &symlink).unwrap();
            symlink
        };

        let stage = directory.join("winner.manifest-stage");
        fs::write(&stage, b"complete manifest").unwrap();
        let winner = directory.join("1.manifest");
        let result = publish_locked(
            StagedFile(stage),
            directory,
            &winner,
            true,
            || false,
            |_| Ok(()),
        );
        assert!(matches!(
            result.unwrap(),
            LocalPublish::Linked { durability: Ok(()) }
        ));
        assert!(!abandoned.exists());
        assert_eq!(fs::read(unrelated.join("keep")).unwrap(), b"other data");
        #[cfg(unix)]
        assert!(fs::symlink_metadata(symlink).unwrap().is_symlink());
        assert_eq!(fs::read(winner).unwrap(), b"complete manifest");
    }

    #[test]
    fn queued_clone_operation_retains_the_lock_and_stage_after_cancellation() {
        tokio::runtime::Builder::new_current_thread()
            .max_blocking_threads(1)
            .enable_all()
            .build()
            .unwrap()
            .block_on(async {
                let tmp = TempStrDir::default();
                let directory = PathBuf::from(tmp.as_str());
                let lock_path = directory.join(INITIAL_LOCK_FILE);
                let stage_path = directory.join(CLONE_STAGING_DIR);
                fs::create_dir(&stage_path).unwrap();
                let lock = InitialHistoryLock {
                    directory,
                    copy_stage: Some(Arc::new(CloneStage {
                        object_path: ObjectPath::from(CLONE_STAGING_DIR),
                        local_path: stage_path.clone(),
                    })),
                    clone_snapshot: None,
                    _file: Arc::new(try_initial_lock(&lock_path).unwrap().unwrap()),
                };

                let (started, worker_started) = oneshot::channel();
                let (release, worker_release) = oneshot::channel::<()>();
                let blocker = tokio::task::spawn_blocking(move || {
                    started.send(()).unwrap();
                    let _ = worker_release.blocking_recv();
                });
                worker_started.await.unwrap();

                let (verified, result) = oneshot::channel();
                let mut operation = Box::pin(lock.with_blocking(move |guard| {
                    let held =
                        try_initial_lock(&guard.directory.join(INITIAL_LOCK_FILE))?.is_none();
                    let staged = guard.directory.join(CLONE_STAGING_DIR).is_dir();
                    verified.send((held, staged)).unwrap();
                    Ok(())
                }));
                assert!(futures::poll!(&mut operation).is_pending());
                drop(operation);
                drop(lock);
                assert!(try_initial_lock(&lock_path).unwrap().is_none());
                assert!(stage_path.is_dir());

                release.send(()).unwrap();
                blocker.await.unwrap();
                assert_eq!(result.await.unwrap(), (true, true));
                // Drain the only blocking slot before checking that the guard was dropped.
                tokio::task::spawn_blocking(|| ()).await.unwrap();
                assert!(try_initial_lock(&lock_path).unwrap().is_some());
                assert!(!stage_path.exists());
            });
    }

    #[cfg(unix)]
    #[test]
    fn read_only_waiter_uses_the_existing_lock_inode() {
        let tmp = TempStrDir::default();
        let path = Path::new(tmp.as_str()).join(INITIAL_LOCK_FILE);
        let holder = try_initial_lock(&path).unwrap().unwrap();
        let identity = holder.metadata().unwrap();
        fs::set_permissions(&path, fs::Permissions::from_mode(0o444)).unwrap();
        assert!(try_initial_lock(&path).unwrap().is_none());
        drop(holder);

        let successor = try_initial_lock(&path).unwrap().unwrap();
        let recovered = successor.metadata().unwrap();
        assert_eq!(
            (identity.dev(), identity.ino()),
            (recovered.dev(), recovered.ino())
        );
    }
}
