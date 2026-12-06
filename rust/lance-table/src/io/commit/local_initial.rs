// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::fs::{self, File, OpenOptions, TryLockError};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use lance_core::{Error, Result};
use lance_io::object_store::ObjectStore;
use object_store::{
    Error as ObjectStoreError, ObjectStoreExt, local::LocalFileSystem, path::Path as ObjectPath,
};
use tokio::sync::oneshot;

use super::{
    CommitError, CommitHandler, InitialManifestPublication, ManifestLocation, ManifestNamingScheme,
    ManifestWriter, make_staging_manifest_path, write_version_hint,
};
use crate::format::{IndexMetadata, Manifest, Transaction};

const INITIAL_LOCK_FILE: &str = ".lancedb_v1.lock";
// Dataset cleanup already treats files below _versions/.tmp* as staging.
const CLONE_STAGING_DIR: &str = ".tmp-lance-clone";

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
        store: &ObjectStore,
        base_path: &ObjectPath,
        uri: &str,
    ) -> Result<Option<Self>> {
        if !handler.uses_native_initial_publication()
            || store.native_initial_manifest_fsync().is_none()
        {
            return Ok(None);
        }

        let path = ManifestNamingScheme::V1.manifest_path(base_path, 1);
        let probe_path = make_staging_manifest_path(&path)?;
        let native = LocalFileSystem::new();
        let probe = StagedFile(
            native
                .path_to_filesystem(&probe_path)
                .map_err(Error::from)?,
        );
        // Keep a file in _versions while finding and acquiring the lock, so a
        // LanceDB wrapper cannot replace the directory with a staged history.
        store
            .inner
            .put(&probe_path, bytes::Bytes::new().into())
            .await?;
        let directory = manifest_directory(&probe.0)?;
        let Some(mut lock) = acquire(&probe, directory).await? else {
            return Ok(None);
        };

        let stage_object_path = path
            .parent()
            .ok_or_else(|| Error::internal("Clone manifest has no versions directory"))?
            .join(CLONE_STAGING_DIR)
            .join(uuid::Uuid::new_v4().to_string());
        let local_path = native
            .path_to_filesystem(&stage_object_path)
            .map_err(Error::from)?;
        let stage = lock
            .with_blocking(move |guard| {
                if has_attached_manifest(&guard.directory)? {
                    return Ok(None);
                }
                let stage_root = guard.directory.join(CLONE_STAGING_DIR);
                remove_abandoned_clone_stages(&stage_root)?;
                fs::create_dir_all(&stage_root)?;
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
        Ok(Some(lock))
    }

    /// Copy a relative file for a deep clone. An asynchronous upload can
    /// only write under this invocation's private staging directory.
    pub async fn copy_file(
        lock: Option<&Self>,
        source: &ObjectStore,
        from: &ObjectPath,
        target: &ObjectStore,
        to: &ObjectPath,
    ) -> Result<()> {
        let Some(lock) = lock else {
            source.copy_bulk(from, target, to).await?;
            return Ok(());
        };
        let fsync = target
            .native_initial_manifest_fsync()
            .ok_or_else(|| Error::internal("Deep clone copy lost its native store"))?;
        let native = LocalFileSystem::new();
        let stage_root = lock
            .copy_stage
            .as_ref()
            .ok_or_else(|| Error::internal("Deep clone copy has no staging directory"))?;
        let staged_path = stage_root
            .object_path
            .clone()
            .join(uuid::Uuid::new_v4().to_string());
        let stage = StagedFile(
            native
                .path_to_filesystem(&staged_path)
                .map_err(Error::from)?,
        );
        let destination = native.path_to_filesystem(to).map_err(Error::from)?;
        source.copy_bulk(from, target, &staged_path).await?;

        lock.with_blocking(move |lock| {
            promote_clone_file(&stage.0, &destination, &lock.directory, fsync)
        })
        .await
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
        lance_io::object_store::supports_local_manifest_lock(&file)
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
    store: &ObjectStore,
    manifest_writer: ManifestWriter,
    scheme: ManifestNamingScheme,
    transaction: Option<Transaction>,
    fsync: bool,
    publication: &mut InitialManifestPublication,
    initial_lock: Option<&InitialHistoryLock>,
) -> std::result::Result<ManifestLocation, CommitError> {
    let path = scheme.manifest_path(base_path, manifest.version);
    let stage_location = make_staging_manifest_path(&path)?;
    let native = LocalFileSystem::new();
    let destination = native.path_to_filesystem(&path).map_err(Error::from)?;
    let directory = manifest_directory(&destination)?;
    let stage = StagedFile(
        native
            .path_to_filesystem(&stage_location)
            .map_err(Error::from)?,
    );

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
                ObjectStoreError::AlreadyExists { .. } | ObjectStoreError::Precondition { .. } => {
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
