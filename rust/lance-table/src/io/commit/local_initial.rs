// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::fs::{self, File, OpenOptions, TryLockError};
use std::io;
use std::path::{Path, PathBuf};
use std::time::Duration;

use lance_core::Error;
use lance_io::object_store::ObjectStore;
use object_store::{Error as ObjectStoreError, local::LocalFileSystem, path::Path as ObjectPath};
use tokio::sync::oneshot;

use super::{
    CommitError, InitialManifestPublication, ManifestLocation, ManifestNamingScheme,
    ManifestWriter, make_staging_manifest_path, write_version_hint,
};
use crate::format::{IndexMetadata, Manifest, Transaction};

const INITIAL_LOCK_FILE: &str = ".lancedb_v1.lock";

struct StagedManifest(PathBuf);

impl Drop for StagedManifest {
    fn drop(&mut self) {
        if let Err(error) = fs::remove_file(&self.0)
            && error.kind() != io::ErrorKind::NotFound
        {
            tracing::warn!(path = %self.0.display(), %error, "Failed to remove staged manifest");
        }
    }
}

enum LocalPublish {
    Conflict,
    Linked { durability: io::Result<()> },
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
) -> Result<ManifestLocation, CommitError> {
    let path = scheme.manifest_path(base_path, manifest.version);
    let stage_location = make_staging_manifest_path(&path)?;
    let native = LocalFileSystem::new();
    let destination = native.path_to_filesystem(&path).map_err(Error::from)?;
    let directory = destination
        .parent()
        .ok_or_else(|| {
            Error::io(format!(
                "Manifest path has no parent: {}",
                destination.display()
            ))
        })?
        .to_owned();
    let stage = StagedManifest(
        native
            .path_to_filesystem(&stage_location)
            .map_err(Error::from)?,
    );

    manifest_writer(store, manifest, indices, &stage_location, transaction).await?;
    let meta = store.stat(&stage_location).await.map_err(Error::from)?;
    let staged_path = stage.0.clone();
    let supports_lock = blocking(move || {
        File::open(staged_path)
            .map(|file| lance_io::object_store::supports_local_manifest_lock(&file))
    })
    .await?;

    if supports_lock {
        let lock_path = directory.join(INITIAL_LOCK_FILE);
        let lock = loop {
            let lock_path = lock_path.clone();
            if let Some(lock) = blocking(move || try_initial_lock(&lock_path)).await? {
                break lock;
            }
            // Contention must not occupy a blocking thread or schedule a later
            // publication after the waiting future has been dropped.
            tokio::time::sleep(Duration::from_millis(5)).await;
        };
        let (cancelled, wait) = oneshot::channel::<()>();
        let result = blocking(move || {
            let _lock = lock;
            publish_locked(
                stage,
                &directory,
                &destination,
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
) -> Result<T, CommitError> {
    let result = tokio::task::spawn_blocking(operation)
        .await
        .map_err(Error::from)?;
    Ok(result.map_err(Error::from)?)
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
    stage: StagedManifest,
    directory: &Path,
    destination: &Path,
    is_cancelled: impl FnOnce() -> bool,
    sync: impl FnOnce(&Path) -> io::Result<()>,
) -> io::Result<LocalPublish> {
    // A wrapper can unlink the shared inode after its successful publication.
    // A waiter on that inode and a new opener both inspect the committed
    // history before linking. The stage also prevents a wrapper directory
    // rename from replacing this directory with another inode.
    for entry in fs::read_dir(directory)? {
        let name = entry?.file_name();
        if name.to_str().is_some_and(|name| {
            name.strip_suffix(".manifest").is_some_and(|stem| {
                !stem.is_empty() && stem.bytes().all(|byte| byte.is_ascii_digit())
            })
        }) {
            return Ok(LocalPublish::Conflict);
        }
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
            StagedManifest(stage_path.clone()),
            directory,
            &destination,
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
