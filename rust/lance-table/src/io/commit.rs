// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Trait for commit implementations.
//!
//! In Lance, a transaction is committed by writing the next manifest file.
//! However, care should be taken to ensure that the manifest file is written
//! only once, even if there are concurrent writers. Different stores have
//! different abilities to handle concurrent writes, so a trait is provided
//! to allow for different implementations.
//!
//! The trait [CommitHandler] can be implemented to provide different commit
//! strategies. The default implementation for most object stores is
//! [RenameCommitHandler], which writes the manifest to a temporary path, then
//! renames the temporary path to the final path if no object already exists
//! at the final path. This is an atomic operation in most object stores, but
//! not in AWS S3. So for AWS S3, the default commit handler is
//! [UnsafeCommitHandler], which writes the manifest to the final path without
//! any checks.
//!
//! When providing your own commit handler, most often you are implementing in
//! terms of a lock. The trait [CommitLock] can be implemented as a simpler
//! alternative to [CommitHandler].

use std::collections::{HashMap, HashSet};
use std::io;
use std::num::NonZeroUsize;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::{fmt::Debug, fs::DirEntry};

use super::manifest::write_manifest;
use bytes::{Bytes, BytesMut};
use chrono::{DateTime, Utc};
use futures::Stream;
use futures::future::Either;
use futures::{
    StreamExt, TryStreamExt,
    future::{self, BoxFuture},
    stream::BoxStream,
};
use lance_file::format::{MAGIC, MAJOR_VERSION, MINOR_VERSION};
use lance_io::object_writer::{ObjectWriter, WriteResult, get_etag};
use lance_io::storage::{
    Error as StorageError, GetOptions, ListOptions, ObjectMeta, Path, PutMode, PutOptions,
    Result as StorageResult,
};
use tracing::{debug, info};
use url::Url;

#[cfg(feature = "dynamodb")]
pub mod dynamodb;
pub mod external_manifest;
mod local_initial;
mod manifest_target;
#[doc(hidden)]
pub use local_initial::InitialHistoryLock;
use manifest_target::ManifestTarget;

use lance_core::{Error, Result};
use lance_io::storage::{CommitHandlerType, Storage, StorageParams, StorageRegistry};
use lance_io::traits::{WriteExt, Writer};

use crate::format::{IndexMetadata, Manifest, Transaction, is_detached_version};
use lance_core::utils::tracing::{AUDIT_MODE_CREATE, AUDIT_TYPE_MANIFEST, TRACE_FILE_AUDIT};
#[cfg(feature = "dynamodb")]
use {
    self::external_manifest::{ExternalManifestCommitHandler, ExternalManifestStore},
    aws_credential_types::provider::ProvideCredentials,
    aws_credential_types::provider::error::CredentialsError,
    lance_io::storage::{
        StorageOptions, providers::aws::build_aws_credential_with_storage_options,
    },
    object_store::aws::AmazonS3ConfigKey,
    object_store::aws::AwsCredentialProvider,
    std::borrow::Cow,
    std::time::{Duration, SystemTime},
};

pub const VERSIONS_DIR: &str = "_versions";
const MANIFEST_EXTENSION: &str = "manifest";
const DETACHED_VERSION_PREFIX: &str = "d";
/// Two keys cover the usual ordered V2 lookup.
const MANIFEST_FIRST_PAGE_LIMIT: NonZeroUsize = NonZeroUsize::new(2).unwrap();
/// A commit reads every version since its base before it publishes, and loses if
/// another writer publishes meanwhile. A continuation would make that window longer
/// than another writer's whole commit, so a writer that fell behind could hardly win
/// again. S3 lists 32 keys as fast as 2, but a full page takes about 50 ms longer.
const MANIFEST_CATCH_UP_PAGE_LIMIT: NonZeroUsize = NonZeroUsize::new(32).unwrap();
/// File name for the JSON version hint file, stored under `_versions/`.
///
/// The file contains `{"version":N}` where `N` is the latest committed version
/// at the time of writing. It enables O(1)/O(k) latest-version lookup via HEAD
/// requests on object stores where listing is not lexicographically ordered
/// (e.g. S3 Express, local filesystem) instead of an O(n) listing.
const VERSION_HINT_FILE: &str = "latest_version_hint.json";

/// How manifest files should be named.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ManifestNamingScheme {
    /// `_versions/{version}.manifest`
    V1,
    /// `_manifests/{u64::MAX - version}.manifest`
    ///
    /// Zero-padded and reversed for O(1) lookup of latest version on object stores.
    V2,
}

impl ManifestNamingScheme {
    pub fn manifest_path(&self, base: &Path, version: u64) -> Path {
        if is_detached_version(version) {
            // Detached versions should never show up first in a list operation which
            // means it needs to come lexicographically after all attached manifest
            // files and so we add the prefix `d`.  There is no need to invert the
            // version number since detached versions are not part of the version
            base.clone().join(VERSIONS_DIR).join(format!(
                "{DETACHED_VERSION_PREFIX}{version}.{MANIFEST_EXTENSION}"
            ))
        } else {
            let directory = base.clone().join(VERSIONS_DIR);
            match self {
                Self::V1 => directory.join(format!("{version}.{MANIFEST_EXTENSION}")),
                Self::V2 => {
                    let inverted_version = u64::MAX - version;
                    directory.join(format!("{inverted_version:020}.{MANIFEST_EXTENSION}"))
                }
            }
        }
    }

    pub fn parse_version(&self, filename: &str) -> Option<u64> {
        let file_number = filename
            .split_once('.')
            // Detached versions will fail the `parse` step, which is ok.
            .and_then(|(version_str, _)| version_str.parse::<u64>().ok());
        match self {
            Self::V1 => file_number,
            Self::V2 => file_number.map(|v| u64::MAX - v),
        }
    }

    /// Parse a detached version from a filename like `d123456.manifest`.
    ///
    /// Returns the full version number with the detached mask bit set.
    pub fn parse_detached_version(filename: &str) -> Option<u64> {
        if !filename.starts_with(DETACHED_VERSION_PREFIX) {
            return None;
        }
        let without_prefix = &filename[DETACHED_VERSION_PREFIX.len()..];
        without_prefix
            .split_once('.')
            .and_then(|(version_str, _)| version_str.parse::<u64>().ok())
    }

    pub fn detect_scheme(filename: &str) -> Option<Self> {
        if filename.starts_with(DETACHED_VERSION_PREFIX) {
            // Currently, detached versions must imply V2
            return Some(Self::V2);
        }
        if filename.ends_with(MANIFEST_EXTENSION) {
            const V2_LEN: usize = 20 + 1 + MANIFEST_EXTENSION.len();
            if filename.len() == V2_LEN {
                Some(Self::V2)
            } else {
                Some(Self::V1)
            }
        } else {
            None
        }
    }

    /// Parse the original version of a staging object named by the commit protocol.
    #[doc(hidden)]
    pub fn parse_staging_version(filename: &str) -> Option<u64> {
        let uuid_start = filename.len().checked_sub(uuid::fmt::Hyphenated::LENGTH)?;
        if uuid_start == 0 || filename.as_bytes().get(uuid_start - 1) != Some(&b'-') {
            return None;
        }
        let (Some(manifest_filename), Some(uuid_suffix)) =
            (filename.get(..uuid_start - 1), filename.get(uuid_start..))
        else {
            return None;
        };

        if uuid::Uuid::parse_str(uuid_suffix).is_err() {
            return None;
        }
        Self::parse_detached_version(manifest_filename)
            .or_else(|| Self::detect_scheme(manifest_filename)?.parse_version(manifest_filename))
    }

    pub fn detect_scheme_staging(filename: &str) -> Self {
        // We shouldn't have to worry about detached versions here since there is no
        // such thing as "detached" and "staged" at the same time.
        if filename.chars().nth(20) == Some('.') {
            Self::V2
        } else {
            Self::V1
        }
    }
}

/// Migrate all V1 manifests to V2 naming scheme.
///
/// This function will rename all V1 manifests to V2 naming scheme.
///
/// This function is idempotent, and can be run multiple times without
/// changing the state of the object store.
///
/// However, it should not be run while other concurrent operations are happening.
/// And it should also run until completion before resuming other operations.
pub async fn migrate_scheme_to_v2(storage: &Storage, dataset_base: &Path) -> Result<()> {
    storage
        .list(Some(&dataset_base.clone().join(VERSIONS_DIR)))
        .try_filter(|res| {
            let res = if let Some(filename) = res.location.filename() {
                ManifestNamingScheme::detect_scheme(filename) == Some(ManifestNamingScheme::V1)
            } else {
                false
            };
            future::ready(res)
        })
        .try_for_each_concurrent(storage.io_parallelism(), |meta| async move {
            let filename = meta.location.filename().unwrap();
            let version = ManifestNamingScheme::V1.parse_version(filename).unwrap();
            let path = ManifestNamingScheme::V2.manifest_path(dataset_base, version);
            storage.rename(&meta.location, &path).await?;
            Ok(())
        })
        .await?;

    Ok(())
}

/// Function that writes the manifest to the object store.
///
/// Returns the size of the written manifest.
pub type ManifestWriter = for<'a> fn(
    storage: &'a Storage,
    manifest: &'a mut Manifest,
    indices: Option<Vec<IndexMetadata>>,
    path: &'a Path,
    transaction: Option<Transaction>,
) -> BoxFuture<'a, Result<WriteResult>>;

/// Canonical manifest writer; its function item type exactly matches `ManifestWriter`.
/// Rationale: keep a crate-local writer implementation so call sites can pass this function
/// directly without non-primitive casts or lifetime coercions.
pub fn write_manifest_file_to_path<'a>(
    storage: &'a Storage,
    manifest: &'a mut Manifest,
    indices: Option<Vec<IndexMetadata>>,
    path: &'a Path,
    transaction: Option<Transaction>,
) -> BoxFuture<'a, Result<WriteResult>> {
    Box::pin(async move {
        let mut writer = ObjectWriter::new(storage, path).await?;
        let res = finish_manifest_write(&mut writer, manifest, indices, transaction).await?;
        audit_manifest_write(path, manifest.version, res.size);
        debug!(
            version = manifest.version,
            size_bytes = res.size,
            path = path.to_string(),
            "wrote dataset manifest"
        );
        Ok(res)
    })
}

/// Write an admitted manifest through the handler's native staging path.
#[doc(hidden)]
pub fn write_staged_manifest_file_to_path<'a>(
    storage: &'a Storage,
    manifest: &'a mut Manifest,
    indices: Option<Vec<IndexMetadata>>,
    path: &'a Path,
    transaction: Option<Transaction>,
) -> BoxFuture<'a, Result<WriteResult>> {
    Box::pin(async move {
        let write = storage.staged_manifest_write().ok_or_else(|| {
            Error::not_supported(
                "bounded manifest publication requires the handler's native storage view",
            )
        })?;
        let (mut writer, stage) = storage
            .create_staged_with_resources(path, write.resources.clone())
            .await?;
        let result = finish_manifest_write(writer.as_mut(), manifest, indices, transaction).await?;
        drop(writer);
        write.stage(stage)?;
        audit_manifest_write(path, manifest.version, result.size);
        Ok(result)
    })
}

fn audit_manifest_write(path: &Path, version: u64, size: usize) {
    info!(target: TRACE_FILE_AUDIT, mode=AUDIT_MODE_CREATE, r#type=AUDIT_TYPE_MANIFEST, path = path.to_string(), size_bytes = size, version = version);
}

async fn finish_manifest_write(
    writer: &mut dyn Writer,
    manifest: &mut Manifest,
    indices: Option<Vec<IndexMetadata>>,
    transaction: Option<Transaction>,
) -> Result<WriteResult> {
    let pos = write_manifest(writer, manifest, indices, transaction).await?;
    writer
        .write_magics(pos, MAJOR_VERSION, MINOR_VERSION, MAGIC)
        .await?;
    writer.shutdown().await
}

/// Tag names grouped by branch and version. The same name can protect
/// different snapshots in storage and in the catalog.
pub type VersionTags = HashMap<String, HashMap<u64, HashSet<String>>>;

#[derive(Debug, Clone)]
pub struct ManifestLocation {
    /// The version the manifest corresponds to.
    pub version: u64,
    /// Path of the manifest file, relative to the table root.
    pub path: Path,
    /// Size, in bytes, of the manifest file. If it is not known, this field should be `None`.
    pub size: Option<u64>,
    /// Naming scheme of the manifest file.
    pub naming_scheme: ManifestNamingScheme,
    /// Optional opaque object generation token observed at `path`.
    ///
    /// An ETag is not necessarily a content checksum and may change when an
    /// object is rewritten with identical bytes. In particular, S3 Express
    /// returns an object-specific opaque value. Callers must not treat it as a
    /// content checksum, logical manifest identity, or dataset-incarnation
    /// identity. The generic
    /// [`ExternalManifestStore`](crate::io::commit::external_manifest::ExternalManifestStore)
    /// workflow therefore neither persists nor validates it: COPY and external
    /// index publication are not atomic, so an otherwise correct equivalent
    /// materialization can make a stored token stale before it is published.
    ///
    /// When present, the token still distinguishes the physical object
    /// generation observed by this caller and can prevent reuse of an older
    /// cached Dataset at the same URI and version. Conversely, `None` must not
    /// be interpreted as proof that two observations belong to the same dataset
    /// incarnation.
    pub e_tag: Option<String>,
    /// A token unique to this manifest record in the commit handler's store,
    /// where it keeps one (`ExternalManifestStore::get_identity`). A dataset
    /// recreated at the same version has a different one.
    pub identity: Option<String>,
    /// When the manifest object was last written, if the listing reported it.
    ///
    /// This is the object's write time, not `Manifest::timestamp`, which is the
    /// logical commit time recorded inside the manifest. They agree closely in normal
    /// operation but are not the same value: rewriting an object by copy or migration
    /// moves this and leaves the commit time alone. Callers that need the commit time
    /// must read the manifest.
    ///
    /// Populated by listings that see `ObjectMeta`; `None` when the location was
    /// resolved by another route, such as probing a known version.
    pub last_modified: Option<DateTime<Utc>>,
}

impl ManifestLocation {
    /// Build a location from an external store's registered final or staging path.
    ///
    /// ```
    /// use lance_table::io::commit::{ManifestLocation, ManifestNamingScheme};
    /// let location = ManifestLocation::from_external_path(3, "table/_versions/3.manifest")?;
    /// assert_eq!(location.naming_scheme, ManifestNamingScheme::V1);
    /// # Ok::<(), lance_core::Error>(())
    /// ```
    pub fn from_external_path(version: u64, path: &str) -> Result<Self> {
        let path = Path::parse(path).map_err(|e| Error::invalid_input(e.to_string()))?;
        let naming_scheme = external_manifest::detect_naming_scheme_from_path(&path)?;
        Ok(Self {
            version,
            path,
            naming_scheme,
            size: None,
            e_tag: None,
            identity: None,
            last_modified: None,
        })
    }
}

impl TryFrom<ObjectMeta> for ManifestLocation {
    type Error = Error;

    fn try_from(meta: ObjectMeta) -> Result<Self> {
        let filename = meta.location.filename().ok_or_else(|| {
            Error::internal("ObjectMeta location does not have a filename".to_string())
        })?;
        let scheme = ManifestNamingScheme::detect_scheme(filename)
            .ok_or_else(|| Error::internal(format!("Invalid manifest filename: '{}'", filename)))?;
        let version = scheme
            .parse_version(filename)
            .ok_or_else(|| Error::internal(format!("Invalid manifest filename: '{}'", filename)))?;
        Ok(Self {
            version,
            path: meta.location,
            size: Some(meta.size),
            naming_scheme: scheme,
            e_tag: meta.e_tag,
            identity: None,
            last_modified: Some(meta.last_modified),
        })
    }
}

/// Get the latest manifest path.
///
/// - Local filesystem: a single directory read.
/// - Stores where listing is not lexicographically ordered (e.g. S3 Express):
///   the version hint (read the hint file, then probe higher versions with
///   HEADs), falling back to a listing if the hint is missing or stale. A full
///   listing on these stores is O(n) in the number of versions.
/// - Lexicographically ordered stores (e.g. S3 Standard, GCS): the listing
///   already resolves the latest version in roughly one request.
async fn current_manifest_path(storage: &Storage, base: &Path) -> Result<ManifestLocation> {
    if storage.has_direct_local_paths() {
        if let Ok(Some(location)) = current_manifest_local(base) {
            return Ok(location);
        }
    } else if uses_version_hint(storage)
        && let Some(location) = read_version_hint_and_probe(storage, base).await
    {
        return Ok(location);
    }

    resolve_version_from_listing(storage, base).await
}

/// JSON body of the version hint file: `{"version":N}`.
#[derive(serde::Serialize, serde::Deserialize)]
struct VersionHint {
    version: u64,
}

/// Set `LANCE_USE_VERSION_HINT=0` (or `false`) to globally disable the version
/// hint — writers stop emitting the hint file and readers stop consulting it,
/// falling back to plain listing. Intended as a benchmark/escape-hatch knob;
/// the hint is on by default.
const VERSION_HINT_ENV: &str = "LANCE_USE_VERSION_HINT";

fn version_hint_globally_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| match std::env::var(VERSION_HINT_ENV) {
        Ok(v) => !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off"
        ),
        Err(_) => true,
    })
}

/// Whether this object store benefits from a version hint.
///
/// On stores where listing is lexicographically ordered (S3 Standard, GCS,
/// Azure, ...) the latest version is already resolved in roughly one request,
/// so the hint would only add a write per commit for nothing. We write (and
/// read) it only on stores where listing is not lexicographically ordered —
/// S3 Express and the local filesystem. Can be force-disabled with the
/// `LANCE_USE_VERSION_HINT=0` environment variable.
pub fn uses_version_hint(storage: &Storage) -> bool {
    version_hint_globally_enabled() && !storage.list_is_lexically_ordered
}

/// Path to the JSON version hint file for a dataset.
fn version_hint_path(base: &Path) -> Path {
    base.clone().join(VERSIONS_DIR).join(VERSION_HINT_FILE)
}

/// Write the version hint file after a successful commit.
///
/// The hint is stored as JSON: `{"version":N}`. This write is best-effort —
/// failures are logged and ignored, since the hint only accelerates reads and
/// never affects correctness (readers verify the hinted version and probe
/// upward from there). It is a no-op for detached versions and for stores that
/// do not benefit from a hint (see [`uses_version_hint`]).
/// Local write failures on Windows are logged at debug level, since readers
/// holding the hint open can prevent replacement.
pub async fn write_version_hint(storage: &Storage, base: &Path, version: u64) {
    if is_detached_version(version) || !uses_version_hint(storage) {
        return;
    }
    let hint_path = version_hint_path(base);
    let content = serde_json::to_vec(&VersionHint { version }).expect("serialize version hint");
    if let Err(e) = storage.put(&hint_path, content.as_slice()).await {
        if cfg!(windows) && storage.is_local() {
            debug!("Failed to write version hint file for version {version}: {e}");
        } else {
            tracing::warn!("Failed to write version hint file for version {version}: {e}");
        }
    }
}

/// Read the latest version from the hint file, or `None` if it does not exist
/// or cannot be parsed.
async fn read_version_from_hint(storage: &Storage, base: &Path) -> Option<u64> {
    read_version_hint(storage, base).await.ok().flatten()
}

/// Read the version hint for retention planning, distinguishing absence from
/// storage and decoding failures. A missing hint returns `Ok(None)`.
///
/// ```
/// # use lance_core::Result;
/// # use lance_io::storage::Storage;
/// # use lance_io::storage::Path;
/// # use lance_table::io::commit::read_version_hint;
/// # async fn example(store: &Storage, base: &Path) -> Result<()> {
/// let version = read_version_hint(store, base).await?;
/// # Ok(())
/// # }
/// ```
pub async fn read_version_hint(storage: &Storage, base: &Path) -> Result<Option<u64>> {
    let result = match storage.read_object(&version_hint_path(base)).await {
        Ok(result) => result,
        Err(StorageError::NotFound { .. }) => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    let bytes = result.bytes().await?;
    let hint = serde_json::from_slice::<VersionHint>(&bytes).map_err(|error| {
        Error::invalid_input(format!(
            "Invalid version hint at {}: {error}",
            version_hint_path(base)
        ))
    })?;
    Ok(Some(hint.version))
}

/// Read the version hint and probe upward to find the true latest manifest.
///
/// Returns `None` if the hint file is missing, the hinted version no longer
/// exists, or any error occurred — callers should fall back to listing.
async fn read_version_hint_and_probe(storage: &Storage, base: &Path) -> Option<ManifestLocation> {
    let hint_version = read_version_from_hint(storage, base).await?;
    let (version, scheme, mut probed) = probe_versions_upward(storage, base, hint_version)
        .await
        .ok()
        .flatten()?;
    // `probed` is non-empty and its last entry is the highest version found.
    let (_, meta) = probed.pop()?;
    Some(ManifestLocation {
        version,
        path: scheme.manifest_path(base, version),
        size: Some(meta.size),
        naming_scheme: scheme,
        e_tag: meta.e_tag,
        identity: None,
        last_modified: None,
    })
}

/// Maximum version gap between the hint and the read version for which we use
/// the hint-based parallel-HEAD path; beyond this a single (paginated) listing
/// is cheaper, so callers fall back to it.
const MAX_HINT_PROBE_GAP: u64 = 1000;

/// Probe `from_version`, then `from_version + 1`, `+ 2`, ... with HEAD requests
/// until one is not found.
///
/// Assumes attached versions are contiguous above `from_version` (true in
/// practice: every commit increments by one, and cleanup only removes *old*
/// versions, never ones newer than the latest). A `NotFound` therefore marks
/// the end of the history.
///
/// - `Ok(Some((true_latest_version, naming_scheme, [(version, meta), ...])))`:
///   the vec covers every version from `from_version` through the true latest
///   in ascending order.
/// - `Ok(None)`: `from_version` itself does not exist (a `NotFound` for both
///   naming schemes) — i.e. the hint pointed past the end.
/// - `Err(_)`: a transient object-store error was hit, so the probed range may
///   be incomplete; callers should fall back to a full listing rather than
///   trust a possibly-stale result.
async fn probe_versions_upward(
    storage: &Storage,
    base: &Path,
    from_version: u64,
) -> Result<Option<(u64, ManifestNamingScheme, Vec<(u64, ObjectMeta)>)>> {
    // Newer datasets use V2; fall back to V1 if the V2 path is not found.
    let mut scheme = ManifestNamingScheme::V2;
    let meta = match storage
        .stat(&scheme.manifest_path(base, from_version))
        .await
    {
        Ok(meta) => meta,
        Err(StorageError::NotFound { .. }) => {
            scheme = ManifestNamingScheme::V1;
            match storage
                .stat(&scheme.manifest_path(base, from_version))
                .await
            {
                Ok(meta) => meta,
                Err(StorageError::NotFound { .. }) => return Ok(None),
                Err(e) => return Err(e.into()),
            }
        }
        Err(e) => return Err(e.into()),
    };

    let mut probed = vec![(from_version, meta)];
    let mut version = from_version;
    loop {
        let next = version + 1;
        match storage.stat(&scheme.manifest_path(base, next)).await {
            Ok(meta) => {
                probed.push((next, meta));
                version = next;
            }
            // NotFound means we found the latest version.
            Err(StorageError::NotFound { .. }) => break,
            // A transient error means a newer version might exist that we
            // failed to observe — surface it so callers fall back to listing.
            Err(e) => return Err(e.into()),
        }
    }
    Ok(Some((version, scheme, probed)))
}

/// List manifest locations with version `> since_version` using the version
/// hint, in descending order of version.
///
/// Returns `None` if the hint is missing or stale enough that this is not
/// usable — callers should fall back to a full listing. `Some(vec![])` is the
/// fast path where the hint confirms there are no new versions.
async fn list_manifests_since_version_with_hint(
    storage: &Storage,
    base: &Path,
    since_version: u64,
) -> Option<Vec<ManifestLocation>> {
    let hint_version = read_version_from_hint(storage, base).await?;

    // A reader that is very far behind is cheaper to serve with one paginated
    // listing than with thousands of HEADs.
    if hint_version.saturating_sub(since_version) > MAX_HINT_PROBE_GAP {
        return None;
    }

    // If the hint is not newer than the read version, the only versions that
    // could exist are right above it; otherwise start at the hint.
    let probe_from = if hint_version > since_version {
        hint_version
    } else {
        since_version + 1
    };

    let (scheme, probed) = match probe_versions_upward(storage, base, probe_from).await {
        Ok(Some((_true_latest, scheme, probed))) => (scheme, probed),
        // Nothing at `probe_from`. If we were probing from the hint, the hint
        // is stale — bail to a full listing. If we were probing from
        // `since_version + 1`, there are simply no new versions.
        Ok(None) if hint_version > since_version => return None,
        Ok(None) => return Some(Vec::new()),
        // Transient error: don't trust the hint path, fall back to listing.
        Err(_) => return None,
    };

    let mut locations: Vec<ManifestLocation> = probed
        .into_iter()
        .filter(|(v, _)| *v > since_version)
        .map(|(version, meta)| ManifestLocation {
            version,
            path: scheme.manifest_path(base, version),
            size: Some(meta.size),
            naming_scheme: scheme,
            e_tag: meta.e_tag,
            identity: None,
            last_modified: None,
        })
        .collect();

    // Fill the gap between `since_version` and the hint with HEADs (the probe
    // above already covered `hint_version` and up). The range is contiguous, so
    // any error here (including a `NotFound`) means we can't trust the hint path
    // — fall back to a full listing.
    if hint_version > since_version + 1 {
        let gap_locations: Vec<ManifestLocation> =
            futures::stream::iter((since_version + 1)..hint_version)
                .map(|version| async move {
                    storage
                        .stat(&scheme.manifest_path(base, version))
                        .await
                        .map(|meta| ManifestLocation {
                            version,
                            path: scheme.manifest_path(base, version),
                            size: Some(meta.size),
                            naming_scheme: scheme,
                            e_tag: meta.e_tag,
                            identity: None,
                            last_modified: None,
                        })
                })
                .buffer_unordered(storage.io_parallelism())
                .try_collect()
                .await
                .ok()?;
        locations.extend(gap_locations);
    }

    locations.sort_by_key(|loc| std::cmp::Reverse(loc.version));
    Some(locations)
}

/// Resolve the latest manifest by listing the versions directory.
async fn resolve_version_from_listing(storage: &Storage, base: &Path) -> Result<ManifestLocation> {
    let versions_dir = base.clone().join(VERSIONS_DIR);
    let probe =
        storage.try_list_with_first_page_limit(versions_dir.clone(), MANIFEST_FIRST_PAGE_LIMIT);
    let mut manifests = list_manifests_with_v2_probe(probe, || storage.list(Some(&versions_dir)));
    let mut latest = manifests
        .try_next()
        .await?
        .ok_or_else(|| Error::not_found(versions_dir.to_string()))?;

    // The first attached V2 key on a lexically ordered store is the newest.
    // V1 names and unordered listings require comparing numeric versions.
    if latest.naming_scheme != ManifestNamingScheme::V2 || !storage.list_is_lexically_ordered {
        while let Some(location) = manifests.try_next().await? {
            if location.naming_scheme != latest.naming_scheme {
                return Err(Error::internal(format!(
                    "Found multiple manifest naming schemes in the same directory: {:?} and {:?}. \
                     Use `migrate_manifest_paths_v2` to migrate the directory.",
                    latest.naming_scheme, location.naming_scheme
                )));
            }
            if location.version > latest.version {
                latest = location;
            }
        }
    }
    latest.last_modified = None;
    Ok(latest)
}

// This is an optimized function that searches for the latest manifest. In
// object_store, list operations lookup metadata for each file listed. This
// method only gets the metadata for the found latest manifest.
fn current_manifest_local(base: &Path) -> std::io::Result<Option<ManifestLocation>> {
    let path = lance_io::local::to_local_path(&base.clone().join(VERSIONS_DIR));
    let entries = std::fs::read_dir(path)?;

    let mut latest_entry: Option<(u64, DirEntry, ManifestNamingScheme)> = None;

    let mut scheme: Option<ManifestNamingScheme> = None;

    for entry in entries {
        let entry = entry?;
        let filename_raw = entry.file_name();
        let filename = filename_raw.to_string_lossy();

        let Some(entry_scheme) = ManifestNamingScheme::detect_scheme(&filename) else {
            // Need to ignore temporary files, such as
            // .tmp_7.manifest_9c100374-3298-4537-afc6-f5ee7913666d
            continue;
        };

        if let Some(scheme) = scheme {
            if scheme != entry_scheme {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "Found multiple manifest naming schemes in the same directory: {:?} and {:?}",
                        scheme, entry_scheme
                    ),
                ));
            }
        } else {
            scheme = Some(entry_scheme);
        }

        let Some(version) = entry_scheme.parse_version(&filename) else {
            continue;
        };

        if let Some((latest_version, _, _)) = &latest_entry {
            if version > *latest_version {
                latest_entry = Some((version, entry, entry_scheme));
            }
        } else {
            latest_entry = Some((version, entry, entry_scheme));
        }
    }

    if let Some((version, entry, naming_scheme)) = latest_entry {
        // Use `fs::metadata` rather than `DirEntry::metadata`: the latter does
        // not follow symlinks (e.g., lstat on Unix) and would return the
        // symlink path length and link metadata instead of the target manifest
        // file's metadata.
        let metadata = std::fs::metadata(entry.path())?;
        if !metadata.is_file() {
            return Ok(None);
        }
        Ok(Some(ManifestLocation {
            version,
            path: naming_scheme.manifest_path(base, version),
            size: Some(metadata.len()),
            naming_scheme,
            e_tag: Some(get_etag(&metadata)),
            identity: None,
            last_modified: None,
        }))
    } else {
        Ok(None)
    }
}

fn list_manifests<'a>(
    base_path: &Path,
    storage: &'a Storage,
) -> BoxStream<'a, Result<ManifestLocation>> {
    attached_manifest_locations(storage.list(Some(&base_path.clone().join(VERSIONS_DIR))))
}

fn attached_manifest_locations(
    objects: BoxStream<'_, StorageResult<ObjectMeta>>,
) -> BoxStream<'_, Result<ManifestLocation>> {
    objects
        .map_err(Error::from)
        .try_filter_map(|meta| future::ready(Ok(ManifestLocation::try_from(meta).ok())))
        .boxed()
}

fn list_manifests_with_v2_probe<'a>(
    probe: Option<BoxStream<'a, StorageResult<ObjectMeta>>>,
    list: impl FnOnce() -> BoxStream<'a, StorageResult<ObjectMeta>> + Send + 'a,
) -> BoxStream<'a, Result<ManifestLocation>> {
    let Some(probe) = probe else {
        return attached_manifest_locations(list());
    };
    let mut manifests = attached_manifest_locations(probe).peekable();
    futures::stream::once(async move {
        // A V1 continuation can skip a concurrent commit that sorts before its
        // cursor while returning a newer version that sorts after it. Restart
        // with the ordinary page size before interpreting any V1 history.
        if matches!(
            Pin::new(&mut manifests).peek().await,
            Some(Ok(location)) if location.naming_scheme == ManifestNamingScheme::V1
        ) {
            Either::Left(attached_manifest_locations(list()))
        } else {
            Either::Right(manifests)
        }
    })
    .flatten()
    .boxed()
}

/// Convert object metadata to ManifestLocation for detached manifests.
fn detached_manifest_location_from_meta(meta: ObjectMeta) -> Option<ManifestLocation> {
    let filename = meta.location.filename()?;
    let version = ManifestNamingScheme::parse_detached_version(filename)?;
    Some(ManifestLocation {
        version,
        path: meta.location,
        size: Some(meta.size),
        naming_scheme: ManifestNamingScheme::V2,
        e_tag: meta.e_tag,
        identity: None,
        last_modified: None,
    })
}

/// List all detached manifest files in the versions directory.
pub fn list_detached_manifests<'a>(
    base_path: &Path,
    storage: &'a Storage,
) -> impl Stream<Item = Result<ManifestLocation>> + 'a {
    let versions_dir = base_path.clone().join(VERSIONS_DIR);
    // Detached names sort after every attached manifest and temporary file, so
    // stores that support a start offset skip those on the server.
    let offset = versions_dir.clone().join(DETACHED_VERSION_PREFIX);
    storage
        .list_with_options(
            Some(&versions_dir),
            ListOptions::default().with_offset(offset),
        )
        .map_err(Error::from)
        .filter_map(|obj_meta| {
            futures::future::ready(
                obj_meta
                    .map(detached_manifest_location_from_meta)
                    .transpose(),
            )
        })
        .boxed()
}

pub(crate) fn make_staging_manifest_path(base: &Path) -> Result<Path> {
    let id = uuid::Uuid::new_v4().to_string();
    Path::parse(format!("{base}-{id}")).map_err(|e| Error::io_source(Box::new(e)))
}

#[cfg(feature = "dynamodb")]
const DDB_URL_QUERY_KEY: &str = "ddbTableName";

/// Object-store listing of `_versions/`; the `CommitHandler` defaults.
pub(crate) fn default_list_manifest_locations<'a>(
    base_path: &Path,
    storage: &'a Storage,
    sorted_descending: bool,
) -> BoxStream<'a, Result<ManifestLocation>> {
    let locations = list_manifests(base_path, storage);
    if sorted_descending {
        latest_first(locations, storage.list_is_lexically_ordered)
    } else {
        locations
    }
}

/// Physical candidates for numbered checkout before namespace registration.
/// Filter before inferring the order. A nested V2 registration can sort ahead
/// of a V1 history, whose filenames require numeric sorting.
#[doc(hidden)]
pub fn list_canonical_manifests<'a>(
    base_path: &'a Path,
    storage: &'a Storage,
    before: Option<u64>,
) -> BoxStream<'a, Result<ManifestLocation>> {
    let locations = list_manifests(base_path, storage)
        .try_filter(move |location| {
            future::ready(
                before.is_none_or(|upper| location.version < upper)
                    && location.path
                        == location
                            .naming_scheme
                            .manifest_path(base_path, location.version),
            )
        })
        .boxed();
    latest_first(locations, storage.list_is_lexically_ordered)
}

fn latest_first(
    locations: BoxStream<'_, Result<ManifestLocation>>,
    list_is_lexically_ordered: bool,
) -> BoxStream<'_, Result<ManifestLocation>> {
    async fn sort_stream(
        input_stream: impl futures::Stream<Item = Result<ManifestLocation>> + Unpin,
    ) -> Result<impl Stream<Item = Result<ManifestLocation>> + Unpin> {
        let mut locations = input_stream.try_collect::<Vec<_>>().await?;
        // During a naming migration, numbered checkout prefers V2 at equal versions.
        locations.sort_by_key(|m| {
            (
                std::cmp::Reverse(m.version),
                m.naming_scheme == ManifestNamingScheme::V1,
            )
        });
        Ok(futures::stream::iter(locations.into_iter().map(Ok)))
    }

    // If the object store supports lexicographically ordered lists and
    // the naming scheme is V2, we can use an optimized list operation.
    if list_is_lexically_ordered {
        // We don't know the naming scheme until we see the first manifest.
        let mut peekable = locations.peekable();

        futures::stream::once(async move {
            let naming_scheme = match Pin::new(&mut peekable).peek().await {
                Some(Ok(m)) => m.naming_scheme,
                // If we get an error or no manifests are found, we default
                // to V2 naming scheme, since it doesn't matter.
                Some(Err(_)) => ManifestNamingScheme::V2,
                None => ManifestNamingScheme::V2,
            };

            if naming_scheme == ManifestNamingScheme::V2 {
                // If the first manifest is V2, we can use the optimized list operation.
                Ok(Either::Left(peekable))
            } else {
                sort_stream(peekable).await.map(Either::Right)
            }
        })
        .try_flatten()
        .boxed()
    } else {
        // If the object store does not support lexicographically ordered lists,
        // we need to sort the manifests in memory. Systems where this isn't
        // supported (local fs, S3 express) are typically fast enough
        // that this is not a problem.
        futures::stream::once(sort_stream(locations))
            .try_flatten()
            .boxed()
    }
}

pub(crate) fn default_list_manifest_locations_since<'a>(
    base_path: &Path,
    storage: &'a Storage,
    since_version: u64,
) -> BoxStream<'a, Result<ManifestLocation>> {
    if !uses_version_hint(storage) {
        let versions_dir = base_path.clone().join(VERSIONS_DIR);
        let probe = storage
            .try_list_with_first_page_limit(versions_dir.clone(), MANIFEST_CATCH_UP_PAGE_LIMIT);
        let manifests =
            list_manifests_with_v2_probe(probe, move || storage.list(Some(&versions_dir)));
        return latest_first(manifests, storage.list_is_lexically_ordered)
            .try_take_while(move |loc| future::ready(Ok(loc.version > since_version)))
            .boxed();
    }

    let base_path = base_path.clone();
    futures::stream::once(async move {
        let locations = match list_manifests_since_version_with_hint(
            storage,
            &base_path,
            since_version,
        )
        .await
        {
            Some(locations) => locations,
            None => {
                let mut locations = list_manifests(&base_path, storage)
                    .try_collect::<Vec<_>>()
                    .await?;
                locations.retain(|loc| loc.version > since_version);
                locations.sort_by_key(|loc| std::cmp::Reverse(loc.version));
                locations
            }
        };
        Ok::<_, Error>(futures::stream::iter(locations.into_iter().map(Ok)))
    })
    .try_flatten()
    .boxed()
}

/// What a handler has established about its entire initial publication call.
#[doc(hidden)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum InitialManifestPublication {
    #[default]
    Unverified,
    NotPublished,
    Published,
}

/// Registered versions and their manifest timestamps, newest version first.
/// A listing error stops traversal immediately. A manifest read error only
/// applies once lookup reaches that version, after any newer storage-only gap.
#[doc(hidden)]
pub type VersionTimestamps<'a> = BoxStream<'a, Result<(u64, Result<DateTime<Utc>>)>>;

/// A registered read is polled only after its version enters a page.
#[doc(hidden)]
pub type RegisteredManifest<'a> = BoxFuture<'a, Result<(ManifestLocation, Manifest)>>;

#[doc(hidden)]
pub type RegisteredManifestPages<'a> =
    BoxStream<'a, Result<BoxStream<'a, Result<(u64, RegisteredManifest<'a>)>>>>;

/// Catalog responsible for protecting a table's tagged snapshots.
#[lance_derive::async_trait]
pub trait VersionTagResolver: Send + Sync {
    /// Namespace identity, table identifier and storage root used for commits.
    fn table_identity(&self) -> (String, &[String], &Path);

    /// Whether storage alone accounts for all versions and their files.
    /// Return false if deleting a manifest can leave a catalog record behind.
    ///
    /// ```
    /// use lance_table::io::commit::VersionTagResolver;
    /// fn requires_catalog_retirement(resolver: &dyn VersionTagResolver) -> bool {
    ///     !resolver.versions_derived_from_storage()
    /// }
    /// ```
    fn versions_derived_from_storage(&self) -> bool {
        false
    }

    /// Descending registrations for read-only history, separate from physical
    /// inventory. Defer manifest I/O so skipped records require no reads.
    #[doc(hidden)]
    fn registered_pages<'a>(
        &'a self,
        _base: &'a Path,
        _uri: &'a str,
        _store: &'a Storage,
        _registry: Arc<StorageRegistry>,
        _params: Option<&'a StorageParams>,
    ) -> Option<RegisteredManifestPages<'a>> {
        None
    }

    /// Stream independently registered snapshots in descending version order
    /// for timestamp lookup. None retains the handler's physical listing.
    /// This read-only view must never be used as a maintenance inventory.
    #[doc(hidden)]
    fn registered_timestamps<'a>(
        &'a self,
        _base: &'a Path,
        _uri: &'a str,
        _store: &'a Storage,
        _registry: Arc<StorageRegistry>,
        _params: Option<&'a StorageParams>,
    ) -> Option<VersionTimestamps<'a>> {
        None
    }

    /// Merge catalog tags into the storage inventory and resolve each pinned
    /// snapshot once. An incomplete inventory must fail maintenance.
    async fn resolve_version_tags(
        &self,
        table_uri: &str,
        storage: &Storage,
        registry: &StorageRegistry,
        store_params: Option<&StorageParams>,
        tags: &mut VersionTags,
    ) -> Result<Vec<(String, ManifestLocation)>>;
}

// Storage-backed handlers expose only numbered checkout paths to readers.
// Their maintenance inventories must still include noncanonical objects.
macro_rules! storage_history {
    () => {
        fn cleanup_manifest<'a>(
            &'a self,
            base: &'a Path,
            listed: &'a ManifestLocation,
            storage: &'a Storage,
        ) -> BoxFuture<'a, Result<Option<ManifestLocation>>> {
            Box::pin(async move {
                // Numbered checkout prefers V2. Avoid an extra HEAD in the common case.
                if listed.path == ManifestNamingScheme::V2.manifest_path(base, listed.version) {
                    return Ok(Some(listed.clone()));
                }
                let resolved = default_resolve_version(base, listed.version, storage).await?;
                Ok((resolved.path == listed.path).then_some(resolved))
            })
        }

        fn list_history_locations<'a>(
            &'a self,
            base: &'a Path,
            store: &'a Storage,
        ) -> BoxStream<'a, Result<ManifestLocation>> {
            list_canonical_manifests(base, store, None)
        }
    };
}

/// Handle commits that prevent conflicting writes.
///
/// Commit implementations ensure that if there are multiple concurrent writers
/// attempting to write the next version of a table, only one will win. In order
/// to work, all writers must use the same commit handler type.
/// This trait is also responsible for resolving where the manifests live.
///
// TODO: pub(crate)
#[lance_derive::async_trait]
#[allow(clippy::too_many_arguments)]
pub trait CommitHandler: Debug + Send + Sync {
    /// Catalog that manages tagged versions, if any. Commit decorators must
    /// forward this method so a write cannot bypass the table's catalog.
    ///
    /// ```
    /// use lance_table::io::commit::{CommitHandler, ConditionalPutCommitHandler};
    /// assert!(ConditionalPutCommitHandler.version_tag_resolver().is_none());
    /// ```
    fn version_tag_resolver(&self) -> Option<&dyn VersionTagResolver> {
        None
    }

    /// A successful commit returns the generation from the final-path write.
    #[doc(hidden)]
    fn returns_written_manifest_etag(&self) -> bool {
        false
    }

    /// Reject a write before the commit stages transaction or manifest files.
    /// A read-only handler can return its usual write error here.
    ///
    /// ```
    /// use lance_table::io::commit::{CommitHandler, ConditionalPutCommitHandler};
    /// assert!(ConditionalPutCommitHandler.check_can_commit().is_ok());
    /// ```
    fn check_can_commit(&self) -> Result<()> {
        Ok(())
    }

    /// Whether a pending write to a manifest key can never replace an existing manifest.
    /// This lets a writer reclaim its files after reading another writer's manifest.
    /// A lock around an unconditional PUT is insufficient: a timed-out PUT can finish
    /// after the lock is released.
    ///
    /// ```
    /// use lance_table::io::commit::{CommitHandler, ConditionalPutCommitHandler};
    /// assert!(ConditionalPutCommitHandler.is_manifest_write_once());
    /// ```
    fn is_manifest_write_once(&self) -> bool {
        false
    }

    /// Whether this handler supports admitted publication on native local storage.
    ///
    /// An implementation opting in must use the supplied manifest writer and
    /// storage view, and publish its temporary file through the storage view's
    /// accounted final handoff. Delegating to a handler that preserves this
    /// path also satisfies the contract.
    fn supports_bounded_local_manifest_publication(&self) -> bool {
        false
    }

    /// Whether a not-found result from [`Self::resolve_version_location`] is
    /// definitive immediately after a commit attempt.
    ///
    /// Handlers backed by an eventually consistent or external source of
    /// truth should keep the conservative default. This prevents callers from
    /// deleting files that a newly committed manifest may reference while the
    /// manifest is not yet visible through the resolver.
    fn is_version_not_found_definitive(&self) -> bool {
        false
    }

    /// Whether an error should still be returned after readback proves that
    /// the manifest from the current commit attempt landed.
    ///
    /// The conservative default preserves errors from custom handlers. Built-in
    /// object-store handlers override this because their commit errors may be
    /// ambiguous transport failures whose successful outcome is authoritative.
    fn propagate_commit_error_after_success(&self) -> bool {
        true
    }

    async fn resolve_latest_location(
        &self,
        base_path: &Path,
        storage: &Storage,
    ) -> Result<ManifestLocation> {
        Ok(current_manifest_path(storage, base_path).await?)
    }

    async fn resolve_version_location(
        &self,
        base_path: &Path,
        version: u64,
        storage: &Storage,
    ) -> Result<ManifestLocation> {
        default_resolve_version(base_path, version, storage).await
    }

    /// Resolve a specific version's manifest location and optionally fuse a
    /// suffix `GET` of the manifest tail in the same round-trip.
    ///
    /// Custom commit handlers keep this default, which delegates directly to
    /// [`Self::resolve_version_location`] without fetching any body bytes.
    #[doc(hidden)]
    async fn resolve_version_location_with_tail(
        &self,
        base_path: &Path,
        version: u64,
        storage: &Storage,
        fetch_tail: bool,
    ) -> Result<(ManifestLocation, Option<PrefetchedManifestTail>)> {
        let _ = fetch_tail;
        let location = self
            .resolve_version_location(base_path, version, storage)
            .await?;
        Ok((location, None))
    }

    /// Resolve the latest manifest location and optionally fuse a suffix `GET`
    /// of the manifest tail when `should_fetch_tail(version)` returns `true`.
    ///
    /// Custom commit handlers keep this default, which delegates directly to
    /// [`Self::resolve_latest_location`] without fetching any body bytes.
    #[doc(hidden)]
    async fn resolve_latest_location_with_tail(
        &self,
        base_path: &Path,
        storage: &Storage,
        should_fetch_tail: &(dyn Fn(u64) -> bool + Sync),
    ) -> Result<(ManifestLocation, Option<PrefetchedManifestTail>)> {
        let _ = should_fetch_tail;
        let location = self.resolve_latest_location(base_path, storage).await?;
        Ok((location, None))
    }

    /// Check whether an attached manifest version exists without loading it.
    ///
    /// The default implementation probes the deterministic manifest path for
    /// the given naming scheme. Commit handlers with an external source of
    /// truth should override this method.
    async fn version_exists(
        &self,
        base_path: &Path,
        version: u64,
        storage: &Storage,
        naming_scheme: ManifestNamingScheme,
    ) -> Result<bool> {
        let path = naming_scheme.manifest_path(base_path, version);
        match storage.stat(&path).await {
            Ok(_) => Ok(true),
            Err(StorageError::NotFound { .. }) => Ok(false),
            Err(e) => Err(e.into()),
        }
    }

    /// Whether `path` is the handler's authoritative location for `version`.
    ///
    /// Cleanup uses this to revalidate staging-shaped manifest candidates that
    /// may not appear in [`Self::list_manifest_locations`]. The default checks
    /// the path selected by [`Self::resolve_cleanup_location`].
    async fn is_manifest_path_authoritative(
        &self,
        base_path: &Path,
        version: u64,
        path: &Path,
        storage: &Storage,
    ) -> Result<bool> {
        match self
            .resolve_cleanup_location(base_path, Some(version), storage)
            .await
        {
            Ok(location) => Ok(location.path == *path),
            Err(error) if error.is_not_found() => Ok(false),
            Err(error) => Err(error),
        }
    }

    /// List detached manifest locations.
    ///
    /// Returns a stream of detached manifest locations in arbitrary order.
    fn list_detached_manifest_locations<'a>(
        &self,
        base_path: &Path,
        storage: &'a Storage,
    ) -> BoxStream<'a, Result<ManifestLocation>> {
        list_detached_manifests(base_path, storage).boxed()
    }

    /// List attached snapshots for local retention, including registered staging
    /// objects that ordinary version discovery can omit.
    #[doc(hidden)]
    fn list_cleanup_manifests<'a>(
        &'a self,
        base: &'a Path,
        storage: &'a Storage,
    ) -> BoxStream<'a, Result<ManifestLocation>> {
        self.list_manifest_locations(base, storage, false)
    }

    /// Locate an anchor, branch source or branch tip without publishing or
    /// repairing a commit. Handlers with repairing checkout paths must override
    /// this method. `None` selects the branch tip.
    ///
    /// # Read-only contract
    ///
    /// This method must not publish, finalize, register, or otherwise repair a
    /// commit. A handler whose [`Self::resolve_version_location`] registers a
    /// missing version must not let the default implementation delegate to it:
    /// a dry-run `cleanup` or `expire_versions(..., explain=True)` would then
    /// publish a version just by inspecting the table. Override this method with
    /// a read-only lookup instead, and override [`Self::cleanup_manifest`] when
    /// listed copies need the same treatment.
    #[doc(hidden)]
    async fn resolve_cleanup_location(
        &self,
        base: &Path,
        version: Option<u64>,
        storage: &Storage,
    ) -> Result<ManifestLocation> {
        match version {
            Some(version) => self.resolve_version_location(base, version, storage).await,
            None => self.resolve_latest_location(base, storage).await,
        }
    }

    /// Return the record backing a listed cleanup snapshot, without repairing
    /// or publishing a commit. A different path requires verifying both copies.
    /// Non-authoritative inventory entries cannot establish ownership.
    ///
    /// A handler that repairs or finalizes a version on read must override this
    /// method too: the default consults [`Self::is_manifest_path_authoritative`],
    /// which resolves through [`Self::resolve_cleanup_location`].
    #[doc(hidden)]
    fn cleanup_manifest<'a>(
        &'a self,
        base: &'a Path,
        listed: &'a ManifestLocation,
        storage: &'a Storage,
    ) -> BoxFuture<'a, Result<Option<ManifestLocation>>> {
        Box::pin(async move {
            let authoritative = self
                .is_manifest_path_authoritative(base, listed.version, &listed.path, storage)
                .await?;
            Ok(authoritative.then(|| listed.clone()))
        })
    }

    /// Descending history for readers. Preserve custom handlers' authoritative
    /// locations unless the handler can distinguish physical backup objects.
    #[doc(hidden)]
    fn list_history_locations<'a>(
        &'a self,
        base: &'a Path,
        store: &'a Storage,
    ) -> BoxStream<'a, Result<ManifestLocation>> {
        self.list_manifest_locations(base, store, true)
    }

    /// If `sorted_descending` is `true`, the stream will yield manifests in descending
    /// order of version. When the object store has a lexicographically
    /// ordered list and the naming scheme is V2, this will use an optimized
    /// list operation. Otherwise, it will list all manifests and sort them
    /// in memory. When `sorted_descending` is `false`, the stream will yield manifests
    /// in arbitrary order.
    fn list_manifest_locations<'a>(
        &self,
        base_path: &Path,
        storage: &'a Storage,
        sorted_descending: bool,
    ) -> BoxStream<'a, Result<ManifestLocation>> {
        default_list_manifest_locations(base_path, storage, sorted_descending)
    }

    /// List manifest locations with version `> since_version`, in descending
    /// order of version.
    ///
    /// On lexically-ordered stores this is the standard listing with early
    /// termination. On non-lexically-ordered stores (e.g. S3 Express) it uses
    /// the version hint to avoid an O(n) listing, falling back to a full
    /// listing if the hint is missing or stale.
    fn list_manifest_locations_since<'a>(
        &self,
        base_path: &Path,
        storage: &'a Storage,
        since_version: u64,
    ) -> BoxStream<'a, Result<ManifestLocation>> {
        if self.version_tag_resolver().is_some() {
            return futures::stream::once(async {
                Err(Error::not_supported_source(
                    "A managed commit handler must list registered manifest locations".into(),
                ))
            })
            .boxed();
        }
        default_list_manifest_locations_since(base_path, storage, since_version)
    }

    /// Commit a manifest using the supplied writer. For admitted local
    /// publication, pass the supplied storage view to the writer. It
    /// carries the resource grant and visibility notification for this attempt.
    ///
    /// This function should return an [CommitError::CommitConflict] if another
    /// transaction has already been committed to the path.
    ///
    /// Lance's own commit paths call [`Self::commit_with_transaction_id`]
    /// instead, which defaults to this method. Override that method to learn
    /// which transaction is being published.
    async fn commit(
        &self,
        manifest: &mut Manifest,
        indices: Option<Vec<IndexMetadata>>,
        base_path: &Path,
        storage: &Storage,
        manifest_writer: ManifestWriter,
        naming_scheme: ManifestNamingScheme,
        transaction: Option<Transaction>,
    ) -> std::result::Result<ManifestLocation, CommitError>;

    /// Like [`Self::commit`], and additionally told which transaction this
    /// attempt publishes.
    ///
    /// At each publication attempt, Lance passes the uuid and read version of
    /// the transaction being attempted (after any rebase for that attempt),
    /// whether or not that transaction is inlined into the manifest.
    ///
    /// `transaction` keeps the meaning it has in [`Self::commit`]: `Some`
    /// embeds the transaction in the manifest, `None` leaves the transaction
    /// section empty because the transaction was written to its own file. An
    /// override must pass it on unchanged and must never substitute `Some` for
    /// `None`.
    ///
    /// The default forwards to [`Self::commit`]. A handler that overrides this
    /// method must still implement [`Self::commit`], which remains required and
    /// is still called by callers that publish without a transaction identity.
    /// A handler that wraps another handler must forward this method as well;
    /// otherwise the inner handler only sees [`Self::commit`]. There is no
    /// counterpart for [`Self::commit_after`].
    async fn commit_with_transaction_id(
        &self,
        manifest: &mut Manifest,
        indices: Option<Vec<IndexMetadata>>,
        base_path: &Path,
        storage: &Storage,
        manifest_writer: ManifestWriter,
        naming_scheme: ManifestNamingScheme,
        transaction: Option<Transaction>,
        _transaction_uuid: &str,
        _read_version: u64,
    ) -> std::result::Result<ManifestLocation, CommitError> {
        self.commit(
            manifest,
            indices,
            base_path,
            storage,
            manifest_writer,
            naming_scheme,
            transaction,
        )
        .await
    }

    /// Commit a manifest whose referenced data files are still uploading behind
    /// `durability_barrier`.
    ///
    /// Implementations MUST NOT publish `manifest` (make it visible to readers)
    /// unless `durability_barrier` resolves to `Ok(())`.
    ///
    /// The default implementation awaits `durability_barrier` first and then
    /// delegates to [`Self::commit_with_transaction_id`], preserving strict
    /// durability for all commit handlers (including single-PUT handlers like
    /// [`ConditionalPutCommitHandler`], which still benefit from overlapping the
    /// data upload with pre-commit `_versions/` catch-up).
    ///
    /// Two-step handlers such as [`RenameCommitHandler`] may override this to
    /// overlap staging the temporary manifest with `durability_barrier`, gating
    /// the final atomic publish on both succeeding.
    #[allow(clippy::too_many_arguments)]
    async fn commit_with_barrier(
        &self,
        manifest: &mut Manifest,
        indices: Option<Vec<IndexMetadata>>,
        base_path: &Path,
        storage: &Storage,
        manifest_writer: ManifestWriter,
        naming_scheme: ManifestNamingScheme,
        transaction: Option<Transaction>,
        transaction_uuid: &str,
        read_version: u64,
        durability_barrier: futures::future::BoxFuture<'static, Result<()>>,
    ) -> std::result::Result<ManifestLocation, CommitError> {
        durability_barrier.await.map_err(CommitError::OtherError)?;
        self.commit_with_transaction_id(
            manifest,
            indices,
            base_path,
            storage,
            manifest_writer,
            naming_scheme,
            transaction,
            transaction_uuid,
            read_version,
        )
        .await
    }

    /// Whether this handler uses the built-in native filesystem publication path
    /// when the resolved store supports it. A wrapper must own its whole
    /// initial publication before reporting a conclusive outcome.
    #[doc(hidden)]
    fn uses_native_initial_publication(&self) -> bool {
        false
    }

    /// Publish the first attached manifest of a new history, including a clone
    /// whose first version is greater than one.
    ///
    /// The default preserves the handler's normal commit and makes no claim
    /// about the outcome of an error. A custom handler must not report a
    /// conclusive loss based on just the last of several publication attempts.
    #[doc(hidden)]
    async fn commit_new_history(
        &self,
        manifest: &mut Manifest,
        indices: Option<Vec<IndexMetadata>>,
        base_path: &Path,
        storage: &Storage,
        manifest_writer: ManifestWriter,
        naming_scheme: ManifestNamingScheme,
        transaction: Option<Transaction>,
        transaction_uuid: &str,
        read_version: u64,
        publication: &mut InitialManifestPublication,
        initial_lock: Option<&InitialHistoryLock>,
    ) -> std::result::Result<ManifestLocation, CommitError> {
        if self.uses_native_initial_publication()
            && let Some(fsync) = storage.native_initial_manifest_fsync()
        {
            return local_initial::commit(
                manifest,
                indices,
                base_path,
                storage,
                manifest_writer,
                naming_scheme,
                transaction,
                fsync,
                publication,
                initial_lock,
            )
            .await;
        }

        self.commit_with_transaction_id(
            manifest,
            indices,
            base_path,
            storage,
            manifest_writer,
            naming_scheme,
            transaction,
            transaction_uuid,
            read_version,
        )
        .await
    }

    /// Whether [`Self::commit_after`] is available.
    fn supports_predecessor_condition(&self) -> bool {
        false
    }

    /// The identity of the latest manifest, for [`Self::commit_after`].
    /// `None` where the handler cannot condition on it.
    async fn resolve_latest_identity(
        &self,
        _base_path: &Path,
        _storage: &Storage,
    ) -> Result<Option<PredecessorIdentity>> {
        Ok(None)
    }

    /// The identity of the manifest at `version` as the handler's store
    /// records it now; `None` where it keeps none or has no record.
    async fn resolve_identity(
        &self,
        _base_path: &Path,
        _storage: &Storage,
        _version: u64,
    ) -> Result<Option<PredecessorIdentity>> {
        Ok(None)
    }

    /// Commit only if `predecessor` is still the manifest at its version,
    /// decided with the reservation; otherwise [`Error::PrerequisiteFailed`],
    /// never a conflict.
    #[allow(clippy::too_many_arguments)]
    async fn commit_after(
        &self,
        _manifest: &mut Manifest,
        _indices: Option<Vec<IndexMetadata>>,
        _base_path: &Path,
        _storage: &Storage,
        _manifest_writer: ManifestWriter,
        _naming_scheme: ManifestNamingScheme,
        _transaction: Option<Transaction>,
        _predecessor: &PredecessorIdentity,
    ) -> std::result::Result<ManifestLocation, CommitError> {
        Err(CommitError::OtherError(Error::not_supported(
            "this commit handler cannot condition publication on the predecessor manifest",
        )))
    }

    /// Retire the record for `version` after its manifest was removed, only
    /// while the record still carries `identity`; a no-op otherwise.
    async fn forget_version(
        &self,
        _base_path: &Path,
        _version: u64,
        _identity: &str,
    ) -> Result<()> {
        Ok(())
    }

    /// Delete the recorded manifest information for a dataset at the base_path
    async fn delete(&self, _base_path: &Path) -> Result<()> {
        Ok(())
    }
}

async fn default_resolve_version(
    base_path: &Path,
    version: u64,
    storage: &Storage,
) -> Result<ManifestLocation> {
    if is_detached_version(version) {
        return Ok(ManifestLocation {
            version,
            // Detached versions are not supported with V1 naming scheme.  If we need
            // to support in the future we could use a different prefix (e.g. 'x' or something)
            naming_scheme: ManifestNamingScheme::V2,
            // Both V1 and V2 should give the same path for detached versions
            path: ManifestNamingScheme::V2.manifest_path(base_path, version),
            size: None,
            e_tag: None,
            identity: None,
            last_modified: None,
        });
    }

    // try V2, fallback to V1.
    let scheme = ManifestNamingScheme::V2;
    let path = scheme.manifest_path(base_path, version);
    match storage.stat(&path).await {
        Ok(meta) => Ok(ManifestLocation {
            version,
            path,
            size: Some(meta.size),
            naming_scheme: scheme,
            e_tag: meta.e_tag,
            identity: None,
            last_modified: None,
        }),
        Err(StorageError::NotFound { .. }) => {
            // fallback to V1
            let scheme = ManifestNamingScheme::V1;
            Ok(ManifestLocation {
                version,
                path: scheme.manifest_path(base_path, version),
                size: None,
                naming_scheme: scheme,
                e_tag: None,
                identity: None,
                last_modified: None,
            })
        }
        Err(e) => Err(e.into()),
    }
}

/// A prefetched manifest tail block returned by a fused suffix `GET`.
#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct PrefetchedManifestTail {
    /// Raw trailing bytes from the manifest object.
    pub bytes: Bytes,
    /// Authoritative committed byte length from an external manifest store
    /// (e.g. DynamoDB), when known. Any retry on a large manifest must still
    /// verify the observed object size matches this length.
    pub expected_size: Option<u64>,
}

#[doc(hidden)]
pub enum ManifestSuffixRead {
    Ok {
        meta: ObjectMeta,
        bytes: Bytes,
    },
    NotFound {
        path: String,
        source: Box<dyn std::error::Error + Send + Sync>,
    },
    Fallback,
}

async fn collect_byte_stream(mut stream: lance_io::traits::ByteStream) -> StorageResult<Bytes> {
    let Some(first) = stream.try_next().await? else {
        return Ok(Bytes::new());
    };
    let Some(second) = stream.try_next().await? else {
        return Ok(first);
    };
    let mut buf = BytesMut::with_capacity(first.len() + second.len());
    buf.extend_from_slice(&first);
    buf.extend_from_slice(&second);
    while let Some(chunk) = stream.try_next().await? {
        buf.extend_from_slice(&chunk);
    }
    Ok(buf.freeze())
}

#[doc(hidden)]
pub async fn read_manifest_suffix(storage: &Storage, path: &Path) -> Result<ManifestSuffixRead> {
    let suffix_len = storage.block_size().max(20) as u64;
    let options = GetOptions {
        suffix: Some(suffix_len),
        ..Default::default()
    };
    match storage.read_object_stream(path, options).await {
        Ok((meta, range, stream)) => {
            let bytes = collect_byte_stream(stream).await?;
            let expected_len = range.end.saturating_sub(range.start);
            if range.end != meta.size || bytes.len() as u64 != expected_len {
                return Ok(ManifestSuffixRead::Fallback);
            }
            Ok(ManifestSuffixRead::Ok { meta, bytes })
        }
        Err(StorageError::NotFound { path, source }) => {
            Ok(ManifestSuffixRead::NotFound { path, source })
        }
        Err(StorageError::NotSupported { .. }) => Ok(ManifestSuffixRead::Fallback),
        Err(StorageError::Generic { ref source, .. })
            if {
                let msg = source.to_string();
                msg.contains("416") || msg.contains("InvalidRange") || msg.contains("invalid range")
            } =>
        {
            Ok(ManifestSuffixRead::Fallback)
        }
        Err(e) => Err(e.into()),
    }
}

async fn default_resolve_version_with_tail(
    base_path: &Path,
    version: u64,
    storage: &Storage,
    fetch_tail: bool,
) -> Result<(ManifestLocation, Option<PrefetchedManifestTail>)> {
    if !fetch_tail || is_detached_version(version) {
        let location = default_resolve_version(base_path, version, storage).await?;
        return Ok((location, None));
    }

    let v2_path = ManifestNamingScheme::V2.manifest_path(base_path, version);
    match read_manifest_suffix(storage, &v2_path).await? {
        ManifestSuffixRead::Ok { meta, bytes } => Ok((
            ManifestLocation {
                version,
                path: v2_path,
                size: Some(meta.size),
                naming_scheme: ManifestNamingScheme::V2,
                e_tag: meta.e_tag,
                identity: None,
                last_modified: None,
            },
            Some(PrefetchedManifestTail {
                bytes,
                expected_size: None,
            }),
        )),
        ManifestSuffixRead::NotFound { .. } => {
            // Preserve `default_resolve_version`'s V1 fallback semantics:
            // explicit V1 resolution does not probe or populate `size`/`e_tag`
            // here; the subsequent manifest read opens the V1 path directly.
            let scheme = ManifestNamingScheme::V1;
            Ok((
                ManifestLocation {
                    version,
                    path: scheme.manifest_path(base_path, version),
                    size: None,
                    naming_scheme: scheme,
                    e_tag: None,
                    identity: None,
                    last_modified: None,
                },
                None,
            ))
        }
        ManifestSuffixRead::Fallback => {
            let location = default_resolve_version(base_path, version, storage).await?;
            Ok((location, None))
        }
    }
}
/// Adapt an object_store credentials into AWS SDK creds
#[cfg(feature = "dynamodb")]
#[derive(Debug)]
struct OSObjectStoreToAwsCredAdaptor(AwsCredentialProvider);

#[cfg(feature = "dynamodb")]
impl ProvideCredentials for OSObjectStoreToAwsCredAdaptor {
    fn provide_credentials<'a>(
        &'a self,
    ) -> aws_credential_types::provider::future::ProvideCredentials<'a>
    where
        Self: 'a,
    {
        aws_credential_types::provider::future::ProvideCredentials::new(async {
            let creds = self
                .0
                .get_credential()
                .await
                .map_err(|e| CredentialsError::provider_error(Box::new(e)))?;
            Ok(aws_credential_types::Credentials::new(
                &creds.key_id,
                &creds.secret_key,
                creds.token.clone(),
                Some(
                    SystemTime::now()
                        .checked_add(Duration::from_secs(
                            60 * 10, //  10 min
                        ))
                        .expect("overflow"),
                ),
                "",
            ))
        })
    }
}

#[cfg(feature = "dynamodb")]
async fn build_dynamodb_external_store(
    table_name: &str,
    creds: AwsCredentialProvider,
    region: &str,
    endpoint: Option<String>,
    app_name: &str,
) -> Result<Arc<dyn ExternalManifestStore>> {
    use super::commit::dynamodb::DynamoDBExternalManifestStore;
    use aws_sdk_dynamodb::{
        Client,
        config::{IdentityCache, Region, retry::RetryConfig},
    };

    let mut dynamodb_config = aws_sdk_dynamodb::config::Builder::new()
        .behavior_version_latest()
        .region(Some(Region::new(region.to_string())))
        .credentials_provider(OSObjectStoreToAwsCredAdaptor(creds))
        // caching should be handled by passed AwsCredentialProvider
        .identity_cache(IdentityCache::no_cache())
        // Be more resilient to transient network issues.
        // 5 attempts = 1 initial + 4 retries with exponential backoff.
        .retry_config(RetryConfig::standard().with_max_attempts(5));

    if let Some(endpoint) = endpoint {
        dynamodb_config = dynamodb_config.endpoint_url(endpoint);
    }
    let client = Client::from_conf(dynamodb_config.build());

    // Boxed so the AWS SDK's future is not inlined into every caller's future type.
    Box::pin(DynamoDBExternalManifestStore::new_external_store(
        client.into(),
        table_name,
        app_name,
    ))
    .await
}

/// Resolve a commit handler using the URL scheme or local path.
///
/// Use [`commit_handler_from_url_and_store`] when operating on a resolved store.
///
/// ```
/// # use lance_core::Result;
/// # use lance_table::io::commit::commit_handler_from_url;
/// # async fn example() -> Result<()> {
/// let handler = commit_handler_from_url("memory://", &None).await?;
/// # Ok(())
/// # }
/// ```
pub async fn commit_handler_from_url(
    url_or_path: &str,
    options: &Option<StorageParams>,
) -> Result<Arc<dyn CommitHandler>> {
    resolve_commit_handler(url_or_path, options, None).await
}

/// Resolve the default commit handler for the store that will publish manifests.
///
/// A store with no bound policy uses the same defaults as
/// [`commit_handler_from_url`]. An `s3+ddb://` URL explicitly selects DynamoDB
/// coordination regardless of the store's policy.
///
/// ```
/// # use lance_core::Result;
/// # use lance_io::storage::Storage;
/// # use lance_table::io::commit::commit_handler_from_url_and_store;
/// # async fn example() -> Result<()> {
/// let uri = "memory://";
/// let (store, _) = Storage::from_uri(uri).await?;
/// let handler = commit_handler_from_url_and_store(uri, &None, &store).await?;
/// # Ok(())
/// # }
/// ```
pub async fn commit_handler_from_url_and_store(
    url_or_path: &str,
    options: &Option<StorageParams>,
    storage: &Storage,
) -> Result<Arc<dyn CommitHandler>> {
    resolve_commit_handler(url_or_path, options, storage.commit_handler_type()).await
}

async fn resolve_commit_handler(
    url_or_path: &str,
    #[allow(unused_variables)] options: &Option<StorageParams>,
    store_handler_type: Option<CommitHandlerType>,
) -> Result<Arc<dyn CommitHandler>> {
    match Url::parse(url_or_path) {
        #[cfg(not(feature = "dynamodb"))]
        Ok(url) if url.scheme() == "s3+ddb" => Err(Error::invalid_input_source(
            "`s3+ddb://` scheme requires `dynamodb` feature to be enabled".into(),
        )),
        #[cfg(feature = "dynamodb")]
        Ok(url) if url.scheme() == "s3+ddb" => {
            if url.query_pairs().count() != 1 {
                return Err(Error::invalid_input_source(
                    "`s3+ddb://` scheme and expects exactly one query `ddbTableName`".into(),
                ));
            }
            let table_name = match url.query_pairs().next() {
                Some((Cow::Borrowed(key), Cow::Borrowed(table_name)))
                    if key == DDB_URL_QUERY_KEY =>
                {
                    if table_name.is_empty() {
                        return Err(Error::invalid_input_source(
                            "`s3+ddb://` scheme requires non empty dynamodb table name".into(),
                        ));
                    }
                    table_name
                }
                _ => {
                    return Err(Error::invalid_input_source(
                        "`s3+ddb://` scheme and expects exactly one query `ddbTableName`".into(),
                    ));
                }
            };
            let options = options.clone().unwrap_or_default();
            let storage_options_raw =
                StorageOptions(options.storage_options().cloned().unwrap_or_default());
            let dynamo_endpoint = get_dynamodb_endpoint(&storage_options_raw);
            let storage_options = storage_options_raw.as_s3_options();

            let region = storage_options.get(&AmazonS3ConfigKey::Region).cloned();

            // Get accessor from the options
            let accessor = options.get_accessor();

            let provider_scheme = storage_options_raw.aws_provider_scheme()?;

            let (aws_creds, region) = build_aws_credential_with_storage_options(
                options.s3_credentials_refresh_offset,
                None,
                Some(&storage_options),
                region,
                accessor,
                provider_scheme,
                &storage_options_raw,
            )
            .await?;

            Ok(Arc::new(ExternalManifestCommitHandler {
                external_manifest_store: build_dynamodb_external_store(
                    table_name,
                    aws_creds.clone(),
                    &region,
                    dynamo_endpoint,
                    "lancedb",
                )
                .await?,
            }))
        }
        url => {
            let handler_type = store_handler_type.unwrap_or_else(|| {
                let scheme = url.as_ref().map_or("file", Url::scheme);
                match scheme {
                    "cos" | "cosn" => CommitHandlerType::TencentCos,
                    "file" | "file-object-store" if cfg!(windows) => CommitHandlerType::Rename,
                    // On Windows, a drive letter parses as a one-character scheme.
                    scheme if cfg!(windows) && scheme.len() == 1 => CommitHandlerType::Rename,
                    _ => CommitHandlerType::ConditionalPut,
                }
            });
            Ok(match handler_type {
                CommitHandlerType::ConditionalPut => Arc::new(ConditionalPutCommitHandler),
                CommitHandlerType::Rename => Arc::new(RenameCommitHandler),
                CommitHandlerType::TencentCos => Arc::new(TencentCosCommitHandler),
                CommitHandlerType::Unsafe => Arc::new(UnsafeCommitHandler),
            })
        }
    }
}

#[cfg(feature = "dynamodb")]
fn get_dynamodb_endpoint(storage_options: &StorageOptions) -> Option<String> {
    if let Some(endpoint) = storage_options.0.get("dynamodb_endpoint") {
        Some(endpoint.clone())
    } else {
        std::env::var("DYNAMODB_ENDPOINT").ok()
    }
}

/// Errors that can occur when committing a manifest.
#[derive(Debug)]
pub enum CommitError {
    /// Another transaction has already been written to the path
    CommitConflict,
    /// Something else went wrong
    OtherError(Error),
}

impl From<Error> for CommitError {
    fn from(e: Error) -> Self {
        Self::OtherError(e)
    }
}

impl From<CommitError> for Error {
    fn from(e: CommitError) -> Self {
        match e {
            CommitError::CommitConflict => Self::internal("Commit conflict".to_string()),
            CommitError::OtherError(e) => e,
        }
    }
}

/// Whether we have issued a warning about using the unsafe commit handler.
static WARNED_ON_UNSAFE_COMMIT: AtomicBool = AtomicBool::new(false);

/// A naive commit implementation that does not prevent conflicting writes.
///
/// This will log a warning the first time it is used.
pub struct UnsafeCommitHandler;

#[lance_derive::async_trait]
#[allow(clippy::too_many_arguments)]
impl CommitHandler for UnsafeCommitHandler {
    storage_history!();

    fn is_version_not_found_definitive(&self) -> bool {
        true
    }

    fn propagate_commit_error_after_success(&self) -> bool {
        false
    }

    async fn resolve_version_location_with_tail(
        &self,
        base_path: &Path,
        version: u64,
        storage: &Storage,
        fetch_tail: bool,
    ) -> Result<(ManifestLocation, Option<PrefetchedManifestTail>)> {
        default_resolve_version_with_tail(base_path, version, storage, fetch_tail).await
    }

    async fn commit(
        &self,
        manifest: &mut Manifest,
        indices: Option<Vec<IndexMetadata>>,
        base_path: &Path,
        storage: &Storage,
        manifest_writer: ManifestWriter,
        naming_scheme: ManifestNamingScheme,
        transaction: Option<Transaction>,
    ) -> std::result::Result<ManifestLocation, CommitError> {
        // Log a one-time warning
        if !WARNED_ON_UNSAFE_COMMIT.load(std::sync::atomic::Ordering::Relaxed) {
            WARNED_ON_UNSAFE_COMMIT.store(true, std::sync::atomic::Ordering::Relaxed);
            log::warn!(
                "Using unsafe commit handler. Concurrent writes may result in data loss. \
                 Consider providing a commit handler that prevents conflicting writes."
            );
        }

        let target = ManifestTarget::new(storage, base_path, manifest.version, naming_scheme);
        let res = manifest_writer(storage, manifest, indices, &target.path, transaction).await?;
        Ok(target.finish(res.size, res.e_tag).await)
    }
}

impl Debug for UnsafeCommitHandler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("UnsafeCommitHandler").finish()
    }
}

/// A commit implementation that uses a lock to prevent conflicting writes.
#[lance_derive::async_trait]
pub trait CommitLock: Debug {
    type Lease: CommitLease;

    /// Attempt to lock the table for the given version.
    ///
    /// If it is already locked by another transaction, wait until it is unlocked.
    /// Once it is unlocked, return [CommitError::CommitConflict] if the version
    /// has already been committed. Otherwise, return the lock.
    ///
    /// To prevent poisoned locks, it's recommended to set a timeout on the lock
    /// of at least 30 seconds.
    ///
    /// It is not required that the lock tracks the version. It is provided in
    /// case the locking is handled by a catalog service that needs to know the
    /// current version of the table.
    async fn lock(&self, version: u64) -> std::result::Result<Self::Lease, CommitError>;
}

#[lance_derive::async_trait]
pub trait CommitLease: Send + Sync {
    /// Return the lease, indicating whether the commit was successful.
    ///
    /// Implementations should tolerate being called more than once: if a commit
    /// is cancelled (e.g. by a timeout) while `release` is in flight, a
    /// best-effort `release(false)` may be issued afterwards from the drop path.
    async fn release(&self, success: bool) -> std::result::Result<(), CommitError>;
}

/// Guards a [CommitLease] so the lock is released even if the commit future is
/// dropped (e.g. cancelled by a commit timeout) before reaching an explicit
/// release.
///
/// [CommitLease::release] is async and cannot be awaited from `Drop`, so on the
/// drop path we spawn a best-effort background task that releases the lock with
/// `success = false`. Without this, a cancelled commit would leak the lock until
/// the lease's own TTL expired, blocking other writers in the meantime.
struct LeaseGuard<L: CommitLease + 'static> {
    lease: Option<L>,
}

impl<L: CommitLease + 'static> LeaseGuard<L> {
    fn new(lease: L) -> Self {
        Self { lease: Some(lease) }
    }

    /// Explicitly release the lease, consuming the guard so `Drop` is a no-op.
    async fn release(mut self, success: bool) -> std::result::Result<(), CommitError> {
        // Keep the lease inside the guard across the await so that, if this
        // future is cancelled mid-release (e.g. the release call itself hangs
        // and the commit timeout fires), `Drop` still issues a best-effort
        // release. Only clear it once the release has fully completed.
        let result = {
            let lease = self
                .lease
                .as_ref()
                .expect("LeaseGuard released more than once");
            lease.release(success).await
        };
        self.lease = None;
        result
    }
}

impl<L: CommitLease + 'static> Drop for LeaseGuard<L> {
    fn drop(&mut self) {
        if let Some(lease) = self.lease.take() {
            // The guard was dropped without an explicit release, meaning the
            // commit future was cancelled while holding the lock. We can't await
            // in `Drop`, so spawn a best-effort release. If there is no runtime,
            // leave the lease for its TTL to reclaim.
            if let Ok(handle) = tokio::runtime::Handle::try_current() {
                handle.spawn(async move {
                    let _ = lease.release(false).await;
                });
            }
        }
    }
}

#[lance_derive::async_trait]
impl<T: CommitLock + Send + Sync> CommitHandler for T
where
    T::Lease: 'static,
{
    storage_history!();

    fn is_version_not_found_definitive(&self) -> bool {
        true
    }

    async fn commit(
        &self,
        manifest: &mut Manifest,
        indices: Option<Vec<IndexMetadata>>,
        base_path: &Path,
        storage: &Storage,
        manifest_writer: ManifestWriter,
        naming_scheme: ManifestNamingScheme,
        transaction: Option<Transaction>,
    ) -> std::result::Result<ManifestLocation, CommitError> {
        let target = ManifestTarget::new(storage, base_path, manifest.version, naming_scheme);
        // Hold the lease in a guard so the lock is released even if this future
        // is cancelled before we reach an explicit release below. The explicit
        // releases are still preferred since they report the correct success
        // flag and surface release errors; the guard only covers cancellation.
        let lease = LeaseGuard::new(self.lock(manifest.version).await?);

        // Head the location and make sure it's not already committed
        match storage.stat(&target.path).await {
            Ok(_) => {
                // The path already exists, so it's already committed
                // Release the lock
                lease.release(false).await?;

                return Err(CommitError::CommitConflict);
            }
            Err(StorageError::NotFound { .. }) => {}
            Err(e) => {
                // Something else went wrong
                // Release the lock
                lease.release(false).await?;

                return Err(CommitError::OtherError(e.into()));
            }
        }
        let res = manifest_writer(storage, manifest, indices, &target.path, transaction).await;

        // Release the lock
        lease.release(res.is_ok()).await?;

        let res = res?;
        Ok(target.finish(res.size, res.e_tag).await)
    }
}

#[lance_derive::async_trait]
impl<T: CommitLock + Send + Sync> CommitHandler for Arc<T>
where
    T::Lease: 'static,
{
    storage_history!();

    fn is_version_not_found_definitive(&self) -> bool {
        self.as_ref().is_version_not_found_definitive()
    }

    fn propagate_commit_error_after_success(&self) -> bool {
        self.as_ref().propagate_commit_error_after_success()
    }

    async fn commit(
        &self,
        manifest: &mut Manifest,
        indices: Option<Vec<IndexMetadata>>,
        base_path: &Path,
        storage: &Storage,
        manifest_writer: ManifestWriter,
        naming_scheme: ManifestNamingScheme,
        transaction: Option<Transaction>,
    ) -> std::result::Result<ManifestLocation, CommitError> {
        self.as_ref()
            .commit(
                manifest,
                indices,
                base_path,
                storage,
                manifest_writer,
                naming_scheme,
                transaction,
            )
            .await
    }
}

fn is_unsupported_io_error(io_err: &io::Error) -> bool {
    if io_err.kind() == io::ErrorKind::Unsupported {
        return true;
    }
    #[cfg(windows)]
    if io_err.raw_os_error() == Some(1) {
        // ERROR_INVALID_FUNCTION (e.g. CreateHardLinkW on exFAT).
        return true;
    }
    false
}

/// Returns true when `rename_if_not_exists` failed with an unsupported error
/// (for example, `NotSupported` or POSIX `ENOSYS`/`EOPNOTSUPP`,
/// including errors wrapped inside `io::Error::get_ref()`).
fn is_unsupported_rename_error(err: &StorageError) -> bool {
    let mut current: Option<&(dyn std::error::Error + 'static)> = Some(err);
    while let Some(source) = current {
        if matches!(
            source.downcast_ref::<StorageError>(),
            Some(StorageError::NotSupported { .. })
        ) {
            return true;
        }
        if let Some(io_err) = source.downcast_ref::<io::Error>() {
            if is_unsupported_io_error(io_err) {
                return true;
            }
            // `io::Error::source()` delegates to the inner error's `source()`,
            // skipping `io_err.get_ref()` itself.
            if let Some(inner) = io_err.get_ref() {
                current = Some(inner);
                continue;
            }
        }
        current = source.source();
    }
    false
}

/// A commit implementation that uses a temporary path and renames the object.
///
/// This only works for object stores that support atomic rename if not exist.
pub struct RenameCommitHandler;

impl RenameCommitHandler {
    async fn publish_staged_manifest(
        target: ManifestTarget<'_>,
        tmp_path: &Path,
        size: usize,
    ) -> std::result::Result<ManifestLocation, CommitError> {
        let storage = target.storage;
        if let Some(write) = storage.staged_manifest_write() {
            if !write.publish_final(tmp_path, &target.path).await? {
                return Err(CommitError::CommitConflict);
            }
            let e_tag = storage.stat(&target.path).await.map_err(Error::from)?.e_tag;
            return Ok(target.finish(size, e_tag).await);
        }
        match storage.rename_if_not_exists(tmp_path, &target.path).await {
            Ok(_) => {
                let mut location = target.finish(size, None).await;
                // Without an atomic rename the store publishes by copying, so the
                // staging object's token need not describe the final path.
                location.e_tag = storage
                    .stat(&location.path)
                    .await
                    .map_err(|error| CommitError::OtherError(error.into()))?
                    .e_tag;
                Ok(location)
            }
            Err(StorageError::AlreadyExists { .. }) => {
                // Another transaction has already been committed
                // Attempt to clean up temporary object, but ignore errors if we can't
                let _ = storage.delete(tmp_path).await;

                Err(CommitError::CommitConflict)
            }
            Err(e) => {
                // Clean up the staging object on any failed publication.
                if let Err(cleanup_err) = storage.delete(tmp_path).await
                    && !matches!(cleanup_err, StorageError::NotFound { .. })
                {
                    debug!(
                        "Failed to clean up staging manifest {} after rename failure: {}",
                        tmp_path, cleanup_err
                    );
                }

                // Only diagnose atomic publication as unsupported when the
                // destination manifest is confirmed absent; otherwise preserve
                // the original error (e.g. a post-publish delete/sync failure).
                if is_unsupported_rename_error(&e)
                    && matches!(
                        storage.stat(&target.path).await,
                        Err(StorageError::NotFound { .. })
                    )
                {
                    return Err(CommitError::OtherError(Error::not_supported(format!(
                        "Storage backend does not support atomic non-overwriting publication \
                         (required by RenameCommitHandler to publish '{}'): {e}. \
                         Use a filesystem or object store that supports atomic conditional \
                         rename/hard-link creation, configure an external manifest store or \
                         commit lock, or (in Rust for strictly single-writer workloads) \
                         explicitly configure UnsafeCommitHandler.",
                        target.path
                    ))));
                }

                Err(CommitError::OtherError(e.into()))
            }
        }
    }
}

#[lance_derive::async_trait]
impl CommitHandler for RenameCommitHandler {
    storage_history!();

    fn uses_native_initial_publication(&self) -> bool {
        true
    }

    fn is_manifest_write_once(&self) -> bool {
        true
    }

    fn supports_bounded_local_manifest_publication(&self) -> bool {
        true
    }

    fn is_version_not_found_definitive(&self) -> bool {
        true
    }

    fn propagate_commit_error_after_success(&self) -> bool {
        false
    }

    async fn resolve_version_location_with_tail(
        &self,
        base_path: &Path,
        version: u64,
        storage: &Storage,
        fetch_tail: bool,
    ) -> Result<(ManifestLocation, Option<PrefetchedManifestTail>)> {
        default_resolve_version_with_tail(base_path, version, storage, fetch_tail).await
    }

    async fn commit(
        &self,
        manifest: &mut Manifest,
        indices: Option<Vec<IndexMetadata>>,
        base_path: &Path,
        storage: &Storage,
        manifest_writer: ManifestWriter,
        naming_scheme: ManifestNamingScheme,
        transaction: Option<Transaction>,
    ) -> std::result::Result<ManifestLocation, CommitError> {
        // Create a temporary object, then use `rename_if_not_exists` to commit.
        // If failed, clean up the temporary object.

        let target = ManifestTarget::new(storage, base_path, manifest.version, naming_scheme);
        let tmp_path = make_staging_manifest_path(&target.path)?;

        let res = manifest_writer(storage, manifest, indices, &tmp_path, transaction).await?;

        Self::publish_staged_manifest(target, &tmp_path, res.size).await
    }

    #[allow(clippy::too_many_arguments)]
    async fn commit_with_barrier(
        &self,
        manifest: &mut Manifest,
        indices: Option<Vec<IndexMetadata>>,
        base_path: &Path,
        storage: &Storage,
        manifest_writer: ManifestWriter,
        naming_scheme: ManifestNamingScheme,
        transaction: Option<Transaction>,
        _transaction_uuid: &str,
        _read_version: u64,
        durability_barrier: futures::future::BoxFuture<'static, Result<()>>,
    ) -> std::result::Result<ManifestLocation, CommitError> {
        let target = ManifestTarget::new(storage, base_path, manifest.version, naming_scheme);
        let tmp_path = make_staging_manifest_path(&target.path)?;

        // Stage the temporary manifest concurrently with awaiting data-file
        // durability. Wait for BOTH futures so neither leaks and no atomic
        // rename happens unless both succeed.
        let (barrier_res, stage_res) = tokio::join!(
            durability_barrier,
            manifest_writer(storage, manifest, indices, &tmp_path, transaction),
        );

        let res = match (barrier_res, stage_res) {
            (Ok(()), Ok(res)) => res,
            (Err(barrier_err), Ok(_)) => {
                if storage.staged_manifest_write().is_none() {
                    let _ = storage.delete(&tmp_path).await;
                }
                return Err(CommitError::OtherError(barrier_err));
            }
            (Err(barrier_err), Err(_)) => {
                if storage.staged_manifest_write().is_none() {
                    let _ = storage.delete(&tmp_path).await;
                }
                return Err(CommitError::OtherError(barrier_err));
            }
            (Ok(()), Err(stage_err)) => {
                if storage.staged_manifest_write().is_none() {
                    let _ = storage.delete(&tmp_path).await;
                }
                return Err(stage_err.into());
            }
        };

        Self::publish_staged_manifest(target, &tmp_path, res.size).await
    }
}

impl Debug for RenameCommitHandler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RenameCommitHandler").finish()
    }
}

pub struct ConditionalPutCommitHandler;

#[lance_derive::async_trait]
impl CommitHandler for ConditionalPutCommitHandler {
    storage_history!();

    fn uses_native_initial_publication(&self) -> bool {
        true
    }

    fn returns_written_manifest_etag(&self) -> bool {
        true
    }

    fn is_manifest_write_once(&self) -> bool {
        true
    }

    fn supports_bounded_local_manifest_publication(&self) -> bool {
        true
    }

    fn is_version_not_found_definitive(&self) -> bool {
        true
    }

    fn propagate_commit_error_after_success(&self) -> bool {
        false
    }

    async fn resolve_version_location_with_tail(
        &self,
        base_path: &Path,
        version: u64,
        storage: &Storage,
        fetch_tail: bool,
    ) -> Result<(ManifestLocation, Option<PrefetchedManifestTail>)> {
        default_resolve_version_with_tail(base_path, version, storage, fetch_tail).await
    }

    async fn commit(
        &self,
        manifest: &mut Manifest,
        indices: Option<Vec<IndexMetadata>>,
        base_path: &Path,
        storage: &Storage,
        manifest_writer: ManifestWriter,
        naming_scheme: ManifestNamingScheme,
        transaction: Option<Transaction>,
    ) -> std::result::Result<ManifestLocation, CommitError> {
        if storage.staged_manifest_write().is_some() {
            return RenameCommitHandler
                .commit(
                    manifest,
                    indices,
                    base_path,
                    storage,
                    manifest_writer,
                    naming_scheme,
                    transaction,
                )
                .await;
        }
        let target = ManifestTarget::new(storage, base_path, manifest.version, naming_scheme);

        let memory_store = Storage::memory();
        let dummy_path = "dummy";
        manifest_writer(
            &memory_store,
            manifest,
            indices,
            &dummy_path.into(),
            transaction,
        )
        .await?;
        let dummy_data = memory_store
            .read_one_all(&dummy_path.into())
            .await
            .map_err(Error::from)?;
        let size = dummy_data.len();
        let res = storage
            .put_payload_opts(
                &target.path,
                dummy_data.into(),
                PutOptions {
                    mode: PutMode::Create,
                    ..Default::default()
                },
            )
            .await
            .map_err(|err| match err {
                StorageError::AlreadyExists { .. } | StorageError::Precondition { .. } => {
                    CommitError::CommitConflict
                }
                _ => CommitError::OtherError(err.into()),
            })?;

        Ok(target.finish(size, res.e_tag).await)
    }
}

impl Debug for ConditionalPutCommitHandler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ConditionalPutCommitHandler").finish()
    }
}

/// A read-capable handler that prevents unsafe default commits to Tencent COS.
///
/// COS silently ignores its put-if-not-exists header on buckets that have ever
/// had versioning enabled. Since that bucket history cannot be inferred from
/// the URI or storage options, using [`ConditionalPutCommitHandler`] here can
/// let concurrent writers overwrite the same manifest without reporting a
/// conflict.
struct TencentCosCommitHandler;

impl TencentCosCommitHandler {
    fn write_error() -> Error {
        Error::not_supported(
            "Default writes to Tencent COS are disabled because COS does not reliably enforce \
             put-if-not-exists after bucket versioning has ever been enabled. Provide a \
             distributed commit_lock in Python or a custom CommitHandler in Rust.",
        )
    }
}

#[lance_derive::async_trait]
impl CommitHandler for TencentCosCommitHandler {
    storage_history!();

    fn check_can_commit(&self) -> Result<()> {
        Err(Self::write_error())
    }

    fn is_version_not_found_definitive(&self) -> bool {
        true
    }

    async fn resolve_version_location_with_tail(
        &self,
        base_path: &Path,
        version: u64,
        storage: &Storage,
        fetch_tail: bool,
    ) -> Result<(ManifestLocation, Option<PrefetchedManifestTail>)> {
        default_resolve_version_with_tail(base_path, version, storage, fetch_tail).await
    }

    async fn commit(
        &self,
        _manifest: &mut Manifest,
        _indices: Option<Vec<IndexMetadata>>,
        _base_path: &Path,
        _storage: &Storage,
        _manifest_writer: ManifestWriter,
        _naming_scheme: ManifestNamingScheme,
        _transaction: Option<Transaction>,
    ) -> std::result::Result<ManifestLocation, CommitError> {
        Err(CommitError::OtherError(Self::write_error()))
    }
}

impl Debug for TencentCosCommitHandler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TencentCosCommitHandler").finish()
    }
}

/// A manifest as a commit handler identifies it: its version and a token
/// unique to that physical manifest, so a dataset recreated at the same
/// version is told apart.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PredecessorIdentity {
    pub version: u64,
    pub identity: String,
}

#[derive(Debug, Clone)]
pub struct CommitConfig {
    pub num_retries: u32,
    pub skip_auto_cleanup: bool,
    // TODO: add isolation_level
}

impl Default for CommitConfig {
    fn default() -> Self {
        Self {
            num_retries: 20,
            skip_auto_cleanup: false,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::ops::Range;
    #[cfg(windows)]
    use std::os::windows::fs::OpenOptionsExt;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use bytes::Bytes;
    use lance_core::utils::tempfile::TempObjDir;
    use lance_derive::async_trait;
    use lance_io::storage::{
        CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, PaginatedListOptions,
        PaginatedListResult, PutMultipartOptions, PutOptions, PutPayload, PutResult, RenameOptions,
        StorageBackend,
    };
    use lance_io::utils::testing::{
        CountingBackend, ProxyBackend, ProxyBackendPolicy, TestBackendWrapper,
    };
    use tracing::instrument::WithSubscriber;
    use tracing_mock::{expect, subscriber};

    use super::*;

    #[derive(Debug)]
    struct FailingManifestListStore {
        inner: Arc<dyn StorageBackend>,
        first_path: Path,
    }

    impl std::fmt::Display for FailingManifestListStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "FailingManifestListStore")
        }
    }

    #[async_trait]
    impl StorageBackend for FailingManifestListStore {
        async fn put_opts(
            &self,
            path: &Path,
            data: PutPayload,
            opts: PutOptions,
        ) -> StorageResult<PutResult> {
            self.inner.put_opts(path, data, opts).await
        }

        async fn put_multipart_opts(
            &self,
            path: &Path,
            opts: PutMultipartOptions,
        ) -> StorageResult<Box<dyn MultipartUpload>> {
            self.inner.put_multipart_opts(path, opts).await
        }

        async fn get_opts(&self, path: &Path, opts: GetOptions) -> StorageResult<GetResult> {
            self.inner.get_opts(path, opts).await
        }

        async fn get_ranges(
            &self,
            path: &Path,
            ranges: &[Range<u64>],
        ) -> StorageResult<Vec<Bytes>> {
            self.inner.get_ranges(path, ranges).await
        }

        fn delete_stream(
            &self,
            paths: BoxStream<'static, StorageResult<Path>>,
        ) -> BoxStream<'static, StorageResult<Path>> {
            self.inner.delete_stream(paths)
        }

        fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, StorageResult<ObjectMeta>> {
            let first_path = self.first_path.clone();
            self.inner
                .list(prefix)
                .filter(move |item| {
                    future::ready(item.as_ref().is_ok_and(|meta| meta.location == first_path))
                })
                .take(1)
                .chain(futures::stream::once(async {
                    Err(StorageError::Generic {
                        store: "test",
                        source: "listing failed before the newest manifest".into(),
                    })
                }))
                .boxed()
        }

        fn list_with_offset(
            &self,
            prefix: Option<&Path>,
            offset: &Path,
        ) -> BoxStream<'static, StorageResult<ObjectMeta>> {
            self.inner.list_with_offset(prefix, offset)
        }

        async fn list_paginated(
            &self,
            prefix: Option<&str>,
            opts: PaginatedListOptions,
        ) -> StorageResult<PaginatedListResult> {
            self.inner.list_paginated(prefix, opts).await
        }

        async fn list_with_delimiter(&self, prefix: Option<&Path>) -> StorageResult<ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }

        async fn copy_opts(&self, from: &Path, to: &Path, opts: CopyOptions) -> StorageResult<()> {
            self.inner.copy_opts(from, to, opts).await
        }

        async fn rename_opts(
            &self,
            from: &Path,
            to: &Path,
            opts: RenameOptions,
        ) -> StorageResult<()> {
            self.inner.rename_opts(from, to, opts).await
        }
    }

    #[test]
    fn test_manifest_naming_scheme() {
        let v1 = ManifestNamingScheme::V1;
        let v2 = ManifestNamingScheme::V2;

        assert_eq!(
            v1.manifest_path(&Path::from("base"), 0),
            Path::from("base/_versions/0.manifest")
        );
        assert_eq!(
            v1.manifest_path(&Path::from("base"), 42),
            Path::from("base/_versions/42.manifest")
        );

        assert_eq!(
            v2.manifest_path(&Path::from("base"), 0),
            Path::from("base/_versions/18446744073709551615.manifest")
        );
        assert_eq!(
            v2.manifest_path(&Path::from("base"), 42),
            Path::from("base/_versions/18446744073709551573.manifest")
        );

        assert_eq!(v1.parse_version("0.manifest"), Some(0));
        assert_eq!(v1.parse_version("42.manifest"), Some(42));
        assert_eq!(
            v1.parse_version("42.manifest-cee4fbbb-eb19-4ea3-8ca7-54f5ec33dedc"),
            Some(42)
        );

        assert_eq!(v2.parse_version("18446744073709551615.manifest"), Some(0));
        assert_eq!(v2.parse_version("18446744073709551573.manifest"), Some(42));
        assert_eq!(
            v2.parse_version("18446744073709551573.manifest-cee4fbbb-eb19-4ea3-8ca7-54f5ec33dedc"),
            Some(42)
        );

        assert_eq!(ManifestNamingScheme::detect_scheme("0.manifest"), Some(v1));
        assert_eq!(
            ManifestNamingScheme::detect_scheme("18446744073709551615.manifest"),
            Some(v2)
        );
        assert_eq!(ManifestNamingScheme::detect_scheme("something else"), None);
    }

    #[tokio::test]
    async fn test_manifest_naming_migration() {
        let storage = Storage::memory();
        let base = Path::from("base");
        let versions_dir = base.clone().join(VERSIONS_DIR);

        // Write two v1 files and one v1
        let original_files = vec![
            versions_dir.clone().join("irrelevant"),
            ManifestNamingScheme::V1.manifest_path(&base, 0),
            ManifestNamingScheme::V2.manifest_path(&base, 1),
        ];
        for path in original_files {
            storage.put(&path, b"".as_slice()).await.unwrap();
        }

        migrate_scheme_to_v2(&storage, &base).await.unwrap();

        let expected_files = vec![
            ManifestNamingScheme::V2.manifest_path(&base, 1),
            ManifestNamingScheme::V2.manifest_path(&base, 0),
            versions_dir.clone().join("irrelevant"),
        ];
        let actual_files = storage
            .list(Some(&versions_dir))
            .map_ok(|res| res.location)
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        assert_eq!(actual_files, expected_files);
    }

    #[tokio::test]
    #[rstest::rstest]
    async fn test_list_manifests_sorted(
        #[values(true, false)] lexical_list_store: bool,
        #[values(ManifestNamingScheme::V1, ManifestNamingScheme::V2)]
        naming_scheme: ManifestNamingScheme,
    ) {
        let tempdir;
        let (storage, base) = if lexical_list_store {
            (Box::new(Storage::memory()), Path::from("base"))
        } else {
            tempdir = TempObjDir::default();
            let path = tempdir.clone().join("base");
            let store = Box::new(Storage::local());
            assert!(!store.list_is_lexically_ordered);
            (store, path)
        };

        // Write 12 manifest files, latest first
        let mut expected_paths = Vec::new();
        for i in (0..12).rev() {
            let path = naming_scheme.manifest_path(&base, i);
            storage.put(&path, b"".as_slice()).await.unwrap();
            expected_paths.push(path);
        }

        let actual_versions = ConditionalPutCommitHandler
            .list_manifest_locations(&base, &storage, true)
            .map_ok(|location| location.path)
            .try_collect::<Vec<_>>()
            .await
            .unwrap();

        assert_eq!(actual_versions, expected_paths);
    }

    #[tokio::test]
    async fn test_list_manifest_locations_reports_last_modified() {
        // The listing already sees ObjectMeta, so the manifest write time is free.
        // Dropping it forces callers that only need a version's age to read the whole
        // manifest, which is the cost `expire_versions` exists to avoid.
        let storage = Storage::memory();
        let base = Path::from("base");
        for version in 0..3 {
            let path = ManifestNamingScheme::V2.manifest_path(&base, version);
            storage.put(&path, b"".as_slice()).await.unwrap();
        }

        let locations = ConditionalPutCommitHandler
            .list_manifest_locations(&base, &storage, true)
            .try_collect::<Vec<_>>()
            .await
            .unwrap();

        assert_eq!(locations.len(), 3);
        for location in &locations {
            assert!(
                location.last_modified.is_some(),
                "version {} lost its write time in the listing",
                location.version
            );
        }
    }

    #[tokio::test]
    #[rstest::rstest]
    async fn test_current_manifest_path(
        #[values(true, false)] lexical_list_store: bool,
        #[values(ManifestNamingScheme::V1, ManifestNamingScheme::V2)]
        naming_scheme: ManifestNamingScheme,
    ) {
        // Use memory store for both cases to avoid local FS special codepath.
        // Modify list_is_lexically_ordered to simulate different object stores.
        let mut storage = Storage::memory();
        storage.list_is_lexically_ordered = lexical_list_store;
        let storage = Box::new(storage);
        let base = Path::from("base");

        // Write 12 manifest files in non-sequential order
        for version in [5, 2, 11, 0, 8, 3, 10, 1, 7, 4, 9, 6] {
            let path = naming_scheme.manifest_path(&base, version);
            storage.put(&path, b"".as_slice()).await.unwrap();
        }

        let location = current_manifest_path(&storage, &base).await.unwrap();

        assert_eq!(location.version, 11);
        assert_eq!(location.naming_scheme, naming_scheme);
        assert_eq!(location.path, naming_scheme.manifest_path(&base, 11));
    }

    /// A memory store that reports `list_is_lexically_ordered == false`, like
    /// S3 Express, so the version-hint paths are exercised.
    fn non_lexical_memory_store() -> Box<Storage> {
        let mut storage = Storage::memory();
        storage.list_is_lexically_ordered = false;
        Box::new(storage)
    }

    #[tokio::test]
    async fn test_write_version_hint() {
        let base = Path::from("base");

        // No hint is written on lexically-ordered stores (it would not be read).
        let lexical = Storage::memory();
        write_version_hint(&lexical, &base, 42).await;
        assert_eq!(read_version_from_hint(&lexical, &base).await, None);

        let storage = non_lexical_memory_store();
        write_version_hint(&storage, &base, 42).await;
        assert_eq!(read_version_from_hint(&storage, &base).await, Some(42));

        // A later commit overwrites the hint.
        write_version_hint(&storage, &base, 100).await;
        assert_eq!(read_version_from_hint(&storage, &base).await, Some(100));

        // Detached versions are never written to the hint.
        write_version_hint(&storage, &base, crate::format::DETACHED_VERSION_MASK | 7).await;
        assert_eq!(read_version_from_hint(&storage, &base).await, Some(100));

        // A corrupt / non-JSON hint file is treated as missing.
        let hint_path = version_hint_path(&base);
        storage
            .put(&hint_path, b"not json".as_slice())
            .await
            .unwrap();
        assert_eq!(read_version_from_hint(&storage, &base).await, None);
    }

    #[tokio::test]
    #[rstest::rstest]
    #[case::current_hint(3)]
    #[case::stale_hint(1)]
    async fn test_local_incremental_discovery_avoids_listing(
        #[case] hint_version: u64,
        #[values(ManifestNamingScheme::V1, ManifestNamingScheme::V2)]
        naming_scheme: ManifestNamingScheme,
    ) {
        let tempdir = TempObjDir::default();
        let base = tempdir.clone();
        let mut storage = Storage::local();

        for version in 1..=3 {
            storage
                .put(&naming_scheme.manifest_path(&base, version), b"".as_slice())
                .await
                .unwrap();
        }
        write_version_hint(&storage, &base, hint_version).await;

        let listing_count = Arc::new(AtomicUsize::new(0));
        let count_for_wrapper = listing_count.clone();
        storage.apply_wrapper(&TestBackendWrapper::new(move |backend| {
            Arc::new(CountingBackend::new(backend, count_for_wrapper.clone()))
        }));

        // Every commit checks for newer versions, even when already up to date.
        let versions = default_list_manifest_locations_since(&base, &storage, 3)
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        assert!(versions.is_empty());

        assert_eq!(
            default_list_manifest_locations_since(&base, &storage, 1)
                .map_ok(|location| location.version)
                .try_collect::<Vec<_>>()
                .await
                .unwrap(),
            vec![3, 2]
        );
        assert_eq!(listing_count.load(Ordering::SeqCst), 0);
        assert_eq!(
            read_version_from_hint(&storage, &base).await,
            Some(hint_version)
        );
    }

    #[tokio::test]
    #[rstest::rstest]
    #[case::local(true)]
    #[case::remote(false)]
    async fn test_version_hint_write_failure_logging(#[case] is_local: bool) {
        let tempdir = TempObjDir::default();
        let base = tempdir.clone();
        let storage = if is_local {
            // Replacing a directory fails on every platform, exercising the
            // same best-effort error boundary as an open hint on Windows.
            std::fs::create_dir_all(lance_io::local::to_local_path(&version_hint_path(&base)))
                .unwrap();
            Storage::local()
        } else {
            let mut storage = *non_lexical_memory_store();
            let policy = Arc::new(Mutex::new(ProxyBackendPolicy::new()));
            policy.lock().unwrap().set_before_policy(
                "fail_hint_write",
                Arc::new(|method, _| {
                    if method.starts_with("put") {
                        return Err(Error::io("simulated hint write failure"));
                    }
                    Ok(())
                }),
            );
            storage.apply_wrapper(&TestBackendWrapper::new(move |backend| {
                Arc::new(ProxyBackend::new(backend, policy.clone()))
            }));
            storage
        };
        let level = if cfg!(windows) && is_local {
            tracing::Level::DEBUG
        } else {
            tracing::Level::WARN
        };
        let (subscriber, handle) = subscriber::mock()
            .with_filter(|metadata| metadata.target() == "lance_table::io::commit")
            .event(expect::event().at_level(level))
            .only()
            .run_with_handle();
        write_version_hint(&storage, &base, 2)
            .with_subscriber(subscriber)
            .await;
        handle.assert_finished();
        assert_eq!(read_version_from_hint(&storage, &base).await, None);
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn test_version_hint_held_open_on_windows() {
        let tempdir = TempObjDir::default();
        let base = tempdir.clone();
        let storage = Storage::local();
        for version in 1..=2 {
            storage
                .put(
                    &ManifestNamingScheme::V2.manifest_path(&base, version),
                    b"".as_slice(),
                )
                .await
                .unwrap();
        }
        write_version_hint(&storage, &base, 1).await;

        // Match Python's read-only open: allow reads, but prevent replacement.
        const FILE_SHARE_READ: u32 = 1;
        let reader = std::fs::OpenOptions::new()
            .read(true)
            .share_mode(FILE_SHARE_READ)
            .open(lance_io::local::to_local_path(&version_hint_path(&base)))
            .unwrap();
        let (subscriber, handle) = subscriber::mock()
            .with_filter(|metadata| metadata.target() == "lance_table::io::commit")
            .event(expect::event().at_level(tracing::Level::DEBUG))
            .only()
            .run_with_handle();
        write_version_hint(&storage, &base, 2)
            .with_subscriber(subscriber)
            .await;
        handle.assert_finished();
        assert_eq!(read_version_from_hint(&storage, &base).await, Some(1));
        let versions = default_list_manifest_locations_since(&base, &storage, 1)
            .map_ok(|location| location.version)
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        assert_eq!(versions, vec![2]);

        drop(reader);
        write_version_hint(&storage, &base, 2).await;
        assert_eq!(read_version_from_hint(&storage, &base).await, Some(2));
    }

    #[tokio::test]
    #[rstest::rstest]
    async fn test_read_version_hint_and_probe(
        #[values(ManifestNamingScheme::V1, ManifestNamingScheme::V2)]
        naming_scheme: ManifestNamingScheme,
    ) {
        let storage = non_lexical_memory_store();
        let base = Path::from("base");

        // No hint file yet.
        assert!(read_version_hint_and_probe(&storage, &base).await.is_none());

        for version in 1..=5 {
            storage
                .put(&naming_scheme.manifest_path(&base, version), b"".as_slice())
                .await
                .unwrap();
        }

        // Stale hint: should probe forward and find version 5.
        write_version_hint(&storage, &base, 3).await;
        let location = read_version_hint_and_probe(&storage, &base).await.unwrap();
        assert_eq!(location.version, 5);
        assert_eq!(location.naming_scheme, naming_scheme);

        // Up-to-date hint: returns version 5 directly.
        write_version_hint(&storage, &base, 5).await;
        let location = read_version_hint_and_probe(&storage, &base).await.unwrap();
        assert_eq!(location.version, 5);

        // Hint points past the latest version: not usable.
        write_version_hint(&storage, &base, 10).await;
        assert!(read_version_hint_and_probe(&storage, &base).await.is_none());
    }

    #[tokio::test]
    async fn test_list_manifests_since_version_with_hint() {
        let storage = non_lexical_memory_store();
        let base = Path::from("base");
        let scheme = ManifestNamingScheme::V2;

        for version in 1..=10 {
            storage
                .put(&scheme.manifest_path(&base, version), b"".as_slice())
                .await
                .unwrap();
        }

        // No hint yet -> not usable, caller must fall back.
        assert!(
            list_manifests_since_version_with_hint(&storage, &base, 7)
                .await
                .is_none()
        );

        // Hint exactly at the read version -> fast path, nothing new.
        write_version_hint(&storage, &base, 10).await;
        assert!(matches!(
            list_manifests_since_version_with_hint(&storage, &base, 10).await,
            Some(v) if v.is_empty()
        ));

        // Hint ahead of the read version, with a gap to fill (8, 9) plus probing
        // from the hint (10). Results are descending by version.
        let locations = list_manifests_since_version_with_hint(&storage, &base, 7)
            .await
            .unwrap();
        assert_eq!(
            locations.iter().map(|l| l.version).collect::<Vec<_>>(),
            vec![10, 9, 8]
        );

        // Slightly stale hint (points at 8) still probes up to the true latest.
        write_version_hint(&storage, &base, 8).await;
        let locations = list_manifests_since_version_with_hint(&storage, &base, 7)
            .await
            .unwrap();
        assert_eq!(
            locations.iter().map(|l| l.version).collect::<Vec<_>>(),
            vec![10, 9, 8]
        );

        // Hint points past the latest -> not usable, caller falls back.
        write_version_hint(&storage, &base, 20).await;
        assert!(
            list_manifests_since_version_with_hint(&storage, &base, 7)
                .await
                .is_none()
        );
    }

    #[tokio::test]
    async fn test_current_manifest_path_with_hint_non_lexical() {
        // Simulate S3 Express (non-lexically ordered list) with many versions.
        let storage = non_lexical_memory_store();
        let base = Path::from("base");
        let naming_scheme = ManifestNamingScheme::V2;

        for version in 1..=100 {
            storage
                .put(&naming_scheme.manifest_path(&base, version), b"".as_slice())
                .await
                .unwrap();
        }

        // Slightly stale hint: probing from 98 still resolves the true latest.
        write_version_hint(&storage, &base, 98).await;
        let location = current_manifest_path(&storage, &base).await.unwrap();
        assert_eq!(location.version, 100);
    }

    #[tokio::test]
    async fn test_current_manifest_path_with_stale_hint_falls_back_to_listing() {
        let storage = non_lexical_memory_store();
        let base = Path::from("base");
        let naming_scheme = ManifestNamingScheme::V2;

        // Only version 5 exists, but the hint claims version 10.
        storage
            .put(&naming_scheme.manifest_path(&base, 5), b"".as_slice())
            .await
            .unwrap();
        write_version_hint(&storage, &base, 10).await;

        // The stale hint is ignored; listing finds version 5.
        let location = current_manifest_path(&storage, &base).await.unwrap();
        assert_eq!(location.version, 5);

        // A newer manifest can be missed if an unordered list fails after an
        // older entry. The fallback must report the failure, not version 5.
        storage
            .put(&naming_scheme.manifest_path(&base, 11), b"".as_slice())
            .await
            .unwrap();
        write_version_hint(&storage, &base, 20).await;
        let mut failing_store = (*storage).clone();
        let first_path = naming_scheme.manifest_path(&base, 5);
        failing_store.apply_wrapper(&TestBackendWrapper::new(move |backend| {
            Arc::new(FailingManifestListStore {
                inner: backend,
                first_path: first_path.clone(),
            })
        }));
        let error = current_manifest_path(&failing_store, &base)
            .await
            .unwrap_err();
        assert!(matches!(error, Error::IO { .. }), "{error}");
        assert!(
            error
                .to_string()
                .contains("listing failed before the newest manifest"),
            "{error}"
        );
    }

    #[test]
    fn test_parse_detached_version() {
        // Valid detached version filenames
        assert_eq!(
            ManifestNamingScheme::parse_detached_version("d12345.manifest"),
            Some(12345)
        );
        assert_eq!(
            ManifestNamingScheme::parse_detached_version("d9223372036854775808.manifest"),
            Some(9223372036854775808)
        );

        // Invalid: not starting with 'd' prefix
        assert_eq!(
            ManifestNamingScheme::parse_detached_version("12345.manifest"),
            None
        );

        // Invalid: regular V2 manifest
        assert_eq!(
            ManifestNamingScheme::parse_detached_version("18446744073709551615.manifest"),
            None
        );

        // Invalid: no extension
        assert_eq!(ManifestNamingScheme::parse_detached_version("d12345"), None);
    }

    #[tokio::test]
    async fn test_list_detached_manifests() {
        use crate::format::DETACHED_VERSION_MASK;
        use futures::TryStreamExt;

        let storage = Storage::memory();
        let base = Path::from("base");
        let versions_dir = base.clone().join(VERSIONS_DIR);

        // Create some regular manifests, under both naming schemes, and the other
        // files that live next to them.
        for version in [1, 2, 3] {
            for scheme in [ManifestNamingScheme::V1, ManifestNamingScheme::V2] {
                let path = scheme.manifest_path(&base, version);
                storage.put(&path, b"".as_slice()).await.unwrap();
            }
        }
        for name in [".tmp_1.manifest_abc", VERSION_HINT_FILE] {
            let path = versions_dir.clone().join(name);
            storage.put(&path, b"".as_slice()).await.unwrap();
        }

        // Create some detached manifests
        let detached_versions: Vec<u64> = vec![
            100 | DETACHED_VERSION_MASK,
            200 | DETACHED_VERSION_MASK,
            300 | DETACHED_VERSION_MASK,
        ];
        for version in &detached_versions {
            let path = versions_dir.clone().join(format!("d{}.manifest", version));
            storage.put(&path, b"".as_slice()).await.unwrap();
        }

        // List detached manifests
        let detached_locations: Vec<ManifestLocation> = list_detached_manifests(&base, &storage)
            .try_collect()
            .await
            .unwrap();

        assert_eq!(detached_locations.len(), 3);
        for loc in &detached_locations {
            assert_eq!(loc.naming_scheme, ManifestNamingScheme::V2);
        }

        let mut found_versions: Vec<u64> = detached_locations.iter().map(|l| l.version).collect();
        found_versions.sort();
        let mut expected_versions = detached_versions.clone();
        expected_versions.sort();
        assert_eq!(found_versions, expected_versions);
    }

    #[tokio::test]
    #[rstest::rstest]
    #[case::memory("memory://bucket-a/ds")]
    #[case::shared_memory("shared-memory://bucket-a/ds")]
    #[case::s3("s3://bucket-a/ds")]
    #[case::gs("gs://bucket-a/ds")]
    #[case::az("az://bucket-a/ds")]
    #[case::abfss("abfss://bucket-a/ds")]
    #[case::oss("oss://bucket-a/ds")]
    #[case::tos("tos://bucket-a/ds")]
    #[case::goosefs("goosefs://bucket-a/ds")]
    #[case::custom_scheme("my-custom-scheme://bucket-a/ds")]
    async fn test_commit_handler_from_url_conditional_put_schemes(#[case] url: &str) {
        // Every scheme whose store supports atomic put-if-not-exists must
        // route to ConditionalPutCommitHandler — otherwise concurrent writers
        // fall through to UnsafeCommitHandler and silently clobber each
        // other's manifests. Unrecognized schemes (e.g. runtime-registered
        // out-of-tree providers) default to the same conflict-safe handler.
        let handler = commit_handler_from_url(url, &None).await.unwrap();
        assert_eq!(
            format!("{:?}", handler),
            "ConditionalPutCommitHandler",
            "{url} should route to ConditionalPutCommitHandler",
        );
    }

    #[tokio::test]
    async fn test_commit_handler_from_url_and_store_preserves_dynamodb_validation() {
        let (store, _) = Storage::from_uri("memory://").await.unwrap();
        let uri = "s3+ddb://example-bucket/dataset";
        let legacy_error = commit_handler_from_url(uri, &None).await.unwrap_err();
        let error = commit_handler_from_url_and_store(uri, &None, &store)
            .await
            .unwrap_err();
        let expected = if cfg!(feature = "dynamodb") {
            "expects exactly one query `ddbTableName`"
        } else {
            "requires `dynamodb` feature to be enabled"
        };
        for error in [legacy_error, error] {
            assert!(matches!(error, Error::InvalidInput { .. }));
            assert!(error.to_string().contains(expected), "{error}");
        }
    }

    /// A [CommitLock] whose lease records whether it was released, so we can
    /// assert the lock does not leak when the commit future is cancelled.
    #[derive(Debug)]
    struct TrackingLock {
        released: Arc<AtomicBool>,
    }

    struct TrackingLease {
        released: Arc<AtomicBool>,
    }

    #[lance_derive::async_trait]
    impl CommitLock for TrackingLock {
        type Lease = TrackingLease;
        async fn lock(&self, _version: u64) -> std::result::Result<Self::Lease, CommitError> {
            Ok(TrackingLease {
                released: self.released.clone(),
            })
        }
    }

    #[lance_derive::async_trait]
    impl CommitLease for TrackingLease {
        async fn release(&self, _success: bool) -> std::result::Result<(), CommitError> {
            self.released
                .store(true, std::sync::atomic::Ordering::SeqCst);
            Ok(())
        }
    }

    /// A [CommitLock] whose lease hangs on its first `release` call but completes
    /// on subsequent ones, so we can assert the drop-path best-effort release
    /// fires when a commit is cancelled *during* the explicit release.
    #[derive(Debug)]
    struct HangingReleaseLock {
        release_calls: Arc<AtomicUsize>,
        released: Arc<AtomicBool>,
    }

    struct HangingReleaseLease {
        release_calls: Arc<AtomicUsize>,
        released: Arc<AtomicBool>,
    }

    #[lance_derive::async_trait]
    impl CommitLock for HangingReleaseLock {
        type Lease = HangingReleaseLease;
        async fn lock(&self, _version: u64) -> std::result::Result<Self::Lease, CommitError> {
            Ok(HangingReleaseLease {
                release_calls: self.release_calls.clone(),
                released: self.released.clone(),
            })
        }
    }

    #[lance_derive::async_trait]
    impl CommitLease for HangingReleaseLease {
        async fn release(&self, _success: bool) -> std::result::Result<(), CommitError> {
            // The first release (the explicit one) hangs, simulating a release
            // call that stalls long enough for the commit timeout to fire. The
            // best-effort release issued from `Drop` is the second call and
            // succeeds.
            if self
                .release_calls
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst)
                == 0
            {
                future::pending::<()>().await;
                unreachable!()
            }
            self.released
                .store(true, std::sync::atomic::Ordering::SeqCst);
            Ok(())
        }
    }

    /// A manifest writer that succeeds immediately, so the commit reaches the
    /// explicit lease release.
    fn succeeding_manifest_writer<'a>(
        _storage: &'a Storage,
        _manifest: &'a mut Manifest,
        _indices: Option<Vec<IndexMetadata>>,
        _path: &'a Path,
        _transaction: Option<Transaction>,
    ) -> BoxFuture<'a, Result<WriteResult>> {
        Box::pin(async move { Ok(WriteResult::default()) })
    }

    fn test_manifest() -> Manifest {
        use std::collections::HashMap;

        use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
        use lance_core::datatypes::Schema;
        use lance_file::version::LanceFileVersion;

        use crate::format::DataStorageFormat;

        let arrow_schema = ArrowSchema::new(vec![ArrowField::new("i", DataType::Int32, false)]);
        Manifest::new(
            Schema::try_from(&arrow_schema).unwrap(),
            Arc::new(vec![]),
            DataStorageFormat::new(LanceFileVersion::Stable.resolve()),
            HashMap::new(),
        )
    }

    #[rstest::rstest]
    #[case::plain_put(UnsafeCommitHandler)]
    #[case::locked_put(TrackingLock { released: Arc::new(AtomicBool::new(false)) })]
    #[case::rename(RenameCommitHandler)]
    #[case::conditional_put(ConditionalPutCommitHandler)]
    #[tokio::test]
    async fn storage_commit_reports_published_manifest(
        #[case] handler: impl CommitHandler,
        #[values(ManifestNamingScheme::V1, ManifestNamingScheme::V2)] scheme: ManifestNamingScheme,
    ) {
        let store = non_lexical_memory_store();
        let base = Path::from("test/table");
        let mut manifest = test_manifest();
        manifest.version = 42;
        let location = handler
            .commit(
                &mut manifest,
                None,
                &base,
                &store,
                write_manifest_file_to_path,
                scheme,
                None,
            )
            .await
            .unwrap();

        let path = scheme.manifest_path(&base, 42);
        let published = store.stat(&path).await.unwrap();
        assert_eq!(location.path, path);
        assert_eq!(location.version, 42);
        assert_eq!(location.naming_scheme, scheme);
        assert_eq!(location.size, Some(published.size));
        assert_eq!(location.e_tag, published.e_tag);
        assert!(location.identity.is_none());
        assert!(location.last_modified.is_none());
        assert_eq!(read_version_from_hint(&store, &base).await, Some(42));
    }

    #[rstest::rstest]
    #[case::cos("cos")]
    #[case::cosn("cosn")]
    #[tokio::test]
    async fn test_cos_commit_requires_custom_handler(#[case] scheme: &str) {
        let handler = commit_handler_from_url(&format!("{scheme}://bucket-a/ds"), &None)
            .await
            .unwrap();
        assert_eq!(format!("{:?}", handler), "TencentCosCommitHandler");

        let mut manifest = test_manifest();
        let error = handler
            .commit(
                &mut manifest,
                None,
                &Path::from("test"),
                &Storage::memory(),
                succeeding_manifest_writer,
                ManifestNamingScheme::V2,
                None,
            )
            .await
            .unwrap_err();
        let CommitError::OtherError(error) = error else {
            panic!("expected a not-supported commit error");
        };
        assert!(matches!(error, Error::NotSupported { .. }));
        assert!(error.to_string().contains("distributed commit_lock"));
    }

    /// A manifest writer that never completes, simulating a hung object store.
    fn hanging_manifest_writer<'a>(
        _storage: &'a Storage,
        _manifest: &'a mut Manifest,
        _indices: Option<Vec<IndexMetadata>>,
        _path: &'a Path,
        _transaction: Option<Transaction>,
    ) -> BoxFuture<'a, Result<WriteResult>> {
        Box::pin(async move {
            future::pending::<()>().await;
            unreachable!()
        })
    }

    /// Cancelling a commit (as a commit timeout does) while the lock is held must
    /// still release the lock; otherwise it leaks until the lease's TTL expires.
    #[tokio::test]
    async fn test_commit_lock_released_on_cancellation() {
        use std::sync::atomic::Ordering;
        use std::time::Duration;

        let released = Arc::new(AtomicBool::new(false));
        let lock = TrackingLock {
            released: released.clone(),
        };

        let storage = Storage::memory();
        let base_path = Path::from("test");
        let mut manifest = test_manifest();

        // The commit will hang on the manifest writer while holding the lock.
        // Cancel it the same way a commit timeout would: drop the future.
        let commit_fut = lock.commit(
            &mut manifest,
            None,
            &base_path,
            &storage,
            hanging_manifest_writer,
            ManifestNamingScheme::V2,
            None,
        );
        let timed_out = tokio::time::timeout(Duration::from_millis(50), commit_fut).await;
        assert!(timed_out.is_err(), "commit should not have completed");

        // The drop guard releases the lock on a background task; wait for it.
        for _ in 0..100 {
            if released.load(Ordering::SeqCst) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(
            released.load(Ordering::SeqCst),
            "lock must be released after the commit future is cancelled"
        );
    }

    /// Cancelling a commit *during* the explicit lease release (e.g. the release
    /// call itself hangs and the commit timeout fires) must still release the
    /// lock via the drop-path best-effort release.
    #[tokio::test]
    async fn test_commit_lock_released_on_cancellation_during_release() {
        use std::sync::atomic::Ordering;
        use std::time::Duration;

        let release_calls = Arc::new(AtomicUsize::new(0));
        let released = Arc::new(AtomicBool::new(false));
        let lock = HangingReleaseLock {
            release_calls: release_calls.clone(),
            released: released.clone(),
        };

        let storage = Storage::memory();
        let base_path = Path::from("test");
        let mut manifest = test_manifest();

        // The manifest writer succeeds, so the commit reaches the explicit
        // release, which hangs. Cancel it the same way a commit timeout would.
        let commit_fut = lock.commit(
            &mut manifest,
            None,
            &base_path,
            &storage,
            succeeding_manifest_writer,
            ManifestNamingScheme::V2,
            None,
        );
        let timed_out = tokio::time::timeout(Duration::from_millis(50), commit_fut).await;
        assert!(timed_out.is_err(), "commit should not have completed");

        // The drop guard issues a best-effort release on a background task; wait
        // for it. This is the second release call (the first one hung).
        for _ in 0..100 {
            if released.load(Ordering::SeqCst) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(
            released.load(Ordering::SeqCst),
            "lock must be released even when cancelled during the explicit release"
        );
        assert_eq!(
            release_calls.load(Ordering::SeqCst),
            2,
            "expected the hung explicit release plus one best-effort drop release"
        );
    }

    /// The V2 naming scheme sorts the latest version first, so on a lexically
    /// ordered store the resolver should stop at the first *valid* manifest.
    /// Anything the filter drops sorts where its name sorts, so junk ahead of the
    /// answer costs exactly itself and nothing behind the answer is read at all.
    ///
    /// Listing streams are lazy, so the entries the resolver pulls are exactly the
    /// entries a real object store would be billed for.
    #[rstest::rstest]
    #[case::clean(false, 1)]
    #[case::leftover_staging_manifest(true, 2)]
    #[tokio::test]
    async fn test_resolve_latest_version_stops_at_first_valid_manifest(
        #[case] leftover_staging: bool,
        #[case] expected_entries_listed: usize,
    ) {
        let mut storage = Storage::memory();
        storage.list_is_lexically_ordered = true;

        let base = Path::from("base");
        for version in 0..10u64 {
            let path = ManifestNamingScheme::V2.manifest_path(&base, version);
            storage.put(&path, b"".as_slice()).await.unwrap();
        }
        if leftover_staging {
            // A staging manifest orphaned by an interrupted commit of version 10.
            // Its inverted version is smaller than version 9's, so it sorts ahead
            // of the answer, and `detect_scheme` drops it for the `-{uuid}` suffix.
            let final_path = ManifestNamingScheme::V2.manifest_path(&base, 10);
            let staging_path = make_staging_manifest_path(&final_path).unwrap();
            storage.put(&staging_path, b"".as_slice()).await.unwrap();
        }

        let entries_listed = Arc::new(AtomicUsize::new(0));
        let policy = Arc::new(Mutex::new(ProxyBackendPolicy::new()));
        policy.lock().unwrap().set_obj_meta_policy(
            "count_listed_entries",
            Arc::new({
                let entries_listed = entries_listed.clone();
                move |op: &str, meta: ObjectMeta| {
                    if op == "list" {
                        entries_listed.fetch_add(1, Ordering::Relaxed);
                    }
                    Ok(meta)
                }
            }),
        );
        storage.apply_wrapper(&TestBackendWrapper::new(move |backend| {
            Arc::new(ProxyBackend::new(backend, policy.clone()))
        }));

        let location = current_manifest_path(&storage, &base).await.unwrap();
        assert_eq!(location.version, 9);
        assert_eq!(
            entries_listed.load(Ordering::Relaxed),
            expected_entries_listed,
            "the resolver must stop at the first valid manifest: the check that \
             used to follow it drained up to a thousand more, spilling into \
             further listing pages"
        );
    }

    #[cfg(unix)]
    #[rstest::rstest]
    #[tokio::test]
    async fn test_current_manifest_path_follows_symlink(
        #[values(ManifestNamingScheme::V1, ManifestNamingScheme::V2)]
        naming_scheme: ManifestNamingScheme,
    ) {
        use lance_core::utils::tempfile::TempStdDir;
        use std::os::unix::fs::symlink;

        let sandbox = TempStdDir::default();
        let blobs_dir = sandbox.join("blobs");
        let snapshot_base = sandbox.join("snapshots").join("dataset.lance");
        let versions_dir = snapshot_base.join(VERSIONS_DIR);
        std::fs::create_dir_all(&blobs_dir).unwrap();
        std::fs::create_dir_all(&versions_dir).unwrap();

        let storage = Storage::local();
        let blob_fs_path = blobs_dir.join("manifest_blob");
        let blob_obj_path = Path::from_absolute_path(&blob_fs_path).unwrap();
        let mut manifest = test_manifest();
        manifest.version = 1;
        write_manifest_file_to_path(&storage, &mut manifest, None, &blob_obj_path, None)
            .await
            .unwrap();

        let target_metadata = std::fs::metadata(&blob_fs_path).unwrap();
        assert!(
            target_metadata.len() > 64,
            "real manifest should be larger than the relative symlink path"
        );

        let base = Path::from_absolute_path(&snapshot_base).unwrap();
        let manifest_path = naming_scheme.manifest_path(&base, 1);
        let manifest_filename = manifest_path.filename().unwrap();
        // Relative symlink matching HuggingFace Hub's snapshot -> blobs layout.
        symlink(
            "../../../blobs/manifest_blob",
            versions_dir.join(manifest_filename),
        )
        .unwrap();

        let location = current_manifest_path(&storage, &base).await.unwrap();
        assert_eq!(location.version, 1);
        assert_eq!(location.naming_scheme, naming_scheme);
        assert_eq!(location.path, manifest_path);
        assert_eq!(
            location.size,
            Some(target_metadata.len()),
            "manifest location size must reflect the symlink target, not the symlink path"
        );
        assert_eq!(
            location.e_tag,
            Some(get_etag(&target_metadata)),
            "manifest location e_tag must reflect the symlink target"
        );

        // Opening with the reported size and reading via `read_manifest_proto`
        // must succeed with the exact target file size.
        let reader = storage
            .open_with_size_u64(&location.path, location.size.unwrap())
            .await
            .unwrap();
        assert_eq!(reader.size_u64().await.unwrap(), target_metadata.len());
        let decoded =
            crate::io::manifest::read_manifest_proto(&storage, &location.path, location.size)
                .await
                .unwrap();
        assert_eq!(decoded.version, 1);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn test_current_manifest_path_ignores_broken_symlink() {
        use lance_core::utils::tempfile::TempStdDir;
        use std::os::unix::fs::symlink;

        let sandbox = TempStdDir::default();
        let dataset_dir = sandbox.join("dataset.lance");
        let versions_dir = dataset_dir.join(VERSIONS_DIR);
        std::fs::create_dir_all(&versions_dir).unwrap();

        let storage = Storage::local();
        let base = Path::from_absolute_path(&dataset_dir).unwrap();
        let v1_path = ManifestNamingScheme::V1.manifest_path(&base, 1);
        let mut manifest = test_manifest();
        manifest.version = 1;
        write_manifest_file_to_path(&storage, &mut manifest, None, &v1_path, None)
            .await
            .unwrap();

        // Broken symlink for a higher version must not be returned as the latest manifest.
        symlink("../../../blobs/missing", versions_dir.join("2.manifest")).unwrap();

        let location = current_manifest_path(&storage, &base).await.unwrap();
        assert_eq!(location.version, 1);
        assert_eq!(location.path, v1_path);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn test_current_manifest_path_ignores_symlink_to_directory() {
        use lance_core::utils::tempfile::TempStdDir;
        use std::os::unix::fs::symlink;

        let sandbox = TempStdDir::default();
        let target_dir = sandbox.join("not_a_manifest_dir");
        let dataset_dir = sandbox.join("dataset.lance");
        let versions_dir = dataset_dir.join(VERSIONS_DIR);
        std::fs::create_dir_all(&target_dir).unwrap();
        std::fs::create_dir_all(&versions_dir).unwrap();

        let storage = Storage::local();
        let base = Path::from_absolute_path(&dataset_dir).unwrap();
        let v1_path = ManifestNamingScheme::V1.manifest_path(&base, 1);
        let mut manifest = test_manifest();
        manifest.version = 1;
        write_manifest_file_to_path(&storage, &mut manifest, None, &v1_path, None)
            .await
            .unwrap();

        // A symlink-to-directory at a higher version must fall back cleanly to
        // listing instead of returning a directory as the latest manifest.
        symlink(&target_dir, versions_dir.join("2.manifest")).unwrap();

        assert!(current_manifest_local(&base).unwrap().is_none());
        let location = current_manifest_path(&storage, &base).await.unwrap();
        assert_eq!(location.version, 1);
        assert_eq!(location.path, v1_path);
    }

    struct FailingRenameStore {
        inner: Arc<dyn StorageBackend>,
        publish_before_error: bool,
        error_factory: Arc<dyn Fn() -> StorageError + Send + Sync>,
    }

    impl std::fmt::Debug for FailingRenameStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("FailingRenameStore").finish_non_exhaustive()
        }
    }

    impl std::fmt::Display for FailingRenameStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "FailingRenameStore")
        }
    }

    #[async_trait]
    impl StorageBackend for FailingRenameStore {
        async fn put_opts(
            &self,
            path: &Path,
            data: PutPayload,
            opts: PutOptions,
        ) -> StorageResult<PutResult> {
            self.inner.put_opts(path, data, opts).await
        }

        async fn put_multipart_opts(
            &self,
            path: &Path,
            opts: PutMultipartOptions,
        ) -> StorageResult<Box<dyn MultipartUpload>> {
            self.inner.put_multipart_opts(path, opts).await
        }

        async fn get_opts(&self, path: &Path, opts: GetOptions) -> StorageResult<GetResult> {
            self.inner.get_opts(path, opts).await
        }

        async fn get_ranges(
            &self,
            path: &Path,
            ranges: &[Range<u64>],
        ) -> StorageResult<Vec<Bytes>> {
            self.inner.get_ranges(path, ranges).await
        }

        fn delete_stream(
            &self,
            paths: BoxStream<'static, StorageResult<Path>>,
        ) -> BoxStream<'static, StorageResult<Path>> {
            self.inner.delete_stream(paths)
        }

        fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, StorageResult<ObjectMeta>> {
            self.inner.list(prefix)
        }

        fn list_with_offset(
            &self,
            prefix: Option<&Path>,
            offset: &Path,
        ) -> BoxStream<'static, StorageResult<ObjectMeta>> {
            self.inner.list_with_offset(prefix, offset)
        }

        async fn list_paginated(
            &self,
            prefix: Option<&str>,
            opts: PaginatedListOptions,
        ) -> StorageResult<PaginatedListResult> {
            self.inner.list_paginated(prefix, opts).await
        }

        async fn list_with_delimiter(&self, prefix: Option<&Path>) -> StorageResult<ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }

        async fn copy_opts(&self, from: &Path, to: &Path, opts: CopyOptions) -> StorageResult<()> {
            self.inner.copy_opts(from, to, opts).await
        }

        async fn rename_opts(
            &self,
            from: &Path,
            to: &Path,
            _opts: RenameOptions,
        ) -> StorageResult<()> {
            if self.publish_before_error {
                self.inner.copy_if_not_exists(from, to).await?;
            }
            Err((self.error_factory)())
        }
    }

    fn store_with_rename_error(
        publish_before_error: bool,
        error_factory: impl Fn() -> StorageError + Send + Sync + 'static,
    ) -> Storage {
        let mut storage = Storage::memory();
        let error_factory = Arc::new(error_factory);
        storage.apply_wrapper(&TestBackendWrapper::new(move |backend| {
            Arc::new(FailingRenameStore {
                inner: backend,
                publish_before_error,
                error_factory: error_factory.clone(),
            })
        }));
        storage
    }

    #[rstest::rstest]
    #[case::commit(false)]
    #[case::commit_with_barrier(true)]
    #[tokio::test]
    async fn test_rename_commit_handler_cleans_up_staging_file_on_error(
        #[case] with_barrier: bool,
    ) {
        let storage = store_with_rename_error(false, || StorageError::Generic {
            store: "test",
            source: io::Error::other("transient rename failure").into(),
        });
        let base = Path::from("base");
        let handler = RenameCommitHandler;
        let mut manifest = test_manifest();
        manifest.version = 1;

        let result = if with_barrier {
            handler
                .commit_with_barrier(
                    &mut manifest,
                    None,
                    &base,
                    &storage,
                    write_manifest_file_to_path,
                    ManifestNamingScheme::V2,
                    None,
                    "tx-1",
                    0,
                    Box::pin(async { Ok(()) }),
                )
                .await
        } else {
            handler
                .commit(
                    &mut manifest,
                    None,
                    &base,
                    &storage,
                    write_manifest_file_to_path,
                    ManifestNamingScheme::V2,
                    None,
                )
                .await
        };

        match result {
            Err(CommitError::OtherError(Error::IO { source, .. })) => {
                assert!(
                    source.to_string().contains("transient rename failure"),
                    "expected original rename error to be preserved, got: {source}"
                );
            }
            other => panic!("expected CommitError::OtherError(Error::IO), got: {other:?}"),
        }

        let versions_prefix = base.clone().join(VERSIONS_DIR);
        let leftover: Vec<_> = storage
            .list(Some(&versions_prefix))
            .try_collect()
            .await
            .unwrap();
        assert!(
            leftover.is_empty(),
            "expected staging manifest to be deleted after failed rename, found: {:?}",
            leftover
        );
    }

    #[rstest::rstest]
    #[case::not_supported("not_supported", false)]
    #[case::nested_not_supported("nested_not_supported", false)]
    #[case::io_wrapped_not_supported("io_wrapped_not_supported", false)]
    #[case::io_unsupported_commit("io_unsupported", false)]
    #[case::io_unsupported_barrier("io_unsupported", true)]
    #[tokio::test]
    async fn test_rename_commit_handler_reports_unsupported_rename_and_cleans_up(
        #[case] kind: &str,
        #[case] with_barrier: bool,
    ) {
        let kind_owned = kind.to_string();
        let storage = store_with_rename_error(false, move || match kind_owned.as_str() {
            "not_supported" => StorageError::NotSupported {
                source: "rename_if_not_exists unsupported".into(),
            },
            "nested_not_supported" => StorageError::Generic {
                store: "wrapper",
                source: Box::new(StorageError::NotSupported {
                    source: "nested rename_if_not_exists unsupported".into(),
                }),
            },
            "io_wrapped_not_supported" => StorageError::Generic {
                store: "wrapper",
                source: io::Error::other(StorageError::NotSupported {
                    source: "wrapped rename_if_not_exists unsupported".into(),
                })
                .into(),
            },
            "io_unsupported" => StorageError::Generic {
                store: "LocalFileSystem",
                source: io::Error::new(io::ErrorKind::Unsupported, "Function not implemented")
                    .into(),
            },
            _ => unreachable!(),
        });
        let base = Path::from("base");
        let handler = RenameCommitHandler;
        let mut manifest = test_manifest();
        manifest.version = 1;

        let err = if with_barrier {
            handler
                .commit_with_barrier(
                    &mut manifest,
                    None,
                    &base,
                    &storage,
                    write_manifest_file_to_path,
                    ManifestNamingScheme::V2,
                    None,
                    "tx-1",
                    0,
                    Box::pin(async { Ok(()) }),
                )
                .await
                .unwrap_err()
        } else {
            handler
                .commit(
                    &mut manifest,
                    None,
                    &base,
                    &storage,
                    write_manifest_file_to_path,
                    ManifestNamingScheme::V2,
                    None,
                )
                .await
                .unwrap_err()
        };

        match err {
            CommitError::OtherError(Error::NotSupported { source, .. }) => {
                let msg = source.to_string();
                assert!(
                    msg.contains("atomic non-overwriting publication"),
                    "expected actionable error describing atomic publication, got: {msg}"
                );
                assert!(
                    msg.contains("UnsafeCommitHandler"),
                    "expected actionable guidance in error message, got: {msg}"
                );
            }
            other => {
                panic!("expected CommitError::OtherError(Error::NotSupported), got: {other:?}")
            }
        }

        let versions_prefix = base.clone().join(VERSIONS_DIR);
        let leftover: Vec<_> = storage
            .list(Some(&versions_prefix))
            .try_collect()
            .await
            .unwrap();
        assert!(
            leftover.is_empty(),
            "expected staging manifest to be deleted after unsupported rename, found: {:?}",
            leftover
        );
    }

    #[rstest::rstest]
    #[case::io_unsupported("io_unsupported", "post-publish sync unsupported")]
    #[case::explicit_not_supported("explicit_not_supported", "post-copy delete unsupported")]
    #[tokio::test]
    async fn test_rename_commit_handler_preserves_error_when_destination_already_published(
        #[case] kind: &str,
        #[case] expected_msg: &str,
    ) {
        let kind_owned = kind.to_string();
        let storage = store_with_rename_error(true, move || match kind_owned.as_str() {
            "io_unsupported" => StorageError::Generic {
                store: "LocalFileSystem",
                source: io::Error::new(io::ErrorKind::Unsupported, "post-publish sync unsupported")
                    .into(),
            },
            "explicit_not_supported" => StorageError::NotSupported {
                source: "post-copy delete unsupported".into(),
            },
            _ => unreachable!(),
        });
        let base = Path::from("base");
        let handler = RenameCommitHandler;
        let mut manifest = test_manifest();
        manifest.version = 1;

        let err = handler
            .commit(
                &mut manifest,
                None,
                &base,
                &storage,
                write_manifest_file_to_path,
                ManifestNamingScheme::V2,
                None,
            )
            .await
            .unwrap_err();

        match err {
            CommitError::OtherError(err) => {
                let msg = err.to_string();
                assert!(
                    msg.contains(expected_msg),
                    "expected original post-publish error to be preserved, got: {msg}"
                );
                assert!(
                    !msg.contains("atomic non-overwriting publication"),
                    "must not misdiagnose already-published manifest as unsupported publication: {msg}"
                );
            }
            other => panic!("expected CommitError::OtherError, got: {other:?}"),
        }

        // Destination remains published, while the staging file was cleaned up.
        let final_path = ManifestNamingScheme::V2.manifest_path(&base, 1);
        let versions_prefix = base.clone().join(VERSIONS_DIR);
        let entries: Vec<_> = storage
            .list(Some(&versions_prefix))
            .try_collect()
            .await
            .unwrap();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].location, final_path);
    }

    #[tokio::test]
    async fn test_rename_commit_handler_success_and_conflict_cleanup() {
        let storage = Storage::memory();
        let base = Path::from("base");
        let handler = RenameCommitHandler;
        let mut manifest = test_manifest();
        manifest.version = 1;

        let location = handler
            .commit(
                &mut manifest,
                None,
                &base,
                &storage,
                write_manifest_file_to_path,
                ManifestNamingScheme::V2,
                None,
            )
            .await
            .unwrap();
        let final_path = ManifestNamingScheme::V2.manifest_path(&base, 1);
        assert_eq!(location.version, 1);
        assert_eq!(location.path, final_path);
        assert!(location.e_tag.is_some());

        // A second commit for the same version must return CommitConflict and
        // clean up its staging file.
        let mut conflicting = test_manifest();
        conflicting.version = 1;
        let err = handler
            .commit(
                &mut conflicting,
                None,
                &base,
                &storage,
                write_manifest_file_to_path,
                ManifestNamingScheme::V2,
                None,
            )
            .await
            .unwrap_err();
        assert!(matches!(err, CommitError::CommitConflict));

        let versions_prefix = base.clone().join(VERSIONS_DIR);
        let entries: Vec<_> = storage
            .list(Some(&versions_prefix))
            .try_collect()
            .await
            .unwrap();
        let paths: Vec<_> = entries.into_iter().map(|m| m.location).collect();
        assert!(
            paths.contains(&final_path),
            "expected committed manifest to remain present: {paths:?}"
        );
        assert!(
            paths
                .iter()
                .all(|p| *p == final_path || *p == version_hint_path(&base)),
            "expected no leftover staging manifests after conflict, found: {paths:?}"
        );
    }
}
